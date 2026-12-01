use super::super::grouping::GROUPED_PREFILL_WORK_BYTES;
use super::*;
use crate::native_quantization::{
    packed_routed_encoding, try_packed_grouped_projection, ProjectionActivation,
};

#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod prepared;

const GROUPED_PROJECTION_CHUNK_THRESHOLD: i32 = 64;
const GROUPED_PROJECTION_CHUNK_TOKENS: i32 = 32;
const BATCHED_ROUTE_PLAN_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Combined,
    Uncombined,
    UncombinedPartial,
}

#[derive(Clone, Copy)]
struct PrefillWindow {
    tokens: i32,
    column_span: Option<i32>,
    funded_panel: bool,
}

impl PrefillWindow {
    fn full(tokens: i32) -> Self {
        Self {
            tokens,
            column_span: None,
            funded_panel: false,
        }
    }
}

/// Packed gated-product bank with optional MLX affine, MXFP4, or block-FP8 projections.
#[derive(Debug, Clone, PhysicalParameters)]
#[module(root = crate)]
pub struct PackedGatedProductGroups {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    prepared_decode: prepared::PreparedDecode,
    pub(crate) nvfp4: [super::super::nvfp4::BankDecoder; 2],
    /// Number of groups.
    pub group_count: i32,
    /// Input and output feature dimension.
    pub hidden_dim: i32,
    /// Per-group intermediate dimension.
    pub intermediate_dim: i32,
    /// Exact gate activation, bounds, sigmoid multiplier, and up offset.
    pub policy: GatedProductPolicy,
    /// Weighted expert accumulation order and rounding.
    pub reduction: oi_kit_inference_nn::GroupReduction,
    /// Optional encoding for the concatenated gate/up projection.
    pub gate_up_affine: Option<WeightQuantization>,
    /// Optional encoding for the down projection.
    pub down_affine: Option<WeightQuantization>,
    /// Optional checkpoint-native IQ encoding for the gate/up projection.
    pub gate_up_iquant: Option<WeightQuantization>,
    /// Optional checkpoint-native IQ encoding for the down projection.
    pub down_iquant: Option<WeightQuantization>,
    /// Whether projections use checkpoint-native block FP8.
    pub native_fp8: bool,
    /// Architecture-declared independent block origins of the gate/up rows.
    pub gate_up_row_layout: oi_kit_inference_nn::LinearRowLayout,
    #[param]
    /// Concatenated gate/up weights shaped `[groups, 2 * intermediate, hidden]`.
    pub gate_up_proj: PhysicalParam<Array>,
    #[param]
    /// Optional ordinary gate/up output bias shaped `[groups, 2 * intermediate]`.
    pub gate_up_proj_bias: PhysicalParam<Option<Array>>,
    #[param]
    /// Gate/up quantization scales.
    pub gate_up_proj_scales: PhysicalParam<Option<Array>>,
    #[param]
    /// Gate/up quantization biases.
    pub gate_up_proj_biases: PhysicalParam<Option<Array>>,
    #[param]
    /// Independent F32 global scales for NVFP4 gate and up rows.
    pub gate_up_proj_global_scale: PhysicalParam<Option<Array>>,
    #[param]
    /// Down weights shaped `[groups, hidden, intermediate]`.
    pub down_proj: PhysicalParam<Array>,
    #[param]
    /// Optional ordinary down output bias shaped `[groups, hidden]`.
    pub down_proj_bias: PhysicalParam<Option<Array>>,
    #[param]
    /// Down quantization scales.
    pub down_proj_scales: PhysicalParam<Option<Array>>,
    #[param]
    /// Down quantization biases.
    pub down_proj_biases: PhysicalParam<Option<Array>>,
    #[param]
    /// Per-expert F32 global scales for NVFP4 down rows.
    pub down_proj_global_scale: PhysicalParam<Option<Array>>,
}

pub(super) type GroupProjectionParams = (
    PhysicalParam<Array>,
    PhysicalParam<Option<Array>>,
    PhysicalParam<Option<Array>>,
);

fn sum_slots(outputs: &Array, coefficients: &Array, stream: &Stream) -> Result<Array, Exception> {
    let weights = coefficients.expand_dims(-1, stream)?;
    sum_axis(outputs.multiply(weights, stream)?, 1, false, stream)
}

impl PackedGatedProductGroups {
    /// Creates an unloaded packed group bank.
    pub fn new(
        group_count: i32,
        hidden_dim: i32,
        intermediate_dim: i32,
        gate_up_affine: Option<WeightQuantization>,
        down_affine: Option<WeightQuantization>,
        projection_biases: [bool; 2],
        stream: &Stream,
    ) -> Result<Self, Exception> {
        Self::new_with_dtype(
            group_count,
            hidden_dim,
            intermediate_dim,
            gate_up_affine,
            down_affine,
            projection_biases,
            Dtype::Float32,
            stream,
        )
    }

    /// Creates an unloaded packed group bank with an explicit dense weight dtype.
    pub fn new_with_dtype(
        group_count: i32,
        hidden_dim: i32,
        intermediate_dim: i32,
        gate_up_affine: Option<WeightQuantization>,
        down_affine: Option<WeightQuantization>,
        projection_biases: [bool; 2],
        dense_dtype: Dtype,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        let (gate_up_affine, gate_up_iquant) = match gate_up_affine {
            Some(iq @ WeightQuantization::GgufIQuant { .. }) => (None, Some(iq)),
            affine => (affine, None),
        };
        let (down_affine, down_iquant) = match down_affine {
            Some(iq @ WeightQuantization::GgufIQuant { .. }) => (None, Some(iq)),
            affine => (affine, None),
        };
        let projection = |out_features: i32,
                          in_features: i32,
                          quantization: Option<WeightQuantization>,
                          iquant: Option<WeightQuantization>|
         -> Result<GroupProjectionParams, Exception> {
            if let Some(iquant) = iquant {
                let (ggml_type, _) = iquant.gguf_iquant().expect("IQ group format");
                let (block_values, block_bytes) = ggml_type
                    .block_and_bytes()
                    .expect("canonical IQ block geometry");
                Ok((
                    PhysicalParam::<Array>::unloaded(
                        &[
                            group_count,
                            out_features,
                            in_features / block_values as i32 * block_bytes as i32,
                        ],
                        Dtype::Uint8,
                        stream,
                    )?,
                    PhysicalParam::new(None),
                    PhysicalParam::new(None),
                ))
            } else if let Some(quantization) = quantization {
                if in_features % quantization.group_size() != 0 {
                    return Err(Exception::custom(format!(
                        "packed group input width {in_features} is not divisible by {quantization:?} group size {}",
                        quantization.group_size(),
                    )));
                }
                Ok((
                    PhysicalParam::<Array>::unloaded(
                        &[
                            group_count,
                            out_features,
                            quantized_packed_dimension(in_features, quantization.bits()),
                        ],
                        Dtype::Uint32,
                        stream,
                    )?,
                    PhysicalParam::<Option<Array>>::unloaded_some(
                        &[
                            group_count,
                            out_features,
                            in_features / quantization.group_size(),
                        ],
                        if matches!(
                            quantization,
                            WeightQuantization::MxFp4 | WeightQuantization::NvFp4
                        ) {
                            Dtype::Uint8
                        } else {
                            Dtype::Float16
                        },
                        stream,
                    )?,
                    if quantization.has_biases() {
                        PhysicalParam::<Option<Array>>::unloaded_some(
                            &[
                                group_count,
                                out_features,
                                in_features / quantization.group_size(),
                            ],
                            Dtype::Float16,
                            stream,
                        )?
                    } else {
                        PhysicalParam::new(None)
                    },
                ))
            } else {
                Ok((
                    PhysicalParam::<Array>::unloaded(
                        &[group_count, out_features, in_features],
                        dense_dtype,
                        stream,
                    )?,
                    PhysicalParam::new(None),
                    PhysicalParam::new(None),
                ))
            }
        };
        let (gate_up_proj, gate_up_proj_scales, gate_up_proj_biases) = projection(
            2 * intermediate_dim,
            hidden_dim,
            gate_up_affine,
            gate_up_iquant,
        )?;
        let (down_proj, down_proj_scales, down_proj_biases) =
            projection(hidden_dim, intermediate_dim, down_affine, down_iquant)?;
        Ok(Self {
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            prepared_decode: prepared::PreparedDecode::default(),
            nvfp4: Default::default(),
            group_count,
            hidden_dim,
            intermediate_dim,
            policy: GatedProductPolicy::ordinary_silu(),
            reduction: oi_kit_inference_nn::GroupReduction::Sum,
            gate_up_affine,
            down_affine,
            gate_up_iquant,
            down_iquant,
            native_fp8: false,
            gate_up_row_layout: if gate_up_affine == Some(WeightQuantization::NvFp4) {
                oi_kit_inference_nn::LinearRowLayout::equal_partitions(2)
                    .map_err(|error| Exception::custom(error.to_string()))?
            } else {
                oi_kit_inference_nn::LinearRowLayout::Contiguous
            },
            gate_up_proj,
            gate_up_proj_bias: if projection_biases[0] {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[group_count, 2 * intermediate_dim],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            gate_up_proj_scales,
            gate_up_proj_biases,
            gate_up_proj_global_scale: if gate_up_affine == Some(WeightQuantization::NvFp4) {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[group_count, 2],
                    Dtype::Float32,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            down_proj,
            down_proj_bias: if projection_biases[1] {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[group_count, hidden_dim],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            down_proj_scales,
            down_proj_biases,
            down_proj_global_scale: if down_affine == Some(WeightQuantization::NvFp4) {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[group_count],
                    Dtype::Float32,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
        })
    }

    /// Selects a validated gated-product equation.
    pub fn with_policy(mut self, policy: GatedProductPolicy) -> Result<Self, Exception> {
        policy
            .validate()
            .map_err(|error| Exception::custom(error.to_string()))?;
        self.policy = policy;
        Ok(self)
    }

    /// Rebuilds projection storage for native block-FP8 group tensors.
    pub fn with_native_fp8(
        mut self,
        format: oi_kit_inference_checkpoint::BlockFp8Format,
        row_layout: oi_kit_inference_nn::LinearRowLayout,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        if format.block_rows != 128 || format.block_columns != 128 {
            return Err(Exception::custom(
                "MLX block-FP8 groups require [128, 128] blocks",
            ));
        }
        let scale_dtype = match format.scale_encoding {
            oi_kit_inference_checkpoint::BlockFp8ScaleEncoding::FloatingPoint => Dtype::Float32,
            oi_kit_inference_checkpoint::BlockFp8ScaleEncoding::Ue8m0 => Dtype::Uint8,
        };
        let ceil128 = |value: i32| (value + 127) / 128;
        let scale_rows = row_layout
            .scale_rows(2 * self.intermediate_dim as usize, 128)
            .map_err(|error| Exception::custom(error.to_string()))?;
        let scale_rows = i32::try_from(scale_rows)
            .map_err(|_| Exception::custom("FP8 row scale count exceeds i32"))?;
        self.gate_up_row_layout = row_layout;
        self.gate_up_proj = PhysicalParam::<Array>::unloaded(
            &[self.group_count, 2 * self.intermediate_dim, self.hidden_dim],
            Dtype::Uint8,
            stream,
        )?;
        self.gate_up_proj_scales = PhysicalParam::<Option<Array>>::unloaded_some(
            &[self.group_count, scale_rows, ceil128(self.hidden_dim)],
            scale_dtype,
            stream,
        )?;
        self.down_proj = PhysicalParam::<Array>::unloaded(
            &[self.group_count, self.hidden_dim, self.intermediate_dim],
            Dtype::Uint8,
            stream,
        )?;
        self.down_proj_scales = PhysicalParam::<Option<Array>>::unloaded_some(
            &[
                self.group_count,
                ceil128(self.hidden_dim),
                ceil128(self.intermediate_dim),
            ],
            scale_dtype,
            stream,
        )?;
        self.native_fp8 = true;
        Ok(self)
    }

    fn forward_chunk(
        &mut self,
        hidden_states: &Array,
        top_k_weights: &Array,
        token_offset: usize,
        total_token_count: usize,
        plan: GroupedSelectionPlan,
        window: PrefillWindow,
        mode: OutputMode,
        observer: &mut Option<&mut dyn NativeGroupedUnitObserver>,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        let num_tokens = hidden_states.dim(0);
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        super::super::prefill_workspace::await_panel(stream)?;
        let column_span = window.column_span;
        let mut packed_rows = GroupedProjectionRows::new(&plan.sorted_group_ids);
        packed_rows.funded_panel = window.funded_panel;
        let mut indexed_gate_up = None;
        if let Some(encoding) = self.gate_up_iquant.filter(|_| !self.native_fp8) {
            indexed_gate_up = try_packed_grouped_projection(
                hidden_states,
                self.gate_up_proj.as_ref(),
                [self.group_count, 2 * self.intermediate_dim, self.hidden_dim],
                encoding,
                &mut packed_rows,
                ProjectionActivation::Indexed(&plan.token_indices),
                stream,
            )?;
        }
        let nvfp4_global = self
            .gate_up_proj_global_scale
            .as_ref()
            .as_ref()
            .filter(|_| !self.native_fp8 && self.gate_up_iquant.is_none());
        let activation = self
            .gate_up_proj_bias
            .as_ref()
            .is_none()
            .then_some(self.policy);
        let dense_gate = super::super::matrix::try_dense_expert_panel(
            hidden_states,
            self.gate_up_proj.as_ref(),
            &mut packed_rows,
            Some(&plan.token_indices),
            activation,
            None,
            stream,
        )?;
        let projection_activation = if dense_gate.is_some() || nvfp4_global.is_some() {
            activation
        } else {
            None
        };
        let gate_up = if let Some(output) = indexed_gate_up.or(dense_gate) {
            output
        } else if let Some(global) = nvfp4_global {
            self.nvfp4[0].grouped_linear(
                hidden_states.clone(),
                self.gate_up_proj.as_ref(),
                self.gate_up_proj_scales
                    .as_ref()
                    .as_ref()
                    .ok_or_else(|| Exception::custom("NVFP4 gate/up block scales are absent"))?,
                global,
                &mut packed_rows,
                Some(&plan.token_indices),
                projection_activation,
                self.gate_up_row_layout,
                None,
                stream,
            )?
        } else {
            let hidden = gather_grouped_rows(hidden_states, &plan, stream)?;
            if self.native_fp8 {
                crate::backend::nn::fp8::grouped_linear_with_row_layout(
                    &hidden,
                    self.gate_up_proj.as_ref(),
                    self.gate_up_proj_scales
                        .as_ref()
                        .as_ref()
                        .expect("native FP8 gate/up scales"),
                    &plan.sorted_group_ids,
                    self.gate_up_row_layout,
                    stream,
                )?
            } else if let Some(iquant) = self.gate_up_iquant {
                let (ggml_type, endian) = iquant.gguf_iquant().expect("IQ group format");
                native_grouped_linear_from_array(
                    &hidden,
                    self.gate_up_proj.as_ref(),
                    &[self.group_count, 2 * self.intermediate_dim, self.hidden_dim],
                    ggml_type,
                    endian,
                    &mut packed_rows,
                    stream,
                )?
            } else if let Some(quantization) = self.gate_up_affine {
                packed_grouped_linear(
                    &hidden,
                    self.gate_up_proj.as_ref(),
                    self.gate_up_proj_scales
                        .as_ref()
                        .as_ref()
                        .expect("quantized gate/up scales"),
                    self.gate_up_proj_biases.as_ref().as_ref(),
                    &plan.sorted_group_ids,
                    quantization,
                    stream,
                )?
            } else {
                grouped_matmul(
                    &hidden,
                    &self.gate_up_proj.as_ref().swap_axes(-1, -2, stream)?,
                    &plan.sorted_group_ids,
                    true,
                    stream,
                )?
            }
        };
        let gate_up = match self.gate_up_proj_bias.as_ref() {
            Some(bias) => {
                gate_up.add(bias.take_axis(&plan.sorted_group_ids, 0, stream)?, stream)?
            }
            None => gate_up,
        };
        let mut packed_down = None;
        if let (Some(encoding), Some((gate, up))) =
            (self.down_iquant, self.ordered_projection_softcaps())
        {
            if projection_activation.is_none() && observer.is_none() {
                packed_down = try_packed_grouped_projection(
                    &gate_up,
                    self.down_proj.as_ref(),
                    [self.group_count, self.hidden_dim, self.intermediate_dim],
                    encoding,
                    &mut packed_rows,
                    ProjectionActivation::Softcapped { gate, up },
                    stream,
                )?;
            }
        }
        let output = if let Some(output) = packed_down {
            // Large packed activations have completed. Release the paired
            // projections before submitting the down projection and token sum.
            drop(gate_up);
            output
        } else {
            let activated = if projection_activation.is_some() {
                gate_up
            } else {
                let gate = gate_up.try_index_device((.., ..self.intermediate_dim), stream)?;
                let up = gate_up.try_index_device((.., self.intermediate_dim..), stream)?;
                super::super::layers::gated_product(gate, up, self.policy, stream)?
            };
            let activated = observe_units(
                activated,
                &plan,
                top_k_weights,
                token_offset,
                total_token_count,
                self.group_count as usize,
                observer,
            )?;
            let column_sum = column_span.map(|columns| super::selection::RoutedColumnSum {
                plan: &plan,
                weights: top_k_weights,
                columns,
            });
            if let Some(output) = super::super::matrix::try_dense_expert_panel(
                &activated,
                self.down_proj.as_ref(),
                &mut packed_rows,
                None,
                None,
                column_sum.as_ref(),
                stream,
            )? {
                if column_sum.is_some() {
                    return Ok(output);
                }
                output
            } else if self.native_fp8 {
                crate::backend::nn::fp8::grouped_linear(
                    &activated,
                    self.down_proj.as_ref(),
                    self.down_proj_scales
                        .as_ref()
                        .as_ref()
                        .expect("native FP8 down scales"),
                    &plan.sorted_group_ids,
                    stream,
                )?
            } else if let Some(iquant) = self.down_iquant {
                let (ggml_type, endian) = iquant.gguf_iquant().expect("IQ group format");
                native_grouped_linear_from_array(
                    &activated,
                    self.down_proj.as_ref(),
                    &[self.group_count, self.hidden_dim, self.intermediate_dim],
                    ggml_type,
                    endian,
                    &mut packed_rows,
                    stream,
                )?
            } else if let Some(global) = self.down_proj_global_scale.as_ref() {
                let output = self.nvfp4[1].grouped_linear(
                    activated,
                    self.down_proj.as_ref(),
                    self.down_proj_scales
                        .as_ref()
                        .as_ref()
                        .ok_or_else(|| Exception::custom("NVFP4 down block scales are absent"))?,
                    global,
                    &mut packed_rows,
                    None,
                    None,
                    oi_kit_inference_nn::LinearRowLayout::Contiguous,
                    column_sum,
                    stream,
                )?;
                if column_span.is_some() {
                    return Ok(output);
                }
                output
            } else if let Some(quantization) = self.down_affine {
                packed_grouped_linear(
                    &activated,
                    self.down_proj.as_ref(),
                    self.down_proj_scales
                        .as_ref()
                        .as_ref()
                        .expect("quantized down scales"),
                    self.down_proj_biases.as_ref().as_ref(),
                    &plan.sorted_group_ids,
                    quantization,
                    stream,
                )?
            } else {
                grouped_matmul(
                    &activated,
                    &self.down_proj.as_ref().swap_axes(-1, -2, stream)?,
                    &plan.sorted_group_ids,
                    true,
                    stream,
                )?
            }
        };
        let output = match self.down_proj_bias.as_ref() {
            Some(bias) if mode != OutputMode::UncombinedPartial => {
                output.add(bias.take_axis(&plan.sorted_group_ids, 0, stream)?, stream)?
            }
            _ => output,
        };
        match mode {
            OutputMode::Combined => weighted_group_sum(
                output,
                top_k_weights,
                &plan,
                num_tokens,
                self.reduction,
                stream,
            ),
            OutputMode::Uncombined | OutputMode::UncombinedPartial => {
                restore_grouped_slots(output, &plan, num_tokens, top_k_weights.dim(-1), stream)
            }
        }
    }

    /// Evaluates selected groups and reduces selection outputs back to source tokens.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        self.forward_with_unit_observer(hidden_states, top_k_index, top_k_weights, stream, None)
    }

    /// Executes with borrowed sparse unit evidence and in-place semantic intervention.
    pub(crate) fn forward_with_unit_observer(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        stream: &Stream,
        observer: Option<&mut dyn NativeGroupedUnitObserver>,
    ) -> Result<Array, Exception> {
        self.forward_mode(
            hidden_states,
            top_k_index,
            top_k_weights,
            stream,
            OutputMode::Combined,
            observer,
        )
    }

    /// Retains complete expert outputs in original token/selection-slot order.
    pub(crate) fn forward_uncombined(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        stream: &Stream,
        observer: Option<&mut dyn NativeGroupedUnitObserver>,
    ) -> Result<Array, Exception> {
        self.forward_mode(
            hidden_states,
            top_k_index,
            top_k_weights,
            stream,
            OutputMode::Uncombined,
            observer,
        )
    }

    /// Accumulates already transformed, complete per-slot expert outputs.
    pub(crate) fn combine_outputs(
        &self,
        outputs: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        if outputs.ndim() != 3
            || top_k_index.ndim() != 2
            || top_k_index.shape() != top_k_weights.shape()
            || outputs.dim(0) != top_k_index.dim(0)
            || outputs.dim(1) != top_k_index.dim(1)
            || outputs.dim(2) != self.hidden_dim
        {
            return Err(Exception::custom(
                "uncombined grouped output geometry mismatch",
            ));
        }
        if self.reduction == oi_kit_inference_nn::GroupReduction::Sum {
            return sum_slots(outputs, top_k_weights, stream);
        }
        let plan = topk_group_plan(top_k_index, stream)?;
        let sorted = outputs.reshape(&[-1, self.hidden_dim], stream)?.take_axis(
            &plan.selection_indices,
            0,
            stream,
        )?;
        weighted_group_sum(
            sorted,
            top_k_weights,
            &plan,
            outputs.dim(0),
            self.reduction,
            stream,
        )
    }

    fn ordered_projection_softcaps(&self) -> Option<(f32, f32)> {
        let (gate, up) = self.policy.softcaps()?;
        (!self.native_fp8
            && GatedProductPolicy::softcapped_silu_ordered_f32(gate, up).ok() == Some(self.policy))
        .then_some((gate, up))
    }

    /// Both projections can share the bounded, sorted BF16 workspace at
    /// this many selections. Smaller tail chunks fit the ordinary budget.
    fn fuses_expert_panels(&self, selections: i32) -> bool {
        use super::super::matrix::uses_expert_panel;
        self.gate_up_proj_bias.as_ref().is_none()
            && self.down_proj_bias.as_ref().is_none()
            && [self.gate_up_proj.as_ref(), self.down_proj.as_ref()]
                .iter()
                .zip(&self.nvfp4)
                .all(|(weight, decoder)| {
                    weight.dtype() == Dtype::Bfloat16
                        || (weight.dtype() == Dtype::Uint32 && decoder.outer_factor)
                })
            && uses_expert_panel(
                self.group_count,
                selections,
                self.hidden_dim,
                2 * self.intermediate_dim,
            )
            && uses_expert_panel(
                self.group_count,
                selections,
                self.intermediate_dim,
                self.hidden_dim,
            )
    }

    /// Size one sorted batch from the intermediate arrays its projections retain.
    fn prefill_window(
        &self,
        hidden_states: &Array,
        weights: &Array,
        combined: bool,
        stream: &Stream,
    ) -> Result<PrefillWindow, Exception> {
        if hidden_states.dim(0) <= GROUPED_PROJECTION_CHUNK_THRESHOLD {
            return Ok(PrefillWindow::full(GROUPED_PROJECTION_CHUNK_TOKENS));
        }
        let routed_bf16 = hidden_states.dtype() == Dtype::Bfloat16
            && (self.gate_up_proj.as_ref().dtype() == Dtype::Bfloat16
                || self.nvfp4[0].outer_factor)
            && (self.down_proj.as_ref().dtype() == Dtype::Bfloat16 || self.nvfp4[1].outer_factor);
        let packed_routed = self.gate_up_proj.as_ref().dtype() == Dtype::Uint8
            && self.down_proj.as_ref().dtype() == Dtype::Uint8
            && [self.gate_up_iquant, self.down_iquant]
                .into_iter()
                .all(|format| format.and_then(packed_routed_encoding).is_some());
        if !(packed_routed || (cfg!(feature = "metal") && routed_bf16))
            || !crate::native_quantization::uses_metal_device(stream.get_device()?.get_type()?)
        {
            return Ok(PrefillWindow::full(GROUPED_PROJECTION_CHUNK_TOKENS));
        }
        let hidden = self.hidden_dim as usize;
        let middle = self.intermediate_dim as usize;
        let slots = weights.dim(1);
        let compact = routed_bf16
            && super::super::gated_arithmetic::bf16_lookup_softcaps(self.policy).is_some()
            && [
                self.gate_up_proj_bias.as_ref(),
                self.down_proj_bias.as_ref(),
            ]
            .into_iter()
            .flatten()
            .all(|bias| bias.dtype() == Dtype::Bfloat16);
        // Ordinary batches gather the input, both gate/up projections, the
        // activated rows and the down projection for each selected slot.
        let element_bytes = if compact {
            size_of::<u16>()
        } else {
            size_of::<f32>()
        };
        let standard_bytes = (2 * hidden + 3 * middle)
            .saturating_mul(slots as usize)
            .saturating_mul(element_bytes);
        let Some(fitting) = GROUPED_PREFILL_WORK_BYTES.checked_div(standard_bytes) else {
            return Ok(PrefillWindow::full(GROUPED_PROJECTION_CHUNK_TOKENS));
        };
        let ordinary = fitting.clamp(
            GROUPED_PROJECTION_CHUNK_TOKENS as usize,
            if routed_bf16 && !compact { 256 } else { 512 },
        ) as i32;
        if !combined
            || self.reduction != oi_kit_inference_nn::GroupReduction::Sum
            || super::selection::routed_sum_dtype(
                slots,
                self.hidden_dim,
                hidden_states.dtype(),
                weights.dtype(),
            )
            .is_none()
        {
            return Ok(PrefillWindow::full(ordinary));
        }
        // Check fusion at the ordinary window size. Shorter tails always
        // fit the ordinary budget, even if they select a different kernel.
        let selections = ordinary.saturating_mul(slots);
        let route_metadata = size_of::<[i32; 8]>();
        let token_sum = hidden * size_of::<f32>();
        let (bytes, limit) = if compact && self.fuses_expert_panels(selections) {
            let packed_width = |width: usize| width.div_ceil(256) * 256;
            let columns = ((hidden.div_ceil(4)).div_ceil(16) * 16).min(hidden);
            // Column strips consume the same sorted activation pairs. Size the
            // sort domain from the largest live phase, including the token sum.
            let gate = packed_width(hidden) * 2 + slots as usize * middle * 2;
            let pack = slots as usize * (middle + packed_width(middle)) * 2;
            let down = slots as usize * (packed_width(middle) + columns) * 2 + token_sum;
            let per_token = gate.max(pack).max(down) + slots as usize * route_metadata;
            let full_panel_bytes = slots as usize
                * ((hidden + middle + packed_width(middle)) * 2 + route_metadata)
                + token_sum
                + packed_width(hidden) * 2;
            // The flattened permutation and group descriptors use i32 rows.
            let max_tokens = (i32::MAX / slots) as usize;
            let tokens = (hidden_states.dim(0) as usize).min(max_tokens);
            let required = full_panel_bytes.saturating_mul(tokens);
            let budget = GROUPED_PREFILL_WORK_BYTES;
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            let budget = if required > budget {
                budget.saturating_add(super::super::prefill_workspace::reserve_extra(
                    stream,
                    required - budget,
                ))
            } else {
                budget
            };
            if required <= budget {
                return Ok(PrefillWindow {
                    funded_panel: required > GROUPED_PREFILL_WORK_BYTES,
                    ..PrefillWindow::full(tokens as i32)
                });
            }
            let strip_tokens = ((budget - BATCHED_ROUTE_PLAN_BYTES) / per_token).min(max_tokens);
            let full_panel_tokens = (budget / full_panel_bytes).max(ordinary as usize);
            if hidden_states.dim(0) as usize > full_panel_tokens
                && strip_tokens > full_panel_tokens
                && columns < hidden
            {
                return Ok(PrefillWindow {
                    column_span: Some(columns as i32),
                    ..PrefillWindow::full(strip_tokens as i32)
                });
            }
            return Ok(PrefillWindow {
                funded_panel: budget > GROUPED_PREFILL_WORK_BYTES,
                ..PrefillWindow::full(full_panel_tokens.min(max_tokens) as i32)
            });
        } else if packed_routed
            && hidden_states.dtype() == Dtype::Float32
            && self.gate_up_proj_bias.as_ref().is_none()
            && self.down_proj_bias.as_ref().is_none()
            && self.ordered_projection_softcaps().is_some()
        {
            // Each packed activation has 32 codes, an FP32 scale and an i32 sum.
            let q8_bytes =
                |width: usize| width.div_ceil(32) * (32 + size_of::<f32>() + size_of::<i32>());
            let settles = (selections as usize).saturating_mul(middle * size_of::<f32>())
                > super::super::gated_arithmetic::MAX_LAZY_EXPERT_ACTIVATION_BYTES;
            let live_fp32 = if settles {
                (2 * middle).max(hidden)
            } else {
                2 * middle + hidden
            };
            let route = live_fp32 * size_of::<f32>() + q8_bytes(middle) + route_metadata;
            (q8_bytes(hidden) + slots as usize * route + token_sum, 512)
        } else {
            return Ok(PrefillWindow::full(ordinary));
        };
        Ok(PrefillWindow::full(ordinary.max(
            (GROUPED_PREFILL_WORK_BYTES / bytes).min(limit) as i32,
        )))
    }

    fn forward_mode(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        stream: &Stream,
        mode: OutputMode,
        mut observer: Option<&mut dyn NativeGroupedUnitObserver>,
    ) -> Result<Array, Exception> {
        if hidden_states.ndim() != 2
            || top_k_index.ndim() != 2
            || top_k_weights.shape() != top_k_index.shape()
            || hidden_states.dim(0) != top_k_index.dim(0)
        {
            return Err(Exception::custom(
                "grouped projection token and selection axes differ",
            ));
        }
        let num_tokens = hidden_states.dim(0);
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if mode == OutputMode::Combined && num_tokens == 1 && observer.is_none() {
            if let Some(output) =
                self.try_prepared_decode(hidden_states, top_k_index, top_k_weights, stream)?
            {
                return Ok(output);
            }
        }
        let prefill = self.prefill_window(
            hidden_states,
            top_k_weights,
            mode == OutputMode::Combined && observer.is_none(),
            stream,
        )?;
        let chunk_tokens = prefill.tokens;
        let column_span = prefill.column_span;
        let submit_funded_panel = |output: Array| -> Result<Array, Exception> {
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            if prefill.funded_panel {
                super::super::prefill_workspace::submit_panel(&output, stream)?;
            }
            Ok(output)
        };
        if num_tokens <= GROUPED_PROJECTION_CHUNK_THRESHOLD.max(chunk_tokens) {
            return self
                .forward_chunk(
                    hidden_states,
                    top_k_weights,
                    0,
                    num_tokens as usize,
                    topk_group_plan(top_k_index, stream)?,
                    prefill,
                    mode,
                    &mut observer,
                    stream,
                )
                .and_then(submit_funded_panel);
        }
        let window = if column_span.is_some() {
            // Balance the domains so the final one retains expert reuse.
            let count = 1 + (num_tokens - 1) / chunk_tokens;
            1 + (num_tokens - 1) / count
        } else {
            chunk_tokens
        };
        // The sort keys and permutation have their own bounded batch. A
        // projection can consume its domain in several much smaller strips.
        let plan_windows = if column_span.is_some() {
            (BATCHED_ROUTE_PLAN_BYTES / (window as usize * top_k_index.dim(1) as usize * 16)).max(1)
                as i32
        } else {
            1
        };
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < num_tokens {
            let batch_end = start
                .saturating_add(window.saturating_mul(plan_windows))
                .min(num_tokens);
            let ids = top_k_index.try_index_device((start..batch_end, ..), stream)?;
            for plan in super::super::grouping::plan_selection_windows(&ids, window, stream)? {
                let end = start.saturating_add(window).min(batch_end);
                outputs.push(
                    self.forward_chunk(
                        &hidden_states.try_index_device((start..end, ..), stream)?,
                        &top_k_weights.try_index_device((start..end, ..), stream)?,
                        start as usize,
                        num_tokens as usize,
                        plan,
                        prefill,
                        mode,
                        &mut observer,
                        stream,
                    )
                    .and_then(submit_funded_panel)?,
                );
                start = end;
            }
        }
        concatenate_axis(&outputs, 0, stream)
    }

    /// Keeps replicated down bias separate from unweighted per-expert partials.
    pub(crate) fn forward_uncombined_tensor_parallel(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        partitions: usize,
        stream: &Stream,
        observer: Option<&mut dyn NativeGroupedUnitObserver>,
    ) -> Result<TensorParallelGroupedOutput<Array>, Exception> {
        if partitions == 0 {
            return Err(Exception::custom(
                "tensor-parallel partition count must be positive",
            ));
        }
        let output = self.forward_mode(
            hidden_states,
            top_k_index,
            top_k_weights,
            stream,
            OutputMode::UncombinedPartial,
            observer,
        )?;
        let bias = self
            .down_proj_bias
            .as_ref()
            .as_ref()
            .map(|bias| bias.take_axis(top_k_index, 0, stream))
            .transpose()?;
        Ok(TensorParallelGroupedOutput::new(output, bias))
    }

    /// Separates the rank-local projection contribution from replicated grouped
    /// down bias so the latter can be added literally once after all-sum.
    pub fn forward_tensor_parallel(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        partitions: usize,
        stream: &Stream,
    ) -> Result<TensorParallelGroupedOutput<Array>, Exception> {
        self.forward_tensor_parallel_with_unit_observer(
            hidden_states,
            top_k_index,
            top_k_weights,
            partitions,
            stream,
            None,
        )
    }

    /// Keeps down-bias placement while modifying selected rank-local units.
    pub(crate) fn forward_tensor_parallel_with_unit_observer(
        &mut self,
        hidden_states: &Array,
        top_k_index: &Array,
        top_k_weights: &Array,
        partitions: usize,
        stream: &Stream,
        observer: Option<&mut dyn NativeGroupedUnitObserver>,
    ) -> Result<TensorParallelGroupedOutput<Array>, Exception> {
        if partitions == 0 {
            return Err(Exception::custom(
                "tensor-parallel partition count must be positive",
            ));
        }
        let output = self.forward_with_unit_observer(
            hidden_states,
            top_k_index,
            top_k_weights,
            stream,
            observer,
        )?;
        let Some(bias) = self.down_proj_bias.as_ref() else {
            return Ok(TensorParallelGroupedOutput::new(output, None));
        };
        let plan = topk_group_plan(top_k_index, stream)?;
        let selected_bias = bias.take_axis(&plan.sorted_group_ids, 0, stream)?;
        let bias = weighted_group_sum(
            selected_bias,
            top_k_weights,
            &plan,
            hidden_states.dim(0),
            self.reduction,
            stream,
        )?;
        Ok(TensorParallelGroupedOutput::new(
            output.subtract(&bias, stream)?,
            Some(bias),
        ))
    }
}
