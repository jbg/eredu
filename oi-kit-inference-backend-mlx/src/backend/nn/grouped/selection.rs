use super::*;
use oi_kit_inference_nn::{GroupSelectionOrder, RoutingArithmetic, RoutingPrecision};

mod intervention;
mod partition;

/// Single score rows whose partition fits one SIMD group’s bounded shared storage.
pub(in crate::backend::nn) fn cooperative_partition(rows: u64, width: u64) -> bool {
    rows == 1 && (64..=256).contains(&width) && width.is_multiple_of(32)
}

/// Selector score transform used before top-k group selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum TopKGroupScoring {
    /// Softmax scores before top-k selection.
    Softmax,
    /// Select raw logits first, then softmax only the selected entries.
    SelectedSoftmax,
    /// Sigmoid selector scores.
    Sigmoid,
    /// Square-root softplus selector scores.
    SqrtSoftplus,
}

impl TopKGroupScoring {
    fn requires_fp32(self) -> bool {
        matches!(self, Self::Sigmoid | Self::SqrtSoftplus)
    }

    fn apply(self, logits: Array, stream: &Stream) -> Result<Array, Exception> {
        match self {
            Self::Softmax => softmax_axis(logits, -1, true, stream),
            Self::SelectedSoftmax => Ok(logits),
            Self::Sigmoid => super::super::layers::sigmoid(logits, stream),
            Self::SqrtSoftplus => super::super::layers::softplus(logits, stream)?.sqrt(stream),
        }
    }
}

/// Configuration for reusable top-k grouped selection.
#[derive(Debug, Clone, Copy)]
pub struct TopKGroupSelectorConfig {
    /// Number of selected groups per token.
    top_k: i32,
    /// Total number of selectable groups.
    group_count: i32,
    /// Hidden dimension consumed by the selector projection.
    hidden_size: i32,
    /// Score transform to apply to selector logits.
    score_function: TopKGroupScoring,
    /// Whether selected top-k weights are normalized after gathering.
    norm_topk_prob: bool,
    /// Optional epsilon added to the normalization denominator.
    normalization_epsilon: f32,
    /// Final multiplier applied to gathered selection weights.
    coefficient_scale: f32,
    /// Number of selection groups.
    n_group: i32,
    /// Number of selection groups selected before group top-k.
    topk_group: i32,
    /// Whether to allocate an ordinary per-group projection output bias.
    projection_bias: bool,
    /// Whether to allocate a selection-only group score correction bias.
    score_correction_bias: bool,
    /// Optional epsilon for weightless RMS normalization before projection.
    input_rms_epsilon: Option<f32>,
    /// Whether normalized inputs receive an additional inverse-sqrt-width scale.
    input_inverse_sqrt_dimensions: bool,
    /// Whether to allocate learned per-group selection multipliers.
    learned_coefficient_scale: bool,
    order: GroupSelectionOrder,
    arithmetic: RoutingArithmetic,
    ordered_f32_routing: bool,
    logit_scale: f32,
}

impl TopKGroupSelectorConfig {
    pub(crate) fn with_order(mut self, order: GroupSelectionOrder) -> Self {
        self.order = order;
        self
    }

    pub(crate) fn with_logit_scale(mut self, scale: f32) -> Self {
        self.logit_scale = scale;
        self
    }

    pub(crate) fn with_arithmetic(mut self, arithmetic: RoutingArithmetic) -> Self {
        self.arithmetic = arithmetic;
        self
    }

    pub(crate) fn with_ordered_f32_routing(mut self, enabled: bool) -> Self {
        self.ordered_f32_routing = enabled;
        self
    }

    /// Creates and validates a complete grouped-selector configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        top_k: i32,
        group_count: i32,
        hidden_size: i32,
        score_function: TopKGroupScoring,
        norm_topk_prob: bool,
        normalization_epsilon: f32,
        coefficient_scale: f32,
        n_group: i32,
        topk_group: i32,
        projection_bias: bool,
        score_correction_bias: bool,
        input_rms_epsilon: Option<f32>,
        input_inverse_sqrt_dimensions: bool,
        learned_coefficient_scale: bool,
    ) -> Result<Self, Exception> {
        if top_k <= 0 || group_count <= 0 || top_k > group_count || hidden_size <= 0 {
            return Err(Exception::custom(
                "grouped selector requires positive dimensions and top_k no larger than group_count",
            ));
        }
        if n_group <= 0 || topk_group <= 0 || topk_group > n_group || group_count % n_group != 0 {
            return Err(Exception::custom(
                "grouped selector partitions must divide group_count and select a non-empty subset",
            ));
        }
        if !normalization_epsilon.is_finite()
            || normalization_epsilon < 0.0
            || !coefficient_scale.is_finite()
            || input_rms_epsilon.is_some_and(|epsilon| !epsilon.is_finite() || epsilon < 0.0)
        {
            return Err(Exception::custom(
                "grouped selector scaling values must be finite and epsilons non-negative",
            ));
        }
        Ok(Self {
            order: GroupSelectionOrder::Ranked,
            logit_scale: 1.0,
            ordered_f32_routing: false,
            arithmetic: RoutingArithmetic::uniform(if score_function.requires_fp32() {
                RoutingPrecision::Float32
            } else {
                RoutingPrecision::Preserve
            }),
            top_k,
            group_count,
            hidden_size,
            score_function,
            norm_topk_prob,
            normalization_epsilon,
            coefficient_scale,
            n_group,
            topk_group,
            projection_bias,
            score_correction_bias,
            input_rms_epsilon,
            input_inverse_sqrt_dimensions,
            learned_coefficient_scale,
        })
    }
}

/// Reusable top-k grouped selector.
#[derive(Debug, Clone, PhysicalParameters)]
#[module(root = crate)]
pub struct TopKGroupSelector {
    /// Number of selected groups per token.
    pub(crate) top_k: i32,
    /// Total number of selectable groups.
    pub(crate) group_count: i32,
    /// Logical input width of the selector projection.
    pub(crate) input_dims: i32,
    /// Selector score transform.
    pub(crate) score_function: TopKGroupScoring,
    /// Whether selected probabilities are normalized.
    pub(crate) norm_topk_prob: bool,
    /// Optional epsilon added to the normalization denominator.
    pub(crate) normalization_epsilon: f32,
    /// Final multiplier applied to selection weights.
    pub(crate) coefficient_scale: f32,
    order: GroupSelectionOrder,
    arithmetic: RoutingArithmetic,
    ordered_f32_routing: bool,
    logit_scale: f32,
    /// Number of selection groups.
    pub(crate) n_group: i32,
    /// Number of selected partitions.
    pub(crate) topk_group: i32,
    #[param]
    /// Selector projection weight.
    pub(crate) weight: PhysicalParam<Array>,
    #[param]
    /// Optional ordinary projection output bias applied to selector logits.
    pub(crate) bias: PhysicalParam<Option<Array>>,
    #[param]
    /// Optional affine scales for a packed selector projection.
    pub(crate) scales: PhysicalParam<Option<Array>>,
    #[param]
    /// Optional affine biases for a packed selector projection.
    pub(crate) biases: PhysicalParam<Option<Array>>,
    #[param]
    /// Optional score correction bias used only when choosing groups.
    pub(crate) e_score_correction_bias: PhysicalParam<Option<Array>>,
    #[param]
    /// Optional learned feature scale applied to RMS-normalized inputs.
    pub(crate) input_scale: PhysicalParam<Option<Array>>,
    #[param]
    /// Optional learned multiplier gathered for each selected group.
    pub(crate) learned_coefficient_scale: PhysicalParam<Option<Array>>,
    /// Optional selector-input RMS epsilon.
    pub(crate) input_rms_epsilon: Option<f32>,
    /// Whether normalized selector inputs are divided by the square root of width.
    pub(crate) input_inverse_sqrt_dimensions: bool,
    /// Affine group size, or zero for a dense selector.
    pub(crate) group_size: i32,
    /// Affine bit width, or zero for a dense selector.
    pub(crate) bits: i32,
    /// Packed quantization encoding.
    pub(crate) mode: QuantizationMode,
    /// Checkpoint-native GGML encoding and byte order.
    pub(crate) iquant: Option<WeightQuantization>,
}

/// Selected group ids plus the score and weight arrays produced by a top-k selector.
pub struct GroupSelectionOutput {
    /// Selected group ids with shape `[tokens, top_k]`.
    pub(crate) indices: Array,
    /// Selector probabilities or scores gathered at the selected ids.
    pub(crate) scores: Array,
    /// Final selection weights after optional normalization/scaling.
    pub(crate) weights: Array,
}

impl TopKGroupSelector {
    /// Creates an unloaded dense or affine-packed selector.
    pub fn new_with_quantization(
        config: TopKGroupSelectorConfig,
        quantization: Option<WeightQuantization>,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        Self::new_with_quantization_and_dtype(config, quantization, Dtype::Float32, stream)
    }

    /// Creates an unloaded dense or affine-packed selector with an explicit dense dtype.
    pub fn new_with_quantization_and_dtype(
        config: TopKGroupSelectorConfig,
        quantization: Option<WeightQuantization>,
        dense_dtype: Dtype,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        if let Some(quantization) = quantization {
            if config.hidden_size <= 0 || config.hidden_size % quantization.group_size() != 0 {
                return Err(Exception::custom(format!(
                    "affine selector hidden dimension {} is not divisible by group size {}",
                    config.hidden_size,
                    quantization.group_size()
                )));
            }
        }
        let affine = quantization.filter(|q| !matches!(q, WeightQuantization::GgufIQuant { .. }));
        let mode = affine
            .map(crate::backend::runtime::checkpoint::quantization::mlx_quantization_mode)
            .transpose()
            .map_err(|error| Exception::custom(error.to_string()))?
            .unwrap_or(QuantizationMode::Affine);
        Ok(Self {
            order: config.order,
            top_k: config.top_k,
            group_count: config.group_count,
            input_dims: config.hidden_size,
            score_function: config.score_function,
            norm_topk_prob: config.norm_topk_prob,
            normalization_epsilon: config.normalization_epsilon,
            coefficient_scale: config.coefficient_scale,
            arithmetic: config.arithmetic,
            ordered_f32_routing: config.ordered_f32_routing,
            logit_scale: config.logit_scale,
            n_group: config.n_group,
            topk_group: config.topk_group,
            weight: match quantization {
                Some(WeightQuantization::GgufIQuant { ggml_type, .. }) => {
                    let (block_values, block_bytes) =
                        ggml_type.block_and_bytes().map_err(|_| {
                            Exception::custom(format!(
                                "{ggml_type:?} has no native selector block geometry"
                            ))
                        })?;
                    PhysicalParam::<Array>::unloaded(
                        &[
                            config.group_count,
                            config.hidden_size / block_values as i32 * block_bytes as i32,
                        ],
                        Dtype::Uint8,
                        stream,
                    )?
                }
                Some(quantization) => PhysicalParam::<Array>::unloaded(
                    &[
                        config.group_count,
                        quantized_packed_dimension(config.hidden_size, quantization.bits()),
                    ],
                    Dtype::Uint32,
                    stream,
                )?,
                None => PhysicalParam::<Array>::unloaded(
                    &[config.group_count, config.hidden_size],
                    dense_dtype,
                    stream,
                )?,
            },
            bias: if config.projection_bias {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[config.group_count],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            scales: if let Some(quantization) = affine {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[
                        config.group_count,
                        config.hidden_size / quantization.group_size(),
                    ],
                    if quantization == WeightQuantization::MxFp4 {
                        Dtype::Uint8
                    } else {
                        Dtype::Float16
                    },
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            biases: if let Some(quantization) = affine.filter(|q| q.has_biases()) {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[
                        config.group_count,
                        config.hidden_size / quantization.group_size(),
                    ],
                    Dtype::Float16,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            e_score_correction_bias: if config.score_correction_bias {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[config.group_count],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            input_scale: if config.input_rms_epsilon.is_some() {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[config.hidden_size],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            learned_coefficient_scale: if config.learned_coefficient_scale {
                PhysicalParam::<Option<Array>>::unloaded_some(
                    &[config.group_count],
                    dense_dtype,
                    stream,
                )?
            } else {
                PhysicalParam::new(None)
            },
            input_rms_epsilon: config.input_rms_epsilon,
            input_inverse_sqrt_dimensions: config.input_inverse_sqrt_dimensions,
            group_size: affine.map_or(0, WeightQuantization::group_size),
            bits: affine.map_or(0, WeightQuantization::bits),
            mode,
            iquant: quantization.filter(|q| matches!(q, WeightQuantization::GgufIQuant { .. })),
        })
    }

    pub(crate) fn supports_selection_replay(&self, input: &Array) -> bool {
        let dtype = input.dtype();
        let ordered = self.ordered_f32_routing && dtype == Dtype::Float32;
        let narrow = !self.ordered_f32_routing
            && dtype == Dtype::Bfloat16
            && self.arithmetic.projection == RoutingPrecision::Float32;
        (ordered || narrow)
            && self.input_rms_epsilon.is_none()
            && self.n_group == 1
            && self.topk_group == 1
            && self.top_k <= 16
            && self.group_count <= 1024
            && self.weight.as_ref().dtype() == dtype
            && input.shape() == [1, self.input_dims]
    }

    /// Returns selected ids, pre-normalization selected scores, and final selection weights.
    pub fn select_with_selection_bias(
        &mut self,
        hidden_states: &Array,
        selection_bias: Option<&Array>,
        stream: &Stream,
    ) -> Result<GroupSelectionOutput, Exception> {
        let logits = self.project_logits(hidden_states, stream)?;
        let scores = self.apply_scores(logits, hidden_states.dtype(), stream)?;
        let mut scores_for_choice = scores.clone();
        if let Some(bias) = self.e_score_correction_bias.as_ref() {
            scores_for_choice = scores_for_choice.add(bias, stream)?;
        }
        if let Some(bias) = selection_bias {
            scores_for_choice = scores_for_choice.add(bias, stream)?;
        }

        let top_k_index = self.topk_indices(&scores_for_choice, stream)?;
        let mut output = if let Some((selected, weights)) =
            self.ordered_coefficients(&scores, &top_k_index, stream)?
        {
            GroupSelectionOutput {
                indices: top_k_index,
                scores: selected,
                weights,
            }
        } else {
            self.weights_for_indices(&scores, top_k_index, stream)?
        };
        output.weights = output.weights.as_dtype(
            routing_dtype(
                self.arithmetic.coefficients,
                hidden_states.dtype(),
                output.weights.dtype(),
            ),
            stream,
        )?;
        Ok(output)
    }

    /// Returns caller-selected ids, their raw transformed scores, and final
    /// normalized/scaled selection weights.
    pub fn select_indices(
        &mut self,
        hidden_states: &Array,
        group_indices: &Array,
        stream: &Stream,
    ) -> Result<GroupSelectionOutput, Exception> {
        let logits = self.project_logits(hidden_states, stream)?;
        let scores = self.apply_scores(logits, hidden_states.dtype(), stream)?;
        let group_indices = group_indices.reshape(&[-1, self.top_k], stream)?;
        let mut output = self.weights_for_indices(&scores, group_indices, stream)?;
        output.weights = output.weights.as_dtype(
            routing_dtype(
                self.arithmetic.coefficients,
                hidden_states.dtype(),
                output.weights.dtype(),
            ),
            stream,
        )?;
        Ok(output)
    }

    fn apply_scores(
        &self,
        logits: Array,
        input_dtype: Dtype,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        if self.ordered_f32_routing {
            return ordered_routing_op(logits, stream, |input, stream| {
                use oi_kit_inference_nn::{arithmetic::ScalarF32Activation, Tensor};
                crate::MlxTensor::scalar_f32_activation(input, ScalarF32Activation::Sigmoid, stream)
            });
        }
        self.score_function.apply(
            logits.as_dtype(
                routing_dtype(self.arithmetic.scores, input_dtype, logits.dtype()),
                stream,
            )?,
            stream,
        )
    }

    fn project_logits(&self, hidden_states: &Array, stream: &Stream) -> Result<Array, Exception> {
        let flat = self.transform_input(hidden_states, stream)?;
        let floating = matches!(
            self.weight.as_ref().dtype(),
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        );
        let logits = if let Some(iquant) = self.iquant.filter(|_| !floating) {
            let (ggml_type, endian) = iquant.gguf_iquant().expect("IQ selector format");
            NativeQuantizedTensor::from_iq_array(
                self.weight.value.clone(),
                &[self.group_count, self.input_dims],
                ggml_type,
                endian,
            )?
            .linear(&flat, true, stream)?
        } else if let Some(scales) = self.scales.as_ref().as_ref().filter(|_| !floating) {
            let input = if self.arithmetic.projection == RoutingPrecision::Float32 {
                flat.as_dtype(Dtype::Float32, stream)?
            } else {
                flat
            };
            quantized_matmul_with_mode(
                &input,
                self.weight.as_ref(),
                scales,
                self.biases.as_ref().as_ref(),
                true,
                self.group_size,
                self.bits,
                self.mode,
                stream,
            )?
        } else if self.ordered_f32_routing {
            ordered_router_projection(&flat, self.weight.as_ref(), stream)?
        } else if self.arithmetic.projection == RoutingPrecision::Float32 {
            float32_router_projection(&flat, self.weight.as_ref(), stream)?
        } else {
            match super::super::matrix::bf16_row_projection(
                &flat,
                self.weight.as_ref(),
                None,
                stream,
            )? {
                Some(output) => output,
                None => matmul(&flat, self.weight.as_ref().transpose(stream)?, stream)?,
            }
        };
        let logits = match self.bias.as_ref() {
            Some(bias) => logits.add(bias, stream)?,
            None => logits,
        };
        let dtype = routing_dtype(
            self.arithmetic.projection,
            hidden_states.dtype(),
            logits.dtype(),
        );
        let logits = logits.as_dtype(dtype, stream)?;
        if self.logit_scale == 1.0 {
            Ok(logits)
        } else {
            logits
                .multiply(
                    Array::from_f32(self.logit_scale).as_dtype(dtype, stream)?,
                    stream,
                )?
                .as_dtype(dtype, stream)
        }
    }

    fn weights_for_indices(
        &self,
        scores: &Array,
        top_k_index: Array,
        stream: &Stream,
    ) -> Result<GroupSelectionOutput, Exception> {
        let mut top_k_weights = take_along_axis(scores, &top_k_index, -1, stream)?;
        if self.score_function == TopKGroupScoring::SelectedSoftmax {
            top_k_weights = softmax_axis(&top_k_weights, -1, true, stream)?;
        }
        let selected_scores = top_k_weights.clone();
        if self.norm_topk_prob {
            let mut denominator = if self.ordered_f32_routing {
                ordered_routing_op(
                    top_k_weights.clone(),
                    stream,
                    <crate::MlxTensor as oi_kit_inference_nn::Tensor>::ordered_f32_sum_last,
                )?
            } else {
                routing_sum_last(&top_k_weights, stream)?
            };
            if self.normalization_epsilon != 0.0 {
                denominator =
                    denominator.add(Array::from_f32(self.normalization_epsilon), stream)?;
            }
            top_k_weights = top_k_weights.divide(denominator, stream)?;
        }
        if self.coefficient_scale != 1.0 {
            top_k_weights =
                top_k_weights.multiply(Array::from_f32(self.coefficient_scale), stream)?;
        }
        if let Some(scale) = self.learned_coefficient_scale.as_ref() {
            top_k_weights =
                top_k_weights.multiply(scale.take_axis(&top_k_index, 0, stream)?, stream)?;
        }
        Ok(GroupSelectionOutput {
            indices: top_k_index,
            scores: selected_scores,
            weights: top_k_weights,
        })
    }

    fn ordered_coefficients(
        &self,
        scores: &Array,
        ids: &Array,
        stream: &Stream,
    ) -> Result<Option<(Array, Array)>, Exception> {
        if !self.ordered_f32_routing
            || self.score_function == TopKGroupScoring::SelectedSoftmax
            || self.learned_coefficient_scale.as_ref().is_some()
            || scores.dtype() != Dtype::Float32
            || ids.dtype() != Dtype::Uint32
            || ids.size() == 0
            || !(1..=16).contains(&self.top_k)
            || !crate::native_quantization::uses_metal_device(stream.get_device()?.get_type()?)
        {
            return Ok(None);
        }
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! { static WEIGHTS: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let settings =
            Array::from_slice(&[self.normalization_epsilon, self.coefficient_scale], &[2]);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", scores.dim(-1))
            .with_template_arg_int("COUNT", self.top_k)
            .with_template_arg_bool("NORMALIZE", self.norm_topk_prob)
            .with_grid([ids.dim(0), 1, 1])
            .with_thread_group([32, 1, 1])
            .with_output_arg(ids.shape(), Dtype::Float32)
            .with_output_arg(ids.shape(), Dtype::Float32);
        WEIGHTS.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "ordered_routing_weights",
                    ["scores", "ids", "settings"],
                    ["selected", "weights"],
                    r#"
                    uint row = thread_position_in_grid.x;
                    size_t base = size_t(row) * COUNT;
                    float values[COUNT];
                    for (uint i = 0; i < COUNT; ++i) {
                        values[i] = scores[size_t(row) * WIDTH + ids[base + i]];
                        selected[base + i] = values[i];
                    }
                    float denominator = NORMALIZE ? ordered_row_sum<COUNT, false>(values) : 1.0f;
                    if (NORMALIZE && settings[0] != 0.0f) denominator += settings[0];
                    for (uint i = 0; i < COUNT; ++i) {
                        float value = NORMALIZE ? metal::precise::divide(values[i], denominator) : values[i];
                        weights[base + i] = settings[1] == 1.0f ? value : value * settings[1];
                    }
                    "#,
                    ["#pragma clang fp contract(off)\n", super::super::ordered_f32::ROW_SUM_SOURCE].concat(),
                    true,
                    false,
                )?);
            }
            let outputs = cell.borrow().as_ref().expect("ordered routing kernel initialized")
                .apply_device([scores, ids, &settings], &config, stream)?;
            let [selected, weights] = outputs.try_into()
                .map_err(|_| Exception::custom("expected selected scores and routing coefficients"))?;
            Ok(Some((selected, weights)))
        })
    }

    fn transform_input(&self, hidden_states: &Array, stream: &Stream) -> Result<Array, Exception> {
        let flat = hidden_states.reshape(&[-1, hidden_states.dim(-1)], stream)?;
        let Some(scale) = self.input_scale.as_ref() else {
            return Ok(flat);
        };
        let epsilon = self
            .input_rms_epsilon
            .expect("selector input scale requires an RMS epsilon");
        let normalized = super::super::normalization::weightless_rms(&flat, epsilon, stream)?;
        let scaled = normalized.multiply(scale, stream)?;
        if self.input_inverse_sqrt_dimensions {
            scaled
                .multiply(
                    Array::from_f32((self.input_dims as f32).sqrt().recip()),
                    stream,
                )?
                .as_dtype(scaled.dtype(), stream)
        } else {
            Ok(scaled)
        }
    }

    fn ordered_topk_indices(&self, scores: &Array, stream: &Stream) -> Result<Array, Exception> {
        match self.order {
            GroupSelectionOrder::Ranked => largest_indices(scores, self.top_k, stream),
            GroupSelectionOrder::Partition => partition::unranked(scores, self.top_k, stream),
        }
    }

    fn topk_indices(&self, scores_for_choice: &Array, stream: &Stream) -> Result<Array, Exception> {
        if self.n_group == 1 && self.topk_group == 1 {
            return self.ordered_topk_indices(scores_for_choice, stream);
        }
        if self.n_group <= 0
            || self.topk_group <= 0
            || self.topk_group > self.n_group
            || self.group_count % self.n_group != 0
        {
            return Err(Exception::custom("invalid grouped selector configuration"));
        }

        let tokens = scores_for_choice.dim(0);
        let entries_per_partition = self.group_count / self.n_group;
        let grouped =
            scores_for_choice.reshape(&[tokens, self.n_group, entries_per_partition], stream)?;
        let group_top = 2.min(entries_per_partition);
        let group_scores = sum_axis(
            &topk_axis(&grouped, group_top, -1, stream)?,
            -1,
            false,
            stream,
        )?;
        let group_idx = largest_indices(&group_scores, self.topk_group, stream)?;

        let partition_mask = zeros_dtype(&[tokens, self.n_group], Dtype::Bool, stream)?
            .put_along_axis(&group_idx, Array::from(true), 1, stream)?
            .expand_dims(-1, stream)?;
        let masked_scores = r#where(
            &partition_mask,
            &grouped,
            Array::from_f32(f32::NEG_INFINITY),
            stream,
        )?
        .reshape(&[tokens, self.group_count], stream)?;
        self.ordered_topk_indices(&masked_scores, stream)
    }
}

/// Partition from the largest end directly. Selecting the upper suffix of an
/// ascending partition has different cutoff behavior when routing scores tie.
fn largest_indices(scores: &Array, count: i32, stream: &Stream) -> Result<Array, Exception> {
    let indices = partition_indices(scores, count, stream)?;
    let selected = take_along_axis(scores, &indices, -1, stream)?;
    let order = safemlx::ops::argsort_axis(
        &selected.multiply(Array::from_f32(-1.0), stream)?,
        -1,
        stream,
    )?;
    // Selected-probability normalization and slot reductions consume ranked
    // scores. A partition chooses the same set but does not define this order.
    take_along_axis(&indices, &order, -1, stream)
}

fn partition_indices(scores: &Array, count: i32, stream: &Stream) -> Result<Array, Exception> {
    let descending = scores.multiply(Array::from_f32(-1.0), stream)?;
    let indices = argpartition_axis(&descending, count - 1, -1, stream)?
        .try_index_device((.., ..count), stream)?;
    if count < scores.dim(-1) && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu {
        if scores.dim(0) == 1 {
            if let Some(repaired) = partition::repair(
                &descending.as_dtype(Dtype::Float32, stream)?,
                &indices,
                None,
                count,
                stream,
            )? {
                return Ok(repaired);
            }
        }
        let selected = take_along_axis(scores, &indices, -1, stream)?;
        let cutoff = selected.min_axis(-1, true, stream)?;
        let all_ties = scores
            .eq(&cutoff, stream)?
            .as_dtype(Dtype::Int32, stream)?
            .sum_axis(-1, false, stream)?;
        let selected_ties = selected
            .eq(&cutoff, stream)?
            .as_dtype(Dtype::Int32, stream)?
            .sum_axis(-1, false, stream)?;
        let tied = all_ties.gt(selected_ties, stream)?.any(None, stream)?;
        if let Some(repaired) = partition::repair(
            &descending.as_dtype(Dtype::Float32, stream)?,
            &indices,
            Some(&tied),
            count,
            stream,
        )? {
            return Ok(repaired);
        }
        if tied.try_item::<bool>(stream)? {
            // Native GPU partitions break cutoff ties by index. Share the
            // value-only partition when a tie crosses the cutoff. Only scores
            // and indices cross streams; expert tensors retain their storage.
            let cpu = crate::backend::nn::matrix::host_compute_stream(stream)?;
            return argpartition_axis(&descending, count - 1, -1, &cpu)?
                .try_index_device((.., ..count), &cpu);
        }
    }
    Ok(indices)
}

/// Restores group-major rows to the original token and selection-slot axes.
pub(crate) fn restore_grouped_slots(
    current: Array,
    plan: &GroupedSelectionPlan,
    num_tokens: i32,
    top_k: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let selections = current.dim(0);
    let width = current.dim(-1);
    scatter_single(
        zeros_dtype(&[selections, width], current.dtype(), stream)?,
        &plan.selection_indices,
        current.reshape(&[selections, 1, width], stream)?,
        0,
        stream,
    )?
    .reshape(&[num_tokens, top_k, width], stream)
}

/// Project output columns in bounded strips and sum each token in source slot order.
pub(crate) struct RoutedColumnSum<'a> {
    pub plan: &'a GroupedSelectionPlan,
    pub weights: &'a Array,
    pub columns: i32,
}

pub(in crate::backend::nn) fn routed_sum_dtype(
    slots: i32,
    width: i32,
    values: Dtype,
    weights: Dtype,
) -> Option<Dtype> {
    if !(2..=8).contains(&slots) || width < 32 {
        return None;
    }
    match (values, weights) {
        (Dtype::Bfloat16, Dtype::Bfloat16) => Some(Dtype::Bfloat16),
        (Dtype::Float32, Dtype::Float32 | Dtype::Bfloat16) | (Dtype::Bfloat16, Dtype::Float32) => {
            Some(Dtype::Float32)
        }
        _ => None,
    }
}

/// The small-column sum rounds each product and addition in the promoted
/// dtype. Read the projected rows through the inverse permutation so only
/// the token-wide result is materialized.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn combine_routed_rows(
    current: &Array,
    weights: &Array,
    plan: &GroupedSelectionPlan,
    num_tokens: i32,
    reduction: oi_kit_inference_nn::GroupReduction,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let [tokens, slots] = *weights.shape() else {
        return Ok(None);
    };
    let [rows, width] = *current.shape() else {
        return Ok(None);
    };
    if tokens != num_tokens
        || tokens < 2
        || tokens.checked_mul(slots) != Some(rows)
        || plan.selection_indices.shape() != [rows]
        || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
    {
        return Ok(None);
    }
    let Some(dtype) = routed_sum_dtype(slots, width, current.dtype(), weights.dtype()) else {
        return Ok(None);
    };
    let inverse = inverse_routed_slots(plan, stream)?;
    if reduction == oi_kit_inference_nn::GroupReduction::SequentialGroupOrder {
        // Reorder only slot metadata. Each product and each running sum must
        // round to the projection dtype, including when coefficients are F32.
        let order = group_ordered_slots(plan, num_tokens, slots, stream)?;
        let rows = take_along_axis(
            &inverse.reshape(&[tokens, slots], stream)?,
            &order,
            1,
            stream,
        )?;
        let weights = take_along_axis(weights, &order, 1, stream)?;
        return sum_routed_columns(
            current,
            &weights,
            RoutedSumIndices::Rows(&rows),
            current.dtype(),
            stream,
        )
        .map(Some);
    }
    sum_routed_columns(
        current,
        weights,
        RoutedSumIndices::Rows(&inverse),
        dtype,
        stream,
    )
    .map(Some)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(in crate::backend::nn) fn inverse_routed_slots(
    plan: &GroupedSelectionPlan,
    stream: &Stream,
) -> Result<Array, Exception> {
    let rows = plan.selection_indices.dim(0);
    scatter_single(
        zeros_dtype(&[rows], Dtype::Int32, stream)?,
        &plan.selection_indices,
        arange::<i32, i32>(None, rows, None, stream)?.reshape(&[rows, 1], stream)?,
        0,
        stream,
    )
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(in crate::backend::nn) enum RoutedSumIndices<'a> {
    /// Absolute projection rows, with weights supplied in accumulation order.
    Rows(&'a Array),
    /// Token-local slots indexing both the projections and the original weights.
    Slots(&'a Array),
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(in crate::backend::nn) fn sum_routed_columns(
    current: &Array,
    weights: &Array,
    indices: RoutedSumIndices<'_>,
    dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    let (indices, token_local) = match indices {
        RoutedSumIndices::Rows(rows) => (rows, false),
        RoutedSumIndices::Slots(slots) => (slots, true),
    };
    let width = current.dim(-1);
    let tokens = weights.dim(0);
    let slots = weights.dim(1);
    thread_local! {
        static COMBINE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", dtype)
        .with_template_arg_bool("TOKEN_LOCAL", token_local)
        .with_template_arg_int("SLOTS", slots)
        .with_template_arg_int("WIDTH", width)
        .with_grid([width, tokens, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg([tokens, width], dtype);
    COMBINE.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "combine_routed_rows",
                ["values", "weights", "indices"],
                ["out"],
                include_str!("routed_sum.metal"),
                "",
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized routed sum")
            .apply_one_device([current, weights, indices], &config, stream)
    })
}

/// Indices of each token's slots in the order used for sequential expert sums.
fn group_ordered_slots(
    plan: &GroupedSelectionPlan,
    num_tokens: i32,
    top_k: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let selections = plan.selection_indices.dim(0);
    let group_ids = scatter_single(
        zeros_dtype(&[selections], Dtype::Int32, stream)?,
        &plan.selection_indices,
        plan.sorted_group_ids.reshape(&[selections, 1], stream)?,
        0,
        stream,
    )?
    .reshape(&[num_tokens, top_k], stream)?;
    safemlx::ops::argsort_axis(&group_ids, 1, stream)
}

/// Applies selection weights and reduces group-major outputs to source tokens.
pub(crate) fn weighted_group_sum(
    current: Array,
    top_k_weights: &Array,
    plan: &GroupedSelectionPlan,
    num_tokens: i32,
    reduction: oi_kit_inference_nn::GroupReduction,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(output) =
        combine_routed_rows(&current, top_k_weights, plan, num_tokens, reduction, stream)?
    {
        return Ok(output);
    }
    let weights = gather_selection_values(top_k_weights, plan, stream)?
        .try_index_device((.., NewAxis), stream)?;
    let weighted = current.multiply(weights, stream)?;
    let weighted = if reduction == oi_kit_inference_nn::GroupReduction::SequentialGroupOrder {
        weighted.as_dtype(current.dtype(), stream)?
    } else {
        weighted
    };

    // Each selection index is unique, so restore the group-major rows with a
    // collision-free scatter and reduce the original top-k slots in their
    // stable order. A segment sum can use unordered GPU atomics here; the
    // resulting roundoff was sufficient to change near-tied downstream selection
    // decisions between identical passes.
    let top_k = top_k_weights.dim(-1);
    let ordered = restore_grouped_slots(weighted, plan, num_tokens, top_k, stream)?;
    if reduction == oi_kit_inference_nn::GroupReduction::Sum {
        return sum_axis(ordered, 1, false, stream);
    }
    let order = group_ordered_slots(plan, num_tokens, top_k, stream)?;
    sum_in_slot_order(&ordered, &order, stream)
}

/// Combines per-slot outputs already in token order, after any per-expert transforms.
pub(super) fn sum_slots_by_group(
    outputs: &Array,
    ids: &Array,
    weights: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    let order = safemlx::ops::argsort_axis(&ids.as_dtype(Dtype::Int32, stream)?, 1, stream)?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        let width = outputs.dim(2);
        if outputs.dim(0) > 0
            && routed_sum_dtype(outputs.dim(1), width, outputs.dtype(), weights.dtype()).is_some()
            && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
        {
            return sum_routed_columns(
                outputs,
                weights,
                RoutedSumIndices::Slots(&order),
                outputs.dtype(),
                stream,
            );
        }
    }
    let weighted = outputs
        .multiply(weights.expand_dims(-1, stream)?, stream)?
        .as_dtype(outputs.dtype(), stream)?;
    sum_in_slot_order(&weighted, &order, stream)
}

fn sum_in_slot_order(weighted: &Array, order: &Array, stream: &Stream) -> Result<Array, Exception> {
    let num_tokens = weighted.dim(0);
    let top_k = weighted.dim(1);
    let width = weighted.dim(2);
    let indices = safemlx::ops::broadcast_to(
        &order.expand_dims(-1, stream)?,
        &[num_tokens, top_k, width],
        stream,
    )?;
    let ordered = safemlx::ops::indexing::take_along_axis(weighted, &indices, 1, stream)?;
    let mut sum = zeros_dtype(&[num_tokens, width], weighted.dtype(), stream)?;
    for slot in 0..top_k {
        sum = sum
            .add(ordered.try_index_device((.., slot, ..), stream)?, stream)?
            .as_dtype(weighted.dtype(), stream)?;
    }
    Ok(sum)
}

fn routing_dtype(precision: RoutingPrecision, input: Dtype, current: Dtype) -> Dtype {
    match precision {
        RoutingPrecision::Preserve => current,
        RoutingPrecision::Input => input,
        RoutingPrecision::Float32 => Dtype::Float32,
    }
}

fn float32_router_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    let narrow = input.dtype() == Dtype::Bfloat16 && weight.dtype() == Dtype::Bfloat16;
    #[cfg(target_vendor = "apple")]
    let aligned_host = stream.get_device()?.get_type()? == safemlx::DeviceType::Cpu;
    #[cfg(not(target_vendor = "apple"))]
    let aligned_host = false;
    if input.dim(0) == 1 && (narrow || aligned_host) {
        if let Some(output) =
            super::super::matrix::independent_f32_projection(input, weight, stream)?
        {
            return Ok(output);
        }
    }
    #[cfg(target_vendor = "apple")]
    let host = if narrow {
        Some(super::super::matrix::host_compute_stream(stream)?)
    } else {
        None
    };
    #[cfg(target_vendor = "apple")]
    let stream = host.as_ref().unwrap_or(stream);
    let input = input.as_dtype(Dtype::Float32, stream)?;
    let weight = weight.as_dtype(Dtype::Float32, stream)?;
    matmul(&input, weight.transpose(stream)?, stream)
}

fn ordered_router_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    use crate::{backend::nn::shared::MlxNeuralBackend, MlxTensor};
    use oi_kit_inference_nn::NeuralBackend;

    let input = input.as_dtype(Dtype::Float32, stream)?;
    let weight = weight.as_dtype(Dtype::Float32, stream)?;
    MlxNeuralBackend::ordered_f32_projection(
        &MlxTensor::from_array(input),
        &MlxTensor::from_array(weight),
        stream,
    )
    .map(MlxTensor::into_array)
    .map_err(|error| Exception::custom(error.to_string()))
}

fn ordered_routing_op(
    input: Array,
    stream: &Stream,
    operation: impl FnOnce(
        &crate::MlxTensor,
        &Stream,
    ) -> Result<crate::MlxTensor, oi_kit_inference_nn::Error>,
) -> Result<Array, Exception> {
    operation(&crate::MlxTensor::from_array(input), stream)
        .map(crate::MlxTensor::into_array)
        .map_err(|error| Exception::custom(error.to_string()))
}

fn routing_sum_last(input: &Array, stream: &Stream) -> Result<Array, Exception> {
    let dtype = input.dtype();
    // Reduced-precision normalization rounds the completed reduction, rather
    // than every internal addition. The following epsilon/division boundaries
    // still consume the architecture-selected score dtype.
    let work = match dtype {
        Dtype::Bfloat16 | Dtype::Float16 => input.as_dtype(Dtype::Float32, stream)?,
        _ => input.clone(),
    };
    let sum = match super::super::normalization::f32_sum_last(&work, stream)? {
        Some(value) => value,
        None => sum_axis(&work, -1, true, stream)?,
    };
    sum.as_dtype(dtype, stream)
}
