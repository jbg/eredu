//! Learned relative attention and visit-local causal convolutions.

use eredu_checkpoint::store::TensorSelection;
use eredu_core::{
    cache::{
        LayerCachePolicy, MutableStateResidency, StateTensorDimension, StateTensorDtype,
        StateTensorPolicy, StateTensorRole,
    },
    checkpoint_mechanisms::CheckpointParameterBackend,
    AttentionPolicy, LayerSchedule,
};
use eredu_nn::{
    publish_parameter_replacements, AttentionArithmetic, Error, Index, LinearOperator,
    NeuralBackend, NormalizationConstructionSpec, NormalizationOperator, NormalizationReduction,
    NormalizationScale, PadMode, RelativeAttentionInput, Tensor, TensorElementType,
};
use eredu_runtime::StateLayout;

use super::{artifact::DecoderLayout, DecoderArithmetic, PreparedDecoder, Text};

struct HeadGeometry {
    query_heads: i32,
    kv_heads: i32,
    dimensions: i32,
    relative: i32,
}

enum Convolution<B: NeuralBackend> {
    Static(B::Tensor),
    Dynamic {
        weights: B::Tensor,
        controller: AttentionProjection<B>,
        heads: i32,
    },
}

enum AttentionProjection<B: NeuralBackend> {
    Decoded(Projection<B::Tensor>),
    Packed(B::Linear),
}

impl<B: NeuralBackend> AttentionProjection<B> {
    fn apply(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match self {
            Self::Decoded(projection) => projection.apply(input, context),
            Self::Packed(projection) => projection.forward(input, context),
        }
    }
}

pub(super) struct Projection<T> {
    weight: T,
    gguf_q8_dot: bool,
}

impl<T: Tensor> Projection<T> {
    pub(super) fn new(weight: T, gguf_q8_dot: bool) -> Self {
        Self {
            weight,
            gguf_q8_dot,
        }
    }

    pub(super) fn apply(&self, input: &T, context: &T::Context) -> Result<T, Error> {
        if self.gguf_q8_dot {
            let rounded = eredu_nn::arithmetic::gguf_q8_dot_input(input, context)?;
            project(&rounded, &self.weight, context)
        } else {
            project(input, &self.weight, context)
        }
    }
}

/// Materialized attention and output-convolution parameters of one physical block.
pub struct DecoderAttention<B: NeuralBackend> {
    pub(super) physical: usize,
    arithmetic: DecoderArithmetic,
    query: AttentionProjection<B>,
    key: AttentionProjection<B>,
    value: AttentionProjection<B>,
    output: AttentionProjection<B>,
    head_gate: AttentionProjection<B>,
    sink: AttentionProjection<B>,
    relative: AttentionProjection<B>,
    profile: B::Tensor,
    query_gain: B::Tensor,
    relative_gain: B::Tensor,
    key_convolution: Convolution<B>,
    value_convolution: Convolution<B>,
    attention_convolution: Convolution<B>,
    mlp_convolution: Convolution<B>,
    heads: HeadGeometry,
    kernel_size: i32,
    window: Option<i32>,
    qk_clip: f32,
    relative_clip: f32,
    epsilon: f32,
    log_scaling: (i32, f32),
}

impl PreparedDecoder {
    /// Declares one independent KV stream and four F32 convolution tails per visit.
    pub fn state_layout(&self) -> Result<StateLayout, Error> {
        Ok(self.definition().state_layout().clone())
    }
}

impl Text {
    pub(crate) fn state_layout(&self) -> Result<StateLayout, Error> {
        self.tensor_state_layout(1)
    }

    pub(crate) fn partitioned_state_layout(&self, partitions: usize) -> Result<StateLayout, Error> {
        let expert_partitions = self.expert_tensor_partitions(partitions);
        let alignment = if self
            .q8_input_projections
            .iter()
            .any(|key| key.ends_with(".ffn_down_exps.weight"))
        {
            32
        } else {
            1
        };
        if expert_partitions == 0
            || !self.intermediate_size.is_multiple_of(expert_partitions)
            || !(self.intermediate_size / expert_partitions).is_multiple_of(alignment)
        {
            return Err(Error::backend("Inkling 2 tensor ranks require equal expert channels aligned to the down projection's activation blocks"));
        }
        self.tensor_state_layout(partitions)
    }

    pub(crate) fn tensor_state_layout(&self, partitions: usize) -> Result<StateLayout, Error> {
        let text = self;
        let schedule = text.schedule().map_err(Error::backend_source)?;
        let dimension = |size| i32::try_from(size).map_err(Error::backend_source);
        let history = StateTensorDimension::fixed(dimension(text.sconv_kernel_size - 1)?)
            .map_err(Error::backend_source)?;
        let layers = schedule
            .visits()
            .map(|visit| {
                let (attention, queries, heads, head_dim) =
                    if text.local_layer_ids.contains(&visit.physical_block) {
                        let window = u32::try_from(text.sliding_window_size)
                            .map_err(Error::backend_source)?;
                        (
                            AttentionPolicy::sliding(window).map_err(Error::backend_source)?,
                            text.swa_num_attention_heads,
                            text.swa_num_key_value_heads,
                            text.swa_head_dim,
                        )
                    } else {
                        (
                            AttentionPolicy::Full,
                            text.num_attention_heads,
                            text.num_key_value_heads,
                            text.head_dim,
                        )
                    };
                if partitions == 0 || queries % partitions != 0 || heads % partitions != 0 {
                    return Err(Error::backend(
                        "Inkling 2 tensor ranks must own whole query and key/value heads",
                    ));
                }
                let heads = heads / partitions;
                let kv = heads
                    .checked_mul(head_dim)
                    .ok_or_else(|| Error::backend("Inkling 2 convolution channels overflowed"))?;
                let tensors = [kv, kv, text.hidden_size, text.hidden_size]
                    .into_iter()
                    .enumerate()
                    .map(|(slot, channels)| {
                        let channels = StateTensorDimension::fixed(dimension(channels)?)
                            .map_err(Error::backend_source)?;
                        StateTensorPolicy::new(
                            StateTensorRole::Convolution { slot: slot as u32 },
                            vec![StateTensorDimension::Batch, history, channels],
                            StateTensorDtype::Float32,
                            MutableStateResidency::AlwaysDeviceMutable,
                        )
                        .map_err(Error::backend_source)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                LayerCachePolicy::key_value_with_state(
                    attention,
                    dimension(heads)?,
                    dimension(head_dim)?,
                    tensors,
                    vec![],
                )
                .map_err(Error::backend_source)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layers =
            LayerSchedule::new(schedule.logical_count(), layers).map_err(Error::backend_source)?;
        StateLayout::new(layers).map_err(Error::backend_source)
    }
}

impl PreparedDecoder {
    /// Loads a decoder block's attention and convolution tensors from its exact physical source.
    pub fn load_attention<B>(
        &self,
        physical: usize,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DecoderAttention<B>, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        let root = format!("model.llm.layers.{physical}");
        self.text.bind_attention::<B>(
            physical,
            self.layout,
            1,
            |suffix| {
                self.materialize::<B>(
                    format!("{root}.{suffix}"),
                    TensorSelection::Full,
                    materialization,
                )
            },
            context,
        )
    }
}

impl Text {
    pub(super) fn attention_feature_width(
        &self,
        physical: usize,
        partitions: usize,
    ) -> Result<i32, Error> {
        let heads = self.attention_heads(physical, partitions)?;
        heads
            .query_heads
            .checked_mul(heads.dimensions)
            .ok_or_else(|| Error::backend("Inkling 2 attention feature width exceeds i32"))
    }

    fn attention_heads(&self, physical: usize, partitions: usize) -> Result<HeadGeometry, Error> {
        let (query_heads, kv_heads, dimensions) = if self.local_layer_ids.contains(&physical) {
            (
                self.swa_num_attention_heads,
                self.swa_num_key_value_heads,
                self.swa_head_dim,
            )
        } else {
            (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
        };
        let dimension = |size| {
            i32::try_from(size)
                .map_err(|_| Error::backend("Inkling 2 attention dimension exceeds i32"))
        };
        Ok(HeadGeometry {
            query_heads: dimension(query_heads / partitions)?,
            kv_heads: dimension(kv_heads / partitions)?,
            dimensions: dimension(dimensions)?,
            relative: dimension(self.d_rel)?,
        })
    }

    /// Composes the block from already bound tensors or exact source selections.
    pub(super) fn bind_attention<B: NeuralBackend>(
        &self,
        physical: usize,
        layout: DecoderLayout,
        partitions: usize,
        load: impl Fn(&str) -> Result<B::Tensor, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DecoderAttention<B>, Error> {
        let text = self;
        if physical >= text.num_hidden_layers {
            return Err(Error::backend(
                "Inkling 2 physical decoder block is out of range",
            ));
        }
        let sliding = text.local_layer_ids.contains(&physical);
        let heads = self.attention_heads(physical, partitions)?;
        let dimension = |size| {
            i32::try_from(size)
                .map_err(|_| Error::backend("Inkling 2 attention dimension exceeds i32"))
        };
        let width = dimension(text.hidden_size)?;
        let kernel = dimension(text.sconv_kernel_size)?;
        let matrix = |suffix: &str, input, output| {
            let weight = load(suffix)?;
            let name = format!("model.llm.layers.{physical}.{suffix}");
            let key = layout.parameter_key(&name)?;
            if let Some(spec) = self.packed_attention_spec(&key, input, output)? {
                let mut projection = B::linear(spec, context)?;
                publish_parameter_replacements(
                    &mut projection,
                    &[(key.into_owned(), weight)].into(),
                );
                return Ok(AttentionProjection::Packed(projection));
            }
            Ok::<_, Error>(AttentionProjection::Decoded(Projection::new(
                weight,
                self.q8_input_projections.contains(key.as_ref()),
            )))
        };
        let static_weights = |suffix: &str| {
            let weights = load(suffix)?;
            if weights.shape().len() == 2 {
                weights.expand_dims(1, context)
            } else {
                Ok(weights)
            }
        };
        let convolution = |name| {
            if sliding {
                Ok(Convolution::Static(static_weights(&format!(
                    "{name}.weight"
                ))?))
            } else {
                let mut weights = load(&format!("{name}.static_w"))?;
                if weights.shape() == [heads.kv_heads * heads.dimensions, kernel] {
                    let indices = (0..weights.dim(1)).rev().collect::<Vec<_>>();
                    let indices = B::Tensor::from_i32_slice(&indices, &[weights.dim(1)], context)?;
                    weights = weights
                        .take_axis(&indices, 1, context)?
                        .transpose(context)?;
                }
                Ok::<_, Error>(Convolution::Dynamic {
                    weights,
                    controller: matrix(
                        &format!("{name}.weight_proj"),
                        width,
                        heads.kv_heads * kernel,
                    )?,
                    heads: heads.kv_heads,
                })
            }
        };
        let profile = load("attn.rel_logits_proj.proj")?;
        // The shared projection uses [distance, feature] rows. The two
        // admitted layouts store different axis orders.
        let profile = match layout {
            DecoderLayout::Safetensors => profile.transpose(context)?,
            DecoderLayout::Gguf => profile,
        };
        let profile = if self.arithmetic == DecoderArithmetic::OrderedFloat32 {
            profile.cast_float(TensorElementType::F32, context)?
        } else {
            profile
        };
        Ok(DecoderAttention {
            physical,
            arithmetic: self.arithmetic,
            query: matrix(
                "attn.wq_du.weight",
                width,
                heads.query_heads * heads.dimensions,
            )?,
            key: matrix(
                "attn.wk_dv.weight",
                width,
                heads.kv_heads * heads.dimensions,
            )?,
            value: matrix(
                "attn.wv_dv.weight",
                width,
                heads.kv_heads * heads.dimensions,
            )?,
            output: matrix(
                "attn.wo_ud.weight",
                self.attention_feature_width(physical, 1)?,
                width,
            )?,
            head_gate: matrix(
                "attn.gate_attn.weight",
                width,
                heads.query_heads * heads.dimensions,
            )?,
            sink: matrix("attn.attn_sink_proj.weight", width, heads.query_heads)?,
            relative: matrix(
                "attn.wr_du.weight",
                width,
                heads.query_heads * heads.relative,
            )?,
            profile,
            query_gain: load("attn.q_l2_clip.scale")?,
            relative_gain: load("attn.rel_l2_clip.scale")?,
            key_convolution: convolution("attn.k_sconv")?,
            value_convolution: convolution("attn.v_sconv")?,
            attention_convolution: Convolution::Static(static_weights("attn_sconv.weight")?),
            mlp_convolution: Convolution::Static(static_weights("mlp_sconv.weight")?),
            heads,
            kernel_size: dimension(text.sconv_kernel_size)?,
            window: sliding
                .then(|| dimension(text.sliding_window_size))
                .transpose()?,
            qk_clip: text.qk_l2_clip_threshold,
            relative_clip: text.rel_l2_clip_threshold,
            epsilon: text.rms_norm_eps,
            log_scaling: (text.log_scaling_n_floor, text.log_scaling_alpha),
        })
    }
}

impl<B: NeuralBackend<Tensor = T>, T: Tensor> DecoderAttention<B> {
    /// Evaluates attention and its post-projection convolution for one logical visit.
    ///
    /// The supplied cache is the visit's own transactional state. Positions come
    /// from its absolute offset and convolution histories stay within that visit.
    pub fn forward<C>(
        &mut self,
        [query_input, key_input, value_input]: [&T; 3],
        state: &mut C,
        context: &T::Context,
    ) -> Result<T, Error>
    where
        C: eredu_nn::AttentionCache<T> + eredu_runtime::RuntimeStateComponents<B>,
    {
        self.forward_with_channels::<C>(
            [query_input, key_input, value_input],
            state,
            |value, _| value,
            context,
        )
    }

    pub(super) fn forward_with_channels<C>(
        &mut self,
        [query_input, key_input, value_input]: [&T; 3],
        state: &mut C,
        complete_channels: impl FnOnce(Result<T, Error>, usize) -> Result<T, Error>,
        context: &T::Context,
    ) -> Result<T, Error>
    where
        C: eredu_nn::AttentionCache<T> + eredu_runtime::RuntimeStateComponents<B>,
    {
        let channels = (self.heads.query_heads * self.heads.dimensions) as usize;
        let gated = complete_channels(
            self.local_channels::<C>([query_input, key_input, value_input], state, context),
            channels,
        )?;
        let output = self.output.apply(&gated, context)?;
        self.attention_convolution.apply(
            &output,
            query_input,
            self.kernel_size,
            self.arithmetic,
            state
                .fixed_component(StateTensorRole::Convolution { slot: 2 })
                .map_err(Error::backend_source)?,
            context,
        )
    }

    fn local_channels<C>(
        &mut self,
        [query_input, key_input, value_input]: [&T; 3],
        state: &mut C,
        context: &T::Context,
    ) -> Result<T, Error>
    where
        C: eredu_nn::AttentionCache<T> + eredu_runtime::RuntimeStateComponents<B>,
    {
        let [batch, tokens, _] = *query_input.shape() else {
            return Err(Error::backend(
                "Inkling 2 attention input must have three axes",
            ));
        };
        if batch <= 0
            || tokens <= 0
            || key_input.shape() != query_input.shape()
            || value_input.shape() != query_input.shape()
        {
            return Err(Error::backend("Inkling 2 attention input geometry differs"));
        }
        let query_offset = state.offset();
        let end = query_offset
            .checked_add(tokens)
            .filter(|_| query_offset >= 0)
            .ok_or_else(|| Error::backend("Inkling 2 position overflow"))?;
        let dtype = float_type(query_input)?;
        let h = &self.heads;
        let query = self
            .query
            .apply(query_input, context)?
            .reshape(&[batch, tokens, h.query_heads, h.dimensions], context)?;
        let relative = self
            .relative
            .apply(query_input, context)?
            .reshape(&[batch, tokens, h.query_heads, h.relative], context)?;
        let ordered_clip = self.arithmetic == DecoderArithmetic::OrderedFloat32;
        let query = scaled_clip(
            &query,
            &self.query_gain,
            self.qk_clip,
            ordered_clip,
            context,
        )?;
        let relative = scaled_clip(
            &relative,
            &self.relative_gain,
            self.relative_clip,
            ordered_clip,
            context,
        )?;
        let (query, relative) = if self.window.is_none() {
            let (floor, alpha) = self.log_scaling;
            let scale = (query_offset..end)
                .map(|position| {
                    1.0 + alpha * (((position + 1) as f32 / floor as f32).max(1.0)).ln()
                })
                .collect::<Vec<_>>();
            let scale = T::from_f32_slice(&scale, &[1, tokens, 1, 1], context)?;
            let scale_tensor = |value: &T| {
                value
                    .cast_float(TensorElementType::F32, context)?
                    .multiply(&scale, context)?
                    .cast_float(dtype, context)
            };
            (scale_tensor(&query)?, scale_tensor(&relative)?)
        } else {
            (query, relative)
        };
        let keys = self
            .key_convolution
            .apply(
                &self.key.apply(key_input, context)?,
                key_input,
                self.kernel_size,
                self.arithmetic,
                state
                    .fixed_component(StateTensorRole::Convolution { slot: 0 })
                    .map_err(Error::backend_source)?,
                context,
            )?
            .reshape(&[batch, tokens, h.kv_heads, h.dimensions], context)?;
        let keys = clip_l2(
            &keys.cast_float(TensorElementType::F32, context)?,
            self.qk_clip,
            ordered_clip,
            context,
        )?
        .cast_float(dtype, context)?
        .swap_axes(1, 2, context)?;
        let values = self
            .value_convolution
            .apply(
                &self.value.apply(value_input, context)?,
                value_input,
                self.kernel_size,
                self.arithmetic,
                state
                    .fixed_component(StateTensorRole::Convolution { slot: 1 })
                    .map_err(Error::backend_source)?,
                context,
            )?
            .reshape(&[batch, tokens, h.kv_heads, h.dimensions], context)?;
        let values = if dtype == TensorElementType::Bf16 && tokens > 1 {
            let values = values.swap_axes(1, 2, context)?;
            let norm = NormalizationConstructionSpec {
                reduction: NormalizationReduction::ChannelMajor,
                groups: Some(1),
                dimensions: h.dimensions,
                epsilon: self.epsilon,
                scale: NormalizationScale::Unit,
            };
            let rows = values.reshape(&[-1, tokens, h.dimensions], context)?;
            B::normalization(norm, context)?
                .forward(&rows, context)?
                .reshape(values.shape(), context)?
        } else if self.arithmetic == DecoderArithmetic::OrderedFloat32 {
            super::forward::rms_norm_f32::<B>(&values, self.epsilon, context)?
                .swap_axes(1, 2, context)?
        } else {
            B::rms_norm_without_weight(&values, self.epsilon, context)?.swap_axes(1, 2, context)?
        };
        let (keys, values) = state.update_for_attention(keys, values, context)?;
        let queries = query.swap_axes(1, 2, context)?;
        let profiles = match self.arithmetic {
            DecoderArithmetic::OrderedFloat32 => {
                B::ordered_f32_projection(&relative, &self.profile, context)?
            }
            DecoderArithmetic::Bfloat16 => {
                T::linear_projection(&relative, &self.profile.transpose(context)?, false, context)?
            }
        }
        .swap_axes(1, 2, context)?;
        let sinks = self
            .sink
            .apply(query_input, context)?
            .swap_axes(1, 2, context)?
            .expand_dims(3, context)?;
        let attended = state.relative_attention::<B>(
            RelativeAttentionInput {
                queries: &queries,
                keys: &keys,
                values: &values,
                profiles: &profiles,
                sinks: Some(&sinks),
                scale: (h.dimensions as f32).sqrt().recip(),
                arithmetic: AttentionArithmetic::InputScores,
                query_offset,
                key_offset: end - keys.dim(2),
                window: self.window,
                log_scaling_floor: None,
                log_scaling_alpha: 0.0,
            },
            context,
        )?;
        let gate_logits = self
            .head_gate
            .apply(query_input, context)?
            .cast_float(TensorElementType::F32, context)?;
        let gate = if self.arithmetic == DecoderArithmetic::OrderedFloat32 {
            eredu_nn::arithmetic::ordered_f32::sigmoid(&gate_logits, context)?
        } else {
            B::sigmoid(gate_logits, context)?
        };
        let channels = attended
            .swap_axes(1, 2, context)?
            .reshape(&[batch, tokens, gate.dim(2)], context)?
            .cast_float(TensorElementType::F32, context)?;
        channels
            .multiply(&gate, context)?
            .cast_float(dtype, context)
    }

    /// Applies the last visit-local convolution to the routed feed-forward output.
    pub fn convolve_mlp<C>(
        &mut self,
        output: &T,
        state: &mut C,
        context: &T::Context,
    ) -> Result<T, Error>
    where
        C: eredu_runtime::RuntimeStateComponents<B>,
    {
        self.mlp_convolution.apply(
            output,
            output,
            self.kernel_size,
            self.arithmetic,
            state
                .fixed_component(StateTensorRole::Convolution { slot: 3 })
                .map_err(Error::backend_source)?,
            context,
        )
    }
}

impl<B: NeuralBackend<Tensor = T>, T: Tensor> Convolution<B> {
    fn apply(
        &mut self,
        input: &T,
        controller_input: &T,
        kernel: i32,
        arithmetic: DecoderArithmetic,
        state: &mut Option<T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        let dtype = float_type(input)?;
        let input = input.cast_float(TensorElementType::F32, context)?;
        let [batch, tokens, width] = *input.shape() else {
            return Err(Error::backend(
                "Inkling 2 convolution input must have three axes",
            ));
        };
        let history = kernel - 1;
        let extent = tokens
            .checked_add(history)
            .ok_or_else(|| Error::backend("Inkling 2 convolution span overflow"))?;
        let padded = match state {
            Some(previous) if previous.shape() == [batch, history, width] => {
                T::concatenate(&[previous.clone(), input.clone()], 1, context)?
            }
            Some(_) => {
                return Err(Error::backend(
                    "Inkling 2 convolution state geometry differs",
                ))
            }
            None => T::pad(
                &input,
                &[(0, 0), (history, 0), (0, 0)],
                PadMode::Constant,
                context,
            )?,
        };
        let ordered = arithmetic == DecoderArithmetic::OrderedFloat32;
        let static_sum = |weight: &T| {
            let mut sum = T::zeros_like(&input, context)?;
            for product in
                eredu_nn::arithmetic::depthwise_tap_products(&padded, weight, tokens, 1, context)
            {
                sum = sum.add(&product?, context)?;
            }
            Ok::<_, Error>(sum)
        };
        let convolved = match self {
            Self::Static(weight) => {
                let weight = weight
                    .cast_float(TensorElementType::F32, context)?
                    .swap_axes(1, 2, context)?;
                if ordered {
                    static_sum(&weight)?
                } else {
                    T::conv1d(&padded, &weight, 1, 0, 1, width, context)?
                }
            }
            Self::Dynamic {
                weights,
                controller,
                heads,
            } => {
                let dynamic = controller
                    .apply(controller_input, context)?
                    .cast_float(TensorElementType::F32, context)?
                    .reshape(&[batch, tokens, *heads, 1, kernel], context)?;
                let taps = weights.cast_float(TensorElementType::F32, context)?;
                let mut terms = (0..kernel).map(|lag| {
                    let start = history - lag;
                    let signal = padded
                        .index(&[Index::Full, Index::Range(start, start + tokens)], context)?
                        .reshape(&[batch, tokens, *heads, width / *heads], context)?;
                    let coefficient = dynamic.index(
                        &[
                            Index::Full,
                            Index::Full,
                            Index::Full,
                            Index::Full,
                            Index::At(lag),
                        ],
                        context,
                    )?;
                    let coefficient = if ordered {
                        coefficient
                    } else {
                        coefficient.add(
                            &taps
                                .index(&[Index::At(lag)], context)?
                                .reshape(&[1, 1, *heads, width / *heads], context)?,
                            context,
                        )?
                    };
                    signal.multiply(&coefficient, context)
                });
                let first = if ordered {
                    // Static taps reduce oldest to newest. Dynamic taps then add
                    // their products newest to oldest.
                    let reversed = (0..kernel).rev().collect::<Vec<_>>();
                    let indices = T::from_i32_slice(&reversed, &[kernel], context)?;
                    let weights = taps
                        .take_axis(&indices, 0, context)?
                        .transpose(context)?
                        .expand_dims(2, context)?;
                    static_sum(&weights)?
                        .reshape(&[batch, tokens, *heads, width / *heads], context)?
                } else {
                    terms
                        .next()
                        .ok_or_else(|| Error::backend("empty convolution kernel"))??
                };
                terms
                    .try_fold(first, |sum, term| sum.add(&term?, context))?
                    .reshape(&[batch, tokens, width], context)?
            }
        };
        let normalization = match self {
            Self::Static(_) => (f64::from(kernel) + 1.0).sqrt(),
            Self::Dynamic { .. } => (2.0 * f64::from(kernel) + 1.0).sqrt(),
        };
        let residual = input.add(&convolved, context)?;
        let normalization = normalization as f32;
        let output = if ordered {
            residual.multiply_scalar(normalization.recip(), context)?
        } else {
            let normalization = T::full_f32(normalization, &[1], context)?;
            residual.divide(&normalization, context)?
        }
        .cast_float(dtype, context)?;
        *state = if history > 0 {
            Some(
                padded
                    .index(&[Index::Full, Index::Range(tokens, extent)], context)?
                    .compact(context)?,
            )
        } else {
            None
        };
        Ok(output)
    }
}

pub(super) fn project<T: Tensor>(input: &T, weight: &T, context: &T::Context) -> Result<T, Error> {
    T::linear_projection(input, weight, true, context)
}

fn float_type<T: Tensor>(input: &T) -> Result<TensorElementType, Error> {
    input
        .element_type()
        .ok_or_else(|| Error::backend("Inkling 2 activation dtype is unavailable"))
}

fn scaled_clip<T: Tensor>(
    input: &T,
    gain: &T,
    threshold: f32,
    ordered_sum: bool,
    context: &T::Context,
) -> Result<T, Error> {
    let input_f32 = input.cast_float(TensorElementType::F32, context)?;
    let gain = gain.cast_float(TensorElementType::F32, context)?;
    clip_l2(
        &input_f32.multiply(&gain, context)?,
        threshold,
        ordered_sum,
        context,
    )?
    .cast_float(float_type(input)?, context)
}

fn clip_l2<T: Tensor>(
    input: &T,
    threshold: f32,
    ordered_sum: bool,
    context: &T::Context,
) -> Result<T, Error> {
    let scalar = |value| T::full_f32(value, &[1], context);
    let squared = input.square(context)?;
    let sum = if ordered_sum {
        eredu_nn::arithmetic::ordered_f32::sum_last(&squared, context)?
    } else {
        T::cascaded_f32_sum_last(&squared, context)?
    };
    let norm = sum.sqrt(context)?.add(&scalar(1e-6)?, context)?;
    let factor =
        scalar(threshold)?
            .divide(&norm, context)?
            .clip(&scalar(0.0)?, &scalar(1.0)?, context)?;
    input.multiply(&factor, context)
}
