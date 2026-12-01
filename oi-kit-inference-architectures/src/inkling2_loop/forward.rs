//! Block residuals, message controllers, and ordered execution of a decoder chunk.

mod pipeline;
pub use pipeline::{Inkling2PipelineBoundary, Inkling2PipelineBoundarySchema};

use oi_kit_inference_checkpoint::store::{ReadPolicy, TensorReadRequest, TensorSelection};
use oi_kit_inference_core::checkpoint_mechanisms::CheckpointParameterBackend;
use oi_kit_inference_nn::{Error, Index, NeuralBackend, Tensor, TensorElementType};

use crate::decoder::repeated::RepeatedDecoderSchedule;

use super::{
    artifact::DecoderLayout, attention::BoundProjection, DecoderArithmetic, DecoderAttention,
    PreparedDecoder, Text,
};

const RESIDUAL_NORM_EPSILON: f32 = 1e-6;

/// Logical visit and physical source coordinates of one decoder call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderStep {
    /// Unique KV and convolution state slot.
    pub logical: usize,
    /// Physical checkpoint block supplying this visit's weights.
    pub physical: usize,
    /// Canonical logical visit owning those immutable weights.
    pub parameter_owner: usize,
}

/// One learned cross-pass controller, with logical weight shapes in output/input order.
pub struct MessageController<T> {
    /// Low-rank projection of concatenated normalized input and message.
    pub down: T,
    /// Projection used by the forget gate.
    pub forget: T,
    /// Projection used by the message gain gate.
    pub gain: T,
}

impl<T: Tensor> MessageController<T> {
    fn precision(&self) -> [Option<TensorElementType>; 3] {
        [
            self.down.element_type(),
            self.forget.element_type(),
            self.gain.element_type(),
        ]
    }
}

/// Residual input weights used at one physical decoder block.
pub struct ResidualBlockWeights<T> {
    /// Physical block index used to bind these weights.
    pub physical: usize,
    /// Attention residual query, absent for the initial block.
    pub attention_query: Option<T>,
    /// Shared or separate Q/K/V normalization gains.
    pub attention_norm: [T; 3],
    /// Query for the input to the feed-forward branch.
    pub mlp_query: T,
    /// Feed-forward input normalization gain.
    pub mlp_norm: T,
    /// Four merged F32 queries in Q, K, V, MLP order.
    pub cross_pass_queries: Option<T>,
    /// Controllers in the same order as the merged queries.
    pub controllers: Option<[MessageController<T>; 4]>,
}

/// The two neural branches evaluated by the family block for one logical visit.
pub enum DecoderBranch<'a, T> {
    /// Attention including the causal convolution of its output.
    Attention {
        /// Visit identity for state access and parameter binding.
        step: DecoderStep,
        /// Separate normalized query input.
        query: &'a T,
        /// Separate normalized key input.
        key: &'a T,
        /// Separate normalized value input.
        value: &'a T,
    },
    /// Routed feed-forward including the causal convolution of its output.
    Mlp {
        /// Visit identity for state access and parameter binding.
        step: DecoderStep,
        /// Normalized feed-forward input.
        input: &'a T,
    },
}

#[derive(Clone)]
struct ResidualFrame<T> {
    hidden: T,
    // Completed rows are immutable FP32 unit-RMS values throughout the loop.
    completed: Vec<T>,
}

/// Live decoder residuals for a single prefill chunk or decode step.
///
/// Attention caches and convolution histories belong to each logical visit's
/// execution state. The chunk only retains the values read within this forward.
#[derive(Clone)]
pub struct DecoderChunk<T: Tensor> {
    schedule: RepeatedDecoderSchedule,
    residual_block_depth: usize,
    norm_epsilon: f32,
    activation_dtype: TensorElementType,
    arithmetic: DecoderArithmetic,
    frame: ResidualFrame<T>,
    prefix: Option<ResidualFrame<T>>,
    previous: Option<T>,
    next: usize,
}

/// Live transient tensor roots retained until a decoder visit settles.
pub type DecoderRetainedValues<'a, T> = std::iter::Flatten<std::array::IntoIter<&'a [T], 5>>;

/// Pinned final residual, normalization and unpadded score projection.
pub struct DecoderReadout<B: NeuralBackend> {
    query: B::Tensor,
    norm: B::Tensor,
    projection: BoundProjection<B>,
    vocabulary: i32,
    softcap: f32,
}

impl PreparedDecoder {
    /// Materializes and normalizes only the requested embedding positions.
    pub fn embed<B>(
        &self,
        tokens: &[u32],
        batch: i32,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        self.text.bind_embeddings::<B>(
            tokens,
            batch,
            |name, selection| self.materialize::<B>(name.into(), selection, materialization),
            context,
        )
    }

    /// Materializes the final projection over the model's unpadded score domain.
    pub fn load_readout<B>(
        &self,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DecoderReadout<B>, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        self.text.bind_readout::<B>(
            self.layout,
            |name, selection| self.materialize::<B>(name.into(), selection, materialization),
            context,
        )
    }

    /// Materializes the immutable residual and cross-pass parameters for one
    /// physical block. Later visits consume the same materialized block.
    pub fn load_residual_block<B>(
        &self,
        physical: usize,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ResidualBlockWeights<B::Tensor>, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        self.text.bind_residual_block(
            physical,
            self.layout,
            |key, selection| self.materialize::<B>(key, selection, materialization),
            context,
        )
    }

    pub(super) fn materialize<B>(
        &self,
        key: String,
        selection: TensorSelection,
        context: &B::MaterializationContext,
    ) -> Result<B::Tensor, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        let source = self
            .source()
            .acquire_lease(TensorReadRequest {
                key: self.layout.parameter_key(&key)?.into_owned(),
                selection,
                policy: ReadPolicy::RequireBounded,
            })
            .map_err(Error::backend_source)?;
        let pending = B::materialize(source, context).map_err(Error::backend_source)?;
        B::finish_materialization(pending).map_err(Error::backend_source)
    }

    /// Starts the family decoder from an admitted batch of input embeddings.
    pub fn begin_decoder<T: Tensor>(&self, embedded: T) -> Result<DecoderChunk<T>, Error> {
        self.text.begin_chunk(embedded)
    }
}

impl Text {
    pub(super) fn begin_chunk<T: Tensor>(&self, embedded: T) -> Result<DecoderChunk<T>, Error> {
        let [batch, tokens, width] = embedded.shape() else {
            return Err(Error::backend(
                "Inkling 2 embeddings must be [batch, tokens, hidden]",
            ));
        };
        if *batch <= 0 || *tokens <= 0 || usize::try_from(*width).ok() != Some(self.hidden_size) {
            return Err(Error::backend(
                "Inkling 2 embedding geometry differs from the checkpoint",
            ));
        }
        let activation_dtype = self.arithmetic.activation();
        if embedded.element_type() != Some(activation_dtype) {
            return Err(Error::backend(format!(
                "Inkling 2 embedding dtype {:?} differs from the selected {activation_dtype:?} activation policy",
                embedded.element_type(),
            )));
        }
        Ok(DecoderChunk {
            schedule: self.schedule().map_err(Error::backend_source)?,
            residual_block_depth: self.n_layers_per_attn_res_block,
            norm_epsilon: self.rms_norm_eps,
            activation_dtype,
            arithmetic: self.arithmetic,
            frame: ResidualFrame {
                hidden: embedded,
                completed: Vec::new(),
            },
            prefix: None,
            previous: None,
            next: 0,
        })
    }

    pub(super) fn bind_embeddings<B: NeuralBackend>(
        &self,
        tokens: &[u32],
        batch: i32,
        bind: impl Fn(&str, TensorSelection) -> Result<B::Tensor, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let batch_count = usize::try_from(batch)
            .ok()
            .filter(|&count| count > 0 && !tokens.is_empty() && tokens.len().is_multiple_of(count))
            .ok_or_else(|| Error::backend("Inkling 2 token rows do not form a nonempty batch"))?;
        let rows = i32::try_from(tokens.len() / batch_count).map_err(Error::backend_source)?;
        let width = i32::try_from(self.hidden_size).map_err(Error::backend_source)?;
        let indices = tokens
            .iter()
            .map(|&token| {
                usize::try_from(token)
                    .ok()
                    .filter(|&id| id < self.vocab_size)
                    .ok_or_else(|| {
                        Error::backend("Inkling 2 token lies outside the stored embedding table")
                    })
            })
            .collect::<Result<_, _>>()?;
        let input = bind(
            "model.llm.embed.weight",
            TensorSelection::Indices { axis: 0, indices },
        )?
        .reshape(&[batch, rows, width], context)?;
        let dtype = self.arithmetic.activation();
        let input = input.cast_float(dtype, context)?;
        let gain = bind("model.llm.embed_norm.weight", TensorSelection::Full)?;
        norm::<B>(&input, &gain, self.rms_norm_eps, dtype, context)
    }

    pub(super) fn bind_readout<B: NeuralBackend>(
        &self,
        layout: DecoderLayout,
        bind: impl Fn(&str, TensorSelection) -> Result<B::Tensor, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DecoderReadout<B>, Error> {
        let name = "model.llm.unembed.weight";
        let key = layout.parameter_key(name)?;
        let vocabulary = i32::try_from(self.unpadded_vocab_size).map_err(Error::backend_source)?;
        let packed = self.packed_projection_spec(
            &key,
            i32::try_from(self.hidden_size).map_err(Error::backend_source)?,
            i32::try_from(self.vocab_size).map_err(Error::backend_source)?,
        )?;
        let selection = if packed.is_some() {
            TensorSelection::Full
        } else {
            TensorSelection::Range {
                axis: 0,
                start: 0,
                end: self.unpadded_vocab_size,
            }
        };
        Ok(DecoderReadout {
            query: bind("model.llm.attn_res.output_query", TensorSelection::Full)?,
            norm: bind("model.llm.norm.weight", TensorSelection::Full)?,
            projection: BoundProjection::bind(
                bind(name, selection)?,
                packed,
                self.uses_q8_input(layout, name)?,
                context,
            )?,
            vocabulary,
            softcap: self.final_logit_softcapping,
        })
    }

    /// Binds residual equations through one reader over the canonical parameter namespace.
    pub(super) fn bind_residual_block<T: Tensor>(
        &self,
        physical: usize,
        layout: DecoderLayout,
        bind: impl Fn(String, TensorSelection) -> Result<T, Error>,
        context: &T::Context,
    ) -> Result<ResidualBlockWeights<T>, Error> {
        if physical >= self.num_hidden_layers {
            return Err(Error::backend(
                "Inkling 2 physical decoder block is out of range",
            ));
        }
        let root = format!("model.llm.layers.{physical}");
        let load = |name: String| bind(name, TensorSelection::Full);
        let attention_query = physical
            .checked_sub(1)
            .map(|query| load(format!("model.llm.attn_res.attn_queries.{query}")))
            .transpose()?;
        let attention_norm = if self.local_layer_ids.contains(&physical) {
            let norm = load(format!("{root}.attn_norm.weight"))?;
            [norm.clone(), norm.clone(), norm]
        } else {
            ["q", "k", "v"]
                .map(|input| load(format!("{root}.{input}_input_norm.weight")))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| Error::backend("Inkling 2 Q/K/V normalization requires three gains"))?
        };
        let repeat = &self.loop_config;
        let (cross_pass_queries, controllers) =
            if (repeat.core_start..repeat.core_end).contains(&physical) {
                let queries = if layout == DecoderLayout::Gguf {
                    load(format!("{root}.cross_pass_queries"))?
                } else {
                    let start = (physical - repeat.core_start)
                        .checked_mul(2)
                        .ok_or_else(|| Error::backend("Inkling 2 message query offset overflow"))?;
                    let query_pair = |suffix| {
                        bind(
                            format!("model.llm.middle_cycle_cross_pass_{suffix}"),
                            TensorSelection::Range {
                                axis: 0,
                                start,
                                end: start + 2,
                            },
                        )
                    };
                    let q_and_mlp = query_pair("queries")?;
                    let k_and_v = query_pair("kv_queries")?;
                    T::concatenate(
                        &[
                            q_and_mlp.index(&[Index::Range(0, 1)], context)?,
                            k_and_v,
                            q_and_mlp.index(&[Index::Range(1, 2)], context)?,
                        ],
                        0,
                        context,
                    )?
                };
                let controller = |role| {
                    let prefix = format!("{root}.controllers.{role}");
                    Ok::<_, Error>(MessageController {
                        down: load(format!("{prefix}.down_weight"))?,
                        forget: load(format!("{prefix}.forget_weight"))?,
                        gain: load(format!("{prefix}.gain_weight"))?,
                    })
                };
                (
                    Some(queries),
                    Some([
                        controller("attn")?,
                        controller("k")?,
                        controller("v")?,
                        controller("mlp")?,
                    ]),
                )
            } else {
                (None, None)
            };
        Ok(ResidualBlockWeights {
            physical,
            attention_query,
            attention_norm,
            mlp_query: load(format!("model.llm.attn_res.mlp_queries.{physical}"))?,
            mlp_norm: load(format!("{root}.mlp_norm.weight"))?,
            cross_pass_queries,
            controllers,
        })
    }
}

impl<T: Tensor> DecoderChunk<T> {
    pub(super) fn hidden(&self) -> &T {
        &self.frame.hidden
    }

    pub(super) fn retained_values(&self) -> DecoderRetainedValues<'_, T> {
        let prefix_hidden = self.prefix.as_ref().map(|frame| &frame.hidden);
        let prefix_completed = self
            .prefix
            .as_ref()
            .map_or(&[][..], |frame| frame.completed.as_slice());
        [
            std::slice::from_ref(&self.frame.hidden),
            self.frame.completed.as_slice(),
            prefix_hidden.map_or(&[], std::slice::from_ref),
            prefix_completed,
            self.previous.as_ref().map_or(&[], std::slice::from_ref),
        ]
        .into_iter()
        .flatten()
    }

    /// Returns the next invocation's exact state and parameter coordinates.
    pub fn next_step(&self) -> Option<DecoderStep> {
        let visit = self.schedule.visit(self.next)?;
        Some(DecoderStep {
            logical: visit.logical_block,
            physical: visit.physical_block,
            parameter_owner: visit.parameter_owner,
        })
    }

    /// Runs the loaded attention and routes the feed-forward branch through
    /// its selected expert implementation using the same visit state.
    pub fn advance_block<B, C>(
        &mut self,
        weights: &ResidualBlockWeights<T>,
        attention: &mut DecoderAttention<B>,
        state: &mut C,
        feed_forward: impl FnOnce(&T) -> Result<T, Error>,
        context: &T::Context,
    ) -> Result<(), Error>
    where
        B: NeuralBackend<Tensor = T>,
        C: oi_kit_inference_nn::AttentionCache<T>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    {
        self.advance_block_with_channels::<B, C>(
            weights,
            attention,
            state,
            |value, _| value,
            feed_forward,
            context,
            |_, _| Ok(()),
        )
    }

    pub(super) fn advance_block_with_channels<B, C>(
        &mut self,
        weights: &ResidualBlockWeights<T>,
        attention: &mut DecoderAttention<B>,
        state: &mut C,
        complete_channels: impl FnOnce(Result<T, Error>, usize) -> Result<T, Error>,
        feed_forward: impl FnOnce(&T) -> Result<T, Error>,
        context: &T::Context,
        observe_input: impl FnOnce(usize, &T) -> Result<(), Error>,
    ) -> Result<(), Error>
    where
        B: NeuralBackend<Tensor = T>,
        C: oi_kit_inference_nn::AttentionCache<T>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    {
        if weights.physical != attention.physical {
            return Err(Error::backend(
                "Inkling 2 attention and residual resources have different owners",
            ));
        }
        let mut feed_forward = Some(feed_forward);
        let mut complete_channels = Some(complete_channels);
        let cached_prefix = state.offset() > 0;
        let mut spans = std::mem::take(&mut attention.input_spans);
        let replay = if cached_prefix
            && self.frame.hidden.dim(1) == 1
            && T::supports_fixed_shape_replay(context)
        {
            self.next_step()
                .map(|step| spans.entry(step.logical).or_default())
        } else {
            None
        };
        let result = self.advance_observed::<B>(
            weights,
            cached_prefix,
            replay,
            |branch| match branch {
                DecoderBranch::Attention {
                    query, key, value, ..
                } => attention.forward_with_channels::<C>(
                    [query, key, value],
                    state,
                    complete_channels
                        .take()
                        .expect("one attention invocation per block"),
                    context,
                ),
                DecoderBranch::Mlp { input, .. } => {
                    let apply = feed_forward
                        .take()
                        .expect("one feed-forward invocation per block");
                    attention.convolve_mlp::<C>(&apply(input)?, state, context)
                }
            },
            context,
            observe_input,
        );
        attention.input_spans = spans;
        result
    }

    /// Executes one block's residual equations around its attention and routed MLP.
    ///
    /// Residual scratch is published only after both branches succeed. The
    /// caller owns the corresponding KV and convolution state transaction.
    pub fn advance<B: NeuralBackend<Tensor = T>>(
        &mut self,
        weights: &ResidualBlockWeights<T>,
        branch: impl FnMut(DecoderBranch<'_, T>) -> Result<T, Error>,
        context: &T::Context,
    ) -> Result<(), Error> {
        self.advance_observed::<B>(weights, false, None, branch, context, |_, _| Ok(()))
    }

    fn advance_observed<B: NeuralBackend<Tensor = T>>(
        &mut self,
        weights: &ResidualBlockWeights<T>,
        cached_prefix: bool,
        replay: Option<&mut [oi_kit_inference_runtime::FixedShapeRegion<T>; 2]>,
        mut branch: impl FnMut(DecoderBranch<'_, T>) -> Result<T, Error>,
        context: &T::Context,
        observe_input: impl FnOnce(usize, &T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let step = self
            .next_step()
            .ok_or_else(|| Error::backend("Inkling 2 decoder chunk is complete"))?;
        if weights.physical != step.physical
            || weights.attention_query.is_some() != (step.physical > 0)
        {
            return Err(Error::backend(
                "Inkling 2 residual weights belong to a different block",
            ));
        }
        let visit = self
            .schedule
            .visit(step.logical)
            .expect("current decoder step");
        let first_in_pass = step.physical == self.schedule.repeated_range().start;
        let mut frame = self.frame.clone();
        let mut prefix = self.prefix.clone();
        let mut previous = self.previous.clone();
        match (visit.pass, first_in_pass) {
            (Some(0), true) if self.schedule.pass_count() > 1 => prefix = Some(frame.clone()),
            (Some(pass), true) if pass > 0 => {
                let restart = prefix
                    .as_ref()
                    .ok_or_else(|| Error::backend("Inkling 2 loop prefix is absent"))?;
                let block_start = (restart.completed.len() + 1).min(frame.completed.len());
                previous = Some(residual_values::<B>(
                    &frame.completed[block_start..],
                    &frame.hidden,
                    self.arithmetic,
                    context,
                )?);
                frame = restart.clone();
                if pass + 1 == self.schedule.pass_count() {
                    prefix = None;
                }
            }
            (None, _) => previous = None,
            _ => {}
        }
        let base = frame.hidden;
        observe_input(step.logical, &base)?;
        let width = base.dim(2);
        let (attention_span, mlp_span) = replay.map_or((None, None), |[attention, mlp]| {
            (Some(attention), Some(mlp))
        });
        let supports_read = |queries: &T, entries: i32| {
            let count = match queries.shape() {
                [features] if *features == width => 1,
                [count, features] if *features == width => *count,
                _ => return false,
            };
            let arithmetic = match self.arithmetic {
                DecoderArithmetic::Bfloat16 => {
                    oi_kit_inference_nn::arithmetic::RowMixArithmetic::SharedQuery
                }
                DecoderArithmetic::OrderedFloat32 => {
                    oi_kit_inference_nn::arithmetic::RowMixArithmetic::Ordered
                }
            };
            T::supports_row_mix_replay(arithmetic, count, entries, width, context)
        };
        let completes_block = step.physical.is_multiple_of(self.residual_block_depth);
        let prepare_attention = || -> Result<Vec<T>, Error> {
            let normalized_base = normalize_residual::<B>(&base, self.arithmetic, context)?;
            let messages = previous
                .as_ref()
                .map(|values| {
                    let queries = weights
                        .cross_pass_queries
                        .as_ref()
                        .ok_or_else(|| Error::backend("Inkling 2 cross-pass queries are absent"))?;
                    let controllers = weights.controllers.as_ref().ok_or_else(|| {
                        Error::backend("Inkling 2 cross-pass controllers are absent")
                    })?;
                    if queries.shape() != [4, width] {
                        return Err(Error::backend(
                            "Inkling 2 cross-pass queries must have four rows",
                        ));
                    }
                    Ok((
                        read_residuals(
                            queries,
                            values,
                            self.activation_dtype,
                            self.arithmetic,
                            context,
                        )?,
                        controllers,
                    ))
                })
                .transpose()?;
            let attention_input = weights
                .attention_query
                .as_ref()
                .map(|query| {
                    let values = stack_residuals(
                        &frame.completed,
                        &normalized_base,
                        self.arithmetic,
                        context,
                    )?;
                    read_residuals(
                        query,
                        &values,
                        self.activation_dtype,
                        self.arithmetic,
                        context,
                    )
                })
                .transpose()?;
            let inputs = (0..3)
                .map(|index| match &attention_input {
                    Some(input) if input.dim(2) == 1 => message_at(input, 0, context),
                    Some(input) if input.dim(2) == 3 => message_at(input, index, context),
                    Some(_) => Err(Error::backend(
                        "Inkling 2 attention residual query count differs",
                    )),
                    None => Ok(base.clone()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut outputs = if let Some((messages, controllers)) = &messages {
                let reads = (0..3)
                    .map(|index| message_at(messages, index, context))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut outputs = Vec::with_capacity(3);
                let mut start = 0;
                // Admitted controllers can have different storage precisions.
                // Each bank shares the input cast and the ordered-dot policy.
                for bank in controllers[..3].chunk_by(|a, b| a.precision() == b.precision()) {
                    let end = start + bank.len();
                    outputs.extend(mix_messages::<B>(
                        &inputs[start..end],
                        &reads[start..end],
                        bank,
                        &weights.attention_norm[start..end],
                        self.norm_epsilon,
                        self.arithmetic,
                        cached_prefix,
                        context,
                    )?);
                    start = end;
                }
                outputs
            } else {
                inputs
                    .iter()
                    .zip(&weights.attention_norm)
                    .map(|(input, gain)| {
                        norm::<B>(
                            input,
                            gain,
                            self.norm_epsilon,
                            self.activation_dtype,
                            context,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            if completes_block {
                outputs.push(normalized_base);
            }
            if let Some((message, _)) = messages {
                outputs.push(message);
            }
            Ok(outputs)
        };
        let attention_span = attention_span.filter(|_| {
            weights
                .attention_query
                .as_ref()
                .is_none_or(|query| supports_read(query, frame.completed.len() as i32 + 1))
                && previous.as_ref().is_none_or(|bank| {
                    weights
                        .cross_pass_queries
                        .as_ref()
                        .is_some_and(|query| supports_read(query, bank.dim(2)))
                })
        });
        let mut inputs = if let Some(span) = attention_span {
            let controller_weights = weights
                .controllers
                .as_ref()
                .filter(|_| previous.is_some())
                .into_iter()
                .flat_map(|controllers| &controllers[..3])
                .flat_map(|controller| [&controller.down, &controller.forget, &controller.gain]);
            let bindings = std::iter::once(&base)
                .chain(&frame.completed)
                .chain(weights.attention_query.iter())
                .chain(&weights.attention_norm)
                .chain(previous.iter())
                .chain(
                    weights
                        .cross_pass_queries
                        .as_ref()
                        .filter(|_| previous.is_some()),
                )
                .chain(controller_weights)
                .collect::<Vec<_>>();
            span.run(&bindings, context, prepare_attention)?
        } else {
            prepare_attention()?
        };
        let messages = if previous.is_some() {
            Some((
                inputs
                    .pop()
                    .ok_or_else(|| Error::backend("missing prepared decoder messages"))?,
                weights
                    .controllers
                    .as_ref()
                    .ok_or_else(|| Error::backend("missing decoder controllers"))?,
            ))
        } else {
            None
        };
        if completes_block {
            frame.completed.push(
                inputs
                    .pop()
                    .ok_or_else(|| Error::backend("missing completed residual row"))?,
            );
        }
        let [query, key, value]: [T; 3] = inputs
            .try_into()
            .map_err(|_| Error::backend("expected three prepared decoder inputs"))?;
        let attention = branch(DecoderBranch::Attention {
            step,
            query: &query,
            key: &key,
            value: &value,
        })?;
        validate_branch(&base, &attention)?;
        let attention = attention.cast_float(TensorElementType::F32, context)?;
        let residual = if completes_block {
            attention
        } else {
            base.cast_float(TensorElementType::F32, context)?
                .add(&attention, context)?
        };
        let prepare_mlp = || -> Result<T, Error> {
            let values =
                residual_values::<B>(&frame.completed, &residual, self.arithmetic, context)?;
            let input = message_at(
                &read_residuals(
                    &weights.mlp_query,
                    &values,
                    self.activation_dtype,
                    self.arithmetic,
                    context,
                )?,
                0,
                context,
            )?;
            match &messages {
                Some((messages, controllers)) => mix_messages::<B>(
                    std::slice::from_ref(&input),
                    &[message_at(messages, 3, context)?],
                    &controllers[3..],
                    std::slice::from_ref(&weights.mlp_norm),
                    self.norm_epsilon,
                    self.arithmetic,
                    cached_prefix,
                    context,
                )?
                .pop()
                .ok_or_else(|| Error::backend("missing MLP controller output")),
                None => norm::<B>(
                    &input,
                    &weights.mlp_norm,
                    self.norm_epsilon,
                    self.activation_dtype,
                    context,
                ),
            }
        };
        let input = if let Some(span) =
            mlp_span.filter(|_| supports_read(&weights.mlp_query, frame.completed.len() as i32 + 1))
        {
            let message_inputs = messages.iter().flat_map(|(message, controllers)| {
                let controller = &controllers[3];
                [
                    message,
                    &controller.down,
                    &controller.forget,
                    &controller.gain,
                ]
            });
            let bindings = [&residual, &weights.mlp_query, &weights.mlp_norm]
                .into_iter()
                .chain(&frame.completed)
                .chain(message_inputs)
                .collect::<Vec<_>>();
            let [value]: [T; 1] = span
                .run(&bindings, context, || Ok(vec![prepare_mlp()?]))?
                .try_into()
                .map_err(|_| Error::backend("expected one prepared feed-forward input"))?;
            value
        } else {
            prepare_mlp()?
        };
        let mlp = branch(DecoderBranch::Mlp {
            step,
            input: &input,
        })?;
        validate_branch(&residual, &mlp)?;
        frame.hidden = residual
            .add(&mlp.cast_float(TensorElementType::F32, context)?, context)?
            .cast_float(self.activation_dtype, context)?;
        self.frame = frame;
        self.prefix = prefix;
        self.previous = previous;
        self.next += 1;
        Ok(())
    }

    /// Applies the final residual read and learned output normalization.
    pub fn finish<B: NeuralBackend<Tensor = T>>(
        &self,
        output_query: &T,
        output_norm: &T,
        context: &T::Context,
    ) -> Result<T, Error> {
        if self.next != self.schedule.logical_count() {
            return Err(Error::backend("Inkling 2 decoder has unexecuted visits"));
        }
        let values = residual_values::<B>(
            &self.frame.completed,
            &self.frame.hidden,
            self.arithmetic,
            context,
        )?;
        let input = message_at(
            &read_residuals(
                output_query,
                &values,
                self.activation_dtype,
                self.arithmetic,
                context,
            )?,
            0,
            context,
        )?;
        norm::<B>(
            &input,
            output_norm,
            self.norm_epsilon,
            self.activation_dtype,
            context,
        )
    }

    /// Completes the residual stream and emits F32 soft-capped vocabulary scores.
    pub fn scores<B: NeuralBackend<Tensor = T>>(
        &self,
        readout: &mut DecoderReadout<B>,
        context: &T::Context,
    ) -> Result<T, Error> {
        self.scores_observed::<B>(readout, false, context, |_| Ok(()))
    }

    pub(super) fn scores_observed<B: NeuralBackend<Tensor = T>>(
        &self,
        readout: &mut DecoderReadout<B>,
        final_position: bool,
        context: &T::Context,
        observe: impl FnOnce(&T) -> Result<(), Error>,
    ) -> Result<T, Error> {
        let hidden = self.finish::<B>(&readout.query, &readout.norm, context)?;
        observe(&hidden)?;
        let hidden = if final_position {
            crate::decoder::final_hidden_position(&hidden, context)?
        } else {
            hidden
        };
        readout.project(&hidden, context)
    }
}

impl<B: NeuralBackend> DecoderReadout<B> {
    fn project(
        &mut self,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let scores = self.projection.apply(hidden, context)?;
        let scores = if scores.shape().last() == Some(&self.vocabulary) {
            scores
        } else {
            let mut selection = vec![Index::Full; scores.shape().len()];
            *selection.last_mut().expect("readout has a vocabulary axis") =
                Index::Range(0, self.vocabulary);
            scores.index(&selection, context)?
        };
        let softcap = B::Tensor::full_f32(self.softcap, &[1], context)?;
        scores
            .cast_float(TensorElementType::F32, context)?
            .divide(&softcap, context)?
            .tanh(context)?
            .multiply_scalar(self.softcap, context)
    }
}

fn residual_values<B: NeuralBackend>(
    complete: &[B::Tensor],
    current: &B::Tensor,
    arithmetic: DecoderArithmetic,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let current = normalize_residual::<B>(current, arithmetic, context)?;
    stack_residuals(complete, &current, arithmetic, context)
}

fn normalize_residual<B: NeuralBackend>(
    current: &B::Tensor,
    arithmetic: DecoderArithmetic,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let value = current.cast_float(TensorElementType::F32, context)?;
    if arithmetic == DecoderArithmetic::OrderedFloat32 {
        B::ordered_f32_unit_rms(&value, RESIDUAL_NORM_EPSILON, context)
    } else {
        B::rms_norm_without_weight(&value, RESIDUAL_NORM_EPSILON, context)
    }
}

fn stack_residuals<T: Tensor>(
    complete: &[T],
    current: &T,
    arithmetic: DecoderArithmetic,
    context: &T::Context,
) -> Result<T, Error> {
    let mut values = complete.to_vec();
    if arithmetic == DecoderArithmetic::OrderedFloat32 {
        values.reverse();
    }
    values.push(current.clone());
    T::stack(&values, 2, context)
}

fn read_residuals<T: Tensor>(
    queries: &T,
    values: &T,
    activation_dtype: TensorElementType,
    arithmetic: DecoderArithmetic,
    context: &T::Context,
) -> Result<T, Error> {
    let width = values.dim(3);
    let query_count = match queries.shape() {
        [extent] if *extent == width => 1,
        [count, extent] if *count > 0 && *extent == width => *count,
        _ => return Err(Error::backend("Inkling 2 residual query geometry differs")),
    };
    if arithmetic == DecoderArithmetic::OrderedFloat32 {
        return T::ordered_f32_row_mix(
            values,
            queries,
            query_count,
            (width as f32).sqrt().recip(),
            context,
        );
    }
    let queries = queries
        .cast_float(TensorElementType::F32, context)?
        .reshape(&[1, 1, query_count, width], context)?;
    let scale = (width as f32).sqrt().recip();
    if activation_dtype == TensorElementType::Bf16 {
        return T::shared_query_f32_attention(&queries, values, scale, context);
    }
    let scores = T::matmul(&queries, &values.swap_axes(2, 3, context)?, context)?
        .multiply_scalar(scale, context)?;
    let probabilities = scores.softmax_axis(-1, true, context)?;
    T::matmul(&probabilities, values, context)
}

fn message_at<T: Tensor>(stack: &T, index: i32, context: &T::Context) -> Result<T, Error> {
    stack.index(&[Index::Full, Index::Full, Index::At(index)], context)
}

pub(super) fn norm<B: NeuralBackend>(
    input: &B::Tensor,
    gain: &B::Tensor,
    epsilon: f32,
    output: TensorElementType,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    if output == TensorElementType::Bf16 {
        return B::rms_norm_f32_with_weight(input, gain, epsilon, output, context);
    }
    let input = input.cast_float(TensorElementType::F32, context)?;
    let gain = gain.cast_float(TensorElementType::F32, context)?;
    B::rms_norm_with_weight(&input, &gain, epsilon, context)?.cast_float(output, context)
}

fn mix_messages<B: NeuralBackend>(
    inputs: &[B::Tensor],
    messages: &[B::Tensor],
    controllers: &[MessageController<B::Tensor>],
    norm_gains: &[B::Tensor],
    epsilon: f32,
    arithmetic: DecoderArithmetic,
    cached_prefix: bool,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<Vec<B::Tensor>, Error> {
    use oi_kit_inference_nn::arithmetic::{
        project_banks, GatedRmsArithmetic, ProjectionArithmetic,
    };
    let output_dtype = arithmetic.activation();
    let input =
        B::Tensor::stack(inputs, 0, context)?.cast_float(TensorElementType::F32, context)?;
    let message =
        B::Tensor::stack(messages, 0, context)?.cast_float(TensorElementType::F32, context)?;
    let [down_dtype, forget_dtype, gain_dtype] = controllers[0].precision();
    let dtype =
        down_dtype.ok_or_else(|| Error::backend("Inkling 2 controller precision is absent"))?;
    let ordered = arithmetic == DecoderArithmetic::OrderedFloat32
        && [down_dtype, forget_dtype, gain_dtype] == [Some(TensorElementType::F32); 3];
    let normalize = |value: &B::Tensor| {
        if ordered {
            B::ordered_f32_unit_rms(value, epsilon, context)
        } else {
            B::rms_norm_without_weight(value, epsilon, context)
        }
    };
    let features =
        B::Tensor::concatenate(&[normalize(&input)?, normalize(&message)?], -1, context)?
            .cast_float(dtype, context)?;
    let projection = if ordered {
        ProjectionArithmetic::OrderedF32
    } else {
        ProjectionArithmetic::Linear
    };
    let down = controllers.iter().map(|c| &c.down).collect::<Vec<_>>();
    let low_rank = project_banks::<B>(&features, &down, projection, context)?;
    let gates = controllers
        .iter()
        .map(|c| &c.forget)
        .chain(controllers.iter().map(|c| &c.gain))
        .collect::<Vec<_>>();
    // A verifier block uses the same gate reduction as one cached position.
    let gates = if arithmetic == DecoderArithmetic::Bfloat16 && cached_prefix {
        project_banks::<B>(
            &low_rank,
            &gates,
            ProjectionArithmetic::IndependentF32,
            context,
        )?
    } else {
        let weights = gates
            .iter()
            .map(|w| w.cast_float(TensorElementType::F32, context))
            .collect::<Result<Vec<_>, _>>()?;
        project_banks::<B>(
            &low_rank.cast_float(TensorElementType::F32, context)?,
            &weights.iter().collect::<Vec<_>>(),
            projection,
            context,
        )?
    };
    let banks = controllers.len() as i32;
    let gated_rms = match arithmetic {
        DecoderArithmetic::Bfloat16 => Some(GatedRmsArithmetic::PairedBf16),
        DecoderArithmetic::OrderedFloat32 if ordered => Some(GatedRmsArithmetic::OrderedF32),
        _ => None,
    };
    if let Some(profile) = gated_rms.filter(|_| cached_prefix && input.shape()[1..3] == [1, 1]) {
        let gain = B::Tensor::stack(norm_gains, 0, context)?;
        if let Some(normalized) =
            B::try_tanh_gated_rms(&input, &message, &gates, &gain, epsilon, profile, context)?
        {
            return (0..banks)
                .map(|i| normalized.index(&[Index::At(i)], context))
                .collect();
        }
    }
    use oi_kit_inference_nn::arithmetic::ScalarF32Activation;
    let activated = match arithmetic {
        DecoderArithmetic::Bfloat16 => {
            B::Tensor::scalar_f32_activation(&gates, ScalarF32Activation::PairedTanh, context)
        }
        DecoderArithmetic::OrderedFloat32 if ordered => {
            B::Tensor::scalar_f32_activation(&gates, ScalarF32Activation::Tanh, context)
        }
        DecoderArithmetic::OrderedFloat32 => gates.tanh(context),
    }?;
    let forget = activated.index(&[Index::Range(0, banks)], context)?;
    let gain = activated.index(&[Index::Range(banks, 2 * banks)], context)?;
    let retained = if ordered {
        input.subtract(&forget.multiply(&input, context)?, context)?
    } else {
        B::Tensor::full_f32(1.0, &[1], context)?
            .subtract(&forget, context)?
            .multiply(&input, context)?
    };
    let merged = retained.add(&gain.multiply(&message, context)?, context)?;
    (0..banks)
        .map(|i| {
            norm::<B>(
                &merged.index(&[Index::At(i)], context)?,
                &norm_gains[i as usize],
                epsilon,
                output_dtype,
                context,
            )
        })
        .collect()
}

fn validate_branch<T: Tensor>(reference: &T, output: &T) -> Result<(), Error> {
    if reference.shape() != output.shape() {
        return Err(Error::backend(
            "Inkling 2 branch changed the decoder hidden geometry",
        ));
    }
    Ok(())
}
