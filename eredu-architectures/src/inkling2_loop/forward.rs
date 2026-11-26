//! Block residuals, message controllers, and ordered execution of a decoder chunk.

mod pipeline;
pub use pipeline::{Inkling2PipelineBoundary, Inkling2PipelineBoundarySchema};

use eredu_checkpoint::store::{ReadPolicy, TensorReadRequest, TensorSelection};
use eredu_core::checkpoint_mechanisms::CheckpointParameterBackend;
use eredu_nn::{Error, Index, NeuralBackend, Tensor, TensorElementType};

use crate::decoder::repeated::RepeatedDecoderSchedule;

use super::{
    artifact::DecoderLayout, attention::Projection, DecoderArithmetic, DecoderAttention,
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
pub struct DecoderReadout<T> {
    query: T,
    norm: T,
    projection: Projection<T>,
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
        context: &B::MaterializationContext,
    ) -> Result<DecoderReadout<B::Tensor>, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        self.text.bind_readout(self.layout, |name, selection| {
            self.materialize::<B>(name.into(), selection, context)
        })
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

    pub(super) fn bind_readout<T: Tensor>(
        &self,
        layout: DecoderLayout,
        bind: impl Fn(&str, TensorSelection) -> Result<T, Error>,
    ) -> Result<DecoderReadout<T>, Error> {
        Ok(DecoderReadout {
            query: bind("model.llm.attn_res.output_query", TensorSelection::Full)?,
            norm: bind("model.llm.norm.weight", TensorSelection::Full)?,
            projection: Projection::new(
                bind(
                    "model.llm.unembed.weight",
                    TensorSelection::Range {
                        axis: 0,
                        start: 0,
                        end: self.unpadded_vocab_size,
                    },
                )?,
                self.uses_q8_input(layout, "model.llm.unembed.weight")?,
            ),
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
        C: eredu_nn::AttentionCache<T> + eredu_runtime::RuntimeStateComponents<B>,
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
        C: eredu_nn::AttentionCache<T> + eredu_runtime::RuntimeStateComponents<B>,
    {
        if weights.physical != attention.physical {
            return Err(Error::backend(
                "Inkling 2 attention and residual resources have different owners",
            ));
        }
        let mut feed_forward = Some(feed_forward);
        let mut complete_channels = Some(complete_channels);
        let cached_prefix = state.offset() > 0;
        self.advance_observed::<B>(
            weights,
            cached_prefix,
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
        )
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
        self.advance_observed::<B>(weights, false, branch, context, |_, _| Ok(()))
    }

    fn advance_observed<B: NeuralBackend<Tensor = T>>(
        &mut self,
        weights: &ResidualBlockWeights<T>,
        cached_prefix: bool,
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
        let messages = previous
            .as_ref()
            .map(|values| {
                let queries = weights
                    .cross_pass_queries
                    .as_ref()
                    .ok_or_else(|| Error::backend("Inkling 2 cross-pass queries are absent"))?;
                let controllers = weights
                    .controllers
                    .as_ref()
                    .ok_or_else(|| Error::backend("Inkling 2 cross-pass controllers are absent"))?;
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
                let values =
                    residual_values::<B>(&frame.completed, &base, self.arithmetic, context)?;
                read_residuals(
                    query,
                    &values,
                    self.activation_dtype,
                    self.arithmetic,
                    context,
                )
            })
            .transpose()?;
        let qkv = [0, 1, 2].map(|index| {
            let input = match &attention_input {
                Some(input) if input.dim(2) == 1 => message_at(input, 0, context)?,
                Some(input) if input.dim(2) == 3 => message_at(input, index, context)?,
                Some(_) => {
                    return Err(Error::backend(
                        "Inkling 2 attention residual query count differs",
                    ))
                }
                None => base.clone(),
            };
            let input = match &messages {
                Some((messages, controllers)) => mix_message::<B>(
                    &input,
                    &message_at(messages, index, context)?,
                    &controllers[index as usize],
                    self.norm_epsilon,
                    self.arithmetic,
                    cached_prefix,
                    context,
                )?,
                None => input,
            };
            norm::<B>(
                &input,
                &weights.attention_norm[index as usize],
                self.norm_epsilon,
                self.activation_dtype,
                context,
            )
        });
        let [query, key, value] = qkv;
        let attention = branch(DecoderBranch::Attention {
            step,
            query: &query?,
            key: &key?,
            value: &value?,
        })?;
        validate_branch(&base, &attention)?;
        let attention = attention.cast_float(TensorElementType::F32, context)?;
        let residual = if step.physical.is_multiple_of(self.residual_block_depth) {
            frame.completed.push(base);
            attention
        } else {
            base.cast_float(TensorElementType::F32, context)?
                .add(&attention, context)?
        };
        let values = residual_values::<B>(&frame.completed, &residual, self.arithmetic, context)?;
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
        let input = match &messages {
            Some((messages, controllers)) => mix_message::<B>(
                &input,
                &message_at(messages, 3, context)?,
                &controllers[3],
                self.norm_epsilon,
                self.arithmetic,
                cached_prefix,
                context,
            )?,
            None => input,
        };
        let input = norm::<B>(
            &input,
            &weights.mlp_norm,
            self.norm_epsilon,
            self.activation_dtype,
            context,
        )?;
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
        readout: &DecoderReadout<T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        self.scores_observed::<B>(readout, context, |_| Ok(()))
    }

    pub(super) fn scores_observed<B: NeuralBackend<Tensor = T>>(
        &self,
        readout: &DecoderReadout<T>,
        context: &T::Context,
        observe: impl FnOnce(&T) -> Result<(), Error>,
    ) -> Result<T, Error> {
        let hidden = self.finish::<B>(&readout.query, &readout.norm, context)?;
        observe(&hidden)?;
        readout.project(&hidden, context)
    }
}

impl<T: Tensor> DecoderReadout<T> {
    fn project(&self, hidden: &T, context: &T::Context) -> Result<T, Error> {
        let softcap = T::full_f32(self.softcap, &[1], context)?;
        self.projection
            .apply(hidden, context)?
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
    let mut values = complete
        .iter()
        .map(|state| state.cast_float(TensorElementType::F32, context))
        .collect::<Result<Vec<_>, _>>()?;
    // The Ordered FP32 depth read prepends each completed block before the current residual.
    if arithmetic == DecoderArithmetic::OrderedFloat32 {
        values.reverse();
    }
    values.push(current.cast_float(TensorElementType::F32, context)?);
    let stacked = B::Tensor::stack(&values, 2, context)?;
    if arithmetic == DecoderArithmetic::OrderedFloat32 {
        rms_norm_f32::<B>(&stacked, RESIDUAL_NORM_EPSILON, context)
    } else {
        B::rms_norm_without_weight(&stacked, RESIDUAL_NORM_EPSILON, context)
    }
}

pub(super) fn rms_norm_f32<B: NeuralBackend>(
    input: &B::Tensor,
    epsilon: f32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let width = input
        .shape()
        .last()
        .copied()
        .filter(|&width| width > 0)
        .ok_or_else(|| Error::backend("Inkling 2 FP32 RMS requires a positive final axis"))?;
    let unit_gain = B::Tensor::full_f32(1.0, &[width], context)?;
    B::rms_norm_with_weight(input, &unit_gain, epsilon, context)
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
        return eredu_nn::arithmetic::ordered_f32::mix_rows(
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
    let scores = if activation_dtype == TensorElementType::Bf16 {
        T::shared_f32_query_scores(&queries, values, context)?
    } else {
        T::matmul(&queries, &values.swap_axes(2, 3, context)?, context)?
    }
    .multiply_scalar((width as f32).sqrt().recip(), context)?;
    let probabilities = if activation_dtype == TensorElementType::Bf16 {
        eredu_nn::arithmetic::four_lane_f32_softmax(&scores, context)?
    } else {
        scores.softmax_axis(-1, true, context)?
    };
    if activation_dtype == TensorElementType::Bf16 {
        T::f32_attention_values(&probabilities, values, context)
    } else {
        T::matmul(&probabilities, values, context)
    }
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
    let input = input.cast_float(TensorElementType::F32, context)?;
    let gain = gain.cast_float(TensorElementType::F32, context)?;
    let normalized = if output == TensorElementType::Bf16 {
        B::rms_norm_without_weight(&input, epsilon, context)?.multiply(&gain, context)?
    } else {
        B::rms_norm_with_weight(&input, &gain, epsilon, context)?
    };
    normalized.cast_float(output, context)
}

fn mix_message<B: NeuralBackend>(
    input: &B::Tensor,
    message: &B::Tensor,
    controller: &MessageController<B::Tensor>,
    epsilon: f32,
    arithmetic: DecoderArithmetic,
    cached_prefix: bool,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let input = input.cast_float(TensorElementType::F32, context)?;
    let message = message.cast_float(TensorElementType::F32, context)?;
    let dtype = controller
        .down
        .element_type()
        .ok_or_else(|| Error::backend("Inkling 2 controller precision is absent"))?;
    let ordered = arithmetic == DecoderArithmetic::OrderedFloat32
        && dtype == TensorElementType::F32
        && controller.gain.element_type() == Some(dtype)
        && controller.forget.element_type() == Some(dtype);
    let normalize = |value: &B::Tensor| {
        if ordered {
            rms_norm_f32::<B>(value, epsilon, context)
        } else {
            B::rms_norm_without_weight(value, epsilon, context)
        }
    };
    let features = B::Tensor::concatenate(&[normalize(&input)?, normalize(&message)?], 2, context)?
        .cast_float(dtype, context)?;
    let project = |input: &B::Tensor, weight: &B::Tensor| {
        if ordered {
            B::ordered_f32_projection(input, weight, context)
        } else {
            B::Tensor::linear_projection(input, weight, true, context)
        }
    };
    let low_rank =
        project(&features, &controller.down)?.cast_float(TensorElementType::F32, context)?;
    let gate = |weight: &B::Tensor| {
        let weight = weight.cast_float(TensorElementType::F32, context)?;
        // Verification can evaluate several positions with one cached prefix.
        // Retain the same FP32 gate reduction as independent greedy decoding.
        let projected = if arithmetic == DecoderArithmetic::Bfloat16 && cached_prefix {
            B::independent_f32_projection(&low_rank, &weight, context)?
        } else {
            project(&low_rank, &weight)?
        };
        match arithmetic {
            DecoderArithmetic::Bfloat16 => {
                eredu_nn::arithmetic::paired_tanh_f32(&projected, context)
            }
            DecoderArithmetic::OrderedFloat32 if ordered => {
                eredu_nn::arithmetic::ordered_f32::tanh(&projected, context)
            }
            DecoderArithmetic::OrderedFloat32 => projected.tanh(context),
        }
    };
    let forget = gate(&controller.forget)?;
    let retained = if ordered {
        input.subtract(&forget.multiply(&input, context)?, context)?
    } else {
        B::Tensor::full_f32(1.0, &[1], context)?
            .subtract(&forget, context)?
            .multiply(&input, context)?
    };
    retained.add(
        &gate(&controller.gain)?.multiply(&message, context)?,
        context,
    )
}

fn validate_branch<T: Tensor>(reference: &T, output: &T) -> Result<(), Error> {
    if reference.shape() != output.shape() {
        return Err(Error::backend(
            "Inkling 2 branch changed the decoder hidden geometry",
        ));
    }
    Ok(())
}
