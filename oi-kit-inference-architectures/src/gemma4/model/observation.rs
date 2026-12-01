//! Component seams over Gemma's shared block equations and assembled text stream.
use super::*;
use crate::decoder::ComponentInstrumentation;

impl<B: GroupedNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> GemmaKernel<B> {
    // All ordinary and observed entry points must share this preparation.
    pub(super) fn text_block_inputs(
        &self,
        index: usize,
        hidden: &B::Tensor,
        forward: &ForwardContext<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(Option<B::Tensor>, Option<B::Tensor>), Error> {
        let policy = self
            .args
            .text
            .layer_policy(index)
            .ok_or_else(|| Error::backend("missing Gemma 4 layer policy"))?;
        let window = policy
            .attention
            .window()
            .map(|window| window.get() as i32 - 1);
        let mask = if forward.mask.is_some() || hidden.dim(1) <= 1 {
            None
        } else if forward.image_spans.is_empty() {
            Some(B::causal_mask(
                hidden.dim(1),
                forward.position_offset,
                window,
                context,
            )?)
        } else {
            Some(
                oi_kit_inference_nn::attention_mask::causal_mask_with_bidirectional_spans(
                    hidden.dim(1),
                    forward.position_offset,
                    window,
                    &forward.image_spans,
                    context,
                )?,
            )
        };
        let per_layer_input = forward
            .per_layer_inputs
            .as_ref()
            .map(|inputs| {
                inputs.index(
                    &[
                        Index::Full,
                        Index::Full,
                        Index::At(index as i32),
                        Index::Full,
                    ],
                    context,
                )
            })
            .transpose()?;
        Ok((mask, per_layer_input))
    }

    fn component_text_entry<O>(
        &self,
        index: usize,
        hidden: &B::Tensor,
        observer: &mut O,
    ) -> Result<Option<B::Tensor>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if index != 0 {
            return Ok(None);
        }
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        ComponentInstrumentation::new("readout", &mut borrowed)
            .apply("embedding", hidden.clone())
            .map(Some)
    }

    pub(super) fn finish_components<O>(
        &mut self,
        hidden: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.static_modules.text.project_logits_instrumented(
            hidden,
            self.args.text.final_logit_softcapping,
            parallel,
            context,
            &mut ComponentInstrumentation::new("readout", &mut borrowed),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_components<S, P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if group != 2 {
            return <Self as RoutedComponentKernel<B, S>>::execute_routed(
                self,
                self.definition.unit_address(group, index)?,
                unit,
                hidden,
                state,
                forward,
                pass,
                provider,
                context,
            );
        }
        let entry = self.component_text_entry(index, hidden, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let Unit::Text(block) = unit else {
            return Err(Error::backend("Gemma 4 observed text unit/group mismatch"));
        };
        let (generated_mask, per_layer_input) =
            self.text_block_inputs(index, hidden, forward, context)?;
        let state_ordinal = self.attention_state_ordinal(index, state.layout().len())?;
        let path = format!("model.language_model.layers.{index}");
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        block.forward_with_provider_observed(
            BlockInput {
                hidden,
                mask: forward.mask.as_ref().or(generated_mask.as_ref()),
                cache: Some(state.layer(state_ordinal).map_err(Error::backend)?),
                shared: &mut forward.shared,
                per_layer_input: per_layer_input.as_ref(),
                rotary_position: Some(RotaryPosition::Offset(forward.position_offset)),
            },
            pass,
            provider,
            context,
            &mut ComponentInstrumentation::new(&path, &mut borrowed),
        )
    }
}

impl<
        B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend,
    > GemmaKernel<B>
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_components_parallel<S, P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        pass: ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if group != 2 {
            return <Self as ParallelRoutedComponentKernel<B, S>>::execute_parallel_routed(
                self,
                self.definition.unit_address(group, index)?,
                unit,
                hidden,
                state,
                forward,
                pass,
                provider,
                parallel,
                context,
            );
        }
        let entry = self.component_text_entry(index, hidden, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let Unit::Text(block) = unit else {
            return Err(Error::backend("Gemma 4 observed text unit/group mismatch"));
        };
        let (generated_mask, per_layer_input) =
            self.text_block_inputs(index, hidden, forward, context)?;
        let state_ordinal = self.attention_state_ordinal(index, state.layout().len())?;
        let path = format!("model.language_model.layers.{index}");
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        block.forward_parallel_with_provider_observed(
            BlockInput {
                hidden,
                mask: forward.mask.as_ref().or(generated_mask.as_ref()),
                cache: Some(state.layer(state_ordinal).map_err(Error::backend)?),
                shared: &mut forward.shared,
                per_layer_input: per_layer_input.as_ref(),
                rotary_position: Some(RotaryPosition::Offset(forward.position_offset)),
            },
            pass,
            provider,
            parallel,
            context,
            &mut ComponentInstrumentation::new(&path, &mut borrowed),
        )
    }
}
