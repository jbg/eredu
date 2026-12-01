//! Component hooks share the ordinary text, media assembly, and readout drivers.
use super::*;
use crate::decoder::ComponentInstrumentation;

impl<B: GroupedNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> MuseKernel<B> {
    fn observed_text_entry<O>(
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
        // The first text unit consumes the completed text/media assembly. Later
        // pipeline stages must not report their received residual as an embedding.
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        ComponentInstrumentation::new("readout", &mut borrowed)
            .apply("embedding", hidden.clone())
            .map(Some)
    }

    pub(super) fn finish_text_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if parallel.is_some() && self.parallel_geometry.is_none() {
            return Err(Error::backend(
                "Muse-Glimmer model was not built with rank-local geometry",
            ));
        }
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.static_modules.text.logits_instrumented(
            hidden,
            parallel,
            context,
            &mut ComponentInstrumentation::new("readout", &mut borrowed),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_text_observed<S, P, O>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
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
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let (group, index) = (address.group(), address.index());
        if group != 1 {
            return <Self as oi_kit_inference_runtime::ComponentEquations<B, S>>::execute(
                self, address, unit, hidden, state, forward, context,
            );
        }
        let Unit::Text(unit) = unit else {
            return Err(Error::backend("Muse-Glimmer observed unit/group mismatch"));
        };
        let entry = self.observed_text_entry(index, hidden, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let path = &self.definition.unit(group, index)?.path;
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        unit.forward_with_provider_observed(
            hidden,
            forward.mask.as_ref(),
            Some(
                state
                    .layer(self.local_state_ordinal(index)?)
                    .map_err(Error::backend)?,
            ),
            pass,
            provider,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
        )
    }
}

impl<
        B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend,
    > MuseKernel<B>
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_text_parallel_observed<S, P, O>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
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
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let (group, index) = (address.group(), address.index());
        if group != 1 {
            return <Self as oi_kit_inference_runtime::ParallelComponentKernel<B, S>>::execute_parallel(
                self, address, unit, hidden, state, forward, parallel, context,
            );
        }
        let Unit::Text(unit) = unit else {
            return Err(Error::backend("Muse-Glimmer observed unit/group mismatch"));
        };
        let entry = self.observed_text_entry(index, hidden, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let path = &self.definition.unit(group, index)?.path;
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        unit.forward_parallel_with_provider_observed(
            hidden,
            forward.mask.as_ref(),
            Some(
                state
                    .layer(self.local_state_ordinal(index)?)
                    .map_err(Error::backend)?,
            ),
            pass,
            provider,
            parallel,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
        )
    }
}
