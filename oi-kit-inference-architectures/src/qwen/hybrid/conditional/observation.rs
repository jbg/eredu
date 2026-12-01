//! Target component seams over the ordinary conditional block and media drivers.
use super::*;

impl<B: GroupedNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> ConditionalKernel<B> {
    fn observed_target_entry<O>(
        &self,
        group: usize,
        index: usize,
        hidden: &B::Tensor,
        forward: &mut ConditionalForwardContext<B::Tensor>,
        observer: &mut O,
    ) -> Result<Option<B::Tensor>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if group != 1 || index != 0 {
            return Ok(None);
        }
        // Group entry has already assembled text and media. Observe the value
        // consumed by the first target block, including on a later PP rank.
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        let mut instrumentation =
            crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed);
        let hidden = instrumentation.apply("embedding", hidden.clone())?;
        forward.embedded = hidden.clone();
        Ok(Some(hidden))
    }

    pub(super) fn forward_target_observed<S, P, O>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut ConditionalUnit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ConditionalForwardContext<B::Tensor>,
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
        if group == 0 {
            return <Self as oi_kit_inference_runtime::ComponentEquations<B, S>>::execute(
                self, address, unit, hidden, state, forward, context,
            );
        }
        if group != 1 {
            return self.forward_unit_with_provider(
                group, index, unit, hidden, state, forward, provider, context,
            );
        }
        let entry = self.observed_target_entry(group, index, hidden, forward, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let ConditionalUnit::Target(block) = unit else {
            return Err(Error::backend(
                "conditional observed target unit/group mismatch",
            ));
        };
        let path = format!("model.layers.{index}");
        let points = oi_kit_inference_runtime::RoutedObservationPoints::new(
            oi_kit_inference_runtime::RoutedBankId::new(0),
            format!("{path}.mlp"),
            self.parsed.text.num_experts,
        );
        let lane = state
            .layer(self.state_index(group, index)?)
            .map_err(Error::backend)?;
        let output = block.forward_components_with_provider(
            &path,
            points,
            hidden,
            forward.mask.as_ref(),
            lane,
            context,
            provider,
            observer,
        )?;
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.add_deepstack(
            group,
            index,
            output,
            forward,
            context,
            &mut crate::decoder::ComponentInstrumentation::new(&path, &mut borrowed),
        )
    }

    pub(super) fn finish_target_observed<O>(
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
        let mut instrumentation =
            crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed);
        self.finish_readout(hidden, true, parallel, context, &mut instrumentation)
    }
}

impl<
        B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend,
    > ConditionalKernel<B>
{
    pub(super) fn forward_target_parallel_observed<S, P, O>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut ConditionalUnit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ConditionalForwardContext<B::Tensor>,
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
        if group == 0 {
            return <Self as oi_kit_inference_runtime::ParallelComponentKernel<B, S>>::execute_parallel(
                self, address, unit, hidden, state, forward, parallel, context,
            );
        }
        if group != 1 {
            return self.forward_unit_with_provider_parallel(
                group, index, unit, hidden, state, forward, provider, parallel, context,
            );
        }
        let entry = self.observed_target_entry(group, index, hidden, forward, observer)?;
        let hidden = entry.as_ref().unwrap_or(hidden);
        let ConditionalUnit::Target(block) = unit else {
            return Err(Error::backend(
                "conditional observed parallel target unit/group mismatch",
            ));
        };
        let path = format!("model.layers.{index}");
        let points = oi_kit_inference_runtime::RoutedObservationPoints::new(
            oi_kit_inference_runtime::RoutedBankId::new(0),
            format!("{path}.mlp"),
            self.parsed.text.num_experts,
        );
        let lane = state
            .layer(self.state_index(group, index)?)
            .map_err(Error::backend)?;
        let output = block.forward_components_parallel_with_provider(
            &path,
            points,
            hidden,
            forward.mask.as_ref(),
            lane,
            parallel,
            context,
            provider,
            observer,
        )?;
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.add_deepstack(
            group,
            index,
            output,
            forward,
            context,
            &mut crate::decoder::ComponentInstrumentation::new(&path, &mut borrowed),
        )
    }
}
