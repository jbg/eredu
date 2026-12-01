//! Exact result and state dependencies of one physical prediction-module call.

use oi_kit_inference_runtime::speculative::PredictionInvocation;
use oi_kit_inference_runtime::speculative::PredictionModule;

pub(crate) fn prediction_invocation<'a, T: Clone + 'a, O, const N: usize>(
    outcome: Result<O, oi_kit_inference_nn::Error>,
    state: impl IntoIterator<Item = &'a T>,
    outputs: impl FnOnce(&O) -> [&T; N],
) -> PredictionInvocation<T, O> {
    let mut retained = state.into_iter().cloned().collect::<Vec<_>>();
    if let Ok(output) = &outcome {
        retained.extend(outputs(output).into_iter().cloned());
    }
    PredictionInvocation::new(outcome, retained)
}

/// Scoped physical-module access used by family loops without changing equations.
pub(crate) trait PredictionModuleInvoker<B: oi_kit_inference_nn::NeuralBackend, U, C> {
    type Module;
    fn invoke<O, const N: usize>(
        module: &mut Self::Module,
        state: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        operation: impl FnOnce(&mut U, &mut C) -> Result<O, oi_kit_inference_nn::Error>,
        outputs: impl FnOnce(&O) -> [&B::Tensor; N],
    ) -> Result<O, oi_kit_inference_nn::Error>;
}

pub(crate) struct ResidentPredictionModules<W>(std::marker::PhantomData<W>);
impl<B: oi_kit_inference_nn::NeuralBackend, U, C, W: AsMut<U>> PredictionModuleInvoker<B, U, C>
    for ResidentPredictionModules<W>
{
    type Module = W;
    fn invoke<O, const N: usize>(
        module: &mut W,
        state: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        operation: impl FnOnce(&mut U, &mut C) -> Result<O, oi_kit_inference_nn::Error>,
        _outputs: impl FnOnce(&O) -> [&B::Tensor; N],
    ) -> Result<O, oi_kit_inference_nn::Error> {
        operation(module.as_mut(), state)
    }
}

pub(crate) struct MaterializedPredictionModules<B, M>(std::marker::PhantomData<fn() -> (B, M)>);
impl<B, U, C, M> PredictionModuleInvoker<B, U, C> for MaterializedPredictionModules<B, M>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::GroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    U: oi_kit_inference_nn::Parameterized<B::Tensor>,
    C: oi_kit_inference_runtime::RuntimeLayerState<B>,
    M: super::PredictionExtensionMaterializer<B>,
{
    type Module = PredictionModule<B, M, U>;
    fn invoke<O, const N: usize>(
        module: &mut Self::Module,
        state: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        operation: impl FnOnce(&mut U, &mut C) -> Result<O, oi_kit_inference_nn::Error>,
        outputs: impl FnOnce(&O) -> [&B::Tensor; N],
    ) -> Result<O, oi_kit_inference_nn::Error> {
        M::invoke_module(module, context, |module| {
            let outcome = operation(module, state);
            prediction_invocation(outcome, state.retained_values(), outputs)
        })
    }
}
