//! Ordinary non-gated affine/activation/affine feed-forward execution.
use super::ComponentInstrumentation;
use oi_kit_inference_nn::{Error, LinearOperator, NeuralBackend, Tensor};

/// Discovery equation for the independently declared executable activation.
pub fn component(
    activation: oi_kit_inference_nn::UnaryActivation,
) -> oi_kit_inference_core::component::ComponentNonlinearity {
    use oi_kit_inference_core::component::ComponentNonlinearity as C;
    match activation {
        oi_kit_inference_nn::UnaryActivation::Gelu => C::Gelu,
        oi_kit_inference_nn::UnaryActivation::GeluApproximate
        | oi_kit_inference_nn::UnaryActivation::GeluApproximateF16 => C::GeluApproximate,
        oi_kit_inference_nn::UnaryActivation::Silu => C::Silu {
            multiplier: oi_kit_inference_core::component::ComponentScalar::new(1.0),
        },
        oi_kit_inference_nn::UnaryActivation::Relu => C::Relu,
        oi_kit_inference_nn::UnaryActivation::ReluSquared => C::ReluSquared,
    }
}

/// Executes a non-gated FFN through the same component boundary in every mode.
/// The optional parallel context changes only the output reduction mechanism.
#[allow(clippy::too_many_arguments)]
pub fn forward<B: NeuralBackend>(
    input: &B::Tensor,
    read: &mut B::Linear,
    write: &mut B::Linear,
    activation: oi_kit_inference_nn::UnaryActivation,
    parallel: Option<&B::ParallelContext>,
    context: &<B::Tensor as Tensor>::Context,
    instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
) -> Result<B::Tensor, Error> {
    let projected = read.forward(input, context)?;
    let units = activation.apply::<B>(projected, context)?;
    let units = instrumentation.apply("feed_forward.units", units)?;
    instrumentation.project::<B>("feed_forward.write_input", write, &units, parallel, context)
}
