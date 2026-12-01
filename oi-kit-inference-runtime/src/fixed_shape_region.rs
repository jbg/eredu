//! Lifecycle of replayable tensor regions in otherwise ordinary execution.

use std::sync::Arc;

use oi_kit_inference_nn::{
    Error, FixedShapeReplay, GroupSelection, GroupSelectionOperator, ParameterId,
    ParameterMetadata, ParameterVisitor, Tensor,
};

/// Retains a backend replay for a single fixed-shape tensor region.
/// Changing activations, parameters, and carry tensors are explicit inputs.
#[derive(Debug, Clone, Default)]
pub enum FixedShapeRegion<T: Tensor> {
    /// No representative invocation has been recorded.
    #[default]
    Unrecorded,
    /// The backend declined to record the region.
    Unsupported,
    /// A region available for compatible bindings.
    Ready(Arc<dyn FixedShapeReplay<T>>),
}

impl<T: Tensor> FixedShapeRegion<T> {
    /// Runs a pure span, recording the ordinary lazy outputs if needed.
    /// All changing values must be bound explicitly.
    pub fn run(
        &mut self,
        inputs: &[&T],
        context: &T::Context,
        forward: impl FnOnce() -> Result<Vec<T>, Error>,
    ) -> Result<Vec<T>, Error> {
        if let Some(outputs) = self.apply(inputs, context)? {
            return Ok(outputs);
        }
        let outputs = forward()?;
        if matches!(self, Self::Unrecorded) {
            self.record(inputs, &outputs.iter().collect::<Vec<_>>(), context)?;
        }
        Ok(outputs)
    }

    /// Applies a recorded region when its bindings and context are compatible.
    pub fn apply(&self, inputs: &[&T], context: &T::Context) -> Result<Option<Vec<T>>, Error> {
        match self {
            Self::Ready(graph) => graph.apply(inputs, context),
            _ => Ok(None),
        }
    }

    /// Records the graph of a known pure region on its first execution.
    ///
    /// Callers supply every changing graph leaf and exclude host-evaluated
    /// subexpressions whose results would otherwise be captured as constants.
    pub fn record(
        &mut self,
        inputs: &[&T],
        outputs: &[&T],
        context: &T::Context,
    ) -> Result<(), Error> {
        if matches!(self, Self::Unrecorded) && T::supports_fixed_shape_replay(context) {
            *self = T::record_fixed_shape_replay(inputs, outputs, context)?
                .map_or(Self::Unsupported, Self::Ready);
        }
        Ok(())
    }
}

/// Runs ordinary routing through a certified fixed-shape region when possible.
/// The selector remains the source of its equations, parameter order and fallback.
pub fn select_with_replay<T: Tensor>(
    region: &mut FixedShapeRegion<T>,
    selector: &mut impl GroupSelectionOperator<T>,
    input: &T,
    context: &T::Context,
) -> Result<GroupSelection<T>, Error> {
    if matches!(region, FixedShapeRegion::Unsupported)
        || !T::supports_fixed_shape_replay(context)
        || !selector.supports_selection_replay(input, context)
    {
        return selector.select(input, context);
    }
    struct Bindings<T>(Vec<(ParameterId, T)>);
    impl<'a, T: Tensor> ParameterVisitor<'a, T> for Bindings<T> {
        fn visit(&mut self, metadata: ParameterMetadata, value: &'a T) {
            self.0.push((metadata.id, value.clone()));
        }
    }
    let mut parameters = Bindings(Vec::new());
    selector.visit_parameters(&mut parameters);
    // A backend's parameter traversal order can vary between calls.
    parameters
        .0
        .sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
    let inputs = std::iter::once(input)
        .chain(parameters.0.iter().map(|(_, value)| value))
        .collect::<Vec<_>>();
    let outputs = region.run(&inputs, context, || {
        let (ids, scores, coefficients) = selector.select(input, context)?.into_parts();
        Ok(vec![ids, scores, coefficients])
    })?;
    let [ids, scores, coefficients] = outputs
        .try_into()
        .map_err(|_| Error::backend("expected three routed selection outputs"))?;
    Ok(GroupSelection::new(ids, scores, coefficients))
}
