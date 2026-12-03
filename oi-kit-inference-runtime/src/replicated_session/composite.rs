//! Invocation of admitted composite prompts on the installed text session.

use super::*;
use crate::composite_execution::{
    AdmittedCompositeInput, CompositeArchitecture, PreparedCompositeInput,
};
use oi_kit_inference_core::capture::CaptureRequestShape;
use oi_kit_inference_core::PreparedModelInput;

/// Prepared tensors, exact ingress plan, and optional reusable prefix identity.
pub type CompositePrompt<T, P> = (
    PreparedModelInput<T>,
    AdmittedCompositeInput<P>,
    Option<PreparedInputCacheIdentity>,
);

/// A physical invocation of an installed composite decoder.
pub enum CompositeTextInvocation<T, P> {
    /// An unobserved prefill with a final-position readout.
    FinalPositionPrefill {
        /// Exact prepared input or a local preparation failure.
        prompt: Result<CompositePrompt<T, P>, oi_kit_inference_nn::Error>,
        /// An internal fragment overrides the input identity, including when nonfinal.
        fragment_identity: Option<Option<PreparedInputCacheIdentity>>,
    },
    /// Prefill with ordinary score rows, optional capture, and architecture chunking.
    Prefill {
        /// Exact prepared input or a local preparation failure.
        prompt: Result<CompositePrompt<T, P>, oi_kit_inference_nn::Error>,
        /// Selected invocation geometry for bounded capture.
        capture: Option<CaptureRequestShape>,
        /// Whether a prediction extension participates in this invocation.
        prediction: bool,
    },
    /// Cached decode for the prepared input positions.
    Decode(Result<CompositePrompt<T, P>, oi_kit_inference_nn::Error>),
}

impl<A, B, M, D> ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: CompositeArchitecture<B, M::State, Error = oi_kit_inference_nn::Error>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    /// Selects ordered prepared spans on the local resident path.
    #[inline(always)]
    pub(crate) fn resident_composite_prefill_boundaries(
        &self,
        config: &A::AdmissionConfig,
        prompt: &CompositePrompt<B::Tensor, A::InputPartPlan>,
    ) -> Result<Vec<usize>, oi_kit_inference_nn::Error> {
        if self.selected.residency() != crate::LayerWeightResidency::FullyResident
            || !self.selected.topology().is_replicated()
        {
            return Ok(Vec::new());
        }
        let input = PreparedCompositeInput::new(&prompt.0, &prompt.1)
            .map_err(oi_kit_inference_nn::Error::backend)?;
        Ok(A::resident_prefill_boundaries(config, input))
    }

    /// Uses the admitted parts in order while preserving whole-request publication.
    pub(crate) fn prefill_composite_spans<O>(
        &mut self,
        (prepared, admitted, identity): CompositePrompt<B::Tensor, A::InputPartPlan>,
        boundaries: Vec<usize>,
        final_position_only: bool,
        context: &B::Executor,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_composite_prefill_spans(
            prepared,
            admitted,
            boundaries,
            context,
            |session, spans| {
                let selects_position = session.output_selection.sequence_index().is_some();
                let publish_last = final_position_only || selects_position;
                let count = spans.len();
                let mut outputs = Vec::with_capacity(if publish_last { 0 } else { count });
                for (index, (prepared, admitted)) in spans.iter().enumerate() {
                    let input = PreparedCompositeInput::new(prepared, admitted)
                        .map(A::prepared_input)
                        .map_err(oi_kit_inference_nn::Error::backend);
                    let last = index + 1 == count;
                    let identity = if last { identity.clone() } else { None };
                    // Preserve the packed reduction that sees every row in the span.
                    let output = session
                        .prefill_input_result_with_observer(input, identity, context, observer)?;
                    if publish_last && last {
                        if final_position_only && !selects_position {
                            let rows = oi_kit_inference_nn::sequence::length(&output)
                                .map_err(ReplicatedTextSessionError::Architecture)?;
                            return oi_kit_inference_nn::sequence::row(
                                &output,
                                rows.saturating_sub(1),
                                true,
                                context,
                            )
                            .map_err(ReplicatedTextSessionError::Architecture);
                        }
                        return Ok(output);
                    }
                    if !publish_last {
                        outputs.push(output);
                    }
                }
                B::Tensor::concatenate(&outputs, -2, context)
                    .map_err(ReplicatedTextSessionError::Architecture)
            },
        )
    }

    /// Executes ordered spans under one recoverable request checkpoint. The
    /// caller supplies the operation and the representation published at the end.
    pub(super) fn with_composite_prefill_spans<V>(
        &mut self,
        prepared: PreparedModelInput<B::Tensor>,
        admitted: AdmittedCompositeInput<A::InputPartPlan>,
        boundaries: Vec<usize>,
        context: &B::Executor,
        execute: impl FnOnce(
            &mut Self,
            &[(
                PreparedModelInput<B::Tensor>,
                AdmittedCompositeInput<A::InputPartPlan>,
            )],
        ) -> Result<
            V,
            ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
        >,
    ) -> Result<V, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if !self.selected.exact_completion_available() {
            return Err(ReplicatedTextSessionError::BeforeStateMutation(Box::new(
                ReplicatedTextSessionError::Contract(
                    "resident composite prefill spans require exact completion".into(),
                ),
            )));
        }
        let mut start = 0;
        let spans = boundaries
            .into_iter()
            .map(|end| {
                let range = start..end;
                start = end;
                let prepared = prepared.slice_parts(range.clone())?;
                let admitted = admitted.slice_parts(range)?;
                Some((prepared, admitted))
            })
            .collect::<Option<Vec<_>>>()
            .filter(|spans| !spans.is_empty() && start == prepared.len())
            .ok_or_else(|| {
                ReplicatedTextSessionError::Contract(
                    "invalid resident composite prefill spans".into(),
                )
            })?;
        let checkpoint = self.checkpoint_complete(context);
        let checkpoint = self.agree_prefill_preflight(
            crate::DistributedExecutionPhase::PrefillPreparation,
            5,
            [0; 5],
            checkpoint,
            context,
        )?;
        let was_completing = self.complete_text_prefill;
        self.complete_text_prefill = true;
        let result = execute(self, &spans);
        self.complete_text_prefill = was_completing;
        match result {
            Ok(output) => Ok(output),
            Err(error) => {
                if self.ensure_commit_resolved().is_err() {
                    return Err(error);
                }
                self.rollback_complete(checkpoint, context)?;
                Err(ReplicatedTextSessionError::StateRestored(Box::new(error)))
            }
        }
    }

    /// Invokes the composite architecture with an explicit attention visibility.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_composite_attention<O>(
        &mut self,
        config: &A::AdmissionConfig,
        prompt: &CompositePrompt<B::Tensor, A::InputPartPlan>,
        feedback: Option<&B::Tensor>,
        invocation: oi_kit_inference_core::decoding::AttentionInvocation,
        pass: ExpertPass,
        context: &B::Executor,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        use oi_kit_inference_core::decoding::AttentionInvocation;

        if !A::supports_attention_invocation(config, invocation)
            || (invocation == AttentionInvocation::CAUSAL && feedback.is_some())
        {
            return Err(ReplicatedTextSessionError::Contract(
                "selected composite rejects attention invocation".into(),
            ));
        }
        let input = Self::composite_attention_input(prompt, feedback, invocation)?;
        self.sequence_output_with_observer(input, pass, context, observer)
    }

    /// Materializes an admitted context and reports its exact decoder extent.
    pub fn execute_composite_context<O>(
        &mut self,
        prompt: &CompositePrompt<B::Tensor, A::InputPartPlan>,
        context: &B::Executor,
        observer: &mut O,
    ) -> Result<(B::Tensor, usize), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let count = usize::try_from(prompt.1.decoder_positions()).map_err(|_| {
            ReplicatedTextSessionError::Contract("prepared context position count overflows".into())
        })?;
        let input = Self::composite_attention_input(
            prompt,
            None,
            oi_kit_inference_core::decoding::AttentionInvocation::CAUSAL,
        )?;
        self.sequence_output_with_observer(input, ExpertPass::Prefill, context, observer)
            .map(|output| (output, count))
    }

    fn composite_attention_input<'a>(
        prompt: &'a CompositePrompt<B::Tensor, A::InputPartPlan>,
        feedback: Option<&'a B::Tensor>,
        invocation: oi_kit_inference_core::decoding::AttentionInvocation,
    ) -> Result<A::Input<'a>, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        let mut input = PreparedCompositeInput::new(&prompt.0, &prompt.1)
            .map_err(ReplicatedTextSessionError::Contract)?
            .with_attention_invocation(invocation);
        if invocation.visibility
            == oi_kit_inference_core::decoding::AttentionVisibility::PrefixAndBlock
        {
            input = input.with_refinement(feedback);
        }
        Ok(A::prepared_input(input))
    }

    /// Advances the installed model's previously admitted composite cursor.
    pub fn advance_composite_prefill<O>(
        &mut self,
        cursor: &mut crate::prefill::ErasedPrefillCursor,
        context: &B::Executor,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
        A::PrefillRequest: 'static,
        <A::PrefillRequest as crate::prefill::ChunkedPrefillRequest<A, B, M::State>>::Continuation:
            'static,
    {
        let cursor = cursor.chunked_mut::<A, B, M::State>().map_err(|error| {
            ReplicatedTextSessionError::BeforeStateMutation(Box::new(
                ReplicatedTextSessionError::Architecture(
                    oi_kit_inference_nn::Error::invalid_input_source(error),
                ),
            ))
        })?;
        self.advance_prefill(cursor, context, observer)
            .map(|step| step.output)
    }
}
