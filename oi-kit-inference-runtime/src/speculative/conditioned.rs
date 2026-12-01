//! Shared execution lifecycle for external assistants conditioned on target features.

use oi_kit_inference_core::{
    execution_control::SnapshotEstimate,
    speculative::{
        GenerationExecutorCacheFactory, SpeculativeCacheFactory,
        SpeculativeContinuationObservation, SpeculativeControlError, SpeculativeProposalStep,
    },
    BackendFailure, BoundedCompletion, SpeculativeCommit, SpeculativeExecutor, SpeculativePrefill,
    Submission,
};

use super::{
    external_assistant_conversion_retention, external_assistant_input_identity,
    trim_external_assistant_conversions, AssistantExecutorTypes, CausalVerification,
    ExternalAssistantCache, ExternalAssistantCacheCheckpoint, ExternalAssistantExecutionMechanisms,
    ExternalAssistantModel, ExternalAssistantPrompt, ExternalAssistantTarget,
    ExternalPredictionCaptureRequest, ExternalPredictionTargetCapture, InstalledAssistantFor,
};

/// Observation path for one assistant proposal distribution before sampling.
pub const EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH: &str =
    "external_assistant.proposal_logits";

/// Observation path for the target's complete verification logits before resolution.
pub const EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH: &str =
    "external_assistant.verification_logits";

/// Borrowed committed context and any unprojected target captures.
pub struct ConditionedContextObservation<'a, T> {
    /// Committed frontier of this context.
    pub positions: u64,
    /// Projected tensors retained on assistant placement.
    pub projected: Vec<&'a T>,
    /// Pending capture tensors still retained on target placement.
    pub pending: Vec<&'a T>,
    /// Retained context metadata.
    pub metadata_bytes: Option<u64>,
}

/// Family equations and state geometry used by the shared conditioned lifecycle.
pub trait ConditionedAssistant<M: ExternalAssistantExecutionMechanisms>:
    ExternalAssistantModel
{
    /// Exact capture consumed by the family.
    type TargetCapture: 'static;
    /// Committed state from which to start the next proposal.
    type TargetState: 'static;
    /// Tentative state private to a proposal round.
    type DraftState: Clone + 'static;

    /// Whether the family can reuse an exact optimistic target verification.
    const EXACT_OPTIMISTIC_PROMOTION: bool = false;

    /// The admitted proposal count.
    fn max_proposals(assistant: &InstalledAssistantFor<M, Self>) -> usize;
    /// The family's empty-prompt error.
    fn empty_input() -> M::Error;

    /// Checks capture kind, applies capture observations, and binds the resulting tensors.
    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
    ) -> Result<Self::TargetCapture, M::Error>;

    /// Capture tensors in declared observation order.
    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor>;

    /// Confirms the sequence axes agree with the requested output width.
    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error>;

    /// Supplies all verification tensors and their inputs for native completion.
    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor>;

    /// Checks the accepted extent and any family-specific frontier invariants.
    fn validate_commit(
        draft: &Self::DraftState,
        checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        accepted: usize,
        available: usize,
    ) -> Result<(), M::Error>;

    /// Derives the next committed state from a prefill or the retained verification prefix.
    ///
    /// A zero-token commit has a draft state and no retained capture. A prefill has
    /// a capture and no draft state. The frontier is the restored or advanced cache length.
    fn committed_state(
        assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        draft: Option<Self::DraftState>,
        frontier: i32,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error>;

    /// Initializes one private proposal round from the committed state.
    fn begin_proposal(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        anchor: u32,
        capacity: usize,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error>;

    /// Scores one slot given the actual predecessor supplied by the sampler.
    fn proposal_logits(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        draft: &mut Self::DraftState,
        predecessor: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error>;

    /// Conservative copy allowance for the family's committed state.
    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64>;
    /// Copies the committed state on its exact target and draft placements.
    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error>;

    /// Retained assistant context at a settled boundary.
    fn committed_context(
        _state: &Self::TargetState,
    ) -> Option<ConditionedContextObservation<'_, M::Tensor>> {
        None
    }
}

/// Retained logits and capture from one ordinary target invocation.
pub struct ConditionedTargetOutput<T, C> {
    logits: T,
    capture: C,
}

/// Executes the shared target and draft lifecycle for conditioned external generation.
pub struct ConditionedAssistantExecutor<'a, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    target: &'a mut ExternalAssistantTarget<M>,
    assistant: &'a mut InstalledAssistantFor<M, A>,
    capture: ExternalPredictionCaptureRequest,
}

impl<'a, M, A> ConditionedAssistantExecutor<'a, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    /// Binds the admitted target, installed assistant and capture request.
    pub const fn new(
        target: &'a mut ExternalAssistantTarget<M>,
        assistant: &'a mut InstalledAssistantFor<M, A>,
        capture: ExternalPredictionCaptureRequest,
    ) -> Self {
        Self {
            target,
            assistant,
            capture,
        }
    }

    fn observe_target(
        &mut self,
        cache: &ExternalAssistantCache<M::NativeCache>,
        logits: M::Tensor,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        path: &str,
    ) -> Result<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Error> {
        let capture = A::capture(self.assistant, capture, &cache.capture_paths())?;
        let logits = self.assistant.observers.observe_tensor(path, &logits)?;
        let shapes = A::capture_tensors(&capture)
            .map(M::tensor_shape)
            .collect::<Result<Vec<_>, _>>()?;
        cache.validate_capture_shapes(&shapes).map_err(M::error)?;
        Ok(ConditionedTargetOutput { logits, capture })
    }

    fn verify(
        &mut self,
        inputs: &M::Tensor,
        expected: usize,
        cache: &mut ExternalAssistantCache<M::NativeCache>,
        context: M::Context<'_>,
    ) -> Result<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Error> {
        let (logits, capture) = M::verify_target(
            self.target,
            &self.capture,
            inputs,
            cache.native_mut(),
            context,
        )?;
        cache
            .advance_frontier(M::native_cache_len(cache.native())?)
            .map_err(M::error)?;
        let output = self.observe_target(
            cache,
            logits,
            capture,
            EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH,
        )?;
        A::validate_output(&output.capture, expected, M::sequence_len(&output.logits)?)?;
        Ok(output)
    }

    fn logits_row(
        logits: &M::Tensor,
        row: usize,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        M::sequence_row(
            logits,
            row,
            false,
            super::ExternalAssistantTensorPlacement::Target,
            context,
        )
        .map(M::into_logits)
    }
}

impl<M, A> SpeculativeCacheFactory<crate::SelectedSpeculativeRealization>
    for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    fn create_cache<'context>(
        &mut self,
        selected: &crate::SelectedSpeculativeRealization,
        _: Self::Context<'context>,
    ) -> Result<Self::Cache, Self::Error>
    where
        Self: 'context,
    {
        Ok(ExternalAssistantCache::new(
            M::new_target_cache(self.target)?,
            selected.clone(),
        ))
    }
}

impl<M, A> GenerationExecutorCacheFactory<AssistantExecutorTypes<M>>
    for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    fn new_cache<'a>(
        &mut self,
        selected: &crate::SelectedSpeculativeRealization,
        context: Self::Context<'a>,
    ) -> Result<Self::Cache, Self::Error>
    where
        Self: 'a,
    {
        self.create_cache(selected, context)
    }

    fn bind_context<'a>(context: M::Context<'a>) -> Self::Context<'a>
    where
        Self: 'a,
    {
        context
    }
}

impl<M, A> SpeculativeExecutor for ConditionedAssistantExecutor<'_, M, A>
where
    M: ExternalAssistantExecutionMechanisms,
    A: ConditionedAssistant<M>,
{
    type Input = ExternalAssistantPrompt<M>;
    type Cache = ExternalAssistantCache<M::NativeCache>;
    type TargetState = A::TargetState;
    type DraftState = A::DraftState;
    type CacheCheckpoint = ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>;
    type Verification =
        CausalVerification<ConditionedTargetOutput<M::Tensor, A::TargetCapture>, M::Tensor>;
    type Logits = M::Logits;
    type Context<'a>
        = M::Context<'a>
    where
        Self: 'a;
    type Completion = M::Completion;
    type Telemetry = ();
    type Error = M::Error;
    fn coordinate_speculative_step<'context>(
        &mut self,
        local: Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        context: Self::Context<'context>,
    ) -> Result<
        Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_speculative_step(local, context)
    }

    fn agree_text_preparation<'context>(
        &mut self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        status: oi_kit_inference_core::run_preparation::TextPreparationStatus,
        context: Self::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::run_preparation::TextPreparationOutcome,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::agree_text_preparation(stage, status, context)
    }

    fn coordinate_decoding_control<'context>(
        &mut self,
        local: oi_kit_inference_core::decoding::DecodingCoordination,
        context: Self::Context<'context>,
    ) -> Result<
        oi_kit_inference_core::decoding::DecodingCoordination,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'context,
    {
        M::coordinate_decoding_control(local, context)
    }

    fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        oi_kit_inference_core::decoding::DecodingCapabilities::causal_drafting(self.max_proposals())
            .with_completion_support(
                M::Completion::supports_cancellation(
                    oi_kit_inference_core::CompletionCancellationMode::NativeCancel,
                ),
                M::Completion::supports_cancellation(
                    oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
                ),
            )
    }

    fn logits_snapshot_estimate(
        &self,
        logits: &Self::Logits,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        M::control_logits_estimate(logits)
    }

    fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        trim_external_assistant_conversions::<M, A>(self.target, self.assistant)
    }

    fn parameter_conversion_retention(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::residency::ExecutionConversionRetentionReport>,
        BackendFailure,
    > {
        external_assistant_conversion_retention::<M, A>(self.target, self.assistant)
    }

    fn continuation_memory_observation(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        additional_positions: u64,
    ) -> Result<Option<SpeculativeContinuationObservation>, BackendFailure> {
        let Some(context) = A::committed_context(state) else {
            return Ok(None);
        };
        let Some(target) =
            M::target_memory_observation(self.target, cache.native(), additional_positions)?
        else {
            return Ok(None);
        };
        let memory = M::placement_memory(self.assistant.execution_queue())?;
        let Some(parameters) = self.assistant.parameter_memory_observation(memory)? else {
            return Ok(None);
        };
        if context.positions != target.current_positions {
            return Err(BackendFailure::from_error(
                oi_kit_inference_nn::Error::backend(
                    "conditioned context and target cache frontiers disagree",
                ),
            ));
        }
        let current_state_bytes = M::tensor_backing_bytes(&context.projected)?
            .and_then(|bytes| bytes.checked_add(context.metadata_bytes?));
        let seed_bytes = if context.pending.is_empty() {
            Some(0)
        } else {
            M::tensor_backing_bytes(&context.pending)?
        };
        Ok(Some(SpeculativeContinuationObservation {
            target,
            draft: Some(
                oi_kit_inference_core::speculative::SpeculativeModelMemoryObservation {
                    parameter_conversions: parameters.parameter_conversions,
                    current_positions: context.positions,
                    current_state_bytes,
                    peak_state_bytes: (additional_positions == 0)
                        .then_some(current_state_bytes)
                        .flatten(),
                    parameters: parameters.parameters,
                    available: parameters.available,
                    allocator_cache_limit: parameters.allocator_cache_limit,
                },
            ),
            embedded: None,
            parameter_conversions: None,
            seed_bytes,
        }))
    }

    fn control_snapshot_estimate(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
    ) -> Option<SnapshotEstimate> {
        let native = M::control_cache_estimate(cache.native())?;
        let metadata = cache.control_metadata_bytes()?;
        let seed = A::snapshot_bytes(state)?;
        Some(SnapshotEstimate {
            retained_bytes: native
                .retained_bytes
                .checked_add(metadata)?
                .checked_add(seed)?,
            copy_bytes: native.copy_bytes.checked_add(metadata)?.checked_add(seed)?,
        })
    }

    fn control_snapshot<'a>(
        &self,
        cache: &Self::Cache,
        state: &Self::TargetState,
        context: Self::Context<'a>,
    ) -> Result<Option<(Self::CacheCheckpoint, Self::TargetState)>, SpeculativeControlError>
    where
        Self: 'a,
    {
        if self.control_snapshot_estimate(cache, state).is_none() {
            return Ok(None);
        }
        let state = A::snapshot_state(state, context).map_err(SpeculativeControlError::backend)?;
        let native = M::control_checkpoint(cache.native(), context)
            .map_err(SpeculativeControlError::backend)?;
        Ok(Some((cache.checkpoint(native), state)))
    }

    fn restore_control_snapshot<'a>(
        &mut self,
        cache: &mut Self::Cache,
        saved: &Self::CacheCheckpoint,
        state: &Self::TargetState,
        context: Self::Context<'a>,
    ) -> Result<Option<Self::TargetState>, SpeculativeControlError>
    where
        Self: 'a,
    {
        let state = A::snapshot_state(state, context).map_err(SpeculativeControlError::backend)?;
        M::control_restore(cache.native_mut(), saved.native(), context)
            .map_err(SpeculativeControlError::backend)?;
        cache.restore_semantics(saved);
        Ok(Some(state))
    }

    fn max_proposals(&self) -> usize {
        A::max_proposals(self.assistant)
    }

    fn supports_exact_optimistic_promotion(&self) -> bool {
        A::EXACT_OPTIMISTIC_PROMOTION
    }

    fn prefill<'context>(
        &mut self,
        input: Self::Input,
        cache: &mut Self::Cache,
        context: Self::Context<'context>,
    ) -> Result<SpeculativePrefill<Self::TargetState, Self::Logits>, Self::Error>
    where
        Self: 'context,
    {
        cache
            .bind_prepared_input_cache_identity(external_assistant_input_identity::<M>(&input)?)
            .map_err(M::error)?;
        let checkpoint = self.checkpoint(cache)?;
        let result = (|| {
            let (logits, capture) = M::prefill_target(
                self.target,
                &self.capture,
                input,
                cache.native_mut(),
                context,
            )?;
            cache
                .advance_frontier(M::native_cache_len(cache.native())?)
                .map_err(M::error)?;
            let output = self.observe_target(
                cache,
                logits,
                capture,
                oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH,
            )?;
            let sequence = M::sequence_len(&output.logits)?;
            if sequence == 0 {
                return Err(A::empty_input());
            }
            A::validate_output(&output.capture, sequence, sequence)?;
            let row = sequence - 1;
            let logits = Self::logits_row(&output.logits, row, context)?;
            let state = A::committed_state(
                self.assistant,
                Some((&output.capture, row)),
                None,
                cache.frontier().map_err(M::error)?,
                context,
            )?;
            Ok(SpeculativePrefill::new(logits, state, sequence))
        })();
        if result.is_err() {
            self.restore_checkpoint(cache, &checkpoint, context)?;
        }
        result
    }

    fn begin_proposal<'context>(
        &mut self,
        state: &Self::TargetState,
        last_token: u32,
        proposal_capacity: usize,
        context: Self::Context<'context>,
    ) -> Result<Self::DraftState, Self::Error>
    where
        Self: 'context,
    {
        A::begin_proposal(
            self.target,
            self.assistant,
            state,
            last_token,
            proposal_capacity,
            context,
        )
    }

    fn proposal_step<'context>(
        &mut self,
        state: &mut Self::DraftState,
        last_token: u32,
        context: Self::Context<'context>,
    ) -> Result<SpeculativeProposalStep<Self::Logits>, Self::Error>
    where
        Self: 'context,
    {
        A::proposal_logits(self.target, self.assistant, state, last_token, context)
            .map(SpeculativeProposalStep::CausalLogits)
    }

    fn checkpoint(&self, cache: &Self::Cache) -> Result<Self::CacheCheckpoint, Self::Error> {
        M::checkpoint_native(cache.native()).map(|native| cache.checkpoint(native))
    }

    fn restore_checkpoint<'a>(
        &mut self,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        context: Self::Context<'a>,
    ) -> Result<(), Self::Error>
    where
        Self: 'a,
    {
        M::restore_checkpoint_native(cache.native_mut(), checkpoint.native(), context)?;
        cache.restore_semantics(checkpoint);
        Ok(())
    }

    fn submit_verification<'context>(
        &mut self,
        input_tokens: &[u32],
        cache: &mut Self::Cache,
        context: Self::Context<'context>,
    ) -> Result<Submission<Self::Verification, Self::Completion>, Self::Error>
    where
        Self: 'context,
    {
        let inputs = M::target_tokens(input_tokens, context)?;
        let output = self.verify(&inputs, input_tokens.len(), cache, context)?;
        let completion = M::submit_completion(A::verification_tensors(
            &output.capture,
            &output.logits,
            &inputs,
        ))?;
        Ok(Submission {
            output: CausalVerification::new(output, inputs),
            completion,
        })
    }

    fn verification_logits<'a>(
        &self,
        output: &Self::Verification,
        index: usize,
        context: Self::Context<'a>,
    ) -> Result<Self::Logits, Self::Error>
    where
        Self: 'a,
    {
        Self::logits_row(&output.output().logits, index, context)
    }

    fn commit_verification<'context>(
        &mut self,
        output: Self::Verification,
        draft_state: Self::DraftState,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        verified_inputs: usize,
        context: Self::Context<'context>,
    ) -> Result<SpeculativeCommit<Self::TargetState>, Self::Error>
    where
        Self: 'context,
    {
        let (verified, inputs) = output.into_parts();
        let input_len = M::sequence_len(&inputs)?;
        A::validate_commit(&draft_state, checkpoint, verified_inputs, input_len)?;

        let (retained, replayed) = if verified_inputs == 0 {
            self.restore_checkpoint(cache, checkpoint, context)?;
            (None, 0)
        } else if verified_inputs == input_len {
            (Some(verified), 0)
        } else {
            self.restore_checkpoint(cache, checkpoint, context)?;
            let prefix = M::token_prefix(&inputs, verified_inputs, context)?;
            (
                Some(self.verify(&prefix, verified_inputs, cache, context)?),
                verified_inputs,
            )
        };
        let state = A::committed_state(
            self.assistant,
            retained
                .as_ref()
                .map(|output| (&output.capture, verified_inputs - 1)),
            Some(draft_state),
            cache.frontier().map_err(M::error)?,
            context,
        )?;
        Ok(SpeculativeCommit::new(state, replayed))
    }
}
