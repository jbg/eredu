//! Stateful facade composition over the ordinary committed-token driver.

use super::{
    loaded::map_prepared_chat_setup_error,
    observed::{new_identity, TraceBudget},
    request::{
        prepared_chat_control_runtime, prepared_text_control_runtime, PreparedChatTokenDecoder,
    },
    ConstraintError, LoadedModel, ObservedGenerationEvent, ObservedGenerationRecord, OutputMode,
    PreparedChatError, PreparedObservedGeneration,
};
use crate::runtime::{chat::constraints::ConstraintController, generation::streaming::*};
use oi_kit_inference_core::{capture::*, execution_control::*, generation::*, *};
use oi_kit_inference_runtime::execution_control::{
    GenerationLifecycle, ManagedTextContinuation, SamplingOverride, SamplingOverrideError,
    SamplingStateFacts, TextSamplingControlBackend, TokenChoiceController, TokenChoiceError,
};
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, ops::ControlFlow, time::Instant};

type ControlConstraints = TokenChoiceController<ConstraintController>;
type ControlConstraintError = TokenChoiceError<ConstraintError>;

mod branch;
mod forecast;
mod retention;
mod snapshot;
pub use branch::{ControlledGenerationBranch, GenerationBranchMetadata, GenerationBranchOptions};
pub use snapshot::{
    ControlledGenerationSnapshot, GenerationOutputCheckpoint, GenerationSnapshotMetadata,
};

/// Ordered, bounded delivery from a controllable run. Sequence numbers count
/// delivered records monotonically; prediction positions are carried by the event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlledGenerationRecord {
    /// Control record wire version.
    pub schema_version: u32,
    /// Monotone per-run output sequence, starting at zero.
    pub sequence: u64,
    /// Monotone restoration epoch; zero before any restore.
    pub epoch: u64,
    /// Active time to first commitment; absent until a token commits.
    #[serde(default)]
    pub timing: GenerationTiming,
    /// Existing source/session/plan attribution and ordinary event semantics.
    pub generation: ObservedGenerationRecord,
}

/// Typed setup, execution, semantic, lifecycle or bounded delivery failure.
#[derive(Debug, thiserror::Error)]
pub enum ControlledGenerationError {
    /// Requested mode conflicts with retained execution or lifecycle.
    #[error(transparent)]
    DecodingMode(#[from] oi_kit_inference_core::decoding::DecodingModeError),
    /// Existing prepared-chat generation failure.
    #[error(transparent)]
    Generation(#[from] PreparedChatError),
    /// Completed-token ownership, execution or completion failure.
    #[error(transparent)]
    Continuation(TextContinuationError<BackendFailure, ControlConstraintError>),
    /// Prospective forced token conflicts with canonical vocabulary or grammar.
    #[error(transparent)]
    Choice(#[from] ControlConstraintError),
    /// Invalid prospective sampling request or failure preparing a new native key.
    #[error(transparent)]
    Sampling(SamplingOverrideError<BackendFailure>),
    /// Complete native or host snapshot preparation/compatibility failure.
    #[error(transparent)]
    Snapshot(oi_kit_inference_runtime::execution_control::TextSnapshotError<BackendFailure>),
    /// Selected score admission or delivery failed.
    #[error(transparent)]
    RefinementReadout(#[from] oi_kit_inference_core::refinement::RefinementReadoutError),
    /// Invalid lifecycle transition or resource arithmetic.
    #[error(transparent)]
    Control(#[from] ExecutionControlError),
    /// Unsupported configuration, admission or transport budget failure.
    #[error(transparent)]
    Capture(#[from] CaptureError),
}

#[cfg(feature = "tensor-capture")]
impl From<oi_kit_inference_core::run_preparation::TextCaptureSetupError>
    for ControlledGenerationError
{
    fn from(error: oi_kit_inference_core::run_preparation::TextCaptureSetupError) -> Self {
        PreparedChatError::from(error).into()
    }
}

impl<E: std::error::Error + Send + Sync + 'static>
    From<TextContinuationError<E, ControlConstraintError>> for ControlledGenerationError
{
    fn from(error: TextContinuationError<E, ControlConstraintError>) -> Self {
        Self::Continuation(match error {
            TextContinuationError::IncompatibleDriver => TextContinuationError::IncompatibleDriver,
            TextContinuationError::Failed => TextContinuationError::Failed,
            TextContinuationError::NotQuiescent => TextContinuationError::NotQuiescent,
            TextContinuationError::Generation(error) => {
                TextContinuationError::Generation(match error {
                    ControlledTextGenerationError::Backend(error) => {
                        ControlledTextGenerationError::Backend(BackendFailure::from_error(error))
                    }
                    ControlledTextGenerationError::Controller(error) => {
                        ControlledTextGenerationError::Controller(error)
                    }
                    ControlledTextGenerationError::Preparation(error) => {
                        ControlledTextGenerationError::Preparation(error)
                    }
                    ControlledTextGenerationError::Operation(error) => {
                        ControlledTextGenerationError::Operation(error)
                    }
                })
            }
        })
    }
}

impl<E: std::error::Error + Send + Sync + 'static> From<SamplingOverrideError<E>>
    for ControlledGenerationError
{
    fn from(error: SamplingOverrideError<E>) -> Self {
        Self::Sampling(match error {
            SamplingOverrideError::Invalid(reason) => SamplingOverrideError::Invalid(reason),
            SamplingOverrideError::RequiresCausalConditionalScores => {
                SamplingOverrideError::RequiresCausalConditionalScores
            }
            SamplingOverrideError::Backend(error) => {
                SamplingOverrideError::Backend(BackendFailure::from_error(error))
            }
        })
    }
}

impl<E: std::error::Error + Send + Sync + 'static>
    From<oi_kit_inference_runtime::execution_control::TextSnapshotError<E>>
    for ControlledGenerationError
{
    fn from(error: oi_kit_inference_runtime::execution_control::TextSnapshotError<E>) -> Self {
        use oi_kit_inference_runtime::execution_control::TextSnapshotError as S;
        Self::Snapshot(match error {
            S::Host(reason) => S::Host(reason),
            S::Controller(reason) => S::Controller(reason),
            S::Backend(error) => S::Backend(BackendFailure::from_error(error)),
            #[cfg(feature = "tensor-capture")]
            S::Capture(error) => S::Capture(error),
            S::Control(error) => S::Control(error),
            S::IncompatibleRun => S::IncompatibleRun,
            S::InconsistentState => S::InconsistentState,
            S::Unsupported(reason) => S::Unsupported(reason),
        })
    }
}

struct Delivery {
    configuration_identity: [u8; 32],
    template: ObservedGenerationRecord,
    budget: TraceBudget,
    control: GenerationControlHandle,
    cancellation: GenerationCancellationToken,
    sequence: u64,
    epoch: u64,
    prediction: u64,
    prompt_length: u64,
    prompt_token_ids: std::sync::Arc<[u32]>,
    started: Instant,
    preparation_elapsed: std::time::Duration,
    timing: GenerationTiming,
    closed: bool,
    failure: Option<CaptureError>,
    semantic_prefix: Vec<SemanticEvent>,
    drafts: super::draft::DraftJournal,
}
impl Delivery {
    fn send(
        &mut self,
        event: ObservedGenerationEvent,
        emit: &mut impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) {
        if self.closed || self.failure.is_some() {
            return;
        }
        let record = ControlledGenerationRecord {
            schema_version: EXECUTION_CONTROL_SCHEMA_VERSION,
            sequence: self.sequence,
            epoch: self.epoch,
            timing: self.timing,
            generation: ObservedGenerationRecord {
                event,
                ..self.template.clone()
            },
        };
        let Some(next) = self.sequence.checked_add(1) else {
            self.failure = Some(CaptureError::Invalid("output sequence overflow".into()));
            self.control.cancel();
            return;
        };
        if let Err(error) = self.budget.charge(&record) {
            self.failure = Some(error);
            self.control.cancel();
            return;
        }
        // Charge and advance before invoking user code, including a caught panic.
        self.sequence = next;
        if let ObservedGenerationEvent::Semantic { event, .. } = &record.generation.event {
            self.semantic_prefix.push(event.clone());
        }
        if emit(record).is_break() {
            self.closed = true;
            self.control.cancel();
        }
    }
    fn token(
        &mut self,
        token: Option<(
            u32,
            oi_kit_inference_core::refinement::PredictionScoreKind,
            oi_kit_inference_core::refinement::GenerationPosition,
        )>,
        forced: bool,
        #[cfg(feature = "tensor-capture")] captures: Option<CapturedStep>,
        seconds: f64,
        emit: &mut impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) {
        let prediction_index = self.prediction;
        let input_range = token
            .is_some_and(|(_, score, _)| {
                score == oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional
            })
            .then(|| {
                if prediction_index == 0 {
                    [0, self.prompt_length]
                } else {
                    [
                        self.prompt_length + prediction_index - 1,
                        self.prompt_length + prediction_index,
                    ]
                }
            });
        match token {
            Some((token_id, score_kind, position)) => {
                if let Some(event) = self.drafts.clear() {
                    self.send(ObservedGenerationEvent::Draft { event, position }, emit);
                }
                self.prediction += 1;
                self.send(
                    ObservedGenerationEvent::Token {
                        token_id,
                        score_kind,
                        position,
                        forced,
                        prediction_index,
                        input_range,
                        committed: true,
                        rank: 0,
                        #[cfg(feature = "tensor-capture")]
                        captures,
                        step_seconds: seconds,
                    },
                    emit,
                );
            }
            None =>
            {
                #[cfg(feature = "tensor-capture")]
                if let Some(captures) = captures {
                    self.send(
                        ObservedGenerationEvent::CaptureFailure {
                            prediction_index,
                            input_range,
                            #[cfg(feature = "tensor-capture")]
                            captures,
                            step_seconds: seconds,
                        },
                        emit,
                    );
                }
            }
        }
    }
}

struct Source<
    'a,
    'b,
    B: TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>,
    F,
> {
    driver: &'a mut TextGenerationDriver<'b, B, S>,
    state: &'a mut ManagedTextContinuation<B, ControlConstraints, S>,
    delivery: &'a RefCell<(&'a mut Delivery, &'a mut F)>,
}
impl<
        B: TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>,
        F: FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    > CommittedTokenSource for Source<'_, '_, B, S, F>
{
    type Error = TextContinuationError<B::Error, ControlConstraintError>;
    fn finish_step<T, E>(
        &mut self,
        local: Result<T, E>,
        cancelled: bool,
        map_source: impl FnOnce(Self::Error) -> E,
    ) -> Result<Option<T>, E> {
        self.driver.runtime().finish_text_preparation_cancellable(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Delivery,
            local.map(|value| (!cancelled).then_some(value)),
            |error| map_source(ControlledTextGenerationError::Preparation(error).into()),
        )
    }
    fn delivery_failure(&self) -> Option<CaptureError> {
        self.delivery.borrow().0.failure.clone()
    }
    fn advance(&mut self) -> Result<SourceAdvancement, Self::Error> {
        let started = Instant::now();
        let result = self.state.advance_operation(self.driver);
        let captures = self.state.take_completed_step(self.driver);
        let advancement = match result {
            Ok(advancement) => advancement,
            Err(error) => {
                #[cfg(feature = "tensor-capture")]
                if let Ok(captures) = captures {
                    let mut delivery = self.delivery.borrow_mut();
                    let (delivery, emit) = &mut *delivery;
                    delivery.token(None, false, captures, started.elapsed().as_secs_f64(), emit);
                }
                return Err(error);
            }
        };
        #[cfg(feature = "tensor-capture")]
        let captures = captures?;
        #[cfg(not(feature = "tensor-capture"))]
        captures?;
        let mut delivery = self.delivery.borrow_mut();
        let (delivery, emit) = &mut *delivery;
        match advancement {
            Some(oi_kit_inference_core::TextAdvancement::ModeChanged(acknowledgement)) => {
                if let Some(event) = delivery.drafts.clear() {
                    delivery.send(
                        ObservedGenerationEvent::Draft {
                            event,
                            position: self.state.position(),
                        },
                        emit,
                    );
                }
                delivery.send(
                    ObservedGenerationEvent::ModeChanged {
                        acknowledgement,
                        position: self.state.position(),
                        #[cfg(feature = "tensor-capture")]
                        captures,
                        step_seconds: started.elapsed().as_secs_f64(),
                    },
                    emit,
                );
                Ok(SourceAdvancement::Progress)
            }
            None => Ok(SourceAdvancement::Finished),
            Some(oi_kit_inference_core::TextAdvancement::Progress(mut progress)) => {
                delivery.preparation_elapsed += started.elapsed();
                let position = self.state.position();
                let epoch = delivery.epoch;
                if let Some(event) = delivery.drafts.progress(&mut progress, position, epoch) {
                    delivery.send(ObservedGenerationEvent::Draft { event, position }, emit);
                }
                delivery.send(
                    ObservedGenerationEvent::Progress {
                        progress,
                        position: self.state.position(),
                        #[cfg(feature = "tensor-capture")]
                        captures,
                        step_seconds: started.elapsed().as_secs_f64(),
                    },
                    emit,
                );
                Ok(SourceAdvancement::Progress)
            }
            Some(oi_kit_inference_core::TextAdvancement::Token(token)) => {
                if delivery.timing.time_to_first_token().is_none() {
                    delivery.timing = GenerationTiming::new(Some(
                        delivery.preparation_elapsed + started.elapsed(),
                    ));
                }
                delivery.token(
                    Some((token.token_id(), token.score_kind(), token.position())),
                    self.state.controller().last_committed_was_forced(),
                    #[cfg(feature = "tensor-capture")]
                    captures,
                    started.elapsed().as_secs_f64(),
                    emit,
                );
                Ok(SourceAdvancement::Token(token.token_id()))
            }
        }
    }
    fn grammar_is_complete(&mut self) -> Result<bool, Self::Error> {
        self.state
            .controller_mut()
            .is_complete()
            .map_err(|error| ControlledTextGenerationError::Controller(error).into())
    }
}

/// One generation run with explicit, completed physical advancement.
/// It exclusively borrows its loaded model and retains incremental decoding,
/// constraints, pending input and the backend's existing completion owner.
/// Native objects remain thread-affine; `control_handle` may cross threads.
pub struct ControlledGenerationSession<
    'a,
    B: TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>,
> {
    driver: TextGenerationDriver<'a, B, S>,
    state: ManagedTextContinuation<B, ControlConstraints, S>,
    vocabulary: std::sync::Arc<tokenizers::Tokenizer>,
    tokenizer_identity: [u8; 32],
    snapshot_budget: Option<oi_kit_inference_runtime::execution_control::SnapshotBudget>,
    branch_growth_known: bool,
    cursor: CommittedGenerationCursor,
    pipeline: CommittedTokenPipeline<PreparedChatTokenDecoder>,
    lifecycle: GenerationLifecycle,
    prompt_cache: Option<(String, super::prompt_cache::PromptCacheRun<'a, B, S>)>,
    delivery: Delivery,
}

impl<B: TextGenerationBackend, S: oi_kit_inference_core::TextExecutionSession<B>>
    ControlledGenerationSession<'_, B, S>
{
    pub(super) fn step_with_refinement_readout(
        &mut self,
        selections: Vec<oi_kit_inference_core::refinement::RefinementScoreSelection>,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<oi_kit_inference_core::refinement::RefinementScoreRows, ControlledGenerationError>
    {
        use oi_kit_inference_core::refinement::RefinementReadoutError;
        self.state
            .configure_refinement_readout(&self.driver, selections)?;
        self.step(emit)?;
        Ok(self
            .state
            .take_refinement_readout(&self.driver)?
            .ok_or(RefinementReadoutError::Incomplete)?)
    }

    /// Active preparation and execution through first commitment, before capture
    /// delivery. Pauses and inspections are excluded; restoration never rewinds it.
    pub fn timing(&self) -> GenerationTiming {
        self.delivery.timing
    }

    /// Largest completed plain-text prefill chunk for the active run, if known.
    /// This diagnostic retains the maximum across snapshot restores in that run.
    pub fn prefill_chunk_tokens(&self) -> Option<usize> {
        self.state.prefill_chunk_tokens()
    }

    /// Returns the current lifecycle state.
    pub fn status(&self) -> GenerationStatus {
        self.lifecycle.status()
    }
    /// Independent physical-work and authoritative-output coordinates.
    pub fn position(&self) -> oi_kit_inference_core::refinement::GenerationPosition {
        self.state.position()
    }

    /// Next absolute authoritative token commitment.
    pub fn next_prediction(&self) -> u64 {
        self.lifecycle.next_prediction()
    }
    /// Canonical committed history, including EOS/special tokens.
    pub fn token_ids(&self) -> &[u32] {
        self.cursor.token_ids()
    }
    /// Retained ordinary terminal outcome.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.cursor.finish_reason()
    }
    pub(super) fn cancellation_requested(&self) -> bool {
        self.delivery.cancellation.is_cancelled()
    }

    /// Cross-thread pause and permanent cancellation requests.
    pub fn control_handle(&self) -> GenerationControlHandle {
        self.delivery.control.clone()
    }
    /// Active policy, pending transition and effective committed position.
    pub fn decoding_state(&self) -> oi_kit_inference_core::decoding::DecodingState {
        self.state.decoding_state()
    }
    /// Modes already realized by the retained execution.
    pub fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        self.state.decoding_capabilities()
    }
    /// Queues one validated mode change for the next settled block or transaction.
    pub fn request_decoding_mode(
        &self,
        mode: oi_kit_inference_core::decoding::DecodingMode,
    ) -> Result<(), ControlledGenerationError> {
        if self.delivery.cancellation.is_cancelled()
            || !matches!(
                self.status(),
                GenerationStatus::Prepared | GenerationStatus::Paused
            )
        {
            return Err(oi_kit_inference_core::decoding::DecodingModeError::Terminal.into());
        }
        self.state.request_decoding_mode(mode)?;
        Ok(())
    }
    /// Cumulative compact-JSON transport bytes, including lifecycle records.
    pub fn emitted_bytes(&self) -> u64 {
        self.delivery.budget.emitted_bytes()
    }
    /// Automatic cache activity for the active root run, when eligible.
    pub fn prompt_cache_stats(&self) -> Option<&super::PromptCacheStats> {
        self.prompt_cache
            .as_ref()
            .filter(|(run_id, _)| *run_id == self.delivery.template.run_id)
            .map(|(_, cache)| &cache.stats)
    }

    fn publish_prompt_cache(&mut self) -> Result<(), ControlledGenerationError> {
        if self.cancellation_requested()
            || self.state.position().committed_tokens != 0
            || !self.state.is_prefill_pending()
        {
            return Ok(());
        }
        let Some((run_id, cache)) = &mut self.prompt_cache else {
            return Ok(());
        };
        if self.delivery.template.run_id == *run_id
            && cache.publication_due(
                self.state.position().execution_step,
                &self.delivery.cancellation,
            )
        {
            let mut boundary = self.state.boundary(&mut self.driver)?;
            let (runtime, _, _) = boundary.mechanism_parts();
            cache.publish(runtime, &self.delivery.cancellation)?;
        }
        Ok(())
    }

    /// Known logical mutable semantic/decoding/history storage at this boundary.
    /// Excludes native state, constraints, and shared immutable tokenizer data.
    /// Unknown custom parser/decoder costs remain explicit.
    pub fn semantic_snapshot_bytes(&self) -> Option<u64> {
        use crate::runtime::generation::storage::SnapshotStorage;
        self.pipeline
            .snapshot_storage_bytes()?
            .checked_add(self.cursor.snapshot_storage_bytes()?)?
            .checked_add(self.delivery.semantic_prefix.snapshot_bytes()?)?
            .checked_add((self.delivery.prompt_token_ids.len() as u64).checked_mul(4)?)
    }
    /// Full facade support; native model-state primitives alone do not imply
    /// complete semantic/grammar snapshot support.
    pub fn capabilities(&self) -> ExecutionControlCapabilities {
        let mut result = ExecutionControlCapabilities::unsupported(
            "snapshot support requires successful enable_snapshots with complete native/grammar/semantic estimates and explicit limits",
        );
        result.step = ControlSupport::Supported;
        result.pause_resume = ControlSupport::Supported;
        result.force_next_token = ControlSupport::Supported;
        result.sampling_overrides = self
            .driver
            .runtime()
            .session()
            .text_sampling_control_support(self.driver.runtime().backend());
        if self.snapshot_budget.is_some() {
            result.snapshot = ControlSupport::Supported;
            result.restore = ControlSupport::Supported;
            result.isolation = Some(SnapshotIsolation::DeepCopy);
        }
        result.fork = if self.branch_growth_known {
            ControlSupport::Supported
        } else {
            ControlSupport::Unsupported { reason: "create a snapshot with known complete native, decoder and parser continuation growth before branching".into() }
        };
        result
            .conditions
            .push("ordinary single-sequence text; serial completed-token delivery".into());
        result.conditions.push("native in-process snapshots; exact exclusive driver and executable; same logical run for restore".into());
        result.conditions.push("unchanged continuations preserve RNG and state; equality requires deterministic native execution on the same device".into());
        result
    }

    fn validate_choice_boundary(&mut self) -> Result<(), ControlledGenerationError> {
        if self.delivery.cancellation.is_cancelled() {
            return Err(
                CaptureError::Invalid("generation cancellation was requested".into()).into(),
            );
        }
        if !matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused
        ) {
            return Err(ExecutionControlError::Transition {
                from: self.status(),
                to: GenerationStatus::Paused,
            }
            .into());
        }
        self.state.boundary(&mut self.driver)?;
        Ok(())
    }

    /// Restricts the next decision to this canonical tokenizer ID after validating
    /// active constraints. The ordinary sampler/RNG, adaptive update, penalties,
    /// commitment and decoder still execute once. No text is re-tokenized.
    /// This changes only the next decision; replacing a past token requires an
    /// earlier snapshot. Clear an existing choice before replacing it.
    pub fn force_next_token(&mut self, token: u32) -> Result<(), ControlledGenerationError> {
        self.validate_choice_boundary()?;
        if self.vocabulary.id_to_token(token).is_none() {
            return Err(TokenChoiceError::InvalidToken(token).into());
        }
        self.state.controller_mut().force_next(token)?;
        Ok(())
    }
    /// Removes a pending decision restriction without advancing generation.
    pub fn clear_forced_token(&mut self) -> Result<bool, ControlledGenerationError> {
        self.validate_choice_boundary()?;
        Ok(self.state.controller_mut().clear_forced())
    }
    /// Canonical choice waiting for commitment, if any.
    pub fn pending_forced_token(&self) -> Option<u32> {
        self.state.controller().pending_forced()
    }

    fn lifecycle_record(
        &mut self,
        emit: &mut impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) {
        self.delivery.send(
            ObservedGenerationEvent::Lifecycle {
                status: self.status(),
                next_prediction: self.next_prediction(),
            },
            emit,
        );
    }
    fn delivery_result(&mut self) -> Result<(), ControlledGenerationError> {
        self.finish_record_delivery(Ok(()))
    }

    fn finish_record_delivery(
        &mut self,
        local: Result<(), ControlledGenerationError>,
    ) -> Result<(), ControlledGenerationError> {
        let local = local.and_then(|()| match self.delivery.failure.take() {
            Some(error) => Err(error.into()),
            None => Ok(()),
        });
        let cancelled = self.delivery.cancellation.is_cancelled();
        let result = self.driver.runtime().finish_text_preparation_cancellable(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Delivery,
            local.map(|()| (!cancelled).then_some(())),
            |error| PreparedChatError::Backend(error).into(),
        );
        match result {
            Ok(Some(())) => Ok(()),
            Ok(None) => {
                // Lifecycle-record callbacks occur after token commitment. Keep
                // that boundary intact and cancel before the next prediction.
                self.delivery.control.cancel();
                Ok(())
            }
            Err(error) => {
                self.lifecycle.fail();
                self.state.finish_decoding();
                Err(error)
            }
        }
    }

    /// Advances one physical operation, committing at most one prediction, and delivers its
    /// progress, drafts,
    /// captures and semantic events. A paused handle remains sticky for `run`;
    /// this explicit single-step request may still advance once. Callback Break
    /// permanently cancels and closes delivery, preserving ordinary semantics.
    pub fn step(
        &mut self,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<GenerationStatus, ControlledGenerationError> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.step_inner(emit))) {
            Ok(result) => result,
            Err(payload) => {
                self.lifecycle.fail();
                self.state.finish_decoding();
                std::panic::resume_unwind(payload)
            }
        }
    }

    fn step_inner(
        &mut self,
        mut emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<GenerationStatus, ControlledGenerationError> {
        let cancelled = self.delivery.cancellation.is_cancelled();
        // Validate before touching the cursor, including terminal/error states.
        if cancelled {
            self.lifecycle.cancel()?;
        } else {
            self.lifecycle.begin_prediction()?;
        }
        let cancellation = self.delivery.cancellation.clone();
        let committed_before = self.cursor.token_ids().len();
        let result = {
            let delivery = RefCell::new((&mut self.delivery, &mut emit));
            let mut source = Source {
                driver: &mut self.driver,
                state: &mut self.state,
                delivery: &delivery,
            };
            self.cursor.step(
                &mut source,
                &mut self.pipeline,
                &cancellation,
                &mut |event| {
                    let mut delivery = delivery.borrow_mut();
                    let (delivery, emit) = &mut *delivery;
                    delivery.send(
                        ObservedGenerationEvent::Semantic {
                            prediction_index: delivery.prediction.checked_sub(1),
                            event,
                        },
                        emit,
                    );
                },
            )
        };
        if let Err(error) = result {
            self.lifecycle.fail();
            self.state.finish_decoding();
            let error = match error {
                CommittedGenerationError::Source(error) => ControlledGenerationError::from(error),
                CommittedGenerationError::Pipeline(CommittedTokenPipelineError::Decoder(error)) => {
                    PreparedChatError::Tokenizer(error).into()
                }
                CommittedGenerationError::Pipeline(CommittedTokenPipelineError::Semantic(
                    error,
                )) => PreparedChatError::Semantic(error).into(),
                CommittedGenerationError::Lifecycle(error) => {
                    PreparedChatError::Generation(error).into()
                }
                CommittedGenerationError::Delivery(error) => error.into(),
                CommittedGenerationError::MissingTerminalToken => {
                    PreparedChatError::MissingTerminalToken.into()
                }
            };
            if let Some(event) = self.delivery.drafts.clear() {
                self.delivery.send(
                    ObservedGenerationEvent::Draft {
                        event,
                        position: self.state.position(),
                    },
                    &mut emit,
                );
            }
            self.delivery.send(
                ObservedGenerationEvent::Failed {
                    message: error.to_string(),
                    elapsed_seconds: self.delivery.started.elapsed().as_secs_f64(),
                },
                &mut emit,
            );
            return Err(error);
        }
        let local = (|| {
            if !cancelled {
                if self.cursor.token_ids().len() == committed_before
                    && self.cursor.finish_reason() == Some(FinishReason::Cancelled)
                {
                    self.state.boundary(&mut self.driver)?;
                    self.lifecycle.cancel_without_prediction()?;
                } else if self.cursor.token_ids().len() == committed_before
                    && self.cursor.finish_reason().is_none()
                {
                    self.lifecycle.complete_progress()?;
                } else {
                    self.lifecycle
                        .complete_prediction(self.cursor.finish_reason())?;
                }
            }
            if let Some(reason) = self.cursor.finish_reason() {
                self.state.finish_decoding();
                if let Some(event) = self.delivery.drafts.clear() {
                    self.delivery.send(
                        ObservedGenerationEvent::Draft {
                            event,
                            position: self.state.position(),
                        },
                        &mut emit,
                    );
                }
                self.delivery.send(
                    ObservedGenerationEvent::Completed {
                        reason,
                        generated_tokens: self.token_ids().len() as u64,
                        elapsed_seconds: self.delivery.started.elapsed().as_secs_f64(),
                    },
                    &mut emit,
                );
            }
            self.lifecycle_record(&mut emit);
            Ok(())
        })();
        self.finish_record_delivery(local)?;
        if let Err(error) = self.publish_prompt_cache() {
            self.lifecycle.fail();
            self.state.finish_decoding();
            return Err(error);
        }
        Ok(self.status())
    }

    /// Pauses a quiescent session without consuming input, randomness or buffered
    /// semantic text. An in-flight worker observes remote requests through `run`.
    pub fn pause(
        &mut self,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<(), ControlledGenerationError> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.pause_inner(emit))) {
            Ok(result) => result,
            Err(payload) => {
                self.lifecycle.fail();
                self.state.finish_decoding();
                std::panic::resume_unwind(payload)
            }
        }
    }

    fn pause_inner(
        &mut self,
        mut emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<(), ControlledGenerationError> {
        self.lifecycle.pause()?;
        self.delivery.control.request_pause();
        self.lifecycle_record(&mut emit);
        self.delivery_result()
    }

    /// Permanently cancels at the current completed boundary. Buffered decoder
    /// text is discarded under the ordinary cancellation policy, never flushed.
    pub fn cancel(
        &mut self,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<GenerationStatus, ControlledGenerationError> {
        // Validate before changing the persistent cancellation handle.
        self.lifecycle.checkpoint()?;
        if self.status() == GenerationStatus::Completed {
            return Err(ExecutionControlError::Transition {
                from: GenerationStatus::Completed,
                to: GenerationStatus::Cancelled,
            }
            .into());
        }
        self.delivery.control.cancel();
        self.step(emit)
    }
    /// Advances until the current pause request or a terminal outcome. Each token
    /// is delivered synchronously; no producer queue accumulates behind a consumer.
    pub fn run(
        &mut self,
        mut emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<GenerationStatus, ControlledGenerationError> {
        while matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused
        ) {
            if self.delivery.control.pause_requested() && !self.delivery.cancellation.is_cancelled()
            {
                self.pause(&mut emit)?;
                break;
            }
            self.step(&mut emit)?;
        }
        Ok(self.status())
    }
    /// Explicitly acknowledges pause and continues the same ordinary run.
    pub fn resume(
        &mut self,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<GenerationStatus, ControlledGenerationError> {
        self.lifecycle.pause()?;
        self.delivery.control.acknowledge_resume();
        self.run(emit)
    }
}

impl<B: TextSamplingControlBackend<S>, S: oi_kit_inference_core::TextExecutionSession<B>>
    ControlledGenerationSession<'_, B, S>
{
    /// Current temperature and RNG/adaptive compatibility facts at a quiescent
    /// boundary. No sampler or model work occurs.
    pub fn sampling_state(&mut self) -> Result<SamplingStateFacts, ControlledGenerationError> {
        self.validate_choice_boundary()?;
        Ok(B::sampling_control_facts(
            self.state.boundary(&mut self.driver)?.parts().1,
        ))
    }

    /// Applies a prospective temperature change or explicit reseed. Inherited RNG,
    /// penalties, committed history and adaptive counters remain unchanged unless
    /// the request explicitly reseeds randomness. Emits bounded provenance at the
    /// next absolute prediction; it cannot change earlier cache or semantic state.
    pub fn override_sampling(
        &mut self,
        request: SamplingOverride,
        emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<(), ControlledGenerationError> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.override_sampling_inner(request, emit)
        })) {
            Ok(Err(
                error @ ControlledGenerationError::Sampling(SamplingOverrideError::Backend(_)),
            )) => {
                // A native preparation error alone is not completion evidence.
                // Retain the backend recovery owner and fence further advancement.
                self.lifecycle.fail();
                self.state.finish_decoding();
                Err(error)
            }
            Ok(result) => result,
            Err(payload) => {
                self.lifecycle.fail();
                self.state.finish_decoding();
                std::panic::resume_unwind(payload)
            }
        }
    }

    fn override_sampling_inner(
        &mut self,
        request: SamplingOverride,
        mut emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
    ) -> Result<(), ControlledGenerationError> {
        self.validate_choice_boundary()?;
        let before = B::sampling_control_facts(self.state.boundary(&mut self.driver)?.parts().1);
        let after = oi_kit_inference_runtime::execution_control::apply_sampling_override(
            &mut self.state.boundary(&mut self.driver)?,
            request,
        )?;
        self.delivery.send(
            ObservedGenerationEvent::SamplingChanged {
                next_prediction: self.next_prediction(),
                request,
                before,
                after,
            },
            &mut emit,
        );
        self.delivery_result()
    }
}

impl<B: TextGenerationBackend, S: oi_kit_inference_core::TextExecutionSession<B>>
    LoadedModel<B, S>
{
    /// Agrees a caller-owned preparation result before entering a distributed run.
    /// Use this around fallible media or opaque-prompt preparation. Every peer
    /// must call the same stage in the same order, including on local failure.
    /// Local errors are preserved; `map_backend` translates peer/transport failure.
    /// Charges are cumulative, and rejection alone never proves native completion.
    pub fn finish_text_preparation<T, E>(
        &self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        local: Result<T, E>,
        map_backend: impl FnOnce(BackendFailure) -> E,
    ) -> Result<T, E> {
        self.runtime
            .finish_text_preparation(stage, local, map_backend)
    }

    /// As [`Self::finish_text_preparation`], with `Ok(None)` representing
    /// cancellation. A peer failure takes precedence over cancellation; a
    /// completed cancellation returns `Ok(None)` to every successful peer.
    pub fn finish_text_preparation_cancellable<T, E>(
        &self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        local: Result<Option<T>, E>,
        map_backend: impl FnOnce(BackendFailure) -> E,
    ) -> Result<Option<T>, E> {
        self.runtime
            .finish_text_preparation_cancellable(stage, local, map_backend)
    }

    /// Session lifetime logical preparation charges, including failed attempts.
    /// Model reset, snapshot restore and experimental branches do not refund them.
    pub fn text_preparation_usage(
        &self,
    ) -> Result<oi_kit_inference_core::run_preparation::TextPreparationUsage, BackendFailure> {
        self.runtime.text_preparation_usage()
    }

    /// Starts an admitted controlled request with explicit output interpretation.
    /// No prediction occurs until advancement; unsupported policies fail admission.
    pub fn start_controlled<'a>(
        &'a mut self,
        prepared: PreparedObservedGeneration<S::Prompt>,
        caller_stop_sequences: &[String],
        control: GenerationControlHandle,
        mut emit: impl FnMut(ControlledGenerationRecord) -> ControlFlow<()>,
        mode: OutputMode,
    ) -> Result<ControlledGenerationSession<'a, B, S>, ControlledGenerationError> {
        let control = prepared.control_handle.clone().unwrap_or(control);
        let cancellation = prepared
            .cancellation
            .clone()
            .unwrap_or_else(|| control.cancellation().clone());
        let preparation_started = Instant::now();
        use oi_kit_inference_core::run_preparation::TextPreparationStage as Stage;
        let host = (|| {
            if prepared.session_identity != self.session_identity {
                return Err(CaptureError::Invalid(
                    "prepared request belongs to another loaded session".into(),
                )
                .into());
            }
            if let ControlSupport::Unsupported { reason } = self
                .runtime
                .session()
                .text_execution_control_support(self.runtime.backend())
            {
                return Err(CaptureError::Unsupported(reason).into());
            }
            let (config, max_tokens) = self
                .resolve_text_generation_settings(prepared.settings, || {
                    Ok(prepared.prompt_token_ids.len() as u64)
                })
                .map_err(PreparedChatError::Generation)?;
            self.validate_refinement_canvas(prepared.canvas.as_deref())
                .map_err(PreparedChatError::Generation)?;
            let config = config.with_refinement_canvas(prepared.canvas.clone());
            let prepare_runtime = match mode {
                OutputMode::Semantic => prepared_chat_control_runtime,
                OutputMode::Text => prepared_text_control_runtime,
            };
            let semantic = prepare_runtime(
                &prepared.chat,
                caller_stop_sequences,
                self.token_validity.clone(),
            )
            .map_err(map_prepared_chat_setup_error)?;
            // Versioned initial policy identity; saved native sampler state retains
            // any later prospective changes. Compatibility also requires the opaque
            // exact driver/run identities, never this digest alone.
            use sha2::Digest;
            let semantic_identity = match mode {
                OutputMode::Text => None,
                OutputMode::Semantic => {
                    let plan = prepared
                        .chat
                        .generation_runtime_plan()
                        .expect("validated semantic plan");
                    let choice = match plan.tool_choice() {
                        crate::runtime::chat::ToolChoice::None => "none",
                        crate::runtime::chat::ToolChoice::Auto => "auto",
                        crate::runtime::chat::ToolChoice::Required => "required",
                    };
                    Some((
                        prepared.chat.format_profile_identity(),
                        plan.generation_constraint()
                            .map(|constraint| constraint.fingerprint),
                        choice,
                        prepared.chat.profile_stop_sequences(),
                    ))
                }
            };
            let configuration_identity: [u8; 32] = sha2::Sha256::digest(
                serde_json::to_vec(&(
                    EXECUTION_CONTROL_SCHEMA_VERSION,
                    mode,
                    self.tokenizer_fingerprint,
                    prepared.resolved,
                    prepared.settings.seed,
                    prepared.settings.decoding_mode,
                    prepared.canvas.as_deref(),
                    semantic_identity,
                    prepared.chat.eos_token_ids(),
                    caller_stop_sequences,
                ))
                .map_err(|error| CaptureError::Invalid(error.to_string()))?,
            )
            .into();
            let decoder = PreparedChatTokenDecoder {
                decoder: self.text_decoder(true),
            };
            let vocabulary = std::sync::Arc::clone(&decoder.decoder.tokenizer);
            let domain = oi_kit_inference_core::sampling::TokenDomain::new(
                self.token_validity
                    .allowed_mask()
                    .expect("facade always supplies a closed token domain")
                    .len(),
            );
            let pipeline = CommittedTokenPipeline::new(
                RawTokenDecoder::with_structural_tokens(decoder, semantic.structural_tokens),
                semantic.parser,
            );
            let cursor = CommittedGenerationCursor::new(prepared.chat.eos_token_ids(), max_tokens);
            let delivery = Delivery {
                configuration_identity,
                template: ObservedGenerationRecord {
                    schema_version: super::observed::GENERATION_SCHEMA_VERSION,
                    run_id: new_identity("run"),
                    artifact_identity: prepared.artifact_identity,
                    parameter_overlay_id: prepared.parameter_overlay_id,
                    session_id: self.session_identity.clone(),
                    #[cfg(feature = "tensor-capture")]
                    capture_plan_id: prepared.plan.identity().into(),
                    #[cfg(not(feature = "tensor-capture"))]
                    capture_plan_id: String::new(),
                    #[cfg(not(feature = "tensor-capture"))]
                    intervention_plan_id: None,
                    #[cfg(feature = "tensor-capture")]
                    intervention_plan_id: prepared
                        .intervention
                        .as_ref()
                        .map(|p| p.identity().into()),
                    event: ObservedGenerationEvent::Lifecycle {
                        status: GenerationStatus::Prepared,
                        next_prediction: 0,
                    },
                },
                budget: TraceBudget::new(prepared.trace_limits),
                control,
                cancellation,
                sequence: 0,
                epoch: 0,
                drafts: super::draft::DraftJournal::new(prepared.settings.draft_events),
                prediction: 0,
                prompt_length: prepared.prompt_token_ids.len() as u64,
                prompt_token_ids: prepared.prompt_token_ids.clone().into(),
                started: Instant::now(),
                preparation_elapsed: std::time::Duration::ZERO,
                timing: GenerationTiming::default(),
                closed: false,
                failure: None,
                semantic_prefix: Vec::new(),
            };
            let started = ObservedGenerationEvent::Started {
                prompt_token_ids: prepared.prompt_token_ids.clone(),
                generation: prepared.resolved,
                seed: prepared.settings.seed,
            };
            Ok::<_, ControlledGenerationError>((
                config,
                vocabulary,
                domain,
                pipeline,
                cursor,
                delivery,
                started,
                semantic.controller,
            ))
        })();
        let (mut config, vocabulary, domain, pipeline, cursor, mut delivery, started, controller) =
            self.runtime
                .finish_text_preparation(Stage::Request, host, |error| {
                    PreparedChatError::Backend(error).into()
                })?;
        let cache_eligible =
            prepared.prompt.is_none() && delivery.template.parameter_overlay_id.is_none();
        #[cfg(feature = "tensor-capture")]
        let cache_eligible =
            cache_eligible && prepared.plan.is_empty() && prepared.intervention.is_none();
        let prompt_cache = match &self.prompt_cache_store {
            Some(cache) if cache_eligible => cache
                .prepare(
                    &mut self.runtime,
                    &mut config,
                    &prepared.prompt_token_ids,
                    &delivery.cancellation,
                )?
                .map(|cache| (delivery.template.run_id.clone(), cache)),
            _ => None,
        };
        let reused = prompt_cache
            .as_ref()
            .map_or(0, |(_, cache)| cache.stats.reused_tokens);
        let prompt = match prepared.prompt {
            Some(prompt) => Ok(prompt),
            None => S::prepare_text_prompt(
                self.runtime.backend(),
                if reused == 0 {
                    prepared.prompt_token_ids
                } else {
                    prepared.prompt_token_ids[reused..].to_vec()
                },
            ),
        }
        .map_err(|error| {
            PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(error))
        });
        let prompt = self.runtime.finish_text_preparation(
            Stage::Prompt,
            prompt,
            PreparedChatError::Backend,
        )?;
        let mut driver = TextGenerationDriver::new(&mut self.runtime);
        let mut state = driver
            .start(
                prompt,
                config,
                TokenChoiceController::new(controller, domain),
            )
            .map_err(TextContinuationError::Generation)?;
        state.set_cancellation_token(delivery.cancellation.clone());
        state.bind_control_handle(&delivery.control)?;
        #[cfg(feature = "tensor-capture")]
        match prepared.intervention {
            Some(plan) => driver.enable_interventions(&mut state, prepared.plan, plan)?,
            None => driver.enable_capture(&mut state, prepared.plan)?,
        }
        #[cfg(not(feature = "tensor-capture"))]
        driver.runtime().finish_text_preparation(
            Stage::Instrumentation,
            Ok(()),
            PreparedChatError::Backend,
        )?;
        delivery.preparation_elapsed = prepared.preparation_elapsed + preparation_started.elapsed();
        delivery.send(started, &mut emit);
        let delivered = match delivery.failure.take() {
            Some(error) => Err(ControlledGenerationError::Capture(error)),
            None => Ok(if delivery.cancellation.is_cancelled() {
                None
            } else {
                Some(())
            }),
        };
        let ready = driver.runtime().finish_text_preparation_cancellable(
            Stage::Delivery,
            delivered,
            |error| PreparedChatError::Backend(error).into(),
        )?;
        if ready.is_none() {
            delivery.control.cancel();
        }
        Ok(ControlledGenerationSession {
            driver,
            state: ManagedTextContinuation::root(state),
            vocabulary,
            tokenizer_identity: self.tokenizer_fingerprint,
            snapshot_budget: None,
            branch_growth_known: false,
            cursor,
            pipeline,
            lifecycle: GenerationLifecycle::default(),
            prompt_cache,
            delivery,
        })
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>
            + oi_kit_inference_core::ModelCapabilitySession<B>,
    > ControlledGenerationSession<'_, B, S>
{
    /// Releases optional conversions at a completed, drained boundary without
    /// settling pending work. Preserves tokens, sampling state, epochs, snapshots
    /// and observation budgets. Subsequent inference can repopulate retention.
    /// Returns [`oi_kit_inference_core::residency::ParameterConversionTrimError::NotQuiescent`]
    /// if no canonical settled boundary is available. Released claims do not
    /// promise physical reclamation or flush the allocator cache. Re-query
    /// continuation forecasts after trimming to refresh pending conversion costs.
    pub fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        Vec<oi_kit_inference_core::residency::ParameterConversionRetentionTrimReport>,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        use oi_kit_inference_core::residency::ParameterConversionTrimError;
        if matches!(
            self.status(),
            GenerationStatus::Running | GenerationStatus::Failed
        ) {
            return Err(ParameterConversionTrimError::NotQuiescent);
        }
        self.state
            .boundary(&mut self.driver)
            .map_err(|_| ParameterConversionTrimError::NotQuiescent)?
            .trim_parameter_conversions()
    }

    /// Read-only model-scoped retention telemetry, shared with ordinary generation.
    /// This query does not settle pending work or change the controlled boundary.
    /// Effective policy can be disabled despite the load request. Unsupported or
    /// unavailable usage is not zero; retained payload already belongs to resident
    /// parameters. External speculative participants report their separate scopes.
    pub fn parameter_conversion_retention(
        &self,
    ) -> Result<
        oi_kit_inference_core::Observed<
            Vec<oi_kit_inference_core::residency::ParameterConversionRetentionReport>,
        >,
        oi_kit_inference_core::BackendFailure,
    > {
        S::parameter_conversion_retention(self.driver.runtime())
    }
}
