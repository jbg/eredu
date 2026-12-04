//! Prepared-chat request types and semantic generation machinery.

use oi_kit_inference_core::{
    generation::{
        FinishReason, GenerationCancellationToken, GenerationConfigOverrides, SemanticEvent,
    },
    SpeculativeDraft, SpeculativeOutputError, SpeculativeSemanticState, TokenFilter,
    TokenFilterController,
};
use oi_kit_inference_text::tokenizer::{
    ChatTemplateIdentity, ModelChatTemplate, Tokenizer as ChatTokenizer,
};

use super::{
    ChatCapabilityRejection, ChatRequestError, ConstraintError, ConstraintPreparationError,
    TextDecoderError, TextModelError,
};
use crate::api::TextDecoder;
use crate::runtime::chat::constraints::{ConstraintCompiler, ConstraintController};
use crate::runtime::chat::{
    prepare_format_profile, resolve_structural_tokens, CapabilitySupport, ChatCapabilities,
    ChatTemplateRequest, NativeToolRejection, NativeToolSupport, PreparedChat, SemanticSupport,
    ToolChoice,
};
use crate::runtime::generation::streaming::{
    CommittedTokenPipeline, CommittedTokenSource, RawTokenDecoder, SourceAdvancement,
    TokenDecoderBackend,
};
use std::collections::HashMap;

mod harmony;
mod ifm;
mod reasoning;

/// Model sampling and stopping settings for one prepared chat generation.
#[derive(Debug, Clone, Copy, Default)]
pub struct PreparedChatGenerationSettings {
    /// Typed overrides layered over checkpoint-declared generation settings.
    /// When both omit `max_new_tokens`, causal generation uses the effective
    /// context minus the prepared input's model positions. An unknown context
    /// uses a 256-token default. Initial diffusion caps its automatic allowance at 256.
    pub overrides: GenerationConfigOverrides,
    /// Sampling strategy; defaults to [`oi_kit_inference_core::TextSamplingStrategy::Standard`].
    ///
    /// Mirostat V2 requires a positive effective temperature after checkpoint
    /// defaults and overrides are resolved. It retains penalties and replaces
    /// top-k, top-p, and min-p. Vocabulary and tool constraints filter logits
    /// before sampling; adaptive state tracks the constrained distribution.
    /// Prepared speculative generation retains adaptive state per lane and
    /// disables exact optimistic lookahead promotion for Mirostat V2.
    pub strategy: oi_kit_inference_core::TextSamplingStrategy,
    /// Deterministic root seed used by the selected backend for stochastic sampling.
    pub seed: u64,
    /// Prompt chunking for eligible ordinary text execution (automatic by default).
    /// Local read-only capture follows eligible plain-text chunks. Architecture
    /// invocation limits and specialized execution policies also apply.
    pub prefill: oi_kit_inference_core::PrefillChunkPolicy,
    /// Initial decoding policy. Absence inherits the session's drafting selection,
    /// or the target's trained default when no drafting policy is retained.
    pub decoding_mode: Option<oi_kit_inference_core::decoding::DecodingMode>,
    /// Emits replaceable tentative blocks through bounded observed delivery.
    /// Draft IDs never enter committed text, tool constraints, or semantic parsing.
    pub draft_events: bool,
}

/// Explicit prompt source for semantic or text generation from a [`PreparedChat`].
///
/// `GenerationRequest::output_mode` selects semantic parsing or literal text output.
/// The selected variant determines only how the model prompt is prefetched.
pub enum PreparedChatInput<'a, P> {
    /// Counted typed input whose loaded-session and chat identity are checked at execution.
    SessionBound {
        /// Exact rendered chat paired with the payload.
        prepared_chat: &'a PreparedChat,
        /// Opaque counted prompt from typed preparation.
        payload: super::PreparedChatPayload<P>,
    },
    /// Tokenize and prefill the rendered prompt stored in the prepared chat.
    RenderedPrompt(&'a PreparedChat),
    /// Prefill exact token IDs with the chat's semantic and termination policy.
    /// Prompt preparation occurs inside coordinated run preparation.
    TokenIds {
        /// Prepared chat supplying generation policy.
        prepared_chat: &'a PreparedChat,
        /// Exact prefix; generation never forces the tested prediction.
        token_ids: Vec<u32>,
    },
    /// Prefill the session driver's already-prepared input.
    ///
    /// The caller must ensure that `prompt` represents the same rendered
    /// conversation as `prepared_chat`. This variant supports ordered image,
    /// audio, and video parts without discarding the chat's tool runtime plan.
    PreparedInput {
        /// Prepared chat that supplies generation and semantic-streaming state.
        prepared_chat: &'a PreparedChat,
        /// Session-prepared prompt supplied directly to model prefill.
        prompt: P,
    },
}

impl<'a, P> PreparedChatInput<'a, P> {
    /// Creates a text-only input from the prepared chat's rendered prompt.
    pub const fn rendered_prompt(prepared_chat: &'a PreparedChat) -> Self {
        Self::RenderedPrompt(prepared_chat)
    }

    /// Binds an already prepared session prompt to prepared-chat semantics.
    pub fn prepared_input(prepared_chat: &'a PreparedChat, prompt: P) -> Self {
        Self::PreparedInput {
            prepared_chat,
            prompt,
        }
    }

    /// Binds an exact token-ID prefix without creating native values early.
    pub fn token_ids(prepared_chat: &'a PreparedChat, token_ids: Vec<u32>) -> Self {
        Self::TokenIds {
            prepared_chat,
            token_ids,
        }
    }

    /// Returns the prepared chat that owns generation semantics.
    pub const fn prepared_chat(&self) -> &'a PreparedChat {
        match self {
            Self::RenderedPrompt(prepared_chat)
            | Self::TokenIds { prepared_chat, .. }
            | Self::SessionBound { prepared_chat, .. }
            | Self::PreparedInput { prepared_chat, .. } => prepared_chat,
        }
    }

    /// Returns the explicitly prepared session prompt, when present.
    pub const fn prepared_prompt(&self) -> Option<&P> {
        match self {
            Self::SessionBound { payload, .. } => payload.prepared_prompt(),
            Self::RenderedPrompt(_) | Self::TokenIds { .. } => None,
            Self::PreparedInput { prompt, .. } => Some(prompt),
        }
    }

    pub(super) fn validate_session(
        &self,
        session: &str,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        if let Self::SessionBound {
            prepared_chat,
            payload,
        } = self
        {
            payload.validate_session(session, prepared_chat)?;
        }
        Ok(())
    }

    pub(super) fn into_unbound(self) -> Self {
        match self {
            Self::SessionBound {
                prepared_chat,
                payload,
            } => payload.into_unbound(prepared_chat),
            input => input,
        }
    }
}

/// Request for semantic or literal text generation with optional session-owned drafting.
///
/// Consumed by `PlannedModel::generate` and `PlannedModel::with_controlled`.
/// Cache and execution-stream ownership belong to the selected backend
/// session. The prepared chat's portable constraint controller supplies a
/// vocabulary filter to the backend before each sampling submission.
pub struct GenerationRequest<'a, P, F> {
    /// Explicit prompt source and embedded format/runtime plan.
    pub input: PreparedChatInput<'a, P>,
    /// Semantic parsing or literal text decoding.
    pub output_mode: OutputMode,
    /// Portable sampling configuration, token limit, and random seed.
    pub settings: PreparedChatGenerationSettings,
    /// Additional decoded text sequences that terminate generation.
    pub caller_stop_sequences: &'a [String],
    /// One-shot cooperative-cancellation token for this request.
    pub cancellation: GenerationCancellationToken,
    /// Optional thread-safe mode commands shared with uninterrupted advancement.
    pub control_handle:
        Option<&'a oi_kit_inference_core::execution_control::GenerationControlHandle>,
    /// Called synchronously as each semantic event becomes available.
    pub on_event: F,
}

impl<P, F> GenerationRequest<'_, P, F> {
    pub(super) fn link_cancellation(&mut self) {
        if let Some(control) = self.control_handle {
            self.cancellation = self.cancellation.linked(control.cancellation());
        }
    }
}

/// Backend-independent failure preparing or executing a generation request.
///
/// Backend failures retain their original details through a common error source.
/// Portable tokenizer, constraint, semantic-streaming, and generation-lifecycle
/// failures have distinct variants.
#[derive(Debug, thiserror::Error)]
pub enum PreparedChatError {
    /// Prompt-cache format, storage or resource failure.
    #[error(transparent)]
    PromptCache(#[from] oi_kit_inference_core::cache::PromptCacheStoreError),
    /// Exact input accounting or capability observation failed.
    #[error(transparent)]
    Capability(#[from] oi_kit_inference_core::CapabilityError),
    /// Observed decoder IDs do not cover the prepared model positions.
    #[error("prepared decoder alignment has {actual} IDs for {expected} model positions")]
    Alignment {
        /// Counted model positions.
        expected: u64,
        /// Observed decoder IDs.
        actual: usize,
    },

    /// Requested decoding policy conflicts with the retained execution.
    #[error(transparent)]
    Decoding(#[from] oi_kit_inference_core::decoding::DecodingModeError),
    /// Portable text preparation failed.
    #[error(transparent)]
    Text(#[from] TextModelError),
    /// A backend returned a different number of lanes than were submitted.
    #[error("selected backend returned {actual} results, but expected {expected}")]
    OutputCardinality {
        /// Number of submitted lanes.
        expected: usize,
        /// Number of results returned by the backend.
        actual: usize,
    },

    /// Neutral physical-operation or retained mode-admission failure.
    #[error(transparent)]
    Operation(#[from] oi_kit_inference_core::TextOperationPolicyError),
    /// Capture admission, accounting, or transport bounds rejected the request.
    #[error(transparent)]
    Capture(#[from] oi_kit_inference_core::capture::CaptureError),
    /// The selected backend failed submission, completion, or token extraction.
    #[error("selected backend failed prepared-chat generation: {0}")]
    Backend(#[source] oi_kit_inference_core::BackendFailure),
    /// Portable constraint construction or advancement failed.
    #[error(transparent)]
    Constraint(#[from] ConstraintError),
    /// Portable generation lifecycle state was invalid.
    #[error(transparent)]
    Generation(#[from] oi_kit_inference_core::generation::GenerationError),
    /// Prompt or incremental token decoding failed.
    #[error(transparent)]
    Tokenizer(#[from] TextDecoderError),
    /// The prepared semantic plan or event stream was invalid.
    #[error("prepared-chat semantic generation failed: {0}")]
    Semantic(String),
    /// The backend ended its stream without a terminal token.
    #[error("backend generation ended without a terminal token")]
    MissingTerminalToken,
}

#[cfg(feature = "tensor-capture")]
impl From<oi_kit_inference_core::run_preparation::TextCaptureSetupError> for PreparedChatError {
    fn from(error: oi_kit_inference_core::run_preparation::TextCaptureSetupError) -> Self {
        match error {
            oi_kit_inference_core::run_preparation::TextCaptureSetupError::Capture(error) => {
                Self::Capture(error)
            }
            oi_kit_inference_core::run_preparation::TextCaptureSetupError::Preparation(error) => {
                Self::Backend(error)
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum PreparedChatSetupError {
    #[error(transparent)]
    Constraint(#[from] ConstraintError),
    #[error("{0}")]
    Semantic(String),
}

pub(super) struct SourceRequest<'a, P, D, F> {
    pub request: GenerationRequest<'a, P, F>,
    pub drafting: SpeculativeDraft<'a, D>,
    pub limits: Option<super::SpeculationOptions>,
    pub started: std::time::Instant,
}

/// One independently executable lane in a prepared-chat speculative batch.
///
/// Every lane owns portable sampling, a random root, stop configuration, and
/// callback. The facade constructs its constraint and decoder/parser pipeline
/// before dispatch; the backend allocates only its execution cache and sampling
/// state. Lanes are shared by the external-assistant and embedded-head drafting
/// strategies.
pub struct PreparedChatSpeculativeBatchLane<'a, P> {
    /// Explicit prompt source and embedded format/runtime plan.
    pub input: PreparedChatInput<'a, P>,
    /// Portable sampling configuration, token limit, and independent random root.
    pub settings: PreparedChatGenerationSettings,
    /// Additional decoded text sequences that terminate only this lane.
    pub caller_stop_sequences: &'a [String],
    /// One-shot cooperative-cancellation token owned only by this lane.
    pub cancellation: GenerationCancellationToken,
    /// Independent command mailbox for this lane.
    pub control_handle:
        Option<&'a oi_kit_inference_core::execution_control::GenerationControlHandle>,
    /// Called synchronously for canonical events from only this lane.
    pub on_event: Box<dyn FnMut(SemanticEvent) + 'a>,
}

/// Cohesive fair-scheduler request for independent prepared-chat speculative lanes.
/// Used by `PlannedModel::generate_speculative_batch` and
/// `generate_speculative_batch`.
pub struct PreparedChatSpeculativeBatchRequest<'a, P, D> {
    /// Semantic parsing or literal text for every lane.
    pub output_mode: OutputMode,
    /// Embedded or separately loaded draft-model selection.
    pub drafting: SpeculativeDraft<'a, D>,
    /// Independently executable prepared-chat lanes.
    pub lanes: Vec<PreparedChatSpeculativeBatchLane<'a, P>>,
}

/// Facade-prepared speculative grammar state consumed by a backend sampler.
///
/// The facade constructs semantic constraints or text-only tokenizer validity
/// from the prepared request. A backend applies its portable filters to native
/// logits and commits only tokens accepted by target verification.
#[derive(Clone)]
pub struct PreparedChatSpeculativeConstraint {
    controller: ConstraintController,
}

impl PreparedChatSpeculativeConstraint {
    pub(super) fn new(controller: ConstraintController) -> Self {
        Self { controller }
    }
}

impl TokenFilterController for PreparedChatSpeculativeConstraint {
    type Error = ConstraintError;

    fn current_filter(&mut self) -> Result<TokenFilter, Self::Error> {
        self.controller.current_filter()
    }

    fn current_decision(
        &mut self,
    ) -> Result<oi_kit_inference_core::TokenSamplingDecision<'_>, Self::Error> {
        self.controller.current_decision()
    }

    fn commit_token(&mut self, token_id: u32) -> Result<(), Self::Error> {
        self.controller.commit_token(token_id)
    }

    fn is_complete(&mut self) -> Result<bool, Self::Error> {
        self.controller.is_complete()
    }
}

impl oi_kit_inference_core::SpeculativeTokenFilterController for PreparedChatSpeculativeConstraint {
    fn continuation_storage_bytes(&self, additional_tokens: u64) -> Option<u64> {
        oi_kit_inference_core::SpeculativeTokenFilterController::continuation_storage_bytes(
            &self.controller,
            additional_tokens,
        )
    }

    fn control_snapshot_bytes(&self) -> Option<u64> {
        oi_kit_inference_runtime::execution_control::SnapshotTokenController::snapshot_storage_bytes(
            &self.controller,
        )
    }

    fn filter_at(&self, history: &[u32]) -> Result<TokenFilter, Self::Error> {
        self.controller.filter_at(history)
    }

    fn decision_at(
        &self,
        history: &[u32],
    ) -> Result<oi_kit_inference_core::TokenSamplingDecision<'_>, Self::Error> {
        oi_kit_inference_core::SpeculativeTokenFilterController::decision_at(
            &self.controller,
            history,
        )
    }

    fn prefix_is_complete(&self, history: &[u32]) -> Result<bool, Self::Error> {
        self.controller.prefix_is_complete(history)
    }
}

#[derive(Clone)]
pub(super) struct PreparedChatTokenDecoder {
    pub(super) decoder: TextDecoder,
}

impl TokenDecoderBackend for PreparedChatTokenDecoder {
    type Error = TextDecoderError;

    fn snapshot_storage_bytes(&self) -> Option<u64> {
        self.decoder.snapshot_storage_bytes()
    }

    fn continuation_storage_bounds(&self, max_tokens: u64) -> Option<(u64, u64)> {
        self.decoder.continuation_storage_bounds(max_tokens)
    }

    fn decode_token(
        &mut self,
        token_id: u32,
        _preserve_special: bool,
    ) -> Result<Vec<u8>, Self::Error> {
        let decoded = self.decoder.step(token_id)?.unwrap_or_default();
        Ok(decoded.into_bytes())
    }

    fn finish(&mut self) -> Result<Vec<u8>, Self::Error> {
        self.decoder.finish()?;
        Ok(Vec::new())
    }
}

pub(super) struct PreparedChatControlRuntime {
    pub(super) controller: ConstraintController,
    pub(super) parser: crate::runtime::generation::streaming::ToolRuntimeParser,
    pub(super) structural_tokens: HashMap<u32, String>,
}

pub(super) struct PreparedChatSemanticState {
    pipeline: CommittedTokenPipeline<PreparedChatTokenDecoder>,
    token_ids: Vec<u32>,
    events: Vec<SemanticEvent>,
}

impl PreparedChatSemanticState {
    pub(super) fn new(
        decoder: PreparedChatTokenDecoder,
        parser: crate::runtime::generation::streaming::ToolRuntimeParser,
        structural_tokens: HashMap<u32, String>,
    ) -> Self {
        Self {
            pipeline: CommittedTokenPipeline::new(
                RawTokenDecoder::with_structural_tokens(decoder, structural_tokens),
                parser,
            ),
            token_ids: Vec::new(),
            events: Vec::new(),
        }
    }
}

impl SpeculativeSemanticState for PreparedChatSemanticState {
    fn continuation_storage_bytes(&self, additional_tokens: u64) -> Option<u64> {
        let predictions = (self.token_ids.len() as u64).checked_add(additional_tokens)?;
        self.control_snapshot_bytes()?
            .checked_add(self.pipeline.continuation_storage_bytes(predictions)?)?
            .checked_add(
                self.pipeline
                    .continuation_event_storage_bytes(predictions)?,
            )?
            .checked_add(
                (self.token_ids.capacity() as u64)
                    .checked_add(additional_tokens)?
                    .checked_mul(8)?,
            )
    }

    fn control_snapshot_bytes(&self) -> Option<u64> {
        use crate::runtime::generation::storage::SnapshotStorage;
        self.pipeline
            .snapshot_storage_bytes()?
            .checked_add(self.token_ids.heap_bytes()?)?
            .checked_add(self.events.heap_bytes()?)?
            .checked_add(std::mem::size_of::<Self>() as u64)
    }

    fn fork_box(&self) -> Result<Box<dyn SpeculativeSemanticState>, SpeculativeOutputError> {
        let pipeline = self
            .pipeline
            .fork()
            .map_err(|error| SpeculativeOutputError::semantic("fork semantic state", error))?;
        Ok(Box::new(Self {
            pipeline,
            token_ids: self.token_ids.clone(),
            events: Vec::new(),
        }))
    }

    fn push_token(&mut self, token: u32) -> Result<bool, SpeculativeOutputError> {
        let matched = self
            .pipeline
            .push(token, &mut |event| self.events.push(event))
            .map_err(|error| SpeculativeOutputError::semantic("push token", error.to_string()))?;
        self.token_ids.push(token);
        Ok(matched)
    }

    fn finish(&mut self, reason: FinishReason) -> Result<(), SpeculativeOutputError> {
        self.pipeline
            .finish(reason, &mut |event| self.events.push(event))
            .map_err(|error| SpeculativeOutputError::semantic("finish", error.to_string()))
    }

    fn cancel(&mut self) -> Result<(), SpeculativeOutputError> {
        self.pipeline.cancel(&mut |event| self.events.push(event));
        Ok(())
    }

    fn take_events(&mut self) -> Vec<SemanticEvent> {
        std::mem::take(&mut self.events)
    }
}

/// Interpretation of committed output from a prepared prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub enum OutputMode {
    /// Parse recognized reasoning, text and tool protocols.
    #[default]
    Semantic,
    /// Decode literal text under the prepared prompt's text admission rules.
    Text,
}

impl OutputMode {
    pub(super) fn prepare_control(
        self,
        prepared_chat: &PreparedChat,
        caller_stop_sequences: &[String],
        validity: std::sync::Arc<TokenFilter>,
    ) -> Result<PreparedChatControlRuntime, PreparedChatSetupError> {
        let prepare = match self {
            Self::Semantic => prepared_chat_control_runtime,
            Self::Text => prepared_text_control_runtime,
        };
        prepare(prepared_chat, caller_stop_sequences, validity)
    }
}

pub(super) fn prepared_chat_control_runtime(
    prepared_chat: &PreparedChat,
    caller_stop_sequences: &[String],
    validity: std::sync::Arc<TokenFilter>,
) -> Result<PreparedChatControlRuntime, PreparedChatSetupError> {
    let semantic_plan = match prepared_chat.semantic_support() {
        SemanticSupport::Supported => prepared_chat
            .semantic_runtime_plan()
            .expect("supported prepared chats carry a semantic runtime plan"),
        SemanticSupport::Unsupported { reason } => {
            return Err(PreparedChatSetupError::Semantic(format!(
                "prepared chat does not have an executable semantic plan: {reason}"
            )));
        }
    };
    let generation_plan = prepared_chat
        .generation_runtime_plan()
        .expect("supported prepared chats carry a generation runtime plan");
    let controller =
        ConstraintController::from_generation_plan(generation_plan)?.with_validity(validity);
    let parser = generation_plan
        .create_parser_with_stops(caller_stop_sequences.iter().map(String::as_str))
        .map_err(PreparedChatSetupError::Semantic)?;
    let structural_tokens = semantic_plan
        .structural_tokens()
        .map(|(id, spelling)| (id, spelling.to_owned()))
        .collect();
    Ok(PreparedChatControlRuntime {
        controller,
        parser,
        structural_tokens,
    })
}

pub(super) fn prepared_text_control_runtime(
    prepared_chat: &PreparedChat,
    caller_stop_sequences: &[String],
    validity: std::sync::Arc<TokenFilter>,
) -> Result<PreparedChatControlRuntime, PreparedChatSetupError> {
    if let CapabilitySupport::Unsupported { reason } = prepared_chat.text_generation_support() {
        return Err(PreparedChatSetupError::Semantic(reason.clone()));
    }
    Ok(PreparedChatControlRuntime {
        controller: ConstraintController::text(validity),
        parser: crate::runtime::generation::streaming::ToolRuntimeParser::text(
            caller_stop_sequences.iter().map(String::as_str),
        ),
        structural_tokens: HashMap::new(),
    })
}

pub(super) enum GenerationStepKind {
    ModeChanged {
        acknowledgement: oi_kit_inference_core::decoding::ModeChangeAcknowledgement,
        position: oi_kit_inference_core::refinement::GenerationPosition,
    },
    Token {
        token: u32,
        score_kind: oi_kit_inference_core::refinement::PredictionScoreKind,
        position: oi_kit_inference_core::refinement::GenerationPosition,
    },
    Progress {
        progress: oi_kit_inference_core::TextProgress,
        position: oi_kit_inference_core::refinement::GenerationPosition,
    },
    #[cfg(feature = "tensor-capture")]
    Failed,
}

pub(super) struct BackendGenerationTokenSource<'a, 'delivery, B, S>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>,
{
    pub(super) generator:
        oi_kit_inference_core::ControlledTextGeneration<'a, B, ConstraintController, S>,
    pub(super) on_token: Option<&'delivery mut GenerationStepCallback<'delivery>>,
    pub(super) delivery_failure:
        Option<&'delivery dyn Fn() -> Option<oi_kit_inference_core::capture::CaptureError>>,
    pub(super) generation_started: std::time::Instant,
    pub(super) time_to_first_token: Option<std::time::Duration>,
    pub(super) prompt_cache: Option<super::prompt_cache::PromptCacheRun<'a, B, S>>,
    pub(super) cancellation: GenerationCancellationToken,
}

impl<B, S> CommittedTokenSource for BackendGenerationTokenSource<'_, '_, B, S>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>,
{
    type Error = PreparedChatError;

    fn finish_step<T, E>(
        &mut self,
        local: Result<T, E>,
        cancelled: bool,
        map_source: impl FnOnce(Self::Error) -> E,
    ) -> Result<Option<T>, E> {
        self.generator.finish_text_preparation_cancellable(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Delivery,
            local.map(|value| (!cancelled).then_some(value)),
            |error| map_source(PreparedChatError::Backend(error)),
        )
    }

    fn delivery_failure(&self) -> Option<oi_kit_inference_core::capture::CaptureError> {
        self.delivery_failure.and_then(|failure| failure())
    }

    fn advance(&mut self) -> Result<SourceAdvancement, Self::Error> {
        let started = std::time::Instant::now();
        let result = self.generator.advance_operation();
        let advance = match result {
            Ok(advance) => advance,
            Err(error) => {
                #[cfg(feature = "tensor-capture")]
                if let (Some(callback), Ok(Some(capture))) =
                    (&mut self.on_token, self.generator.take_captured_step())
                {
                    callback(
                        GenerationStepKind::Failed,
                        Some(capture),
                        started.elapsed().as_secs_f64(),
                    );
                }
                return Err(super::loaded::map_controlled_generation_error(error));
            }
        };
        #[cfg(feature = "tensor-capture")]
        let capture = self.generator.take_captured_step().map_err(|error| {
            PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(error))
        })?;
        #[cfg(not(feature = "tensor-capture"))]
        self.generator.settle_step().map_err(|error| {
            PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(error))
        })?;
        let (outcome, record) = match advance {
            Some(oi_kit_inference_core::TextAdvancement::ModeChanged(acknowledgement)) => (
                SourceAdvancement::Progress,
                GenerationStepKind::ModeChanged {
                    acknowledgement,
                    position: self.generator.position(),
                },
            ),
            None => return Ok(SourceAdvancement::Finished),
            Some(oi_kit_inference_core::TextAdvancement::Progress(progress)) => (
                SourceAdvancement::Progress,
                GenerationStepKind::Progress {
                    progress,
                    position: self.generator.position(),
                },
            ),
            Some(oi_kit_inference_core::TextAdvancement::Token(token)) => {
                if self.time_to_first_token.is_none() {
                    self.time_to_first_token = Some(self.generation_started.elapsed());
                }
                (
                    SourceAdvancement::Token(token.token_id()),
                    GenerationStepKind::Token {
                        token: token.token_id(),
                        score_kind: token.score_kind(),
                        position: token.position(),
                    },
                )
            }
        };
        if let Some(callback) = &mut self.on_token {
            callback(
                record,
                #[cfg(feature = "tensor-capture")]
                capture,
                started.elapsed().as_secs_f64(),
            );
        }
        let publishable =
            matches!(outcome, SourceAdvancement::Progress) && self.delivery_failure().is_none();
        let step = self.generator.position().execution_step;
        if let Some(cache) = self
            .prompt_cache
            .as_mut()
            .filter(|cache| publishable && cache.publication_due(step, &self.cancellation))
        {
            if let Some(runtime) = self.generator.prefill_boundary().map_err(|error| {
                PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(error))
            })? {
                cache.publish(runtime, &self.cancellation)?;
            }
        }
        Ok(outcome)
    }

    fn grammar_is_complete(&mut self) -> Result<bool, Self::Error> {
        self.generator
            .controller_mut()
            .grammar_is_complete()
            .map_err(PreparedChatError::Constraint)
    }
}

fn capability(condition: bool, reason: impl Into<String>) -> CapabilitySupport {
    if condition {
        CapabilitySupport::Supported
    } else {
        CapabilitySupport::Unsupported {
            reason: reason.into(),
        }
    }
}

fn validate_tagged_history(
    messages: &[serde_json::Value],
    parameter_suffix: &str,
    profile: &str,
) -> Result<(), TextModelError> {
    for (message_index, message) in messages.iter().enumerate() {
        let Some(tool_calls) = message
            .get("tool_calls")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        for (call_index, call) in tool_calls.iter().enumerate() {
            let function = call.get("function").unwrap_or(call);
            let Some(arguments) = function.get("arguments") else {
                continue;
            };
            let arguments = arguments.as_object().ok_or_else(|| {
                ChatRequestError::ToolHistory {
                    message_index,
                    call_index,
                    reason: format!(
                        "arguments must be a mapping for {profile} tagged-parameter templates; serialized strings are unsupported"
                    ),
                }
            })?;
            for (name, value) in arguments {
                if name.is_empty()
                    || name
                        .chars()
                        .any(|character| matches!(character, '<' | '>' | '\r' | '\n'))
                {
                    return Err(ChatRequestError::ToolHistory {
                        message_index,
                        call_index,
                        reason: format!("unsafe tagged parameter name {name:?}"),
                    }
                    .into());
                }
                if value
                    .as_str()
                    .is_some_and(|value| value.contains(parameter_suffix))
                {
                    return Err(ChatRequestError::ToolHistory {
                        message_index,
                        call_index,
                        reason: format!(
                            "parameter {name:?} contains the unescaped tagged-parameter closing delimiter"
                        ),
                    }
                    .into());
                }
            }
        }
    }
    Ok(())
}

fn recognize_gemma_protocol(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
) -> Option<crate::runtime::chat::PreparedFormatProfile> {
    use crate::runtime::chat::{
        dialect::{DialectParameters, GenerationPromptBehavior},
        gemma::{
            self, CHANNEL_CLOSE, CHANNEL_OPEN, STRING_DELIMITER, TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
            TOOL_RESPONSE_OPEN, TURN_CLOSE,
        },
        GEMMA4_STRUCTURAL_TOOL_SPEC,
    };

    let channel_tokens = [CHANNEL_OPEN.to_owned(), CHANNEL_CLOSE.to_owned()];
    let channel_ids = match resolve_structural_tokens(tokenizer, &channel_tokens) {
        Ok(ids) => ids,
        Err(_) => return None,
    };
    let reasoning_sentinel = "__oi_kit_inference_reasoning_probe_7c91__";
    let visible_sentinel = "__oi_kit_inference_visible_probe_28ad__";
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "oi_kit_inference_probe",
            "description": "protocol probe",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"]
            }
        }
    })];
    let user = serde_json::json!({"role": "user", "content": "__oi_kit_inference_user_probe__"});
    let assistant = serde_json::json!({
        "role": "assistant", "reasoning_content": reasoning_sentinel, "content": visible_sentinel,
    });
    let reasoning_frame = format!("{CHANNEL_OPEN}thought\n{reasoning_sentinel}\n{CHANNEL_CLOSE}");
    // Some templates preserve assistant reasoning only on turns with tool calls.
    let renders_reasoning = [false, true].into_iter().any(|with_call| {
        let mut assistant = assistant.clone();
        let probe_tools = if with_call {
            assistant["tool_calls"] = serde_json::json!([{
                "id": "reasoning-probe-call",
                "type": "function",
                "function": {
                    "name": "oi_kit_inference_probe",
                    "arguments": {"value": "probe-value"}
                }
            }]);
            tools.as_slice()
        } else {
            &[]
        };
        let prompts = tokenizer.apply_chat_template_json(
            selected_template.clone(),
            [vec![user.clone(), assistant]],
            Some(probe_tools),
            model_id,
            false,
            None,
        );
        prompts.is_ok_and(|prompts| {
            prompts.iter().any(|prompt| {
                prompt.contains(&reasoning_frame) && prompt.contains(visible_sentinel)
            })
        })
    });
    if !renders_reasoning {
        return None;
    }
    debug_assert_eq!(channel_ids.len(), 2);

    let mut thinking_on = serde_json::Map::new();
    thinking_on.insert("enable_thinking".into(), serde_json::Value::Bool(true));
    let mut thinking_off = serde_json::Map::new();
    thinking_off.insert("enable_thinking".into(), serde_json::Value::Bool(false));
    let generation_messages =
        vec![serde_json::json!({"role": "user", "content": "__oi_kit_inference_prompt_probe__"})];
    for kwargs in [&thinking_on, &thinking_off] {
        let with_prompt = match tokenizer.apply_chat_template_json(
            selected_template.clone(),
            [generation_messages.clone()],
            Some(&[]),
            model_id,
            true,
            Some(kwargs),
        ) {
            Ok(rendered) => rendered.into_iter().next()?,
            Err(_) => return None,
        };
        if !with_prompt.contains("<|turn>model\n") {
            return None;
        }
    }

    let mut semantic_tokens = channel_tokens.to_vec();
    let mut semantic_stops = Vec::new();
    for spelling in [TOOL_RESPONSE_OPEN, TURN_CLOSE] {
        if resolve_structural_tokens(tokenizer, &[spelling.to_owned()]).is_ok() {
            semantic_tokens.push(spelling.to_owned());
            semantic_stops.push(spelling.to_owned());
        }
    }

    let full_tool_tokens = [
        CHANNEL_OPEN,
        CHANNEL_CLOSE,
        TOOL_CALL_OPEN,
        TOOL_CALL_CLOSE,
        STRING_DELIMITER,
        TOOL_RESPONSE_OPEN,
        TURN_CLOSE,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    let tool_tokens_valid = resolve_structural_tokens(tokenizer, &full_tool_tokens).is_ok();
    let mapping_tool_messages = vec![
        serde_json::json!({"role": "user", "content": "probe"}),
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "probe-call",
                "type": "function",
                "function": {
                    "name": "oi_kit_inference_probe",
                    "arguments": {"value": "probe-value"}
                }
            }]
        }),
        serde_json::json!({
            "role": "tool",
            "tool_call_id": "probe-call",
            "content": "probe-response"
        }),
    ];
    let mapping_tool_arguments = tool_tokens_valid
        && tokenizer
            .apply_chat_template_json(
                selected_template.clone(),
                [mapping_tool_messages],
                Some(&tools),
                model_id,
                true,
                Some(&thinking_on),
            )
            .ok()
            .and_then(|rendered| rendered.into_iter().next())
            .is_some_and(|rendered| {
                rendered.contains(&format!("{TOOL_CALL_OPEN}call:oi_kit_inference_probe{{"))
                    && rendered.contains(TOOL_CALL_CLOSE)
                    && rendered.contains(TOOL_RESPONSE_OPEN)
                    && rendered.contains("probe-response")
            });
    let string_tool_messages = vec![
        serde_json::json!({"role": "user", "content": "probe"}),
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "probe-call",
                "type": "function",
                "function": {
                    "name": "oi_kit_inference_probe",
                    "arguments": "{\"value\":\"probe-value\"}"
                }
            }]
        }),
        serde_json::json!({
            "role": "tool",
            "tool_call_id": "probe-call",
            "content": "probe-response"
        }),
    ];
    let string_tool_arguments = tool_tokens_valid
        && tokenizer
            .apply_chat_template_json(
                selected_template.clone(),
                [string_tool_messages],
                Some(&tools),
                model_id,
                true,
                Some(&thinking_on),
            )
            .ok()
            .and_then(|rendered| rendered.into_iter().next())
            .is_some_and(|rendered| {
                rendered.contains(&format!("{TOOL_CALL_OPEN}call:oi_kit_inference_probe{{"))
                    && rendered.contains(TOOL_CALL_CLOSE)
                    && rendered.contains(TOOL_RESPONSE_OPEN)
                    && rendered.contains("probe-response")
            });
    let tool_output_protocol = mapping_tool_arguments || string_tool_arguments;
    let tool_input_rendering = tool_output_protocol;

    Some(crate::runtime::chat::PreparedFormatProfile {
        identity: Some("gemma.channels.v1".into()),
        dialect: Some(&gemma::GEMMA_CHANNEL_DIALECT),
        dialect_parameters: Some(gemma::parameters()),
        tool_dialect: tool_output_protocol.then_some(&gemma::GEMMA_TOOL_DIALECT),
        tool_dialect_parameters: tool_output_protocol
            .then_some(DialectParameters::Declarative(&GEMMA4_STRUCTURAL_TOOL_SPEC)),
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_control: crate::runtime::chat::ReasoningTemplateControl::Boolean(
            "enable_thinking",
        ),
        reasoning_effort_control: None,
        supports_tool_reasoning: true,
        supports_tool_input_rendering: tool_input_rendering,
        supports_mapping_tool_arguments: mapping_tool_arguments,
        supports_string_tool_arguments: string_tool_arguments,
        native_tool_unavailable_reason: (!tool_input_rendering).then(|| {
            "Gemma reasoning channels were recognized, but tool rendering probes failed".into()
        }),
        required_structural_tokens: semantic_tokens,
        tool_required_structural_tokens: if tool_output_protocol {
            full_tool_tokens
        } else {
            Vec::new()
        },
        stop_sequences: semantic_stops,
    })
}

fn recognize_inkling_protocol(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
    requested_generation_prompt: bool,
) -> Option<crate::runtime::chat::PreparedFormatProfile> {
    use crate::runtime::chat::{
        dialect::GenerationPromptBehavior,
        inkling::{
            self, CONTENT_INVOKE_TOOL_JSON, CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE,
            END_SAMPLING, MESSAGE_MODEL,
        },
        ReasoningTemplateControl,
    };

    let structural_tokens = [
        MESSAGE_MODEL,
        CONTENT_TEXT,
        CONTENT_THINKING,
        END_MESSAGE,
        END_SAMPLING,
    ]
    .map(str::to_owned)
    .to_vec();
    resolve_structural_tokens(tokenizer, &structural_tokens).ok()?;

    let reasoning_sentinel = "__oi_kit_inference_inkling_reasoning_probe_7c91__";
    let visible_sentinel = "__oi_kit_inference_inkling_visible_probe_28ad__";
    let rendered = tokenizer
        .apply_chat_template_json(
            selected_template.clone(),
            [vec![
                serde_json::json!({"role": "user", "content": "__oi_kit_inference_inkling_user_probe__"}),
                serde_json::json!({
                    "role": "assistant",
                    "reasoning_content": reasoning_sentinel,
                    "content": visible_sentinel,
                }),
            ]],
            Some(&[]),
            model_id,
            false,
            None,
        )
        .ok()?
        .into_iter()
        .next()?;
    let assistant_frames = format!(
        "{MESSAGE_MODEL}{CONTENT_THINKING}{reasoning_sentinel}{END_MESSAGE}{MESSAGE_MODEL}{CONTENT_TEXT}{visible_sentinel}{END_MESSAGE}{END_SAMPLING}"
    );
    if !rendered.contains(&assistant_frames) {
        return None;
    }

    let generation_probe = "__oi_kit_inference_inkling_prompt_probe__";
    let generation_messages =
        vec![serde_json::json!({"role": "user", "content": generation_probe})];
    let user_frame = format!("<|message_user|>{CONTENT_TEXT}{generation_probe}{END_MESSAGE}");
    let mut template_supplies_header = None;
    for (effort, expected) in [("none", "0"), ("high", "0.9")] {
        let kwargs = serde_json::Map::from_iter([(
            "reasoning_effort".into(),
            serde_json::Value::String(effort.into()),
        )]);
        let mut render = |add_generation_prompt| {
            tokenizer
                .apply_chat_template_json(
                    selected_template.clone(),
                    [generation_messages.clone()],
                    Some(&[]),
                    model_id,
                    add_generation_prompt,
                    Some(&kwargs),
                )
                .ok()?
                .into_iter()
                .next()
        };
        let history = render(false)?;
        let with_prompt = render(true)?;
        let effort_frame = format!(
            "<|message_system|>{CONTENT_TEXT}Thinking effort level: {expected}{END_MESSAGE}"
        );
        if !history.contains(&effort_frame) || !history.ends_with(&user_frame) {
            return None;
        }
        let supplies_header = match with_prompt.strip_prefix(&history)? {
            "" => false,
            MESSAGE_MODEL => true,
            _ => return None,
        };
        if template_supplies_header
            .replace(supplies_header)
            .is_some_and(|previous| previous != supplies_header)
        {
            return None;
        }
    }
    let parameters = inkling::parameters(template_supplies_header? && requested_generation_prompt);

    let tool_structural_tokens = [
        MESSAGE_MODEL,
        CONTENT_TEXT,
        CONTENT_THINKING,
        CONTENT_INVOKE_TOOL_JSON,
        END_MESSAGE,
        END_SAMPLING,
    ]
    .map(str::to_owned)
    .to_vec();
    let tool_tokens_valid = resolve_structural_tokens(tokenizer, &tool_structural_tokens).is_ok();
    let mapping_tool_arguments = tool_tokens_valid
        && render_protocol_probe(
            tokenizer,
            selected_template,
            model_id,
            serde_json::json!({"value": "probe-value"}),
        )
        .is_some_and(|rendered| {
            rendered.contains(concat!(
                "<|message_system|>tool_declare<|content_xml|>",
                "[{\"description\":\"protocol recognition probe\",\"name\":",
                "\"oi_kit_inference_probe_7c91\",\"parameters\":"
            )) && rendered.contains(concat!(
                "<|message_model|>oi_kit_inference_probe_7c91<|content_invoke_tool_json|>",
                "{\"name\":\"oi_kit_inference_probe_7c91\",\"args\":{\"value\":\"probe-value\"}}",
                "<|end_message|>"
            )) && rendered.contains(concat!(
                "<|message_tool|>oi_kit_inference_probe_7c91<|content_text|>",
                "\"__oi_kit_inference_tool_result_probe__\"<|end_message|>"
            ))
        });
    let string_tool_arguments = tool_tokens_valid
        && render_protocol_probe(
            tokenizer,
            selected_template,
            model_id,
            serde_json::Value::String("{\"value\":\"probe-value\"}".into()),
        )
        .is_some_and(|rendered| {
            rendered.contains(CONTENT_INVOKE_TOOL_JSON)
                && rendered.contains("__oi_kit_inference_tool_result_probe__")
        });
    let tool_output_protocol = mapping_tool_arguments || string_tool_arguments;

    Some(crate::runtime::chat::PreparedFormatProfile {
        identity: Some("inkling.messages.v1".into()),
        dialect: Some(&inkling::INKLING_MESSAGE_DIALECT),
        dialect_parameters: Some(parameters),
        tool_dialect: tool_output_protocol.then_some(&inkling::INKLING_TOOL_DIALECT),
        tool_dialect_parameters: tool_output_protocol.then_some(parameters),
        generation_prompt_behavior: GenerationPromptBehavior::HonorRequest,
        reasoning_template_control: ReasoningTemplateControl::NamedEffort {
            kwarg: "reasoning_effort",
            enabled: "high",
            disabled: "none",
        },
        reasoning_effort_control: None,
        supports_tool_reasoning: true,
        supports_tool_input_rendering: tool_output_protocol,
        supports_mapping_tool_arguments: mapping_tool_arguments,
        supports_string_tool_arguments: string_tool_arguments,
        native_tool_unavailable_reason: (!tool_output_protocol).then(|| {
            "Inkling reasoning and visible-text frames were recognized, but tool rendering probes failed"
                .into()
        }),
        required_structural_tokens: structural_tokens,
        tool_required_structural_tokens: if tool_output_protocol {
            tool_structural_tokens
        } else {
            Vec::new()
        },
        stop_sequences: vec![END_SAMPLING.into()],
    })
}

fn recognize_muse_atem_protocol(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
    requested_generation_prompt: bool,
) -> Option<crate::runtime::chat::PreparedFormatProfile> {
    use crate::runtime::chat::{
        atem::{self, EOM, EOT, MESSAGE, START},
        dialect::GenerationPromptBehavior,
        ReasoningEffortControl, ReasoningTemplateControl,
    };

    let structural_tokens = [START, MESSAGE, EOM, EOT].map(str::to_owned).to_vec();
    resolve_structural_tokens(tokenizer, &structural_tokens).ok()?;

    let rendered = render_reasoning_protocol_probe(tokenizer, selected_template, model_id)?;
    let expected = concat!(
        "<|start|>assistant to=self<|message|>__oi_kit_inference_reasoning_probe__<|eom|>",
        "<|start|>assistant to=user<|message|>__oi_kit_inference_visible_probe__<|eot|>"
    );
    if !rendered.contains(expected) {
        return None;
    }

    let generation_messages =
        vec![serde_json::json!({"role": "user", "content": "__oi_kit_inference_atem_prompt__"})];
    let protocols = [
        (
            "muse-glimmer.atem.v1",
            atem::AtemEffort::StrengthWords,
            ["low", "medium", "high", "xhigh"],
            "high",
            GenerationPromptBehavior::Always,
        ),
        (
            "muse-spark.atem.v1",
            atem::AtemEffort::EffortBudget,
            ["8", "32", "256", "512"],
            "xhigh",
            GenerationPromptBehavior::HonorRequest,
        ),
    ];
    let (identity, effort, _, enabled_effort, generation_prompt_behavior) =
        protocols
            .into_iter()
            .find(|(_, effort, rendered_strengths, _, _)| {
                let kwarg = effort.template_kwarg();
                ["low", "medium", "high", "xhigh"]
                    .into_iter()
                    .zip(rendered_strengths)
                    .all(|(effort, rendered_strength)| {
                        let kwargs = serde_json::Map::from_iter([(
                            kwarg.into(),
                            serde_json::Value::String(effort.into()),
                        )]);
                        let prompt = tokenizer
                            .apply_chat_template_json(
                                selected_template.clone(),
                                [generation_messages.clone()],
                                Some(&[]),
                                model_id,
                                true,
                                Some(&kwargs),
                            )
                            .ok()
                            .into_iter()
                            .flatten()
                            .next();
                        prompt.is_some_and(|prompt| {
                            prompt.contains(&format!("Reasoning strength: {rendered_strength}."))
                                && prompt.ends_with("<|start|>assistant")
                        })
                    })
            })?;
    let kwarg = effort.template_kwarg();
    let kwargs = serde_json::Map::from_iter([(
        kwarg.into(),
        serde_json::Value::String(enabled_effort.into()),
    )]);
    let without_prompt = tokenizer
        .apply_chat_template_json(
            selected_template.clone(),
            [generation_messages],
            Some(&[]),
            model_id,
            false,
            Some(&kwargs),
        )
        .ok()?
        .into_iter()
        .next()?;
    if generation_prompt_behavior == GenerationPromptBehavior::HonorRequest
        && without_prompt.ends_with("<|start|>assistant")
    {
        return None;
    }
    let parameters = atem::parameters(
        effort,
        if generation_prompt_behavior.resolve(requested_generation_prompt) {
            atem::AtemPrefix::PrefilledAssistant
        } else {
            atem::AtemPrefix::GeneratedAssistant
        },
    );

    let mapping = render_protocol_probe(
        tokenizer,
        selected_template,
        model_id,
        serde_json::json!({"value": "probe-value"}),
    );
    let mapping_tool_arguments = mapping.as_deref().is_some_and(|rendered| {
        [
            "<|start|>assistant to=self<|message|>__oi_kit_inference_reasoning_probe__<|eom|>",
            "<|start|>assistant to=oi_kit_inference_probe_7c91<|message|>",
            "<atem:function_calls>",
            "<atem:invoke name=\"oi_kit_inference_probe_7c91\">",
            "<atem:parameter name=\"value\">probe-value</atem:parameter>",
            "<|start|>tool oi_kit_inference_probe_7c91<|message|><tool_output name=\"oi_kit_inference_probe_7c91\">",
            "__oi_kit_inference_tool_result_probe__",
        ]
        .iter()
        .all(|marker| rendered.contains(marker))
    });

    Some(crate::runtime::chat::PreparedFormatProfile {
        identity: Some(identity.into()),
        dialect: Some(&atem::ATEM_DIALECT),
        dialect_parameters: Some(parameters),
        tool_dialect: mapping_tool_arguments.then_some(&atem::ATEM_DIALECT),
        tool_dialect_parameters: mapping_tool_arguments.then_some(parameters),
        generation_prompt_behavior,
        reasoning_template_control: ReasoningTemplateControl::RequiredEffort {
            kwarg,
            enabled: enabled_effort,
        },
        reasoning_effort_control: Some(ReasoningEffortControl {
            kwarg,
            supported: &["low", "medium", "high", "xhigh"],
        }),

        supports_tool_reasoning: true,
        supports_tool_input_rendering: mapping_tool_arguments,
        supports_mapping_tool_arguments: mapping_tool_arguments,
        supports_string_tool_arguments: false,
        native_tool_unavailable_reason: (!mapping_tool_arguments).then(|| {
            "Muse ATEM channels were recognized, but mapping-valued tool history did not pass the behavioral probe".into()
        }),
        required_structural_tokens: structural_tokens.clone(),
        tool_required_structural_tokens: if mapping_tool_arguments {
            structural_tokens
        } else {
            Vec::new()
        },
        stop_sequences: vec![EOT.into()],
    })
}

fn render_protocol_probe(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
    arguments: serde_json::Value,
) -> Option<String> {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "oi_kit_inference_probe_7c91",
            "description": "protocol recognition probe",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": false
            }
        }
    })];
    let messages = vec![
        serde_json::json!({"role": "user", "content": "__oi_kit_inference_user_probe__"}),
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "__oi_kit_inference_reasoning_probe__",
            "thinking": "__oi_kit_inference_reasoning_probe__",
            "tool_calls": [{
                "id": "abc123456",
                "type": "function",
                "function": {
                    "name": "oi_kit_inference_probe_7c91",
                    "arguments": arguments
                }
            }]
        }),
        serde_json::json!({
            "role": "tool",
            "name": "oi_kit_inference_probe_7c91",
            "tool_call_id": "abc123456",
            "content": "\"__oi_kit_inference_tool_result_probe__\""
        }),
        serde_json::json!({
            "role": "assistant",
            "content": "__oi_kit_inference_intermediate_assistant_probe__"
        }),
        serde_json::json!({"role": "user", "content": "__oi_kit_inference_followup_probe__"}),
    ];
    tokenizer
        .apply_chat_template_json(
            selected_template.clone(),
            [messages],
            Some(&tools),
            model_id,
            true,
            None,
        )
        .ok()?
        .into_iter()
        .next()
}

fn render_reasoning_protocol_probe(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
) -> Option<String> {
    tokenizer
        .apply_chat_template_json(
            selected_template.clone(),
            [vec![
                serde_json::json!({"role": "user", "content": "__oi_kit_inference_user_probe__"}),
                serde_json::json!({
                    "role": "assistant",
                    "reasoning_content": "__oi_kit_inference_reasoning_probe__",
                    "thinking": "__oi_kit_inference_reasoning_probe__",
                    "think": "__oi_kit_inference_reasoning_probe__",
                    "content": "__oi_kit_inference_visible_probe__"
                }),
            ]],
            Some(&[]),
            model_id,
            false,
            None,
        )
        .ok()?
        .into_iter()
        .next()
}

// Tool evidence cannot establish reasoning for an ordinary response. That
// projection requires a separate tool-free framing probe.
fn recognized_tool_profile(
    tokenizer: &ChatTokenizer,
    identity: &'static str,
    dialect: &'static dyn crate::runtime::chat::dialect::FormatDialect,
    parameters: crate::runtime::chat::dialect::DialectParameters,
    mapping_tool_arguments: bool,
    string_tool_arguments: bool,
) -> Option<crate::runtime::chat::PreparedFormatProfile> {
    let generation_prompt_behavior = dialect.generation_prompt_behavior(parameters).ok()?;
    let reasoning_template_kwarg = dialect.reasoning_template_kwarg(parameters).ok()?;
    let supports_tool_reasoning = dialect.supports_tool_reasoning(parameters).ok()?;
    let required_structural_tokens = dialect
        .required_structural_tokens(parameters)
        .ok()?
        .iter()
        .map(|token| (*token).to_owned())
        .collect::<Vec<_>>();
    let stop_sequences = dialect
        .stop_sequences(parameters)
        .ok()?
        .iter()
        .map(|stop| (*stop).to_owned())
        .collect::<Vec<_>>();
    resolve_structural_tokens(tokenizer, &required_structural_tokens).ok()?;
    let supports_tool_input_rendering = mapping_tool_arguments || string_tool_arguments;

    Some(crate::runtime::chat::PreparedFormatProfile {
        identity: Some(identity.into()),
        dialect: (!dialect.supports_reasoning_parsing(parameters)).then_some(dialect),
        dialect_parameters: (!dialect.supports_reasoning_parsing(parameters)).then_some(parameters),
        tool_dialect: Some(dialect),
        tool_dialect_parameters: Some(parameters),
        generation_prompt_behavior,
        reasoning_template_control:
            crate::runtime::chat::ReasoningTemplateControl::Boolean(reasoning_template_kwarg),
        reasoning_effort_control: None,
        supports_tool_reasoning,
        supports_tool_input_rendering,
        supports_mapping_tool_arguments: mapping_tool_arguments,
        supports_string_tool_arguments: string_tool_arguments,
        native_tool_unavailable_reason: (!supports_tool_input_rendering).then(|| {
            format!(
                "{identity} output was recognized, but structured tool-history rendering probes failed"
            )
        }),
        required_structural_tokens: required_structural_tokens.clone(),
        tool_required_structural_tokens: required_structural_tokens,
        stop_sequences,
    })
}

fn recognize_remaining_protocols(
    tokenizer: &mut ChatTokenizer,
    selected_template: &ModelChatTemplate,
    model_id: &str,
) -> Option<crate::runtime::chat::PreparedFormatProfile> {
    use crate::runtime::chat::{
        dialect::{DialectParameters, DECLARATIVE_DIALECT},
        lfm2::{LFM2_DIALECT, LFM2_PARAMETERS},
        DEEPSEEK31_STRUCTURAL_JSON_TOOL_SPEC, DEEPSEEK_STRUCTURAL_JSON_TOOL_SPEC,
        KIMI_K2_NATIVE_TOOL_SPEC, LLAMA3_JSON_TOOL_SPEC, LLAMA4_JSON_TOOL_SPEC,
        MINISTRAL_JSON_LIST_TOOL_SPEC, MISTRAL_JSON_LIST_TOOL_SPEC,
        NEMOTRON_NANO_JSON_LIST_TOOL_SPEC, NEMOTRON_NANO_V2_JSON_LIST_TOOL_SPEC,
        QWEN3_XML_TOOL_SPEC, QWEN_XML_TOOL_SPEC,
    };

    let mapping = render_protocol_probe(
        tokenizer,
        selected_template,
        model_id,
        serde_json::json!({"value": "__oi_kit_inference_mapping_argument_probe__"}),
    );
    let string = render_protocol_probe(
        tokenizer,
        selected_template,
        model_id,
        serde_json::Value::String(
            r#"{"value":"__oi_kit_inference_string_argument_probe__"}"#.into(),
        ),
    );
    let supports = |rendered: &Option<String>, required: &[&str]| {
        rendered
            .as_deref()
            .is_some_and(|rendered| required.iter().all(|part| rendered.contains(part)))
    };

    let kimi_markers = [
        "<|tool_calls_section_begin|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<|tool_calls_section_end|>",
        "## Return of abc123456",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let kimi_mapping = supports(&mapping, &kimi_markers);
    let kimi_string = supports(&string, &kimi_markers);
    if kimi_mapping || kimi_string {
        return recognized_tool_profile(
            tokenizer,
            "kimi-k2.native-tools.v1",
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(&KIMI_K2_NATIVE_TOOL_SPEC),
            kimi_mapping,
            kimi_string,
        );
    }

    let deepseek_common = [
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁sep｜>",
        "oi_kit_inference_probe_7c91",
        "<｜tool▁call▁end｜>",
        "<｜tool▁calls▁end｜>",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let deepseek_mapping = supports(&mapping, &deepseek_common);
    let deepseek_string = supports(&string, &deepseek_common);
    if deepseek_mapping || deepseek_string {
        let rendered = mapping.as_deref().or(string.as_deref())?;
        let (identity, spec) = if rendered.contains(
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>oi_kit_inference_probe_7c91\n```json\n",
        ) {
            (
                "deepseek.structural-json-tools.v1",
                &DEEPSEEK_STRUCTURAL_JSON_TOOL_SPEC,
            )
        } else if rendered
            .contains("<｜tool▁call▁begin｜>oi_kit_inference_probe_7c91<｜tool▁sep｜>")
        {
            (
                "deepseek.structural-json-tools.v2",
                &DEEPSEEK31_STRUCTURAL_JSON_TOOL_SPEC,
            )
        } else {
            return None;
        };
        return recognized_tool_profile(
            tokenizer,
            identity,
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            deepseek_mapping,
            deepseek_string,
        );
    }

    let lfm2_markers = [
        "<|tool_call_start|>",
        "oi_kit_inference_probe_7c91(",
        "<|tool_call_end|>",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let lfm2_mapping = supports(&mapping, &lfm2_markers);
    let lfm2_string = supports(&string, &lfm2_markers);
    if lfm2_mapping || lfm2_string {
        return recognized_tool_profile(
            tokenizer,
            "lfm2.python-tools.v1",
            &LFM2_DIALECT,
            DialectParameters::Custom(&LFM2_PARAMETERS),
            lfm2_mapping,
            lfm2_string,
        );
    }

    let qwen_markers = [
        "<tool_call>",
        "oi_kit_inference_probe_7c91",
        "<tool_response>",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let qwen_mapping = supports(&mapping, &qwen_markers);
    let qwen_string = supports(&string, &qwen_markers);
    if qwen_mapping || qwen_string {
        let tagged_mapping = mapping.as_deref().is_some_and(|rendered| {
            rendered.contains(
                "<tool_call>\n<function=oi_kit_inference_probe_7c91>\n<parameter=value>\n__oi_kit_inference_mapping_argument_probe__\n</parameter>\n</function>\n</tool_call>",
            )
        });
        let tagged_string = string.as_deref().is_some_and(|rendered| {
            rendered.contains("<function=oi_kit_inference_probe_7c91>\n<parameter=value>")
                && rendered.contains("__oi_kit_inference_string_argument_probe__")
        });
        if tagged_mapping || tagged_string {
            let mut effort_kwargs = serde_json::Map::new();
            effort_kwargs.insert("reasoning_effort".into(), serde_json::json!("low"));
            let qwen38 = tokenizer
                .apply_chat_template_json(
                    selected_template.clone(),
                    [vec![serde_json::json!({
                        "role": "user",
                        "content": "__oi_kit_inference_effort_probe__"
                    })]],
                    Some(&[]),
                    model_id,
                    false,
                    Some(&effort_kwargs),
                )
                .ok()
                .and_then(|rendered| rendered.into_iter().next())
                .is_some_and(|rendered| rendered.contains("Reasoning effort is set to low."));
            let identity = if qwen38 {
                "qwen3.8.tagged-parameter-tools.v1"
            } else {
                "qwen3.6.tagged-parameter-tools.v1"
            };
            let mut profile = recognized_tool_profile(
                tokenizer,
                identity,
                &DECLARATIVE_DIALECT,
                DialectParameters::Declarative(&crate::runtime::chat::TAGGED_PARAMETER_TOOL_SPEC),
                tagged_mapping,
                false,
            )?;
            if qwen38 {
                profile.reasoning_effort_control =
                    Some(crate::runtime::chat::ReasoningEffortControl {
                        kwarg: "reasoning_effort",
                        supported: &["low", "medium", "xhigh"],
                    });
            }
            return Some(profile);
        }
        let json_in_xml = |rendered: &Option<String>| {
            rendered.as_deref().is_some_and(|rendered| {
                rendered.contains("\"name\": \"oi_kit_inference_probe_7c91\"")
                    && rendered.contains("\"arguments\":")
            })
        };
        let qwen_mapping = qwen_mapping && json_in_xml(&mapping);
        let qwen_string = qwen_string && json_in_xml(&string);
        if !qwen_mapping && !qwen_string {
            return None;
        }
        let reasoning = render_reasoning_protocol_probe(tokenizer, selected_template, model_id)
            .is_some_and(|rendered| {
                rendered.contains(
                    "<think>\n__oi_kit_inference_reasoning_probe__\n</think>\n\n__oi_kit_inference_visible_probe__",
                )
            });
        let (identity, spec) = if reasoning {
            ("qwen.xml-tools.reasoning.v1", &QWEN3_XML_TOOL_SPEC)
        } else {
            ("xml-tools.v1", &QWEN_XML_TOOL_SPEC)
        };
        return recognized_tool_profile(
            tokenizer,
            identity,
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            qwen_mapping,
            qwen_string,
        );
    }

    let mistral_markers = [
        "[TOOL_CALLS]",
        "oi_kit_inference_probe_7c91",
        "abc123456",
        "[TOOL_RESULTS]",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let mistral_mapping = supports(&mapping, &mistral_markers);
    let mistral_string = supports(&string, &mistral_markers);
    if mistral_mapping || mistral_string {
        let rendered = mapping.as_deref().or(string.as_deref())?;
        let (identity, spec) = if rendered.contains("[TOOL_CALLS] [") {
            ("mistral.json-list-tools.v1", &MISTRAL_JSON_LIST_TOOL_SPEC)
        } else if rendered.contains("[TOOL_CALLS][") {
            (
                "mistral.json-list-tools.compact.v1",
                &MINISTRAL_JSON_LIST_TOOL_SPEC,
            )
        } else {
            return None;
        };
        return recognized_tool_profile(
            tokenizer,
            identity,
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            mistral_mapping,
            mistral_string,
        );
    }

    let nemotron_markers = [
        "<TOOLCALL>[",
        "oi_kit_inference_probe_7c91",
        "<TOOL_RESPONSE>[",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let nemotron_mapping = supports(&mapping, &nemotron_markers);
    let nemotron_string = supports(&string, &nemotron_markers);
    if nemotron_mapping || nemotron_string {
        let v2 = resolve_structural_tokens(tokenizer, &["<SPECIAL_12>".into()]).is_ok();
        let (identity, spec) = if v2 {
            (
                "nemotron.json-list-tools.reasoning.v1",
                &NEMOTRON_NANO_V2_JSON_LIST_TOOL_SPEC,
            )
        } else {
            (
                "nemotron.json-list-tools.v1",
                &NEMOTRON_NANO_JSON_LIST_TOOL_SPEC,
            )
        };
        return recognized_tool_profile(
            tokenizer,
            identity,
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            nemotron_mapping,
            nemotron_string,
        );
    }

    let llama_markers = [
        "oi_kit_inference_probe_7c91",
        "\"parameters\"",
        "__oi_kit_inference_tool_result_probe__",
    ];
    let llama_mapping = supports(&mapping, &llama_markers);
    let llama_string = supports(&string, &llama_markers);
    if llama_mapping || llama_string {
        let llama4 = resolve_structural_tokens(
            tokenizer,
            &[
                "<|python_start|>".into(),
                "<|python_end|>".into(),
                "<|eot|>".into(),
            ],
        )
        .is_ok();
        let (identity, spec) = if llama4 {
            ("llama.python-channel-tools.v1", &LLAMA4_JSON_TOOL_SPEC)
        } else {
            ("llama.json-tools.v1", &LLAMA3_JSON_TOOL_SPEC)
        };
        return recognized_tool_profile(
            tokenizer,
            identity,
            &DECLARATIVE_DIALECT,
            DialectParameters::Declarative(spec),
            llama_mapping,
            llama_string,
        );
    }

    None
}

pub(crate) fn prepare_chat_from_parts(
    tokenizer: &mut ChatTokenizer,
    template: ModelChatTemplate,
    model_id: &str,
    eos_token_ids: &[u32],
    constraint_compiler: Option<&Result<ConstraintCompiler, String>>,
    request: ChatTemplateRequest,
) -> Result<PreparedChat, TextModelError> {
    prepare_chat_from_parts_with_history(
        tokenizer,
        template,
        model_id,
        eos_token_ids,
        constraint_compiler,
        request,
        None,
    )
}

pub(super) fn prepare_chat_from_parts_with_history(
    tokenizer: &mut ChatTokenizer,
    template: ModelChatTemplate,
    model_id: &str,
    eos_token_ids: &[u32],
    constraint_compiler: Option<&Result<ConstraintCompiler, String>>,
    mut request: ChatTemplateRequest,
    history: Option<super::ChatToolArgumentFormat>,
) -> Result<PreparedChat, TextModelError> {
    crate::runtime::chat::ToolNameMap::validate_names(&mut request)?;
    crate::runtime::chat::tool_schema::parse_request_tools(&request.tools, false)?;
    if request.tool_choice == ToolChoice::Required && request.tools.is_empty() {
        return Err(ChatRequestError::RequiredToolsMissing.into());
    }
    if request.reasoning_effort.is_some() && request.enable_thinking == Some(false) {
        return Err(ChatRequestError::ConflictingOptions {
            first: "reasoning_effort".into(),
            second: "enable_thinking=false".into(),
        }
        .into());
    }
    let selected = template.select(Some(&request.tools))?;
    let template_identity = selected.identity().clone();
    let selected_template = match &template_identity {
        ChatTemplateIdentity::Single => ModelChatTemplate::Single(selected.template().to_owned()),
        ChatTemplateIdentity::Named(name) => ModelChatTemplate::Named(
            std::collections::BTreeMap::from([(name.clone(), selected.template().to_owned())]),
        ),
    };
    let mut profile = prepare_format_profile(selected.template());
    if profile.dialect.is_none() {
        if let Some(recognized) = ifm::recognize(tokenizer, &selected_template, model_id, &request)?
        {
            profile = recognized;
        }
    }
    if profile.dialect.is_none() {
        if let Some(recognized) = recognize_muse_atem_protocol(
            tokenizer,
            &selected_template,
            model_id,
            request.add_generation_prompt,
        )
        .or_else(|| recognize_gemma_protocol(tokenizer, &selected_template, model_id))
        .or_else(|| {
            recognize_inkling_protocol(
                tokenizer,
                &selected_template,
                model_id,
                request.add_generation_prompt,
            )
        })
        .or_else(|| harmony::recognize(tokenizer, &selected_template, model_id))
        .or_else(|| recognize_remaining_protocols(tokenizer, &selected_template, model_id))
        {
            profile = recognized;
        }
    }
    let mut reasoning_channel = None;
    if !profile
        .dialect
        .zip(profile.dialect_parameters)
        .is_some_and(|(dialect, parameters)| dialect.supports_reasoning_parsing(parameters))
    {
        let tool_reasoning = (profile.tool_dialect.is_some()
            && request.tool_choice != ToolChoice::None
            && !request.tools.is_empty())
        .then(|| {
            reasoning::recognize(
                tokenizer,
                &selected_template,
                model_id,
                &request,
                &request.tools,
            )
        })
        .flatten();
        if let Some((reasoning, channel)) = tool_reasoning.or_else(|| {
            reasoning::recognize(tokenizer, &selected_template, model_id, &request, &[])
        }) {
            reasoning_channel = Some(channel);
            if profile.tool_dialect.is_none() {
                profile.identity = reasoning.identity;
                profile.native_tool_unavailable_reason = reasoning.native_tool_unavailable_reason;
            }
            if profile.reasoning_effort_control.is_none() {
                profile.reasoning_effort_control = reasoning.reasoning_effort_control;
            }
            profile.reasoning_template_control = reasoning.reasoning_template_control;
            profile.dialect = reasoning.dialect;
            profile.dialect_parameters = reasoning.dialect_parameters;
            for marker in reasoning.required_structural_tokens {
                if !profile.required_structural_tokens.contains(&marker) {
                    profile.required_structural_tokens.push(marker);
                }
            }

            profile.supports_tool_reasoning = profile.tool_dialect.is_none()
                || reasoning::can_bind_tools(&profile)
                || (profile.supports_tool_reasoning
                    && profile
                        .tool_dialect
                        .zip(profile.tool_dialect_parameters)
                        .is_some_and(|(dialect, parameters)| {
                            dialect.supports_reasoning_parsing(parameters)
                        }));
        }
    }
    let naming = profile
        .tool_dialect
        .zip(profile.tool_dialect_parameters)
        .map(|(dialect, parameters)| dialect.tool_name_constraint(parameters))
        .transpose()
        .map_err(|reason| ConstraintPreparationError::Protocol { reason })?;
    let tool_names = crate::runtime::chat::ToolNameMap::normalize(&mut request, naming)?;
    if let Some(format) = history {
        super::chat_input::lower_tool_arguments(
            &mut request.messages,
            format,
            profile.supports_mapping_tool_arguments,
            profile.supports_string_tool_arguments,
        )?;
    }
    if profile
        .identity
        .as_deref()
        .is_some_and(|identity| identity.starts_with("qwen3.6."))
        && request.reasoning_effort.is_none()
        && request
            .extra_template_kwargs
            .contains_key("reasoning_effort")
    {
        return Err(ChatCapabilityRejection::ReasoningControl {
            control: "reasoning_effort".into(),
            reason: "Qwen3.6 does not expose reasoning_effort control".into(),
        }
        .into());
    }
    let extra_reasoning_effort = if request.reasoning_effort.is_none() {
        profile
            .reasoning_effort_control
            .and_then(|control| {
                request
                    .extra_template_kwargs
                    .get(control.kwarg)
                    .map(|value| (control, value))
            })
            .map(|(control, value)| {
                value.as_str().map(|value| (control, value)).ok_or_else(|| {
                    ChatRequestError::InvalidOption {
                        field: control.kwarg.into(),
                        reason: "must be a string".into(),
                    }
                })
            })
            .transpose()?
    } else {
        None
    };
    if let Some(reasoning_effort) = request
        .reasoning_effort
        .as_deref()
        .or_else(|| extra_reasoning_effort.map(|(_, value)| value))
    {
        if request.enable_thinking == Some(false) {
            return Err(ChatRequestError::ConflictingOptions {
                first: "reasoning_effort".into(),
                second: "enable_thinking=false".into(),
            }
            .into());
        }
        let control = profile.reasoning_effort_control.ok_or_else(|| {
            ChatCapabilityRejection::ReasoningControl {
                control: "reasoning_effort".into(),
                reason: format!(
                    "format profile {:?} does not expose reasoning_effort control",
                    profile.identity
                ),
            }
        })?;
        if !control.supported.contains(&reasoning_effort) {
            return Err(ChatRequestError::InvalidOption {
                field: "reasoning_effort".into(),
                reason: format!(
                    "unsupported value {reasoning_effort:?}; expected {}",
                    control.supported.join(", ")
                ),
            }
            .into());
        }
    }
    if matches!(profile.tool_dialect_parameters,
        Some(crate::runtime::chat::dialect::DialectParameters::Declarative(spec))
            if spec == &crate::runtime::chat::TAGGED_PARAMETER_TOOL_SPEC)
    {
        validate_tagged_history(&request.messages, "</parameter>", "XML")?;
    }
    if let crate::runtime::chat::ReasoningTemplateControl::RequiredEffort { kwarg, .. } =
        profile.reasoning_template_control
    {
        if request.enable_thinking == Some(false) {
            return Err(ChatCapabilityRejection::ReasoningControl {
                control: "enable_thinking".into(),
                reason: "This chat template does not expose a reasoning-disable control".into(),
            }
            .into());
        }
        if let Some(value) = request.extra_template_kwargs.get(kwarg) {
            let Some(strength) = value.as_str() else {
                return Err(ChatRequestError::InvalidOption {
                    field: kwarg.into(),
                    reason: "must be one of low, medium, high, or xhigh".into(),
                }
                .into());
            };
            if !matches!(strength, "low" | "medium" | "high" | "xhigh") {
                return Err(ChatRequestError::InvalidOption {
                    field: kwarg.into(),
                    reason: format!(
                        "unsupported {kwarg} {strength:?}; expected low, medium, high, or xhigh"
                    ),
                }
                .into());
            }
        }
    }
    let semantic_failure = profile
        .native_tool_unavailable_reason
        .clone()
        .unwrap_or_else(|| "no semantic protocol was recognized".into());
    let tool_surface_requested =
        !request.tools.is_empty() || request.tool_choice == ToolChoice::Required;
    let text_generation_support = if tool_surface_requested {
        CapabilitySupport::Unsupported {
            reason: "text generation does not support tool declarations or required tool calls; prepare a request without tools".into(),
        }
    } else if request.enable_thinking == Some(true) && !request.allow_unparsed_reasoning {
        CapabilitySupport::Unsupported {
            reason: "text generation does not parse explicit thinking; set allow_unparsed_reasoning to opt into raw output".into(),
        }
    } else {
        CapabilitySupport::Supported
    };
    let tool_protocol_available = profile.tool_dialect.is_some()
        && profile.tool_dialect_parameters.is_some()
        && constraint_compiler.is_some_and(Result::is_ok);
    if tool_surface_requested && profile.tool_dialect.is_some() {
        if let Some(Err(reason)) = constraint_compiler {
            return Err(ConstraintPreparationError::Compiler {
                reason: reason.clone(),
            }
            .into());
        }
    }
    let native_tool_support = if tool_protocol_available {
        NativeToolSupport::Supported
    } else {
        NativeToolSupport::Unsupported {
            rejection: if profile.tool_dialect.is_some() {
                match constraint_compiler {
                    None => NativeToolRejection::MissingConstraintData,
                    Some(Err(reason)) => NativeToolRejection::ConstraintInitializationFailed {
                        reason: reason.clone(),
                    },
                    Some(Ok(_)) => NativeToolRejection::UnrecognizedProtocol {
                        reason: semantic_failure.clone(),
                    },
                }
            } else {
                NativeToolRejection::UnrecognizedProtocol {
                    reason: semantic_failure.clone(),
                }
            },
        }
    };

    let selected_runtime = if tool_surface_requested && tool_protocol_available {
        profile
            .tool_dialect
            .zip(profile.tool_dialect_parameters)
            .map(|(dialect, _)| (dialect, true))
    } else if tool_surface_requested && profile.tool_dialect.is_none() {
        None
    } else {
        profile
            .dialect
            .zip(profile.dialect_parameters)
            .map(|(dialect, _)| (dialect, false))
    };
    let selected_runtime = selected_runtime
        .map(|(dialect, has_tool_surface)| {
            if tool_surface_requested {
                constraint_compiler
                    .ok_or(ChatCapabilityRejection::NativeTools(
                        NativeToolRejection::MissingConstraintData,
                    ))?
                    .as_ref()
                    .map_err(|reason| ConstraintPreparationError::Compiler {
                        reason: reason.clone(),
                    })?;
            }
            let tokens = if has_tool_surface {
                &profile.tool_required_structural_tokens
            } else {
                &profile.required_structural_tokens
            };
            let ids = resolve_structural_tokens(tokenizer, tokens)
                .map_err(|reason| ConstraintPreparationError::StructuralTokens { reason })?;
            Ok::<_, TextModelError>((dialect, has_tool_surface, ids))
        })
        .transpose()?;
    if request.tool_choice != ToolChoice::None
        && request.enable_thinking == Some(true)
        && !request.tools.is_empty()
        && !profile.supports_tool_reasoning
    {
        return Err(ChatCapabilityRejection::NativeTools(
            NativeToolRejection::ReasoningCombinationUnsupported {
                profile: profile.identity.clone(),
            },
        )
        .into());
    }

    let mut extra_template_kwargs = request.extra_template_kwargs.clone();
    let template_tools = if request.tool_choice == ToolChoice::None {
        &[][..]
    } else {
        request.tools.as_slice()
    };
    let add_generation_prompt = profile
        .generation_prompt_behavior
        .resolve(request.add_generation_prompt);

    if let Some(enable_thinking) = request.enable_thinking {
        let explicit_required_effort = match profile.reasoning_template_control {
            crate::runtime::chat::ReasoningTemplateControl::RequiredEffort { kwarg, .. } => {
                extra_template_kwargs.contains_key(kwarg)
            }
            _ => false,
        };
        if !explicit_required_effort {
            let (kwarg, value) = profile
                .reasoning_template_control
                .template_entry(enable_thinking);
            extra_template_kwargs.insert(kwarg.into(), value);
        }
    }
    if let Some(reasoning_effort) = &request.reasoning_effort {
        let control = profile
            .reasoning_effort_control
            .expect("reasoning effort was validated against the recognized profile");
        extra_template_kwargs.insert(
            control.kwarg.into(),
            serde_json::Value::String(reasoning_effort.clone()),
        );
    }

    let without_generation_prompt = tokenizer
        .apply_chat_template_json(
            selected_template.clone(),
            [request.messages.clone()],
            Some(template_tools),
            model_id,
            false,
            Some(&extra_template_kwargs),
        )?
        .into_iter()
        .next()
        .expect("one input conversation must produce one rendered prompt");
    let with_generation_prompt = tokenizer
        .apply_chat_template_json(
            selected_template,
            [request.messages.clone()],
            Some(template_tools),
            model_id,
            true,
            Some(&extra_template_kwargs),
        )?
        .into_iter()
        .next()
        .expect("one input conversation must produce one rendered prompt");
    let generation_prompt = with_generation_prompt
        .strip_prefix(&without_generation_prompt)
        .unwrap_or_default()
        .to_owned();
    let rendered_prompt = if add_generation_prompt {
        with_generation_prompt
    } else {
        without_generation_prompt
    };

    let thinking = request.enable_thinking.or_else(|| {
        let crate::runtime::chat::ReasoningTemplateControl::Boolean(kwarg) =
            profile.reasoning_template_control
        else {
            return None;
        };
        extra_template_kwargs
            .get(kwarg)
            .and_then(serde_json::Value::as_bool)
    });
    reasoning::bind_generation_prompt(
        &mut profile,
        tokenizer,
        reasoning_channel,
        &generation_prompt,
        add_generation_prompt,
        thinking,
    )?;

    let generation_runtime_plan = match selected_runtime {
        Some((dialect, has_tool_surface, mut resolved_ids)) => {
            let (parameters, structural_tokens) = if has_tool_surface {
                (
                    profile.tool_dialect_parameters,
                    &profile.tool_required_structural_tokens,
                )
            } else {
                (
                    profile.dialect_parameters,
                    &profile.required_structural_tokens,
                )
            };
            let parameters = parameters.expect("admitted format parameters");
            // Binding a rendered reasoning prefix can append tokenizer-owned channel markers.
            if resolved_ids.len() != structural_tokens.len() {
                resolved_ids = resolve_structural_tokens(tokenizer, structural_tokens)
                    .map_err(|reason| ConstraintPreparationError::StructuralTokens { reason })?;
            }
            Some(
                crate::runtime::chat::GenerationRuntimePlan::prepare(
                    constraint_compiler.and_then(|compiler| compiler.as_ref().ok()),
                    dialect,
                    parameters,
                    if has_tool_surface {
                        &request.tools
                    } else {
                        &[]
                    },
                    if has_tool_surface {
                        request.tool_choice
                    } else {
                        ToolChoice::None
                    },
                    request.parallel_tool_calls,
                    structural_tokens.clone(),
                    resolved_ids,
                    profile.stop_sequences.clone(),
                    has_tool_surface,
                )?
                .with_tool_names(tool_names),
            )
        }
        None => None,
    };
    let preserved_structural_token_ids = generation_runtime_plan
        .as_ref()
        .map(|plan| {
            plan.semantic_plan()
                .structural_tokens()
                .map(|(id, _)| id)
                .collect()
        })
        .unwrap_or_default();
    let semantic_support = if generation_runtime_plan.is_some() {
        SemanticSupport::Supported
    } else {
        SemanticSupport::Unsupported {
            reason: semantic_failure.clone(),
        }
    };
    if request.enable_thinking == Some(true)
        && !generation_runtime_plan
            .as_ref()
            .is_some_and(|plan| plan.semantic_plan().supports_reasoning_parsing())
        && !request.allow_unparsed_reasoning
    {
        return Err(ChatCapabilityRejection::ReasoningParsing {
            reason: format!("thinking was explicitly enabled, but no semantic reasoning protocol was recognized: {semantic_failure}; set allow_unparsed_reasoning to opt into raw output"),
        }.into());
    }

    let capabilities = ChatCapabilities {
        reasoning_parser: capability(
            generation_runtime_plan
                .as_ref()
                .is_some_and(|plan| plan.semantic_plan().supports_reasoning_parsing()),
            "the selected protocol does not provide a recognized reasoning channel",
        ),
        visible_text_parser: capability(
            generation_runtime_plan.is_some(),
            "no semantic visible-text parser was recognized",
        ),
        tool_output_parser: capability(
            profile.tool_dialect.is_some(),
            "generated tool-call envelopes were not recognized",
        ),
        tool_input_rendering: capability(
            profile.supports_tool_input_rendering,
            "tool-call and tool-response rendering probes did not establish support",
        ),
        mapping_tool_arguments: capability(
            profile.supports_mapping_tool_arguments,
            "tool-call history with mapping arguments was not established",
        ),
        string_tool_arguments: capability(
            profile.supports_string_tool_arguments,
            "tool-call history with serialized string arguments was not established",
        ),
        constrained_tool_generation: capability(
            profile.tool_dialect.is_some() && constraint_compiler.is_some_and(Result::is_ok),
            "no compatible tokenizer constraint compiler is available",
        ),
    };

    Ok(PreparedChat {
        rendered_prompt,
        generation_prompt,
        template_identity,
        format_profile_identity: profile.identity,
        reasoning_efforts: profile
            .reasoning_effort_control
            .map_or(&[], |control| control.supported),
        native_tool_support,
        semantic_support,
        text_generation_support,
        capabilities,
        generation_runtime_plan,
        eos_token_ids: eos_token_ids.to_vec(),
        preserved_structural_token_ids,
        profile_stop_sequences: profile.stop_sequences,
    })
}

#[cfg(feature = "tensor-capture")]
pub(super) type GenerationStepCallback<'a> =
    dyn FnMut(GenerationStepKind, Option<oi_kit_inference_core::capture::CapturedStep>, f64) + 'a;

#[cfg(not(feature = "tensor-capture"))]
pub(super) type GenerationStepCallback<'a> = dyn FnMut(GenerationStepKind, f64) + 'a;
