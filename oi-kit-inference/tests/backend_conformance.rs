//! End-to-end conformance suite for a backend implemented without MLX.
//!
//! The client probes are generic over neutral contracts so new backend
//! implementations can reuse the same loading, generation, capability, media,
//! speculative, realtime, distributed, automatic-planning, and residency
//! realization call shapes.

#[cfg(feature = "tensor-capture")]
use oi_kit_inference_core::backend::TextOperationDriver;
use oi_kit_inference_runtime::speculative::autoregressive::SpeculativeGenerationBackend;

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    num::{NonZeroU8, NonZeroUsize},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use oi_kit_inference::runtime::speculative::SpeculativeBatchBackend;
use oi_kit_inference::{
    api::{
        GenerationRequest, LoadedModel, LoadedTextModelConfig, PreparedChatError,
        PreparedChatGenerationSettings, PreparedChatInput, PreparedChatSpeculativeBatchLane,
        PreparedChatSpeculativeBatchRequest, SpeculationOptions,
    },
    runtime::chat::{ChatTemplateRequest, PreparedChat},
};
use oi_kit_inference_architectures::ModelKind;
use oi_kit_inference_core::{
    checkpoint::TensorDtype,
    residency::{
        MemoryTier, OffloadConfig, OffloadPlan, OffloadUnitId, OffloadUnitSpec, ResidencyLedger,
        ResidencyPolicy,
    },
    AdmissionRequest, AdmissionResult, ArtifactFormat, AutomaticPlanRequest, AutomaticPlanner,
    AutomaticPlanningBackend, AutomaticPlanningError, BackendDescriptor, BackendId,
    BackendProvider, BackendSession, BoundedCompletion, BoundedCompletionOutcome,
    BoundedCompletionWait, BoundedResidencyRequirement, CacheStateStrategy, CandidateAdmission,
    CapabilityError, CollectiveGroupDescriptor, CollectiveGroupId, CollectiveScope, Completion,
    DeviceCapabilities, DeviceDescriptor, DevicePlan, DistributedCapabilities,
    DistributedModelSession, DistributedSession, DistributedSessionDescriptor, DraftPlacementPlan,
    DraftingPlan, EstimationCompleteness, ExecutionPlan, ExecutionPlanBackendFactory,
    ExecutionPlanReport, ExecutionPlanTargetSelection, ExternalDraftArtifact, FinishReason,
    GenerationConfigOverrides, HardwareBackendProfile, HardwareDeviceProfile,
    HardwareMemorySemantics, HardwareProfile, InputModalities, InputTokenCount, Media,
    ModelCapabilities, ModelCapabilitySession, ModelLoadingBackend, ModelResourceProfile,
    ModelRuntime, MultimodalPreparationFailure, MultimodalPreparationSession, MultimodalRequest,
    MultimodalSegment, ObservationSet, ObservationValue, Observed, PhysicalMemorySemantics,
    PreparedModel, PreparedSpeculativeLane, RealizedDrafting, ResidencyPlan, RgbImage,
    RuntimeStateEstimate, SamplingPlacement, SelectedExecutionPlanTarget, SemanticEvent,
    SessionCapabilities, SpeculativeCallbackPublisher, SpeculativeCapability, SpeculativeCommit,
    SpeculativeDraft, SpeculativeDraftRandomPosition, SpeculativeDraftSource, SpeculativeExecutor,
    SpeculativeGenerationBatchOutput, SpeculativeGenerationOutput, SpeculativeGenerationVisitor,
    SpeculativeOutputRuntime, SpeculativePrefill, SpeculativeRandomness, SpeculativeSampling,
    SpeculativeSemanticConstraint, SpeculativeTokenFilterController, StateMemoryLayout,
    StaticMemoryReport, Submission, TextGenerationBackend, TextGenerationConfig, TokenFilter,
    TokenOutput, ValueDescriptor, AUTOMATIC_SCHEMA_VERSION,
};
use oi_kit_inference_runtime::speculative::autoregressive::ResidentBatchRoute;
use oi_kit_inference_text::tokenizer::{ModelChatTemplate, Tokenizer as ChatTokenizer};
use tokenizers::{
    decoders::byte_level::ByteLevel, models::wordlevel::WordLevel,
    pre_tokenizers::whitespace::Whitespace, AddedToken, Tokenizer,
};

const QWEN_TEMPLATE: &str =
    include_str!("fixtures/chat_templates/qwen2.5-7b-instruct-acbd9653.jinja");
const NO_SPECULATIVE_RESULTS_PROMPT_TOKEN: u32 = u32::MAX;
const MULTIPLE_SPECULATIVE_RESULTS_PROMPT_TOKEN: u32 = u32::MAX - 1;

#[path = "backend_conformance/decoding_modes.rs"]
mod decoding_modes;
#[path = "backend_conformance/iterative.rs"]
mod iterative;

#[path = "backend_conformance/chat_input.rs"]
mod chat_input;
#[path = "backend_conformance/checkpoint_recipe.rs"]
mod checkpoint_recipe;
#[path = "backend_conformance/control.rs"]
mod control;
#[path = "backend_conformance/controlled_speculative.rs"]
mod controlled_speculative;
#[path = "backend_conformance/conversion_retention.rs"]
mod conversion_retention;
#[path = "backend_conformance/forecast.rs"]
mod forecast;
#[path = "backend_conformance/observed_mock.rs"]
mod observed_mock;
#[path = "backend_conformance/preparation.rs"]
mod preparation;
#[path = "backend_conformance/reasoning.rs"]
mod reasoning;
#[path = "backend_conformance/session.rs"]
mod session;
#[path = "backend_conformance/templates.rs"]
mod templates;
#[path = "backend_conformance/text.rs"]
mod text;
#[path = "backend_conformance/timing.rs"]
mod timing;
#[path = "backend_conformance/tool_names.rs"]
mod tool_names;

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "oi-kit-inference-backend-conformance-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct MockBackend;
struct MockSession {
    effective_context: Observed<u64>,
    switchable: bool,
    mode_settlements: std::sync::Arc<std::sync::Mutex<decoding_modes::ModeAudit>>,
    iterative: bool,
    retention_forecast: bool,
    retention_failure: bool,
    retention_claims: std::sync::Arc<
        std::sync::Mutex<
            Vec<oi_kit_inference_core::residency::conversion_claim::ConversionRetentionClaim>,
        >,
    >,
    retention: oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget,
    cache_positions: u64,
    authority: oi_kit_inference_core::SessionAuthority,
    intervention_identity: String,
    distributed: MockDistributedSession,
}
struct Done;
struct MockSessionCompletion(oi_kit_inference_core::SubmissionLease);
#[derive(Clone)]
struct MockToken(u32);

#[derive(Debug, thiserror::Error)]
enum MockError {
    #[error("synthetic capture failure: {0}")]
    Capture(String),
    #[error(transparent)]
    Authority(#[from] oi_kit_inference_core::SessionAuthorityError),
    #[error(transparent)]
    Admission(#[from] oi_kit_inference_core::SessionAdmissionError),
    #[error("synthetic token extraction failure for token {0}")]
    Token(u32),
    #[error("synthetic speculative failure: {0}")]
    Speculative(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl oi_kit_inference_nn::ClassifiedError for MockError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Authority(e) => oi_kit_inference_core::BackendFailure::from(*e).kind(),
            Self::Admission(_) => BackendFailureKind::InvalidSession,
            Self::Capture(_) | Self::Token(_) | Self::Speculative(_) => BackendFailureKind::Other,
        }
    }
}

impl TokenOutput for MockToken {
    type Error = MockError;

    fn token_id(&self) -> Result<u32, Self::Error> {
        if self.0 == 999 {
            Err(MockError::Token(self.0))
        } else {
            Ok(self.0)
        }
    }
}

impl Completion for Done {
    type Error = MockError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        Ok(true)
    }

    fn wait(&self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl Completion for MockSessionCompletion {
    type Error = MockError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        self.0.resolve();
        Ok(true)
    }

    fn wait(&self) -> Result<(), Self::Error> {
        self.0.resolve();
        Ok(())
    }
}

impl BoundedCompletion for Done {
    fn wait_bounded(
        self,
        _policy: BoundedCompletionWait,
    ) -> Result<BoundedCompletionOutcome, Self::Error> {
        Ok(BoundedCompletionOutcome::Completed)
    }
}

fn fixture_prepared_model(
    request: oi_kit_inference_runtime::NormalizedLoadRequest,
) -> PreparedModel<oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget> {
    PreparedModel::new(
        conversion_retention::budget(&request),
        SessionCapabilities::new(true, true, false),
    )
}

impl BackendProvider for MockBackend {
    type Error = MockError;

    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor::new("mock", "test")
    }

    fn devices(&self) -> Result<Vec<(DeviceDescriptor, DeviceCapabilities)>, Self::Error> {
        Ok(vec![(
            DeviceDescriptor::new(
                "gpu:0",
                "mock accelerator",
                "mock-accelerator",
                Some(8 * 1024),
            ),
            DeviceCapabilities::new(true, true, true),
        )])
    }
}

impl oi_kit_inference::api::TextSessionComposition for MockBackend {
    type Model = oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget;
    type Installed = MockSession;
    type Installer = MockSession;
}

impl oi_kit_inference_core::backend::ModelSessionInstaller<MockBackend> for MockSession {
    type Model = oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget;
    type Session = Self;

    fn install_session(
        _: &MockBackend,
        model: PreparedModel<
            oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget,
        >,
    ) -> Result<Self, MockError> {
        oi_kit_inference_core::SessionAdmission::new(model.capabilities())
            .validate(SessionCapabilities::new(true, true, false))?;
        Ok(MockSession {
            effective_context: Observed::exact(1024, "mock configuration"),
            switchable: false,
            mode_settlements: Default::default(),
            iterative: false,
            retention_forecast: false,
            retention_failure: false,
            retention_claims: Default::default(),
            retention: model.into_parts().0,
            cache_positions: 0,
            authority: oi_kit_inference_core::SessionAuthority::new(),
            intervention_identity:
                oi_kit_inference_core::intervention::new_intervention_session_identity(),
            distributed: MockDistributedSession {
                descriptor: DistributedSessionDescriptor::new(
                    2,
                    0,
                    vec![
                        CollectiveGroupDescriptor::new(CollectiveGroupId::new(17), vec![0, 1], 0)
                            .unwrap(),
                    ],
                )
                .unwrap(),
            },
        })
    }
}

impl BackendSession<MockBackend> for MockSession {
    type PrefillInput = Vec<u32>;
    type DecodeInput = u32;
    type Output = u32;
    type Completion = MockSessionCompletion;

    fn speculative_capability(&self) -> SpeculativeCapability {
        SpeculativeCapability::Ready {
            draft_source: SpeculativeDraftSource::Embedded,
        }
    }

    fn draft_target_identity(&self) -> Option<&str> {
        Some(&self.intervention_identity)
    }

    fn capabilities(&self) -> SessionCapabilities {
        SessionCapabilities::new(true, true, false)
    }

    fn prefill(
        &mut self,
        _: &MockBackend,
        input: Self::PrefillInput,
    ) -> Result<Submission<Self::Output, Self::Completion>, MockError> {
        let lease = self.authority.begin_submission()?;
        Ok(Submission {
            output: {
                self.cache_positions += input.len() as u64;
                input.len() as u32
            },
            completion: MockSessionCompletion(lease),
        })
    }

    fn decode(
        &mut self,
        _: &MockBackend,
        input: Self::DecodeInput,
    ) -> Result<Submission<Self::Output, Self::Completion>, MockError> {
        let lease = self.authority.begin_submission()?;
        Ok(Submission {
            output: {
                self.cache_positions += 1;
                input + 1
            },
            completion: MockSessionCompletion(lease),
        })
    }

    fn observe_output(
        &self,
        _: &MockBackend,
        output: &Self::Output,
    ) -> Result<ObservationSet, MockError> {
        let mut observations = ObservationSet::new();
        observations
            .insert(
                "mock.output",
                ObservationValue::Unsigned(u64::from(*output)),
            )
            .unwrap();
        Ok(observations)
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct MockDistributedValue(Vec<u32>);

#[derive(Clone)]
struct MockDistributedSession {
    descriptor: DistributedSessionDescriptor,
}

impl DistributedSession for MockDistributedSession {
    type Value = MockDistributedValue;
    type Completion = Done;
    type Error = MockError;

    fn descriptor(&self) -> DistributedSessionDescriptor {
        self.descriptor.clone()
    }

    fn capabilities(&self) -> DistributedCapabilities {
        DistributedCapabilities::new(true, [CollectiveGroupId::new(17)], true, true, true)
    }

    fn all_reduce_sum(
        &self,
        scope: CollectiveScope,
        input: &Self::Value,
    ) -> Result<Submission<Self::Value, Self::Completion>, Self::Error> {
        assert_eq!(scope, CollectiveScope::Group(CollectiveGroupId::new(17)));
        Ok(Submission {
            output: MockDistributedValue(input.0.iter().map(|value| value * 2).collect()),
            completion: Done,
        })
    }

    fn all_gather(
        &self,
        scope: CollectiveScope,
        input: &Self::Value,
    ) -> Result<Submission<Self::Value, Self::Completion>, Self::Error> {
        assert_eq!(scope, CollectiveScope::World);
        let mut output = input.0.clone();
        output.extend_from_slice(&input.0);
        Ok(Submission {
            output: MockDistributedValue(output),
            completion: Done,
        })
    }

    fn all_to_all_v(
        &self,
        scope: CollectiveScope,
        input: &Self::Value,
        send_counts: &[usize],
        receive_counts: &[usize],
    ) -> Result<Submission<Self::Value, Self::Completion>, Self::Error> {
        assert_eq!(scope, CollectiveScope::World);
        assert_eq!(send_counts, [1, 1]);
        assert_eq!(receive_counts, [1, 1]);
        Ok(Submission {
            output: input.clone(),
            completion: Done,
        })
    }

    fn send(
        &self,
        scope: CollectiveScope,
        peer: usize,
        input: &Self::Value,
    ) -> Result<Submission<Self::Value, Self::Completion>, Self::Error> {
        assert_eq!(scope, CollectiveScope::World);
        assert_eq!(peer, 1);
        Ok(Submission {
            output: input.clone(),
            completion: Done,
        })
    }

    fn receive(
        &self,
        scope: CollectiveScope,
        peer: usize,
        value: &ValueDescriptor,
    ) -> Result<Submission<Self::Value, Self::Completion>, Self::Error> {
        assert_eq!(scope, CollectiveScope::World);
        assert_eq!(peer, 1);
        assert_eq!(value.dtype(), &TensorDtype::U32);
        Ok(Submission {
            output: MockDistributedValue(vec![peer as u32; value.shape().iter().product()]),
            completion: Done,
        })
    }

    fn all_gather_words(&self, local: &[u32]) -> Result<Vec<u32>, Self::Error> {
        let mut gathered = local.to_vec();
        gathered.extend_from_slice(local);
        Ok(gathered)
    }
}

impl DistributedModelSession<MockBackend> for MockSession {
    type DistributedSession = MockDistributedSession;

    fn distributed_session(&self) -> Option<&Self::DistributedSession> {
        Some(&self.distributed)
    }
}

impl oi_kit_inference_core::TextSessionLifecycle<MockBackend> for MockSession {
    fn agree_text_preparation(
        &self,
        _: &MockBackend,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        status: oi_kit_inference_core::run_preparation::TextPreparationStatus,
    ) -> Result<
        oi_kit_inference_core::run_preparation::TextPreparationOutcome,
        oi_kit_inference_core::BackendFailure,
    > {
        Ok(preparation::agreement(stage, status))
    }
    fn reset_session(
        &mut self,
        _: &MockBackend,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.authority.require_idle()?;
        self.cache_positions = 0;
        Ok(())
    }

    fn synchronize_session(
        &self,
        _: &MockBackend,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.authority.require_idle()?;
        Ok(())
    }
}

impl
    oi_kit_inference_core::backend::CausalTextSession<
        MockBackend,
        Vec<u32>,
        MockToken,
        observed_mock::State,
    > for MockSession
{
}

impl oi_kit_inference_core::backend::TextOperationDriver<MockBackend> for MockSession {
    fn effective_context_positions(&self) -> Option<u64> {
        self.effective_context.value().copied()
    }

    fn prepared_prompt_positions(&self, prompt: &Self::Prompt) -> Option<u64> {
        Some(prompt.len() as u64)
    }

    type Prompt = Vec<u32>;
    fn prepare_text_prompt(
        _: &MockBackend,
        prompt_token_ids: Vec<u32>,
    ) -> Result<
        <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
        <MockBackend as BackendProvider>::Error,
    > {
        preparation::native(oi_kit_inference_core::run_preparation::TextPreparationStage::Prompt)?;
        Ok(prompt_token_ids)
    }

    type TextGenerationState = observed_mock::State;

    fn start_text_generation(
        &self,
        _: &MockBackend,
        config: TextGenerationConfig,
    ) -> Result<
        <Self as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::TextGenerationState,
        <MockBackend as BackendProvider>::Error,
    >{
        preparation::native(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Sampling,
        )?;
        Ok(observed_mock::State {
            sampling: observed_mock::Sampling {
                temperature: config.sampling().temperature,
                seed: (config.sampling().temperature > 0.0).then_some(config.seed()),
                prediction: 0,
                physical: 0,
                iterative_first: 0,
                draft_events: config.draft_events(),
                mode: config.decoding_mode().unwrap_or_default(),
                ..Default::default()
            },
            #[cfg(feature = "tensor-capture")]
            capture: None,
        })
    }

    fn decoding_capabilities(&self) -> oi_kit_inference_core::decoding::DecodingCapabilities {
        oi_kit_inference_core::decoding::DecodingCapabilities {
            autoregressive: self.switchable || !self.iterative,
            diffusion: self.switchable || self.iterative,
            entropy_feedback: self.switchable || self.iterative,
            speculation: self.switchable,
            mode_changes: self.switchable,
            ..Default::default()
        }
    }

    fn supports_block_refinement(&self) -> bool {
        self.iterative
    }

    fn text_sampling_control_support(
        &self,
        _: &MockBackend,
    ) -> oi_kit_inference_core::execution_control::ControlSupport {
        oi_kit_inference_core::execution_control::ControlSupport::Supported
    }

    fn text_execution_control_support(
        &self,
        _: &MockBackend,
    ) -> oi_kit_inference_core::execution_control::ControlSupport {
        oi_kit_inference_core::execution_control::ControlSupport::Supported
    }

    #[cfg(feature = "tensor-capture")]
    fn intervention_discovery(
        &self,
    ) -> Result<
        oi_kit_inference_core::intervention::InterventionDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(observed_mock::intervention_discovery(
            &self.intervention_identity,
        ))
    }
    #[cfg(feature = "tensor-capture")]
    fn validate_text_interventions(
        &self,
        capture: &oi_kit_inference_core::capture::AdmittedCapturePlan,
        plan: &oi_kit_inference_core::intervention::AdmittedInterventionPlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.validate_text_capture(capture)?;
        oi_kit_inference_runtime::intervention::validate_session(
            capture,
            plan,
            &self.intervention_discovery()?,
            &observed_mock::Estimates,
        )
    }

    #[cfg(feature = "tensor-capture")]
    fn configure_text_interventions(
        &self,
        state: &mut observed_mock::State,
        capture: oi_kit_inference_core::capture::AdmittedCapturePlan,
        plan: oi_kit_inference_core::intervention::AdmittedInterventionPlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        self.validate_text_interventions(&capture, &plan)?;
        oi_kit_inference_runtime::intervention::install_session(
            &mut state.capture,
            capture,
            Some((plan, std::sync::Arc::new(observed_mock::Estimates))),
        )
    }

    #[cfg(feature = "tensor-capture")]
    fn capture_declarations(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDeclarations,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(observed_mock::discovery().declarations())
    }
    #[cfg(feature = "tensor-capture")]
    fn capture_discovery(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(observed_mock::content_discovery())
    }
    #[cfg(feature = "tensor-capture")]
    fn validate_text_capture(
        &self,
        plan: &oi_kit_inference_core::capture::AdmittedCapturePlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        observed_mock::validate(plan)
    }
    #[cfg(feature = "tensor-capture")]
    fn configure_text_capture(
        &self,
        state: &mut observed_mock::State,
        plan: oi_kit_inference_core::capture::AdmittedCapturePlan,
    ) -> Result<(), oi_kit_inference_core::capture::CaptureError> {
        preparation::native(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Instrumentation,
        )
        .map_err(|error| {
            oi_kit_inference_core::capture::CaptureError::Invalid(error.to_string())
        })?;
        observed_mock::validate(&plan)?;
        oi_kit_inference_runtime::intervention::install_session(&mut state.capture, plan, None)
    }
    #[cfg(feature = "tensor-capture")]
    fn take_text_capture(
        state: &mut observed_mock::State,
    ) -> Option<oi_kit_inference_core::capture::CapturedStep> {
        state
            .capture
            .as_mut()
            .and_then(oi_kit_inference_runtime::capture::CaptureSession::take_step)
    }

    fn text_operation_kind(
        runtime: &ModelRuntime<MockBackend, MockSession>,
        _: &oi_kit_inference_core::PendingTextInput<Vec<u32>, MockToken>,
        state: &<Self as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::TextGenerationState,
    ) -> oi_kit_inference_core::TextOperationKind {
        if runtime.session().switchable {
            return decoding_modes::operation_kind(state);
        }
        use oi_kit_inference_core::{
            refinement::{GenerationPhase, PredictionScoreKind},
            TextOperationKind,
        };
        if !runtime.session().iterative {
            return TextOperationKind::Decision(PredictionScoreKind::CausalConditional);
        }
        match state.sampling.physical % 5 {
            0 => TextOperationKind::Progress(GenerationPhase::Context),
            1 | 2 => TextOperationKind::Progress(GenerationPhase::Refinement),
            _ => TextOperationKind::Decision(PredictionScoreKind::RefinementPosition),
        }
    }

    fn submit_specialized_text_operation(
        runtime: &mut ModelRuntime<MockBackend, MockSession>,
        input: oi_kit_inference_core::PendingTextInput<
            <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
            <MockBackend as TextGenerationBackend>::Token,
        >,
        decision: Option<&oi_kit_inference_core::TokenSamplingDecision<'_>>,
        state: &mut <Self as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::TextGenerationState,
        _remaining_tokens: Option<usize>,
    ) -> Result<
        Submission<
            oi_kit_inference_core::TextOperationOutput<
                <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
                <MockBackend as TextGenerationBackend>::Token,
            >,
            <MockBackend as TextGenerationBackend>::TextCompletion,
        >,
        oi_kit_inference_core::TextOperationError<<MockBackend as oi_kit_inference_core::BackendProvider>::Error>,
    >{
        if runtime.session().switchable {
            return decoding_modes::submit(runtime, input, decision, state);
        }
        if runtime.session().iterative {
            return iterative::submit(runtime, input, decision, state);
        }
        let decision =
            decision.ok_or(oi_kit_inference_core::TextOperationPolicyError::MissingDecision)?;
        let filter = decision.filter();
        if matches!(&input, oi_kit_inference_core::PendingTextInput::Continue) {
            return Err(
                oi_kit_inference_core::TextOperationPolicyError::UnsupportedContinuation.into(),
            );
        }
        let submission =
            || -> Result<Submission<<MockBackend as TextGenerationBackend>::Token, <MockBackend as TextGenerationBackend>::TextCompletion>, <MockBackend as oi_kit_inference_core::BackendProvider>::Error> {
                match input {
                    oi_kit_inference_core::PendingTextInput::Prefill(prompt) => {
                        preparation::forward();
                        let sequence = prompt.len();
                        let submission = runtime.prefill(prompt)?;
                        let output = state.observe(
                            oi_kit_inference_core::capture::CapturePhase::Prefill,
                            sequence,
                            submission.output,
                        )?;
                        Ok(Submission {
                            output: MockToken(if submission.output == 999 {
                                999
                            } else {
                                apply_filter(output, filter)
                            }),
                            completion: submission.completion,
                        })
                    }
                    oi_kit_inference_core::PendingTextInput::Decode(token) => {
                        preparation::forward();
                        let submission = runtime.decode(token.0)?;
                        let output = state.observe(
                            oi_kit_inference_core::capture::CapturePhase::Decode,
                            1,
                            submission.output,
                        )?;
                        Ok(Submission {
                            output: MockToken(apply_filter(output, filter)),
                            completion: submission.completion,
                        })
                    }
                    oi_kit_inference_core::PendingTextInput::Continue => {
                        unreachable!("continuation is rejected before causal submission")
                    }
                }
            };
        let submission =
            submission().map_err(oi_kit_inference_core::TextOperationError::Backend)?;
        Ok(Submission {
            output: oi_kit_inference_core::TextOperationOutput::Token(submission.output),
            completion: submission.completion,
        })
    }

    fn settle_decoding_mode(
        runtime: &mut ModelRuntime<MockBackend, MockSession>,
        input: &mut Option<oi_kit_inference_core::PendingTextInput<Vec<u32>, MockToken>>,
        state: &mut observed_mock::State,
        _: oi_kit_inference_core::decoding::DecodingMode,
        requested: oi_kit_inference_core::decoding::DecodingMode,
    ) -> Result<bool, oi_kit_inference_core::TextOperationError<MockError>> {
        decoding_modes::settle(runtime, input, state, requested)
    }
}

impl oi_kit_inference_core::AutomaticPromptCacheSession<MockBackend> for MockSession {}

impl TextGenerationBackend for MockBackend {
    type InputTensor = u32;

    type Token = MockToken;

    type TextCompletion = MockSessionCompletion;
}

#[test]
fn lifecycle_rejects_unsettled_authority_without_resetting_it() {
    let mut runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let pending = runtime.prefill(vec![1, 2]).unwrap();
    assert_eq!(
        runtime.synchronize().unwrap_err().kind(),
        oi_kit_inference_core::BackendFailureKind::Busy
    );
    assert_eq!(
        runtime.reset().unwrap_err().kind(),
        oi_kit_inference_core::BackendFailureKind::Busy
    );
    assert!(runtime.session().authority.require_idle().is_err());
    pending.completion.wait().unwrap();
    runtime.synchronize().unwrap();
    runtime.reset().unwrap();
}

impl MultimodalPreparationSession<MockBackend> for MockSession {
    fn prepare_multimodal_input<E>(
        &self,
        request: &oi_kit_inference_core::TokenizedMultimodalRequest,
        encode_backend_text: &mut dyn FnMut(&str) -> Result<Vec<u32>, E>,
    ) -> Result<
        <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
        MultimodalPreparationFailure<MockError, E>,
    >
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        let mut prompt = Vec::new();
        for segment in request.segments() {
            match segment {
                oi_kit_inference_core::TokenizedMultimodalSegment::TokenIds(ids) => {
                    prompt.extend_from_slice(ids);
                }
                oi_kit_inference_core::TokenizedMultimodalSegment::Media(_) => prompt.push(2_001),
            }
        }
        prompt.extend(encode_backend_text("hello").map_err(MultimodalPreparationFailure::Text)?);
        Ok(prompt)
    }
}

impl ModelCapabilitySession<MockBackend> for MockSession {
    fn prepared_input_token_ids(
        _: &ModelRuntime<MockBackend, Self>,
        input: &<MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
    ) -> Result<Vec<u32>, oi_kit_inference_core::BackendFailure> {
        Ok(input.clone())
    }
    fn trim_parameter_conversions(
        runtime: &mut ModelRuntime<MockBackend, Self>,
    ) -> Result<
        Vec<oi_kit_inference_core::residency::ParameterConversionRetentionTrimReport>,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        use oi_kit_inference_core::residency::ParameterConversionTrimError;
        runtime
            .session()
            .authority
            .require_idle()
            .map_err(|_| ParameterConversionTrimError::NotQuiescent)?;
        if runtime.session().retention_failure {
            return Err(
                oi_kit_inference_core::BackendFailure::from_error(MockError::Token(999)).into(),
            );
        }
        let mut claims = runtime.session().retention_claims.lock().unwrap();
        runtime
            .session()
            .retention
            .release_claims(&mut claims)
            .map(|report| vec![report])
            .map_err(|error| oi_kit_inference_core::BackendFailure::from_error(error).into())
    }

    fn parameter_conversion_retention(
        runtime: &ModelRuntime<MockBackend, Self>,
    ) -> Result<
        Observed<Vec<oi_kit_inference_core::residency::ParameterConversionRetentionReport>>,
        oi_kit_inference_core::BackendFailure,
    > {
        if runtime.session().retention_failure {
            return Err(oi_kit_inference_core::BackendFailure::from_error(
                MockError::Token(999),
            ));
        }
        Ok(Observed::exact(
            vec![runtime.session().retention.report()],
            "mock execution ledger",
        ))
    }

    fn model_capabilities(
        runtime: &ModelRuntime<MockBackend, Self>,
    ) -> Result<ModelCapabilities, CapabilityError> {
        Ok(ModelCapabilities {
            effective_model_type: "mistral".into(),
            native_max_context: Observed::exact(1024, "mock configuration"),
            effective_max_context: runtime.session().effective_context.clone(),
            state_strategy: CacheStateStrategy::FullKv,
            modalities: InputModalities {
                image: true,
                ..InputModalities::TEXT
            },
            estimation: EstimationCompleteness::Complete,
        })
    }

    fn count_prepared_input(
        _: &ModelRuntime<MockBackend, Self>,
        input: &<MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
    ) -> Result<InputTokenCount, CapabilityError> {
        let media = input.iter().filter(|id| **id == 2_001).count() as u64;
        Ok(InputTokenCount::prepared(
            input.len() as u64 - media,
            media,
            input.len() as u64,
            0,
            oi_kit_inference_core::ObservationKind::Exact,
        ))
    }

    fn estimate_runtime_state(
        _: &ModelRuntime<MockBackend, Self>,
        input: InputTokenCount,
        max_output_tokens: u64,
        batch_size: u64,
    ) -> Result<RuntimeStateEstimate, CapabilityError> {
        oi_kit_inference_core::estimate_runtime_state(
            &StateMemoryLayout::new(
                oi_kit_inference_core::LayerSchedule::new(
                    1,
                    vec![oi_kit_inference_core::cache::LayerCachePolicy::key_only(
                        oi_kit_inference_core::AttentionPolicy::Full,
                        1,
                        2,
                    )
                    .unwrap()],
                )
                .unwrap(),
                vec![0],
                1,
                1,
                EstimationCompleteness::Complete,
            )
            .unwrap(),
            input,
            max_output_tokens,
            batch_size,
            NonZeroU8::new(4).unwrap(),
        )
    }

    fn static_memory(
        runtime: &ModelRuntime<MockBackend, Self>,
    ) -> Result<StaticMemoryReport, CapabilityError> {
        let unavailable = || Observed::unavailable("mock counter is unavailable");
        Ok(StaticMemoryReport {
            parameter_conversion_retention: Observed::exact(
                vec![runtime.session().retention.report()],
                "mock execution ledger",
            ),
            logical_parameter_bytes: Observed::exact(128, "mock model"),
            current_host_resident_bytes: unavailable(),
            current_device_resident_bytes: unavailable(),
            current_device_parameter_conversion_bytes: unavailable(),
            planned_disk_backed_bytes: unavailable(),
            backend_active_allocation_bytes: unavailable(),
            backend_allocator_cache_bytes: unavailable(),
            backend_pinned_host_bytes: oi_kit_inference_core::Observed::unavailable(
                "no pinned host counter",
            ),
            backend_device_allocated_bytes: oi_kit_inference_core::Observed::unavailable(
                "device total was not measured",
            ),
            physical_semantics: PhysicalMemorySemantics::Unknown,
            currently_cached_shards: unavailable(),
        })
    }
}

struct RetainFixturePlan(oi_kit_inference_core::PreparationAdmission);

impl
    oi_kit_inference_core::ModelSourcePreparation<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for RetainFixturePlan
{
    type Prepared = oi_kit_inference_core::ModelPreparationPlan<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >;
    type Error = std::convert::Infallible;

    fn admission(&self) -> oi_kit_inference_core::PreparationAdmission {
        self.0
    }

    fn prepare(self, plan: Self::Prepared) -> Result<Self::Prepared, Self::Error> {
        Ok(plan)
    }
}

impl oi_kit_inference_core::backend::DirectLoadFacts for FixtureLoadSelection {
    type Request = ();
    type Mechanisms = ();
    fn rank(_: &()) -> Option<oi_kit_inference_core::ParallelRankTopology> {
        None
    }
    fn from_request((): (), (): ()) -> Self {
        Self
    }
}

impl oi_kit_inference_core::backend::AdmissionFacts for FixtureTargetFacts {
    type Inputs = ();
    fn from_inputs((): ()) -> Self {
        Self
    }
}

impl oi_kit_inference_core::backend::AdmissionFacts for FixtureDraftAdmission {
    type Inputs = ();
    fn from_inputs((): ()) -> Self {
        Self
    }
}

impl oi_kit_inference_core::backend::AdmissionFacts for MockBackend {
    type Inputs = ();
    fn from_inputs((): ()) -> Self {
        Self
    }
}

struct FixtureLoadSelection;

impl
    oi_kit_inference_core::ModelLoadAdmission<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for FixtureLoadSelection
{
    type Error = std::convert::Infallible;
    type SourcePreparation = RetainFixturePlan;

    fn select(
        self,
        inspection: &oi_kit_inference_core::ArtifactInspection<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
    ) -> Result<Self::SourcePreparation, Self::Error> {
        let request = oi_kit_inference_core::PreparationAdmissionRequest::new(
            oi_kit_inference_core::LoadingProtocol::Model,
            inspection.format(),
            oi_kit_inference_core::PreparationPolicy::default(),
            oi_kit_inference_core::ArchitecturePreparationCapabilities::new(
                false,
                true,
                false,
                false,
                false,
                oi_kit_inference_core::InputModalities::TEXT,
            ),
        );
        Ok(RetainFixturePlan(
            oi_kit_inference_core::admit_preparation(
                request,
                oi_kit_inference_core::PreparationMechanismCapabilities::new(true, true)
                    .with_residency(oi_kit_inference_core::ResidencyRequest::FullyResident, true)
                    .with_input_modalities(oi_kit_inference_core::InputModalities::TEXT)
                    .with_session(SessionCapabilities::new(true, true, false)),
            )
            .expect("mock preparation facts are coherent"),
        ))
    }
}

impl ModelLoadingBackend for MockBackend {
    type LoadPlacement = ();
    type Binding = oi_kit_inference_runtime::NormalizedLoadRequest;
    type LoadMechanisms = ();
    fn load_mechanisms(&self) {}
    fn bind_load_placement(
        &self,
        _: Option<oi_kit_inference_core::ParallelRankTopology>,
        _: Option<()>,
    ) -> Result<Self::Binding, Self::Error> {
        Ok(Default::default())
    }
}

impl oi_kit_inference_core::BindModelSources<MockBackend>
    for oi_kit_inference_core::ModelPreparationPlan<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >
{
    type Model = oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget;

    fn construct_model(
        self,
        _: &MockBackend,
        request: oi_kit_inference_runtime::NormalizedLoadRequest,
    ) -> Result<
        PreparedModel<
            oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget,
        >,
        oi_kit_inference_core::BackendFailure,
    > {
        assert_eq!(self.inspection().configuration().family(), "llama");
        Ok(fixture_prepared_model(request))
    }
}

use oi_kit_inference_core::BackendHardware as _;

impl oi_kit_inference_core::BackendHardware for MockBackend {
    fn backend_id(&self) -> BackendId {
        BackendId::new("mock").unwrap()
    }

    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        Ok(HardwareProfile {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            operating_system: "portable-test".into(),
            architecture: "mock".into(),
            logical_cpu_count: Observed::exact(4, "conformance fixture"),
            physical_memory_bytes: Observed::exact(64 * 1024, "conformance fixture"),
            available_memory_bytes: Observed::exact(64 * 1024, "conformance fixture"),
            physical_memory_semantics: HardwareMemorySemantics::SeparateTiers,
            backends: vec![HardwareBackendProfile {
                backend: self.backend_id(),
                available: true,
                detail: None,
                devices: vec![HardwareDeviceProfile {
                    id: "gpu:0".into(),
                    kind: oi_kit_inference_core::HardwareDeviceKind::Gpu,
                    family: "mock-accelerator".into(),
                    index: 0,
                    total_memory_bytes: Observed::exact(8 * 1024, "conformance fixture"),
                    available_memory_bytes: Observed::exact(8 * 1024, "conformance fixture"),
                }],
            }],
        })
    }
}

impl
    AutomaticPlanningBackend<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for MockBackend
{
    type Inspection = oi_kit_inference_core::ArtifactInspection<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >;
    type ModelFacts<'a> = Self;

    fn planning_inputs(&self, _: Option<&ExecutionPlan>) -> Result<(), AutomaticPlanningError> {
        Ok(())
    }
}

impl
    oi_kit_inference_core::AutomaticModelPlanning<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for MockBackend
{
    type Artifact = <Self as AutomaticPlanningBackend<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >>::Inspection;

    fn inspect(
        self,
        model_path: &Path,
    ) -> Result<(ModelResourceProfile, Self::Artifact), AutomaticPlanningError> {
        assert!(model_path.join("model.safetensors").is_file());
        let inspection =
            oi_kit_inference_architectures::configuration::inspect_artifact(model_path)
                .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;
        let mut profile =
            ModelResourceProfile::unmeasured(model_path.into(), ArtifactFormat::SafeTensors);
        profile.model_family = Some(ModelKind::Llama.canonical_name().into());
        profile.architecture = Some("mistral".into());
        profile.tensor_count = Some(1);
        profile.checkpoint_shards = Some(1);
        profile.embedded_draft_layers = Observed::exact(0, "normalized architecture fixture");
        profile.stored_tensor_bytes = Observed::exact(4, "conformance fixture");
        profile.largest_stored_tensor_bytes = Observed::exact(4, "conformance fixture");
        profile.materialized_parameter_bytes = Observed::exact(16 * 1024, "conformance fixture");
        Ok((profile, inspection))
    }

    fn admit(
        self,
        _: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError> {
        assert_eq!(plan.device().backend(), &MockBackend.backend_id());
        let supported = plan.expert_cache().is_none();
        Ok(CandidateAdmission {
            supported,
            rejection: (!supported).then(|| "mock model has no routed experts".into()),
        })
    }

    fn bounded_requirement(
        self,
        _: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
        assert!(matches!(
            plan.residency(),
            ResidencyPlan::LayerwiseHost { .. } | ResidencyPlan::DenseDiskStream { .. }
        ));
        Ok(BoundedResidencyRequirement {
            static_bytes: 1024,
            window_bytes: 2048,
            required_bytes: 3072,
            depth: 1,
        })
    }
}

thread_local! {
    static FACTORY_PHASES: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct FixtureTargetFacts;

impl
    oi_kit_inference_core::ExecutionPlanTargetAdmission<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for FixtureTargetFacts
{
    type Preparation = RetainFixturePlan;

    fn select(
        self,
        inspection: &oi_kit_inference_core::ArtifactInspection<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
        _: &ExecutionPlan,
    ) -> Result<ExecutionPlanTargetSelection<Self::Preparation>, AutomaticPlanningError> {
        FACTORY_PHASES.with_borrow_mut(|phases| phases.push("select target"));
        let selection =
            oi_kit_inference_core::ModelLoadAdmission::select(FixtureLoadSelection, inspection)
                .unwrap();
        let mut report = oi_kit_inference_core::ModelInspectionReport::unverified(
            inspection.path(),
            inspection.format(),
        );
        report.record_artifact_inspection(inspection);
        report.requested_load = oi_kit_inference_core::InspectionReadiness::Ready;
        Ok(ExecutionPlanTargetSelection::new(
            oi_kit_inference_core::PreparationPolicy::default(),
            selection,
            SessionCapabilities::new(true, true, false),
            report,
        ))
    }
}

struct FixtureDraftAdmission;

impl
    oi_kit_inference_core::ExecutionPlanDraftAdmission<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        MockBackend,
    > for FixtureDraftAdmission
{
    type TargetPreparation = RetainFixturePlan;
    type Inspection = oi_kit_inference_architectures::ExternalDraftPreparation;
    type Selection = Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>;

    fn select(
        self,
        plan: &ExecutionPlan,
        _: &SelectedExecutionPlanTarget<
            MockBackend,
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Self::TargetPreparation,
        >,
        artifact: Option<
            ExternalDraftArtifact<oi_kit_inference_architectures::ExternalDraftPreparation>,
        >,
    ) -> Result<Option<ExternalDraftArtifact<Self::Selection>>, AutomaticPlanningError> {
        FACTORY_PHASES.with_borrow_mut(|phases| phases.push("select draft"));
        Ok(artifact.map(|artifact| ExternalDraftArtifact {
            preparation: plan.parameter_conversion_retention(),
            tokenizer_compatibility: artifact.tokenizer_compatibility,
        }))
    }
}

impl
    ExecutionPlanBackendFactory<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    > for MockBackend
{
    type Backend = Self;
    type Drafter = MockDrafter;

    type TargetFacts = FixtureTargetFacts;
    type SourcePreparation = RetainFixturePlan;
    type TargetOptions = Option<oi_kit_inference_runtime::ParallelLoadRequest>;
    type TargetBinding = (ExecutionPlan, Self::TargetOptions);

    fn target_inputs(
        &self,
        plan: &ExecutionPlan,
        parallel: Self::TargetOptions,
    ) -> Result<((), Self::TargetBinding), AutomaticPlanningError> {
        Ok(((), (plan.clone(), parallel)))
    }

    fn bind_target_placement(
        &self,
        (plan, parallel): Self::TargetBinding,
    ) -> Result<<Self as ModelLoadingBackend>::Binding, AutomaticPlanningError> {
        oi_kit_inference_runtime::NormalizedLoadRequest::from_execution_plan(
            &plan,
            oi_kit_inference_runtime::ResidencyDiagnostics::default(),
            parallel,
        )
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))
    }

    fn realize_target(
        &self,
        _: &DevicePlan,
        _: &<Self::Backend as ModelLoadingBackend>::Binding,
    ) -> Result<Self::Backend, AutomaticPlanningError> {
        FACTORY_PHASES.with_borrow_mut(|phases| phases.push("realize target"));
        Ok(MockBackend)
    }

    type DraftFacts = FixtureDraftAdmission;
    type DraftBinding = ();

    fn draft_inputs(&self, _: &ExecutionPlan) -> Result<(), AutomaticPlanningError> {
        Ok(())
    }

    fn begin_external_draft(
        &self,
        _: oi_kit_inference_core::ExternalDraftBinding<'_, Self::Backend>,
    ) -> Result<Self::DraftBinding, AutomaticPlanningError> {
        FACTORY_PHASES.with_borrow_mut(|phases| phases.push("realize draft"));
        Ok(())
    }
}

impl
    oi_kit_inference_core::ExternalDraftConstruction<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        MockBackend,
        (),
    > for FixtureDraftAdmission
{
    type Drafter = MockDrafter;

    fn construct_external_draft(
        artifact: ExternalDraftArtifact<Self::Selection>,
        (): (),
        _target_identity: &str,
    ) -> Result<Self::Drafter, AutomaticPlanningError> {
        Ok(MockDrafter {
            retention: Some(conversion_retention::budget(
                &oi_kit_inference_runtime::NormalizedLoadRequest::default()
                    .with_parameter_conversion_retention(artifact.preparation),
            )),
        })
    }
}

#[derive(Default)]
struct MockDrafter {
    retention:
        Option<oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget>,
}

struct MockSpeculativeExecutor {
    target_retention: oi_kit_inference_core::residency::conversion_claim::ConversionRetentionBudget,
    target_claims: std::sync::Arc<
        std::sync::Mutex<
            Vec<oi_kit_inference_core::residency::conversion_claim::ConversionRetentionClaim>,
        >,
    >,
    retention: oi_kit_inference_core::residency::ExecutionConversionRetentionReport,
    embedded: bool,
    shared_backbone: bool,
    reject_second: bool,
    #[cfg(feature = "tensor-capture")]
    activations: Option<observed_mock::InternalCapture>,
}
const CONTROL_REJECTION_PROMPT_TOKEN: u32 = u32::MAX - 32;

impl SpeculativeExecutor for MockSpeculativeExecutor {
    fn verification_policy(
        &self,
    ) -> oi_kit_inference_core::speculative::SpeculativeVerificationPolicy {
        use oi_kit_inference_core::speculative::SpeculativeVerificationPolicy;
        if self.shared_backbone {
            SpeculativeVerificationPolicy::TargetMatching
        } else {
            SpeculativeVerificationPolicy::LikelihoodRatio
        }
    }

    fn logits_snapshot_estimate(
        &self,
        _: &Self::Logits,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        Some(oi_kit_inference_core::execution_control::SnapshotEstimate {
            retained_bytes: 4,
            copy_bytes: 4,
        })
    }
    fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        use oi_kit_inference_core::residency::*;
        let trim = |reports: &Observed<Vec<ParameterConversionRetentionReport>>| {
            reports
                .value()
                .into_iter()
                .flatten()
                .map(|report| {
                    let mut remaining = report.usage.value().unwrap().clone();
                    let released_claims = remaining.retained_claims;
                    let released_payload_bytes = remaining.retained_payload_bytes;
                    remaining.retained_claims = 0;
                    remaining.retained_payload_bytes = 0;
                    ParameterConversionRetentionTrimReport {
                        group: report.group.clone(),
                        released_claims,
                        released_payload_bytes,
                        remaining,
                        reclaimed_backing_bytes: Observed::unavailable(
                            "mock has no native backing observation",
                        ),
                    }
                })
                .collect()
        };
        let target = self
            .target_retention
            .release_claims(&mut self.target_claims.lock().unwrap())
            .map_err(oi_kit_inference_core::BackendFailure::from_error)?;
        self.retention.target = Observed::exact(
            vec![self.target_retention.report()],
            "mock execution ledger",
        );
        Ok(ExecutionConversionRetentionTrimReport {
            target: vec![target],
            external_drafter: self.retention.external_drafter.as_ref().map(trim),
        })
    }

    fn parameter_conversion_retention(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::residency::ExecutionConversionRetentionReport>,
        oi_kit_inference_core::BackendFailure,
    > {
        Ok(Some(self.retention.clone()))
    }

    fn coordinate_speculative_step<'a>(
        &mut self,
        states: Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        _: (),
    ) -> Result<
        Vec<oi_kit_inference_core::SpeculativeScheduleState>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'a,
    {
        Ok(preparation::coordinate(states))
    }
    fn agree_text_preparation<'a>(
        &mut self,
        stage: oi_kit_inference_core::run_preparation::TextPreparationStage,
        status: oi_kit_inference_core::run_preparation::TextPreparationStatus,
        _: (),
    ) -> Result<
        oi_kit_inference_core::run_preparation::TextPreparationOutcome,
        oi_kit_inference_core::BackendFailure,
    >
    where
        Self: 'a,
    {
        Ok(preparation::agreement(stage, status))
    }

    #[cfg(feature = "tensor-capture")]
    fn configure_activation_capture<'a>(
        &mut self,
        plan: oi_kit_inference_core::speculative::AdmittedSpeculativeActivations,
        request: oi_kit_inference_core::SpeculativeRequestId,
        _: (),
    ) -> Result<(), oi_kit_inference_core::speculative::SpeculativeControlError>
    where
        Self: 'a,
    {
        preparation::native(
            oi_kit_inference_core::run_preparation::TextPreparationStage::Instrumentation,
        )
        .map_err(oi_kit_inference_core::speculative::SpeculativeControlError::backend)?;
        assert!(self.activations.is_none());
        self.activations = observed_mock::InternalCapture::new(&plan, request)?;
        Ok(())
    }
    #[cfg(feature = "tensor-capture")]
    fn requires_activation_origin(&self) -> bool {
        self.activations.is_some()
    }
    #[cfg(feature = "tensor-capture")]
    fn set_activation_origin(
        &mut self,
        origin: Option<oi_kit_inference_core::speculative::SpeculativeActivationOrigin>,
    ) {
        if let Some(observer) = &mut self.activations {
            observer.origin(origin);
        }
    }
    #[cfg(feature = "tensor-capture")]
    fn take_activation_capture(
        &mut self,
    ) -> Option<oi_kit_inference_core::speculative::SpeculativeActivationCapture> {
        self.activations.as_mut().and_then(|o| o.take())
    }
    #[cfg(feature = "tensor-capture")]
    fn take_activation_error(
        &mut self,
    ) -> Option<oi_kit_inference_core::speculative::SpeculativeControlError> {
        self.activations.as_mut().and_then(|o| o.error())
    }
    fn continuation_memory_observation(
        &self,
        cache: &usize,
        _: &(),
        additional: u64,
    ) -> Result<
        Option<oi_kit_inference_core::speculative::SpeculativeContinuationObservation>,
        oi_kit_inference_core::BackendFailure,
    > {
        let profile = forecast::fixture_profile();
        let state = oi_kit_inference_core::speculative::SpeculativeModelMemoryObservation {
            parameter_conversions: None,
            current_positions: *cache as u64,
            current_state_bytes: Some(65536),
            peak_state_bytes: additional
                .checked_mul(1024)
                .and_then(|n| n.checked_add(65536)),
            parameters: profile.parameters,
            available: profile.available,
            allocator_cache_limit: profile.allocator_cache_limit,
        };
        Ok(Some(
            oi_kit_inference_core::speculative::SpeculativeContinuationObservation {
                target: state.clone(),
                draft: (!self.embedded).then_some(state),
                embedded: self.embedded.then(|| {
                    oi_kit_inference_core::speculative::EmbeddedContinuationObservation {
                        prediction:
                            oi_kit_inference_core::speculative::SpeculativePredictionMemoryObservation {
                                layer_positions: vec![(*cache as u64).saturating_sub(1)],
                                current_state_bytes: Some(32768),
                                peak_state_bytes: additional
                                    .checked_mul(512)
                                    .and_then(|n| n.checked_add(32768)),
                            },
                        retained_feature_bytes: Some(128),
                    }
                }),
                parameter_conversions: Some(vec![]),
                seed_bytes: Some(32),
            },
        ))
    }
    fn control_snapshot_estimate(
        &self,
        _: &usize,
        _: &(),
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        Some(oi_kit_inference_core::execution_control::SnapshotEstimate {
            retained_bytes: 8,
            copy_bytes: 8,
        })
    }
    fn control_snapshot<'a>(
        &self,
        cache: &usize,
        _: &(),
        _: (),
    ) -> Result<Option<(usize, ())>, oi_kit_inference_core::speculative::SpeculativeControlError>
    where
        Self: 'a,
    {
        Ok(Some((*cache, ())))
    }
    fn restore_control_snapshot<'a>(
        &mut self,
        cache: &mut usize,
        saved: &usize,
        _: &(),
        _: (),
    ) -> Result<Option<()>, oi_kit_inference_core::speculative::SpeculativeControlError>
    where
        Self: 'a,
    {
        *cache = *saved;
        Ok(Some(()))
    }

    type Input = Vec<u32>;
    type Cache = usize;
    type TargetState = ();
    type DraftState = ();
    type CacheCheckpoint = usize;
    type Verification = Vec<u32>;
    type Logits = u32;
    type Context<'a>
        = ()
    where
        Self: 'a;
    type Completion = Done;
    type Telemetry = ();
    type Error = MockError;

    fn max_proposals(&self) -> usize {
        if self.reject_second || self.shared_backbone {
            3
        } else {
            1
        }
    }

    fn prefill<'a>(
        &mut self,
        input: Self::Input,
        cache: &mut Self::Cache,
        _: Self::Context<'a>,
    ) -> Result<SpeculativePrefill<Self::TargetState, Self::Logits>, Self::Error>
    where
        Self: 'a,
    {
        preparation::forward();
        preparation::action("prefill");
        *cache = input.len();
        #[cfg(feature = "tensor-capture")]
        let scale = self
            .activations
            .as_mut()
            .map(|o| {
                o.run(
                    oi_kit_inference_core::speculative::SpeculativeActivationPhase::TargetPrefill,
                    input.len(),
                )
            })
            .transpose()?
            .unwrap_or(1.0);
        #[cfg(not(feature = "tensor-capture"))]
        let scale = 1.0;
        Ok(SpeculativePrefill::new(
            (7.0 * scale) as u32,
            (),
            input.len(),
        ))
    }

    fn begin_proposal<'a>(
        &mut self,
        _: &Self::TargetState,
        _: u32,
        _: usize,
        _: Self::Context<'a>,
    ) -> Result<Self::DraftState, Self::Error>
    where
        Self: 'a,
    {
        preparation::action("begin_proposal");
        Ok(())
    }

    fn proposal_step<'a>(
        &mut self,
        _: &mut Self::DraftState,
        _: u32,
        _: Self::Context<'a>,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeProposalStep<Self::Logits>,
        Self::Error,
    >
    where
        Self: 'a,
    {
        preparation::action("proposal_step");
        #[cfg(feature = "tensor-capture")]
        let scale = self
            .activations
            .as_mut()
            .map(|o| {
                o.run(
                    oi_kit_inference_core::speculative::SpeculativeActivationPhase::Proposal {
                        depth: 0,
                    },
                    1,
                )
            })
            .transpose()?
            .unwrap_or(1.0);
        #[cfg(not(feature = "tensor-capture"))]
        let scale = 1.0;
        use oi_kit_inference_core::speculative::SpeculativeProposalStep;
        let token = (11.0 * scale) as u32;
        Ok(if self.shared_backbone {
            SpeculativeProposalStep::TargetMatchingToken(token)
        } else {
            SpeculativeProposalStep::CausalLogits(token)
        })
    }

    fn checkpoint(&self, cache: &Self::Cache) -> Result<Self::CacheCheckpoint, Self::Error> {
        Ok(*cache)
    }

    fn restore_checkpoint<'a>(
        &mut self,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        _: Self::Context<'a>,
    ) -> Result<(), Self::Error>
    where
        Self: 'a,
    {
        preparation::action("restore");
        *cache = *checkpoint;
        Ok(())
    }

    fn submit_verification<'a>(
        &mut self,
        input_tokens: &[u32],
        cache: &mut Self::Cache,
        _: Self::Context<'a>,
    ) -> Result<Submission<Self::Verification, Self::Completion>, Self::Error>
    where
        Self: 'a,
    {
        preparation::action("verification");
        *cache += input_tokens.len();
        #[cfg(feature = "tensor-capture")]
        let scale = self
            .activations
            .as_mut()
            .map(|o| {
                o.run(
                    oi_kit_inference_core::speculative::SpeculativeActivationPhase::Verification,
                    input_tokens.len(),
                )
            })
            .transpose()?
            .unwrap_or(1.0);
        #[cfg(not(feature = "tensor-capture"))]
        let scale = 1.0;
        Ok(Submission {
            output: if self.shared_backbone {
                input_tokens
                    .iter()
                    .map(|&last| if last == 12 { 17 } else { 11 })
                    .collect()
            } else if self.reject_second {
                vec![11, 12, 17, 17]
            } else {
                vec![11, 17]
            }
            .into_iter()
            .map(|v| (v as f32 * scale) as u32)
            .collect(),
            completion: Done,
        })
    }

    fn verification_logits<'a>(
        &self,
        output: &Self::Verification,
        index: usize,
        _: Self::Context<'a>,
    ) -> Result<Self::Logits, Self::Error>
    where
        Self: 'a,
    {
        Ok(output[index])
    }

    fn commit_verification<'a>(
        &mut self,
        _: Self::Verification,
        _: Self::DraftState,
        cache: &mut Self::Cache,
        checkpoint: &Self::CacheCheckpoint,
        verified_inputs: usize,
        _: Self::Context<'a>,
    ) -> Result<SpeculativeCommit<Self::TargetState>, Self::Error>
    where
        Self: 'a,
    {
        preparation::action("commit");
        *cache = *checkpoint + verified_inputs;
        Ok(SpeculativeCommit::new((), 0))
    }
}

#[derive(Clone)]
struct MockSpeculativeSampling {
    forced: Option<(u32, usize)>,
}

impl SpeculativeSampling for MockSpeculativeSampling {
    fn control_requires_positive_temperature(&self) -> Option<bool> {
        Some(false)
    }
    fn control_seed<'a>(
        _: u64,
        _: (),
    ) -> Result<(), oi_kit_inference_core::speculative::SpeculativeControlError>
    where
        Self: 'a,
    {
        Ok(())
    }
    fn control_force_next(
        &mut self,
        token: u32,
        vocabulary: usize,
        position: usize,
    ) -> Result<(), oi_kit_inference_core::speculative::SpeculativeControlError> {
        if token as usize >= vocabulary || self.forced.is_some() {
            return Err(
                oi_kit_inference_core::speculative::SpeculativeControlError::Invalid(
                    "invalid or already pending token",
                ),
            );
        }
        self.forced = Some((token, position));
        Ok(())
    }
    fn allows_target_matching_token(
        &self,
        history: &[u32],
        token: u32,
    ) -> Result<bool, Self::Error> {
        Ok(self
            .forced
            .is_none_or(|(forced, position)| position != history.len() || token == forced))
    }
    fn prefix_is_complete(&self, history: &[u32]) -> Result<bool, Self::Error> {
        if let Some((forced, position)) = self.forced {
            if let Some(&actual) = history.get(position) {
                if actual != forced {
                    return Err(MockError::Token(actual));
                }
            }
        }
        Ok(false)
    }
    fn control_clear_forced(&mut self) -> bool {
        self.forced.take().is_some()
    }
    fn control_pending_forced(&self) -> Option<u32> {
        self.forced.map(|p| p.0)
    }
    fn control_snapshot_bytes(&self, _: Option<&()>, _: Option<&()>) -> Option<u64> {
        Some(0)
    }
    fn continuation_storage_bytes(&self, _: Option<&()>, _: Option<&()>, _: u64) -> Option<u64> {
        Some(0)
    }

    type Logits = u32;
    type Distribution = u32;
    type Seed = ();
    type RandomState = ();
    type DraftRandomness = ();
    type RandomnessRoot = ();
    type Context<'a> = ();
    type Error = MockError;

    fn randomness_root<'a>(
        _: Option<Self::Seed>,
        _: Self::Context<'a>,
    ) -> Result<Self::RandomnessRoot, Self::Error>
    where
        Self: 'a,
    {
        Ok(())
    }

    fn target_randomness_from_root<'a>(
        _: &mut Self::RandomnessRoot,
        _: Self::Context<'a>,
    ) -> Result<Self::RandomState, Self::Error>
    where
        Self: 'a,
    {
        Ok(())
    }

    fn draft_randomness_from_root<'a>(
        _: &mut Self::RandomnessRoot,
        _: Self::Context<'a>,
    ) -> Result<Self::DraftRandomness, Self::Error>
    where
        Self: 'a,
    {
        Ok(())
    }

    fn initialize_randomness<'a>(
        _: Option<Self::Seed>,
        _: f32,
        _: Self::Context<'a>,
    ) -> Result<SpeculativeRandomness<Self::RandomState, Self::DraftRandomness>, Self::Error>
    where
        Self: 'a,
    {
        Ok(SpeculativeRandomness::new(None, None))
    }

    fn draft_randomness_at<'a>(
        _: &Self::DraftRandomness,
        _: SpeculativeDraftRandomPosition,
        _: Self::Context<'a>,
    ) -> Result<Self::RandomState, Self::Error>
    where
        Self: 'a,
    {
        Ok(())
    }

    fn process_logits<'a>(
        &mut self,
        logits: &Self::Logits,
        _: f32,
        history: &[u32],
        placement: SamplingPlacement,
        _: Self::Context<'a>,
    ) -> Result<Self::Distribution, Self::Error>
    where
        Self: 'a,
    {
        preparation::sampling(placement)?;
        Ok(self
            .forced
            .filter(|p| p.1 == history.len())
            .map_or(*logits, |p| p.0))
    }

    fn sample<'a>(
        &self,
        distribution: &Self::Distribution,
        _: f32,
        _: Option<&mut Self::RandomState>,
        _: SamplingPlacement,
        _: Self::Context<'a>,
    ) -> Result<u32, Self::Error>
    where
        Self: 'a,
    {
        Ok(*distribution)
    }

    fn probability_at<'a>(
        &self,
        distribution: &Self::Distribution,
        token: u32,
        _: SamplingPlacement,
        _: Self::Context<'a>,
    ) -> Result<f32, Self::Error>
    where
        Self: 'a,
    {
        Ok(f32::from(*distribution == token))
    }

    fn sample_unit_interval<'a>(
        &self,
        _: Option<&mut Self::RandomState>,
        _: Self::Context<'a>,
    ) -> Result<f32, Self::Error>
    where
        Self: 'a,
    {
        Ok(0.0)
    }

    fn positive_probability_difference<'a>(
        &self,
        left: &Self::Distribution,
        _: &Self::Distribution,
        _: SamplingPlacement,
        _: Self::Context<'a>,
    ) -> Result<Option<Self::Distribution>, Self::Error>
    where
        Self: 'a,
    {
        Ok(Some(*left))
    }

    fn update_sampler_state<'a>(
        &mut self,
        _: &Self::Distribution,
        _: u32,
        _: SamplingPlacement,
        _: Self::Context<'a>,
    ) -> Result<(), Self::Error>
    where
        Self: 'a,
    {
        self.forced = None;
        Ok(())
    }
}

impl SpeculativeGenerationBackend<MockSession> for MockBackend {
    type Drafter = MockDrafter;

    #[cfg(feature = "tensor-capture")]
    fn speculative_activation_discovery(
        runtime: &ModelRuntime<Self, MockSession>,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeActivationDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(
            oi_kit_inference_core::speculative::SpeculativeActivationDiscovery {
                schema_version:
                    oi_kit_inference_core::speculative::SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
                execution_identity: "mock-speculative".into(),
                captures: observed_mock::discovery(),
                interventions: runtime.session().intervention_discovery()?,
                bindings: vec![
                    oi_kit_inference_core::speculative::SpeculativeCaptureBinding {
                        node_id: "output".into(),
                        scope: oi_kit_inference_core::speculative::SpeculativeCaptureScope::Target,
                    },
                ],
            },
        )
    }
}

impl SpeculativeBatchBackend<MockSession> for MockBackend {
    fn execute_resident_batch<C, V>(
        runtime: &mut ModelRuntime<Self, MockSession>,
        route: ResidentBatchRoute,
        lanes: Vec<oi_kit_inference_core::SpeculativeGenerationLane<'_, Vec<u32>, C>>,
        visitor: V,
    ) -> Result<SpeculativeGenerationBatchOutput, Self::Error>
    where
        C: SpeculativeTokenFilterController + 'static,
        V: SpeculativeGenerationVisitor,
    {
        let draft = match route {
            ResidentBatchRoute::Target => SpeculativeDraft::Target,
            ResidentBatchRoute::SharedBackbone => SpeculativeDraft::SharedBackbone,
        };
        Self::execute_fixture_batch(runtime, draft, lanes, visitor)
    }

    fn execute_external_batch<C, V>(
        runtime: &mut ModelRuntime<Self, MockSession>,
        draft: &mut Self::Drafter,
        lanes: Vec<oi_kit_inference_core::SpeculativeGenerationLane<'_, Vec<u32>, C>>,
        visitor: V,
    ) -> Result<SpeculativeGenerationBatchOutput, Self::Error>
    where
        C: SpeculativeTokenFilterController + 'static,
        V: SpeculativeGenerationVisitor,
    {
        Self::execute_fixture_batch(runtime, SpeculativeDraft::External(draft), lanes, visitor)
    }

    fn execute_embedded_batch<C, V>(
        runtime: &mut ModelRuntime<Self, MockSession>,
        lanes: Vec<oi_kit_inference_core::SpeculativeGenerationLane<'_, Vec<u32>, C>>,
        visitor: V,
    ) -> Result<SpeculativeGenerationBatchOutput, Self::Error>
    where
        C: SpeculativeTokenFilterController + 'static,
        V: SpeculativeGenerationVisitor,
    {
        Self::execute_fixture_batch(runtime, SpeculativeDraft::Embedded, lanes, visitor)
    }
}

impl MockBackend {
    fn execute_fixture_batch<C, V>(
        runtime: &mut ModelRuntime<Self, MockSession>,
        drafting: SpeculativeDraft<'_, MockDrafter>,
        mut lanes: Vec<oi_kit_inference_core::SpeculativeGenerationLane<'_, Vec<u32>, C>>,
        visitor: V,
    ) -> Result<SpeculativeGenerationBatchOutput, MockError>
    where
        C: SpeculativeTokenFilterController,
        V: SpeculativeGenerationVisitor,
    {
        let embedded = matches!(drafting, SpeculativeDraft::Embedded);
        let shared_backbone = matches!(drafting, SpeculativeDraft::SharedBackbone);
        let retention = oi_kit_inference_core::residency::ExecutionConversionRetentionReport {
            target: Observed::exact(vec![runtime.session().retention.report()], "mock execution ledger"),
            external_drafter: match drafting {
                SpeculativeDraft::External(draft) => Some(oi_kit_inference_core::residency::ParameterConversionRetentionObserver::parameter_conversion_retention(draft).unwrap()),
                _ => None,
            },
        };
        let result_cardinality = lanes
            .first()
            .and_then(|lane| lane.prompt().first())
            .copied();
        let mut caches = vec![0; lanes.len()];
        let mut prepared = Vec::with_capacity(lanes.len());
        for (mut lane, cache) in lanes.drain(..).zip(caches.iter_mut()) {
            assert!(!lane.prompt().is_empty());
            assert_eq!(lane.generation().seed(), 0);
            let constraint = lane.take_constraint();
            constraint.filter_at(&[]).unwrap();
            let config = lane.take_config();
            let sequence = oi_kit_inference_core::generation::GenerationSequence::new(
                config.max_tokens,
                config.eos_token_ids.iter().copied(),
            );
            prepared.push(PreparedSpeculativeLane::new(
                cache,
                lane.take_prompt(),
                config,
                SpeculativeOutputRuntime::new(
                    MockSpeculativeSampling { forced: None },
                    sequence,
                    SpeculativeSemanticConstraint::semantic(lane.take_semantic()),
                    SpeculativeCallbackPublisher::semantic(lane.take_on_event()),
                    lane.take_cancellation(),
                )
                .with_control_handle(lane.take_control_handle()),
                SpeculativeRandomness::new(None, None),
            ));
        }
        let mut output = visitor
            .run(
                &mut MockSpeculativeExecutor {
                    target_retention: runtime.session().retention.clone(),
                    target_claims: std::sync::Arc::clone(&runtime.session().retention_claims),
                    retention,
                    embedded,
                    shared_backbone,
                    reject_second: result_cardinality == Some(CONTROL_REJECTION_PROMPT_TOKEN),
                    #[cfg(feature = "tensor-capture")]
                    activations: None,
                },
                prepared,
                oi_kit_inference_core::SpeculativeExecutionTopology::Single,
                false,
                false,
                (),
            )
            .map_err(|error| MockError::Speculative(Box::new(error)))?;
        match result_cardinality {
            Some(NO_SPECULATIVE_RESULTS_PROMPT_TOKEN) => output.clear_requests(),
            Some(MULTIPLE_SPECULATIVE_RESULTS_PROMPT_TOKEN) => {
                output.push_request(SpeculativeGenerationOutput::new(
                    Vec::new(),
                    FinishReason::MaxTokens,
                    Default::default(),
                    Default::default(),
                ));
            }
            _ => {}
        }
        Ok(output)
    }
}

fn apply_filter(candidate: u32, filter: &TokenFilter) -> u32 {
    let Some(allowed) = filter.allowed_mask() else {
        return candidate;
    };
    allowed
        .get(candidate as usize)
        .copied()
        .unwrap_or(false)
        .then_some(candidate)
        .or_else(|| {
            allowed
                .iter()
                .position(|allowed| *allowed)
                .map(|token| token as u32)
        })
        .unwrap()
}

type DistributedValue<B, S> =
    <<S as DistributedModelSession<B>>::DistributedSession as DistributedSession>::Value;

struct DistributedProbe<V> {
    reduced: V,
    gathered: V,
    exchanged: V,
    sent: V,
    received: V,
    scheduler_words: Vec<u32>,
}

fn distributed_client_code<B: BackendProvider, S: DistributedModelSession<B>>(
    runtime: &ModelRuntime<B, S>,
    input: &DistributedValue<B, S>,
) -> DistributedProbe<DistributedValue<B, S>> {
    let session = runtime
        .session()
        .distributed_session()
        .expect("the conformance backend must expose its selected distributed session");
    let descriptor = session.descriptor();
    assert_eq!(descriptor.world_size(), 2);
    assert_eq!(descriptor.rank(), 0);
    let capabilities = session.capabilities();
    assert!(capabilities.world_collectives());
    assert_eq!(
        capabilities.collective_groups(),
        &[CollectiveGroupId::new(17)]
    );
    assert!(capabilities.point_to_point());
    assert!(capabilities.variable_all_to_all());
    assert!(capabilities.exact_completion());

    DistributedProbe {
        reduced: session
            .all_reduce_sum(CollectiveScope::Group(CollectiveGroupId::new(17)), input)
            .unwrap()
            .wait()
            .unwrap(),
        gathered: session
            .all_gather(CollectiveScope::World, input)
            .unwrap()
            .wait()
            .unwrap(),
        exchanged: session
            .all_to_all_v(CollectiveScope::World, input, &[1, 1], &[1, 1])
            .unwrap()
            .wait()
            .unwrap(),
        sent: session
            .send(CollectiveScope::World, 1, input)
            .unwrap()
            .wait()
            .unwrap(),
        received: session
            .receive(
                CollectiveScope::World,
                1,
                &ValueDescriptor::new(vec![2], TensorDtype::U32).unwrap(),
            )
            .unwrap()
            .wait()
            .unwrap(),
        scheduler_words: session.all_gather_words(&[7, 9]).unwrap(),
    }
}

fn client_code<B: TextGenerationBackend, S: oi_kit_inference_core::TextExecutionSession<B>>(
    model: &mut LoadedModel<B, S>,
) -> Vec<u32> {
    let prompt = model.encode("hello", false).unwrap();
    let sampling = model
        .resolve_generation_config(GenerationConfigOverrides {
            max_new_tokens: Some(3),
            ..Default::default()
        })
        .unwrap();
    model
        .generate_tokens(prompt, TextGenerationConfig::new(sampling))
        .unwrap()
        .map(|token| token.unwrap().token_id().unwrap())
        .collect()
}

fn multimodal_client_code<
    B: TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B> + MultimodalPreparationSession<B>,
>(
    model: &LoadedModel<B, S>,
) -> S::Prompt {
    let request = MultimodalRequest::new(vec![
        MultimodalSegment::Text("hello".into()),
        MultimodalSegment::Media(Media::Image(RgbImage::new(vec![10, 20, 30], 1, 1).unwrap())),
        MultimodalSegment::TokenIds(vec![7]),
    ])
    .unwrap();
    model.prepare_multimodal_input(&request).unwrap()
}

fn capability_client_code<
    B: oi_kit_inference_core::TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B> + ModelCapabilitySession<B>,
>(
    model: &LoadedModel<B, S>,
    prepared: &S::Prompt,
) {
    let capabilities = model.capabilities().unwrap();
    assert_eq!(
        capabilities.effective_model_type,
        model.effective_model_type()
    );
    assert_eq!(model.count_token_ids(&[1, 2]).unwrap().model_positions, 2);
    assert_eq!(model.count_text("hello", false).unwrap().text_tokens, 1);
    let input = model.count_prepared_input(prepared).unwrap();
    let state = model.estimate_runtime_state(input, 3, 1).unwrap();
    assert_eq!(
        state.assumptions.requested_positions,
        input.model_positions + 3
    );
    assert_eq!(
        model
            .static_memory()
            .unwrap()
            .logical_parameter_bytes
            .value(),
        Some(&128)
    );
    assert!(matches!(
        model
            .admit(
                AdmissionRequest {
                    input,
                    max_output_tokens: 3,
                    batch_size: 1,
                    safety_reserve_bytes: 0,
                    application_memory_budget_bytes: None,
                    require_complete_estimate: true,
                },
                None,
            )
            .unwrap(),
        AdmissionResult::Admitted(_)
    ));
}

fn speculative_client_code<
    B: SpeculativeBatchBackend<S>,
    S: oi_kit_inference_core::TextExecutionSession<B>,
>(
    model: &mut LoadedModel<B, S>,
    prepared: &PreparedChat,
) -> (oi_kit_inference::api::GenerationOutput, Vec<SemanticEvent>) {
    assert!(matches!(
        model.speculative_capability(),
        SpeculativeCapability::Ready { .. }
    ));
    let mut events = Vec::new();
    let output = model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::rendered_prompt(prepared),

            settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                decoding_mode: Some(
                    oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                        SpeculationOptions::default(),
                    ),
                ),
                ..PreparedChatGenerationSettings {
                    overrides: GenerationConfigOverrides {
                        max_new_tokens: Some(2),
                        ..Default::default()
                    },
                    ..Default::default()
                }
            },
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |event| events.push(event),
        })
        .unwrap();
    (output, events)
}

fn speculative_batch_client_code<
    B: SpeculativeBatchBackend<S>,
    S: oi_kit_inference_core::TextExecutionSession<B>,
>(
    model: &mut LoadedModel<B, S>,
    prepared: &PreparedChat,
) -> (SpeculativeGenerationBatchOutput, Vec<SemanticEvent>) {
    let mut events = Vec::new();
    let output = model
        .generate_speculative_batch(PreparedChatSpeculativeBatchRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            drafting: SpeculativeDraft::Embedded,
            lanes: vec![PreparedChatSpeculativeBatchLane {
                control_handle: None,
                input: PreparedChatInput::rendered_prompt(prepared),
                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            oi_kit_inference_core::decoding::SpeculationOptionsRequest {
                                max_draft_tokens: NonZeroUsize::new(2).unwrap(),
                                scheduler: Default::default(),
                                ..Default::default()
                            }
                            .try_into()
                            .expect("validated speculation options"),
                        ),
                    ),
                    ..PreparedChatGenerationSettings {
                        overrides: GenerationConfigOverrides {
                            max_new_tokens: Some(2),
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: Box::new(|event| events.push(event)),
            }],
        })
        .unwrap();
    (output, events)
}

fn assert_single_lane_speculative_cardinality_is_validated(
    model: &mut LoadedModel<MockBackend, MockSession>,
    prepared: &PreparedChat,
) {
    for (prompt, actual) in [
        (vec![NO_SPECULATIVE_RESULTS_PROMPT_TOKEN], 0),
        (vec![MULTIPLE_SPECULATIVE_RESULTS_PROMPT_TOKEN], 2),
    ] {
        let result = model
            .drafting_session(SpeculativeDraft::Embedded, None)
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::prepared_input(prepared, prompt),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            SpeculationOptions::default(),
                        ),
                    ),
                    ..PreparedChatGenerationSettings {
                        overrides: GenerationConfigOverrides {
                            max_new_tokens: Some(2),
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            });
        let Err(error) = result else {
            panic!("malformed backend cardinality must be rejected");
        };
        assert!(matches!(
            error,
            PreparedChatError::OutputCardinality {
                expected: 1,
                actual: observed,
            } if observed == actual
        ));
    }
}

fn write_loadable_text_artifact(root: &std::path::Path) {
    let config = r#"{
          "model_type":"mistral","eos_token_id":0,"hidden_size":16,
          "num_hidden_layers":2,"intermediate_size":32,
          "num_attention_heads":4,"rms_norm_eps":0.00001,"vocab_size":64
        }"#;
    std::fs::write(root.join("config.json"), config).unwrap();
    let resolved = oi_kit_inference_architectures::configuration::resolve_model_config(
        &serde_json::from_str(config).unwrap(),
    )
    .unwrap();
    let checkpoint = resolved.architecture.checkpoint();
    let mut offset = 0usize;
    let mut header = serde_json::Map::new();
    for tensor in checkpoint.common_tensors.iter().chain(
        checkpoint
            .layout_groups
            .iter()
            .filter_map(|group| group.variants.first())
            .flat_map(|variant| variant.tensors.iter()),
    ) {
        let bytes = tensor.shape.iter().product::<usize>() * std::mem::size_of::<f32>();
        header.insert(
            tensor.key.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [offset, offset + bytes]
            }),
        );
        offset += bytes;
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut weights = std::fs::File::create(root.join("model.safetensors")).unwrap();
    weights
        .write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    weights.write_all(&header).unwrap();
    weights.write_all(&vec![0; offset]).unwrap();

    let vocabulary = [("[UNK]".to_owned(), 0), ("hello".to_owned(), 1)]
        .into_iter()
        .collect();
    let tokenizer = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    Tokenizer::new(tokenizer)
        .save(root.join("tokenizer.json"), false)
        .unwrap();
}

fn write_loadable_assistant_artifact(root: &std::path::Path) {
    write_loadable_text_artifact(root);
    let config = r#"{
          "model_type":"gemma4_assistant","backbone_hidden_size":32,
          "use_ordered_embeddings":false,"tie_word_embeddings":false,"block_size":4,
          "text_config":{"model_type":"gemma4_text","hidden_size":32,
            "num_hidden_layers":1,"intermediate_size":64,"num_attention_heads":4,
            "num_key_value_heads":2,"head_dim":8,"rms_norm_eps":0.00001,
            "vocab_size":32,"max_position_embeddings":128,"tie_word_embeddings":false,
            "attention_k_eq_v":false,"layer_types":["full_attention"]}
        }"#;
    std::fs::write(root.join("config.json"), config).unwrap();

    let config =
        oi_kit_inference_architectures::gemma4::AssistantConfig::from_json(config.as_bytes())
            .expect("assistant fixture configuration is valid");
    let plan = oi_kit_inference_architectures::gemma4::assistant_safetensors_plan(
        &oi_kit_inference_architectures::gemma4::AssistantDefinition::new(config.clone()).unwrap(),
    )
    .expect("assistant fixture has a strict checkpoint plan");
    assert!(plan.layout_groups.is_empty());
    let mut offset = 0usize;
    let mut header = serde_json::Map::new();
    for tensor in plan.common_tensors {
        let bytes = tensor.shape.iter().product::<usize>() * std::mem::size_of::<f32>();
        header.insert(
            tensor.key,
            serde_json::json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [offset, offset + bytes]
            }),
        );
        offset += bytes;
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut weights = std::fs::File::create(root.join("model.safetensors")).unwrap();
    weights
        .write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    weights.write_all(&header).unwrap();
    weights.write_all(&vec![0; offset]).unwrap();
}

fn replace_with_incompatible_tokenizer(root: &std::path::Path) {
    let vocabulary = [("[UNK]".to_owned(), 0), ("goodbye".to_owned(), 1)]
        .into_iter()
        .collect();
    let tokenizer = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    Tokenizer::new(tokenizer)
        .save(root.join("tokenizer.json"), false)
        .unwrap();
}

fn automatic_planning_client_code<
    B: AutomaticPlanningBackend<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >,
>(
    backend: &B,
    model_path: &Path,
    device: &str,
) -> ExecutionPlanReport {
    let request = AutomaticPlanRequest::new(
        model_path,
        DevicePlan::new(backend.backend_id().as_str(), device).unwrap(),
    );
    let report = AutomaticPlanner::default().plan(backend, &request).unwrap();
    assert_eq!(report.plan.device().backend(), &backend.backend_id());
    assert_eq!(report.plan.device().device(), device);
    report
}

#[allow(
    clippy::type_complexity,
    reason = "This conformance client spells out the public associated types returned by plan_and_load"
)]
fn planned_loading_client_code<F>(
    factory: &F,
    model_path: &Path,
    device: &str,
) -> (
    oi_kit_inference::api::PlannedModel<
        F::Backend,
        <F::Backend as oi_kit_inference::api::TextSessionComposition>::Installed,
        RealizedDrafting<F::Drafter>,
    >,
    ExecutionPlanReport,
)
where
    F: ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        > + AutomaticPlanningBackend<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            Inspection = oi_kit_inference_core::ArtifactInspection<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            >,
        >,
    F::Backend: oi_kit_inference::api::TextSessionComposition<
        Model = oi_kit_inference_core::backend::LoadedModelFor<
            F::Backend,
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            F::SourcePreparation,
        >,
    >,
{
    let request = AutomaticPlanRequest::new(
        model_path,
        DevicePlan::new(factory.backend_id().as_str(), device).unwrap(),
    );
    LoadedModel::plan_and_load(factory, &AutomaticPlanner::default(), &request).unwrap()
}

#[derive(Debug, Eq, PartialEq)]
struct MockResidentCopy {
    id: OffloadUnitId,
    tier: MemoryTier,
    bytes: u64,
}

fn realize_residency_copy<R, E>(
    ledger: &mut ResidencyLedger,
    resources: &mut BTreeMap<(OffloadUnitId, MemoryTier), R>,
    id: &OffloadUnitId,
    tier: MemoryTier,
    materialize: impl FnOnce(&OffloadUnitSpec, MemoryTier) -> Result<R, E>,
    mut release: impl FnMut(R),
) -> Result<(), E> {
    let spec = ledger.spec(id).unwrap().into_owned();
    let evicted = ledger
        .reserve_copy(id, tier, spec.bytes(), &BTreeSet::new())
        .unwrap();
    for evicted in evicted {
        let resource = resources
            .remove(&(evicted.id, evicted.tier))
            .expect("every ledger copy must have one backend resource");
        release(resource);
    }

    let generation = ledger.next_transfer_generation().unwrap();
    let resource = match materialize(&spec, tier) {
        Ok(resource) => resource,
        Err(error) => {
            ledger.rollback_reserved(id, tier).unwrap();
            return Err(error);
        }
    };
    ledger
        .publish_reserved(id, tier, spec.bytes(), Some(generation))
        .unwrap();
    assert!(resources.insert((id.clone(), tier), resource).is_none());
    assert!(ledger
        .resolve_transfer(std::slice::from_ref(id), tier, generation, true)
        .unwrap()
        .is_empty());
    Ok(())
}

fn assert_automatic_planning_conformance() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());
    let backend = MockBackend;
    let report = automatic_planning_client_code(&backend, artifact.path(), "gpu:0");
    assert!(matches!(
        report.plan.residency(),
        ResidencyPlan::LayerwiseHost { .. }
    ));
    assert_eq!(report.resources.pinned_parameter_bytes.value(), Some(&1024));
    assert_eq!(
        report.resources.largest_execution_group_bytes.value(),
        Some(&2048)
    );

    let request = AutomaticPlanRequest::new(artifact.path(), report.plan.device().clone());
    let mut policy = oi_kit_inference_core::AutomaticPlannerPolicy::default();
    policy.memory_headroom_percent = 70;
    let planner = AutomaticPlanner::new(policy);
    let error = planner.plan(&backend, &request).unwrap_err();
    let AutomaticPlanningError::ResourceExhausted { reason } = error else {
        panic!("expected memory exhaustion: {error}");
    };
    for evidence in [
        "at least 3072 bytes",
        "free device memory 8192 bytes",
        "5735 bytes reserved",
        "budget 2457 bytes",
        "device minimum 16384 bytes",
    ] {
        assert!(reason.contains(evidence), "{reason}");
    }

    let inspection =
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap();
    let requirement = backend
        .bounded_residency_requirement(&inspection, &report.plan)
        .unwrap();
    assert_eq!(requirement.required_bytes, 3072);
    assert_eq!(
        requirement.required_bytes,
        requirement.static_bytes + requirement.window_bytes
    );

    let (mut planned, realized_report) =
        planned_loading_client_code(&backend, artifact.path(), "gpu:0");
    assert_eq!(realized_report.plan, report.plan);
    let model = planned.model_mut();
    assert_eq!(model.backend_descriptor().name(), "mock");
    // This fixture maps only IDs 0 and 1; the facade excludes undefined IDs.
    assert_eq!(client_code(model), vec![1, 0, 1]);

    let wrong_backend = report
        .plan
        .clone()
        .with_device(DevicePlan::new("other", "gpu:0").unwrap());
    assert!(matches!(
        oi_kit_inference_core::select_execution_plan_target(
            &backend,
            &wrong_backend,
            oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
            None,
        ),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("factory owns mock")
    ));

    let missing_device = report
        .plan
        .clone()
        .with_device(DevicePlan::new("mock", "gpu:1").unwrap());
    let missing_device_selection = oi_kit_inference_core::select_execution_plan_target(
        &backend,
        &missing_device,
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
        None,
    )
    .unwrap();
    assert!(matches!(
        oi_kit_inference_core::realize_execution_plan_target(
            &backend,
            &missing_device,
            missing_device_selection,
        ),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("does not expose selected device gpu:1")
    ));

    let retained_selection = oi_kit_inference_core::select_execution_plan_target(
        &backend,
        &report.plan,
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
        None,
    )
    .unwrap();
    let changed_plan = report.plan.clone().with_drafting(DraftingPlan::Embedded {
        max_draft_tokens: 1,
        lookahead: false,
        adaptive_lookahead: false,
    });
    assert!(matches!(
        oi_kit_inference_core::realize_execution_plan_target(&backend, &changed_plan, retained_selection),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("different execution plan")
    ));

    let mut external = report.plan.clone();
    let assistant = TestDirectory::new();
    write_loadable_assistant_artifact(assistant.path());
    external = external.with_drafting(DraftingPlan::External {
        residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
        model: assistant.path().display().to_string(),
        placement: DraftPlacementPlan::Target,
        max_draft_tokens: 4,
        lookahead: true,
        adaptive_lookahead: true,
    });
    let selected_target = oi_kit_inference_core::select_execution_plan_target(
        &backend,
        &external,
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
        None,
    )
    .unwrap();
    let changed_external = external.clone().with_drafting(DraftingPlan::External {
        residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
        model: assistant.path().display().to_string(),
        placement: DraftPlacementPlan::Target,
        max_draft_tokens: 5,
        lookahead: true,
        adaptive_lookahead: true,
    });
    assert!(matches!(
        oi_kit_inference_core::select_execution_plan_drafting(
            &backend,
            &changed_external,
            &selected_target,
            Some(ExternalDraftArtifact {
                preparation: oi_kit_inference_architectures::prepare_external_draft(assistant.path())
                    .unwrap(),
                tokenizer_compatibility: oi_kit_inference_core::TokenizerCompatibilityProof::prove(
                    [11; 32], [11; 32],
                )
                .unwrap(),
            }),
        ),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("selected target was established for a different execution plan")
    ));
    let selected_drafting = oi_kit_inference_core::select_execution_plan_drafting(
        &backend,
        &external,
        &selected_target,
        Some(ExternalDraftArtifact {
            preparation: oi_kit_inference_architectures::prepare_external_draft(assistant.path())
                .unwrap(),
            tokenizer_compatibility: oi_kit_inference_core::TokenizerCompatibilityProof::prove(
                [11; 32], [11; 32],
            )
            .unwrap(),
        }),
    )
    .unwrap();
    let realization =
        oi_kit_inference_core::realize_execution_plan_target(&backend, &external, selected_target)
            .unwrap();
    let selected_runtime = realization.install::<MockSession>().unwrap();
    assert!(matches!(
        oi_kit_inference_core::realize_execution_plan_drafting(
            &backend,
            &changed_external,
            &selected_runtime,
            selected_drafting,
        ),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("selected drafting was established for a different execution plan")
    ));

    let first_target = oi_kit_inference_core::select_execution_plan_target(
        &backend,
        &external,
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
        None,
    )
    .unwrap();
    let first_drafting = oi_kit_inference_core::select_execution_plan_drafting(
        &backend,
        &external,
        &first_target,
        Some(ExternalDraftArtifact {
            preparation: oi_kit_inference_architectures::prepare_external_draft(assistant.path())
                .unwrap(),
            tokenizer_compatibility: oi_kit_inference_core::TokenizerCompatibilityProof::prove(
                [11; 32], [11; 32],
            )
            .unwrap(),
        }),
    )
    .unwrap();
    let second_target = oi_kit_inference_core::select_execution_plan_target(
        &backend,
        &external,
        oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path()).unwrap(),
        None,
    )
    .unwrap();
    let second_runtime =
        oi_kit_inference_core::realize_execution_plan_target(&backend, &external, second_target)
            .unwrap()
            .install::<MockSession>()
            .unwrap();
    assert!(matches!(
        oi_kit_inference_core::realize_execution_plan_drafting(
            &backend,
            &external,
            &second_runtime,
            first_drafting,
        ),
        Err(AutomaticPlanningError::Invalid(message))
            if message.contains("different realized target")
    ));

    for through_parts in [false, true] {
        let selected = oi_kit_inference_core::select_execution_plan_target(
            &backend,
            &external,
            oi_kit_inference_architectures::configuration::inspect_artifact(artifact.path())
                .unwrap(),
            None,
        )
        .unwrap();
        let drafting = oi_kit_inference_core::select_execution_plan_drafting(
            &backend,
            &external,
            &selected,
            Some(ExternalDraftArtifact {
                preparation: oi_kit_inference_architectures::prepare_external_draft(
                    assistant.path(),
                )
                .unwrap(),
                tokenizer_compatibility: oi_kit_inference_core::TokenizerCompatibilityProof::prove(
                    [11; 32], [11; 32],
                )
                .unwrap(),
            }),
        )
        .unwrap();
        let mut runtime =
            oi_kit_inference_core::realize_execution_plan_target(&backend, &external, selected)
                .unwrap()
                .install::<MockSession>()
                .unwrap();
        let mut foreign = ModelRuntime::<_, _>::install::<MockSession>(
            MockBackend,
            fixture_prepared_model(Default::default()),
        )
        .unwrap();
        if through_parts {
            std::mem::swap(runtime.parts_mut().1, foreign.parts_mut().1);
        } else {
            std::mem::swap(runtime.session_mut(), foreign.session_mut());
        }
        assert!(matches!(
            oi_kit_inference_core::realize_execution_plan_drafting(&backend, &external, &runtime, drafting),
            Err(AutomaticPlanningError::Invalid(message))
                if message.contains("different realized target")
        ));
    }

    let mut planned = LoadedModel::load_execution_plan(&backend, artifact.path(), &external, None)
        .expect("generic plan loading realizes the external assistant");
    assert!(planned.drafting().is_external());
    assert_eq!(planned.drafting_plan(), Some(external.drafting()));
    let controls = planned
        .drafting_options()
        .unwrap()
        .expect("external plan retains speculative controls");
    assert_eq!(controls.request().max_draft_tokens.get(), 4);
    assert_eq!(controls.request().scheduler.lookahead_blocks, 1);
    assert!(controls.request().scheduler.adaptive_lookahead);
    let (_, drafting) = planned.parts_mut();
    assert!(matches!(
        drafting.as_speculative_draft(),
        Some(SpeculativeDraft::External(_))
    ));

    let incompatible_assistant = TestDirectory::new();
    write_loadable_assistant_artifact(incompatible_assistant.path());
    replace_with_incompatible_tokenizer(incompatible_assistant.path());
    external = external.with_drafting(DraftingPlan::External {
        residency: oi_kit_inference_core::ResidencyPlan::FullyResident,
        model: incompatible_assistant.path().display().to_string(),
        placement: DraftPlacementPlan::Target,
        max_draft_tokens: 4,
        lookahead: true,
        adaptive_lookahead: true,
    });
    assert!(matches!(
        LoadedModel::load_execution_plan(&backend, artifact.path(), &external, None),
        Err(oi_kit_inference::api::PlannedModelLoadError::Planning(
            AutomaticPlanningError::Invalid(message)
        )) if message.contains("assistant token-id vocabulary mapping does not match the target")
    ));
}

fn assert_residency_realization_conformance() {
    let first = OffloadUnitId::new("layer.0").unwrap();
    let second = OffloadUnitId::new("layer.1").unwrap();
    let plan = OffloadPlan::new(
        OffloadConfig::new(Some(4), Some(8), 1).unwrap(),
        [
            OffloadUnitSpec::new(
                first.clone(),
                4,
                ResidencyPolicy::Cacheable,
                MemoryTier::Disk,
            )
            .unwrap(),
            OffloadUnitSpec::new(
                second.clone(),
                4,
                ResidencyPolicy::Cacheable,
                MemoryTier::Disk,
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let mut ledger = ResidencyLedger::new(plan);
    let mut resources = BTreeMap::new();
    let mut released = Vec::new();
    for id in [&first, &second] {
        realize_residency_copy(
            &mut ledger,
            &mut resources,
            id,
            MemoryTier::Host,
            |spec, tier| {
                Ok::<_, &'static str>(MockResidentCopy {
                    id: spec.id().clone(),
                    tier,
                    bytes: spec.bytes(),
                })
            },
            |resource| released.push(resource),
        )
        .unwrap();
    }
    ledger.mark_initialized();
    ledger.require_initialized().unwrap();

    let error = realize_residency_copy(
        &mut ledger,
        &mut resources,
        &first,
        MemoryTier::Device,
        |_, _| Err("synthetic materialization failure"),
        |resource| released.push(resource),
    )
    .unwrap_err();
    assert_eq!(error, "synthetic materialization failure");
    assert!(!ledger.is_resident(&first, MemoryTier::Device).unwrap());

    for id in [&first, &second] {
        realize_residency_copy(
            &mut ledger,
            &mut resources,
            id,
            MemoryTier::Device,
            |spec, tier| {
                Ok::<_, &'static str>(MockResidentCopy {
                    id: spec.id().clone(),
                    tier,
                    bytes: spec.bytes(),
                })
            },
            |resource| released.push(resource),
        )
        .unwrap();
    }

    assert!(ledger.is_resident(&first, MemoryTier::Host).unwrap());
    assert!(ledger.is_resident(&second, MemoryTier::Host).unwrap());
    assert!(!ledger.is_resident(&first, MemoryTier::Device).unwrap());
    assert!(ledger.is_resident(&second, MemoryTier::Device).unwrap());
    assert_eq!(resources.len(), 3);
    assert_eq!(
        released,
        vec![MockResidentCopy {
            id: first,
            tier: MemoryTier::Device,
            bytes: 4,
        }]
    );
}

fn assert_loading_generation_capability_and_multimodal_conformance() {
    let artifact = TestDirectory::new();
    write_loadable_text_artifact(artifact.path());

    let mut model =
        LoadedModel::load::<FixtureLoadSelection>(MockBackend, artifact.path(), Default::default())
            .unwrap();

    assert_eq!(model.model_family(), ModelKind::Llama);
    assert_eq!(model.effective_model_type(), "mistral");
    assert_eq!(model.eos_token_ids(), &[0]);
    let prepared = multimodal_client_code(&model);
    assert_eq!(prepared, vec![1, 2_001, 7, 1]);
    capability_client_code(&model, &prepared);
    assert_eq!(client_code(&mut model), vec![1, 0, 1]);
}

fn assert_distributed_conformance() {
    let runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let distributed = distributed_client_code(&runtime, &MockDistributedValue(vec![2, 3]));
    assert_eq!(distributed.reduced, MockDistributedValue(vec![4, 6]));
    assert_eq!(distributed.gathered, MockDistributedValue(vec![2, 3, 2, 3]));
    assert_eq!(distributed.exchanged, MockDistributedValue(vec![2, 3]));
    assert_eq!(distributed.sent, MockDistributedValue(vec![2, 3]));
    assert_eq!(distributed.received, MockDistributedValue(vec![1, 1]));
    assert_eq!(distributed.scheduler_words, vec![7, 9, 7, 9]);
}

fn assert_session_observation_conformance() {
    let mut runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let output = runtime.prefill(vec![1, 2, 3]).unwrap().wait().unwrap();
    let observations = runtime.observe_output(&output).unwrap();
    assert_eq!(
        observations.get("mock.output"),
        Some(&ObservationValue::Unsigned(3))
    );
}

fn assert_prepared_generation_and_speculative_conformance() {
    let vocabulary = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((0..64).map(|index| (format!("ordinary_{index}"), index + 1)))
        .collect();
    let word_level = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(word_level);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    tokenizer.with_decoder(Some(ByteLevel::default()));
    let eos_token_id = tokenizer.token_to_id("<|im_end|>").unwrap();
    let mut tokenizer = ChatTokenizer::from_tokenizer(tokenizer);
    tokenizer.set_template_kwargs(serde_json::Map::from_iter([(
        "bos_token".into(),
        serde_json::json!("<|begin_of_text|>"),
    )]));

    let runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let mut model = LoadedModel::from_runtime(
        runtime,
        tokenizer,
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "mock-qwen".into(),
            chat_template: Some(ModelChatTemplate::Single(QWEN_TEMPLATE.into())),
            eos_token_ids: vec![eos_token_id],
            checkpoint_generation_config: None,
        },
    );
    let prepared = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role": "user", "content": "hello"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        model
            .count_prepared_chat(&prepared)
            .unwrap()
            .model_positions
            > 0
    );
    let mut events = Vec::new();
    let output = model
        .session()
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::rendered_prompt(&prepared),
            settings: PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(2),
                    ..Default::default()
                },
                seed: 7,
                ..Default::default()
            },
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |event| events.push(event),
        })
        .unwrap();

    assert_eq!(output.token_ids.len(), 2);
    assert_eq!(output.finish_reason, FinishReason::MaxTokens);
    let observed = model
        .prepare_controlled_chat(
            &prepared,
            PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(2),
                    ..Default::default()
                },
                seed: 7,
                ..Default::default()
            },
        )
        .unwrap();
    let alignment = model.encode(prepared.rendered_prompt(), false).unwrap();
    assert_eq!(observed.prompt_token_ids(), alignment);
    let mut trace = Vec::new();
    let observed_output = model
        .generate_observed(
            observed,
            &[],
            Default::default(),
            |record| {
                trace.push(record);
                std::ops::ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(observed_output.token_ids, output.token_ids);
    assert_eq!(observed_output.finish_reason, output.finish_reason);
    assert!(observed_output.timing().time_to_first_token().is_some());
    assert!(output.timing().time_to_first_token().is_some());
    assert!(
        trace
            .iter()
            .all(|record| record.artifact_identity.is_none()),
        "trace-only generation must not request a checkpoint content identity"
    );
    let observed_semantics: Vec<_> = trace
        .iter()
        .filter_map(|record| match &record.event {
            oi_kit_inference::api::ObservedGenerationEvent::Semantic { event, .. } => {
                Some(event.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(observed_semantics, events);
    let observed_tokens: Vec<_> = trace
        .iter()
        .filter_map(|record| match &record.event {
            oi_kit_inference::api::ObservedGenerationEvent::Token {
                token_id,
                #[cfg(feature = "tensor-capture")]
                captures,
                ..
            } => {
                #[cfg(feature = "tensor-capture")]
                assert!(captures.is_none());
                Some(*token_id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(observed_tokens, output.token_ids);
    assert!(
        trace
            .iter()
            .all(|record| record.run_id == trace[0].run_id
                && record.session_id == trace[0].session_id)
    );

    let observed = model
        .prepare_controlled_chat(
            &prepared,
            PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(3),
                    ..Default::default()
                },
                seed: 7,
                ..Default::default()
            },
        )
        .unwrap();
    let mut consumer_closed = false;
    let cancelled = model
        .generate_observed(
            observed,
            &[],
            Default::default(),
            |record| {
                assert!(!consumer_closed, "no delivery after consumer Break");
                if matches!(
                    record.event,
                    oi_kit_inference::api::ObservedGenerationEvent::Token { .. }
                ) {
                    consumer_closed = true;
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
    assert_eq!(cancelled.token_ids.len(), 1);
    assert!(consumer_closed);

    #[cfg(feature = "tensor-capture")]
    {
        let observed = model
            .prepare_observed_chat(
                &prepared,
                PreparedChatGenerationSettings::default(),
                oi_kit_inference_core::capture::CapturePlan::none(),
                oi_kit_inference::api::TraceLimits {
                    per_record_bytes: 1,
                    total_bytes: 1,
                },
            )
            .unwrap();
        let overflow = model
            .generate_observed(
                observed,
                &[],
                Default::default(),
                |_| panic!("oversized trace must not be delivered"),
                oi_kit_inference::api::OutputMode::Semantic,
            )
            .unwrap_err();
        assert!(matches!(
            overflow,
            PreparedChatError::Capture(oi_kit_inference_core::capture::CaptureError::Limit {
                budget: oi_kit_inference_core::capture::CaptureBudget::Encoded,
                ..
            })
        ));
    }
    assert_eq!(
        events.last(),
        Some(&SemanticEvent::Finished {
            reason: FinishReason::MaxTokens
        })
    );

    let token_config =
        TextGenerationConfig::new(model.resolve_generation_config(Default::default()).unwrap());
    // Canonical token extraction happens before the driver commits output.
    let failure = model
        .generate_tokens(vec![0; 999], token_config)
        .unwrap()
        .next()
        .unwrap()
        .err()
        .expect("token extraction must fail before commitment");
    assert!(matches!(
        std::error::Error::source(&failure)
            .unwrap()
            .downcast_ref::<MockError>(),
        Some(MockError::Token(999))
    ));

    let error = model
        .session()
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::prepared_input(&prepared, vec![0; 999]),
            settings: PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(1),
                    ..Default::default()
                },
                seed: 9,
                ..Default::default()
            },
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |_| {},
        })
        .unwrap_err();
    assert!(matches!(
        error,
        PreparedChatError::Backend(ref failure)
            if matches!(std::error::Error::source(failure).unwrap().downcast_ref::<MockError>(), Some(MockError::Token(999)))
    ));

    let (speculative, speculative_events) = speculative_client_code(&mut model, &prepared);
    assert_eq!(speculative.token_ids(), vec![7, 11]);
    assert_eq!(speculative.finish_reason(), FinishReason::MaxTokens);
    assert_eq!(
        speculative_events,
        vec![
            SemanticEvent::TextDelta("ordinary_6".into()),
            SemanticEvent::TextDelta("ordinary_10".into()),
            SemanticEvent::Finished {
                reason: FinishReason::MaxTokens
            },
        ]
    );

    assert_single_lane_speculative_cardinality_is_validated(&mut model, &prepared);

    let (batch, batch_events) = speculative_batch_client_code(&mut model, &prepared);
    assert_eq!(batch.requests().len(), 1);
    assert_eq!(batch.requests()[0].token_ids(), vec![7, 11]);
    assert_eq!(
        batch_events,
        vec![
            SemanticEvent::TextDelta("ordinary_6".into()),
            SemanticEvent::TextDelta("ordinary_10".into()),
            SemanticEvent::Finished {
                reason: FinishReason::MaxTokens
            },
        ]
    );
}

fn unicode_model(first: Option<u32>) -> LoadedModel<MockBackend, MockSession> {
    unicode_model_with_vocabulary(first, 64)
}

fn unicode_model_with_vocabulary(
    first: Option<u32>,
    vocabulary_size: u32,
) -> LoadedModel<MockBackend, MockSession> {
    unicode_model_with_template(first, vocabulary_size, QWEN_TEMPLATE)
}

fn unicode_model_with_template(
    first: Option<u32>,
    vocabulary_size: u32,
    template: &str,
) -> LoadedModel<MockBackend, MockSession> {
    unicode_model_with_runtime(
        first,
        vocabulary_size,
        template,
        ModelRuntime::<_, _>::install::<MockSession>(
            MockBackend,
            fixture_prepared_model(Default::default()),
        )
        .unwrap(),
    )
}

fn unicode_model_with_runtime(
    first: Option<u32>,
    vocabulary_size: u32,
    template: &str,
    runtime: ModelRuntime<MockBackend, MockSession>,
) -> LoadedModel<MockBackend, MockSession> {
    let mut vocabulary: std::collections::HashMap<String, u32> =
        std::iter::once(("[UNK]".into(), 0))
            .chain((0..vocabulary_size).map(|i| (format!("ordinary_{i}"), i + 1)))
            .collect();
    if let Some(first) = first {
        vocabulary.retain(|_, id| !(*id >= first && *id <= first + 2));
        vocabulary.insert("Ã".into(), first);
        vocabulary.insert("©".into(), first + 1);
        vocabulary.insert("<|im_end|>".into(), first + 2);
    }
    let words = WordLevel::builder()
        .vocab(vocabulary.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    LoadedModel::from_runtime(
        runtime,
        ChatTokenizer::from_tokenizer(tokenizer),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "unicode-mock".into(),
            chat_template: Some(ModelChatTemplate::Single(template.into())),
            eos_token_ids: vec![eos],
            checkpoint_generation_config: None,
        },
    )
}

#[cfg(feature = "tensor-capture")]
#[test]
fn observed_facade_preserves_streaming_unicode_special_tokens_and_eos() {
    let request = || ChatTemplateRequest {
        messages: vec![serde_json::json!({"role":"user", "content":"hello"})],
        add_generation_prompt: true,
        ..Default::default()
    };
    let mut probe = unicode_model(None);
    let chat = probe.prepare_chat(request()).unwrap();
    let first = probe.encode(chat.rendered_prompt(), false).unwrap().len() as u32;
    let mut model = unicode_model(Some(first));
    let chat = model.prepare_chat(request()).unwrap();
    assert_eq!(
        model.encode(chat.rendered_prompt(), false).unwrap().len(),
        first as usize
    );
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(8),
            ..Default::default()
        },
        seed: 17,
        ..Default::default()
    };
    let mut ordinary_events = Vec::new();
    let ordinary = model
        .session()
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::rendered_prompt(&chat),
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |event| ordinary_events.push(event),
        })
        .unwrap();
    assert_eq!(ordinary.token_ids, [first, first + 1, first + 2]);
    assert!(matches!(
        ordinary.finish_reason,
        FinishReason::Eos | FinishReason::StopSequence
    ));
    let text: String = ordinary_events
        .iter()
        .filter_map(|e| {
            if let SemanticEvent::TextDelta(t) = e {
                Some(t.as_str())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(text, "é");
    let prepared = model
        .prepare_observed_chat(
            &chat,
            settings,
            observed_mock::plan(),
            oi_kit_inference::api::TraceLimits {
                per_record_bytes: 65536,
                total_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let mut observed_events = Vec::new();
    let mut captured_steps = Vec::new();
    let observed = model
        .generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                match record.event {
                    oi_kit_inference::api::ObservedGenerationEvent::Semantic { event, .. } => {
                        observed_events.push(event)
                    }
                    oi_kit_inference::api::ObservedGenerationEvent::Token { captures, .. } => {
                        captured_steps.push(captures.unwrap())
                    }
                    _ => {}
                }
                std::ops::ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(observed.token_ids, ordinary.token_ids);
    assert_eq!(observed.finish_reason, ordinary.finish_reason);
    assert!(observed.timing().time_to_first_token().is_some());
    assert!(ordinary.timing().time_to_first_token().is_some());
    assert_eq!(observed_events, ordinary_events);
    assert_eq!(captured_steps.len(), 3);
    for step in captured_steps {
        assert_eq!(step.records.len(), 1);
        assert_eq!(
            step.records[0].outcome,
            oi_kit_inference_core::capture::CaptureOutcome::Captured
        );
    }
    let mut failing_plan = observed_mock::plan();
    failing_plan.selections[0].id = "injected-native-failure".into();
    let prepared = model
        .prepare_observed_chat(
            &chat,
            settings,
            failing_plan,
            oi_kit_inference::api::TraceLimits {
                per_record_bytes: 65536,
                total_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let mut failure_records = Vec::new();
    let error = model
        .generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                failure_records.push(record);
                std::ops::ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        PreparedChatError::Backend(ref failure)
            if matches!(std::error::Error::source(failure).unwrap().downcast_ref::<MockError>(), Some(MockError::Capture(_)))
    ));
    assert!(failure_records.iter().any(|record| matches!(&record.event,
        oi_kit_inference::api::ObservedGenerationEvent::CaptureFailure { captures, .. }
            if matches!(captures.records[0].outcome, oi_kit_inference_core::capture::CaptureOutcome::Failed { reason: oi_kit_inference_core::capture::CaptureFailureReason::Native, .. }))));
    assert!(matches!(
        failure_records.last().unwrap().event,
        oi_kit_inference::api::ObservedGenerationEvent::Failed { .. }
    ));

    let prepared = model
        .prepare_observed_chat(
            &chat,
            settings,
            observed_mock::plan(),
            oi_kit_inference::api::TraceLimits {
                per_record_bytes: 65536,
                total_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                if matches!(
                    record.event,
                    oi_kit_inference::api::ObservedGenerationEvent::Token { .. }
                ) {
                    panic!("consumer disconnected by unwinding");
                }
                std::ops::ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        );
    }));
    assert!(panic.is_err());
    let recovered = model
        .session()
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::rendered_prompt(&chat),
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |_| {},
        })
        .unwrap();
    assert_eq!(recovered.token_ids, ordinary.token_ids);
    assert_eq!(recovered.finish_reason, ordinary.finish_reason);
    assert!(recovered.timing().time_to_first_token().is_some());
    assert!(ordinary.timing().time_to_first_token().is_some());
}

#[test]
fn non_mlx_backend_conforms_to_the_complete_generic_facade() {
    assert_loading_generation_capability_and_multimodal_conformance();
    assert_prepared_generation_and_speculative_conformance();
    assert_session_observation_conformance();
}

#[test]
fn non_mlx_backend_conforms_to_distributed_sessions() {
    assert_distributed_conformance();
}

#[test]
fn non_mlx_backend_conforms_to_automatic_planning() {
    assert_automatic_planning_conformance();
}

#[test]
fn non_mlx_backend_conforms_to_residency_realization() {
    assert_residency_realization_conformance();
}

#[cfg(feature = "tensor-capture")]
#[test]
fn live_observations_skip_content_discovery_and_exact_provenance_is_explicit() {
    use oi_kit_inference::api::{PreparedChatGenerationSettings, TraceLimits};
    use oi_kit_inference_core::capture::{CapturePlan, CaptureProvenance};
    use std::ops::ControlFlow;
    let mut expected = None;
    for controlled in [false, true] {
        for captures in [false, true] {
            for provenance in [CaptureProvenance::Session, CaptureProvenance::ContentExact] {
                observed_mock::reset_content_discovery_calls();
                let mut model = unicode_model_with_vocabulary(None, 2_001);
                let chat = model
                    .prepare_chat(ChatTemplateRequest {
                        messages: vec![serde_json::json!({"role":"user","content":"hello"})],
                        add_generation_prompt: true,
                        ..Default::default()
                    })
                    .unwrap();
                let mut plan = if captures {
                    observed_mock::plan()
                } else {
                    CapturePlan::none()
                };
                plan.provenance = provenance;
                let prompt = multimodal_client_code(&model);
                assert!(prompt.contains(&2_001));
                let prepared = model
                    .prepare_observed_input(
                        &chat,
                        prompt.clone(),
                        PreparedChatGenerationSettings {
                            overrides: GenerationConfigOverrides {
                                max_new_tokens: Some(2),
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        plan,
                        TraceLimits {
                            per_record_bytes: 64 * 1024,
                            total_bytes: 1024 * 1024,
                        },
                    )
                    .unwrap();
                assert_eq!(prepared.prompt_token_ids(), prompt);
                assert_eq!(
                    prepared.capture_plan().request().prompt_tokens,
                    prompt.len() as u64
                );
                assert_eq!(
                    observed_mock::content_discovery_calls(),
                    usize::from(provenance == CaptureProvenance::ContentExact)
                );
                let mut records = Vec::new();
                let tokens = if controlled {
                    let mut session = model
                        .start_controlled(
                            prepared,
                            &[],
                            Default::default(),
                            |record| {
                                records.push(record.generation);
                                ControlFlow::Continue(())
                            },
                            oi_kit_inference::api::OutputMode::Text,
                        )
                        .unwrap();
                    if captures && provenance == CaptureProvenance::Session {
                        assert_eq!(observed_mock::content_discovery_calls(), 0);
                        session
                            .enable_snapshots(
                                oi_kit_inference_core::execution_control::SnapshotLimits {
                                    max_snapshots: 1,
                                    max_branches: 0,
                                    retained_bytes: 4_000_000,
                                    cumulative_copy_bytes: 32_000_000,
                                },
                            )
                            .unwrap();
                        let snapshot = session
                            .snapshot(|record| {
                                records.push(record.generation);
                                ControlFlow::Continue(())
                            })
                            .unwrap();
                        assert!(
                            observed_mock::content_discovery_calls() > 0,
                            "snapshot capture must resolve its source identity"
                        );
                        drop(snapshot);
                    }
                    session
                        .run(|record| {
                            records.push(record.generation);
                            ControlFlow::Continue(())
                        })
                        .unwrap();
                    session.token_ids().to_vec()
                } else {
                    model
                        .generate_observed(
                            prepared,
                            &[],
                            Default::default(),
                            |record| {
                                records.push(record);
                                ControlFlow::Continue(())
                            },
                            oi_kit_inference::api::OutputMode::Text,
                        )
                        .unwrap()
                        .token_ids
                };
                assert!(matches!(
                    &records[0].event,
                    oi_kit_inference::api::ObservedGenerationEvent::Started { prompt_token_ids, .. }
                        if *prompt_token_ids == prompt
                ));
                assert!(records.iter().all(|record| {
                    record.artifact_identity.as_deref()
                        == (provenance == CaptureProvenance::ContentExact)
                            .then_some("conformance-mock-artifact")
                }));
                if !controlled || !captures {
                    assert_eq!(
                        observed_mock::content_discovery_calls(),
                        usize::from(provenance == CaptureProvenance::ContentExact)
                    );
                }
                if let Some(expected) = &expected {
                    assert_eq!(&tokens, expected);
                } else {
                    expected = Some(tokens);
                }
            }
        }
    }
    // Admission remains session-bound even when two loaded sources have identical metadata.
    let mut first = unicode_model(None);
    let chat = first
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            ..Default::default()
        })
        .unwrap();
    let mut plan = observed_mock::plan();
    plan.provenance = CaptureProvenance::Session;
    let prepared = first
        .prepare_observed_chat(
            &chat,
            PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    max_new_tokens: Some(2),
                    ..Default::default()
                },
                ..Default::default()
            },
            plan,
            TraceLimits {
                per_record_bytes: 64 * 1024,
                total_bytes: 1024 * 1024,
            },
        )
        .unwrap();
    let mut foreign = unicode_model(None);
    assert!(matches!(
        foreign.generate_observed(
            prepared,
            &[],
            Default::default(),
            |_| { ControlFlow::Continue(()) },
            oi_kit_inference::api::OutputMode::Text
        ),
        Err(oi_kit_inference::api::PreparedChatError::Capture(
            oi_kit_inference_core::capture::CaptureError::Invalid(_)
        ))
    ));
}
