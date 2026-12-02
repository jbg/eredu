//! Backend-neutral language-model contracts and orchestration.
//!
//! This crate deliberately contains no tensor runtime. Backends own tensors,
//! streams, executable models, caches, and completion primitives; core owns
//! validation, lifecycle state, scheduling, and portable schemas.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Portable architecture, artifact, request, and backend mechanism admission.
pub mod admission;
/// Portable artifact inspection and model-preparation planning.
pub mod artifact;
/// Validated decoder attention schedules.
pub mod attention;
/// Backend-neutral automatic execution planning.
pub mod automatic;
/// High-level execution-backend contract.
pub mod backend;
/// Aggregate ownership and admission for backend-managed live caches.
pub mod cache;
pub mod capability;
/// Bounded, admitted execution capture and portable transport records.
pub mod capture;
/// Neutral checkpoint tensor descriptions and validation.
pub mod checkpoint;
/// Native weight materialization and transfer contracts.
pub mod checkpoint_mechanisms;
/// Native communication contracts and exact transport inputs.
pub mod communication;
/// Portable scalar component topology and effective parameter relationships.
pub mod component;
/// Backend-neutral distributed scheduler consensus.
pub mod consensus;
/// Portable question and result types for decision models.
pub mod decision;
/// Immutable attention, cache, adapter and score semantics for each invocation.
pub mod decoding;
/// Logical architecture and capture discovery contracts.
pub mod discovery;
/// Portable model capabilities, runtime-state accounting, and admission policy.
pub mod host_memory;
pub mod parameters;
pub mod recurrent;
/// Logical expert and routed-unit geometry.
pub mod routing;
/// Checked logical tensor extents.
pub mod tensor_shape;
pub use discovery::*;
/// Exact completion of eager work.
pub mod eager_completion;
/// Portable execution plans, capabilities, and telemetry.
pub mod execution;
/// Completed-token execution control, discovery and snapshot resource contracts.
pub mod execution_control;
/// Backend-independent generation lifecycle and output events.
pub mod generation;
/// Portable identity for ordered, prepared model input.
pub mod input;
/// Portable model-artifact inspection results.
pub mod inspection;
/// Validated portable activation and pre-dispatch routing interventions.
pub mod intervention;
/// Portable decoded-media requests and backend preparation inputs.
pub mod media;
/// Portable, explicitly requested execution observations.
pub mod observation;
/// Exact native facts for portable preparation.
pub mod preparation;
/// Backend-generic realtime token-session execution and scheduling.
pub mod realtime;
/// Typed categorical and dense realtime channel declarations.
pub mod realtime_channels;
/// Native mechanisms for realtime execution.
pub mod realtime_mechanisms;
/// Iterative token-block generation policy and tentative-output records.
pub mod refinement;
/// Weight-residency ownership, capacity, and resource planning.
pub mod residency;
/// Neutral resource identities, placement, payload and allocation-capacity bounds.
pub mod resources;
/// Portable text-run preparation status and cumulative reservation reports.
pub mod run_preparation;
/// Native token-sampling mechanisms and their exact numerical inputs.
pub mod sampling;
/// Transactional fair work scheduler.
pub mod scheduler;
/// Exact session admission and unresolved-submission ownership.
pub mod session_authority;
/// High-level speculative execution contracts and orchestration.
pub mod speculative;
/// Parallel topology and placement planning.
pub mod topology;

pub use admission::{
    admit_preparation, ArchitecturePreparationCapabilities, PreparationAdmission,
    PreparationAdmissionError, PreparationAdmissionRequest, PreparationMechanismCapabilities,
};
pub use artifact::{
    gguf_u32_metadata_values, inspect_artifact, plan_model_preparation, resolve_gguf_companions,
    validate_preparation_policy, ArtifactCompanionRole, ArtifactFormat, ArtifactInspection,
    GgufCompanionEncoding, GgufCompanionRequirement, LoadingProtocol, MaterializationRoute,
    ModelArtifact, ModelConfiguration, ModelConfigurationResolver, ModelPreparationPlan,
    PreparationPolicy, QuantizationRequest, ResidencyRequest, ResolvedModelConfiguration,
    ValidatedGguf, ValidatedGgufCompanion,
};
pub use attention::{AttentionPolicy, LayerSchedule, LayerScheduleError};
pub use automatic::{
    realize_execution_plan_drafting, realize_execution_plan_target, select_execution_plan_drafting,
    select_execution_plan_target, speculative_decoding_telemetry, AllocatorObservation,
    AllocatorTelemetry, AutomaticMemoryWorkload, AutomaticModelPlanning, AutomaticPlanRequest,
    AutomaticPlanner, AutomaticPlannerPolicy, AutomaticPlanningBackend, AutomaticPlanningError,
    BackendHardware, BoundedResidencyRequirement, CandidateAdmission, CandidateMemoryPeaks,
    DraftInspectionFor, DraftSelectionFor, DurationSeconds, ExecutionPlanBackendFactory,
    ExecutionPlanDraftAdmission, ExecutionPlanReport, ExecutionPlanTarget,
    ExecutionPlanTargetAdmission, ExecutionPlanTargetLoadError, ExecutionPlanTargetSelection,
    ExecutionTelemetry, ExpertCacheTelemetry, ExternalDraftArtifact, ExternalDraftBinding,
    ExternalDraftConstruction, HardwareBackendProfile, HardwareDeviceKind, HardwareDeviceProfile,
    HardwareMemorySemantics, HardwareProfile, ModelResourceProfile, ObservationKind, Observed,
    ParameterMaterializationWorkspace, PlanExplanation, PlanExplanationEntry, PlanExplanationLevel,
    PlanningMemoryRange, PlanningPoolPeaks, RealizedDrafting, ResidencyTelemetry,
    RetainedAutomaticPlan, SelectedExecutionPlanDrafting, SelectedExecutionPlanTarget,
    SelectedExecutionPlanTargetFor, SelectedRankResourceProfile, SpeculativeDecodingTelemetry,
    TimingTelemetry, TokenizerCompatibilityError, TokenizerCompatibilityProof, TransferTelemetry,
    AUTOMATIC_SCHEMA_VERSION,
};
pub use backend::{
    load_model, prepare_inspected_model, AutomaticPromptCacheSession, BackendDescriptor,
    BackendError, BackendFailure, BackendFailureKind, BackendProvider, BackendSession,
    BindModelSources, BoundedCompletion, BoundedCompletionOutcome, BoundedCompletionWait,
    BoundedCompletionWaitError, BoundedSubmissionOutcome, CollectiveGroupDescriptor,
    CollectiveGroupId, CollectiveScope, Completion, CompletionCancellationMode,
    ControlledTextGeneration, ControlledTextGenerationError, ControlledToken, DeviceCapabilities,
    DeviceDescriptor, DistributedCapabilities, DistributedCommitEpoch, DistributedCommitOutcome,
    DistributedCommitPhase, DistributedModelSession, DistributedSession,
    DistributedSessionDescriptor, ModelCapabilitySession, ModelLoadAdmission, ModelLoadError,
    ModelLoadOptions, ModelLoadingBackend, ModelRuntime, ModelSourcePreparation,
    MultimodalPreparationFailure, MultimodalPreparationSession, PendingTextInput,
    PrefillChunkPolicy, PreparedModel, SelectedModelBinding, SelectedModelPreparation,
    SessionCapabilities, SessionCapabilityError, SpeculativeTokenFilterController, Submission,
    SubmissionBackend, TextAdvancement, TextContinuationBoundary, TextContinuationError,
    TextContinuationIdentity, TextDriverIdentity, TextExecutionSession, TextGeneration,
    TextGenerationBackend, TextGenerationConfig, TextGenerationContinuation, TextGenerationDriver,
    TextOperationError, TextOperationKind, TextOperationOutput, TextOperationPolicyError,
    TextProgress, TextSamplingStrategy, TextSessionLifecycle, TokenFilter, TokenFilterController,
    TokenFilterError, TokenOutput, TokenSamplingDecision, ValueDescriptor,
};
pub use capability::{
    apply_admission_policy, estimate_runtime_state, estimate_runtime_state_payload_lower_bound,
    Admission, AdmissionRejection, AdmissionRequest, AdmissionResult, AllocatorCachePolicyReport,
    AllocatorCachePolicySource, AvailableMemory, CacheStateStrategy, CapabilityError,
    EstimationCompleteness, InputModalities, InputTokenCount, ModelCapabilities,
    PhysicalMemorySemantics, RuntimeStateEstimate, SlidingWindowLayerCount, StateMemoryAssumptions,
    StateMemoryLayout, StaticMemoryReport,
};
pub use execution::{
    BackendId, DevicePlan, DraftAdapterSource, DraftPlacementPlan, DraftingPlan, ExecutionPlan,
    ExecutionPlanError, ExpertCachePlan, MediaCompanionSources, PagedStatePlan, ResidencyPlan,
    WeightTransformationPlan, DEFAULT_MAX_CACHED_SHARDS, EXECUTION_PLAN_SCHEMA_VERSION,
};
pub use generation::{
    resolve_generation_config, resolve_optimistic_reuse, CheckpointGenerationConfig, FinishReason,
    GenerationCancellationToken, GenerationConfigOverrides, GenerationError, GenerationOutput,
    GenerationRequestConfig, GenerationSequence, GenerationTiming, OptimisticReuseDecision,
    ResolvedGenerationConfig, SemanticEvent, SpeculativeCancellationDisposition,
    SpeculativeCommitPlan, SpeculativeRequestId, SpeculativeRequestLifecycle,
    SpeculativeRequestStatus, SpeculativeSchedulerOptions, SpeculativeTail, TokenCommit,
    TokenTerminalSignals, VerificationRound,
};
pub use input::{
    InputExtent, InputMetadataKey, InputModality, InputPartDescriptor, InputPayloadKind,
    InputTensorIdentity, PreparedInputError, PreparedInputIdentity, PreparedInputPart,
    PreparedInputPayload, PreparedModelInput,
};
pub use inspection::{
    assemble_portable_model_inspection, finalize_realized_model_inspection,
    media_feature_readiness, record_media_projector_inspection, record_processor_inspection,
    reject_portable_artifact_inspection, ArtifactModality, ArtifactTensorEncoding, InspectionIssue,
    InspectionIssueCode, InspectionReadiness, InspectionRequirement, InspectionSeverity,
    MediaFeatureAvailability, MediaProjectorRequirement, ModelInspectionReport,
    RealizedInspectionOutcomes,
};
pub use media::{
    Audio, Media, MediaBinding, MediaRequestError, MultimodalRequest, MultimodalSegment, RgbImage,
    TokenizedMultimodalRequest, TokenizedMultimodalSegment, Video, VideoSampling,
};
pub use observation::{
    ObservationError, ObservationSelector, ObservationSet, ObservationValue, TensorObservation,
    TensorObservationData, AUDIO_PROJECTOR_OUTPUT_OBSERVATION_PATH,
    MODALITY_MERGE_OUTPUT_OBSERVATION_PATH, MODEL_LOGITS_OBSERVATION_PATH,
    PROCESSOR_OUTPUT_OBSERVATION_PATH, VISION_PROJECTOR_OUTPUT_OBSERVATION_PATH,
};
pub use realtime_channels::{
    RealtimeChannelCadence, RealtimeChannelDeclaration, RealtimeChannelError,
    RealtimeChannelFeedback, RealtimeChannelId, RealtimeChannelLayout, RealtimeChannelPayload,
};

pub use realtime::{
    RealtimeConfigError, RealtimeDecisionDiagnostics, RealtimeError, RealtimeForcedSource,
    RealtimeFrameConvention, RealtimeFrameForcing, RealtimeFrameScheduleState,
    RealtimeFrameTransition, RealtimeInputDescriptorError, RealtimeInputFrame, RealtimeOutputFrame,
    RealtimeSampling, RealtimeScheduleError, RealtimeSlotCoordinate, RealtimeSlotOccupancy,
    RealtimeSpeechConfig, RealtimeTargetDecision, RealtimeTargetSource, RealtimeTemporalSource,
    MAX_REALTIME_FRAME_DELAY,
};
pub use residency::{
    BackgroundPrefetchReport, PrefetchAdmission, PrefetchCompletion, PrefetchDemandObservation,
    PrefetchDemandResolution, PrefetchExecutionState, PrefetchStateError, PrefetchWork,
};
pub use session_authority::{
    SessionAdmission, SessionAdmissionError, SessionAuthority, SessionAuthorityError,
    SubmissionLease,
};
pub use speculative::{
    cancel_pending_verification, decide_speculative_proposal, propose_block,
    resolve_commit_and_publish, resolve_optimistic_branch, resolve_round,
    speculative_acceptance_probability, submit_verification_transaction,
    CompletedSpeculativeRequest, CompletedSpeculativeSchedule, GenerationRequestTable,
    PendingSpeculativeVerification, PreparedSpeculativeLane, ProposalDecision,
    PublishedSpeculativeResult, PublishedSpeculativeVerification, ResolvedSpeculativeRound,
    SamplingPlacement, SpeculativeAction, SpeculativeCallbackPublisher, SpeculativeCandidate,
    SpeculativeCapability, SpeculativeCommit, SpeculativeConstraint, SpeculativeContinuation,
    SpeculativeDraft, SpeculativeDraftBlock, SpeculativeDraftRandomPosition,
    SpeculativeDraftSource, SpeculativeDriverError, SpeculativeExecutionTopology,
    SpeculativeExecutor, SpeculativeGenerationBatchOutput, SpeculativeGenerationLane,
    SpeculativeGenerationOutput, SpeculativeGenerationVisitor, SpeculativeLifecycleObserver,
    SpeculativeLifecycleStage, SpeculativeOptimisticBranch, SpeculativeOutputError,
    SpeculativeOutputRuntime, SpeculativePrefill, SpeculativeProposal, SpeculativeProposalEvidence,
    SpeculativeProposalStep, SpeculativePublicationStatus, SpeculativePublisher,
    SpeculativeRandomness, SpeculativeRequest, SpeculativeSampling, SpeculativeSchedule,
    SpeculativeScheduleState, SpeculativeSchedulerStats, SpeculativeSemanticConstraint,
    SpeculativeSemanticState, SpeculativeStats, SpeculativeTelemetry,
};
pub use topology::{
    balanced_contiguous_range, ParallelAxis, ParallelCoordinates, ParallelRankTopology,
    ParallelTopology, SubgroupMembership, TopologyError, TopologyPreflightReport,
};
