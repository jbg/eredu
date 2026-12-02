//! Backend-neutral model execution contracts and algorithms.
//!
//! This crate orchestrates opaque backend-native values. It deliberately has
//! no dependency on an architecture implementation or execution backend.

#![warn(missing_docs)]
// Portable execution contracts carry the complete typed backend context.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

/// Portable automatic-plan resource sizing and telemetry projections.
pub mod automatic_support;
/// Explicit finite invocation and streaming-mechanism load policy.
pub mod bounded_execution;
/// Backend-neutral mutable-cache ownership, storage, and admission algorithms.
pub mod cache;
mod capability_estimate;
/// Bounded observation admission and collection.
pub mod capture;
pub use capability_estimate::CapabilityEstimate;
mod checkpoint_handoff;
mod checkpoint_quantization;
/// Neutral typed executable publication and native binding facts.
pub mod decision_binding;
pub mod executable_binding;
/// Expert ownership, placement and checkpoint plans for routed execution.
pub mod expert_residency;
pub use checkpoint_handoff::{
    restrict_checkpoint_handoff, validate_checkpoint_handoff, SourceHandoffError,
    SourceHandoffScope,
};

/// Opaque groups, routes, and capability contracts for distributed mechanisms.
pub mod communication;
/// Typed multimodal component graphs and residency accounting.
pub mod component;
/// Validated declarations and typed component execution adapters.
mod fixed_shape_region;
pub use fixed_shape_region::{select_with_replay, FixedShapeRegion};

mod prepared_parameter_unit;
pub use prepared_parameter_unit::PreparedParameterUnit;

pub mod component_execution;
pub use component_execution::{
    ComponentAdapter, ComponentDefinition, ComponentDefinitionError, ComponentEquations,
    ComponentKernel, ComponentParameterUse, ComponentSelection, ComponentUnit,
    EmptyParameterModule, ParallelComponentKernel, ParameterStorageId, StateSlotId,
    StatelessComponentState,
};
mod component_text;
pub use component_text::{RefinementComponentKernel, TextComponentKernel};
mod component_routed;
pub use component_routed::{ParallelRoutedComponentKernel, RoutedComponentKernel};
mod component_resources;
pub use component_resources::{
    select_complete_pinned_resources, ComponentPinnedResources, ComponentResourceAccess,
    KernelParameterModules,
};
mod component_partition;
pub use component_partition::{
    ComponentPartitionContext, PartitionComponentKernel, PipelineComponentKernel,
};
/// Exact cold component preparation and consuming placement.
pub mod prepared_component;
pub use prepared_component::{
    ComponentPreparationDeclaration, ComponentPreparationError, ComponentRecipe,
    ComponentRecipeConversion, PreparedComponent,
};
mod component_pipeline;
/// Mechanism-only selection contracts for composite model input.
pub mod composite;
/// Portable composite input admission, invocation and prefill contracts.
pub mod composite_execution;
/// Backend-neutral sequential prediction decisions and layered handoff.
pub mod decision;
/// Backend-neutral dense-stream residency telemetry.
pub mod dense;
/// Dense draws and Gumbel selection sharing the ordinary retained random stream.
pub mod dense_sampling;
/// Bounded observations of detached native work and its retained resources.
pub mod detached_resources;
/// Backend-neutral speculative-state fork, commit, and rollback ownership.
pub mod draft;
/// Logical request encoder workspace admission.
/// Portable execution-group topology and scheduling state.
pub mod execution;
mod execution_unit_preparation;
pub use execution_unit_preparation::{
    execution_unit_resource_requirements, prepare_parameter_resources,
    ExecutionUnitPreparationError, ExecutionUnitResourcePreparation,
    ExecutionUnitResourceRequirements, ParameterResourcePreparation,
    ParameterResourcePreparationError, PreparedExecutionUnitResources, PreparedParameterResources,
    SupplementaryResidencyUnit,
};
/// Statically dispatched layered architecture lifecycle and resident policy.
mod bound_layerwise_component;
/// Completed-token lifecycle, snapshot reservation and branch accounting policy.
pub mod execution_control;
pub mod execution_plan;
/// Descriptions derived from retained ordinary execution and materialization contracts.
pub mod execution_resources;
/// Reusable module construction and invocation topology.
pub mod execution_topology;
pub mod expert;
/// Backend-neutral causal-model and token-sampling contracts.
pub mod generation;
/// Backend-neutral ownership of prepared multimodal tensors.
pub mod input;
/// Explicit prepared-input copy admission.
pub mod input_transfer;
pub mod inspection;
/// Immutable intervention scheduling and evidence using the shared capture ledger.
pub mod intervention;
pub use bound_layerwise_component::{BoundLayerwiseComponent, BoundStatelessComponent};
pub mod layered;
/// Shared access to existing resident and bounded layered invocations.
pub mod layered_invocation;
pub mod layered_partition;
/// Normalized portable policy for cold model preparation.
pub mod load_request;
/// Physical storage descriptions and retention facts for reusable mechanisms.
pub mod mechanism_resources;
/// Exact mechanism capability synthesis from neutral requirements.
pub mod mechanism_synthesis;
/// Explicit media input readiness and logical request-resource policy.
pub mod media_load_request;
/// Request-specific generation-memory estimates and fit advice.
pub mod memory_estimation;
pub mod memory_forecast;
/// Architecture-declared parallel parameter semantics and local layouts.
pub mod parallel;
/// Neutral checkpoint materialization and stable parameter binding.
pub mod parameter;
/// Physical rank-local parameter-layout lowering.
pub mod parameter_layout;
mod retained_parameter_layout;
pub use retained_parameter_layout::{
    validate_retained_parameter_layout, RetainedParameterLayoutError,
};
mod parameter_selection;
pub use parameter_selection::{
    project_additional_parameter_ranges, project_parameter_selection_layout,
    ParameterSelectionLayoutError,
};
mod local_component;
pub mod parameter_operations;
/// Backend-neutral rank-local architecture ownership.
pub mod partition;
/// Rank-local graph execution over opaque communication resources.
pub mod partitioned_execution;
pub use local_component::{
    BoundLocalComponent, LocalComponentDriver, LocalComponentMechanisms, LocalComponentPolicy,
    LocalParameterRetention, PreparedLocalComponent,
};
mod exact_parameter_materialization;
mod pipeline_executor;
pub use exact_parameter_materialization::companion_catalog as packed_parameter_layout;
pub use exact_parameter_materialization::{
    exact_text_transform_targets, PreparedReplicatedParameterBindings,
};
pub use exact_parameter_materialization::{
    materialize_checkpoint_bindings, materialize_parameter_owners,
};
mod parameter_units;
pub use parameter_units::{
    bind_parameter_units, build_resident_units, component_parameter_budget,
    prepare_parameter_unit_storage, split_parameter_budgets, BindReplicatedParameterStorage,
    ComponentParameterGeometry, OrdinaryParameterInputs, ParameterUnitLayout,
    ParameterUnitMechanisms, ParameterUnitPolicy, ParameterUnitStorage,
    ParameterUnitStorageResources, PreparedUnitResidency, ReplicatedWeightOptions,
    WeightResidencyStorage,
};
/// Bounded agreement and owner publication for architecture-owned replicated transitions.
pub mod replicated_execution;
mod tensor_wave;
pub use component_pipeline::{
    validate_component_pipeline, validate_component_pipeline_ranges,
    ComponentPipelinePreparationError, PipelineBindingError,
};
pub use pipeline_executor::{
    validate_pipeline_local_agreement, BoundComponentPipeline, ComponentPipeline,
    ComponentPipelineResources, ComponentRankMechanisms, DecoderPipelineState,
    ImmutableParameterPolicy, LayeredTensorCohort, OrdinaryPipelinePartitionUnitStrategy,
    PipelineLocalAgreementError, PipelinePartitionArchitecture, PipelinePartitionExecutor,
    PipelinePartitionUnitStrategy, PreparedComponentPipeline, ResidentPipelinePartitionPass,
    UnitPolicyResidency,
};
pub use tensor_wave::{RoutedTensorDimension, RoutedTensorReduction, RoutedTensorReductions};
pub mod placement;
/// Ordinary embedded prediction invocation and storage descriptions.
pub mod prediction_resources;
/// Backend-neutral bounded background weight-prefetch execution.
pub mod prefetch;
/// Request-bounded chunked prefill through shared session advancement.
pub mod prefill;
/// Admission of optional per-prefill activation workspace.
pub mod prefill_workspace;
mod preparation_mechanisms;
/// Neutral tensor binding and observation of portable processor products.
pub mod processor_binding;
/// Request preparation buffer bounds and typed admission.
pub mod processor_resources;
/// Explicit native projection storage coverage without native handles.
mod projection_memory;
/// Atomic realtime model, schedule, sampler, and random-state transactions.
pub mod realtime;
/// Mixed categorical and dense host frame admission.
pub mod realtime_channel_ingress;
/// Channel-attributed categorical and dense completed frame outputs.
pub mod realtime_completed;
/// Exact immutable frame policy and canonical admission descriptors.
pub mod realtime_contract;
/// Complete family-blind realtime frame coordination.
pub mod realtime_executor;
/// Portable realtime input validation before opaque token materialization.
pub mod realtime_ingress;
/// Neutral delayed-frame interpretation over opaque token mechanisms.
pub mod realtime_interpreter;
pub mod realtime_mechanism_synthesis;
/// Family-blind construction of selected layered realtime models.
pub mod realtime_model;
/// Backend-neutral payload retention for delayed realtime coordinates.
pub mod realtime_payload;
/// Atomic model-state and delayed-payload-history transactions.
pub mod realtime_payload_state;
/// Family-blind realtime requirements, selection, and construction gating.
pub mod realtime_selection;
/// Backend-neutral realtime session ownership over the singular fair scheduler.
pub mod realtime_session;
/// Backend-neutral replicated-text execution and session ownership.
pub mod replicated_session;
/// Selection contracts for replicated text architectures.
pub mod replicated_text;
/// Logical request preparation, retention, and target-span assembly limits.
/// Backend-neutral immutable-weight residency declarations and orchestration.
pub mod residency;
/// Execution-order, retention and per-physical-pool resource peak composition.
pub mod resource_lifetimes;
/// Bounded all-rank readiness and lifetime accounting before text execution.
pub mod run_preparation;
/// Portable ownership and submission of a bound text executable.
pub mod text_session_driver;
pub use preparation_mechanisms::{
    select_packed_gguf_tensors, AutomaticModelFacts, BackendInspection, ExternalDraftFacts,
    ModelLoadFacts, PlanMechanismFacts, PreparationMechanismProvider,
};
/// Backend-neutral speculative request lifecycle and fair scheduling.
pub mod speculative;
/// Family-blind speculative requirements, selection, and construction gating.
pub mod speculative_selection;
/// Architecture-declared mutable state and concrete runtime realizations.
pub mod state;

mod weight_residency;

pub use automatic_support::{
    execution_unit_parameter_window_bytes, placed_source_recipe, residency_telemetry,
    selected_parameter_resources, selected_parameter_resources_for_layout,
    selected_text_bounded_requirement, BoundedResidencySizingError, SelectedParameterResources,
};
pub use bounded_execution::{
    AppendStreamLoadPolicy, BoundedExecutionPolicy, BoundedExecutionPolicyError, InvocationLimits,
    RowLookupLoadPolicy, TiledSelectionLimits,
};
pub use cache::{
    finalize_prompt_cache_shard, hash_prompt_cache_shard_payload, inspect_prompt_cache,
    prompt_cache_array_names, prompt_cache_export_allowance, prompt_cache_rank_path,
    publish_prompt_cache, resolve_prompt_cache_root, restore_prompt_cache_states,
    safe_prompt_cache_shard_path, validate_prompt_cache_manifest, CacheBlockLifecycle,
    CacheBlockStorage, CacheHostPromotion, CacheIoAdmission, CacheIoCompletionDisposition,
    CacheIoExecutionState, CacheIoExecutionStateError, CacheIoPreparation, CacheIoStartDisposition,
    CacheIoSubmission, CacheIoSubmissionOutcome, CacheIoTicket, CacheIoWorker, CacheIoWorkerError,
    CacheLayerResidencyReport, CacheLayerResidencyStats, CacheLifecycleError, CachePoolError,
    CachePoolLimits, CachePoolMembership, CachePoolReport, CachePoolReservation, CachePoolResource,
    CachePoolUsage, CacheResidencyConfigurationError, CacheResidencyPolicy, CacheResidencyPool,
    CacheResidencyReport, CacheResidencyTelemetry, CacheStorageError, CacheStoragePhase,
    DirectoryPromptCacheStore, LiveCacheDiskPolicy, LiveCachePublicationError,
    MemoryPromptCacheStore, MutableCacheTail, PagedCacheOptions, PreparedPromptCachePublication,
    PromptCachePersistenceError, PromptCachePublication, PromptCacheRestore, RetainedCacheShard,
    ReversiblePromptCachePublication, CACHE_RESIDENCY_LAYER_REPORT_LIMIT,
    MAX_PROMPT_CACHE_SHARD_HEADER_BYTES, PROMPT_CACHE_CURRENT_FILE,
    PROMPT_CACHE_GENERATIONS_DIRECTORY,
};
pub use communication::validate_communication_manifest_consensus;
pub use communication::{
    establish_communication_session, prepare_communication_realization,
    project_all_communication_manifests, project_communication_manifest,
    AgreedCommunicationSession, CommunicationManifestConsensusError, CommunicationProjectionError,
    CommunicationRealizationError, TopologyCommunicationPlan,
};
pub use component::{
    ComponentDomain, ComponentGraph, ComponentGraphError, ComponentKind, ComponentResidencyClass,
    ComponentSpec,
};
pub use composite::{
    select_composite_realization, select_processor_execution, CompositeSelectionError,
    MediaPrimitiveCapabilities, ModalityProcessorRequirements, ProcessorExecutionRequirements,
    ProcessorPrimitive, ProcessorSelectionError, ProcessorSelectionRequest,
    SelectedCompositeRealization, SelectedProcessorExecution,
};
pub use decision::{
    FullyForcedTailDecision, PredictionDirective, SequentialDecision, SequentialDecisionBoundary,
    SequentialDecisionDiagnostic, SequentialDecisionDriver, SequentialDecisionError,
    SequentialDecisionMode, SequentialDecisionPlan, SequentialDecisionPlanError,
    SequentialDecisionSource, SequentialDecisionTraversal, SequentialSamplingState,
};
pub use dense::{
    DenseCacheMetrics, DenseDiskStreamReport, DenseExecutionGroupReport, DensePassCounterSnapshot,
    DensePassReport, DenseStreamTelemetry, DenseStreamTelemetryError, DenseTierResidencyReport,
};
pub use dense_sampling::DenseSamplingError;
pub use draft::{execute_draft_group, DraftGroupExecutionError, DraftStateTransaction};
pub use execution::{
    ArchitectureExecutionLayoutError, ExecutionGraph, ExecutionGraphError, ExecutionGroupId,
    ExecutionGroupSchedule, ExecutionGroupSpec, ExecutionScheduleError, ExecutionUnitAddress,
    ExecutionUnitAddressMap, ExecutionUnitAddressMapError, ExecutionUnitLayout,
    ExecutionUnitLayoutError, ExecutionUnitLeaseAddress, ExecutionUnitStorageLocation,
    ReadyGroupState,
};
pub use execution_plan::{
    execution_plan_layer_residency, execution_plan_quantization, ExecutionPlanLoadError,
    ResidencyDiagnostics,
};
pub use expert::{
    addressable_projection_bytes, combine_routed_expert_tensor_parallel,
    combine_tensor_parallel_expert_outputs, place_addressable_bank_members,
    plan_addressable_bank_bindings, reduce_routed_expert_tensor_parallel,
    reduce_tensor_parallel_expert_output, selected_addressable_parameter_bytes,
    with_provider_unit_observer, with_resident_unit_coordinates, with_routed_unit_invocation,
    with_routed_unit_observer, AddressableBankBindingPlan, AddressableBankDistribution,
    AddressableBankFootprint, AddressableBankMember, AddressableBankMemberError,
    AddressableBankMemberPlacement, AddressableBankParameter, AddressableBankPlacementError,
    AddressableBankTask, AddressableBankTaskCache, AddressableBindingTransform,
    AddressableExpertRouteProvider, AddressableExpertRouteRequest, AddressableGatedProductBank,
    AddressableGroupedBank, ExpertRouteCombination, ExpertRouteExchange, ExpertRouteInvocation,
    ObservedExpertProvider, ObservedExpertProviderError, ParameterProvider, ProviderUnitObserver,
    ResidentExpertProvider, RoutedBankId, RoutedBankProviderError, RoutedBankProviders,
    RoutedExpertRequest, RoutedExpertTensorParallelOutput, RoutedObservationPoints,
    RoutedUnitBatch, RoutedUnitInvocation, RoutedUnitObserver, TensorParallelParameterProvider,
};
pub use expert::{
    plan_addressable_bank_residency, AddressableBankCatalog, AddressableBankCatalogError,
    AddressableBankEntry, AddressableBankEntryError, AddressableBankResidencyError,
    PreparedAddressableBankResidency,
};
pub use expert::{
    prepare_addressable_bank_quantization, AddressableBankQuantizationBindings,
    AddressableBankQuantizationError, AddressableBankTransformGroup, AddressableBankTransformPlan,
};
pub use expert::{
    select_routes_with_observer, select_routes_with_provider, with_exchanged_unit_observer,
    with_partition_unit_observer, RoutedUnitOrigin, RoutedUnitOrigins,
};
pub use expert::{
    validate_addressable_bank_selection, AddressableBankDemand, AddressableBankDemandError,
    AddressableBankPreparation, AddressableBankPreparationError, AddressableBankSelectionError,
    PreparedSelectedAddressableBank,
};
pub use generation::{
    CausalModel, ConstrainedSampler, DefaultSampler, GenerationSampler, MirostatV2Sampler, Sampler,
    SamplingConfigurationError, SpeculativeSampler,
};
pub use input::{PreparedInputCacheIdentity, PreparedInputCacheIdentityError};
pub use inspection::{
    observe_and_intervene, observe_model_logits, ActivationObserver, BorrowedActivationObserver,
    NoopObserver, RoutingDecision, RoutingObservation, TargetStateCapture, TargetStateCaptureError,
    TargetStateTap, UnitObservationBoundaries,
};
pub use layered::{
    ArchitectureGroupKind, ArchitectureGroupPlacement, ArchitectureGroupTransport,
    ArchitectureMergeDestination, ArchitectureParallelSubgroup, ArchitectureParameters,
    CompositeLayeredTraversalHook, GroupDependencies, LayeredArchitecture, LayeredForwardState,
    LayeredLocalPhase, LayeredPartitionInput, LayeredPartitionOutput, LayeredPipelineSchedule,
    LayeredPipelineScheduleError, LayeredTraversalHook, LayeredTraversalPoint, LayeredUnitAction,
    LayerwiseAcquireError, LayerwisePolicy, LayerwisePolicyForward, LayerwiseRuntime,
    LayerwiseRuntimeError, ParallelLayeredArchitecture, ParallelRoutedLayeredArchitecture,
    PartitionedLayeredArchitecture, ResidentRuntime, ResidentUnitWindow, ResidentUnitWindowError,
    ResidentUnitsError, RoutedLayeredArchitecture, StaticParameterVisitor,
    StaticParameterVisitorMut,
};
pub use layered_invocation::{LayeredInvocation, ParallelLayeredInvocation};
pub use layered_partition::{
    LayerwisePartitionConstructionError, LayerwisePartitionRuntime, LayerwisePartitionRuntimeError,
};
pub use load_request::{
    DraftingLoadRequest, NormalizedLoadRequest, NormalizedLoadRequestError, ParallelLoadRequest,
    ValidatedModelLoadRequest,
};
pub use mechanism_resources::{
    describe_mechanism_resources, MechanismResourceDescription, MechanismResourceQuery,
};
pub use mechanism_synthesis::{
    synthesize_replicated_text_capabilities, synthesize_state_capabilities, BackendMechanismFacts,
    ReplicatedTextMechanismSupport, StateLifecycleCapabilities,
};
pub use media_load_request::{MediaExecutionPolicy, MediaExecutionPolicyError, MediaLoadRequest};
pub use parallel::{
    aligned_partition_units, aligned_partition_units_with_tail, derive_transform_source_layout,
    expand_linear_format_parameter, expand_linear_format_parameter_group,
    expand_linear_format_parameter_groups, logical_parameter_group, logical_parameter_members,
    partition_chunk_range, partition_parameter_group_chunks, LocalModelLayout, LocalTensorLayout,
    MemberSharding, ParallelModelInfo, ParallelPlanError, ParameterGroupSpec, ParameterMemberSpec,
    ParameterRole, PartitionUnitAssignment, ShardingPolicy, TensorPlacement,
};
pub use parameter::{
    apply_parameter_storage_layouts, bind_materialized_unit, bind_materialized_unit_excluding,
    bind_module_recipe_subset, bindings_from_recipe_set, build_exact_replicated_text_bindings,
    build_module_binding_plan, materialize_bindings, materialize_selected_bindings,
    prepare_resource_bindings, resident_parameter_values, select_bindings,
    select_parameter_bank_recipes, select_parameter_recipe, BindingPlan, BindingPlanError,
    MaterializedUnit, ModuleBindingPlan, ModuleBindingPlanError, ParameterBankRecipes,
    ParameterBatchBudget, ParameterOrchestrationError, ParameterResourceRecipes, PlannedBinding,
    PreparedParameterRecipes, RecipeBindingError, SelectedBindingPlan,
};
pub use parameter_acquisition::{
    local_parameter_acquisition_units, order_parameter_acquisition_units,
    parameter_acquisition_units, partition_parameter_acquisition_bindings,
    ParameterAcquisitionError, ParameterAcquisitionUnit,
};
pub use parameter_layout::{
    balanced_parameter_group_range, balanced_parameter_group_range_if_present,
    derive_partitioned_group_layout, derive_partitioned_local_layout,
    derive_partitioned_transform_source_layout, logical_parameter_group_range,
    prepare_transform_source_layout, retained_partition_layout, validate_parameter_layout,
    validate_tensor_parallel_layout, validate_transform_parameter_space, ParameterGroupSelection,
    TensorParallelLayoutError, TransformSourceLayoutError,
};
pub use partition::{
    validate_boundary_tensor_count, ArchitectureBoundary, ArchitectureBoundaryError,
    ArchitectureBoundaryValue, ArchitectureParameterDescription, ArchitectureParameterError,
    ArchitecturePartition, ArchitecturePartitionError, BoundaryTensorDimension, BoundaryTensorSpec,
    BoundaryWireSchema, LayeredPartitionBeginError, LayeredPartitionDriver, LayeredPartitionError,
    NoAuxiliaryBoundary, NoAuxiliaryBoundarySchema, OwnedParameterGroupSpec, ParameterGroupOwner,
    PartitionGroup, PartitionOwnership, PartitionState, PipelineWireContract,
    ResolvedBoundaryTensorSpec, ResolvedBoundaryWireSchema, TransformParameterOwnershipError,
};
pub use partitioned_execution::{
    DistributedExecutionPhase, LayerwiseTraversalPartitionExecutor, LayerwiseTraversalRuntime,
    NoBoundaryTransport, NoCommitAgreement, NoOutputPublisher, OpaqueBoundaryTransport,
    OpaqueCommitAgreement, OpaqueFailureAgreement, OpaqueOutputPublisher, PartitionBoundaryRoute,
    PartitionBoundaryTransport, PartitionCommitAgreement, PartitionCommunication,
    PartitionExecutionError, PartitionOutputAuthority, PartitionOutputPublication,
    PartitionOutputPublisher, PartitionedExecutionPlan, PartitionedGroupExecutor,
    PartitionedTextExecution, PartitionedTextRuntime, PartitionedTraversalError,
    PartitionedTraversalResult, ReceivedPartitionBoundary,
};
pub use placement::{
    place_addressable_member_bindings, place_weight_bindings, placement_selection,
    BindingPlacementError, PlacementPlan, PlacementPlanError, PlacementRank,
    ResolvedTensorPlacement, TensorSlice,
};
pub use prefetch::{BackgroundPrefetchWorker, BackgroundPrefetchWorkerError};
pub use realtime::{
    RealtimeCompletionAttachmentError, RealtimeFrameExecutionError, RealtimeFrameTransition,
    RealtimeGenerationBranch, RealtimeGenerationContract, RealtimeGenerationState,
    RealtimeGenerationTransactionError, RealtimeRandomStateTransactionError, RealtimeScheduleState,
    RealtimeSnapshotError,
};
pub use realtime_channel_ingress::{
    validate_completed_realtime_host_frame, RealtimeChannelIngressError, RealtimeChannelValues,
    RealtimeHostChannelValues, ValidatedRealtimeChannels, ValidatedRealtimeFrameInput,
};
pub use realtime_completed::{
    CompletedRealtimeFrame, RealtimeCompletedFrameError, RealtimeFrameChannel,
};
pub use realtime_contract::{
    RealtimeFrameContract, RealtimeFrameContractError, RealtimeScheduleDescriptor,
};
pub use realtime_executor::{
    execute_realtime_frame, submit_realtime_output, MappedRealtimeFrameHostObserver,
    PreparedRealtimeFrameExecutor, PrepublicationRealtimeFrame, RealtimeCompletionMechanism,
    RealtimeDecisionExecution, RealtimeFrameCoordinatorError, RealtimeFrameHostObserver,
    RealtimeFramePlan, RealtimeFrameResources, RealtimeHostOutputMappingError,
    RealtimeHostOutputProjection, RealtimeHostOutputUnavailable, RealtimeOutputSubmissionError,
    RealtimePrepublicationError, SubmittedRealtimeFrame,
};
pub use realtime_ingress::{
    MaterializedRealtimeInput, RealtimeIngressContract, RealtimeIngressError, RealtimePayloadKind,
    RealtimeTokenKind, ValidatedRealtimeInput,
};
pub use realtime_interpreter::{
    complete_realtime_frame, prepare_realtime_frame, PreparedRealtimeFrame,
    RealtimeFrameInterpretationError,
};
pub use realtime_mechanism_synthesis::{
    synthesize_realtime_capabilities, RealtimeLoadSupport, RealtimeMechanismFacts,
    RealtimeMechanismSupport,
};
pub use realtime_model::{
    construct_realtime_execution, ConstructedRealtimeExecution, PreparedRealtimeBinding,
    PreparedRealtimeModelContract, RealtimeArchitectureConstructionIdentity,
    RealtimeArchitectureIdentity, RealtimeLayerwiseRuntime, RealtimeMaterializationComponent,
    RealtimeMaterializationTask, RealtimeModelConstructionError,
    RealtimeModelConstructionMechanisms, RealtimeModelContractError, RealtimeTensorResources,
    UnitResidencyTelemetry,
};
pub use realtime_payload::{
    RealtimePayloadContract, RealtimePayloadContractError, RealtimePayloadEnvelope,
    RealtimePayloadGeneration, RealtimePayloadHistory, RealtimePayloadHistoryError,
    RealtimePayloadOwnerIdentity,
};
pub use realtime_payload_state::{
    RealtimePayloadBranch, RealtimePayloadState, RealtimePayloadStateTransactionError,
};
pub use realtime_selection::{
    select_and_prepare_realtime_realization, select_realtime_realization,
    ConstructedRealtimeResources, PreparedRealtimeRealization, RealtimeArchitectureProof,
    RealtimeArchitectureRequirements, RealtimeContractError, RealtimeExecutionRequirements,
    RealtimeIdentity, RealtimeMechanism, RealtimeMechanismCapabilities,
    RealtimeMechanismRequirements, RealtimeObservationRequirements, RealtimePreparationError,
    RealtimeSelectionError, RealtimeSelectionIssue, RealtimeSelectionRequest,
    RealtimeTopologyPolicy, RealtimeWeightComponentRequirement, RealtimeWeightComponentRole,
    RealtimeWeightLoweringRequirement, SelectedRealtimeRealization,
    SelectedRealtimeStateComponentRealization, SelectedRealtimeStateRealization,
};
pub use realtime_session::{
    RealtimeHistoryGeneration, RealtimeModelOwnerIdentity, RealtimeModelSessionIdentity,
    RealtimeSamplingReplacementError, RealtimeSamplingUpdateError, RealtimeSessionBranch,
    RealtimeSessionError, RealtimeSessionExecutionError, RealtimeSessionIncarnation,
    RealtimeSessionInput, RealtimeSessionScheduler, RealtimeSessionState,
    RealtimeSessionTransactionError, ReleasedRealtimeSession,
};
pub use replicated_session::{
    construct_replicated_text_session, construct_replicated_text_session_with_execution,
    construct_replicated_text_session_with_runtime, prepare_block_refinement_contract,
    prepare_default_partitioned_runtime, prepare_layered_text_contract,
    prepare_layered_text_contract_with_addressable_parameters, prepare_partitioned_session_runtime,
    prepare_partitioned_session_runtime_with_exclusions, prepare_replicated_text_contract,
    prepare_replicated_text_contract_with_addressable_parameters, DirectReplicatedTextExecution,
    DistributedSessionCheckpoint, DistributedStateCheckpoint, ForwardCaptureBundle,
    ForwardCaptureSlot, PartitionedRuntimeConstructionError, PartitionedSessionFactoryInput,
    PartitionedSessionPreparationError, PartitionedUnitScope, PredictionTargetOperation,
    PredictionTargetTransport, PredictionTensorAssembly, PredictionTensorAssemblyPlan,
    PredictionTensorSource, PreparedPartitionedRuntimeComponents,
    PreparedPartitionedSessionRuntime, PreparedReplicatedTextContract,
    ReplicatedRuntimeExecutionStrategy, ReplicatedTextExecutionStrategy, ReplicatedTextInvocation,
    ReplicatedTextRuntime, ReplicatedTextSession, ReplicatedTextSessionCheckpoint,
    ReplicatedTextSessionError, ReplicatedTextSessionMechanisms, ReplicatedTextSessionReport,
    RoutedReplicatedTextExecution, SessionStateRealization,
};
pub use replicated_text::{
    group_replicated_text_transform_tasks, locally_materialized_replicated_text_outputs,
    partition_selected_replicated_text_materialization_tasks,
    partitioned_replicated_text_materialization_tasks,
    plan_local_replicated_text_materialization_tasks, plan_replicated_text_materialization_tasks,
    replicated_text_materialization_tasks, select_replicated_text_realization,
    select_state_realization, selected_materialization_task_bytes,
    validate_executable_component_projection, AddressableStorageCapabilities,
    AddressableStorageTiers, BackendMechanismCapabilities, GroupedOperationRequirement,
    ParameterTransformConstraint, ParameterTransformTarget, ReplicatedTextArchitecture,
    ReplicatedTextContractError, ReplicatedTextMaterializationPartitionPlan,
    ReplicatedTextMaterializationTask, ReplicatedTextOutputCompanion,
    ReplicatedTextOutputSelection, ReplicatedTextParameterOwner, ReplicatedTextParameterPresence,
    ReplicatedTextParameterRequirement, ReplicatedTextParameterRole, ReplicatedTextPhysicalSource,
    ReplicatedTextRequirements, ReplicatedTextSelectionError, ReplicatedTextSelectionRequest,
    ReplicatedTextStateAccess, ReplicatedTextTransformGroup, SelectedParameterRealization,
    SelectedReplicatedTextRealization, SelectedStateComponentRealization, SelectedStateRealization,
    StateComponentMechanism, StateComponentPlacement, StateMechanismCapabilities,
    StateRealizationRequirements, StateStorageDtype, WeightLoweringCapability,
    WeightLoweringDescriptor, WeightLoweringKind, WeightResidencyMechanism,
};
pub use residency::{
    DeviceLayerWindow, ResidencyAcquisition, ResidencyController, ResidencyControllerError,
    ResidencyReport, ResidencyTransfer, ResidencyTransferOwner, ResidencyWindowError,
    ResidencyWindowManager, ResidentLayerGroup, ResidentLayerGroupReport,
    ResidentParameterConversion, ResidentParameterConversionBinding, RowResidencyRange,
};
pub use speculative::{RunSpeculativeGeneration, SpeculativeScheduler};
pub use speculative_selection::{
    select_and_prepare_speculative_realization,
    select_and_prepare_speculative_realization_observed, select_speculative_realization,
    ConstructedSpeculativeResources, PreparedSpeculativeRealization, SelectedSpeculativeCompletion,
    SelectedSpeculativePlacement, SelectedSpeculativeRealization, SelectedSpeculativeSampling,
    SelectedSpeculativeState, SpeculativeArchitectureCompatibilityProof, SpeculativeCaptureEntry,
    SpeculativeCaptureEnvelope, SpeculativeCaptureError, SpeculativeCaptureMetadata,
    SpeculativeCaptureSchema, SpeculativeContractError, SpeculativeIdentity,
    SpeculativeLaneIdentity, SpeculativeMechanism, SpeculativeMechanismCapabilities,
    SpeculativeMechanismRequirements, SpeculativePlacementRequest, SpeculativePreparationError,
    SpeculativeRealizationRequirements, SpeculativeSelectionError, SpeculativeSelectionRequest,
    SpeculativeStateCacheIdentityIngredients, SpeculativeStrategyClass,
    SpeculativeStrategyRequirements,
};
pub use state::{
    realize_architecture_state, ArchitectureStateFactory, ArchitectureStatePartitionError,
    ArchitectureStatePartitionPlan, ArchitectureStatePartitionRule, ArchitectureStatePlacement,
    ArchitectureStateRealizationError, DeviceState, LayerRuntimeState, ModelStateIdentity,
    ResettableRuntimeLayerState, ResettableRuntimeState, RuntimeLayerState, RuntimeState,
    RuntimeStateComponents, StateError, StateLayout, StatePartitionPacking, StateSegmentId,
    StateSegmentLifetime, StateSegmentSpec, DEFAULT_STATE_SEGMENT_ID,
};
pub use weight_residency::{
    AuxiliaryModuleResidency, AuxiliaryWeightRequirements, DenseDiskStreamLoadOptions,
    DenseTransferSchedule, DenseTransferScheduleError, DenseTransferStep, ExecutionResidency,
    ExpertPass, LayerWeightResidency, LayerwiseLoadOptions, LayerwiseModelMetadata,
    OrdinaryWeightResidency, ParameterBankAccess, ParameterBankKey, ParameterBankLoadOptions,
    ParameterBankResidency, PreparedStaticUnit, StaticUnitBindings, WeightResidency,
    WeightResidencyPolicyError, DENSE_TRANSFER_WINDOW,
};

/// Generic calibrated target workspace composition from ordinary module topology.
pub mod workspace_resources;

mod parameter_acquisition;
mod parameter_bank;
mod parameter_coordinates;
pub use parameter_coordinates::{
    derive_parameter_coordinates, derive_parameter_member_layout,
    derive_rank_parameter_member_layout, ParameterPartitionLayout,
};
mod materialization_index;
pub use materialization_index::{MaterializationTaskIndex, MaterializationTaskIndexError};
mod pipeline_rank;
pub use pipeline_rank::{
    PipelineGroupOwnership, PipelineRankBindingError, PipelineRankError, PipelineRankProjection,
};
mod pipeline_boundaries;
pub use pipeline_boundaries::{PipelineBoundaries, PipelineBoundary, PipelineSequenceExtent};
mod pipeline_placement;
pub use pipeline_placement::{
    balanced_pipeline_ranges, PipelinePlacementError, PipelinePlacementPlan, PipelineRoute,
};
mod parameter_members;
pub use parameter_bank::{ParameterBank, ParameterBankAcquisition};
pub use parameter_members::{
    resolve_parameter_member, ParameterMemberIndex, ResolvedParameterMember,
};

/// Bounded row-addressable parameter lookup.
pub mod row_lookup;
pub use row_lookup::{
    BoundedRowLookup, NoRowLookups, PreparedRowLookup, PreparedRowLookups, PreparedRowScale,
    RowBankDemand, RowEncoding, RowLookupBank, RowLookupDescriptor, RowLookupDescriptors,
    RowLookupError, RowLookupLimits, RowLookupMechanismSupport, RowLookupProvider,
    RowLookupProviders, RowLookupRequirements, RowLookupSelectionError, RowLookupSpec,
    RowLookupWorkspace, RowScaleDescriptor, RowScaleSource, SelectedRowLookupPlans,
    SelectedRowLookupRequirements, SelectedRowLookups, TensorParallelRowLookup,
};

mod parameter_providers;
pub use parameter_providers::ParameterProviders;

/// Exact original token identity and visibility through shared request preparation.
pub mod token_input;
pub use token_input::{OriginalTokenIds, TokenInputError, TokenVisibility};

/// Bounded integer state through ordinary fixed-component lifecycle contracts.
pub mod integer_history;
pub use integer_history::{IntegerHistoryError, IntegerHistorySpec};

pub mod append_stream;
pub use append_stream::{
    append_stream_allowances, resolve_append_stream_allocations, validate_append_stream_layout,
    AppendStreamAllowances, ResidentAppendStream, RuntimeAppendStreams,
};

mod unit_policy_view;
pub use unit_policy_view::{
    ProjectedUnitLease, UnitPolicyView, UnitPolicyViewError, UnitProjection,
};

mod vocabulary_module;
pub use vocabulary_module::VocabularyModulePlacement;

mod realtime_execution;
pub use realtime_execution::{InstalledRealtimeExecution, SharedRealtimeExecution};
mod realtime_joint_state;
mod realtime_mechanisms;
pub use realtime_joint_state::{
    JointRealtimeBranch, JointRealtimeState, JointStateError, RealtimeCopyLimits,
};
pub use realtime_mechanisms::{
    bind_prepared_realtime, submit_categorical_realtime_frame, submit_speech_realtime_frame,
    BeginRealtimeSubmission, CategoricalFrameBranch, CategoricalRealtimeExecution,
    CategoricalRealtimeFrame, CategoricalRealtimeStateFor, RealtimeBackendFactory,
    RealtimeChannelObservationError, RealtimeChannelObserver, RealtimeHostFrame,
    SpeechRealtimeMechanisms, SpeechRealtimeState, SpeechRealtimeStateBranch,
    SpeechRealtimeSubmissionBranch,
};
mod realtime_startup;
pub use realtime_startup::{CategoricalRealtimeState, RealtimeGraphMechanisms};

/// Mutable prediction-only state with contiguous architecture-ordered layers.
///
/// This is deliberately narrower than a backend's complete model-state API:
/// embedded extensions only need the ordered layer slice selected by the
/// architecture when it constructed the extension.
pub trait PredictionModelState<B>: Clone + crate::RuntimeState<B>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::GroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
{
    /// Concrete state consumed by an embedded prediction unit.
    type LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_nn::AuxiliaryConvolutionState<B::Tensor>
        + crate::RuntimeStateComponents<B>;

    /// Borrows prediction layers in the architecture-declared execution order.
    fn prediction_layers_mut(&mut self) -> &mut [Self::LayerState];
}

/// Shared traversal for vision encoders and projectors.
pub mod vision_traversal;
