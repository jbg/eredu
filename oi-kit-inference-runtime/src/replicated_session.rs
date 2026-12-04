//! Backend-neutral replicated-text execution and session ownership.

#![allow(clippy::type_complexity)]

use crate::bounded_execution::units::{BindBoundedPolicy, BindResidentPolicy};

use oi_kit_inference_core::SubmissionBackend;

use std::{
    collections::{BTreeMap, BTreeSet},
    marker::PhantomData,
    path::Path,
};

use oi_kit_inference_core::cache::{
    validate_prompt_cache_model_identity, PromptCacheDescriptor, PromptCacheError,
    PromptCacheManifest, PromptCacheModelIdentity, PromptCacheOptions, PromptCacheStoreError,
    PromptCacheTopology,
};
use oi_kit_inference_core::{
    DistributedCommitEpoch, DistributedCommitOutcome, DistributedCommitPhase,
};
use oi_kit_inference_nn::{ClassifiedError, NeuralBackend, Tensor};

pub(crate) mod capture_bundle;
mod composite;
pub use composite::{CompositePrompt, CompositeTextInvocation};
mod control;
mod installed_parameters;
pub use installed_parameters::PredictionModuleParameters;
mod prediction;
pub(crate) mod prompt_cache;
mod state_snapshot_memory;
mod target_transport;
pub use capture_bundle::{ForwardCaptureBundle, ForwardCaptureSlot};
mod state_binding;
pub use state_binding::TextStateStorage;

pub use control::{
    ReplicatedTextControlState, ReplicatedTextSnapshotMechanisms, ReplicatedTextSnapshotPrimitives,
};
pub use prediction::{finish_prediction_state_operation, PredictionStateRecoveryFailure};
pub use prompt_cache::{PromptCacheInput, TextPromptCache};

pub use state_snapshot_memory::StateSnapshotMemoryCosts;
pub use target_transport::{
    PredictionTargetTransport, PredictionTensorAssembly, PredictionTensorAssemblyPlan,
    PredictionTensorSource,
};

use crate::{
    observe_model_logits, partitioned_replicated_text_materialization_tasks,
    replicated_text_materialization_tasks, ActivationObserver, ArchitecturePartition,
    ExecutionResidency, ExpertPass, LayerWeightResidency, LayeredArchitecture, LayerwisePolicy,
    LayerwiseRuntime, LayerwiseRuntimeError, ParameterGroupOwner, ParameterProvider,
    PartitionState, PreparedInputCacheIdentity, ReplicatedTextArchitecture,
    ReplicatedTextMaterializationTask, ReplicatedTextOutputCompanion,
    ReplicatedTextOutputSelection, ReplicatedTextParameterPresence, RoutedLayeredArchitecture,
    RuntimeState, SelectedReplicatedTextRealization, SelectedStateRealization, StateError,
};
use oi_kit_inference_core::communication::CommunicationManifest;

use crate::parameter_operations::LayeredParameterOwner;

pub use oi_kit_inference_core::capability::ParameterMemoryFacts;

/// Portable state lifecycle used by a replicated text session.
pub trait ReplicatedTextState<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
{
    /// Concrete mutable-state realization paired with the architecture.
    type State: RuntimeState<B>;

    /// Rollback checkpoint owned by the portable state realization.
    type StateCheckpoint;

    /// Mutable-state observations.
    type StateReport;

    /// Classified failure from the session mechanisms.
    type Error: ClassifiedError;

    /// Preserves a portable failure and its source at the session boundary.
    fn parameter_storage_error(error: oi_kit_inference_core::BackendFailure) -> Self::Error;

    /// Portable cache owner accepted by state allocation.
    type LiveCache: crate::cache::live::SelectedLiveCache;

    /// Allocates the selected native components around the supplied cache.
    fn allocate_state(
        &mut self,
        selected: &crate::state::StateAllocation<'_>,
        cache: Option<Self::LiveCache>,
        rank: Option<oi_kit_inference_core::cache::CacheRankIdentity>,
        global_layer_start: usize,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<Self::State, Self::Error>;

    /// Creates an explicit state-free rank without allocating mutable state slots.
    fn realize_stateless_state(&mut self) -> Option<Self::State> {
        None
    }

    /// Captures an opaque checkpoint of every live state component.
    fn checkpoint_state(
        &mut self,
        state: &Self::State,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<Self::StateCheckpoint, Self::Error>;

    /// Restores every component from an opaque checkpoint.
    fn restore_state(
        &mut self,
        state: &mut Self::State,
        checkpoint: Self::StateCheckpoint,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), Self::Error>;

    /// Forks canonical state for one independently advanceable prediction lane.
    ///
    /// The default composes ordinary realization and checkpoint restoration.
    /// A state owner with a cache transaction identity forks its content into
    /// an independent identity and keeps cross-session restore validation.
    fn fork_prediction_target_state(
        &mut self,
        state: &Self::State,
        selected: &SelectedStateRealization,
        identity: Option<&PromptCacheModelIdentity>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<Self::State, Self::Error> {
        let checkpoint = self.checkpoint_state(state, context)?;
        let mut fork = realize_live_state(self, selected, identity, context)?;
        self.restore_state(&mut fork, checkpoint, context)?;
        Ok(fork)
    }

    /// Portable page and fixed-state restore for this backend's storage resources.
    type CacheRestore: crate::cache::live::RestoreCache<
        <<B as NeuralBackend>::Tensor as Tensor>::Context,
    >;

    /// Installs the restored resources under the already validated placement and frontiers.
    fn install_restored_cache(
        &mut self,
        restored: <Self::CacheRestore as crate::cache::live::RestoreCache<
            <<B as NeuralBackend>::Tensor as Tensor>::Context,
        >>::Restored,
        rank: Option<oi_kit_inference_core::cache::CacheRankIdentity>,
        global_layer_start: usize,
        prefix: i32,
        layer_frontiers: &[i32],
        selected: &crate::state::StateAllocation<'_>,
    ) -> Result<Self::State, Self::Error>;

    /// Stable export inventory and exact native transfer operations.
    type CacheExport: oi_kit_inference_core::cache::mechanisms::PromptCacheExport;

    /// Finalizes native page tails and exposes the selected export inventory.
    fn cache_export(
        &mut self,
        state: &mut Self::State,
        descriptor: &PromptCacheDescriptor,
        layer_frontiers: &[i32],
    ) -> Result<Self::CacheExport, Self::Error>;

    /// Publishes an admitted local cache backed by contiguous native state.
    fn publish_resident_cache(
        &self,
        _state: &mut Self::State,
        _store: &dyn oi_kit_inference_core::cache::PromptCacheStore,
        _descriptor: PromptCacheDescriptor,
        _prefix: &[u32],
        _options: &PromptCacheOptions,
        _context: &B::Executor,
    ) -> Result<PromptCacheManifest, Self::Error> {
        Err(Self::parameter_storage_error(
            oi_kit_inference_core::BackendFailure::new(
                oi_kit_inference_core::BackendFailureKind::Unsupported,
                std::io::Error::other("resident prompt-cache state is unavailable"),
            ),
        ))
    }

    /// Installs an admitted local cache into a candidate contiguous state.
    fn install_resident_cache(
        &self,
        _state: &mut Self::State,
        _restore: &crate::PromptCacheRestore<'_>,
        _frontiers: &[i32],
        _context: &B::Executor,
    ) -> Result<(), Self::Error> {
        Err(Self::parameter_storage_error(
            oi_kit_inference_core::BackendFailure::new(
                oi_kit_inference_core::BackendFailureKind::Unsupported,
                std::io::Error::other("resident prompt-cache state is unavailable"),
            ),
        ))
    }

    /// Borrows the exact mutable-state tensor roots for completion.
    fn state_roots(state: &Self::State) -> Vec<&B::Tensor>;

    /// Reports the realized mutable-state storage.
    fn state_report(&self, state: &Self::State) -> Result<Self::StateReport, Self::Error>;
}

/// Exact parameter, tensor, and completion mechanisms used by replicated text.
pub trait ReplicatedTextPrimitives<B>: ReplicatedTextState<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
{
    /// Initialized parameter storage with its retained pins.
    type UnitStorage;

    /// Residency authority shared with supplementary weight owners.
    type WeightStorage: crate::WeightResidencyStorage;

    /// Binding for the exact prepared source and retained native allocation mechanisms.
    type UnitBinding<'a>: crate::BindReplicatedParameterStorage<
        B,
        Storage = Self::UnitStorage,
        WeightStorage = Self::WeightStorage,
    >
    where
        Self: 'a;

    /// Transfers the exact source bindings to portable residency construction.
    fn take_parameter_storage(&mut self) -> Result<Self::UnitBinding<'_>, Self::Error>;

    /// Observes backend allocation and available-memory facts without submitting work.
    fn parameter_memory_facts(&self) -> Result<Option<ParameterMemoryFacts>, Self::Error> {
        Ok(None)
    }

    /// Optional parameter facts from storage supplied already bound by the caller.
    fn prebound_materialization_report(
        &mut self,
    ) -> Result<
        Option<oi_kit_inference_checkpoint::quantization::WeightMaterializationReport>,
        Self::Error,
    > {
        Ok(None)
    }

    /// Backend facts for exact parameter encodings.
    type Parameters: oi_kit_inference_core::checkpoint_mechanisms::ExactParameterMaterializer<B>;

    /// Supplies the retained checkpoint when parameters require binding.
    /// A session whose parameters are already realized supplies no source.
    fn parameter_source(
        &self,
    ) -> Option<oi_kit_inference_checkpoint::store::SharedCheckpointSource>;

    /// Observes the plan when parameters arrived already bound.
    fn observe_prebound_parameter_tasks(
        &mut self,
        _partition: &crate::ReplicatedTextMaterializationPartitionPlan,
        _tasks: &[ReplicatedTextMaterializationTask],
    ) {
    }

    /// Applies one neutral sequence-axis index to a complete architecture output.
    fn index_text_output(
        &mut self,
        output: B::Tensor,
        sequence_index: i32,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Retains final output and the supplied roots through exact completion.
    fn complete(
        &mut self,
        output: &B::Tensor,
        state_roots: &[&B::Tensor],
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), Self::Error>;
}

fn realize_live_state<B, M>(
    mechanisms: &mut M,
    selected: &SelectedStateRealization,
    identity: Option<&PromptCacheModelIdentity>,
    context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
) -> Result<M::State, M::Error>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextState<B> + ?Sized,
{
    realize_live_state_at(
        mechanisms,
        selected,
        identity.and_then(|identity| identity.topology().cache_rank_identity()),
        identity.map_or(0, PromptCacheModelIdentity::global_layer_start),
        context,
    )
}

fn realize_live_state_at<B, M>(
    mechanisms: &mut M,
    selected: &SelectedStateRealization,
    rank: Option<oi_kit_inference_core::cache::CacheRankIdentity>,
    global_layer_start: usize,
    context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
) -> Result<M::State, M::Error>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextState<B> + ?Sized,
{
    use crate::cache::live::SelectedLiveCache;
    let allocation = selected.allocation().map_err(M::parameter_storage_error)?;
    let cache = M::LiveCache::open(selected).map_err(M::parameter_storage_error)?;
    mechanisms.allocate_state(&allocation, cache, rank, global_layer_start, context)
}

/// Portable policy composed with native text state and weight mechanisms.
pub trait ReplicatedTextSessionMechanisms<A, B>: ReplicatedTextPrimitives<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    A: LayeredArchitecture<B, Self::State>,
{
    /// Shared failure type for resident and bounded runtime policies.
    type PolicyError: ClassifiedError;
    /// Concrete policy that owns fully resident bound units.
    type ResidentPolicy: LayerwisePolicy<B, A::Unit, Error = Self::PolicyError>
        + BindResidentPolicy<B, A::Unit, Self::UnitStorage>;
    /// Concrete policy used for host-windowed or disk-streamed traversal.
    type BoundedPolicy: LayerwisePolicy<B, A::Unit, Error = Self::PolicyError>
        + BindBoundedPolicy<A::Unit, Self::UnitStorage>;
}

/// Portable binding for independently executable parameter units.
pub trait ReplicatedUnitBinding<B, U>: ReplicatedTextPrimitives<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
{
    /// Failure during resident or bounded traversal.
    type PolicyError: ClassifiedError;
    /// Policy composed from the supplied native unit and storage operations.
    type Policy: LayerwisePolicy<B, U, Error = Self::PolicyError>
        + BindResidentPolicy<B, U, Self::UnitStorage>
        + BindBoundedPolicy<U, Self::UnitStorage>;
}

impl<B, U, N> ReplicatedUnitBinding<B, U> for N
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    N: ReplicatedTextPrimitives<B, UnitStorage = crate::ParameterUnitStorage<B, N>>
        + oi_kit_inference_core::checkpoint_mechanisms::unit_binding::ParameterStorageBinding<B>,
    U: 'static,
    N::UnitOperations: oi_kit_inference_core::residency::NativeResidentUnits<
        B,
        <N::ResidencyMechanisms as oi_kit_inference_core::residency::ResidencyStorageMechanisms>::Transfer,
    >,
    crate::ParameterUnitPolicy<B, U, N>: LayerwisePolicy<B, U>
        + BindResidentPolicy<B, U, N::UnitStorage>
        + BindBoundedPolicy<U, N::UnitStorage>,
{
    type PolicyError = <crate::ParameterUnitPolicy<B, U, N> as LayerwisePolicy<B, U>>::Error;
    type Policy = crate::ParameterUnitPolicy<B, U, N>;
}

impl<A, B, N, S> ReplicatedTextSessionMechanisms<A, B> for N
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    A: LayeredArchitecture<B, S>,
    S: crate::LayerRuntimeState<B>,
    N: ReplicatedUnitBinding<B, A::Unit, State = S>,
{
    type PolicyError = <N as ReplicatedUnitBinding<B, A::Unit>>::PolicyError;
    type ResidentPolicy = <N as ReplicatedUnitBinding<B, A::Unit>>::Policy;
    type BoundedPolicy = <N as ReplicatedUnitBinding<B, A::Unit>>::Policy;
}

/// One typed adapter-owned operation over the authoritative prediction target.
///
/// Implementations may execute prediction-only units against target-owned static modules and the
/// currently installed lane state. They cannot replace the target architecture or take ownership
/// of its ordinary prefill/decode lifecycle.
pub trait PredictionTargetOperation<A, B, S>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
{
    /// Operation result retained by the prediction adapter.
    type Output;

    /// Executes against the exact architecture and mutable state owned by the neutral session.
    fn apply(
        self,
        architecture: &mut A,
        state: &mut S,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Output, A::Error>;

    /// Executes through the selected bounded session transport when an operation
    /// needs static values owned by other pipeline partitions. The default keeps
    /// ordinary local prediction operations on their existing path.
    fn apply_with_transport<T: PredictionTargetTransport<B>>(
        self,
        architecture: &mut A,
        state: &mut S,
        parallel: Option<&B::ParallelContext>,
        _transport: &mut T,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Output, A::Error>
    where
        Self: Sized,
    {
        self.apply(architecture, state, parallel, context)
    }
}

/// Resident or bounded execution selected before construction.
enum ReplicatedTextRuntimeKind<A, B, S, R, P>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
{
    /// Every architecture unit remains resident.
    Resident(Box<LayerwiseRuntime<A, B, S, R>>),
    /// Units are acquired through a bounded backend policy.
    Bounded(Box<LayerwiseRuntime<A, B, S, P>>),
}

/// Resident or bounded layered runtime paired before session construction.
///
/// The wrapper lets additive execution strategies reuse one text-session
/// lifecycle without exposing the selected runtime branch or permitting a
/// backend to reconstruct it.
pub struct ReplicatedTextRuntime<A, B, S, R, P>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
{
    kind: ReplicatedTextRuntimeKind<A, B, S, R, P>,
}

impl<A, B, S, R, P> ReplicatedTextRuntime<A, B, S, R, P>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
    fn set_last_text_output_only(&mut self, enabled: bool) {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => {
                runtime.set_last_text_output_only(enabled)
            }
            ReplicatedTextRuntimeKind::Bounded(runtime) => {
                runtime.set_last_text_output_only(enabled)
            }
        }
    }

    fn with_parameter_slots(
        &mut self,
        location: &crate::parameter_operations::PreparedParameterLocation,
        operation: &mut crate::parameter_operations::ParameterSlotOperation<
            '_,
            B::Tensor,
            R::Error,
        >,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, crate::LayerwiseAcquireError<A::Error, R::Error>> {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => {
                runtime.with_parameter_slots(location, operation, context)
            }
            ReplicatedTextRuntimeKind::Bounded(runtime) => {
                runtime.with_parameter_slots(location, operation, context)
            }
        }
    }

    fn publish_parameter_replacements(
        &mut self,
        values: &BTreeMap<String, B::Tensor>,
        active: bool,
    ) -> Result<bool, R::Error> {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => {
                runtime.publish_parameter_replacements(values, active)
            }
            ReplicatedTextRuntimeKind::Bounded(runtime) => {
                runtime.publish_parameter_replacements(values, active)
            }
        }
    }

    fn visit_loaded_parameters(
        &mut self,
        visitor: &mut dyn oi_kit_inference_nn::ParameterSlotVisitor<B::Tensor>,
    ) -> bool {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => {
                runtime.visit_loaded_parameters(visitor)
            }
            ReplicatedTextRuntimeKind::Bounded(runtime) => runtime.visit_loaded_parameters(visitor),
        }
    }

    fn forward_with_observer<'a, O>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => runtime
                .forward_with_observer_and_context(input, state, context, observer)
                .map_err(map_layerwise_error),
            ReplicatedTextRuntimeKind::Bounded(runtime) => runtime
                .forward_with_observer_and_context(input, state, context, observer)
                .map_err(map_layerwise_error),
        }
    }

    fn forward_with_provider_and_observer<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        provider: &mut Provider,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: RoutedLayeredArchitecture<B, S>,
        Provider: ParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => runtime
                .forward_with_provider_and_observer_and_context(
                    input, state, pass, provider, context, observer,
                )
                .map_err(map_layerwise_error),
            ReplicatedTextRuntimeKind::Bounded(runtime) => runtime
                .forward_with_provider_and_observer_and_context(
                    input, state, pass, provider, context, observer,
                )
                .map_err(map_layerwise_error),
        }
    }

    fn parameter_telemetry(&self) -> Option<&dyn crate::layered::ParameterPolicyTelemetry> {
        match &self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => runtime.policy().parameter_telemetry(),
            ReplicatedTextRuntimeKind::Bounded(runtime) => runtime.policy().parameter_telemetry(),
        }
    }

    fn prediction_target_capture(
        &mut self,
        forward: &A::ForwardContext,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<B::Tensor>, A::Error> {
        Ok(<A as crate::LayeredArchitecture<B, S>>::prediction_target_capture(forward).cloned())
    }

    fn apply_prediction_target_operation<O>(
        &mut self,
        state: &mut S,
        operation: O,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<O::Output, A::Error>
    where
        O: PredictionTargetOperation<A, B, S>,
    {
        match &mut self.kind {
            ReplicatedTextRuntimeKind::Resident(runtime) => {
                operation.apply(runtime.architecture_mut(), state, None, context)
            }
            ReplicatedTextRuntimeKind::Bounded(runtime) => {
                operation.apply(runtime.architecture_mut(), state, None, context)
            }
        }
    }
}

/// Statically dispatched extension point for one replicated text unit strategy.
///
/// Ordinary execution and routed execution share the surrounding session,
/// state, prompt-cache, observation, report, rollback, and completion logic.
pub trait ReplicatedTextExecutionStrategy<A, B, S, R, P>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    A::Error: std::fmt::Display,
    R::Error: std::fmt::Display,
{
    /// Whether this strategy executes one rank of a partitioned session.
    const PARTITIONED_SESSION: bool = false;
    /// Whether control phases use a selected bounded all-rank agreement.
    const DISTRIBUTED_PHASE_AGREEMENT: bool = false;
    /// Whether exact request descriptors agree before distributed prefill.
    const DISTRIBUTED_DESCRIPTOR_AGREEMENT: bool = false;

    /// Propagates both preparation status and exact request/cursor identity.
    fn agree_distributed_descriptor(
        _runtime: &mut Self::Runtime,
        _phase: crate::DistributedExecutionPhase,
        local_success: bool,
        _descriptor: [u64; 8],
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    {
        Ok(local_success)
    }

    /// Concrete execution runtime paired before the shared session lifecycle begins.
    type Runtime;

    /// Exact hook coverage of the retained executor, including specialized unit calls.
    fn observation_hooks(_runtime: &Self::Runtime) -> crate::inspection::ObservationHookSupport {
        Default::default()
    }

    /// Visits actual loaded slots without reopening or rematerializing a source.
    /// False means unavailable and must be returned before visiting any slot.
    fn visit_loaded_parameters(
        _runtime: &mut Self::Runtime,
        _visitor: &mut dyn oi_kit_inference_nn::ParameterSlotVisitor<B::Tensor>,
    ) -> bool {
        false
    }

    /// Performs parameter work inside one selected residency owner.
    fn with_parameter_slots(
        _runtime: &mut Self::Runtime,
        _location: &crate::parameter_operations::PreparedParameterLocation,
        _operation: &mut crate::parameter_operations::ParameterSlotOperation<
            '_,
            B::Tensor,
            R::Error,
        >,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, crate::LayerwiseAcquireError<A::Error, R::Error>> {
        Ok(false)
    }

    /// Atomically publishes completed replacements in the selected ownership mechanism.
    fn publish_parameter_replacements(
        _runtime: &mut Self::Runtime,
        _values: &BTreeMap<String, B::Tensor>,
        _active: bool,
    ) -> Result<bool, R::Error> {
        Ok(false)
    }

    /// Borrows reports from the selected execution policy.
    fn parameter_telemetry(
        runtime: &Self::Runtime,
    ) -> Option<&dyn crate::layered::ParameterPolicyTelemetry>;

    /// Returns the execution residency actually installed on this rank.
    fn execution_residency(
        runtime: &Self::Runtime,
        selected: &SelectedReplicatedTextRealization,
    ) -> ExecutionResidency;

    /// Whether this strategy forwards the optional final-position readout request.
    const SELECTS_FINAL_TEXT_OUTPUT: bool = false;

    /// Selects the optional final-position readout optimization for an
    /// unobserved ordinary pass. Specialized strategies retain full output.
    fn set_last_text_output_only(_runtime: &mut Self::Runtime, _enabled: bool) {}

    /// Executes one complete layered pass through the selected unit strategy.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_observer<'a, O>(
        &mut self,
        runtime: &mut Self::Runtime,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized;

    /// Applies the architecture's final-logits observation on the rank that
    /// owns the authoritative output. Ordinary replicated strategies observe
    /// locally; partitioned strategies may suppress the seam on destinations.
    fn observe_output<O>(
        _runtime: &mut Self::Runtime,
        output: &B::Tensor,
        observer: &mut O,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        observe_model_logits(observer, output).map_err(ReplicatedTextSessionError::Architecture)
    }

    /// Publishes an already-observed authoritative output after every rank has
    /// agreed that final observation succeeded.
    fn publish_observed_output(
        _runtime: &mut Self::Runtime,
        output: B::Tensor,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    {
        Ok(output)
    }

    /// Resolves the rank-local tensor used by an additive prediction extension.
    ///
    /// Direct execution returns the retained target value. Partitioned
    /// strategies may instead produce an exact placeholder on ranks that do
    /// not own target projection.
    fn prediction_target_capture(
        _runtime: &mut Self::Runtime,
        forward: &A::ForwardContext,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        Option<B::Tensor>,
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    > {
        Ok(<A as crate::LayeredArchitecture<B, S>>::prediction_target_capture(forward).cloned())
    }

    /// Publishes the output-owner capture to every prediction participant.
    fn publish_prediction_target_capture(
        _runtime: &mut Self::Runtime,
        capture: B::Tensor,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    {
        Ok(capture)
    }

    /// Publishes an architecture-selected complete tensor from an arbitrary world rank.
    /// Direct execution has one local owner; partitioned strategies bind the retained
    /// session publication group and preserve exact bounded completion ownership.
    fn publish_capture_tensor(
        _runtime: &mut Self::Runtime,
        capture: B::Tensor,
        slot: &ForwardCaptureSlot,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    {
        if Self::PARTITIONED_SESSION || slot.owner() != 0 {
            return Err(ReplicatedTextSessionError::Contract(
                "execution strategy has no selected capture publication mechanism".into(),
            ));
        }
        Ok(capture)
    }

    /// Runs one typed prediction-only operation against session-owned target modules and state.
    fn apply_prediction_target_operation<O>(
        _runtime: &mut Self::Runtime,
        _state: &mut S,
        _operation: O,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        Option<O::Output>,
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: PredictionTargetOperation<A, B, S>,
    {
        Ok(None)
    }

    /// Performs strategy-specific distributed commit only after output
    /// intervention and exact mechanism completion have succeeded.
    fn commit_after_completion(
        _runtime: &mut Self::Runtime,
        epoch: DistributedCommitEpoch,
        _context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> DistributedCommitOutcome {
        DistributedCommitOutcome::Committed(epoch)
    }

    /// Propagates one local shared-session phase result before the lifecycle
    /// can advance. Direct and unsupported strategies retain the local result.
    fn agree_distributed_phase(
        _runtime: &mut Self::Runtime,
        _phase: crate::DistributedExecutionPhase,
        local_success: bool,
        _context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<bool, ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>>
    {
        Ok(local_success)
    }
}

/// Narrow constructor seam for strategies that use the ordinary full replicated runtime.
///
/// Partitioned strategies intentionally do not implement this trait; their rank-local runtime is
/// supplied through the partitioned constructor instead of accepting an impossible full-runtime
/// conversion.
pub trait ReplicatedRuntimeExecutionStrategy<A, B, S, R, P>:
    ReplicatedTextExecutionStrategy<A, B, S, R, P, Runtime = ReplicatedTextRuntime<A, B, S, R, P>>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    A::Error: std::fmt::Display,
    R::Error: std::fmt::Display,
{
}

/// Ordinary unit execution for replicated text architectures.
#[derive(Debug, Default, Clone, Copy)]
pub struct DirectReplicatedTextExecution;

impl<A, B, S, R, P> ReplicatedTextExecutionStrategy<A, B, S, R, P> for DirectReplicatedTextExecution
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
    const SELECTS_FINAL_TEXT_OUTPUT: bool = true;

    fn set_last_text_output_only(runtime: &mut Self::Runtime, enabled: bool) {
        runtime.set_last_text_output_only(enabled);
    }

    type Runtime = ReplicatedTextRuntime<A, B, S, R, P>;

    fn visit_loaded_parameters(
        runtime: &mut Self::Runtime,
        visitor: &mut dyn oi_kit_inference_nn::ParameterSlotVisitor<B::Tensor>,
    ) -> bool {
        runtime.visit_loaded_parameters(visitor)
    }

    fn with_parameter_slots(
        runtime: &mut Self::Runtime,
        location: &crate::parameter_operations::PreparedParameterLocation,
        operation: &mut crate::parameter_operations::ParameterSlotOperation<
            '_,
            B::Tensor,
            R::Error,
        >,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, crate::LayerwiseAcquireError<A::Error, R::Error>> {
        runtime.with_parameter_slots(location, operation, context)
    }

    fn publish_parameter_replacements(
        runtime: &mut Self::Runtime,
        values: &BTreeMap<String, B::Tensor>,
        active: bool,
    ) -> Result<bool, R::Error> {
        runtime.publish_parameter_replacements(values, active)
    }

    fn parameter_telemetry(
        runtime: &Self::Runtime,
    ) -> Option<&dyn crate::layered::ParameterPolicyTelemetry> {
        runtime.parameter_telemetry()
    }

    fn execution_residency(
        _runtime: &Self::Runtime,
        selected: &SelectedReplicatedTextRealization,
    ) -> ExecutionResidency {
        selected.residency().execution_residency()
    }

    fn forward_with_observer<'a, O>(
        &mut self,
        runtime: &mut Self::Runtime,
        input: A::Input<'a>,
        state: &mut S,
        _pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        runtime.forward_with_observer(input, state, context, observer)
    }

    fn prediction_target_capture(
        runtime: &mut Self::Runtime,
        forward: &A::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        Option<B::Tensor>,
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    > {
        runtime
            .prediction_target_capture(forward, context)
            .map_err(ReplicatedTextSessionError::Architecture)
    }

    fn apply_prediction_target_operation<O>(
        runtime: &mut Self::Runtime,
        state: &mut S,
        operation: O,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        Option<O::Output>,
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: PredictionTargetOperation<A, B, S>,
    {
        runtime
            .apply_prediction_target_operation(state, operation, context)
            .map(Some)
            .map_err(ReplicatedTextSessionError::Architecture)
    }
}

impl<A, B, S, R, P> ReplicatedRuntimeExecutionStrategy<A, B, S, R, P>
    for DirectReplicatedTextExecution
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
}

/// Provider-backed routed unit execution using the shared replicated session.
pub struct RoutedReplicatedTextExecution<P> {
    provider: P,
}

impl<P> RoutedReplicatedTextExecution<P> {
    /// Creates routed unit execution from one neutral provider strategy.
    pub const fn new(provider: P) -> Self {
        Self { provider }
    }

    /// Returns the live provider for mechanism telemetry and reports.
    pub const fn provider(&self) -> &P {
        &self.provider
    }
}

impl<A, B, S, R, P, Provider> ReplicatedTextExecutionStrategy<A, B, S, R, P>
    for RoutedReplicatedTextExecution<Provider>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>
        + oi_kit_inference_nn::GroupedNeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S> + RoutedLayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    Provider: ParameterProvider<B>,
    Provider::Error: std::fmt::Display,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
    type Runtime = ReplicatedTextRuntime<A, B, S, R, P>;

    const SELECTS_FINAL_TEXT_OUTPUT: bool = true;

    fn set_last_text_output_only(runtime: &mut Self::Runtime, enabled: bool) {
        runtime.set_last_text_output_only(enabled);
    }

    fn visit_loaded_parameters(
        runtime: &mut Self::Runtime,
        visitor: &mut dyn oi_kit_inference_nn::ParameterSlotVisitor<B::Tensor>,
    ) -> bool {
        runtime.visit_loaded_parameters(visitor)
    }

    fn with_parameter_slots(
        runtime: &mut Self::Runtime,
        location: &crate::parameter_operations::PreparedParameterLocation,
        operation: &mut crate::parameter_operations::ParameterSlotOperation<
            '_,
            B::Tensor,
            R::Error,
        >,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, crate::LayerwiseAcquireError<A::Error, R::Error>> {
        runtime.with_parameter_slots(location, operation, context)
    }

    fn publish_parameter_replacements(
        runtime: &mut Self::Runtime,
        values: &BTreeMap<String, B::Tensor>,
        active: bool,
    ) -> Result<bool, R::Error> {
        runtime.publish_parameter_replacements(values, active)
    }

    fn parameter_telemetry(
        runtime: &Self::Runtime,
    ) -> Option<&dyn crate::layered::ParameterPolicyTelemetry> {
        runtime.parameter_telemetry()
    }

    fn execution_residency(
        _runtime: &Self::Runtime,
        selected: &SelectedReplicatedTextRealization,
    ) -> ExecutionResidency {
        selected.residency().execution_residency()
    }

    fn forward_with_observer<'a, O>(
        &mut self,
        runtime: &mut Self::Runtime,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        runtime.forward_with_provider_and_observer(
            input,
            state,
            pass,
            &mut self.provider,
            context,
            observer,
        )
    }

    fn apply_prediction_target_operation<O>(
        runtime: &mut Self::Runtime,
        state: &mut S,
        operation: O,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        Option<O::Output>,
        ReplicatedTextSessionError<A::Error, R::Error, std::convert::Infallible>,
    >
    where
        O: PredictionTargetOperation<A, B, S>,
    {
        runtime
            .apply_prediction_target_operation(state, operation, context)
            .map(Some)
            .map_err(ReplicatedTextSessionError::Architecture)
    }
}

impl<A, B, S, R, P, Provider> ReplicatedRuntimeExecutionStrategy<A, B, S, R, P>
    for RoutedReplicatedTextExecution<Provider>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>
        + oi_kit_inference_nn::GroupedNeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S> + RoutedLayeredArchitecture<B, S>,
    R: LayerwisePolicy<B, A::Unit>,
    P: LayerwisePolicy<B, A::Unit, Error = R::Error>,
    Provider: ParameterProvider<B>,
    Provider::Error: std::fmt::Display,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
}

fn record_successful_restoration<E>(
    generation: &mut Option<u64>,
    restored: Result<(), E>,
) -> Result<(), E> {
    restored?;
    *generation = generation.and_then(|value| value.checked_add(1));
    Ok(())
}

#[cfg(test)]
mod restoration_witness_tests {
    use super::record_successful_restoration;

    #[test]
    fn failed_restore_and_stale_snapshot_do_not_prove_new_restoration() {
        let mut generation = Some(0);
        let before = generation;
        assert!(record_successful_restoration(&mut generation, Err("restore failed")).is_err());
        assert_eq!(generation, before);
        record_successful_restoration(&mut generation, Ok::<_, ()>(())).unwrap();
        assert_eq!(generation, Some(1));
        let prior_restore = generation;
        assert!(
            record_successful_restoration(&mut generation, Err("later restore failed")).is_err()
        );
        assert_eq!(generation, prior_restore);
    }

    #[test]
    fn restoration_counter_overflow_permanently_disables_the_witness() {
        let mut generation = Some(u64::MAX);
        record_successful_restoration(&mut generation, Ok::<_, ()>(())).unwrap();
        assert_eq!(generation, None);
        record_successful_restoration(&mut generation, Ok::<_, ()>(())).unwrap();
        assert_eq!(generation, None);
    }
}

#[derive(Default)]
struct ReplicatedParameterMetadata {
    slots: Vec<crate::parameter_operations::PreparedParameterSlot>,
    declarations: Vec<oi_kit_inference_nn::ParameterMetadata>,
    report: Option<oi_kit_inference_checkpoint::quantization::WeightMaterializationReport>,
}

impl ReplicatedParameterMetadata {
    fn take_from(bindings: &mut crate::PreparedReplicatedParameterBindings) -> Self {
        Self {
            slots: std::mem::take(&mut bindings.slots),
            declarations: std::mem::take(&mut bindings.declarations),
            report: bindings.materialization.take(),
        }
    }
}

/// Complete backend-neutral replicated-text session.
pub struct ReplicatedTextSession<A, B, M, D = DirectReplicatedTextExecution>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
{
    // Close admission and join before native execution resources begin retiring.
    _cache_workers: crate::cache::live::CacheExecutionContext,
    selected: SelectedReplicatedTextRealization,
    selected_state: SessionStateRealization,
    execution: D::Runtime,
    driver: D,
    state: M::State,
    mechanisms: M,
    installed_parameters: Option<installed_parameters::InstalledTextParameters>,
    parameter_metadata: ReplicatedParameterMetadata,
    partition_parameters: Option<std::sync::Arc<crate::ArchitectureParameterDescription>>,
    prompt_cache_identity: Option<PromptCacheModelIdentity>,
    committed_prompt_input_identity: Option<PreparedInputCacheIdentity>,
    local_token_prefix: Option<oi_kit_inference_core::cache::PromptCacheTokenDigest>,
    next_commit_epoch: DistributedCommitEpoch,
    complete_text_prefill: bool,
    active_commit_epoch: Option<DistributedCommitEpoch>,
    last_commit_outcome: Option<DistributedCommitOutcome>,
    successful_state_restorations: Option<u64>,
    control_identity: std::sync::Arc<()>,
    control_fence: Option<crate::DistributedExecutionPhase>,
    output_selection: ReplicatedTextOutputSelection,
    backend: PhantomData<fn() -> B>,
}

/// Exact mutable-state ownership bound to one shared text session.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SessionStateRealization {
    /// This rank owns the selected local state components and geometry.
    Stateful(SelectedStateRealization),
    /// This rank owns no mutable state components or prompt-cache shard payload.
    Stateless,
}

/// Rank-local runtime, state, and cache identity prepared by partition construction.
///
/// The shared session consumes this value so partition execution reuses the ordinary
/// checkpoint, rollback, reset, observation, publication, and reporting lifecycle.
pub struct PreparedPartitionedSessionRuntime<R, S> {
    cache_workers: crate::cache::live::CacheExecutionContext,
    selected: SelectedReplicatedTextRealization,
    parameters: std::sync::Arc<crate::ArchitectureParameterDescription>,
    parameter_metadata: Option<ReplicatedParameterMetadata>,
    runtime: R,
    state: S,
    selected_state: SessionStateRealization,
    partition_state: Option<PartitionState>,
    prompt_cache_identity: Option<PromptCacheModelIdentity>,
    output_selection: ReplicatedTextOutputSelection,
}

impl<R, S> PreparedPartitionedSessionRuntime<R, S> {
    /// Complete selected parameter topology checked against the architecture and
    /// local materialization tasks, before the native runtime factory executes.
    /// This includes parameters owned by other ranks and no native handles.
    pub fn parameter_description(
        &self,
    ) -> &std::sync::Arc<crate::ArchitectureParameterDescription> {
        &self.parameters
    }

    /// Returns the architecture-derived prompt-cache identity retained by this
    /// exact partition, when the rank owns mutable prompt state.
    pub const fn prompt_cache_identity(&self) -> Option<&PromptCacheModelIdentity> {
        self.prompt_cache_identity.as_ref()
    }
}

/// Exact architecture, partition, communication manifest, and payload work received by a
/// partition-runtime factory.
///
/// This value is assembled only after the architecture has been checked against its partition
/// and the payload tasks have been re-derived from that same architecture/partition pair. A
/// factory consumes all four authorities together instead of receiving independently assembled
/// runtime inputs.
pub struct PartitionedSessionFactoryInput<'a, A, G, W> {
    architecture: A,
    partition: ArchitecturePartition<G, W>,
    communication: CommunicationManifest,
    tasks: Vec<ReplicatedTextMaterializationTask>,
    parameter_metadata: &'a mut Option<ReplicatedParameterMetadata>,
}

impl<A, G, W> PartitionedSessionFactoryInput<'_, A, G, W> {
    /// Exact architecture-owned payload tasks for this rank.
    pub fn materialization_tasks(&self) -> &[ReplicatedTextMaterializationTask] {
        &self.tasks
    }

    /// Consumes the causal handoff into the values needed to build the rank-local runtime.
    pub fn into_parts(
        self,
    ) -> (
        A,
        ArchitecturePartition<G, W>,
        CommunicationManifest,
        Vec<ReplicatedTextMaterializationTask>,
    ) {
        (
            self.architecture,
            self.partition,
            self.communication,
            self.tasks,
        )
    }
}

/// Unit set constructed by the neutral partition lifecycle.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum PartitionedUnitScope {
    /// Construct every canonical parameter owner declared by the architecture.
    All,
    /// Construct each parameter owner required by the admitted local partition once.
    Owned,
}

/// Architecture, policy, state, and communication authority completed by the
/// neutral partition construction lifecycle.
pub struct PreparedPartitionedRuntimeComponents<A, G, W, S, P> {
    architecture: A,
    partition: ArchitecturePartition<G, W>,
    communication: CommunicationManifest,
    execution_policy: P,
    bounded: bool,
    state: S,
}

impl<A, G, W, S, P> PreparedPartitionedRuntimeComponents<A, G, W, S, P> {
    /// Consumes the completed neutral lifecycle into a backend-native runtime
    /// factory. The factory cannot repeat task partitioning, materialization,
    /// state selection, or residency selection.
    pub fn into_parts(
        self,
    ) -> (
        A,
        ArchitecturePartition<G, W>,
        CommunicationManifest,
        P,
        bool,
        S,
    ) {
        (
            self.architecture,
            self.partition,
            self.communication,
            self.execution_policy,
            self.bounded,
            self.state,
        )
    }
}

/// Failure from the reusable rank-local preparation lifecycle.
#[derive(Debug, thiserror::Error)]
pub enum PartitionedRuntimeConstructionError<
    A = std::convert::Infallible,
    M = std::convert::Infallible,
> {
    /// Architecture, selection, task, or partition authority disagreed.
    #[error("partitioned runtime contract mismatch: {0}")]
    Contract(String),
    /// Architecture unit construction failed.
    #[error("partitioned runtime architecture construction failed: {0}")]
    Architecture(#[source] A),
    /// The concrete mechanism rejected materialization, state, or policy work.
    #[error("partitioned runtime mechanism failed: {0}")]
    Mechanism(#[source] M),
}

/// Runs the reusable cold-path lifecycle for one exact partition.
///
/// Architecture authority and tasks arrive together from
/// [`prepare_partitioned_session_runtime`]. This driver chooses the exact unit
/// set, constructs target and optional transform-source units, prepares and
/// partitions materialization, realizes local state, and selects the resident
/// or bounded policy. The caller receives only the completed typed components
/// needed to create native communication and executor mechanisms.
#[allow(clippy::too_many_arguments)]
pub fn prepare_default_partitioned_runtime<A, B, M, G, W, P>(
    input: PartitionedSessionFactoryInput<'_, A, G, W>,
    source_architecture: Option<A>,
    target_parallel_layout: crate::LocalModelLayout,
    source_parallel_layout: Option<crate::LocalModelLayout>,
    selected: &SelectedReplicatedTextRealization,
    topology: &PromptCacheTopology,
    scope: PartitionedUnitScope,
    addressable_parameters: &[String],
    weights: crate::ReplicatedWeightOptions<M::WeightStorage>,
    mechanisms: &mut M,
    context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
) -> Result<
    PreparedPartitionedRuntimeComponents<A, G, W, M::State, P>,
    PartitionedRuntimeConstructionError<A::Error, M::Error>,
>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B, ResidentPolicy = P, BoundedPolicy = P>,
    A: LayeredArchitecture<B, M::State>,
    A::Error: std::fmt::Display,
    M::Error: std::fmt::Display,
    P: LayerwisePolicy<B, A::Unit, Error = M::PolicyError> + Clone,
{
    let PartitionedSessionFactoryInput {
        mut architecture,
        partition,
        communication,
        tasks,
        parameter_metadata,
    } = input;
    let invocations = match scope {
        PartitionedUnitScope::All => {
            let map = architecture.execution_unit_storage_map().map_err(|error| {
                PartitionedRuntimeConstructionError::Contract(error.to_string())
            })?;
            map.validate_layout(partition.unit_layout())
                .map_err(|error| {
                    PartitionedRuntimeConstructionError::Contract(error.to_string())
                })?;
            map
        }
        PartitionedUnitScope::Owned => partition.invocations().clone(),
    };
    if invocations.storage_layout().is_empty() {
        return Err(PartitionedRuntimeConstructionError::Contract(
            "partition owns no parameter resources".into(),
        ));
    }
    let task_partition =
        crate::plan_replicated_text_materialization_tasks(&tasks, invocations.storage_layout())
            .map_err(|error| PartitionedRuntimeConstructionError::Contract(error.to_string()))?;
    let units = construct_units::<A, B, M::State>(&architecture, &invocations, context)
        .map_err(PartitionedRuntimeConstructionError::Architecture)?;
    let source_units = source_architecture
        .as_ref()
        .map(|source| {
            let source_map = source
                .execution_unit_storage_map()
                .map_err(|error| PartitionedRuntimeConstructionError::Contract(error.to_string()))?
                .select_invocations(invocations.logical_addresses())
                .map_err(|error| {
                    PartitionedRuntimeConstructionError::Contract(error.to_string())
                })?;
            if source_map != invocations {
                return Err(PartitionedRuntimeConstructionError::Contract(
                    "source parameter ownership differs from selected target".into(),
                ));
            }
            construct_units::<A, B, M::State>(source, &invocations, context)
                .map_err(PartitionedRuntimeConstructionError::Architecture)
        })
        .transpose()?;
    let local_state = partition.state();
    let selected_state = local_state
        .map(|local| selected.state().for_partitioned_geometry(local))
        .transpose()
        .map_err(|error| PartitionedRuntimeConstructionError::Contract(error.to_string()))?;
    let mut bindings = mechanisms
        .parameter_source()
        .map(|store| {
            crate::exact_parameter_materialization::prepare_replicated_parameter_bindings::<
                A,
                B,
                M::State,
                M::Parameters,
            >(
                store,
                &architecture,
                &units,
                &invocations,
                source_architecture.as_ref().zip(source_units.as_deref()),
                source_parallel_layout.as_ref(),
                Some(&target_parallel_layout),
                &task_partition,
                &tasks,
                addressable_parameters,
                context,
            )
        })
        .transpose()
        .map_err(M::parameter_storage_error)
        .map_err(PartitionedRuntimeConstructionError::Mechanism)?;
    *parameter_metadata = bindings
        .as_mut()
        .map(ReplicatedParameterMetadata::take_from);
    if bindings.is_none() {
        mechanisms.observe_prebound_parameter_tasks(&task_partition, &tasks);
    }
    let state = match selected_state.as_ref() {
        Some(selected) => realize_live_state_at(
            mechanisms,
            selected,
            topology.cache_rank_identity(),
            local_state.map_or(0, |local| local.global_layer_offset()),
            context,
        )
        .map_err(PartitionedRuntimeConstructionError::Mechanism)?,
        None => mechanisms.realize_stateless_state().ok_or_else(|| {
            PartitionedRuntimeConstructionError::Contract(
                "mechanism cannot realize a stateless partition".into(),
            )
        })?,
    };
    if state.optional_layout() != selected_state.as_ref().map(|selected| selected.layout()) {
        return Err(PartitionedRuntimeConstructionError::Contract(
            "realized partition state differs from selected local geometry".into(),
        ));
    }
    let resident_units = if selected.residency().is_fully_resident() {
        Some(units)
    } else {
        drop(units);
        None
    };
    let storage = bind_replicated_parameter_storage::<A, B, M>(
        mechanisms,
        bindings,
        weights,
        &mut architecture,
        selected,
    )
    .map_err(PartitionedRuntimeConstructionError::Mechanism)?;
    let (execution_policy, bounded) = match resident_units {
        Some(units) => (
            install_resident_policy::<A, B, M>(storage, units, context).map_err(|error| {
                PartitionedRuntimeConstructionError::Mechanism(M::parameter_storage_error(error))
            })?,
            false,
        ),
        None => (install_bounded_policy::<A, B, M>(storage), true),
    };
    Ok(PreparedPartitionedRuntimeComponents {
        architecture,
        partition,
        communication,
        execution_policy,
        bounded,
        state,
    })
}

/// Failure while consuming architecture authority into a rank-local runtime.
#[derive(Debug, thiserror::Error)]
pub enum PartitionedSessionPreparationError<E> {
    /// Architecture, partition, selection, or payload authority disagreed.
    #[error("partitioned session authority mismatch: {0}")]
    Contract(String),
    /// The rank-local runtime factory rejected the exact handoff.
    #[error("partitioned session runtime factory failed: {0}")]
    Factory(#[source] E),
}

/// Consumes exact architecture authority into a rank-local runtime and state.
///
/// The selected realization, architecture, partition, communication manifest, and optional
/// architecture-precomputed task proof are consumed in one operation. Payload work is re-derived
/// from the consumed architecture and partition before the factory runs. A task proof, when
/// supplied, must match that derivation exactly. The factory therefore cannot be paired with a
/// different architecture after admission.
#[allow(clippy::too_many_arguments)]
pub fn prepare_partitioned_session_runtime<A, B, R, S, G, W, E, F>(
    architecture: A,
    selected: SelectedReplicatedTextRealization,
    partition: ArchitecturePartition<G, W>,
    communication: CommunicationManifest,
    expected_tasks: Option<&[ReplicatedTextMaterializationTask]>,
    topology: PromptCacheTopology,
    output_selection: ReplicatedTextOutputSelection,
    context: &<B::Tensor as Tensor>::Context,
    factory: F,
) -> Result<PreparedPartitionedSessionRuntime<R, S>, PartitionedSessionPreparationError<E>>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    A::Error: std::fmt::Display,
    F: FnOnce(
        PartitionedSessionFactoryInput<'_, A, G, W>,
        &SelectedReplicatedTextRealization,
        &<B::Tensor as Tensor>::Context,
    ) -> Result<(R, S), E>,
{
    prepare_partitioned_session_runtime_with_exclusions(
        architecture,
        selected,
        partition,
        communication,
        expected_tasks,
        &std::collections::BTreeSet::new(),
        topology,
        output_selection,
        context,
        factory,
    )
}

/// Consumes partition authority while excluding exact parameters supplied by
/// an independently addressable store from ordinary materialization.
#[allow(clippy::too_many_arguments)]
pub fn prepare_partitioned_session_runtime_with_exclusions<A, B, R, S, G, W, E, F>(
    architecture: A,
    mut selected: SelectedReplicatedTextRealization,
    partition: ArchitecturePartition<G, W>,
    communication: CommunicationManifest,
    expected_tasks: Option<&[ReplicatedTextMaterializationTask]>,
    excluded_parameter_targets: &std::collections::BTreeSet<&str>,
    topology: PromptCacheTopology,
    output_selection: ReplicatedTextOutputSelection,
    context: &<B::Tensor as Tensor>::Context,
    factory: F,
) -> Result<PreparedPartitionedSessionRuntime<R, S>, PartitionedSessionPreparationError<E>>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    A::Error: std::fmt::Display,
    F: FnOnce(
        PartitionedSessionFactoryInput<'_, A, G, W>,
        &SelectedReplicatedTextRealization,
        &<B::Tensor as Tensor>::Context,
    ) -> Result<(R, S), E>,
{
    let cache_workers = crate::cache::live::CacheExecutionContext::default();
    selected.bind_cache_workers(&cache_workers);
    partition
        .validate_architecture::<B, S, A>(&architecture)
        .map_err(|error| PartitionedSessionPreparationError::Contract(error.to_string()))?;
    let parameters = architecture
        .parameter_description(context)
        .map_err(|error| PartitionedSessionPreparationError::Contract(error.to_string()))?;
    let mut tasks =
        partitioned_replicated_text_materialization_tasks(&selected, &parameters, &partition)
            .map_err(|error| PartitionedSessionPreparationError::Contract(error.to_string()))?;
    tasks.retain(|task| !excluded_parameter_targets.contains(task.name()));
    if expected_tasks.is_some_and(|expected| expected != tasks) {
        let derived_names = tasks
            .iter()
            .map(ReplicatedTextMaterializationTask::name)
            .collect::<std::collections::BTreeSet<_>>();
        let first_missing = expected_tasks
            .expect("task proof was checked as present")
            .iter()
            .map(ReplicatedTextMaterializationTask::name)
            .find(|name| !derived_names.contains(name));
        let parameter_group = first_missing.and_then(|name| {
            parameters
                .groups()
                .iter()
                .find(|group| group.members().iter().any(|member| member.target() == name))
        });
        let partition_group = first_missing.and_then(|name| {
            partition
                .parameter_bindings()
                .iter()
                .find(|group| group.members().iter().any(|member| member.target() == name))
        });
        return Err(PartitionedSessionPreparationError::Contract(format!(
            "precomputed local materialization tasks differ from consumed partition authority: expected {:?}, derived {:?}, first missing current group {parameter_group:?}, admitted group {partition_group:?}",
            expected_tasks
                .expect("task proof was checked as present")
                .iter()
                .map(ReplicatedTextMaterializationTask::name)
                .collect::<Vec<_>>(),
            tasks
                .iter()
                .map(ReplicatedTextMaterializationTask::name)
                .collect::<Vec<_>>()
        )));
    }
    let partition_state = partition.state().cloned();
    let (selected_state, prompt_cache_identity) = match partition_state.as_ref() {
        Some(partition_state) => (
            SessionStateRealization::Stateful(
                selected
                    .state()
                    .for_partitioned_geometry(partition_state)
                    .map_err(|error| {
                        PartitionedSessionPreparationError::Contract(error.to_string())
                    })?,
            ),
            Some(
                partition_state
                    .prompt_cache_identity::<B, A>(&architecture, topology)
                    .map_err(|error| {
                        PartitionedSessionPreparationError::Contract(error.to_string())
                    })?,
            ),
        ),
        None => (SessionStateRealization::Stateless, None),
    };
    let mut parameter_metadata = None;
    let (runtime, state) = factory(
        PartitionedSessionFactoryInput {
            architecture,
            partition,
            communication,
            tasks,
            parameter_metadata: &mut parameter_metadata,
        },
        &selected,
        context,
    )
    .map_err(PartitionedSessionPreparationError::Factory)?;
    match selected_state.state() {
        Some(local) if state.optional_layout() != Some(local.layout()) => {
            return Err(PartitionedSessionPreparationError::Contract(
                "partition runtime state differs from canonical local geometry".into(),
            ));
        }
        None if state.optional_layout().is_some() => {
            return Err(PartitionedSessionPreparationError::Contract(
                "stateless partition binding contains mutable state geometry".into(),
            ));
        }
        _ => {}
    }
    Ok(PreparedPartitionedSessionRuntime {
        cache_workers,
        selected,
        parameters: std::sync::Arc::new(parameters),
        parameter_metadata,
        runtime,
        state,
        selected_state,
        partition_state,
        prompt_cache_identity,
        output_selection,
    })
}

impl SessionStateRealization {
    /// Returns the selected local state realization when this rank owns state.
    pub const fn state(&self) -> Option<&SelectedStateRealization> {
        match self {
            Self::Stateful(state) => Some(state),
            Self::Stateless => None,
        }
    }
}

/// Complete transactional checkpoint including composite prompt-input identity.
pub struct ReplicatedTextSessionCheckpoint<C> {
    state: C,
    local_token_prefix: Option<oi_kit_inference_core::cache::PromptCacheTokenDigest>,
    prompt_input_identity: Option<PreparedInputCacheIdentity>,
    next_commit_epoch: DistributedCommitEpoch,
    last_commit_outcome: Option<DistributedCommitOutcome>,
}

/// Rank-local state checkpoint whose presence was agreed by a partitioned session.
pub struct DistributedStateCheckpoint<C> {
    state: Option<C>,
}

/// Complete rank-local checkpoint whose presence was agreed by a partitioned session.
pub struct DistributedSessionCheckpoint<C> {
    state: Option<C>,
    prompt_input_identity: Option<PreparedInputCacheIdentity>,
    next_commit_epoch: DistributedCommitEpoch,
    last_commit_outcome: Option<DistributedCommitOutcome>,
}

/// One prepared text invocation on an installed decoder state.
pub enum ReplicatedTextInvocation<T, E> {
    /// Ordinary prefill can project just the final prompt position.
    FinalPositionPrefill(Result<T, E>),
    /// Full prefill for observed execution or a consumer of all score rows.
    Prefill {
        /// Prepared tokens, retaining an input rejection for rank agreement.
        tokens: Result<T, E>,
        /// Optional additive attention mask.
        mask: Option<T>,
        /// Installed observation geometry, if capture is active.
        capture: Option<oi_kit_inference_core::capture::CaptureRequestShape>,
    },
    /// Cached execution for the prepared token positions.
    Decode(Result<T, E>),
}

/// Failure from replicated-text construction, execution, or session control.
#[derive(Debug)]
pub enum ReplicatedTextSessionError<A, P, M>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
    M: std::fmt::Display,
{
    /// The prepared architecture disagreed with its selected realization.
    Contract(String),
    /// Portable distributed execution or agreement failed.
    Partition(crate::PartitionExecutionError),
    /// Architecture construction or execution failed.
    Architecture(A),
    /// Bounded residency failed.
    Policy(P),
    /// An installed parameter policy could not report its storage.
    ParameterReport(oi_kit_inference_core::BackendFailure),
    /// Portable parameter memory projection failed.
    ParameterMemory(oi_kit_inference_core::capability::CapabilityError),
    /// A native mechanism failed.
    Mechanism(M),
    /// Shared admission failed before the driver received mutable model state.
    /// This proves state preservation only; native completion/recovery is separate.
    BeforeStateMutation(Box<ReplicatedTextSessionError<A, P, M>>),
    /// Execution failed and the portable driver restored the prior model state.
    /// The backend must still establish native completion before allowing reuse.
    StateRestored(Box<ReplicatedTextSessionError<A, P, M>>),
    /// Mutable-state access failed.
    State(StateError),
    /// Prompt-cache identity or manifest validation failed.
    PromptCache(PromptCacheError),
    /// The portable live-cache restore could not allocate or publish its destination.
    LiveCache(crate::cache::live::CacheResidencyError),
    /// Staging or publishing a cache generation failed.
    PromptCacheStorage(PromptCacheStoreError),
    /// The globally fixed final decision was an abort.
    CommitAborted {
        /// Durable transaction identity.
        epoch: DistributedCommitEpoch,
    },
    /// This rank may have contributed to a final decision it could not observe.
    CommitIndeterminate {
        /// Durable transaction identity.
        epoch: DistributedCommitEpoch,
        /// Exact final-decision cut which was not observed.
        phase: DistributedCommitPhase,
    },
}

impl<A: std::fmt::Display, P: std::fmt::Display, M: std::fmt::Display>
    ReplicatedTextSessionError<A, P, M>
{
    /// Evidence that rejection or rollback preserved the installed model state.
    pub fn state_preserved(&self) -> bool {
        matches!(self, Self::BeforeStateMutation(_) | Self::StateRestored(_))
    }
}

impl<A: std::fmt::Display, P: std::fmt::Display, M: std::fmt::Display> std::fmt::Display
    for ReplicatedTextSessionError<A, P, M>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contract(error) => write!(f, "replicated text contract mismatch: {error}"),
            Self::Partition(error) => std::fmt::Display::fmt(error, f),
            Self::Architecture(error) => write!(f, "replicated text architecture failed: {error}"),
            Self::Policy(error) => write!(f, "replicated text residency failed: {error}"),
            Self::ParameterReport(error) => {
                write!(f, "replicated text residency observation failed: {error}")
            }
            Self::ParameterMemory(error) => {
                write!(f, "replicated text memory projection failed: {error}")
            }
            Self::Mechanism(error) => write!(f, "replicated text mechanism failed: {error}"),
            Self::BeforeStateMutation(error) => write!(
                f,
                "replicated text admission rejected before state mutation: {error}"
            ),
            Self::StateRestored(error) => std::fmt::Display::fmt(error, f),
            Self::State(error) => std::fmt::Display::fmt(error, f),
            Self::PromptCache(error) => std::fmt::Display::fmt(error, f),
            Self::PromptCacheStorage(error) => std::fmt::Display::fmt(error, f),
            Self::LiveCache(error) => std::fmt::Display::fmt(error, f),
            Self::CommitAborted { epoch } => {
                write!(f, "distributed transaction epoch {epoch:?} was aborted")
            }
            Self::CommitIndeterminate { epoch, phase } => write!(
                f,
                "distributed transaction epoch {epoch:?} is indeterminate at {phase:?}"
            ),
        }
    }
}

impl<A, P, M> ClassifiedError for ReplicatedTextSessionError<A, P, M>
where
    A: ClassifiedError + std::fmt::Display,
    P: ClassifiedError + std::fmt::Display,
    M: ClassifiedError + std::fmt::Display,
{
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Architecture(error) => error.failure_kind(),
            Self::Policy(error) => error.failure_kind(),
            Self::Mechanism(error) => error.failure_kind(),
            Self::BeforeStateMutation(error) | Self::StateRestored(error) => error.failure_kind(),
            Self::Partition(error) => error.failure_kind(),
            Self::State(error) => error.failure_kind(),
            Self::ParameterReport(error) => error.kind(),
            Self::ParameterMemory(error) => error.failure_kind(),
            Self::LiveCache(error) => error.failure_kind(),
            Self::PromptCache(error) => error.failure_kind(),
            Self::PromptCacheStorage(error) => error.failure_kind(),
            Self::CommitIndeterminate { .. } => BackendFailureKind::InvalidSession,
            Self::Contract(_) | Self::CommitAborted { .. } => BackendFailureKind::Other,
        }
    }
}

impl<A, P, M> From<ReplicatedTextSessionError<A, P, M>> for oi_kit_inference_core::BackendFailure
where
    A: ClassifiedError + std::error::Error + Send + Sync + 'static,
    P: ClassifiedError + std::error::Error + Send + Sync + 'static,
    M: ClassifiedError + std::error::Error + Send + Sync + 'static,
{
    fn from(error: ReplicatedTextSessionError<A, P, M>) -> Self {
        let preserved = error.state_preserved();
        Self::classified(error).with_model_state_preserved(preserved)
    }
}

impl<A, P, M> std::error::Error for ReplicatedTextSessionError<A, P, M>
where
    A: std::error::Error + 'static,
    P: std::error::Error + 'static,
    M: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Partition(error) => Some(error),
            Self::Architecture(error) => Some(error),
            Self::Policy(error) => Some(error),
            Self::ParameterReport(error) => Some(error),
            Self::ParameterMemory(error) => Some(error),
            Self::Mechanism(error) => Some(error),
            Self::BeforeStateMutation(error) | Self::StateRestored(error) => Some(error.as_ref()),
            Self::State(error) => Some(error),
            Self::PromptCache(error) => Some(error),
            Self::PromptCacheStorage(error) => Some(error),
            Self::LiveCache(error) => Some(error),
            Self::Contract(_) | Self::CommitAborted { .. } | Self::CommitIndeterminate { .. } => {
                None
            }
        }
    }
}

impl<A: std::fmt::Display, P: std::fmt::Display, M: std::fmt::Display> From<PromptCacheStoreError>
    for ReplicatedTextSessionError<A, P, M>
{
    fn from(error: PromptCacheStoreError) -> Self {
        Self::PromptCacheStorage(error)
    }
}

impl<A: std::fmt::Display, P: std::fmt::Display, M: std::fmt::Display> From<StateError>
    for ReplicatedTextSessionError<A, P, M>
{
    fn from(error: StateError) -> Self {
        Self::State(error)
    }
}

impl<A: std::fmt::Display, P: std::fmt::Display, M: std::fmt::Display> From<PromptCacheError>
    for ReplicatedTextSessionError<A, P, M>
{
    fn from(error: PromptCacheError) -> Self {
        Self::PromptCache(error)
    }
}

/// Immutable session and residency report produced by neutral orchestration.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ReplicatedTextSessionReport<S> {
    execution: ExecutionResidency,
    residency: Option<crate::ResidencyReport>,
    dense_stream: Option<crate::DenseDiskStreamReport>,
    state_report: S,
    distributed_commit: Option<DistributedCommitOutcome>,
}

/// Opaque proof that one concrete architecture agrees with an authoritative
/// replicated-text selection and its exact materialization tasks.
///
/// The value can only be created by [`prepare_replicated_text_contract`].
pub struct PreparedReplicatedTextContract {
    selected: SelectedReplicatedTextRealization,
    tasks: Vec<ReplicatedTextMaterializationTask>,
    addressable_parameters: Vec<String>,
    prompt_cache_identity: PromptCacheModelIdentity,
    output_selection: ReplicatedTextOutputSelection,
}

impl PreparedReplicatedTextContract {
    /// Returns the authoritative selected realization.
    pub const fn selected(&self) -> &SelectedReplicatedTextRealization {
        &self.selected
    }

    /// Returns the validated exact materialization tasks.
    pub fn materialization_tasks(&self) -> &[ReplicatedTextMaterializationTask] {
        &self.tasks
    }

    /// Returns the architecture-derived identity coupled to this proof.
    pub const fn prompt_cache_identity(&self) -> &PromptCacheModelIdentity {
        &self.prompt_cache_identity
    }

    /// Returns the architecture-declared causal output projection.
    pub const fn output_selection(&self) -> ReplicatedTextOutputSelection {
        self.output_selection
    }

    fn into_parts(
        self,
    ) -> (
        SelectedReplicatedTextRealization,
        Vec<ReplicatedTextMaterializationTask>,
        Vec<String>,
        PromptCacheModelIdentity,
        ReplicatedTextOutputSelection,
    ) {
        (
            self.selected,
            self.tasks,
            self.addressable_parameters,
            self.prompt_cache_identity,
            self.output_selection,
        )
    }
}

/// Validates a concrete architecture against its authoritative selection and
/// produces the unforgeable contract consumed by the neutral constructor.
pub fn prepare_replicated_text_contract<A, B, S>(
    architecture: &A,
    source_architecture: Option<&A>,
    selected: SelectedReplicatedTextRealization,
    expected_prompt_cache_architecture_identity: &str,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedReplicatedTextContract, String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: ReplicatedTextArchitecture<B, S>,
    A::Error: std::fmt::Display,
{
    prepare_replicated_text_contract_with_addressable_parameters::<A, B, S>(
        architecture,
        source_architecture,
        selected,
        expected_prompt_cache_architecture_identity,
        std::iter::empty::<&str>(),
        context,
    )
}

/// Validates a concrete architecture while assigning an exact parameter set
/// to independently addressable storage.
///
/// Addressable parameters remain part of full topology, shape, owner, source,
/// and executable-format validation. Only their ordinary materialization tasks
/// are removed after that validation succeeds.
pub fn prepare_replicated_text_contract_with_addressable_parameters<'a, A, B, S>(
    architecture: &A,
    source_architecture: Option<&A>,
    selected: SelectedReplicatedTextRealization,
    expected_prompt_cache_architecture_identity: &str,
    addressable_parameters: impl IntoIterator<Item = &'a str>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedReplicatedTextContract, String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: ReplicatedTextArchitecture<B, S>,
    A::Error: std::fmt::Display,
{
    if selected.requirements().block_refinement() != architecture.block_refinement_geometry()
        || source_architecture.is_some_and(|source| {
            source.block_refinement_geometry() != architecture.block_refinement_geometry()
        })
    {
        return Err("cold text invocation geometry differs from constructed architecture".into());
    }
    if selected.requirements().supports_chunked_prefill() && !A::supports_chunked_prefill() {
        return Err(
            "cold chunked-prefill declaration disagrees with constructed architecture".into(),
        );
    }
    prepare_layered_text_contract_with_addressable_parameters::<A, B, S>(
        architecture,
        source_architecture,
        selected,
        expected_prompt_cache_architecture_identity,
        architecture.text_output_selection(),
        addressable_parameters,
        context,
    )
}

/// Validates iterative geometry and the shared parameter/state construction proof.
/// The source and executable retain every sequence position; causal output slicing
/// is absent from this prepared contract.
pub fn prepare_block_refinement_contract<A, B, S>(
    architecture: &A,
    source_architecture: Option<&A>,
    selected: SelectedReplicatedTextRealization,
    expected_prompt_cache_architecture_identity: &str,
    addressable_parameters: impl IntoIterator<Item = impl AsRef<str>>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedReplicatedTextContract, String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: crate::generation::refinement::architecture::BlockRefinementArchitecture<B, S>,
{
    if selected.requirements().block_refinement() != Some(architecture.refinement_geometry())
        || source_architecture.is_some_and(|source| {
            source.refinement_geometry() != architecture.refinement_geometry()
        })
    {
        return Err("cold block-refinement geometry differs from constructed architecture".into());
    }
    let names = addressable_parameters
        .into_iter()
        .map(|name| name.as_ref().to_owned())
        .collect::<Vec<_>>();
    prepare_layered_text_contract_with_addressable_parameters::<A, B, S>(
        architecture,
        source_architecture,
        selected,
        expected_prompt_cache_architecture_identity,
        ReplicatedTextOutputSelection::AllSequencePositions,
        names.iter().map(String::as_str),
        context,
    )
}

/// Validates a layered causal architecture against an authoritative text selection.
///
/// Composite ingress supplies its architecture-owned input directly, while this
/// proof preserves the same parameter, state, identity, and output-selection
/// authority as ordinary text construction.
pub fn prepare_layered_text_contract<A, B, S>(
    architecture: &A,
    source_architecture: Option<&A>,
    selected: SelectedReplicatedTextRealization,
    expected_prompt_cache_architecture_identity: &str,
    output_selection: ReplicatedTextOutputSelection,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedReplicatedTextContract, String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    A::Error: std::fmt::Display,
{
    prepare_layered_text_contract_with_addressable_parameters::<A, B, S>(
        architecture,
        source_architecture,
        selected,
        expected_prompt_cache_architecture_identity,
        output_selection,
        std::iter::empty::<&str>(),
        context,
    )
}

/// Validates a layered causal architecture with independently addressable parameters.
pub fn prepare_layered_text_contract_with_addressable_parameters<'a, A, B, S>(
    architecture: &A,
    source_architecture: Option<&A>,
    selected: SelectedReplicatedTextRealization,
    expected_prompt_cache_architecture_identity: &str,
    output_selection: ReplicatedTextOutputSelection,
    addressable_parameters: impl IntoIterator<Item = &'a str>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedReplicatedTextContract, String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    A::Error: std::fmt::Display,
{
    let mut addressable_parameters = addressable_parameters
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    validate_selected_state(&selected)?;
    validate_architecture_geometry::<A, B, S>(architecture, &selected)?;
    if let Some(source) = source_architecture {
        validate_architecture_geometry::<A, B, S>(source, &selected)?;
    }
    let has_transform = selected.uses_weight_transform();
    if has_transform != source_architecture.is_some() {
        return Err(
            "selected transform tasks and source-format architecture ownership disagree".into(),
        );
    }
    let validate_parameters = |architecture: &A, selected_formats| {
        let description = architecture
            .parameter_description(context)
            .map_err(|error| error.to_string())?;
        validate_architecture_parameters(&description, &selected, selected_formats)
    };
    if let Some(source) = source_architecture {
        validate_parameters(source, false)?;
    }
    let constructed_companions = validate_parameters(architecture, true)?;
    let tasks = prepare_materialization_tasks(
        &selected,
        constructed_companions,
        &mut addressable_parameters,
    )?;
    let state = PartitionState::new(selected.state().layout().clone(), 0)
        .map_err(|error| error.to_string())?;
    let prompt_cache_identity = state
        .prompt_cache_identity::<B, A>(architecture, Default::default())
        .map_err(|error| error.to_string())?;
    if prompt_cache_identity.architecture_fingerprint()
        != expected_prompt_cache_architecture_identity
        || prompt_cache_identity.layer_count() != selected.state().layout().len()
        || prompt_cache_identity.global_layer_start() != 0
        || prompt_cache_identity.global_layer_end() != selected.state().layout().len()
        || prompt_cache_identity.topology() != &Default::default()
    {
        return Err("architecture prompt-cache identity differs from selection".into());
    }
    Ok(PreparedReplicatedTextContract {
        selected,
        tasks,
        addressable_parameters: addressable_parameters.into_iter().collect(),
        prompt_cache_identity,
        output_selection,
    })
}

fn prepare_materialization_tasks(
    selected: &SelectedReplicatedTextRealization,
    mut constructed_companions: BTreeMap<String, Vec<ReplicatedTextOutputCompanion>>,
    addressable_parameters: &mut BTreeSet<String>,
) -> Result<Vec<ReplicatedTextMaterializationTask>, String> {
    let mut tasks =
        replicated_text_materialization_tasks(selected).map_err(|error| error.to_string())?;
    let selected_parameter_names = tasks
        .iter()
        .flat_map(|task| {
            std::iter::once(task.name().to_owned()).chain(
                task.output_companions()
                    .iter()
                    .map(|companion| companion.name().to_owned()),
            )
        })
        .collect::<BTreeSet<_>>();
    if !addressable_parameters.is_subset(&selected_parameter_names) {
        return Err(format!(
            "addressable parameter catalog contains unknown selected parameters: {:?}",
            addressable_parameters
                .difference(&selected_parameter_names)
                .collect::<Vec<_>>()
        ));
    }
    let addressable_companions = addressable_parameters
        .iter()
        .filter_map(|name| tasks.iter().find(|task| task.name() == name))
        .flat_map(|task| task.output_companions())
        .map(|companion| companion.name().to_owned())
        .collect::<Vec<_>>();
    addressable_parameters.extend(addressable_companions);
    for task in &tasks {
        let mut actual = constructed_companions
            .remove(task.name())
            .unwrap_or_default();
        actual.sort_by(|left, right| {
            left.role()
                .cmp(&right.role())
                .then_with(|| left.name().cmp(right.name()))
        });
        let expected = task.output_companions();
        let agrees = actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(actual, expected)| {
                actual.name() == expected.name()
                    && actual.role() == expected.role()
                    && actual.logical_shape() == expected.logical_shape()
                    && actual.owner().refines_storage_owner(expected.owner())
            });
        if !agrees {
            return Err(format!(
                "constructed output companions for {:?} differ from authoritative selection: lowering={:?}, executable={:?}, constructed={:?}, selected={:?}, retained={:?}",
                task.name(),
                task.lowering(),
                task.executable(),
                actual
                    .iter()
                    .map(|companion| (
                        companion.name(),
                        companion.role(),
                        companion.logical_shape(),
                        companion.owner()
                    ))
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|companion| (
                        companion.name(),
                        companion.role(),
                        companion.logical_shape(),
                        companion.owner()
                    ))
                    .collect::<Vec<_>>(),
                selected
                    .requirements()
                    .parameters()
                    .iter()
                    .filter_map(|parameter| {
                        parameter
                            .linear_companion()
                            .filter(|(_, primary)| *primary == task.name())
                            .map(|(role, primary)| (parameter.name(), role, primary))
                    })
                    .collect::<Vec<_>>(),
            ));
        }
    }
    if !constructed_companions.is_empty() {
        return Err(format!(
            "output companion catalog contains unknown materialization tasks: {:?}",
            constructed_companions.keys().collect::<Vec<_>>()
        ));
    }
    tasks.retain(|task| !addressable_parameters.contains(task.name()));
    Ok(tasks)
}

impl<S> ReplicatedTextSessionReport<S> {
    /// Returns the selected resident or bounded execution class.
    pub const fn execution(&self) -> ExecutionResidency {
        self.execution
    }

    /// Returns parameter residency from the installed execution policy.
    pub const fn residency(&self) -> Option<&crate::ResidencyReport> {
        self.residency.as_ref()
    }

    /// Returns dense streaming counters from the installed execution policy.
    pub const fn dense_stream(&self) -> Option<&crate::DenseDiskStreamReport> {
        self.dense_stream.as_ref()
    }

    /// Returns backend-native mutable-state residency details.
    pub const fn state_report(&self) -> &S {
        &self.state_report
    }

    /// Returns this rank's durable observation of the latest transaction decision.
    pub const fn distributed_commit(&self) -> Option<DistributedCommitOutcome> {
        self.distributed_commit
    }
}

fn bind_replicated_parameter_storage<A, B, M>(
    mechanisms: &mut M,
    prepared: Option<crate::PreparedReplicatedParameterBindings>,
    weights: crate::ReplicatedWeightOptions<M::WeightStorage>,
    architecture: &mut A,
    selected: &SelectedReplicatedTextRealization,
) -> Result<M::UnitStorage, M::Error>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    A: LayeredArchitecture<B, M::State>,
    M: ReplicatedTextSessionMechanisms<A, B>,
{
    use crate::BindReplicatedParameterStorage;
    mechanisms
        .take_parameter_storage()?
        .bind(prepared, weights, architecture, selected)
        .map_err(M::parameter_storage_error)
}

/// Constructs one complete replicated-text session from selected policy and mechanisms.
pub fn construct_replicated_text_session<A, B, M>(
    architecture: A,
    source_architecture: Option<A>,
    prepared: PreparedReplicatedTextContract,
    mechanisms: M,
    weights: crate::ReplicatedWeightOptions<M::WeightStorage>,
    context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
) -> Result<
    ReplicatedTextSession<A, B, M>,
    ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    construct_replicated_text_session_with_execution(
        architecture,
        source_architecture,
        prepared,
        mechanisms,
        weights,
        DirectReplicatedTextExecution,
        context,
    )
}

/// Constructs one replicated text session with an additive unit-execution strategy.
///
/// Architecture-owned prepared execution classes use this shared entry point
/// after validating their additional proof. The surrounding lifecycle remains
/// identical to ordinary replicated text construction.
pub fn construct_replicated_text_session_with_execution<A, B, M, D>(
    mut architecture: A,
    source_architecture: Option<A>,
    prepared: PreparedReplicatedTextContract,
    mut mechanisms: M,
    weights: crate::ReplicatedWeightOptions<M::WeightStorage>,
    driver: D,
    context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
) -> Result<
    ReplicatedTextSession<A, B, M, D>,
    ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedRuntimeExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    let (mut selected, tasks, addressable_parameters, prompt_cache_identity, output_selection) =
        prepared.into_parts();
    let cache_workers = crate::cache::live::CacheExecutionContext::default();
    selected.bind_cache_workers(&cache_workers);
    let invocations = architecture
        .execution_unit_storage_map()
        .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
    invocations
        .validate_layout(selected.requirements().execution_units())
        .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
    let units = construct_units::<A, B, M::State>(&architecture, &invocations, context)
        .map_err(ReplicatedTextSessionError::Architecture)?;
    let source_units = source_architecture
        .as_ref()
        .map(|source| {
            let source_map = source
                .execution_unit_storage_map()
                .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
            if source_map != invocations {
                return Err(ReplicatedTextSessionError::Contract(
                    "source parameter ownership differs from selected target".into(),
                ));
            }
            construct_units::<A, B, M::State>(source, &invocations, context)
                .map_err(ReplicatedTextSessionError::Architecture)
        })
        .transpose()?;
    let task_partition =
        crate::plan_replicated_text_materialization_tasks(&tasks, invocations.storage_layout())
            .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
    let mut bindings = mechanisms
        .parameter_source()
        .map(|store| {
            crate::exact_parameter_materialization::prepare_replicated_parameter_bindings::<
                A,
                B,
                M::State,
                M::Parameters,
            >(
                store,
                &architecture,
                &units,
                &invocations,
                source_architecture.as_ref().zip(source_units.as_deref()),
                None,
                None,
                &task_partition,
                &tasks,
                &addressable_parameters,
                context,
            )
        })
        .transpose()
        .map_err(M::parameter_storage_error)
        .map_err(ReplicatedTextSessionError::Mechanism)?;
    let parameter_metadata = if let Some(bindings) = bindings.as_mut() {
        ReplicatedParameterMetadata::take_from(bindings)
    } else {
        mechanisms.observe_prebound_parameter_tasks(&task_partition, &tasks);
        ReplicatedParameterMetadata {
            report: mechanisms
                .prebound_materialization_report()
                .map_err(ReplicatedTextSessionError::Mechanism)?,
            ..Default::default()
        }
    };
    let state = realize_live_state(
        &mut mechanisms,
        selected.state(),
        Some(&prompt_cache_identity),
        context,
    )
    .map_err(ReplicatedTextSessionError::Mechanism)?;
    validate_realized_state(&state, selected.state())?;
    let selected_state = SessionStateRealization::Stateful(selected.state().clone());
    let storage = bind_replicated_parameter_storage::<A, B, M>(
        &mut mechanisms,
        bindings,
        weights,
        &mut architecture,
        &selected,
    )
    .map_err(ReplicatedTextSessionError::Mechanism)?;
    let execution = match selected.residency() {
        LayerWeightResidency::FullyResident => {
            let policy =
                install_resident_policy::<A, B, M>(storage, units, context).map_err(|error| {
                    ReplicatedTextSessionError::Mechanism(M::parameter_storage_error(error))
                })?;
            ReplicatedTextRuntime {
                kind: ReplicatedTextRuntimeKind::Resident(Box::new(LayerwiseRuntime::new(
                    architecture,
                    policy,
                ))),
            }
        }
        LayerWeightResidency::LayerwiseHost(_) | LayerWeightResidency::DenseDiskStream(_) => {
            let policy = install_bounded_policy::<A, B, M>(storage);
            ReplicatedTextRuntime {
                kind: ReplicatedTextRuntimeKind::Bounded(Box::new(LayerwiseRuntime::new(
                    architecture,
                    policy,
                ))),
            }
        }
    };
    Ok(ReplicatedTextSession {
        _cache_workers: cache_workers,
        selected,
        selected_state,
        execution,
        driver,
        state,
        mechanisms,
        parameter_metadata,
        installed_parameters: None,
        partition_parameters: None,
        prompt_cache_identity: Some(prompt_cache_identity),
        committed_prompt_input_identity: None,
        local_token_prefix: Some(Default::default()),
        next_commit_epoch: DistributedCommitEpoch::FIRST,
        complete_text_prefill: false,
        active_commit_epoch: None,
        last_commit_outcome: None,
        successful_state_restorations: Some(0),
        control_identity: std::sync::Arc::new(()),
        control_fence: None,
        output_selection,
        backend: PhantomData,
    })
}

/// Constructs a partitioned strategy through the ordinary replicated-text session lifecycle.
///
/// Rank-local architecture construction prepares `binding`; this function only validates its
/// state/cache ownership and installs it behind the same session implementation used by ordinary
/// replicated execution. Partition strategies need not and cannot manufacture a full-graph
/// [`ReplicatedTextRuntime`].
pub fn construct_replicated_text_session_with_runtime<A, B, M, D>(
    binding: PreparedPartitionedSessionRuntime<D::Runtime, M::State>,
    mut mechanisms: M,
    driver: D,
) -> Result<
    ReplicatedTextSession<A, B, M, D>,
    ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    let PreparedPartitionedSessionRuntime {
        cache_workers,
        selected,
        parameters,
        parameter_metadata,
        runtime,
        state,
        selected_state,
        partition_state,
        prompt_cache_identity,
        output_selection,
    } = binding;
    match selected_state.state() {
        Some(local) => {
            validate_realized_state(&state, local)?;
            let identity = prompt_cache_identity.as_ref().ok_or_else(|| {
                ReplicatedTextSessionError::Contract(
                    "stateful partition is missing its rank-local cache identity".into(),
                )
            })?;
            let local_layers = identity
                .global_layer_end()
                .checked_sub(identity.global_layer_start());
            if identity.layer_count() != selected.state().layout().len()
                || local_layers != Some(local.layout().len())
                || identity.global_layer_end() > identity.layer_count()
            {
                return Err(ReplicatedTextSessionError::Contract(
                    "rank-local cache identity differs from selected state geometry".into(),
                ));
            }
            let partition = partition_state.as_ref().ok_or_else(|| {
                ReplicatedTextSessionError::Contract(
                    "stateful runtime lost its exact partition state authority".into(),
                )
            })?;
            if partition.global_layers()
                != (identity.global_layer_start()..identity.global_layer_end())
                || partition.layout() != local.layout()
            {
                return Err(ReplicatedTextSessionError::Contract(
                    "partition state authority differs from cache identity or local state".into(),
                ));
            }
            let expected = selected
                .state()
                .for_partitioned_geometry(partition)
                .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
            if &expected != local {
                return Err(ReplicatedTextSessionError::Contract(
                    "rank-local state realization is not the selected global interval".into(),
                ));
            }
        }
        None => {
            if prompt_cache_identity.is_some()
                || state.optional_layout().is_some()
                || partition_state.is_some()
            {
                return Err(ReplicatedTextSessionError::Contract(
                    "stateless partition owns state or a prompt-cache shard identity".into(),
                ));
            }
        }
    }
    let parameter_metadata = match parameter_metadata {
        Some(metadata) => metadata,
        None => ReplicatedParameterMetadata {
            report: mechanisms
                .prebound_materialization_report()
                .map_err(ReplicatedTextSessionError::Mechanism)?,
            ..Default::default()
        },
    };
    Ok(ReplicatedTextSession {
        _cache_workers: cache_workers,
        selected,
        selected_state,
        execution: runtime,
        driver,
        state,
        mechanisms,
        parameter_metadata,
        installed_parameters: None,
        partition_parameters: Some(parameters),
        prompt_cache_identity,
        committed_prompt_input_identity: None,
        local_token_prefix: Some(Default::default()),
        next_commit_epoch: DistributedCommitEpoch::FIRST,
        complete_text_prefill: false,
        active_commit_epoch: None,
        last_commit_outcome: None,
        successful_state_restorations: Some(0),
        control_identity: std::sync::Arc::new(()),
        control_fence: None,
        output_selection,
        backend: PhantomData,
    })
}

pub(crate) fn construct_units<A, B, S>(
    architecture: &A,
    invocations: &crate::ExecutionUnitAddressMap,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<Vec<A::Unit>, A::Error>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
{
    let count = invocations.storage_layout().len();
    let mut units = Vec::with_capacity(count);
    for ordinal in 0..count {
        let storage = invocations
            .storage_location(ordinal)
            .expect("validated parameter storage contains every ordinal");
        units.push(architecture.build_storage_unit(storage, context)?);
    }
    Ok(units)
}

impl<A, B, M, D> ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    /// Returns the aggregate report captured by the neutral construction
    /// driver after exact materialization preparation completed.
    pub const fn materialization_report(
        &self,
    ) -> Option<&oi_kit_inference_checkpoint::quantization::WeightMaterializationReport> {
        self.parameter_metadata.report.as_ref()
    }

    /// Adds completed native observations for separately prepared auxiliary
    /// modules. This changes telemetry only; selected requirements and resource
    /// authority remain with the construction driver.
    pub fn record_auxiliary_materialization(
        &mut self,
        report: oi_kit_inference_checkpoint::quantization::WeightMaterializationReport,
    ) {
        self.parameter_metadata
            .report
            .get_or_insert_with(Default::default)
            .merge(report);
    }

    /// Exact materialization contracts for parameters actually selected at construction.
    pub fn parameter_materialization_tasks(&self) -> &[ReplicatedTextMaterializationTask] {
        self.selected.materialization_tasks()
    }

    /// Complete global parameter topology retained by partition construction.
    /// Clones share immutable declarations; no residency unit or native tensor
    /// is acquired. Ordinary construction returns `None`.
    pub fn partition_parameter_description(
        &self,
    ) -> Option<&std::sync::Arc<crate::ArchitectureParameterDescription>> {
        self.partition_parameters.as_ref()
    }

    /// Architecture and executor hook facts retained with partition construction.
    pub fn partition_observation_hooks(&self) -> Option<crate::inspection::ObservationHookSupport> {
        self.partition_parameters
            .as_ref()
            .map(|_| D::observation_hooks(&self.execution))
    }

    /// Describes prepared physical slots without acquiring their residency units.
    pub fn parameter_declarations(&self) -> &[oi_kit_inference_nn::ParameterMetadata] {
        &self.parameter_metadata.declarations
    }

    /// Exact prepared source slots.
    pub fn prepared_parameter_slots(
        &self,
    ) -> &[crate::parameter_operations::PreparedParameterSlot] {
        &self.parameter_metadata.slots
    }

    /// Describes hypothetical prepared geometry from this session's retained
    /// local binding metadata and selected local state. This is not a live-state
    /// observation: the query supplies the prefix and horizon. No unit is
    /// acquired, native value inspected, or execution advanced.
    pub fn describe_prepared_resources(
        &self,
        query: &crate::execution_resources::PreparedResourceQuery,
    ) -> Result<
        oi_kit_inference_core::resources::ResourceDescription,
        oi_kit_inference_core::resources::ResourceDescriptionError,
    > {
        crate::execution_resources::describe_prepared_resources(
            &self.selected,
            &self
                .selected_state
                .state()
                .map(|state| crate::execution_resources::PreparedStateResource {
                    owner: "target",
                    state,
                })
                .into_iter()
                .collect::<Vec<_>>(),
            self.prepared_parameter_slots(),
            self.parameter_declarations(),
            query,
        )
    }

    /// Borrows the statically paired unit-execution strategy for generic telemetry.
    pub const fn execution_strategy(&self) -> &D {
        &self.driver
    }

    /// Trained iterative geometry checked by the prepared construction contract.
    pub fn block_refinement_geometry(
        &self,
    ) -> Option<crate::generation::refinement::architecture::BlockRefinementGeometry> {
        self.selected.requirements().block_refinement()
    }

    /// Traverses loaded parameter slots at a caller-established quiescent boundary.
    /// The visitor must prepare fallible work before publishing replacement handles.
    pub fn visit_loaded_parameters(
        &mut self,
        visitor: &mut dyn oi_kit_inference_nn::ParameterSlotVisitor<B::Tensor>,
    ) -> bool {
        D::visit_loaded_parameters(&mut self.execution, visitor)
    }

    /// Performs bounded work while the selected static or unit owner is retained.
    pub fn with_parameter_slots(
        &mut self,
        location: &crate::parameter_operations::PreparedParameterLocation,
        operation: &mut crate::parameter_operations::ParameterSlotOperation<
            '_,
            B::Tensor,
            M::PolicyError,
        >,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<bool, crate::LayerwiseAcquireError<A::Error, M::PolicyError>> {
        D::with_parameter_slots(&mut self.execution, location, operation, context)
    }

    /// Publishes completed replacements after resetting incompatible mutable state.
    pub fn publish_parameter_replacements(
        &mut self,
        values: &BTreeMap<String, B::Tensor>,
        active: bool,
    ) -> Result<bool, M::PolicyError> {
        D::publish_parameter_replacements(&mut self.execution, values, active)
    }

    /// Invalidates native snapshots after a completed parameter publication.
    /// Call only after resetting incompatible mutable state and publishing all slots.
    pub fn invalidate_parameter_snapshots(&mut self) {
        self.control_identity = std::sync::Arc::new(());
    }

    /// Runs one direct forward and returns the complete architecture output.
    pub fn forward(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
    {
        self.forward_with_observer(tokens, mask, context, &mut crate::NoopObserver)
    }

    /// Runs one direct forward with unit and final-logits observation and intervention.
    pub fn forward_with_observer<O>(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            let pass = tokens
                .shape()
                .last()
                .copied()
                .filter(|length| *length > 1)
                .map_or(ExpertPass::Decode, |_| ExpertPass::Prefill);
            let (output, checkpoint, forward_context) =
                session.execute_with_observer(tokens, mask, pass, context, observer)?;
            session.publish(output, checkpoint, forward_context, context, observer)
        })
    }

    /// Runs a complete architecture invocation without causal row selection.
    /// Output publication, all-rank agreement, state rollback and completion
    /// use the same lifecycle as ordinary decoding.
    pub fn sequence_output<'a>(
        &mut self,
        input: A::Input<'a>,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.sequence_output_with_observer(input, pass, context, &mut crate::NoopObserver)
    }

    /// Runs a complete architecture invocation through the ordinary transaction.
    /// Context outputs and position-score matrices preserve their architecture
    /// semantics. This operation performs no causal slicing or token commitment.
    pub fn sequence_output_with_observer<'a, O>(
        &mut self,
        input: A::Input<'a>,
        pass: ExpertPass,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            let (output, checkpoint, forward_context) =
                session.execute_input_with_observer(input, pass, context, observer)?;
            session.publish(output, checkpoint, forward_context, context, observer)
        })
    }

    /// Encodes authoritative context through the ordinary residency and completion transaction.
    pub fn encode_block_context_with_observer<O>(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: crate::generation::refinement::architecture::BlockRefinementArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.sequence_output_with_observer(
            A::context_input(tokens, mask),
            ExpertPass::Prefill,
            context,
            observer,
        )
    }

    /// Refines a complete tentative canvas without selecting a causal final row.
    /// The architecture preserves authoritative history and owns visibility.
    pub fn refine_block_with_observer<O>(
        &mut self,
        canvas: &B::Tensor,
        feedback: Option<&B::Tensor>,
        mask: Option<&B::Tensor>,
        pass: ExpertPass,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: crate::generation::refinement::architecture::BlockRefinementArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.sequence_output_with_observer(
            A::refinement_input(canvas, feedback, mask),
            pass,
            context,
            observer,
        )
    }

    fn select_text_output(
        &mut self,
        output: B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, M::Error> {
        match self.output_selection.sequence_index() {
            Some(index) => self.mechanisms.index_text_output(output, index, context),
            None => Ok(output),
        }
    }

    /// Runs prompt processing and selects the architecture-declared text output.
    pub fn prefill(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
    {
        self.prefill_with_observer(tokens, mask, context, &mut crate::NoopObserver)
    }

    /// Runs observed prompt processing and selects the declared text output.
    pub fn prefill_with_observer<O>(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let input = A::text_input(tokens, mask);
        self.prefill_input_with_observer(input, context, observer)
    }

    /// Runs ordinary target prefill and returns its architecture-owned prediction capture.
    ///
    /// Both tensors come from the same transaction and are returned only after
    /// canonical output publication succeeds.  Missing capture rolls state back
    /// exactly like a failed output projection.
    pub fn prefill_prediction_target(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        (B::Tensor, B::Tensor),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: ReplicatedTextArchitecture<B, M::State>,
    {
        let input = A::text_input(tokens, mask);
        self.prefill_input_prediction_target(input, context)
            .map(|(output, capture, _)| (output, capture))
    }

    /// Runs architecture-prepared target prefill and returns logits, its exact
    /// additive capture, and the forward context used by request continuations.
    pub fn prefill_input_prediction_target<'a>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        (B::Tensor, B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.prefill_input_prediction_target_observed(input, context, &mut crate::NoopObserver)
    }

    /// Runs target prefill with internal hooks and the ordinary observation
    /// transaction, retaining the exact target capture and context from that
    /// same forward. Callers that retain continuation tensors must complete them
    /// before advancing another invocation.
    pub fn prefill_input_prediction_target_observed<'a, O>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            session.prediction_target_input_inner(input, ExpertPass::Prefill, context, observer)
        })
    }

    fn prediction_target_input_inner<'a, O>(
        &mut self,
        input: A::Input<'a>,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let (output, checkpoint, forward_context) =
            self.execute_input_before_publication(input, pass, context, observer)?;
        let capture = D::prediction_target_capture(&mut self.execution, &forward_context, context)
            .map_err(widen_infallible);
        let local_success = matches!(&capture, Ok(Some(_)));
        let agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::PredictionTargetCapture,
            local_success,
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        let capture = match capture {
            Ok(Some(capture)) if agreed => capture,
            Ok(Some(_)) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "another rank could not prepare the prediction target capture".into(),
                    ),
                    context,
                );
            }
            Ok(None) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "prediction target pass did not retain its declared hidden capture".into(),
                    ),
                    context,
                );
            }
            Err(error) => return self.rollback_failure(checkpoint, error, context),
        };
        let capture_publication =
            D::publish_prediction_target_capture(&mut self.execution, capture, context);
        let capture_publication_agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::PredictionTargetCapturePublication,
            capture_publication.is_ok(),
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        let capture = match capture_publication {
            Ok(capture) if capture_publication_agreed => capture,
            Ok(_) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "another rank failed to publish the prediction target capture".into(),
                    ),
                    context,
                );
            }
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        let (output, checkpoint, forward_context) =
            self.publish_observed_output_transaction(output, checkpoint, forward_context, context)?;
        self.publish_with_context(
            output,
            checkpoint,
            forward_context,
            context,
            observer,
            false,
            &[],
        )
        .map(|(output, forward)| (output, capture, forward))
    }

    /// Agrees request preparation and the selected prefill branch before any rank
    /// enters ordinary execution or starts a chunk cursor.
    pub(crate) fn prepare_prefill<V>(
        &mut self,
        prepared: Result<V, A::Error>,
        describe: impl FnOnce(&V) -> crate::prefill::PrefillRequestDescriptor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<V, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        let description = prepared.as_ref().ok().map(describe);
        let words = description.map_or([0; 5], |value| {
            [
                value.tokens as u64,
                value.chunk_tokens.is_some() as u64,
                value.chunk_tokens.unwrap_or(0) as u64,
                0,
                0,
            ]
        });
        let local = self.ensure_commit_resolved().and_then(|()| {
            let prepared = prepared.map_err(ReplicatedTextSessionError::Architecture)?;
            let description = description.expect("successful preparation has a descriptor");
            if description.tokens == 0 || description.chunk_tokens == Some(0) {
                return Err(ReplicatedTextSessionError::Contract(
                    "invalid prefill request extent".into(),
                ));
            }
            Ok(prepared)
        });
        self.agree_prefill_preflight(
            crate::DistributedExecutionPhase::PrefillPreparation,
            1,
            words,
            local,
            context,
        )
    }

    fn agree_prefill_preflight<V>(
        &mut self,
        phase: crate::DistributedExecutionPhase,
        operation: u64,
        values: [u64; 5],
        local: Result<V, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<V, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if D::PARTITIONED_SESSION && !D::DISTRIBUTED_DESCRIPTOR_AGREEMENT {
            return Err(ReplicatedTextSessionError::Contract(
                "partitioned prefill requires selected exact request agreement".into(),
            ));
        }
        let descriptor = [
            operation,
            self.next_commit_epoch.value(),
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            0,
        ];
        let agreement = D::agree_distributed_descriptor(
            &mut self.execution,
            phase,
            local.is_ok(),
            descriptor,
            context,
        )
        .map_err(widen_infallible)
        .inspect_err(|_| self.control_fence = Some(phase));
        match (local, agreement) {
            (Err(error), _) => Err(error),
            (_, Err(error)) => Err(error),
            (Ok(value), Ok(true)) => Ok(value),
            (Ok(_), Ok(false)) => Err(ReplicatedTextSessionError::Contract(format!(
                "distributed prefill preparation or descriptor disagreed at {phase:?}"
            ))),
        }
    }

    /// Admits a complete composite prompt and erases the selected chunked request.
    pub fn start_composite_prefill(
        &mut self,
        input: Result<CompositePrompt<B::Tensor, A::InputPartPlan>, oi_kit_inference_nn::Error>,
        max_tokens: usize,
        capture: Option<oi_kit_inference_core::capture::CaptureRequestShape>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        crate::prefill::ErasedPrefillCursor,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: crate::composite_execution::CompositeArchitecture<
            B,
            M::State,
            Error = oi_kit_inference_nn::Error,
        >,
        A::PrefillRequest: 'static,
        <A::PrefillRequest as crate::prefill::ChunkedPrefillRequest<A, B, M::State>>::Continuation:
            'static,
    {
        use crate::prefill::{
            ChunkedPrefillRequest, ErasedPrefillCursor, PrefillRequestDescriptor,
        };

        let input = input.and_then(|input| {
            if let Some(capture) = capture {
                let [batch, sequence] = input.1.decoder_shape();
                capture
                    .validate_prefill(batch, sequence)
                    .map_err(oi_kit_inference_nn::Error::from)?;
            }
            Ok(input)
        });
        let (prepared, admitted, identity) = self.prepare_prefill(
            input,
            |(_, admitted, _)| PrefillRequestDescriptor {
                tokens: admitted.decoder_positions() as usize,
                chunk_tokens: Some(max_tokens),
            },
            context,
        )?;
        let request = A::prepare_prefill_request(prepared, admitted, context);
        let chunk_tokens = request.as_ref().map_or(max_tokens, |request| {
            max_tokens.min(request.maximum_chunk_tokens())
        });
        self.start_prefill(request, chunk_tokens, identity, context)
            .map(ErasedPrefillCursor::chunked::<A, B, M::State>)
    }

    /// Reports the retained realization's support for partial prefill invocations.
    pub fn prefill_chunking_support(&self) -> Result<(), &'static str> {
        self.selected.prefill_chunking_support()
    }

    /// Starts an architecture-admitted request without advancing mutable model state.
    /// Fallible preparation and exact request extents agree on every participant.
    /// The complete-input cache identity is published only when the final chunk commits.
    pub fn start_prefill<R>(
        &mut self,
        request: Result<R, A::Error>,
        chunk_tokens: usize,
        input_identity: Option<PreparedInputCacheIdentity>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        crate::prefill::PrefillCursor<R, R::Continuation>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: 'static,
        R: crate::prefill::ChunkedPrefillRequest<A, B, M::State>,
    {
        let tokens = request.as_ref().map_or(0, |request| request.token_count());
        let maximum = request
            .as_ref()
            .map_or(0, |request| request.maximum_chunk_tokens());
        let local = (|| {
            self.ensure_commit_resolved()?;
            self.selected
                .prefill_chunking_support()
                .map_err(|error| ReplicatedTextSessionError::Contract(error.into()))?;
            if !self.selected.exact_completion_available() {
                return Err(ReplicatedTextSessionError::Contract(
                    "prefill request continuations require exact completion support".into(),
                ));
            }
            let request = request.map_err(ReplicatedTextSessionError::Architecture)?;
            if tokens == 0 || chunk_tokens == 0 || chunk_tokens > maximum {
                return Err(ReplicatedTextSessionError::Contract(
                    "invalid admitted prefill chunk extent".into(),
                ));
            }
            Ok(request)
        })();
        let request = self.agree_prefill_preflight(
            crate::DistributedExecutionPhase::PrefillStart,
            2,
            [tokens as u64, chunk_tokens as u64, maximum as u64, 0, 0],
            local,
            context,
        )?;
        Ok(crate::prefill::PrefillCursor {
            request,
            continuation: None,
            position: 0,
            tokens,
            chunk_tokens,
            session: self.control_identity.clone(),
            input_identity,
        })
    }

    /// Advances one prefill chunk through the ordinary transaction, completion and
    /// observation lifecycle. A rolled-back failure leaves the cursor and committed
    /// prefix unchanged. Restoration errors propagate through the ordinary driver;
    /// an unchanged cursor alone does not establish successful rollback.
    pub fn advance_prefill<R, O>(
        &mut self,
        cursor: &mut crate::prefill::PrefillCursor<R, R::Continuation>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        crate::prefill::PrefillAdvance<B::Tensor>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: 'static,
        R: crate::prefill::ChunkedPrefillRequest<A, B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let end = cursor
            .position
            .saturating_add(cursor.chunk_tokens)
            .min(cursor.tokens);
        let local = self.ensure_commit_resolved().and_then(|()| {
            if !std::sync::Arc::ptr_eq(&cursor.session, &self.control_identity)
                || cursor.is_complete()
                || end <= cursor.position
            {
                return Err(ReplicatedTextSessionError::Contract(
                    "prefill cursor belongs to another session or is complete".into(),
                ));
            }
            Ok(())
        });
        self.agree_prefill_preflight(
            crate::DistributedExecutionPhase::PrefillStep,
            3,
            [
                cursor.tokens as u64,
                cursor.chunk_tokens as u64,
                cursor.position as u64,
                end as u64,
                cursor.continuation.is_some() as u64,
            ],
            local,
            context,
        )?;
        let range = cursor.position..end;
        let (output, continuation) =
            self.with_observation_transaction(observer, |session, observer| {
                // Construction may fail before invoking the borrowed-input callback.
                // Those ranks must still enter the same InputPreparation agreement.
                let execution = cursor.request.with_chunk(
                    range.clone(),
                    cursor.continuation.as_ref(),
                    |input| {
                        session.execute_input_result_with_observer(
                            Ok(input),
                            ExpertPass::Prefill,
                            context,
                            observer,
                        )
                    },
                );
                let (output, checkpoint, forward) = match execution {
                    Ok(executed) => executed?,
                    Err(error) => session.execute_input_result_with_observer(
                        Err(error),
                        ExpertPass::Prefill,
                        context,
                        observer,
                    )?,
                };
                let output = session
                    .select_text_output(output, context)
                    .map_err(ReplicatedTextSessionError::Mechanism);
                let agreement = D::agree_distributed_phase(
                    &mut session.execution,
                    crate::DistributedExecutionPhase::PrefillOutputSelection,
                    output.is_ok(),
                    context,
                )
                .map_err(widen_infallible);
                let output = match (output, agreement) {
                    (Ok(output), Ok(true)) => output,
                    (Err(error), _) | (_, Err(error)) => {
                        return session.rollback_failure(checkpoint, error, context);
                    }
                    (Ok(_), Ok(false)) => {
                        return session.rollback_failure(
                            checkpoint,
                            ReplicatedTextSessionError::Contract(
                                "another rank failed to select its prefill chunk output".into(),
                            ),
                            context,
                        );
                    }
                };
                let continuation = cursor.request.continuation(&forward);
                let retained = cursor.request.retained_values(&continuation);
                let (output, _) = session.publish_with_context(
                    output, checkpoint, forward, context, observer, true, &retained,
                )?;
                Ok((output, continuation))
            })?;
        cursor.continuation = Some(continuation);
        cursor.position = end;
        // A committed partial prefix is not the complete prepared input. Publish
        // its cache identity only with the final successfully completed chunk.
        self.committed_prompt_input_identity = if cursor.is_complete() {
            cursor.input_identity.clone()
        } else {
            None
        };
        Ok(crate::prefill::PrefillAdvance {
            output,
            range,
            complete: cursor.is_complete(),
        })
    }

    /// Drives the same controlled advancement until the admitted request completes.
    /// Earlier chunks remain committed on failure, allowing a caller with a cursor
    /// to retry through `advance_prefill` instead of re-encoding completed work.
    pub fn finish_prefill<R, O>(
        &mut self,
        cursor: &mut crate::prefill::PrefillCursor<R, R::Continuation>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: 'static,
        R: crate::prefill::ChunkedPrefillRequest<A, B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let start = cursor.position();
        loop {
            let step = self
                .advance_prefill(cursor, context, observer)
                .map_err(|error| {
                    if cursor.position() == start {
                        return error;
                    }
                    // Per-step rollback leaves earlier committed chunks installed.
                    match error {
                        ReplicatedTextSessionError::StateRestored(error)
                        | ReplicatedTextSessionError::BeforeStateMutation(error) => *error,
                        error => error,
                    }
                })?;
            if step.complete {
                return Ok(step.output);
            }
        }
    }

    /// Runs prompt processing from an architecture-prepared input.
    ///
    /// Additive ingress drivers use this entry after architecture admission has
    /// coupled native tensors to their semantic identity. Output selection,
    /// rollback, observation, state publication, and completion remain owned by
    /// this session.
    pub fn prefill_input<'a>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.prefill_input_with_observer(input, context, &mut crate::NoopObserver)
    }

    /// Invokes an installed replicated decoder with explicit attention semantics.
    pub fn execute_text_attention<O>(
        &mut self,
        tokens: &B::Tensor,
        feedback: Option<&B::Tensor>,
        invocation: oi_kit_inference_core::decoding::AttentionInvocation,
        pass: ExpertPass,
        context: &B::Executor,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let input = A::invocation_input(tokens, feedback, None, invocation).ok_or_else(|| {
            ReplicatedTextSessionError::Contract(
                "selected architecture rejects attention invocation".into(),
            )
        })?;
        self.sequence_output_with_observer(input, pass, context, observer)
    }

    /// Runs ordinary unobserved causal prefill with a final-position readout
    /// where the architecture implements it. Retained state and output complete
    /// before publication so a subsequent prefix cannot retain this pass's lazy
    /// graph. Full-output, capture, prediction,
    /// and partition contracts continue through their existing entry points.
    pub fn prefill_input_final_position<'a>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.prefill_input_final_position_with_identity(input, None, context)
    }

    /// Completes a prefix and atomically publishes its admitted whole-request
    /// identity. Nonfinal fragments pass `None`, invalidating earlier prompt
    /// identity only after successful completion; failures retain rollback state.
    pub fn prefill_input_final_position_with_identity<'a>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        identity: Option<PreparedInputCacheIdentity>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if !self.selected.exact_completion_available() {
            return Err(ReplicatedTextSessionError::Contract(
                "completed text prefill requires exact output and state completion".into(),
            ));
        }
        D::set_last_text_output_only(&mut self.execution, true);
        self.complete_text_prefill = true;
        let output =
            self.prefill_input_result_with_observer(input, None, context, &mut crate::NoopObserver);
        self.complete_text_prefill = false;
        D::set_last_text_output_only(&mut self.execution, false);
        if output.is_ok() {
            self.committed_prompt_input_identity = identity;
        }
        output
    }

    /// Runs composite prompt processing and commits its cache-relevant input identity only after
    /// successful state publication and exact completion.
    pub fn prefill_input_with_cache_identity<'a>(
        &mut self,
        input: A::Input<'a>,
        identity: PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.prefill_input_with_observer_and_cache_identity(
            input,
            identity,
            context,
            &mut crate::NoopObserver,
        )
    }

    /// Runs observed prompt processing and commits its exact prepared-input identity on success.
    pub fn prefill_input_with_observer_and_cache_identity<'a, O>(
        &mut self,
        input: A::Input<'a>,
        identity: PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.prefill_input_result_transaction(Ok(input), Some(identity), context, observer, false)
    }

    /// Runs observed prompt processing from an architecture-prepared input.
    pub fn prefill_input_with_observer<'a, O>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.prefill_input_result_transaction(Ok(input), None, context, observer, false)
    }

    /// Agrees local input preparation before observation admission or model work.
    ///
    /// Partitioned execution requires selected bounded all-rank phase agreement,
    /// even when this rank's input succeeded and its observer is absent.
    /// Callers retain local preparation failures in `input` instead of returning
    /// early. Every rank must enter the same step, including ranks without an
    /// observer. Failed preparation consumes the transaction epoch but preserves
    /// installed state and the previously committed prompt identity. Local native
    /// work remains subject to the backend's ordinary completion/recovery owner.
    pub fn prefill_input_result_with_observer<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        identity: Option<PreparedInputCacheIdentity>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.prefill_input_result_transaction(input, identity, context, observer, true)
    }

    fn prefill_input_result_transaction<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        identity: Option<PreparedInputCacheIdentity>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        require_input_agreement: bool,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let output = self.with_observation_transaction(observer, |session, observer| {
            session.require_input_result_agreement(require_input_agreement)?;
            let (output, checkpoint, forward_context) = session
                .execute_input_result_with_observer(
                    input,
                    ExpertPass::Prefill,
                    context,
                    observer,
                )?;
            let output = match session.select_text_output(output, context) {
                Ok(output) => output,
                Err(error) => {
                    return session.rollback_failure(
                        checkpoint,
                        ReplicatedTextSessionError::Mechanism(error),
                        context,
                    );
                }
            };
            session.publish(output, checkpoint, forward_context, context, observer)
        })?;
        if let Some(identity) = identity {
            self.committed_prompt_input_identity = Some(identity);
        }
        Ok(output)
    }

    /// Runs one decode step from an architecture-prepared input.
    pub fn decode_input<'a>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.decode_input_with_observer(input, context, &mut crate::NoopObserver)
    }

    /// Runs one observed decode step from an architecture-prepared input.
    pub fn decode_input_with_observer<'a, O>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.decode_input_result_transaction(Ok(input), context, observer, false)
    }

    /// Runs decode after agreeing each rank's local input preparation result.
    /// See [`Self::prefill_input_result_with_observer`] for failure ownership.
    pub fn decode_input_result_with_observer<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.decode_input_result_transaction(input, context, observer, true)
    }

    fn decode_input_result_transaction<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        require_input_agreement: bool,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            session.require_input_result_agreement(require_input_agreement)?;
            let (output, checkpoint, forward_context) = session
                .execute_input_result_with_observer(input, ExpertPass::Decode, context, observer)?;
            let output = match session.select_text_output(output, context) {
                Ok(output) => output,
                Err(error) => {
                    return session.rollback_failure(
                        checkpoint,
                        ReplicatedTextSessionError::Mechanism(error),
                        context,
                    );
                }
            };
            session.publish(output, checkpoint, forward_context, context, observer)
        })
    }

    /// Runs one decode step and selects the architecture-declared text output.
    pub fn decode(
        &mut self,
        tokens: &B::Tensor,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
    {
        self.decode_with_observer(tokens, context, &mut crate::NoopObserver)
    }

    /// Runs ordinary target decode and returns its architecture-owned prediction capture.
    pub fn decode_prediction_target(
        &mut self,
        tokens: &B::Tensor,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        (B::Tensor, B::Tensor),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: ReplicatedTextArchitecture<B, M::State>,
    {
        let input = A::text_input(tokens, None);
        self.decode_input_prediction_target(input, context)
    }

    /// Runs architecture-prepared target decode and returns its exact additive capture.
    pub fn decode_input_prediction_target<'a>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        (B::Tensor, B::Tensor),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.decode_input_prediction_target_observed(input, context, &mut crate::NoopObserver)
    }

    /// Runs target verification/replay with internal hooks through the same
    /// observation, capture, publication and rollback transaction as prefill.
    pub fn decode_input_prediction_target_observed<'a, O>(
        &mut self,
        input: A::Input<'a>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, B::Tensor),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            session
                .prediction_target_input_inner(input, ExpertPass::Decode, context, observer)
                .map(|(output, capture, _)| (output, capture))
        })
    }

    /// Runs one observed decode step and selects the declared text output.
    pub fn decode_with_observer<O>(
        &mut self,
        tokens: &B::Tensor,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        A: ReplicatedTextArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.with_observation_transaction(observer, |session, observer| {
            let (output, checkpoint, forward_context) = session.execute_with_observer(
                tokens,
                None,
                ExpertPass::Decode,
                context,
                observer,
            )?;
            let output = match session.select_text_output(output, context) {
                Ok(output) => output,
                Err(error) => {
                    return session.rollback_failure(
                        checkpoint,
                        ReplicatedTextSessionError::Mechanism(error),
                        context,
                    );
                }
            };
            session.publish(output, checkpoint, forward_context, context, observer)
        })
    }

    /// Snapshots successful state-restoration evidence for one execution call.
    ///
    /// Snapshots of this counter prove only a successful neutral state restore,
    /// never completion of backend work. Overflow permanently disables the
    /// witness; checkpoint restoration never rewinds it.
    pub const fn successful_state_restoration_generation(&self) -> Option<u64> {
        self.successful_state_restorations
    }

    /// Captures all mutable state for a later transactional rollback.
    pub fn checkpoint(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<M::StateCheckpoint, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        self.ensure_commit_resolved()?;
        self.mechanisms
            .checkpoint_state(&self.state, context)
            .map_err(ReplicatedTextSessionError::Mechanism)
    }

    /// Exchanges the canonical target state with one prediction-lane state after all-rank proof.
    ///
    /// The returned state is the previously installed target state. A speculative adapter uses
    /// this operation before and after a target pass so lane-local caches never become a second
    /// owner of target execution. Validation or agreement failure leaves the canonical state
    /// untouched.
    pub fn exchange_prediction_target_state(
        &mut self,
        replacement: &mut M::State,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        let validation = match self.selected_state.state() {
            Some(selected) => validate_realized_state(replacement, selected),
            None if replacement.optional_layout().is_none() => Ok(()),
            None => Err(ReplicatedTextSessionError::Contract(
                "stateless prediction target received stateful lane state".into(),
            )),
        };
        let phase = crate::DistributedExecutionPhase::PredictionTargetStatePreparation;
        let agreed =
            D::agree_distributed_phase(&mut self.execution, phase, validation.is_ok(), context)
                .map_err(widen_infallible)?;
        match validation {
            Ok(()) if agreed => {
                std::mem::swap(&mut self.state, replacement);
                Ok(())
            }
            Ok(()) => Err(ReplicatedTextSessionError::Contract(
                "another rank rejected its prediction target lane state".into(),
            )),
            Err(error) => Err(error),
        }
    }

    /// Restores local target-state ownership after a failed prediction-lane pass.
    ///
    /// This is a one-shot ownership repair, not a second distributed operation:
    /// the preceding successful exchange already proved both states, and a
    /// failed pass may poison the selected communication authority before the
    /// ordinary agreement-backed exchange can run again. The caller must still
    /// return the original distributed failure; this swap does not clear a
    /// poison, publish state, or make the session reusable.
    pub(crate) fn recover_prediction_target_state_after_failure(
        &mut self,
        replacement: &mut M::State,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        match self.selected_state.state() {
            Some(selected) => {
                validate_realized_state(&self.state, selected)?;
                validate_realized_state(replacement, selected)?;
            }
            None if self.state.optional_layout().is_none()
                && replacement.optional_layout().is_none() => {}
            None => {
                return Err(ReplicatedTextSessionError::Contract(
                    "stateless prediction target received stateful lane ownership".into(),
                ))
            }
        }
        std::mem::swap(&mut self.state, replacement);
        Ok(())
    }

    /// Forks one prediction-lane target state from the exact canonical state.
    ///
    /// This preserves any prompt-cache restoration already installed in the ordinary target.
    /// Every rank realizes, restores, and validates its local fork before any caller may retain
    /// the lane; failure leaves the canonical state untouched.
    pub fn prepare_prediction_target_state(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<M::State, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        let provisional = match self.selected_state.state() {
            None => self
                .mechanisms
                .realize_stateless_state()
                .ok_or_else(|| {
                    ReplicatedTextSessionError::Contract(
                        "mechanism cannot realize a stateless prediction lane".into(),
                    )
                })
                .and_then(|state| {
                    if state.optional_layout().is_some() {
                        Err(ReplicatedTextSessionError::Contract(
                            "stateless prediction lane contains mutable state geometry".into(),
                        ))
                    } else {
                        Ok(state)
                    }
                }),
            Some(selected) => self
                .mechanisms
                .fork_prediction_target_state(
                    &self.state,
                    selected,
                    self.prompt_cache_identity.as_ref(),
                    context,
                )
                .map_err(ReplicatedTextSessionError::Mechanism)
                .and_then(|state| {
                    validate_realized_state(&state, selected)?;
                    Ok(state)
                }),
        };
        let phase = crate::DistributedExecutionPhase::PredictionTargetStatePreparation;
        let agreed =
            D::agree_distributed_phase(&mut self.execution, phase, provisional.is_ok(), context)
                .map_err(widen_infallible)?;
        match provisional {
            Ok(state) if agreed => Ok(state),
            Ok(_) => Err(ReplicatedTextSessionError::Contract(
                "another rank could not prepare prediction target lane state".into(),
            )),
            Err(error) => Err(error),
        }
    }

    /// Runs one typed prediction-only operation against the neutral target modules and lane state.
    ///
    /// The operation is checkpointed and agreed independently of ordinary output publication. Any
    /// local or remote failure restores the installed lane state before returning.
    pub fn apply_prediction_target_operation<O>(
        &mut self,
        operation: O,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<O::Output, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: PredictionTargetOperation<A, B, M::State>,
    {
        self.ensure_commit_resolved()?;
        let checkpoint = self.checkpoint_observed_state(context)?;
        let execution = D::apply_prediction_target_operation(
            &mut self.execution,
            &mut self.state,
            operation,
            context,
        )
        .map_err(widen_infallible)
        .and_then(|output| {
            output.ok_or_else(|| {
                ReplicatedTextSessionError::Contract(
                    "selected target execution has no typed prediction-extension handoff".into(),
                )
            })
        });
        let phase = crate::DistributedExecutionPhase::PredictionExtensionExecution;
        let agreed =
            D::agree_distributed_phase(&mut self.execution, phase, execution.is_ok(), context)
                .map_err(widen_infallible);
        match (execution, agreed) {
            (Ok(output), Ok(true)) => Ok(output),
            (execution, agreement) => {
                self.mechanisms
                    .restore_state(&mut self.state, checkpoint, context)
                    .map_err(ReplicatedTextSessionError::Mechanism)?;
                match (execution, agreement) {
                    (_, Err(error)) => Err(error),
                    (Err(error), _) => Err(error),
                    (Ok(_), Ok(false)) => Err(ReplicatedTextSessionError::Contract(
                        "another rank failed during prediction-extension execution".into(),
                    )),
                    (Ok(_), Ok(true)) => unreachable!("successful extension returned above"),
                }
            }
        }
    }

    /// Captures mutable state together with the committed composite prompt identity.
    pub fn checkpoint_complete(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        ReplicatedTextSessionCheckpoint<M::StateCheckpoint>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        Ok(ReplicatedTextSessionCheckpoint {
            state: self.checkpoint(context)?,
            local_token_prefix: self.local_token_prefix.clone(),
            prompt_input_identity: self.committed_prompt_input_identity.clone(),
            next_commit_epoch: self.next_commit_epoch,
            last_commit_outcome: self.last_commit_outcome,
        })
    }

    /// Captures a state-only checkpoint only when every partition rank succeeds.
    pub fn checkpoint_distributed(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        DistributedStateCheckpoint<M::StateCheckpoint>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        let checkpoint = self.selected_state.state().map(|_| {
            self.mechanisms
                .checkpoint_state(&self.state, context)
                .map_err(ReplicatedTextSessionError::Mechanism)
        });
        let success = checkpoint.as_ref().is_none_or(Result::is_ok);
        let phase = crate::DistributedExecutionPhase::SessionCheckpoint;
        let agreed = self.agree_cache_control_phase(phase, success, context)?;
        let state = match checkpoint {
            Some(Ok(checkpoint)) if agreed => Some(checkpoint),
            None if agreed => None,
            Some(Ok(_)) | None => return self.fence_remote_cache_control_failure(phase),
            Some(Err(error)) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };
        Ok(DistributedStateCheckpoint { state })
    }

    /// Captures state and session commit metadata only on all-rank success.
    pub fn checkpoint_complete_distributed(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        DistributedSessionCheckpoint<M::StateCheckpoint>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let state = self.checkpoint_distributed(context)?.state;
        Ok(DistributedSessionCheckpoint {
            state,
            prompt_input_identity: self.committed_prompt_input_identity.clone(),
            next_commit_epoch: self.next_commit_epoch,
            last_commit_outcome: self.last_commit_outcome,
        })
    }

    /// Restores every mutable component from a session checkpoint.
    pub fn rollback(
        &mut self,
        checkpoint: M::StateCheckpoint,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        self.mechanisms
            .restore_state(&mut self.state, checkpoint, context)
            .map_err(ReplicatedTextSessionError::Mechanism)?;
        self.local_token_prefix = None;
        // A state-only checkpoint cannot prove which multimodal prompt produced its bytes.
        self.committed_prompt_input_identity = None;
        Ok(())
    }

    /// Restores every mutable component and its committed composite prompt identity atomically.
    pub fn rollback_complete(
        &mut self,
        checkpoint: ReplicatedTextSessionCheckpoint<M::StateCheckpoint>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        self.mechanisms
            .restore_state(&mut self.state, checkpoint.state, context)
            .map_err(ReplicatedTextSessionError::Mechanism)?;
        self.local_token_prefix = checkpoint.local_token_prefix;
        self.committed_prompt_input_identity = checkpoint.prompt_input_identity;
        self.next_commit_epoch = self.next_commit_epoch.max(checkpoint.next_commit_epoch);
        self.last_commit_outcome = checkpoint.last_commit_outcome;
        self.active_commit_epoch = None;
        Ok(())
    }

    /// Restores a state-only partition checkpoint after all ranks prepare it provisionally.
    pub fn rollback_distributed(
        &mut self,
        checkpoint: DistributedStateCheckpoint<M::StateCheckpoint>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.restore_distributed_state(checkpoint.state, None, context)
    }

    /// Restores partition state and session metadata after all ranks prepare it provisionally.
    pub fn rollback_complete_distributed(
        &mut self,
        checkpoint: DistributedSessionCheckpoint<M::StateCheckpoint>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.restore_distributed_state(
            checkpoint.state,
            Some((
                checkpoint.prompt_input_identity,
                checkpoint.next_commit_epoch,
                checkpoint.last_commit_outcome,
            )),
            context,
        )
    }

    /// Replaces every rank-local state only after all ranks realize a provisional replacement.
    pub fn reset_distributed(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        let provisional = self.selected_state.state().map(|selected| {
            realize_live_state(
                &mut self.mechanisms,
                selected,
                self.prompt_cache_identity.as_ref(),
                context,
            )
            .map_err(ReplicatedTextSessionError::Mechanism)
            .and_then(|state| {
                validate_realized_state(&state, selected)?;
                Ok(state)
            })
        });
        let success = provisional.as_ref().is_none_or(Result::is_ok);
        let phase = crate::DistributedExecutionPhase::SessionResetPreparation;
        let agreed = self.agree_cache_control_phase(phase, success, context)?;
        match provisional {
            Some(Ok(state)) if agreed => self.state = state,
            None if agreed => {}
            Some(Ok(_)) | None => return self.fence_remote_cache_control_failure(phase),
            Some(Err(error)) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        }
        self.committed_prompt_input_identity = None;
        Ok(())
    }

    /// Replaces mutable state with a newly realized selected state.
    pub fn reset(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        if let Some(selected_state) = self.selected_state.state() {
            let state = realize_live_state(
                &mut self.mechanisms,
                selected_state,
                self.prompt_cache_identity.as_ref(),
                context,
            )
            .map_err(ReplicatedTextSessionError::Mechanism)?;
            validate_realized_state(&state, selected_state)?;
            self.state = state;
        } else if self.state.optional_layout().is_some() {
            return Err(ReplicatedTextSessionError::Contract(
                "stateless session owns a stateful mechanism realization".into(),
            ));
        }
        self.committed_prompt_input_identity = None;
        self.local_token_prefix = Some(Default::default());
        Ok(())
    }

    /// Validates and replaces state from a reusable prompt cache.
    pub fn load_prompt_cache(
        &mut self,
        store: &dyn oi_kit_inference_core::cache::PromptCacheStore,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        crate::cache::with_rank_prompt_cache_store(store, expected.topology(), |store| {
            let read = store.open()?.ok_or_else(prompt_cache::empty_store)?;
            self.restore_prompt_cache(&*read, expected, prefix_token_ids, None, context)
        })
    }

    /// Installs the admitted immutable generation without reopening its store.
    fn restore_prompt_cache(
        &mut self,
        read: &dyn oi_kit_inference_core::cache::PromptCacheRead,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        input: Option<PreparedInputCacheIdentity>,
        context: &B::Executor,
    ) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        self.ensure_control_unfenced()?;
        if let Some(input) = &input {
            self.validate_prompt_input_descriptor(expected, input)?;
        }
        let identity = self.prompt_cache_identity()?.clone();
        let selected_state = self.selected_state.state().ok_or_else(|| {
            ReplicatedTextSessionError::Contract(
                "this partition rank owns no prompt-cache state shard".into(),
            )
        })?;
        let (state, manifest) = prompt_cache::restore_cached_state::<A, B, M>(
            &mut self.mechanisms,
            read,
            expected,
            &identity,
            prefix_token_ids,
            selected_state,
            context,
        )?;
        manifest.validate_compatibility(expected, prefix_token_ids)?;
        validate_realized_state(&state, selected_state)?;
        self.restore_distributed_commit(manifest.distributed_commit)?;
        self.state = state;
        self.committed_prompt_input_identity = input;
        self.local_token_prefix = Some(Default::default());
        self.record_local_tokens(Some(prefix_token_ids));
        Ok(manifest)
    }

    /// Opens a prompt cache only when its content identity matches the admitted prepared input.
    pub fn load_prompt_cache_for_input(
        &mut self,
        store: &dyn oi_kit_inference_core::cache::PromptCacheStore,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        input_identity: PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        crate::cache::with_rank_prompt_cache_store(store, expected.topology(), |store| {
            let read = store.open()?.ok_or_else(prompt_cache::empty_store)?;
            self.restore_prompt_cache(
                &*read,
                expected,
                prefix_token_ids,
                Some(input_identity),
                context,
            )
        })
    }

    /// Atomically replaces partition state from rank-local cache shards.
    ///
    /// Stateful ranks load into provisional state while stateless ranks still
    /// participate in both selected-session agreements. No live state or
    /// distributed-commit metadata changes unless every rank validates its
    /// preflight and provisional shard.
    pub fn load_prompt_cache_distributed(
        &mut self,
        directory: &Path,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.load_prompt_cache_distributed_inner(
            directory,
            expected,
            prefix_token_ids,
            None,
            context,
        )
    }

    /// Atomically loads partition state after all ranks validate one prepared input.
    pub fn load_prompt_cache_for_input_distributed(
        &mut self,
        directory: &Path,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        input_identity: PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.load_prompt_cache_distributed_inner(
            directory,
            expected,
            prefix_token_ids,
            Some(input_identity),
            context,
        )
    }

    /// Validates identity and persists the current state through native bytes.
    pub fn save_prompt_cache(
        &mut self,
        store: &dyn oi_kit_inference_core::cache::PromptCacheStore,
        descriptor: PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        options: &PromptCacheOptions,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        self.ensure_control_unfenced()?;
        validate_prompt_cache_model_identity(&descriptor, self.prompt_cache_identity()?)?;
        let descriptor = descriptor.with_distributed_commit(self.last_commit_outcome);
        prompt_cache::save_selected_state::<B, M, _, _>(
            &mut self.mechanisms,
            &mut self.state,
            self.selected.state().policy(),
            store,
            descriptor,
            prefix_token_ids,
            options,
            context,
        )
    }

    /// Persists state only when the descriptor names the successfully committed prepared input.
    pub fn save_prompt_cache_for_input(
        &mut self,
        store: &dyn oi_kit_inference_core::cache::PromptCacheStore,
        descriptor: PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        options: &PromptCacheOptions,
        input_identity: &PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        self.validate_prompt_input_descriptor(&descriptor, input_identity)?;
        if self.committed_prompt_input_identity.as_ref() != Some(input_identity) {
            return Err(ReplicatedTextSessionError::Contract(
                "prompt-cache prepared-input identity differs from the committed prompt".into(),
            ));
        }
        self.save_prompt_cache(store, descriptor, prefix_token_ids, options, context)
    }

    fn load_prompt_cache_distributed_inner(
        &mut self,
        directory: &Path,
        expected: &PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        input_identity: Option<PreparedInputCacheIdentity>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        let preflight = (|| {
            if let Some(input_identity) = input_identity.as_ref() {
                self.validate_prompt_input_descriptor(expected, input_identity)?;
            }
            match (
                self.selected_state.state(),
                self.prompt_cache_identity.as_ref(),
            ) {
                (Some(selected_state), Some(identity)) => {
                    if !self.selected.prompt_cache() {
                        return Err(ReplicatedTextSessionError::Contract(
                            "prompt-cache persistence was not selected for this session".into(),
                        ));
                    }
                    validate_prompt_cache_model_identity(expected, identity)?;
                    Ok(Some((selected_state.clone(), identity.clone())))
                }
                (None, None) => Ok(None),
                _ => Err(ReplicatedTextSessionError::Contract(
                    "partition cache state and rank-local identity ownership disagree".into(),
                )),
            }
        })();
        let phase = crate::DistributedExecutionPhase::PromptCacheLoadPreflight;
        let agreement = self.agree_cache_control_phase(phase, preflight.is_ok(), context);
        let local = match (preflight, agreement) {
            (Ok(local), Ok(true)) => local,
            (Ok(_), Ok(false)) => return self.fence_remote_cache_control_failure(phase),
            (Ok(_), Err(error)) => return Err(error),
            (Err(error), _) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };

        let provisional = local.map(|(selected_state, identity)| {
            let path = crate::prompt_cache_rank_path(directory, expected.topology());
            let store = crate::DirectoryPromptCacheStore::new(path, u64::MAX);
            let read = oi_kit_inference_core::cache::PromptCacheStore::open(&store)?
                .ok_or_else(prompt_cache::empty_store)?;
            prompt_cache::restore_cached_state::<A, B, M>(
                &mut self.mechanisms,
                &*read,
                expected,
                &identity,
                prefix_token_ids,
                &selected_state,
                context,
            )
            .and_then(|(state, manifest)| {
                manifest.validate_compatibility(expected, prefix_token_ids)?;
                validate_realized_state(&state, &selected_state)?;
                validate_distributed_commit_restore(manifest.distributed_commit)?;
                Ok((state, manifest))
            })
        });
        let local_success = provisional.as_ref().is_none_or(Result::is_ok);
        let phase = crate::DistributedExecutionPhase::PromptCacheLoadPreparation;
        let agreement = self.agree_cache_control_phase(phase, local_success, context);
        let provisional = match (provisional, agreement) {
            (Some(Ok(provisional)), Ok(true)) => Some(provisional),
            (None, Ok(true)) => None,
            (Some(Ok(_)) | None, Ok(false)) => {
                return self.fence_remote_cache_control_failure(phase);
            }
            (Some(Ok(_)) | None, Err(error)) => return Err(error),
            (Some(Err(error)), _) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };
        let manifest = provisional.map(|(state, manifest)| {
            self.state = state;
            self.committed_prompt_input_identity = input_identity;
            self.active_commit_epoch = None;
            self.last_commit_outcome = manifest.distributed_commit;
            if let Some(outcome) = manifest.distributed_commit {
                self.next_commit_epoch =
                    self.next_commit_epoch
                        .max(outcome.epoch().next().unwrap_or_else(|| {
                            unreachable!("provisional commit epoch was validated before agreement")
                        }));
            }
            manifest
        });
        Ok(manifest)
    }

    fn restore_distributed_state(
        &mut self,
        checkpoint: Option<M::StateCheckpoint>,
        metadata: Option<(
            Option<PreparedInputCacheIdentity>,
            DistributedCommitEpoch,
            Option<DistributedCommitOutcome>,
        )>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        let provisional = match (self.selected_state.state(), checkpoint) {
            (Some(selected), Some(checkpoint)) => Some(
                realize_live_state(
                    &mut self.mechanisms,
                    selected,
                    self.prompt_cache_identity.as_ref(),
                    context,
                )
                .map_err(ReplicatedTextSessionError::Mechanism)
                .and_then(|mut state| {
                    self.mechanisms
                        .restore_state(&mut state, checkpoint, context)
                        .map_err(ReplicatedTextSessionError::Mechanism)?;
                    validate_realized_state(&state, selected)?;
                    Ok(state)
                }),
            ),
            (None, None) => None,
            _ => Some(Err(ReplicatedTextSessionError::Contract(
                "distributed checkpoint presence differs from rank-local state ownership".into(),
            ))),
        };
        let metadata_valid = metadata.as_ref().is_none_or(|(_, next, outcome)| {
            outcome.is_none_or(|outcome| {
                outcome
                    .epoch()
                    .next()
                    .is_some_and(|expected| expected <= *next)
            })
        });
        let success = provisional.as_ref().is_none_or(Result::is_ok) && metadata_valid;
        let phase = crate::DistributedExecutionPhase::SessionRollbackPreparation;
        let agreed = self.agree_cache_control_phase(phase, success, context)?;
        let provisional = match provisional {
            Some(Ok(state)) if agreed => Some(state),
            None if agreed => None,
            Some(Ok(_)) | None => return self.fence_remote_cache_control_failure(phase),
            Some(Err(error)) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };
        if !metadata_valid {
            self.control_fence = Some(phase);
            return Err(ReplicatedTextSessionError::Contract(
                "distributed checkpoint commit metadata is inconsistent".into(),
            ));
        }
        if let Some(state) = provisional {
            self.state = state;
        }
        match metadata {
            Some((identity, next, outcome)) => {
                self.committed_prompt_input_identity = identity;
                self.next_commit_epoch = self.next_commit_epoch.max(next);
                self.last_commit_outcome = outcome;
                self.active_commit_epoch = None;
            }
            None => self.committed_prompt_input_identity = None,
        }
        Ok(())
    }

    /// Returns the prepared-input identity associated with the currently committed prompt state.
    pub const fn committed_prompt_input_identity(&self) -> Option<&PreparedInputCacheIdentity> {
        self.committed_prompt_input_identity.as_ref()
    }

    /// Releases shared target/prediction conversion claims without changing lanes.
    /// The lending session or speculative driver establishes the settled boundary.
    pub fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        Vec<oi_kit_inference_core::residency::ParameterConversionRetentionTrimReport>,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        D::parameter_telemetry(&self.execution)
            .ok_or(oi_kit_inference_core::residency::ParameterConversionTrimError::Unsupported)?
            .trim_local_conversions()
    }

    /// Observes the installed retention budget without touching lane state.
    pub fn parameter_conversion_retention(
        &self,
    ) -> Result<
        oi_kit_inference_core::Observed<
            Vec<oi_kit_inference_core::residency::ParameterConversionRetentionReport>,
        >,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        Ok(self.parameter_residency()?.map_or_else(
            oi_kit_inference_core::residency::unreported_parameter_conversion_retention,
            |report| report.offload().parameter_conversion_retention().clone(),
        ))
    }

    /// Observes the installed shared parameter owner without touching lane state.
    pub fn parameter_memory_observation(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::speculative::SpeculativeParameterMemoryObservation>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.parameter_memory_observation_with_banks([])
    }

    pub(crate) fn parameter_memory_observation_with_banks(
        &self,
        banks: impl IntoIterator<Item = crate::text_session_driver::capability::BankMemoryFacts>,
    ) -> Result<
        Option<oi_kit_inference_core::speculative::SpeculativeParameterMemoryObservation>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let Some(facts) = self
            .mechanisms
            .parameter_memory_facts()
            .map_err(ReplicatedTextSessionError::Mechanism)?
        else {
            return Ok(None);
        };
        let residency = self.parameter_residency()?;
        let parameter_conversions = residency
            .as_ref()
            .and_then(|report| report.device_parameter_conversions().map(<[_]>::to_vec));
        let parameters =
            crate::text_session_driver::capability::static_memory_from_residency_and_components(
                residency,
                std::iter::empty(),
                banks,
                facts.native,
            )
            .map_err(ReplicatedTextSessionError::ParameterMemory)?;
        Ok(Some(
            oi_kit_inference_core::speculative::SpeculativeParameterMemoryObservation {
                parameters,
                parameter_conversions,
                available: facts.available,
                allocator_cache_limit: facts.allocator_cache_limit,
            },
        ))
    }

    fn parameter_residency(
        &self,
    ) -> Result<
        Option<crate::ResidencyReport>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        D::parameter_telemetry(&self.execution)
            .map(crate::UnitPolicyResidency::residency)
            .transpose()
            .map_err(ReplicatedTextSessionError::ParameterReport)
    }

    /// Returns one coherent execution and state residency report.
    pub fn report(
        &self,
    ) -> Result<
        ReplicatedTextSessionReport<M::StateReport>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let residency = self.parameter_residency()?;
        let dense_stream = D::parameter_telemetry(&self.execution)
            .map(crate::UnitPolicyResidency::dense_stream_report)
            .transpose()
            .map_err(ReplicatedTextSessionError::ParameterReport)?
            .flatten();
        let state_report = self
            .mechanisms
            .state_report(&self.state)
            .map_err(ReplicatedTextSessionError::Mechanism)?;
        Ok(ReplicatedTextSessionReport {
            execution: D::execution_residency(&self.execution, &self.selected),
            residency,
            dense_stream,
            state_report,
            distributed_commit: self.last_commit_outcome,
        })
    }

    fn with_observation_transaction<O, V>(
        &mut self,
        observer: &mut O,
        operation: impl FnOnce(
            &mut Self,
            &mut O,
        ) -> Result<
            V,
            ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
        >,
    ) -> Result<V, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let before = self.successful_state_restorations;
        let guard =
            crate::inspection::ObservationTransactionGuard::new(observer, self.next_commit_epoch);
        let result = operation(self, guard.observer);
        guard.finish(result.is_ok());
        result.map_err(|error| {
            if !error.state_preserved()
                && matches!((before, self.successful_state_restorations), (Some(before), Some(after)) if after > before)
            {
                ReplicatedTextSessionError::StateRestored(Box::new(error))
            } else {
                error
            }
        })
    }

    fn require_input_result_agreement(
        &mut self,
        required: bool,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if required && D::PARTITIONED_SESSION && !D::DISTRIBUTED_PHASE_AGREEMENT {
            self.begin_commit_epoch()?;
            return self.abort_without_rollback(ReplicatedTextSessionError::BeforeStateMutation(
                Box::new(ReplicatedTextSessionError::Contract(
                    "fallible partitioned input requires bounded all-rank preparation agreement"
                        .into(),
                )),
            ));
        }
        Ok(())
    }

    fn checkpoint_observed_state(
        &mut self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<M::StateCheckpoint, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    {
        let checkpoint = self.mechanisms.checkpoint_state(&self.state, context);
        let checkpoint_agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::StateCheckpoint,
            checkpoint.is_ok(),
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => return self.abort_without_rollback(widen_infallible(error)),
        };
        let checkpoint = match checkpoint {
            Ok(checkpoint) if checkpoint_agreed => checkpoint,
            Ok(_) => {
                return self.abort_without_rollback(ReplicatedTextSessionError::Contract(
                    "another rank failed to capture its distributed state checkpoint".into(),
                ));
            }
            Err(error) => {
                return self.abort_without_rollback(ReplicatedTextSessionError::Mechanism(error));
            }
        };
        Ok(checkpoint)
    }

    fn prepare_observation_transaction<O>(
        &mut self,
        observer: &mut O,
        epoch: DistributedCommitEpoch,
        pass: ExpertPass,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        use crate::DistributedExecutionPhase as Phase;
        let result = (|| {
            let active = observer.transactional();
            // All ranks execute the first vote, even if their observer is absent.
            // A mixed configuration must fail before a callback enters a collective.
            let absent = D::agree_distributed_phase(
                &mut self.execution,
                Phase::ObservationParticipation,
                !active,
                context,
            )
            .map_err(widen_infallible)?;
            if absent {
                return Ok(());
            }
            let present = D::agree_distributed_phase(
                &mut self.execution,
                Phase::ObservationParticipationRequired,
                active,
                context,
            )
            .map_err(widen_infallible)?;
            if !present || !active || (D::PARTITIONED_SESSION && !D::DISTRIBUTED_PHASE_AGREEMENT) {
                return Err(ReplicatedTextSessionError::Contract(
                    "transactional observation requires agreeing participation on every rank"
                        .into(),
                ));
            }
            for (phase, local) in [
                (Phase::ObservationPreparation, true),
                (Phase::ObservationCoordination, false),
            ] {
                let prepared = if local && !self.selected.exact_completion_available() {
                    Err(ReplicatedTextSessionError::Contract(
                        "transactional observation requires exact completion support".into(),
                    ))
                } else if local {
                    observer
                        .prepare_transaction(epoch, pass)
                        .map_err(ReplicatedTextSessionError::Architecture)
                } else {
                    observer
                        .coordinate_transaction(epoch)
                        .map_err(ReplicatedTextSessionError::Architecture)
                };
                let agreed = D::agree_distributed_phase(
                    &mut self.execution,
                    phase,
                    prepared.is_ok(),
                    context,
                )
                .map_err(widen_infallible);
                match (prepared, agreed) {
                    (Err(error), _) | (_, Err(error)) => return Err(error),
                    (Ok(()), Ok(true)) => (),
                    (Ok(()), Ok(false)) => {
                        return Err(ReplicatedTextSessionError::Contract(format!(
                            "another rank rejected observation at {phase:?}"
                        )));
                    }
                }
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(()),
            Err(error) => self.abort_without_rollback(
                ReplicatedTextSessionError::BeforeStateMutation(Box::new(error)),
            ),
        }
    }

    fn execute_with_observer<O>(
        &mut self,
        tokens: &B::Tensor,
        mask: Option<&B::Tensor>,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        A: ReplicatedTextArchitecture<B, M::State>,
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let input = A::text_input(tokens, mask);
        self.execute_input_with_observer(input, pass, context, observer)
    }

    fn execute_input_with_observer<'a, O>(
        &mut self,
        input: A::Input<'a>,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let (output, checkpoint, forward_context) =
            self.execute_input_before_publication(input, pass, context, observer)?;
        self.publish_observed_output_transaction(output, checkpoint, forward_context, context)
    }

    fn execute_input_result_with_observer<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        pass: ExpertPass,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let (output, checkpoint, forward_context) =
            self.execute_input_result_before_publication(input, pass, context, observer)?;
        self.publish_observed_output_transaction(output, checkpoint, forward_context, context)
    }

    fn execute_input_before_publication<'a, O>(
        &mut self,
        input: A::Input<'a>,
        pass: ExpertPass,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.execute_input_result_before_publication(Ok(input), pass, context, observer)
    }

    fn execute_input_result_before_publication<'a, O>(
        &mut self,
        input: Result<A::Input<'a>, A::Error>,
        pass: ExpertPass,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    >
    where
        O: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let epoch = self.begin_commit_epoch()?;
        let agreement = D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::InputPreparation,
            input.is_ok(),
            context,
        )
        .map_err(widen_infallible);
        let input = match (input, agreement) {
            (Ok(input), Ok(true)) => input,
            (input, agreement) => {
                let error = match (input, agreement) {
                    (Err(error), _) => ReplicatedTextSessionError::Architecture(error),
                    (_, Err(error)) => error,
                    _ => ReplicatedTextSessionError::Contract(
                        "another rank rejected input preparation".into(),
                    ),
                };
                return self.abort_without_rollback(
                    ReplicatedTextSessionError::BeforeStateMutation(Box::new(error)),
                );
            }
        };
        self.prepare_observation_transaction(observer, epoch, pass, context)?;
        let checkpoint = self.checkpoint_observed_state(context)?;
        let _workspace = if pass == ExpertPass::Prefill {
            B::bind_prefill_workspace(
                context,
                std::rc::Rc::new(crate::prefill_workspace::PrefillWorkspaceGrant::default()),
            )
        } else {
            None
        };
        let execution = self
            .driver
            .forward_with_observer(
                &mut self.execution,
                input,
                &mut self.state,
                pass,
                context,
                observer,
            )
            .map_err(widen_infallible);
        let execution_agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::Execution,
            execution.is_ok(),
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => {
                let error = match execution {
                    Err(local) => local,
                    Ok(_) => widen_infallible(error),
                };
                return self.rollback_failure(checkpoint, error, context);
            }
        };
        let (output, forward_context) = match execution {
            Ok(output) if execution_agreed => output,
            Ok(_) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Partition(
                        crate::PartitionExecutionError::RemotePhaseFailure(
                            crate::DistributedExecutionPhase::Execution,
                        ),
                    ),
                    context,
                );
            }
            Err(error) => return self.rollback_failure(checkpoint, error, context),
        };
        let observation = if A::output_score_kind(&forward_context).is_some() {
            D::observe_output(&mut self.execution, &output, observer, context)
        } else {
            Ok(output.clone())
        };
        let observation_agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::OutputObservation,
            observation.is_ok(),
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        let output = match observation {
            Ok(output) if observation_agreed => output,
            Ok(_) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "another rank failed during distributed output observation".into(),
                    ),
                    context,
                );
            }
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        Ok((output, checkpoint, forward_context))
    }

    fn publish_observed_output_transaction(
        &mut self,
        output: B::Tensor,
        checkpoint: M::StateCheckpoint,
        forward_context: A::ForwardContext,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        (B::Tensor, M::StateCheckpoint, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let publication = D::publish_observed_output(&mut self.execution, output, context);
        let publication_agreement = D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::OutputPublication,
            publication.is_ok(),
            context,
        );
        let output = match (publication, publication_agreement) {
            (Err(error), _) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
            (Ok(_), Err(error)) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
            (Ok(output), Ok(true)) => output,
            (Ok(_), Ok(false)) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "another rank failed during distributed output publication".into(),
                    ),
                    context,
                );
            }
        };
        Ok((output, checkpoint, forward_context))
    }

    fn publish<O: ActivationObserver<B::Tensor, A::Error> + ?Sized>(
        &mut self,
        output: B::Tensor,
        checkpoint: M::StateCheckpoint,
        forward_context: A::ForwardContext,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.publish_with_context(
            output,
            checkpoint,
            forward_context,
            context,
            observer,
            false,
            &[],
        )
        .map(|(output, _)| output)
    }

    fn publish_with_context<O: ActivationObserver<B::Tensor, A::Error> + ?Sized>(
        &mut self,
        output: B::Tensor,
        checkpoint: M::StateCheckpoint,
        forward_context: A::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        require_completion: bool,
        retained: &[&B::Tensor],
    ) -> Result<
        (B::Tensor, A::ForwardContext),
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let completion = (require_completion
            || self.complete_text_prefill
            || self.selected.exact_completion()
            || observer.transactional())
        .then(|| {
            let roots = M::state_roots(&self.state);
            for value in retained {
                self.mechanisms.complete(value, &roots, context)?;
            }
            self.mechanisms.complete(&output, &roots, context)
        })
        .transpose();
        let completion_agreed = match D::agree_distributed_phase(
            &mut self.execution,
            crate::DistributedExecutionPhase::MechanismCompletion,
            completion.is_ok(),
            context,
        ) {
            Ok(agreed) => agreed,
            Err(error) => {
                return self.rollback_failure(checkpoint, widen_infallible(error), context);
            }
        };
        match completion {
            Ok(_) if completion_agreed => {}
            Ok(_) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(
                        "another rank failed during distributed mechanism completion".into(),
                    ),
                    context,
                );
            }
            Err(error) => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Mechanism(error),
                    context,
                );
            }
        }
        self.commit_observation_transaction(checkpoint, context, observer)?;
        Ok((output, forward_context))
    }

    fn commit_observation_transaction<O: ActivationObserver<B::Tensor, A::Error> + ?Sized>(
        &mut self,
        checkpoint: M::StateCheckpoint,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        let epoch = self.active_commit_epoch.ok_or_else(|| {
            ReplicatedTextSessionError::Contract(
                "distributed transaction lost its active commit epoch".into(),
            )
        })?;
        if observer.transactional() {
            let delivered = observer
                .complete_transaction(epoch)
                .map_err(ReplicatedTextSessionError::Architecture);
            let agreed = D::agree_distributed_phase(
                &mut self.execution,
                crate::DistributedExecutionPhase::ObservationDelivery,
                delivered.is_ok(),
                context,
            )
            .map_err(widen_infallible);
            let delivery = match (delivered, agreed) {
                (Err(error), _) | (_, Err(error)) => Err(error),
                (Ok(()), Ok(true)) => Ok(()),
                (Ok(()), Ok(false)) => Err(ReplicatedTextSessionError::Contract(
                    "another rank rejected completed observation delivery".into(),
                )),
            };
            if let Err(error) = delivery {
                return self.rollback_failure(checkpoint, error, context);
            }
        }
        match D::commit_after_completion(&mut self.execution, epoch, context) {
            DistributedCommitOutcome::Committed(committed) if committed == epoch => {
                self.last_commit_outcome = Some(DistributedCommitOutcome::Committed(epoch));
                self.active_commit_epoch = None;
            }
            DistributedCommitOutcome::Aborted(aborted) if aborted == epoch => {
                self.last_commit_outcome = Some(DistributedCommitOutcome::Aborted(epoch));
                self.active_commit_epoch = None;
                let restored = self
                    .mechanisms
                    .restore_state(&mut self.state, checkpoint, context)
                    .map_err(ReplicatedTextSessionError::Mechanism);
                record_successful_restoration(&mut self.successful_state_restorations, restored)?;
                return Err(ReplicatedTextSessionError::CommitAborted { epoch });
            }
            DistributedCommitOutcome::Indeterminate {
                epoch: uncertain,
                phase,
            } if uncertain == epoch => {
                self.last_commit_outcome =
                    Some(DistributedCommitOutcome::Indeterminate { epoch, phase });
                self.active_commit_epoch = None;
                return Err(ReplicatedTextSessionError::CommitIndeterminate { epoch, phase });
            }
            outcome => {
                return self.rollback_failure(
                    checkpoint,
                    ReplicatedTextSessionError::Contract(format!(
                        "distributed commit returned epoch {} for active epoch {}",
                        outcome.epoch().value(),
                        epoch.value()
                    )),
                    context,
                );
            }
        }
        Ok(())
    }

    fn rollback_failure<T>(
        &mut self,
        checkpoint: M::StateCheckpoint,
        error: ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<T, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.restore_failed_work(checkpoint, context)?;
        Err(error)
    }

    fn restore_failed_work(
        &mut self,
        checkpoint: M::StateCheckpoint,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        let restored = self
            .mechanisms
            .restore_state(&mut self.state, checkpoint, context)
            .map_err(ReplicatedTextSessionError::Mechanism);
        if let Some(epoch) = self.active_commit_epoch.take() {
            self.last_commit_outcome = Some(DistributedCommitOutcome::Aborted(epoch));
        }
        record_successful_restoration(&mut self.successful_state_restorations, restored)?;
        Ok(())
    }

    fn begin_commit_epoch(
        &mut self,
    ) -> Result<
        DistributedCommitEpoch,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        if self.active_commit_epoch.is_some() {
            return Err(ReplicatedTextSessionError::Contract(
                "distributed transaction already has an active commit epoch".into(),
            ));
        }
        let epoch = self.next_commit_epoch;
        self.next_commit_epoch = epoch.next().ok_or_else(|| {
            ReplicatedTextSessionError::Contract("distributed commit epoch overflow".into())
        })?;
        self.active_commit_epoch = Some(epoch);
        Ok(epoch)
    }

    fn ensure_commit_resolved(
        &self,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_control_unfenced()?;
        if let Some(DistributedCommitOutcome::Indeterminate { epoch, phase }) =
            self.last_commit_outcome
        {
            return Err(ReplicatedTextSessionError::CommitIndeterminate { epoch, phase });
        }
        Ok(())
    }

    fn ensure_control_unfenced(
        &self,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if let Some(phase) = self.control_fence {
            return Err(ReplicatedTextSessionError::Contract(format!(
                "distributed session is fenced after failed cache control at {phase:?}"
            )));
        }
        Ok(())
    }

    fn agree_cache_control_phase(
        &mut self,
        phase: crate::DistributedExecutionPhase,
        local_success: bool,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<bool, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        D::agree_distributed_phase(&mut self.execution, phase, local_success, context)
            .map_err(widen_infallible)
            .inspect_err(|_| self.control_fence = Some(phase))
    }

    fn require_cache_control_agreement(
        &self,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if D::PARTITIONED_SESSION && !D::DISTRIBUTED_PHASE_AGREEMENT {
            return Err(ReplicatedTextSessionError::Contract(
                "partitioned cache control requires the selected bounded failure agreement".into(),
            ));
        }
        Ok(())
    }

    fn fence_remote_cache_control_failure<T>(
        &mut self,
        phase: crate::DistributedExecutionPhase,
    ) -> Result<T, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.control_fence = Some(phase);
        Err(ReplicatedTextSessionError::Contract(format!(
            "another rank failed distributed cache control at {phase:?}"
        )))
    }

    fn abort_without_rollback<T>(
        &mut self,
        error: ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    ) -> Result<T, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if let Some(epoch) = self.active_commit_epoch.take() {
            self.last_commit_outcome = Some(DistributedCommitOutcome::Aborted(epoch));
        }
        Err(error)
    }

    fn restore_distributed_commit(
        &mut self,
        outcome: Option<DistributedCommitOutcome>,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if let Some(outcome) = outcome {
            self.next_commit_epoch =
                self.next_commit_epoch
                    .max(outcome.epoch().next().ok_or_else(|| {
                        ReplicatedTextSessionError::Contract(
                            "distributed commit epoch overflow".into(),
                        )
                    })?);
        }
        self.active_commit_epoch = None;
        self.last_commit_outcome = outcome;
        Ok(())
    }

    fn validate_prompt_input_descriptor(
        &self,
        descriptor: &PromptCacheDescriptor,
        input_identity: &PreparedInputCacheIdentity,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        if descriptor.prefix_content_fingerprint() != input_identity.prefix_content_fingerprint() {
            return Err(ReplicatedTextSessionError::Contract(
                "prompt-cache content identity differs from the prepared input".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn tracks_local_tokens(&self) -> bool {
        !D::PARTITIONED_SESSION && self.selected.prompt_cache()
    }

    pub(crate) fn record_local_tokens(&mut self, tokens: Option<&[u32]>) {
        if self.tracks_local_tokens() {
            self.local_token_prefix =
                self.local_token_prefix
                    .take()
                    .zip(tokens)
                    .map(|(mut prefix, tokens)| {
                        prefix.append(tokens);
                        prefix
                    });
        }
    }

    /// Exact model identity retained by the current rank, when it owns cache state.
    pub fn prompt_cache_model_identity(&self) -> Option<&PromptCacheModelIdentity> {
        self.prompt_cache_identity.as_ref()
    }

    /// Session facilities bound by the selected execution and state realization.
    pub const fn session_capabilities(&self) -> oi_kit_inference_core::SessionCapabilities {
        self.selected.session()
    }

    fn prompt_cache_identity(
        &self,
    ) -> Result<
        &PromptCacheModelIdentity,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        if !self.selected.prompt_cache() {
            return Err(ReplicatedTextSessionError::Contract(
                "prompt-cache persistence was not selected for this session".into(),
            ));
        }
        self.prompt_cache_identity.as_ref().ok_or_else(|| {
            ReplicatedTextSessionError::Contract(
                "this partition rank owns no prompt-cache model identity".into(),
            )
        })
    }
}

impl<A, B, M, D> ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    /// Atomically publishes rank-local cache shards after all ranks prepare them.
    pub fn save_prompt_cache_distributed(
        &mut self,
        destination: &Path,
        descriptor: PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        options: &PromptCacheOptions,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.save_prompt_cache_distributed_inner(
            destination,
            descriptor,
            prefix_token_ids,
            options,
            None,
            context,
        )
    }

    /// Atomically publishes shards only for the globally committed prepared input.
    pub fn save_prompt_cache_for_input_distributed(
        &mut self,
        destination: &Path,
        descriptor: PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        options: &PromptCacheOptions,
        input_identity: &PreparedInputCacheIdentity,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.save_prompt_cache_distributed_inner(
            destination,
            descriptor,
            prefix_token_ids,
            options,
            Some(input_identity),
            context,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn save_prompt_cache_distributed_inner(
        &mut self,
        destination: &Path,
        descriptor: PromptCacheDescriptor,
        prefix_token_ids: &[u32],
        options: &PromptCacheOptions,
        input_identity: Option<&PreparedInputCacheIdentity>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        Option<PromptCacheManifest>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        let preflight = (|| {
            if let Some(input_identity) = input_identity {
                self.validate_prompt_input_descriptor(&descriptor, input_identity)?;
                if self.committed_prompt_input_identity.as_ref() != Some(input_identity) {
                    return Err(ReplicatedTextSessionError::Contract(
                        "prompt-cache prepared-input identity differs from the committed prompt"
                            .into(),
                    ));
                }
            }
            match (
                self.selected_state.state(),
                self.prompt_cache_identity.as_ref(),
            ) {
                (Some(_), Some(identity)) => {
                    if !self.selected.prompt_cache() {
                        return Err(ReplicatedTextSessionError::Contract(
                            "prompt-cache persistence was not selected for this session".into(),
                        ));
                    }
                    validate_prompt_cache_model_identity(&descriptor, identity)?;
                    Ok(Some(
                        descriptor
                            .clone()
                            .with_distributed_commit(self.last_commit_outcome),
                    ))
                }
                (None, None) => Ok(None),
                _ => Err(ReplicatedTextSessionError::Contract(
                    "partition cache state and rank-local identity ownership disagree".into(),
                )),
            }
        })();
        let phase = crate::DistributedExecutionPhase::PromptCacheSavePreflight;
        let agreement = self.agree_cache_control_phase(phase, preflight.is_ok(), context);
        let local_descriptor = match (preflight, agreement) {
            (Ok(local), Ok(true)) => local,
            (Ok(_), Ok(false)) => return self.fence_remote_cache_control_failure(phase),
            (Ok(_), Err(error)) => return Err(error),
            (Err(error), _) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };

        let transaction = local_descriptor.map(|descriptor| {
            let transaction = crate::PreparedPromptCachePublication::stage(
                destination,
                descriptor.topology(),
                options,
                |store, options| {
                    prompt_cache::publish_cached_state::<B, M, _, _>(
                        &mut self.mechanisms,
                        &mut self.state,
                        store,
                        descriptor.clone(),
                        prefix_token_ids,
                        options,
                    )
                },
            )?;
            transaction
                .manifest()
                .validate_compatibility(&descriptor, prefix_token_ids)?;
            Ok(transaction)
        });
        let local_success = transaction.as_ref().is_none_or(Result::is_ok);
        let phase = crate::DistributedExecutionPhase::PromptCacheSavePreparation;
        let agreement = self.agree_cache_control_phase(phase, local_success, context);
        let mut transaction = match (transaction, agreement) {
            (Some(Ok(transaction)), Ok(true)) => Some(transaction),
            (None, Ok(true)) => None,
            (Some(Ok(transaction)), Ok(false)) => {
                transaction.rollback();
                return self.fence_remote_cache_control_failure(phase);
            }
            (None, Ok(false)) => return self.fence_remote_cache_control_failure(phase),
            (Some(Ok(transaction)), Err(error)) => {
                transaction.rollback();
                return Err(error);
            }
            (None, Err(error)) => return Err(error),
            (Some(Err(error)), _) => {
                self.control_fence = Some(phase);
                return Err(error);
            }
        };

        let publication = transaction
            .as_mut()
            .map(crate::PreparedPromptCachePublication::publish);
        let local_success = publication.as_ref().is_none_or(Result::is_ok);
        let phase = crate::DistributedExecutionPhase::PromptCacheSavePublication;
        let agreement = self.agree_cache_control_phase(phase, local_success, context);
        let agreed = match (publication, agreement) {
            (Some(Err(error)), _) => {
                transaction
                    .take()
                    .expect("failed publication retains its transaction")
                    .rollback();
                self.control_fence = Some(phase);
                return Err(ReplicatedTextSessionError::PromptCacheStorage(error));
            }
            (Some(Ok(())) | None, Err(error)) => {
                if let Some(transaction) = transaction.take() {
                    transaction.rollback();
                }
                return Err(error);
            }
            (Some(Ok(())) | None, Ok(agreed)) => agreed,
        };
        if !agreed {
            if let Some(transaction) = transaction {
                transaction.rollback();
            }
            return self.fence_remote_cache_control_failure(phase);
        }
        Ok(transaction.map(|transaction| {
            let manifest = transaction.manifest().clone();
            transaction.commit();
            manifest
        }))
    }
}

fn validate_distributed_commit_restore<A, P, M>(
    outcome: Option<DistributedCommitOutcome>,
) -> Result<(), ReplicatedTextSessionError<A, P, M>>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
    M: std::fmt::Display,
{
    if outcome.is_some_and(|outcome| outcome.epoch().next().is_none()) {
        return Err(ReplicatedTextSessionError::Contract(
            "distributed commit epoch overflow".into(),
        ));
    }
    Ok(())
}

fn validate_architecture_geometry<A, B, S>(
    architecture: &A,
    selected: &SelectedReplicatedTextRealization,
) -> Result<(), String>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    A::Error: std::fmt::Display,
{
    let requirements = selected.requirements();
    let graph = architecture
        .execution_graph()
        .map_err(|error| error.to_string())?;
    if &graph != requirements.execution_graph() {
        return Err("architecture execution graph differs from selection".into());
    }
    let units = architecture
        .execution_unit_layout()
        .map_err(|error| error.to_string())?;
    if &units != requirements.execution_units() {
        return Err("architecture execution-unit layout differs from selection".into());
    }
    for group in 0..graph.groups().len() {
        if architecture.group_transport(group) != requirements.group_transports()[group] {
            return Err(format!(
                "architecture execution group {group} differs from selection"
            ));
        }
    }
    let layout = architecture
        .state_layout()
        .map_err(|error| error.to_string())?;
    if &layout != selected.state().layout() {
        return Err("architecture state layout differs from selection".into());
    }
    Ok(())
}

fn validate_architecture_parameters(
    description: &crate::ArchitectureParameterDescription,
    selected: &SelectedReplicatedTextRealization,
    selected_formats: bool,
) -> Result<BTreeMap<String, Vec<ReplicatedTextOutputCompanion>>, String> {
    let requirements = selected.requirements();
    let mut actual = BTreeMap::<String, (Vec<usize>, ParameterGroupOwner)>::new();
    let mut companions = Vec::new();
    for group in description.groups() {
        for member in group.group().members() {
            match (member.linear_companion(), member.linear_companion_of()) {
                (None, None) => {
                    if actual
                        .insert(
                            member.target().to_owned(),
                            (member.global_shape().to_vec(), group.owner().clone()),
                        )
                        .is_some()
                    {
                        return Err(format!(
                            "constructed architecture repeats primary parameter {:?}",
                            member.target()
                        ));
                    }
                }
                (Some(role), Some(primary)) => companions.push((
                    member.target().to_owned(),
                    member.global_shape().to_vec(),
                    group.owner().clone(),
                    role,
                    primary.as_str().to_owned(),
                )),
                _ => {
                    return Err(format!(
                        "constructed parameter {:?} has incomplete linear companion metadata",
                        member.target()
                    ));
                }
            }
        }
    }
    let expected = requirements
        .parameters()
        .iter()
        .filter(|parameter| {
            !matches!(
                parameter.presence(),
                ReplicatedTextParameterPresence::OptionalAbsent
                    | ReplicatedTextParameterPresence::Tied { .. }
            ) && parameter.role() != crate::ReplicatedTextParameterRole::FormatCompanion
        })
        .map(|parameter| parameter.name())
        .collect::<BTreeSet<_>>();
    for (name, shape, owner, _, _) in &companions {
        if expected.contains(name.as_str())
            && actual
                .insert(name.clone(), (shape.clone(), owner.clone()))
                .is_some()
        {
            return Err(format!(
                "constructed architecture repeats selected parameter {name:?}"
            ));
        }
    }
    let actual_names = actual.keys().map(String::as_str).collect::<BTreeSet<_>>();
    if expected != actual_names {
        return Err(format!(
            "selected parameter catalog differs from constructed architecture: missing {:?}, unexpected {:?}",
            expected.difference(&actual_names).collect::<Vec<_>>(),
            actual_names.difference(&expected).collect::<Vec<_>>()
        ));
    }
    for parameter in requirements.parameters().iter().filter(|parameter| {
        !matches!(
            parameter.presence(),
            ReplicatedTextParameterPresence::OptionalAbsent
                | ReplicatedTextParameterPresence::Tied { .. }
        ) && parameter.role() != crate::ReplicatedTextParameterRole::FormatCompanion
    }) {
        let (shape, owner) = actual
            .get(parameter.name())
            .expect("equal parameter-name sets contain every requirement");
        let expected_owner = parameter
            .owner()
            .parameter_group_owner()
            .map_err(|error| error.to_string())?;
        let owner_matches = owner.refines_storage_owner(&expected_owner);
        let mut expected_shape = parameter.logical_shape().to_vec();
        let realization = selected_formats
            .then(|| {
                selected
                    .parameters()
                    .iter()
                    .find(|realization| realization.name() == parameter.name())
            })
            .flatten();
        let executable = realization.map_or(parameter.native_executable(), |realization| {
            realization.executable()
        });
        if (!selected_formats
            || realization.is_some_and(|realization| {
                matches!(
                    realization.lowering(),
                    crate::WeightLoweringKind::Direct | crate::WeightLoweringKind::Derived
                )
            }))
            && executable == oi_kit_inference_checkpoint::LinearFormat::MxFp4
            && matches!(
                parameter.source_encoding(),
                Some(
                    oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(
                        oi_kit_inference_checkpoint::StoredDtype::U8
                    )
                )
            )
        {
            expected_shape = parameter
                .physical_shape()
                .expect("direct native realization has admitted physical geometry")
                .to_vec();
        }
        // Architecture descriptions remain semantic and may therefore expose
        // the logical module geometry. Backends whose constructed module owns
        // an already-packed transform expose the exact selected executable
        // geometry instead. Keep both identities distinct and accept only the
        // two shapes derived from this selected task.
        let selected_lowering = realization.map_or(crate::WeightLoweringKind::Direct, |selected| {
            selected.lowering()
        });
        let selected_executable_shape = Some((|| {
            let descriptor = parameter
                .lowering_descriptor(executable)
                .map_err(|error| error.to_string())?;
            let mut packed = descriptor.logical_shape().to_vec();
            let Some(axis) = descriptor.packed_axis() else {
                return Ok(packed);
            };
            let bits = match executable {
                oi_kit_inference_checkpoint::LinearFormat::Affine(config) => {
                    usize::try_from(config.bits).map_err(|_| {
                        format!(
                            "selected parameter {:?} has invalid affine packing bits",
                            parameter.name()
                        )
                    })?
                }
                oi_kit_inference_checkpoint::LinearFormat::MxFp4
                | oi_kit_inference_checkpoint::LinearFormat::NvFp4 => 4,
                oi_kit_inference_checkpoint::LinearFormat::Dense
                | oi_kit_inference_checkpoint::LinearFormat::E4M3BlockFp8(_) => return Ok(packed),
                oi_kit_inference_checkpoint::LinearFormat::GgufIQuant { ggml_type, .. } => {
                    if selected_lowering.transforms_payload() {
                        return Err(format!(
                            "selected parameter {:?} cannot apply a load-time GGUF transform",
                            parameter.name()
                        ));
                    }
                    let (block, bytes) = ggml_type
                        .block_and_bytes()
                        .map_err(|error| error.to_string())?;
                    let block = usize::try_from(block)
                        .map_err(|_| "GGUF block width is not representable".to_owned())?;
                    let bytes = usize::try_from(bytes)
                        .map_err(|_| "GGUF block bytes are not representable".to_owned())?;
                    let packed_bytes = packed[axis]
                        .checked_mul(bytes)
                        .ok_or_else(|| "GGUF executable geometry overflowed".to_owned())?;
                    if !packed_bytes.is_multiple_of(block) {
                        return Err(format!(
                            "selected parameter {:?} GGUF executable geometry is not block aligned",
                            parameter.name()
                        ));
                    }
                    packed[axis] = packed_bytes / block;
                    return Ok(packed);
                }
            };
            let packed_bits = packed[axis].checked_mul(bits).ok_or_else(|| {
                format!(
                    "selected parameter {:?} executable geometry overflowed",
                    parameter.name()
                )
            })?;
            if !packed_bits.is_multiple_of(32) {
                return Err(format!(
                    "selected parameter {:?} executable geometry {}x{} bits is not U32 aligned (logical {:?}, physical {:?})",
                    parameter.name(),
                    packed[axis],
                    bits,
                    descriptor.logical_shape(),
                    descriptor.physical_shape()
                ));
            }
            packed[axis] = packed_bits / 32;
            Ok(packed)
        })()?);
        let shape_matches = shape == &expected_shape
            || selected_executable_shape
                .as_ref()
                .is_some_and(|selected| shape == selected);
        if !shape_matches || !owner_matches {
            return Err(format!(
                "selected parameter {:?} expects logical shape {expected_shape:?} or selected executable shape {selected_executable_shape:?} and owner {:?}, constructed shape {shape:?} and owner {owner:?}",
                parameter.name(),
                parameter.owner()
            ));
        }
    }

    let mut output_companions = BTreeMap::<String, Vec<ReplicatedTextOutputCompanion>>::new();
    for (name, shape, owner, role, primary) in companions {
        if name == primary || !expected.contains(primary.as_str()) {
            return Err(format!(
                "constructed companion {name:?} names unselected primary {primary:?}"
            ));
        }
        if selected_formats {
            let recipe = selected.requirements().derived_recipes().get(&name);
            let output = selected.requirements().derived_recipe_outputs().get(&name);
            let companion = match (recipe, output) {
                (Some(recipe), Some(output)) => {
                    ReplicatedTextOutputCompanion::new(name, role, shape, owner).map(|companion| {
                        companion.with_derived_recipe(recipe.clone(), output.clone())
                    })
                }
                (None, None) => ReplicatedTextOutputCompanion::new(name, role, shape, owner),
                _ => {
                    return Err(format!(
                        "constructed companion {name:?} has incomplete derived metadata"
                    ));
                }
            }
            .map_err(|error| error.to_string())?;
            let companion = match requirements
                .parameters()
                .iter()
                .find(|parameter| parameter.name() == companion.name())
            {
                Some(parameter)
                    if matches!(
                        parameter.source_encoding(),
                        Some(oi_kit_inference_checkpoint::SourceTensorEncoding::Gguf { .. })
                    ) =>
                {
                    let [source] = parameter.physical_sources() else {
                        return Err(format!(
                            "translated catalog companion {:?} has ambiguous provenance",
                            companion.name()
                        ));
                    };
                    companion.with_catalog_source(source.clone())
                }
                _ => companion,
            };
            output_companions
                .entry(primary)
                .or_default()
                .push(companion);
        }
    }
    Ok(output_companions)
}

fn validate_selected_state(selected: &SelectedReplicatedTextRealization) -> Result<(), String> {
    use oi_kit_inference_core::cache::StateResidencyClass;

    if !selected.topology().is_replicated() {
        return Err("selected replicated-text topology is not replicated".into());
    }
    if selected.state().layout() != selected.requirements().state_layout()
        || selected.state().access() != selected.requirements().state_access()
    {
        return Err("selected state contract differs from architecture requirements".into());
    }
    let mut cursor = 0;
    for layer in 0..selected.state().layout().len() {
        for expected in selected
            .state()
            .layout()
            .components(layer)
            .expect("validated state layout exposes every layer")
        {
            let component = selected.state().components().get(cursor).ok_or_else(|| {
                format!("selected state omits component {cursor} at layer {layer}")
            })?;
            if component.layer() != layer || component.component() != expected {
                return Err(format!(
                    "selected state component {cursor} differs from layer {layer} requirements"
                ));
            }
            let expected_placement = match selected.state().policy() {
                crate::CacheResidencyPolicy::Device => crate::StateComponentPlacement::Device,
                crate::CacheResidencyPolicy::Paged(_) => match expected.residency() {
                    StateResidencyClass::SealablePaged => crate::StateComponentPlacement::Paged,
                    StateResidencyClass::AlwaysDeviceMutable
                    | StateResidencyClass::LayerScopedOffloadable => {
                        crate::StateComponentPlacement::Device
                    }
                },
            };
            if component.placement() != expected_placement {
                return Err(format!(
                    "selected state component {cursor} has {:?} placement, expected {expected_placement:?}",
                    component.placement()
                ));
            }
            cursor += 1;
        }
    }
    if cursor != selected.state().components().len() {
        return Err("selected state contains components beyond its architecture layout".into());
    }
    if !selected.state().checkpoint() || !selected.state().rollback() || !selected.state().reset() {
        return Err("selected state omits a required transactional lifecycle facility".into());
    }
    if selected.state().prompt_cache() != selected.prompt_cache()
        || selected.state().observation_retention()
            != (selected.session().output_observation()
                || selected.session().activation_inspection())
    {
        return Err("selected state lifecycle differs from selected session facilities".into());
    }
    if selected.grouped_operations() != selected.requirements().grouped_operations() {
        return Err("selected grouped operations differ from architecture requirements".into());
    }
    Ok(())
}

fn validate_realized_state<A, P, M, B, S>(
    state: &S,
    selected: &SelectedStateRealization,
) -> Result<(), ReplicatedTextSessionError<A, P, M>>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
    M: std::fmt::Display,
    B: NeuralBackend,
    S: RuntimeState<B>,
{
    if state.layout() != selected.layout() {
        return Err(ReplicatedTextSessionError::Contract(
            "realized state layout differs from selection".into(),
        ));
    }
    Ok(())
}

fn map_layerwise_error<A, P>(
    error: LayerwiseRuntimeError<A, P>,
) -> ReplicatedTextSessionError<A, P, std::convert::Infallible>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
{
    match error {
        LayerwiseRuntimeError::Architecture(error) => {
            ReplicatedTextSessionError::Architecture(error)
        }
        LayerwiseRuntimeError::State(error) => ReplicatedTextSessionError::State(error),
        LayerwiseRuntimeError::Layout(error) => {
            ReplicatedTextSessionError::Contract(error.to_string())
        }
        LayerwiseRuntimeError::Policy(error) => ReplicatedTextSessionError::Policy(error),
        LayerwiseRuntimeError::Submission(error) => ReplicatedTextSessionError::Contract(error),
    }
}

fn widen_infallible<A, P, M>(
    error: ReplicatedTextSessionError<A, P, std::convert::Infallible>,
) -> ReplicatedTextSessionError<A, P, M>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
    M: std::fmt::Display,
{
    match error {
        ReplicatedTextSessionError::Contract(error) => ReplicatedTextSessionError::Contract(error),
        ReplicatedTextSessionError::Partition(error) => {
            ReplicatedTextSessionError::Partition(error)
        }
        ReplicatedTextSessionError::Architecture(error) => {
            ReplicatedTextSessionError::Architecture(error)
        }
        ReplicatedTextSessionError::Policy(error) => ReplicatedTextSessionError::Policy(error),
        ReplicatedTextSessionError::ParameterReport(error) => {
            ReplicatedTextSessionError::ParameterReport(error)
        }
        ReplicatedTextSessionError::ParameterMemory(error) => {
            ReplicatedTextSessionError::ParameterMemory(error)
        }
        ReplicatedTextSessionError::Mechanism(error) => match error {},
        ReplicatedTextSessionError::BeforeStateMutation(error) => {
            ReplicatedTextSessionError::BeforeStateMutation(Box::new(widen_infallible(*error)))
        }
        ReplicatedTextSessionError::StateRestored(error) => {
            ReplicatedTextSessionError::StateRestored(Box::new(widen_infallible(*error)))
        }
        ReplicatedTextSessionError::State(error) => ReplicatedTextSessionError::State(error),
        ReplicatedTextSessionError::PromptCacheStorage(error) => {
            ReplicatedTextSessionError::PromptCacheStorage(error)
        }
        ReplicatedTextSessionError::LiveCache(error) => {
            ReplicatedTextSessionError::LiveCache(error)
        }
        ReplicatedTextSessionError::PromptCache(error) => {
            ReplicatedTextSessionError::PromptCache(error)
        }
        ReplicatedTextSessionError::CommitAborted { epoch } => {
            ReplicatedTextSessionError::CommitAborted { epoch }
        }
        ReplicatedTextSessionError::CommitIndeterminate { epoch, phase } => {
            ReplicatedTextSessionError::CommitIndeterminate { epoch, phase }
        }
    }
}

fn install_resident_policy<A, B, M>(
    storage: M::UnitStorage,
    units: Vec<A::Unit>,
    context: &B::Executor,
) -> Result<M::ResidentPolicy, oi_kit_inference_core::BackendFailure>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
{
    M::ResidentPolicy::bind_resident(storage, units, context)
}

fn install_bounded_policy<A, B, M>(storage: M::UnitStorage) -> M::BoundedPolicy
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
{
    M::BoundedPolicy::bind_bounded(storage)
}
