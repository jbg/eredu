//! Architecture-aware construction of exact backend-neutral checkpoint sources.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use oi_kit_inference_checkpoint::{
    store::{
        CheckpointSource, CompositeCheckpointSource, RestrictedCheckpointSource,
        SharedCheckpointSource, StoreError, TensorMetadata,
    },
    validation::ResolvedCheckpointPlan,
};
use oi_kit_inference_core::{
    artifact::{
        ArtifactCompanionRole, ArtifactError, ArtifactFile, ArtifactIdentity,
        DeferredArtifactIdentity,
    },
    checkpoint_mechanisms::{ModelBindingResources, TextBindingContext, TextBindingResources},
    ArtifactFormat, ModelArtifact, ModelPreparationPlan,
};
use oi_kit_inference_runtime::executable_binding::{
    BoundExecutionRoutes, PreparedExecutableConstruction, PreparedModelBinding, TextRankRoutes,
};

use crate::{
    configuration::PredictionExtensionPlan, processor_execution::PreparedProcessor,
    processor_plan::ArtifactArchitecturePlan, SelectedPreparation,
};

pub(crate) mod prediction;

// Internal projection of the total execution selection onto source admission.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum MediaProjectorSourcePolicy {
    Forbidden,
    Allowed,
}

/// Exact resolved contracts retained with a prepared source graph.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PreparedSourceResolutions {
    primary: ResolvedCheckpointPlan,
    target: ResolvedCheckpointPlan,
    companions: BTreeMap<ArtifactCompanionRole, ResolvedCheckpointPlan>,
    target_companions: BTreeMap<ArtifactCompanionRole, ResolvedCheckpointPlan>,
}

impl PreparedSourceResolutions {
    /// Contract used to construct the primary physical source.
    pub const fn primary(&self) -> &ResolvedCheckpointPlan {
        &self.primary
    }

    /// Contract authorizing the ordinary prediction target.
    pub const fn target(&self) -> &ResolvedCheckpointPlan {
        &self.target
    }

    /// Contract used to construct one separately admitted companion source.
    pub fn companion(&self, role: &ArtifactCompanionRole) -> Option<&ResolvedCheckpointPlan> {
        self.companions.get(role)
    }

    /// All companion contracts in deterministic semantic-role order.
    pub fn companions(
        &self,
    ) -> impl Iterator<Item = (&ArtifactCompanionRole, &ResolvedCheckpointPlan)> {
        self.companions.iter()
    }

    /// Companion contract that is an explicit member of the target graph.
    pub fn target_companion(
        &self,
        role: &ArtifactCompanionRole,
    ) -> Option<&ResolvedCheckpointPlan> {
        self.target_companions.get(role)
    }

    /// All companion contracts consumed by the exact target graph.
    pub fn target_companions(
        &self,
    ) -> impl Iterator<Item = (&ArtifactCompanionRole, &ResolvedCheckpointPlan)> {
        self.target_companions.iter()
    }
}

/// One exact architecture-selected source graph prepared before native materialization.
///
/// Every logical view shares the same underlying physical source objects. Creating
/// target or extension views therefore cannot multiply reader caches or reopen an
/// admitted artifact.
pub struct PreparedModelSources(Box<PreparedModelSourcesInner>);

struct PreparedModelSourcesInner {
    vl_rank: Option<crate::lfm3::vision::PreparedVlRankGraph>,
    selected: SelectedPreparation,
    inspection: oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
    graph: PreparedModelSourceGraph,
}

impl PreparedModelBinding for PreparedModelSources {
    fn session_capabilities(&self) -> oi_kit_inference_core::SessionCapabilities {
        self.selected().session_capabilities()
    }

    fn communication_manifest(
        &self,
    ) -> Option<&oi_kit_inference_core::communication::CommunicationManifest> {
        self.selected().communication_manifest()
    }
}

impl<B: oi_kit_inference_core::ModelLoadingBackend> oi_kit_inference_core::BindModelSources<B> for PreparedModelSources
where
    B: ModelBindingResources<
            Placement = B::Binding,
            BindingError = B::Error,
            TextValues: oi_kit_inference_core::backend::NativeTextValues<Error = B::Error>,
        > + for<'a> TextBindingContext<'a, RankPlacement: TextRankRoutes<'a, B>>
        + TextBindingResources<
            Neural: oi_kit_inference_nn::BlockwiseAttentionBackend,
            CacheStorage: oi_kit_inference_runtime::state::HybridCacheStorage<
                Value = <<B as TextBindingResources>::Neural as oi_kit_inference_nn::NeuralBackend>::Tensor,
            > + oi_kit_inference_core::cache::mechanisms::PoolingCacheStorage,
        >,
    B::Error: From<oi_kit_inference_core::BackendFailure>,
    Self: for<'a> PreparedExecutableConstruction<
        B::Communication,
        oi_kit_inference_runtime::executable_binding::BoundExecutableFor<B>,
        B::Error,
        BoundExecutionRoutes<'a, B>,
        Processor = PreparedProcessor,
        Discovery = PreparedModelDiscovery,
    >,
{
    type Model = oi_kit_inference_runtime::executable_binding::BoundModelFor<B>;

    fn construct_model(
        self,
        backend: &B,
        placement: B::Binding,
    ) -> Result<oi_kit_inference_core::PreparedModel<Self::Model>, oi_kit_inference_core::BackendFailure> {
        oi_kit_inference_runtime::executable_binding::construct_prepared_model(backend, self, placement)
            .map_err(|error| match error {
                oi_kit_inference_runtime::executable_binding::PreparedExecutionError::Binding(failure) => {
                    failure
                }
                error => oi_kit_inference_core::BackendFailure::from_error(error),
            })
    }
}

/// Exact source roles released only by consuming their paired total selection.
pub struct PreparedModelSourceGraph {
    source_identity: DeferredArtifactIdentity,
    execution_identity: String,
    format: ArtifactFormat,
    architecture: ArtifactArchitecturePlan,
    prediction_extension: Option<PredictionExtensionPlan>,
    pub(crate) prediction_placement: crate::prediction_extension::PredictionPlacementSlot,
    primary: SharedCheckpointSource,
    companions: BTreeMap<ArtifactCompanionRole, SharedCheckpointSource>,
    complete: SharedCheckpointSource,
    target: SharedCheckpointSource,
    extension: Option<SharedCheckpointSource>,
    component_sources:
        BTreeMap<crate::artifact_preparation::ArtifactSourceRole, SharedCheckpointSource>,
    resolutions: PreparedSourceResolutions,
    source_metadata: BTreeMap<String, TensorMetadata>,
    retained_construction: Option<crate::prepared_execution::RetainedArchitectureConstruction>,
}

/// Retained discovery declarations; content hashing happens only on discovery demand.
#[derive(Debug, Clone)]
pub struct PreparedModelDiscovery {
    resource_selection: oi_kit_inference_runtime::SelectedReplicatedTextRealization,
    generation_memory:
        Result<oi_kit_inference_runtime::memory_forecast::LoadedMemoryGeometry, String>,
    identity: DeferredArtifactIdentity,
    execution_identity: String,
    descriptor: oi_kit_inference_core::ArchitectureDescriptor,
    partition_selection: Option<crate::SelectedExecution>,
    target_static: Result<Option<crate::external_assistant::TargetStaticDescription>, String>,
    partition_parameters: Option<Arc<oi_kit_inference_runtime::ArchitectureParameterDescription>>,
    partition_parameter_index: Option<Arc<oi_kit_inference_runtime::ParameterMemberIndex>>,
    partition_hooks: Option<oi_kit_inference_runtime::inspection::ObservationHookSupport>,
    support: oi_kit_inference_core::ObservationSupportReport,
    observation_context: oi_kit_inference_runtime::inspection::ObservationExecutionContext,
    intervention_points: Vec<oi_kit_inference_core::intervention::InterventionPoint>,
    prediction: Option<PreparedPredictionDiscovery>,
}

#[derive(Debug, Clone)]
struct PreparedPredictionDiscovery {
    resources:
        Result<oi_kit_inference_runtime::prediction_resources::EmbeddedPredictionTopology, String>,
    placement: crate::prediction_extension::PredictionPlacementSlot,
    descriptor: Result<oi_kit_inference_core::ArchitectureDescriptor, String>,
    intervention_points: Vec<oi_kit_inference_core::intervention::InterventionPoint>,
}

impl oi_kit_inference_runtime::capture::SpeculativePartitionCaptureDiscovery
    for PreparedModelDiscovery
{
    fn speculative_layout(
        self: std::sync::Arc<Self>,
        execution: &oi_kit_inference_runtime::speculative::SpeculativeActivationExecution,
        max_ranks: usize,
    ) -> Result<
        Option<oi_kit_inference_runtime::capture::SpeculativePartitionLayout>,
        oi_kit_inference_core::capture::CaptureError,
    > {
        let Some(layout) = self
            .speculative_component_partition_layouts(execution, max_ranks)
            .map_err(|error| {
                oi_kit_inference_core::capture::CaptureError::Unsupported(error.to_string())
            })?
        else {
            return Ok(None);
        };
        let layout = std::sync::Arc::new(layout);
        let execution = execution.clone();
        Ok(Some(
            oi_kit_inference_runtime::capture::SpeculativePartitionLayout::new(
                layout.clone(),
                move |mechanisms, session_identity, overlay, collector| {
                    self.speculative_activations_with_partition_support(
                        &execution,
                        mechanisms,
                        session_identity,
                        overlay,
                        &layout,
                        collector,
                    )
                },
            ),
        ))
    }

    fn execution_identity(&self) -> &str {
        self.execution_identity()
    }

    fn tensor_parallel_communication(
        &self,
    ) -> Option<(
        oi_kit_inference_core::CollectiveGroupId,
        &oi_kit_inference_core::communication::CommunicationManifest,
    )> {
        self.tensor_parallel_communication()
    }
}

impl oi_kit_inference_runtime::capture::partition::PartitionCaptureDiscovery
    for PreparedModelDiscovery
{
    type Layout = crate::component_partition::ComponentPartitionLayouts;

    fn capture_layout(
        &self,
        max_ranks: usize,
    ) -> Result<Option<Self::Layout>, oi_kit_inference_core::capture::CaptureError> {
        self.component_partition_layouts(max_ranks)
            .map_err(|error| {
                oi_kit_inference_core::capture::CaptureError::Unsupported(error.to_string())
            })
    }

    fn project_capture_support(
        &self,
        layout: &Self::Layout,
        collector: &mut dyn FnMut(
            &oi_kit_inference_core::ObservationPoint,
        ) -> oi_kit_inference_core::ObservationSupportStatus,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDeclarations,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.capture_declarations_with_partition_support(layout, collector)
    }

    fn capture_artifact_identity(&self) -> &DeferredArtifactIdentity {
        &self.identity
    }

    fn capture_execution_identity(&self) -> &str {
        self.execution_identity()
    }
}

impl oi_kit_inference_runtime::executable_binding::discovery::LoadedModelDiscovery
    for PreparedModelDiscovery
{
    fn capture_declarations(&self) -> oi_kit_inference_core::capture::CaptureDeclarations {
        self.capture_declarations()
    }

    fn capture(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.capture()
    }

    fn identity_is_resolved(&self) -> bool {
        self.identity_is_resolved()
    }

    fn intervention(
        &self,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
    ) -> Result<
        oi_kit_inference_core::intervention::InterventionDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.intervention(mechanisms)
    }

    fn speculative_activations(
        &self,
        execution: &oi_kit_inference_runtime::speculative::SpeculativeActivationExecution,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
        session_identity: &str,
        overlay: Option<&str>,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeActivationDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.speculative_activations(execution, mechanisms, session_identity, overlay)
    }

    fn bind_partition_capture(
        &self,
        collector: &dyn oi_kit_inference_runtime::capture::partition::PartitionCaptureCollectorFacts,
        setup: oi_kit_inference_core::communication::CommunicationSessionIdentity,
    ) -> Result<
        oi_kit_inference_runtime::capture::partition::LoadedPartitionCapture,
        oi_kit_inference_core::capture::CaptureError,
    > {
        oi_kit_inference_runtime::capture::partition::PartitionCaptureDiscovery::bind_partition_capture(
            self, collector, setup,
        )
    }

    fn generation_memory(
        &self,
    ) -> Result<
        &oi_kit_inference_runtime::memory_forecast::LoadedMemoryGeometry,
        oi_kit_inference_core::CapabilityError,
    > {
        self.generation_memory()
    }

    fn embedded_prediction_topology(
        &self,
    ) -> Result<
        Option<&oi_kit_inference_runtime::prediction_resources::EmbeddedPredictionTopology>,
        oi_kit_inference_core::resources::ResourceDescriptionError,
    > {
        self.embedded_prediction_topology()
    }

    fn partition_parameter_tasks(
        &self,
    ) -> Option<(
        &[oi_kit_inference_runtime::ReplicatedTextMaterializationTask],
        &[oi_kit_inference_runtime::ReplicatedTextMaterializationTask],
    )> {
        self.partition_parameter_task_slices()
    }

    fn parameter_partition_layout_for_rank(
        &self,
        parameter: &str,
        global_rank: usize,
        reservation: &mut dyn oi_kit_inference_core::capture::CaptureReservation,
    ) -> Result<
        Option<oi_kit_inference_runtime::ParameterPartitionLayout>,
        oi_kit_inference_core::parameters::ParameterError,
    > {
        self.parameter_partition_layout_for_rank(parameter, global_rank, reservation)
    }

    fn prepare_target_capture_placement(
        &self,
        paths: &[String],
    ) -> Result<
        Option<
            Box<dyn oi_kit_inference_runtime::executable_binding::discovery::ExternalTargetCapturePlacement>,
        >,
        oi_kit_inference_core::BackendFailure,
    >{
        self.prepare_target_capture_placement(paths)
            .map(|placement| placement.map(|placement| Box::new(placement) as Box<_>))
            .map_err(oi_kit_inference_core::BackendFailure::from_error)
    }

    fn prepare_target_static_placement(
        &self,
        kind: oi_kit_inference_runtime::speculative::ExternalPredictionTargetOperationKind,
    ) -> Result<
        Option<
            Box<dyn oi_kit_inference_runtime::executable_binding::discovery::ExternalTargetStaticPlacement>,
        >,
        oi_kit_inference_nn::Error,
    >{
        self.prepare_target_static_placement(kind)
            .map(|placement| placement.map(|placement| Box::new(placement) as Box<_>))
    }
}

impl PreparedModelDiscovery {
    /// Exact tensor group and complete manifest retained by this target discovery.
    /// Native binding validates the manifest before borrowing the realized group.
    pub fn tensor_parallel_communication(
        &self,
    ) -> Option<(
        oi_kit_inference_core::CollectiveGroupId,
        &oi_kit_inference_core::communication::CommunicationManifest,
    )> {
        let selected = self.partition_selection.as_ref()?;
        Some((
            selected.partitioned_tensor_group()?,
            selected.communication_manifest()?,
        ))
    }

    /// Retained selected geometry for loaded request forecasts; never resolves source identity.
    pub fn generation_memory(
        &self,
    ) -> Result<
        &oi_kit_inference_runtime::memory_forecast::LoadedMemoryGeometry,
        oi_kit_inference_core::CapabilityError,
    > {
        self.generation_memory
            .as_ref()
            .map_err(|reason| oi_kit_inference_core::CapabilityError::Observation(reason.clone()))
    }
    /// Retains hook facts projected from the actual constructed executor and
    /// architecture. Backend collectors cannot infer these from parameter shapes.
    pub fn bind_partition_observation_hooks(
        mut self,
        hooks: Option<oi_kit_inference_runtime::inspection::ObservationHookSupport>,
    ) -> Result<Self, oi_kit_inference_core::capture::CaptureError> {
        match (&self.partition_selection, &self.partition_parameters, hooks) {
            (Some(_), Some(_), Some(_)) | (None, None, None) => {}
            _ => {
                return Err(oi_kit_inference_core::capture::CaptureError::Invalid(
                    "partition hook facts differ from the constructed execution".into(),
                ))
            }
        }
        self.partition_hooks = hooks;
        Ok(self)
    }

    /// Pairs retained cold discovery with the global parameter declaration that
    /// the shared partition constructor checked before native materialization.
    /// Backends forward this declaration from the completed session; checkpoint
    /// metadata and locally visited native slots are not substitutes.
    pub fn bind_partition_parameters(
        mut self,
        parameters: Option<Arc<oi_kit_inference_runtime::ArchitectureParameterDescription>>,
    ) -> Result<Self, oi_kit_inference_core::capture::CaptureError> {
        use oi_kit_inference_core::capture::CaptureError;
        match (&self.partition_selection, &parameters) {
            (Some(selected), Some(parameters)) => {
                let requirements = selected.text_realization().requirements();
                if parameters.graph() != requirements.execution_graph()
                    || parameters.unit_layout() != requirements.execution_units()
                {
                    return Err(CaptureError::Invalid(
                        "prepared parameter topology differs from retained execution".into(),
                    ));
                }
            }
            (None, None) => {}
            _ => {
                return Err(CaptureError::Invalid(
                    "prepared partition metadata and retained execution disagree".into(),
                ));
            }
        }
        self.partition_parameter_index = self
            .partition_selection
            .as_ref()
            .zip(parameters.as_ref())
            .map(|(selected, parameters)| {
                Arc::new(oi_kit_inference_runtime::ParameterMemberIndex::new(
                    selected.text_realization().materialization_tasks(),
                    parameters.clone(),
                ))
            });
        self.partition_parameters = parameters;
        Ok(self)
    }

    /// Placement retained by successful prediction materialization for these exact
    /// prepared sources. Cold discovery has no constructed placement yet.
    pub fn prediction_placement(
        &self,
    ) -> Option<&Arc<crate::prediction_extension::PreparedPredictionPlacement>> {
        self.prediction.as_ref()?.placement.get()
    }

    /// Retained cold prediction invocation, sharing, state and target-feature facts.
    /// Querying loaded discovery performs no materialization or execution.
    pub fn embedded_prediction_topology(
        &self,
    ) -> Result<
        Option<&oi_kit_inference_runtime::prediction_resources::EmbeddedPredictionTopology>,
        oi_kit_inference_core::resources::ResourceDescriptionError,
    > {
        self.prediction
            .as_ref()
            .map(|prediction| {
                prediction.resources.as_ref().map_err(|reason| {
                    oi_kit_inference_core::resources::ResourceDescriptionError::Invalid(
                        reason.clone(),
                    )
                })
            })
            .transpose()
    }

    /// Composes ordinary prepared slots, actual prediction-local state and retained
    /// target values. It neither acquires modules nor advances the session.
    pub fn describe_embedded_prediction_resources(
        &self,
        slots: &[oi_kit_inference_runtime::parameter_operations::PreparedParameterSlot],
        residency: Option<&oi_kit_inference_runtime::ResidencyReport>,
        query: &oi_kit_inference_runtime::prediction_resources::PredictionResourceQuery,
    ) -> Result<
        Option<oi_kit_inference_core::resources::ResourceDescription>,
        oi_kit_inference_core::resources::ResourceDescriptionError,
    > {
        let Some(topology) = self.embedded_prediction_topology()? else {
            return Ok(None);
        };
        let placement = self.prediction_placement();
        oi_kit_inference_runtime::prediction_resources::describe_prediction_resources(
            topology,
            &self.resource_selection,
            placement.map(|p| p.state()),
            placement.map_or(&[], |p| p.modules()),
            slots,
            residency,
            query,
        )
        .map(Some)
    }

    /// Exact architecture execution identity, independent of rank-local shapes.
    pub fn execution_identity(&self) -> &str {
        &self.execution_identity
    }

    /// Global selected parameter tasks retained by the actual partition
    /// construction. These are declarations, not evidence of loaded local slots.
    /// Reading them neither resolves sources nor allocates native resources.
    pub fn partition_parameter_tasks(
        &self,
    ) -> Option<
        impl Iterator<Item = &oi_kit_inference_runtime::ReplicatedTextMaterializationTask> + Clone,
    > {
        let (target, auxiliary) = self.partition_parameter_task_slices()?;
        Some(target.iter().chain(auxiliary))
    }

    fn partition_parameter_task_slices(
        &self,
    ) -> Option<(
        &[oi_kit_inference_runtime::ReplicatedTextMaterializationTask],
        &[oi_kit_inference_runtime::ReplicatedTextMaterializationTask],
    )> {
        self.partition_parameters.as_ref()?;
        let text = self.partition_selection.as_ref()?.text_realization();
        Some((
            text.materialization_tasks(),
            text.auxiliary_materialization_tasks(),
        ))
    }

    /// Resolves one global parameter through the retained executable task,
    /// physical placement and pipeline ownership. It never resolves sources or
    /// accesses native values, and charges metadata before allocating it.
    pub fn parameter_partition_layout_for_rank(
        &self,
        parameter: &str,
        global_rank: usize,
        reservation: &mut (impl oi_kit_inference_core::capture::CaptureReservation + ?Sized),
    ) -> Result<
        Option<oi_kit_inference_runtime::ParameterPartitionLayout>,
        oi_kit_inference_core::parameters::ParameterError,
    > {
        let Some(selected) = &self.partition_selection else {
            return Ok(None);
        };
        let parameters = self.partition_parameters.as_ref().ok_or_else(|| {
            oi_kit_inference_core::parameters::ParameterError::Invalid(
                "parameter discovery has not been bound to the constructed partition".into(),
            )
        })?;
        let target = selected.parameter_partition_layout_with_index(
            parameters,
            parameter,
            global_rank,
            self.partition_parameter_index.as_deref(),
            reservation,
        );
        match (target, self.prediction_placement()) {
            (
                Err(oi_kit_inference_core::parameters::ParameterError::Missing(_)),
                Some(prediction),
            ) => {
                if selected.parallel_topology().map(|rank| rank.topology())
                    != Some(prediction.topology().topology())
                {
                    return Err(oi_kit_inference_core::parameters::ParameterError::Invalid(
                        "prediction parameter placement differs from retained target topology"
                            .into(),
                    ));
                }
                crate::partitioned_execution::prediction_parameter_layout_for_rank(
                    prediction,
                    selected
                        .text_realization()
                        .auxiliary_materialization_tasks(),
                    parameter,
                    global_rank,
                    reservation,
                )
                .map(Some)
            }
            (result, _) => result,
        }
    }

    /// Compiles bounded global producer layouts from the actual retained model.
    /// This performs no content hashing, artifact access or native work. Layouts
    /// are declarations; they do not grant capture or communication authority.
    pub fn component_partition_layouts(
        &self,
        max_ranks: usize,
    ) -> Result<
        Option<crate::component_partition::ComponentPartitionLayouts>,
        crate::component_partition::ComponentPartitionError,
    > {
        let Some(selected) = &self.partition_selection else {
            return Ok(None);
        };
        let parameters = self.partition_parameters.as_ref().ok_or_else(|| {
            oi_kit_inference_core::capture::CaptureError::Invalid(
                "component discovery has not been bound to the constructed partition".into(),
            )
        })?;
        selected.component_partition_layouts(&self.descriptor, parameters, max_ranks)
    }

    pub(crate) fn static_partition_selection(&self) -> Option<&crate::SelectedExecution> {
        self.partition_selection.as_ref()
    }

    /// Selects authoritative static sources using the exact constructed parameter
    /// coordinates. No payload, source identity hash, device or tensor is read.
    pub fn prepare_target_static_placement(
        &self,
        kind: crate::composite_execution::ExternalPredictionTargetOperationKind,
    ) -> Result<
        Option<crate::external_assistant::PreparedTargetStaticPlacement>,
        oi_kit_inference_nn::Error,
    > {
        if self.partition_selection.is_none() {
            return Ok(None);
        }
        let description = self
            .target_static
            .as_ref()
            .map_err(oi_kit_inference_nn::Error::backend)?;
        description
            .as_ref()
            .map(|description| {
                crate::external_assistant::PreparedTargetStaticPlacement::prepare(
                    self,
                    description,
                    kind,
                )
            })
            .transpose()
            .map(Option::flatten)
    }

    /// Prepares complete decoder-hidden capture producers from retained selection
    /// and parameter ownership. No artifact identity, source or native value is read.
    /// Direct sessions return no transport declaration.
    pub fn prepare_target_capture_placement(
        &self,
        paths: &[String],
    ) -> Result<
        Option<crate::external_assistant::PreparedTargetCapturePlacement>,
        crate::component_partition::ComponentPartitionError,
    > {
        let Some(selected) = &self.partition_selection else {
            return Ok(None);
        };
        crate::external_assistant::PreparedTargetCapturePlacement::prepare(
            selected,
            &self.descriptor,
            &self.execution_identity,
            paths,
            |maximum_ranks| self.component_partition_layouts(maximum_ranks),
        )
        .map(Some)
    }

    /// Combines target ownership with the actual prepared prediction modules.
    /// Each prediction scope keeps its independent head and invocation geometry;
    /// this projection performs no native work and grants no capture authority.
    pub fn speculative_component_partition_layouts(
        &self,
        execution: &crate::speculative_execution::SpeculativeActivationExecution,
        max_ranks: usize,
    ) -> Result<
        Option<crate::component_partition::ComponentPartitionLayouts>,
        crate::component_partition::ComponentPartitionError,
    > {
        let Some(target) = self.component_partition_layouts(max_ranks)? else {
            return Ok(None);
        };
        if execution.is_shared_backbone() {
            return Ok(Some(target));
        }
        let prediction = self.prediction.as_ref().ok_or_else(|| {
            oi_kit_inference_core::capture::CaptureError::Unsupported(
                "prepared sources have no selected prediction catalog".into(),
            )
        })?;
        let placement = prediction.placement.get().ok_or_else(|| {
            oi_kit_inference_core::capture::CaptureError::Invalid(
                "prediction placement has not been bound by materialization".into(),
            )
        })?;
        target
            .with_prediction(
                prediction.descriptor.as_ref().map_err(|reason| {
                    oi_kit_inference_core::capture::CaptureError::Invalid(reason.clone())
                })?,
                placement,
                execution,
            )
            .map(Some)
    }

    /// Projects retained architecture and collector facts without hashing sources.
    pub fn capture_declarations(&self) -> oi_kit_inference_core::capture::CaptureDeclarations {
        oi_kit_inference_core::capture::CaptureDeclarations {
            catalog: self.descriptor.observations.clone(),
            support: self.support.clone(),
        }
    }

    /// Resolves the exact identity of the retained artifact.
    pub fn artifact_identity(&self) -> Result<String, Arc<ArtifactError>> {
        self.identity.resolve().map(|identity| identity.to_string())
    }

    /// Resolves the exact content identity for a caller using capture features.
    pub fn capture(
        &self,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(oi_kit_inference_core::capture::CaptureDiscovery {
            artifact_identity: self.artifact_identity().map_err(|error| {
                oi_kit_inference_core::capture::CaptureError::Invalid(error.to_string())
            })?,
            catalog: self.descriptor.observations.clone(),
            support: self.support.clone(),
        })
    }

    /// Refines partition support using retained architecture placement and exact
    /// native collector facts. Existing selection/phase/mechanism gates still
    /// apply; a callback cannot enable a disabled instrumented execution route.
    pub fn capture_with_partition_support(
        &self,
        layouts: &crate::component_partition::ComponentPartitionLayouts,
        partition: impl FnMut(
            &oi_kit_inference_core::ObservationPoint,
        ) -> oi_kit_inference_core::ObservationSupportStatus,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        let declarations = self.capture_declarations_with_partition_support(layouts, partition)?;
        let mut discovery = self.capture()?;
        discovery.catalog = declarations.catalog;
        discovery.support = declarations.support;
        Ok(discovery)
    }

    /// Projects partition support using retained layouts and collector facts only.
    pub fn capture_declarations_with_partition_support(
        &self,
        layouts: &crate::component_partition::ComponentPartitionLayouts,
        mut partition: impl FnMut(
            &oi_kit_inference_core::ObservationPoint,
        ) -> oi_kit_inference_core::ObservationSupportStatus,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDeclarations,
        oi_kit_inference_core::capture::CaptureError,
    > {
        let mut declarations = self.capture_declarations();
        let mut support = oi_kit_inference_runtime::inspection::observation_support_with_partition(
            &self.descriptor.observations,
            self.observation_context,
            |point| match layouts
                .capture_hook_support(&point.path, self.partition_hooks.unwrap_or_default())
            {
                oi_kit_inference_core::ObservationSupportStatus::Supported => partition(point),
                status => status,
            },
        );
        support.capture = self.support.capture.clone();
        declarations.support = support;
        Ok(declarations)
    }

    /// Combines retained semantic points with current native intervention facts.
    pub fn intervention(
        &self,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
    ) -> Result<
        oi_kit_inference_core::intervention::InterventionDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        Ok(oi_kit_inference_runtime::inspection::intervention_support(
            self.intervention_points.clone(),
            &self.capture()?,
            mechanisms,
        ))
    }

    /// Projects invocation-scoped support from actual typed prediction hooks.
    /// Only the declared prediction condition is discharged; media, collector,
    /// phase and partition requirements retain their own admission gates.
    pub fn speculative_activations(
        &self,
        execution: &crate::speculative_execution::SpeculativeActivationExecution,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
        session_identity: &str,
        active_overlay: Option<&str>,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeActivationDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.speculative_activations_inner(
            execution,
            mechanisms,
            session_identity,
            active_overlay,
            None,
            |_| {
                oi_kit_inference_core::ObservationSupportStatus::Unverified(
                    "partition collector is not bound".into(),
                )
            },
        )
    }

    /// Refines the internal report with exact retained producer layouts and
    /// native collector facts. Prediction hooks come from the sealed execution
    /// contract; target hooks retain their ordinary constructed-executor gate.
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_activations_with_partition_support(
        &self,
        execution: &crate::speculative_execution::SpeculativeActivationExecution,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
        session_identity: &str,
        active_overlay: Option<&str>,
        layouts: &crate::component_partition::ComponentPartitionLayouts,
        partition: impl FnMut(
            &oi_kit_inference_core::ObservationPoint,
        ) -> oi_kit_inference_core::ObservationSupportStatus,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeActivationDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.speculative_activations_inner(
            execution,
            mechanisms,
            session_identity,
            active_overlay,
            Some(layouts),
            partition,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_activations_inner(
        &self,
        execution: &crate::speculative_execution::SpeculativeActivationExecution,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
        session_identity: &str,
        active_overlay: Option<&str>,
        layouts: Option<&crate::component_partition::ComponentPartitionLayouts>,
        mut partition: impl FnMut(
            &oi_kit_inference_core::ObservationPoint,
        ) -> oi_kit_inference_core::ObservationSupportStatus,
    ) -> Result<
        oi_kit_inference_core::speculative::SpeculativeActivationDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        use oi_kit_inference_core::{
            capture::CaptureError, speculative::*, ObservationRequirement,
        };
        if self.observation_context.partitioned && layouts.is_none() {
            return Err(CaptureError::Unsupported(
                "partition capture requires invocation-aware producer admission".into(),
            ));
        }
        if let Some(layouts) = layouts {
            if self
                .partition_selection
                .as_ref()
                .and_then(|selected| selected.parallel_topology())
                .map(|rank| rank.topology())
                != Some(layouts.topology())
            {
                return Err(CaptureError::Invalid(
                    "speculative layouts differ from retained execution topology".into(),
                ));
            }
        }
        let (descriptor, intervention_points) = if execution.is_shared_backbone() {
            (&self.descriptor, &self.intervention_points)
        } else {
            let prediction = self.prediction.as_ref().ok_or_else(|| {
                CaptureError::Unsupported(
                    "prepared sources have no selected prediction catalog".into(),
                )
            })?;
            (
                prediction
                    .descriptor
                    .as_ref()
                    .map_err(|reason| CaptureError::Invalid(reason.clone()))?,
                &prediction.intervention_points,
            )
        };
        let mut captures = self.capture()?;
        captures.catalog = descriptor.observations.clone();
        let mut bindings = std::collections::BTreeMap::new();
        for point in &mut captures.catalog.points {
            let scope = crate::speculative_execution::speculative_capture_scope(
                descriptor,
                &point.node_id,
            )?;
            execution.validate_scope(scope)?;
            if scope != SpeculativeCaptureScope::Target {
                point
                    .requirements
                    .retain(|r| *r != ObservationRequirement::PredictionExecution);
            }
            bindings.insert(point.node_id.clone(), scope);
        }
        let mut context = self.observation_context;
        context.prediction_inspection = true;
        captures.support = oi_kit_inference_runtime::inspection::observation_support_with_partition(
            &captures.catalog,
            context,
            |point| {
                use oi_kit_inference_core::ObservationSupportStatus as Status;
                let Some(layouts) = layouts else {
                    return Status::Unverified("partition layout is absent".into());
                };
                let hooks = match bindings.get(&point.node_id) {
                    Some(SpeculativeCaptureScope::Target) => layouts.capture_hook_support(
                        &point.path,
                        self.partition_hooks.unwrap_or_default(),
                    ),
                    Some(
                        SpeculativeCaptureScope::Prediction { .. }
                        | SpeculativeCaptureScope::PredictionContext
                        | SpeculativeCaptureScope::FusedProposal,
                    ) if layouts.observation_site(&point.path).is_some() => Status::Supported,
                    _ => Status::Unverified(
                        "selected prediction has no producer declaration for this point".into(),
                    ),
                };
                match hooks {
                    Status::Supported => partition(point),
                    status => status,
                }
            },
        );
        captures.support.capture = self.support.capture.clone();
        // Keep the semantic declaration; only this report discharges its
        // prediction requirement for the scoped execution.
        captures.catalog = descriptor.observations.clone();
        let mut interventions = oi_kit_inference_runtime::inspection::intervention_support(
            intervention_points.clone(),
            &captures,
            mechanisms,
        );
        for point in &interventions.points {
            let scope = crate::speculative_execution::speculative_capture_scope(
                descriptor,
                &point.node_id,
            )?;
            bindings.insert(point.node_id.clone(), scope);
        }
        interventions.session_identity = Some(session_identity.to_owned());
        Ok(SpeculativeActivationDiscovery {
            schema_version: SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
            execution_identity: serde_json::to_string(&(self.execution_identity(), active_overlay))
                .map_err(|error| CaptureError::Invalid(error.to_string()))?,
            captures,
            interventions,
            bindings: bindings
                .into_iter()
                .map(|(node_id, scope)| SpeculativeCaptureBinding { node_id, scope })
                .collect(),
        })
    }

    /// Whether exact content identity has been requested for this source graph.
    pub fn identity_is_resolved(&self) -> bool {
        self.identity.is_resolved()
    }
}

impl PreparedModelSources {
    /// Retains architecture-owned mutable hooks with actual selected-session facts.
    pub fn intervention_discovery(
        &self,
        capture: &oi_kit_inference_core::capture::CaptureDiscovery,
        mechanisms: &oi_kit_inference_core::intervention::InterventionMechanisms,
    ) -> oi_kit_inference_core::intervention::InterventionDiscovery {
        oi_kit_inference_runtime::inspection::intervention_support(
            self.architecture().intervention_points(),
            capture,
            mechanisms,
        )
    }

    /// Authoritative total selection inseparably paired with these exact sources.
    pub const fn selected(&self) -> &SelectedPreparation {
        &self.0.selected
    }

    /// Projects catalog semantics from the retained architecture and combines them
    /// with side-effect-free backend capture facts for this exact selection.
    pub fn prepare_discovery(
        &self,
        mechanisms: oi_kit_inference_core::ObservationMechanisms,
        capture: oi_kit_inference_core::capture::CaptureCapabilities,
    ) -> PreparedModelDiscovery {
        let descriptor = self.architecture().architecture_descriptor();
        let observation_context =
            oi_kit_inference_runtime::inspection::ObservationExecutionContext {
                activation_inspection: self
                    .selected()
                    .session_capabilities()
                    .activation_inspection(),
                prediction_inspection: false,
                partitioned: self.selected().execution().parallel_topology().is_some(),
                selected: true,
                mechanisms,
            };
        let mut support = oi_kit_inference_runtime::inspection::observation_support(
            &descriptor.observations,
            observation_context,
        );
        support.capture = capture;
        PreparedModelDiscovery {
            resource_selection: self.selected().text_realization().clone(),
            generation_memory: crate::memory_estimation::selected_generation_memory_geometry(
                self.architecture(),
                self.selected().execution(),
            )
            .map_err(|error| error.to_string()),
            identity: self.graph().source_identity().clone(),
            execution_identity: self.execution_identity().to_owned(),
            descriptor,
            partition_selection: self
                .selected()
                .execution()
                .parallel_topology()
                .filter(|_| self.0.vl_rank.is_none())
                .map(|_| self.selected().execution().clone()),
            target_static: crate::external_assistant::TargetStaticDescription::from_plan(
                self.architecture(),
            ),
            partition_parameters: None,
            partition_parameter_index: None,
            partition_hooks: None,
            support,
            observation_context,
            intervention_points: self.architecture().intervention_points(),
            prediction: self.selected().prediction_realization().map(|_| {
                let complete = self
                    .selected()
                    .retained_architecture()
                    .unwrap_or_else(|| self.0.inspection.architecture_plan());
                PreparedPredictionDiscovery {
                    resources: self
                        .selected()
                        .embedded_prediction_topology()
                        .map_err(|error| error.to_string())
                        .and_then(|topology| {
                            topology
                                .ok_or_else(|| "selected prediction topology is missing".to_owned())
                        }),
                    placement: Arc::clone(&self.graph().prediction_placement),
                    descriptor: match self.selected().qwen4_construction() {
                        Some(construction) => construction
                            .prediction_discovery()
                            .map_err(|error| error.to_string())
                            .and_then(|declaration| {
                                declaration.ok_or_else(|| {
                                    "selected prediction declaration is absent".to_owned()
                                })
                            })
                            .and_then(|(prediction, _)| {
                                crate::qwen4_exp::prepared::join_prediction_descriptor(
                                    self.architecture().architecture_descriptor(),
                                    prediction,
                                )
                            }),
                        None => Ok(complete.architecture_descriptor()),
                    },
                    intervention_points: complete.intervention_points(),
                }
            }),
        }
    }

    /// Resolves exact model identity for explicitly requested capture discovery.
    pub fn capture_discovery(
        &self,
        mechanisms: oi_kit_inference_core::ObservationMechanisms,
        capture: oi_kit_inference_core::capture::CaptureCapabilities,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureDiscovery,
        oi_kit_inference_core::capture::CaptureError,
    > {
        self.prepare_discovery(mechanisms, capture).capture()
    }

    /// Consumes the authoritative pairing immediately before typed execution dispatch.
    pub(crate) fn into_parts(
        self,
    ) -> (
        SelectedPreparation,
        oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
        PreparedModelSourceGraph,
        Option<crate::lfm3::vision::PreparedVlRankGraph>,
    ) {
        (
            self.0.selected,
            self.0.inspection,
            self.0.graph,
            self.0.vl_rank,
        )
    }

    /// Exact prepared source graph paired with the selection.
    pub const fn graph(&self) -> &PreparedModelSourceGraph {
        &self.0.graph
    }

    /// Computes and retains the exact source identity when explicitly requested.
    pub fn source_identity(&self) -> Result<ArtifactIdentity, Arc<ArtifactError>> {
        self.graph().source_identity().resolve()
    }

    /// Architecture identity retained by the selected neutral execution requirements.
    pub fn execution_identity(&self) -> &str {
        self.graph().execution_identity()
    }

    /// Admitted physical container format.
    pub const fn format(&self) -> ArtifactFormat {
        self.graph().format()
    }

    /// Target architecture paired with these exact source roles.
    pub const fn architecture(&self) -> &ArtifactArchitecturePlan {
        self.graph().architecture()
    }

    /// Selected embedded prediction extension, when requested and admitted.
    pub const fn prediction_extension(&self) -> Option<&PredictionExtensionPlan> {
        self.graph().prediction_extension()
    }

    /// Primary artifact source, excluding separately stored companions.
    pub fn primary(&self) -> &SharedCheckpointSource {
        self.graph().primary()
    }

    /// Separately stored source for one architecture-declared semantic role.
    pub fn companion(&self, role: &ArtifactCompanionRole) -> Option<&SharedCheckpointSource> {
        self.graph().companion(role)
    }

    /// Separately stored companions in deterministic semantic-role order.
    pub fn companions(
        &self,
    ) -> impl Iterator<Item = (&ArtifactCompanionRole, &SharedCheckpointSource)> {
        self.graph().companions()
    }

    /// Complete selected source graph used while materializing auxiliary roles.
    pub fn complete(&self) -> &SharedCheckpointSource {
        self.graph().complete()
    }

    /// Explicit ordinary-target projection, which cannot expose extension-only keys.
    pub fn target(&self) -> &SharedCheckpointSource {
        self.graph().target()
    }

    /// Explicit extension-only projection, when embedded prediction was selected.
    pub fn extension(&self) -> Option<&SharedCheckpointSource> {
        self.graph().extension()
    }

    /// Exact tower/projector view for the selected modality, sharing its already
    /// opened physical artifacts with every other role.
    pub fn media_source(
        &self,
        modality: oi_kit_inference_core::InputModality,
    ) -> Option<&SharedCheckpointSource> {
        self.graph().media_source(modality)
    }

    /// Exact resolved contracts used to build and project this source graph.
    pub const fn resolutions(&self) -> &PreparedSourceResolutions {
        self.graph().resolutions()
    }

    /// Metadata snapshot for every key in the complete selected source graph.
    pub const fn source_metadata(&self) -> &BTreeMap<String, TensorMetadata> {
        self.graph().source_metadata()
    }
}

impl PreparedModelSourceGraph {
    /// Moves exact bound construction authority into total typed dispatch.
    pub(crate) fn take_retained_construction(
        &mut self,
    ) -> Option<crate::prepared_execution::RetainedArchitectureConstruction> {
        self.retained_construction.take()
    }

    /// Deferred identity of the complete admitted physical source graph.
    pub const fn source_identity(&self) -> &DeferredArtifactIdentity {
        &self.source_identity
    }

    /// Architecture identity retained by the selected neutral execution requirements.
    pub fn execution_identity(&self) -> &str {
        &self.execution_identity
    }

    /// Admitted physical container format.
    pub const fn format(&self) -> ArtifactFormat {
        self.format
    }

    /// Target architecture paired with these exact source roles.
    pub const fn architecture(&self) -> &ArtifactArchitecturePlan {
        &self.architecture
    }

    /// Selected embedded prediction extension, when requested and admitted.
    pub const fn prediction_extension(&self) -> Option<&PredictionExtensionPlan> {
        self.prediction_extension.as_ref()
    }

    /// Primary artifact source, excluding separately stored companions.
    pub fn primary(&self) -> &SharedCheckpointSource {
        &self.primary
    }

    /// Separately stored source for one architecture-declared semantic role.
    pub fn companion(&self, role: &ArtifactCompanionRole) -> Option<&SharedCheckpointSource> {
        self.companions.get(role)
    }

    /// Separately stored companions in deterministic semantic-role order.
    pub fn companions(
        &self,
    ) -> impl Iterator<Item = (&ArtifactCompanionRole, &SharedCheckpointSource)> {
        self.companions.iter()
    }

    /// Complete selected source graph used while materializing auxiliary roles.
    pub fn complete(&self) -> &SharedCheckpointSource {
        &self.complete
    }

    /// Explicit ordinary-target projection, which cannot expose extension-only keys.
    pub fn target(&self) -> &SharedCheckpointSource {
        &self.target
    }

    /// Explicit extension-only projection, when embedded prediction was selected.
    pub fn extension(&self) -> Option<&SharedCheckpointSource> {
        self.extension.as_ref()
    }

    pub(crate) fn component_sources(
        &self,
    ) -> &BTreeMap<crate::artifact_preparation::ArtifactSourceRole, SharedCheckpointSource> {
        &self.component_sources
    }

    pub(crate) fn execution_target(
        &self,
        requirements: &oi_kit_inference_runtime::ReplicatedTextRequirements,
    ) -> Result<SharedCheckpointSource, oi_kit_inference_runtime::SourceHandoffError> {
        let target_keys: BTreeSet<_> = self.target.source_keys().into_iter().collect();
        let mut remaining = requirements
            .parameters()
            .iter()
            .flat_map(|parameter| parameter.physical_sources())
            .map(|source| source.catalog_key())
            .filter(|key| !target_keys.contains(*key))
            .collect::<BTreeSet<_>>();
        if remaining.is_empty() {
            return Ok(self.target.clone());
        }
        let mut views = vec![self.target.clone()];
        for (role, source) in &self.component_sources {
            let keys = source
                .source_keys()
                .into_iter()
                .filter(|key| remaining.contains(key.as_str()))
                .collect::<BTreeSet<_>>();
            if keys.is_empty() {
                continue;
            }
            for key in &keys {
                remaining.remove(key.as_str());
            }
            views.push(Arc::new(RestrictedCheckpointSource::including(
                source.clone(),
                format!("{role:?} selected projections"),
                keys,
            )?));
        }
        if let Some(key) = remaining.first() {
            return Err(StoreError::UnknownTensor {
                key: (*key).to_owned(),
            }
            .into());
        }
        oi_kit_inference_runtime::restrict_checkpoint_handoff(
            requirements,
            Arc::new(CompositeCheckpointSource::new(views)?),
            oi_kit_inference_runtime::SourceHandoffScope::Primary,
        )
    }

    /// Independently projected vision or audio parameters. A missing view does
    /// not prevent text execution and cannot authorize opening another artifact.
    pub fn media_source(
        &self,
        modality: oi_kit_inference_core::InputModality,
    ) -> Option<&SharedCheckpointSource> {
        use crate::artifact_preparation::ArtifactSourceRole;
        let role = match modality {
            oi_kit_inference_core::InputModality::Image
            | oi_kit_inference_core::InputModality::Video => ArtifactSourceRole::Vision,
            oi_kit_inference_core::InputModality::Audio => ArtifactSourceRole::Audio,
            _ => return None,
        };
        self.component_sources.get(&role)
    }

    /// Exact resolved contracts used to build and project this source graph.
    pub const fn resolutions(&self) -> &PreparedSourceResolutions {
        &self.resolutions
    }

    /// Metadata snapshot for every key in the complete selected source graph.
    pub const fn source_metadata(&self) -> &BTreeMap<String, TensorMetadata> {
        &self.source_metadata
    }
}

/// Failure while converting one selected portable artifact into exact neutral sources.
#[derive(Debug, thiserror::Error)]
pub enum PreparedModelSourcesError {
    /// The artifact and its architecture-owned admission proof disagree.
    #[error("invalid prepared source selection: {0}")]
    InvalidSelection(String),
    /// Architecture projection or artifact identity validation failed.
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    /// An exact checkpoint source or logical view could not be constructed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl oi_kit_inference_core::ModelSourcePreparation<ArtifactArchitecturePlan>
    for SelectedPreparation
{
    type Prepared = PreparedModelSources;
    type Error = PreparedModelSourcesError;

    fn admission(&self) -> oi_kit_inference_core::PreparationAdmission {
        self.admission()
    }

    fn prepare(
        self,
        plan: ModelPreparationPlan<ArtifactArchitecturePlan>,
    ) -> Result<Self::Prepared, Self::Error> {
        prepare_model_sources(plan, self)
    }
}

/// Consumes one admitted artifact into the only architecture-aware prepared source graph.
///
/// This operation performs the SafeTensors/GGUF choice once, constructs every
/// admitted physical source once, and publishes no backend-native resource.
/// Tensor payload conversion remains lazy behind checkpoint leases.
pub fn prepare_model_sources(
    plan: ModelPreparationPlan<ArtifactArchitecturePlan>,
    selected: SelectedPreparation,
) -> Result<PreparedModelSources, PreparedModelSourcesError> {
    if !selected
        .admission_token()
        .same_admission(&plan.inspection().admission_token())
    {
        return Err(PreparedModelSourcesError::InvalidSelection(
            "selected preparation originated from a different artifact inspection".into(),
        ));
    }
    if plan.admitted_session_capabilities() != selected.session_capabilities() {
        return Err(PreparedModelSourcesError::InvalidSelection(
            "selected session facilities differ from the admitted preparation plan".into(),
        ));
    }
    let selected_admission = selected.admission();
    if plan.policy() != selected_admission.request().policy()
        || plan.route() != selected_admission.route()
    {
        return Err(PreparedModelSourcesError::InvalidSelection(
            "selected preparation policy or route differs from the admitted preparation plan"
                .into(),
        ));
    }
    let max_cached_sources = selected.text_realization().max_cached_shards();
    let media_projector = if selected.allows_media_projector() {
        MediaProjectorSourcePolicy::Allowed
    } else {
        MediaProjectorSourcePolicy::Forbidden
    };
    let selected_prediction_extension = selected.prediction_extension().cloned();
    let execution_identity = selected
        .text_realization()
        .requirements()
        .architecture_identity()
        .to_owned();
    let inspection = plan.inspection().clone();
    let complete_architecture = selected
        .retained_architecture()
        .unwrap_or(inspection.architecture_plan())
        .clone();
    let projection = complete_architecture.prediction_target_projection()?;
    let (architecture, admitted_extension) = projection.map_or_else(
        || (complete_architecture.clone(), None),
        |(target, extension)| (target, Some(extension)),
    );
    let prediction_extension = match (admitted_extension, selected_prediction_extension) {
        (Some(admitted), Some(selected)) if admitted.same_admission(&selected) => Some(selected),
        (Some(_), Some(_)) => {
            return Err(PreparedModelSourcesError::InvalidSelection(
                "selected prediction extension differs from artifact admission".into(),
            ))
        }
        (None, Some(_)) => {
            return Err(PreparedModelSourcesError::InvalidSelection(
                "selected prediction extension has no artifact admission".into(),
            ))
        }
        (_, None) => None,
    };
    // Keep the source graph's construction requirements identical to cold
    // selection when the request disables the artifact's additive predictor.
    let architecture = if prediction_extension.is_some() {
        architecture
    } else {
        architecture.without_prediction_extension()
    };
    let execution_inspection = plan
        .inspection()
        .clone()
        .map_architecture_plan(|_| architecture.clone());
    let expected_execution_identity = if let Some(retained) = selected.qwen4_construction() {
        retained
            .selected()
            .text()
            .requirements()
            .architecture_identity()
            .to_owned()
    } else if let Some(identity) = architecture.lfm3_vl_execution_identity() {
        identity
    } else {
        match crate::replicated_text::replicated_text_execution_class(&execution_inspection)
            .map_err(|error| PreparedModelSourcesError::InvalidSelection(error.to_string()))?
        {
            crate::replicated_text::ReplicatedTextExecutionClass::Replicated(requirements) => {
                requirements.architecture_identity().to_owned()
            }
            crate::replicated_text::ReplicatedTextExecutionClass::Routed(requirements) => {
                requirements.text().architecture_identity().to_owned()
            }
            crate::replicated_text::ReplicatedTextExecutionClass::Composite(requirements) => {
                requirements.execution().architecture_identity().to_owned()
            }
        }
    };
    if execution_identity != expected_execution_identity {
        return Err(PreparedModelSourcesError::InvalidSelection(format!(
            "selected execution identity {execution_identity:?} does not match inspected artifact identity {expected_execution_identity:?}"
        )));
    }
    let source_identity = source_graph_identity(
        &execution_inspection,
        &execution_identity,
        selected
            .qwen4_construction()
            .and_then(|construction| construction.prediction_source()),
    )?;

    let mut graph = if let Some(retained) = selected.qwen4_construction() {
        if prediction_extension.is_some() {
            return Err(PreparedModelSourcesError::InvalidSelection(
                "target-only retained construction cannot consume prediction source roles".into(),
            ));
        }
        prepare_retained_qwen4_sources(
            source_identity,
            execution_identity,
            architecture,
            plan.into_artifact(),
            retained.clone(),
            max_cached_sources,
            selected.prepared_checkpoint_cache.as_ref(),
        )
    } else {
        prepare_ordinary_sources(
            source_identity,
            execution_identity,
            architecture,
            prediction_extension,
            &execution_inspection,
            max_cached_sources,
            media_projector,
            selected.prepared_checkpoint_cache.as_ref(),
        )
    }?;
    let mut vl_rank = None;
    if graph.architecture().model_kind() == crate::ModelKind::Lfm3Vl {
        let processor = selected.execution().processor().ok_or_else(|| {
            PreparedModelSourcesError::InvalidSelection(
                "VL selection omitted processor authority".into(),
            )
        })?;
        let realization = oi_kit_inference_runtime::SelectedCompositeRealization::from_parts(
            selected.text_realization().clone(),
            processor.clone(),
        );
        let prepared = crate::lfm3::vision::PreparedVlGraph::from_source_graph(&graph, realization)
            .map_err(|error| PreparedModelSourcesError::InvalidSelection(error.to_string()))?;
        if let Some(placement) = &selected.execution().vl_rank {
            vl_rank = Some(
                prepared
                    .bind_rank_with_load_budget(placement.clone())
                    .map_err(|error| {
                        PreparedModelSourcesError::InvalidSelection(error.to_string())
                    })?,
            );
        } else {
            graph.retained_construction = Some(
                crate::prepared_execution::RetainedArchitectureConstruction::Lfm3Vl(Box::new(
                    prepared,
                )),
            );
        }
    }
    Ok(PreparedModelSources(Box::new(PreparedModelSourcesInner {
        vl_rank,
        selected,
        inspection: execution_inspection,
        graph,
    })))
}

fn retained_source_declarations(
    artifact: &ModelArtifact,
    selected: &crate::selected_execution::SelectedQwen4Construction,
) -> Result<crate::artifact_preparation::ArtifactSourceDeclarations, PreparedModelSourcesError> {
    use crate::artifact_preparation::{
        ArtifactSourceRole, PhysicalArtifactId, PhysicalArtifactPreparation,
    };
    let invalid = |s: &str| PreparedModelSourcesError::InvalidSelection(s.into());
    let conditional = selected.conditional_header_plan();
    let target = conditional
        .map(|p| p.target_artifact())
        .or_else(|| selected.target_artifact())
        .ok_or_else(|| invalid("retained target artifact is absent"))?;
    let mut declarations = target.normalized().sources().clone();
    let primary = declarations
        .artifacts
        .get(&PhysicalArtifactId::Primary)
        .ok_or_else(|| invalid("retained physical source is absent"))?;
    match (artifact, primary) {
        (ModelArtifact::SafeTensors { .. }, PhysicalArtifactPreparation::Safetensors { .. }) => {}
        (ModelArtifact::Gguf { validated, .. }, PhysicalArtifactPreparation::Gguf { .. })
            if validated.companions().count() == usize::from(conditional.is_some()) => {}
        _ => {
            return Err(invalid(
                "retained artifact container or companion roles differ from admission",
            ))
        }
    }
    // Embedded prediction shares primary ownership. The complete role remains
    // available to typed construction; its final projection uses selected keys.
    declarations.roles.remove(&ArtifactSourceRole::Prediction);
    if conditional.is_none() {
        declarations.roles.remove(&ArtifactSourceRole::Vision);
    }
    if let Some(prediction) = selected.prediction_source() {
        let id = PhysicalArtifactId::Companion(ArtifactCompanionRole::Named("prediction".into()));
        let artifact = prediction.artifact_declaration()?;
        declarations.roles.insert(
            ArtifactSourceRole::Prediction,
            BTreeMap::from([(id.clone(), artifact.resolution().source_keys().clone())]),
        );
        declarations.artifacts.insert(id, artifact);
    }
    Ok(declarations)
}

fn prepare_retained_qwen4_sources(
    source_identity: DeferredArtifactIdentity,
    execution_identity: String,
    architecture: ArtifactArchitecturePlan,
    artifact: ModelArtifact,
    selected: crate::selected_execution::SelectedQwen4Construction,
    max_cached_sources: usize,
    prepared_cache: Option<
        &oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy,
    >,
) -> Result<PreparedModelSourceGraph, PreparedModelSourcesError> {
    let invalid = |message: &str| PreparedModelSourcesError::InvalidSelection(message.into());
    let declarations = retained_source_declarations(&artifact, &selected)?;
    let mut bound = declarations.bind(max_cached_sources, prepared_cache)?;
    use crate::artifact_preparation::{ArtifactSourceRole, PhysicalArtifactId};
    let primary = bound
        .physical
        .remove(&PhysicalArtifactId::Primary)
        .expect("primary declaration");
    let resolution = declarations.artifacts()[&PhysicalArtifactId::Primary]
        .resolution()
        .clone();
    let format = match artifact {
        ModelArtifact::SafeTensors { .. } => ArtifactFormat::SafeTensors,
        ModelArtifact::Gguf { .. } => ArtifactFormat::Gguf,
        _ => unreachable!("validated artifact"),
    };
    let vision = bound.roles.remove(&ArtifactSourceRole::Vision);
    let mut media = BTreeMap::new();
    if let Some(source) = &vision {
        media.insert(ArtifactSourceRole::Vision, source.clone());
    }
    if let Some(source) = bound.roles.remove(&ArtifactSourceRole::Audio) {
        media.insert(ArtifactSourceRole::Audio, source);
    }
    let mut companions = bound
        .physical
        .iter()
        .filter_map(|(id, source)| match id {
            PhysicalArtifactId::Companion(role)
                if *role == ArtifactCompanionRole::MediaProjector =>
            {
                Some((role.clone(), source.clone()))
            }
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let mut companion_resolutions = declarations
        .artifacts()
        .iter()
        .filter_map(|(id, artifact)| match id {
            PhysicalArtifactId::Companion(role)
                if *role == ArtifactCompanionRole::MediaProjector =>
            {
                Some((role.clone(), artifact.resolution().clone()))
            }
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let target_complete: SharedCheckpointSource = if companions.is_empty() {
        primary.clone()
    } else {
        Arc::new(CompositeCheckpointSource::new(
            std::iter::once(primary.clone()).chain(companions.values().cloned()),
        )?)
    };
    let prediction = bound
        .roles
        .remove(&ArtifactSourceRole::Prediction)
        .map(|source| {
            let role =
                PhysicalArtifactId::Companion(ArtifactCompanionRole::Named("prediction".into()));
            (source, declarations.artifacts()[&role].resolution().clone())
        });
    use crate::prepared_execution::RetainedArchitectureConstruction;
    use crate::selected_execution::SelectedQwen4Construction;
    let prediction_keys = selected
        .prediction_discovery()
        .map_err(|error| invalid(&error.to_string()))?
        .map(|_| {
            selected
                .selected()
                .text()
                .requirements()
                .auxiliary_parameters()
                .iter()
                .flat_map(|parameter| parameter.sources().iter().cloned())
                .collect::<BTreeSet<_>>()
        });
    let (retained_construction, embedded_prediction_keys) = match selected {
        SelectedQwen4Construction::Conditional { selected, .. } => {
            let bound = selected
                .bind(
                    primary.clone(),
                    vision
                        .clone()
                        .ok_or_else(|| invalid("conditional vision role is missing"))?,
                    prediction.as_ref().map(|(source, _)| source.clone()),
                )
                .map_err(|error| invalid(&error.to_string()))?;
            let keys = bound.prediction_state().map(|_| {
                bound
                    .realization()
                    .text()
                    .requirements()
                    .auxiliary_parameters()
                    .iter()
                    .flat_map(|parameter| parameter.sources().iter().cloned())
                    .collect::<BTreeSet<_>>()
            });
            (
                RetainedArchitectureConstruction::Qwen4Conditional(Box::new(bound)),
                keys,
            )
        }
        SelectedQwen4Construction::ConditionalPartitioned { selected, .. } => {
            let bound = selected
                .bind(
                    primary.clone(),
                    vision
                        .clone()
                        .ok_or_else(|| invalid("conditional vision role is missing"))?,
                    prediction.as_ref().map(|(source, _)| source.clone()),
                )
                .map_err(|error| invalid(&error.to_string()))?;
            (
                RetainedArchitectureConstruction::Qwen4ConditionalPartition(Box::new(bound)),
                prediction_keys,
            )
        }
        SelectedQwen4Construction::Target { selected, .. } => (
            RetainedArchitectureConstruction::Qwen4Exp(Box::new(
                selected
                    .bind(
                        primary.clone(),
                        prediction.as_ref().map(|(source, _)| source.clone()),
                    )
                    .map_err(|e| invalid(&e.to_string()))?,
            )),
            prediction_keys,
        ),
        SelectedQwen4Construction::Partitioned { selected, .. } => (
            RetainedArchitectureConstruction::Qwen4Partition(Box::new(
                selected
                    .bind(
                        primary.clone(),
                        prediction.as_ref().map(|(source, _)| source.clone()),
                    )
                    .map_err(|e| invalid(&e.to_string()))?,
            )),
            prediction_keys,
        ),
    };
    let complete: SharedCheckpointSource = match &prediction {
        Some((source, _)) => Arc::new(CompositeCheckpointSource::new([
            target_complete.clone(),
            source.clone(),
        ])?),
        None => target_complete.clone(),
    };
    let (target, extension, target_resolution) = if let Some((source, _)) = &prediction {
        (target_complete, Some(source.clone()), resolution.clone())
    } else if let Some(extension_keys) = embedded_prediction_keys {
        let target_keys: BTreeSet<_> = resolution
            .source_keys()
            .difference(&extension_keys)
            .cloned()
            .collect();
        let target_resolution = resolution
            .project_claimed_sources(format!("{execution_identity}/target"), target_keys.clone())
            .map_err(PreparedModelSourcesError::InvalidSelection)?;
        let (target, extension) =
            projected_prediction_views(&complete, target_keys, extension_keys)?;
        (target, extension, target_resolution)
    } else {
        (target_complete, None, resolution.clone())
    };
    let target_companions = companion_resolutions.clone();
    if let Some((source, resolution)) = prediction {
        let role = ArtifactCompanionRole::Named("prediction".into());
        companions.insert(role.clone(), source);
        companion_resolutions.insert(role, resolution);
    }
    let source_metadata = metadata_snapshot(complete.as_ref())?;
    Ok(PreparedModelSourceGraph {
        source_identity,
        execution_identity,
        format,
        architecture,
        prediction_extension: None,
        prediction_placement: Arc::default(),
        primary,
        companions,
        target,
        complete,
        extension,
        component_sources: media,
        resolutions: PreparedSourceResolutions {
            primary: resolution.clone(),
            target: target_resolution,
            companions: companion_resolutions.clone(),
            target_companions,
        },
        source_metadata,
        retained_construction: Some(retained_construction),
    })
}

fn source_graph_identity(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
    execution_identity: &str,
    prediction: Option<&prediction::InspectedPredictionSource>,
) -> Result<DeferredArtifactIdentity, ArtifactError> {
    let mut files = Vec::new();
    match inspection.format() {
        ArtifactFormat::SafeTensors => {
            let shards = inspection.safetensors_shards().ok_or_else(|| {
                ArtifactError::InvalidArtifact(
                    "SafeTensors inspection omitted admitted shards".into(),
                )
            })?;
            files.extend(
                shards
                    .logical_payload_paths()
                    .iter()
                    .map(|(role, path)| ArtifactFile::new(role, path)),
            );
        }
        ArtifactFormat::Gguf => {
            let validated = inspection.validated_gguf().ok_or_else(|| {
                ArtifactError::InvalidArtifact("GGUF inspection omitted its admission proof".into())
            })?;
            files.extend(validated.checkpoint().shards().iter().map(|shard| {
                ArtifactFile::new(
                    format!("primary/split/{:05}", shard.split_no()),
                    shard.path(),
                )
            }));
            for (role, companion) in validated.companions() {
                let role = match role {
                    ArtifactCompanionRole::MediaProjector => "media-projector".to_owned(),
                    ArtifactCompanionRole::Named(name) => format!("named/{name}"),
                    _ => {
                        return Err(ArtifactError::InvalidArtifact(
                            "unsupported GGUF companion role in source identity".into(),
                        ))
                    }
                };
                files.extend(companion.checkpoint().shards().iter().map(|shard| {
                    ArtifactFile::new(
                        format!("companion/{role}/split/{:05}", shard.split_no()),
                        shard.path(),
                    )
                }));
            }
        }
        _ => {
            return Err(ArtifactError::InvalidArtifact(
                "unsupported artifact format in prepared source identity".into(),
            ))
        }
    }
    if let Some(prediction) = prediction {
        files.extend(prediction.files());
    }
    if let Some(adapter) = inspection.architecture_plan().draft_adapter() {
        adapter
            .verify_configuration()
            .map_err(ArtifactError::InvalidArtifact)?;
        files.extend(adapter.files());
    }
    for source in inspection.architecture_plan().media_companions() {
        source
            .verify_unchanged()
            .map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?;
        files.extend(source.files().iter().cloned());
    }
    let identity = DeferredArtifactIdentity::filesystem(execution_identity, files)?;
    if let Some(adapter) = inspection.architecture_plan().draft_adapter() {
        adapter
            .verify_configuration()
            .map_err(ArtifactError::InvalidArtifact)?;
    }
    for source in inspection.architecture_plan().media_companions() {
        source
            .verify_unchanged()
            .map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?;
    }
    Ok(identity)
}

fn prepare_ordinary_sources(
    source_identity: DeferredArtifactIdentity,
    execution_identity: String,
    architecture: ArtifactArchitecturePlan,
    prediction_extension: Option<PredictionExtensionPlan>,
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
    cache: usize,
    media: MediaProjectorSourcePolicy,
    prepared_cache: Option<
        &oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy,
    >,
) -> Result<PreparedModelSourceGraph, PreparedModelSourcesError> {
    use crate::artifact_preparation::{ArtifactSourceRole, PhysicalArtifactId};
    let declarations = crate::artifact_preparation::source_declarations(inspection)
        .map_err(|e| PreparedModelSourcesError::InvalidSelection(e.to_string()))?;
    if media == MediaProjectorSourcePolicy::Forbidden
        && declarations
            .artifacts()
            .contains_key(&PhysicalArtifactId::Companion(
                ArtifactCompanionRole::MediaProjector,
            ))
    {
        return Err(PreparedModelSourcesError::InvalidSelection(
            "selected execution cannot consume the admitted GGUF media projector".into(),
        ));
    }
    for source in architecture.media_companions() {
        source
            .verify_unchanged()
            .map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?;
    }
    let mut bound = declarations.bind(cache, prepared_cache)?;
    if let Some(adapter) = architecture.draft_adapter() {
        adapter
            .verify_configuration()
            .map_err(ArtifactError::InvalidArtifact)?;
    }
    for source in architecture.media_companions() {
        source
            .verify_unchanged()
            .map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?;
    }
    let primary = bound
        .physical
        .remove(&PhysicalArtifactId::Primary)
        .expect("primary declaration");
    let companions = bound
        .physical
        .into_iter()
        .filter_map(|(id, source)| match id {
            PhysicalArtifactId::Companion(role) => Some((role, source)),
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    let target = bound
        .roles
        .remove(&ArtifactSourceRole::Target)
        .expect("target declaration");
    let extension = bound.roles.remove(&ArtifactSourceRole::Prediction);
    let complete: SharedCheckpointSource = match &extension {
        None => target.clone(),
        Some(extension) => Arc::new(CompositeCheckpointSource::new([
            target.clone(),
            extension.clone(),
        ])?),
    };
    let component_sources = bound.roles;
    let primary_resolution = declarations.artifacts()[&PhysicalArtifactId::Primary]
        .resolution()
        .clone();
    let target_resolution = if let Some(plan) = architecture.safetensors_architecture() {
        plan.checkpoint_resolution()
            .expect("admitted target")
            .clone()
    } else {
        primary_resolution.clone()
    };
    let companion_resolutions = declarations
        .artifacts()
        .iter()
        .filter_map(|(id, a)| match id {
            PhysicalArtifactId::Companion(role) => Some((role.clone(), a.resolution().clone())),
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    Ok(PreparedModelSourceGraph {
        prediction_placement: Arc::default(),
        source_identity,
        execution_identity,
        format: inspection.format(),
        architecture,
        prediction_extension,
        source_metadata: metadata_snapshot(complete.as_ref())?,
        primary,
        companions,
        complete,
        target,
        extension,
        component_sources,
        resolutions: PreparedSourceResolutions {
            primary: primary_resolution,
            target: target_resolution,
            target_companions: companion_resolutions.clone(),
            companions: companion_resolutions,
        },
        retained_construction: None,
    })
}

fn projected_prediction_views(
    complete: &SharedCheckpointSource,
    target_keys: BTreeSet<String>,
    extension_keys: BTreeSet<String>,
) -> Result<(SharedCheckpointSource, Option<SharedCheckpointSource>), StoreError> {
    if !target_keys.is_disjoint(&extension_keys) {
        return Err(StoreError::Internal(
            "prediction target and extension source projections overlap".into(),
        ));
    }
    let complete_keys = complete.source_keys().into_iter().collect::<BTreeSet<_>>();
    let projected = target_keys
        .union(&extension_keys)
        .cloned()
        .collect::<BTreeSet<_>>();
    if projected != complete_keys {
        return Err(StoreError::Internal(
            "prediction target and extension projections do not cover the selected source".into(),
        ));
    }
    let target: SharedCheckpointSource = Arc::new(RestrictedCheckpointSource::including(
        Arc::clone(complete),
        "prediction-target",
        target_keys,
    )?);
    let extension: SharedCheckpointSource = Arc::new(RestrictedCheckpointSource::including(
        Arc::clone(complete),
        "prediction-extension",
        extension_keys,
    )?);
    Ok((target, Some(extension)))
}

fn metadata_snapshot(
    source: &dyn CheckpointSource,
) -> Result<BTreeMap<String, TensorMetadata>, StoreError> {
    source
        .source_keys()
        .into_iter()
        .map(|key| source.source_metadata(&key).map(|metadata| (key, metadata)))
        .collect()
}
