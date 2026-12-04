//! Architecture-owned total cold selection from normalized policy and backend facts.

use std::num::NonZeroUsize;

use oi_kit_inference_core::communication::CommunicationCapabilities;
use oi_kit_inference_core::{
    admit_preparation, ArchitecturePreparationCapabilities, ArtifactFormat, ArtifactInspection,
    ParallelRankTopology, ParallelTopology, PreparationAdmissionError, PreparationAdmissionRequest,
    PreparationMechanismCapabilities, SessionCapabilities,
};
use oi_kit_inference_runtime::{
    DraftingLoadRequest, GroupedOperationRequirement, NormalizedLoadRequest,
    NormalizedLoadRequestError, ProcessorSelectionError, ReplicatedTextRequirements,
    ReplicatedTextSelectionError, ReplicatedTextSelectionRequest, SelectedProcessorExecution,
    SelectedReplicatedTextRealization, SpeculativeSelectionError,
};

use crate::{
    composite_partitioned::{
        composite_partitioned_production_decision, CompositePartitionedProductionDecision,
    },
    configuration::PredictionExtensionPlan,
    partitioned_execution::{
        dense_decoder_partitioned_production_route, dispatch_partitioned_admission_with_ingress,
        routed_partitioned_production_supported, select_composite_partitioned_admission,
        select_direct_partitioned_admission, select_routed_partitioned_admission,
        CompositePartitionedAdmission, DenseDecoderPartitionedProductionRoute,
        DirectPartitionedAdmission, PartitionedAdmissionDispatcher, PartitionedAdmissionError,
        PartitionedAdmissionSelectionError, PartitionedSelectionRequest,
        RoutedPartitionedAdmission,
    },
    prediction_extension::{
        embedded_prediction_capacity, embedded_speculative_contract,
        prediction_extension_capability, validate_partitioned_prediction_extension,
        EmbeddedSpeculativeContractRequest,
    },
    preparation::{
        prepared_gguf_capabilities, prepared_safetensors_capabilities, ArchitectureCapabilities,
        PreparationCapabilityError,
    },
    processor_plan::{ArtifactArchitecturePlan, GgufSpecialTokenKind},
    replicated_text::{
        composite_processor_execution_requirements, dispatch_replicated_text_execution_class,
        select_composite_text_realization_with_processor, CompositeTextRequirements,
        CompositeTextSelectionError, ReplicatedTextDispatchError,
        ReplicatedTextExecutionClassDispatcher, ReplicatedTextRequirementsError,
        SelectedCompositeTextRealization,
    },
    select_routed_text_realization, RoutedTextRequirements, RoutedTextSelectionError,
    SelectedExecution, SelectedPreparation, SelectedRoutedTextRealization,
};

pub use oi_kit_inference_runtime::PreparationMechanismProvider;

/// Projects preparation facts into the shared metadata-only row selector.
/// The borrowed provider can record every query for cached-selection agreement.
pub struct PreparationRowLookupMechanisms<'a, P: ?Sized> {
    provider: &'a P,
}

impl<'a, P: PreparationMechanismProvider + ?Sized> PreparationRowLookupMechanisms<'a, P> {
    /// Borrows the same provider used by ordinary preparation selection.
    pub const fn new(provider: &'a P) -> Self {
        Self { provider }
    }
}

impl<P: PreparationMechanismProvider + ?Sized> oi_kit_inference_runtime::RowLookupMechanismSupport
    for PreparationRowLookupMechanisms<'_, P>
{
    fn storage(&self) -> Option<oi_kit_inference_runtime::AddressableStorageCapabilities> {
        self.provider.row_lookup_storage()
    }

    fn workspace(
        &self,
        descriptor: &oi_kit_inference_runtime::RowLookupDescriptor,
    ) -> Result<
        Option<oi_kit_inference_runtime::RowLookupWorkspace>,
        oi_kit_inference_runtime::RowLookupError,
    > {
        self.provider.row_lookup_workspace(descriptor)
    }

    fn decode_memory(
        &self,
        descriptor: &oi_kit_inference_runtime::RowLookupDescriptor,
    ) -> Result<
        oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract,
        oi_kit_inference_runtime::RowLookupError,
    > {
        self.provider.row_lookup_decode_memory(descriptor)
    }
}

pub(crate) mod qwen4;

/// Structured failure from total cold preparation selection.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum PreparationSelectionError {
    /// Explicit media-source geometry, processor or retained file admission failed.
    #[error("media companion admission failed: {0}")]
    MediaCompanion(#[from] std::sync::Arc<crate::muse::media_companion::MediaCompanionError>),
    /// Separately supplied draft parameters failed ancestry, geometry or file admission.
    #[error("draft adapter admission failed: {0}")]
    DraftAdapter(String),
    /// Request-specific target bounds cannot be lowered from admitted headers.
    #[error(transparent)]
    Qwen4TargetLoad(#[from] std::sync::Arc<crate::qwen4_exp::prepared::TargetLoadError>),
    /// Exact retained target mechanisms are unavailable.
    #[error(transparent)]
    Qwen4TargetSelection(#[from] std::sync::Arc<crate::qwen4_exp::prepared::TargetSelectionError>),
    /// The selected family/container has no ordinary companion binding route.
    #[error("separate prediction-source loading is not implemented for this family/container")]
    PredictionSourceUnsupported,
    /// The separately supplied prediction artifact failed header admission.
    #[error(transparent)]
    PredictionSource(#[from] std::sync::Arc<oi_kit_inference_core::artifact::ArtifactError>),
    /// The normalized request is internally contradictory.
    #[error(transparent)]
    Request(#[from] NormalizedLoadRequestError),
    /// Explicit media intent needs the retained conditional source and cursor route.
    #[error("ordinary loading of explicit media execution requires retained conditional source and prefill cursor wiring, which is not yet implemented")]
    MediaPreparationRequired,
    /// The selected composite cannot currently be projected to a text-only constructor.
    #[error("media-disabled loading requires a text-only projection of this composite execution, which is not yet implemented")]
    MediaDisabledForComposite,
    /// Facade-owned GGUF tokenizer identities have not been resolved yet.
    #[error("GGUF {0:?} media token IDs must be resolved before preparation selection")]
    UnresolvedGgufSpecialTokens(GgufSpecialTokenKind),
    /// The inspected container does not carry its corresponding architecture plan.
    #[error("inspected {format:?} artifact omitted its validated architecture plan")]
    MissingArchitecturePlan {
        /// Inspected artifact format.
        format: ArtifactFormat,
    },
    /// The architecture could not derive exact admission capabilities.
    #[error(transparent)]
    ArchitectureCapabilities(#[from] PreparationCapabilityError),
    /// Portable architecture/backend admission rejected the request.
    #[error(transparent)]
    Admission(#[from] PreparationAdmissionError),
    /// Required grouped operations are absent from the backend facts.
    #[error("backend mechanisms are missing grouped operations {0:?}")]
    MissingGroupedOperations(Vec<GroupedOperationRequirement>),
    /// Architecture-owned target/extension projection failed.
    #[error("prediction target projection failed: {0}")]
    PredictionProjection(#[source] std::sync::Arc<oi_kit_inference_core::artifact::ArtifactError>),
    /// Embedded drafting was requested for an artifact without an extension.
    #[error("embedded drafting requires an admitted prediction extension")]
    MissingPredictionExtension,
    /// Architecture-owned embedded prediction selection failed.
    #[error("embedded prediction selection failed: {0}")]
    Prediction(#[source] std::sync::Arc<oi_kit_inference_core::artifact::ArtifactError>),
    /// Generic speculative mechanism selection rejected embedded prediction.
    #[error(transparent)]
    Speculative(#[from] SpeculativeSelectionError),
    /// Composite processor requirements could not be derived.
    #[error("composite processor requirements are invalid: {0}")]
    ProcessorRequirements(#[source] ReplicatedTextRequirementsError),
    /// Generic media mechanisms cannot satisfy the processor request.
    #[error(transparent)]
    Processor(#[from] ProcessorSelectionError),
    /// A composite execution class did not receive its selected processor proof.
    #[error("composite execution has no selected processor realization")]
    MissingProcessor,
    /// Ordinary replicated-text selection failed.
    #[error(transparent)]
    Replicated(#[from] ReplicatedTextSelectionError),
    /// Ordinary routed-text selection failed.
    #[error(transparent)]
    Routed(#[from] RoutedTextSelectionError),
    /// Ordinary composite-text selection failed.
    #[error(transparent)]
    Composite(#[from] CompositeTextSelectionError),
    /// Architecture execution-class dispatch failed before backend selection.
    #[error("execution-class selection failed: {0}")]
    ExecutionClass(String),
    /// Architecture/topology partition admission failed.
    #[error("partitioned execution admission failed: {0}")]
    PartitionedAdmission(String),
    /// Backend communication mechanisms rejected a selected partition.
    #[error(transparent)]
    PartitionedMechanisms(#[from] PartitionedAdmissionSelectionError),
    /// The selected class has no exact architecture-owned production route.
    #[error("selected {class} execution has no neutral production implementation: {reason}")]
    UnsupportedProductionRoute {
        /// Selected execution class.
        class: &'static str,
        /// Architecture-owned rejection detail.
        reason: String,
    },
}

struct ExecutionClassSelection<'a, P> {
    inspection: &'a ArtifactInspection<ArtifactArchitecturePlan>,
    request: &'a NormalizedLoadRequest,
    admitted_session: SessionCapabilities,
    processor: Option<SelectedProcessorExecution>,
    partitioned_base: bool,
    mechanisms: &'a P,
}

impl<P> ExecutionClassSelection<'_, P> {
    fn text_request(&self) -> ReplicatedTextSelectionRequest {
        self.request
            .validate_model_preparation()
            .expect("execution class selection retains a validated load request")
            .text_selection_request(self.admitted_session, self.partitioned_base)
    }
}

impl<P> ReplicatedTextExecutionClassDispatcher for ExecutionClassSelection<'_, P>
where
    P: PreparationMechanismProvider,
{
    type Replicated = SelectedReplicatedTextRealization;
    type Routed = SelectedRoutedTextRealization;
    type Composite = SelectedCompositeTextRealization;
    type Error = PreparationSelectionError;

    fn replicated(
        self,
        requirements: ReplicatedTextRequirements,
    ) -> Result<Self::Replicated, Self::Error> {
        let request = self.text_request();
        let capabilities = self
            .mechanisms
            .replicated_text_capabilities(&requirements, &request);
        let selected = oi_kit_inference_runtime::select_replicated_text_realization(
            &requirements,
            &request,
            &capabilities,
        )?;
        crate::replicated_text::retain_executable_component(self.inspection, selected)
            .map_err(PreparationSelectionError::ExecutionClass)
    }

    fn routed(self, requirements: RoutedTextRequirements) -> Result<Self::Routed, Self::Error> {
        let text = self.text_request();
        let request =
            crate::RoutedTextSelectionRequest::new(text, self.request.weight_residency())?;
        let capabilities = self
            .mechanisms
            .replicated_text_capabilities(requirements.text(), request.text());
        let mut selected = select_routed_text_realization(&requirements, &request, &capabilities)?;
        selected.text =
            crate::replicated_text::retain_executable_component(self.inspection, selected.text)
                .map_err(PreparationSelectionError::ExecutionClass)?;
        Ok(selected)
    }

    fn composite(
        self,
        requirements: CompositeTextRequirements,
    ) -> Result<Self::Composite, Self::Error> {
        if matches!(
            self.request.media_execution(),
            oi_kit_inference_runtime::MediaLoadRequest::Disabled
        ) && self.inspection.architecture_plan().model_kind() != crate::ModelKind::Inkling2Loop
        {
            return Err(PreparationSelectionError::MediaDisabledForComposite);
        }
        let request = self.text_request();
        let processor = self
            .processor
            .ok_or(PreparationSelectionError::MissingProcessor)?;
        let capabilities = self
            .mechanisms
            .replicated_text_capabilities(requirements.execution(), &request);
        select_composite_text_realization_with_processor(
            &requirements,
            &request,
            self.request.weight_residency(),
            &capabilities,
            processor,
        )
        .map_err(Into::into)
    }
}

struct PartitionedSelection<'a, P> {
    inspection: &'a ArtifactInspection<ArtifactArchitecturePlan>,
    base: ExecutionClassSelection<'a, P>,
    communication: CommunicationCapabilities,
}

impl<P> PartitionedAdmissionDispatcher for PartitionedSelection<'_, P>
where
    P: PreparationMechanismProvider,
{
    type Output = SelectedExecution;
    type Error = PreparationSelectionError;

    fn direct(self, requirements: DirectPartitionedAdmission) -> Result<Self::Output, Self::Error> {
        let selected = self.base.replicated(requirements.execution().clone())?;
        let selected =
            select_direct_partitioned_admission(requirements, selected, &self.communication)?;
        match dense_decoder_partitioned_production_route(self.inspection, &selected) {
            DenseDecoderPartitionedProductionRoute::NeutralPartitioned => {
                Ok(SelectedExecution::partitioned_dense(selected))
            }
            DenseDecoderPartitionedProductionRoute::Unsupported(reason) => {
                Err(PreparationSelectionError::UnsupportedProductionRoute {
                    class: "direct partitioned",
                    reason: format!("{reason:?}"),
                })
            }
        }
    }

    fn routed(self, requirements: RoutedPartitionedAdmission) -> Result<Self::Output, Self::Error> {
        let ingress = self.base.processor.clone().filter(|processor| {
            self.inspection.architecture_plan().model_kind() == crate::ModelKind::Inkling2Loop
                && processor
                    .modalities()
                    .contains(&oi_kit_inference_core::InputModality::Image)
        });
        let selected = self.base.routed(requirements.execution().clone())?;
        let selected =
            select_routed_partitioned_admission(requirements, selected, &self.communication)?
                .with_ingress(ingress);
        if !routed_partitioned_production_supported(self.inspection, &selected) {
            return Err(PreparationSelectionError::UnsupportedProductionRoute {
                class: "routed partitioned",
                reason: "architecture has no admitted neutral routed constructor".into(),
            });
        }
        Ok(SelectedExecution::partitioned_routed(selected))
    }

    fn composite(
        self,
        requirements: CompositePartitionedAdmission,
    ) -> Result<Self::Output, Self::Error> {
        let selected = self.base.composite(requirements.execution().clone())?;
        let selected =
            select_composite_partitioned_admission(requirements, selected, &self.communication)?;
        match composite_partitioned_production_decision(&selected) {
            CompositePartitionedProductionDecision::Resident => {
                Ok(SelectedExecution::partitioned_composite(selected))
            }
            CompositePartitionedProductionDecision::Unsupported(reason) => {
                Err(PreparationSelectionError::UnsupportedProductionRoute {
                    class: "composite partitioned",
                    reason: reason.into(),
                })
            }
        }
    }
}

/// Normalized portable admission inputs for direct model loading.
pub struct ArchitectureLoadAdmission<P> {
    request: NormalizedLoadRequest,
    mechanisms: P,
}

impl<P> ArchitectureLoadAdmission<P> {
    /// Combines a normalized request with side-effect-free backend facts.
    pub const fn new(request: NormalizedLoadRequest, mechanisms: P) -> Self {
        Self {
            request,
            mechanisms,
        }
    }
}

impl<P: PreparationMechanismProvider> ArchitectureLoadAdmission<P> {
    /// Admits one exact candidate for the automatic planner without preparing sources.
    pub fn candidate_admission(
        self,
        inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    ) -> oi_kit_inference_core::CandidateAdmission {
        let rejection = project_text_inspection(inspection.clone(), &self.mechanisms)
            .map_err(|error| error.to_string())
            .and_then(|inspection| {
                select_cached_preparation(&inspection, &self.request, &self.mechanisms)
                    .map_err(|error| error.to_string())
            })
            .err();
        oi_kit_inference_core::CandidateAdmission {
            supported: rejection.is_none(),
            rejection,
        }
    }

    /// Derives the bounded window from the exact selected text realization.
    pub fn bounded_residency_requirement(
        self,
        inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    ) -> Result<
        oi_kit_inference_core::BoundedResidencyRequirement,
        oi_kit_inference_core::AutomaticPlanningError,
    > {
        let inspection =
            project_text_inspection(inspection.clone(), &self.mechanisms).map_err(|error| {
                oi_kit_inference_core::AutomaticPlanningError::Backend {
                    operation: "select_checkpoint_representation",
                    message: error.to_string(),
                }
            })?;
        let selected = select_cached_preparation(&inspection, &self.request, &self.mechanisms)
            .map_err(
                |error| oi_kit_inference_core::AutomaticPlanningError::Backend {
                    operation: "select_model_preparation",
                    message: error.to_string(),
                },
            )?;
        let (text, excluded) = selected.selected_bounded_residency();
        oi_kit_inference_runtime::selected_text_bounded_requirement(&text, &excluded).map_err(
            |error| oi_kit_inference_core::AutomaticPlanningError::Backend {
                operation: "selected_text_residency",
                message: error.to_string(),
            },
        )
    }
}

impl<P: PreparationMechanismProvider>
    oi_kit_inference_core::ModelLoadAdmission<ArtifactArchitecturePlan>
    for oi_kit_inference_runtime::ModelLoadFacts<P>
{
    type SourcePreparation = SelectedPreparation;
    type Error = PreparationSelectionError;

    fn project_inspection(
        &self,
        inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    ) -> Result<
        ArtifactInspection<ArtifactArchitecturePlan>,
        oi_kit_inference_core::artifact::ArtifactError,
    > {
        project_text_inspection(inspection, &self.mechanisms)
    }

    fn select(
        self,
        inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    ) -> Result<Self::SourcePreparation, Self::Error> {
        select_preparation(inspection, &self.request, &self.mechanisms)
    }
}

pub(crate) fn project_text_inspection(
    mut inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    mechanisms: &impl PreparationMechanismProvider,
) -> Result<
    ArtifactInspection<ArtifactArchitecturePlan>,
    oi_kit_inference_core::artifact::ArtifactError,
> {
    let Some(gguf) = inspection.validated_gguf() else {
        inspection
            .architecture_plan_mut()
            .select_expert_representation(mechanisms.replicated_text_support());
        return Ok(inspection);
    };
    let names = oi_kit_inference_runtime::select_packed_gguf_tensors(
        mechanisms,
        gguf.checkpoint(),
        gguf.requested_representation().is_none(),
    );
    if names.is_empty() {
        return Ok(inspection);
    }

    let ids = inspection.architecture_plan().gguf_special_token_ids();
    let mut projected =
        inspection.with_encoded_gguf_tensors(names, &crate::configuration::MODEL_CONFIGURATIONS)?;
    if let Some(ids) = ids {
        projected
            .architecture_plan_mut()
            .bind_gguf_special_token_ids(ids)
            .map_err(|error| {
                oi_kit_inference_core::artifact::ArtifactError::InvalidArchitecturePlan(
                    error.to_string(),
                )
            })?;
    }
    Ok(projected)
}

/// Selects complete neutral preparation exactly once before native construction.
pub fn select_preparation<P>(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
) -> Result<SelectedPreparation, PreparationSelectionError>
where
    P: PreparationMechanismProvider,
{
    let mut selected = select_cached_preparation(inspection, request, mechanisms)?;
    if selected.execution().materializes_during_generation() {
        let retained = selected
            .retained_architecture()
            .map(|plan| inspection.clone().map_architecture_plan(|_| plan.clone()));
        selected
            .observe_materialization_workspace(retained.as_ref().unwrap_or(inspection), mechanisms);
    }
    Ok(selected)
}

pub(crate) fn select_cached_preparation<P: PreparationMechanismProvider>(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
) -> Result<SelectedPreparation, PreparationSelectionError> {
    use crate::inspection_validation::{RecordingMechanisms, ValidatedSelection};
    let validation = inspection
        .architecture_plan()
        .validation(inspection.admission_token());
    let mut selections = validation
        .selections
        .lock()
        .expect("preparation validation poisoned");
    if let Some(retained) = selections.iter().find(|retained| {
        retained.request == *request
            && retained
                .mechanisms
                .iter()
                .all(|facts| facts.matches(mechanisms))
    }) {
        return retained.selected.clone();
    }
    let recording = RecordingMechanisms {
        provider: mechanisms,
        observations: Default::default(),
    };
    let selected = select_preparation_once(inspection, request, &recording).map(|mut selected| {
        selected.prepared_checkpoint_cache = request.prepared_checkpoint_cache().cloned();
        selected
    });
    selections.push(ValidatedSelection {
        request: request.clone(),
        mechanisms: recording.observations.into_inner(),
        selected: selected.clone(),
    });
    selected
}

fn select_preparation_once<P>(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
) -> Result<SelectedPreparation, PreparationSelectionError>
where
    P: PreparationMechanismProvider,
{
    let projected = if let Some(checkpoint) = inspection.gguf_checkpoint() {
        inspection
            .architecture_plan()
            .for_recurrent_output_shard(checkpoint, request.parallel_topology())
            .map_err(PreparationSelectionError::PartitionedAdmission)?
            .map(|plan| inspection.clone().map_architecture_plan(|_| plan))
    } else {
        None
    };
    let inspection = projected.as_ref().unwrap_or(inspection);
    if request.draft_adapter().is_some() || !request.media_companions().is_empty() {
        return select_with_companions(inspection, request, mechanisms);
    }
    select_inspected_preparation(inspection, request, mechanisms)
}

fn select_with_companions(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &impl PreparationMechanismProvider,
) -> Result<SelectedPreparation, PreparationSelectionError> {
    let mut plan = inspection.architecture_plan().clone();
    if let Some(source) = request.draft_adapter() {
        plan = plan
            .with_draft_adapter(source)
            .map_err(PreparationSelectionError::DraftAdapter)?;
    }
    if !request.media_companions().is_empty() {
        plan = plan
            .with_media_companions(request.media_companions())
            .map_err(|e| PreparationSelectionError::MediaCompanion(std::sync::Arc::new(e)))?;
    }
    let inspection = inspection.clone().map_architecture_plan(|_| plan);
    select_inspected_preparation(&inspection, request, mechanisms)
}

fn select_inspected_preparation(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &impl PreparationMechanismProvider,
) -> Result<SelectedPreparation, PreparationSelectionError> {
    let validated = request.validate_model_preparation()?;
    let kind = inspection.architecture_plan().model_kind();
    if matches!(
        request.media_execution(),
        oi_kit_inference_runtime::MediaLoadRequest::Required(_)
    ) && !matches!(
        kind,
        crate::ModelKind::Qwen4Exp | crate::ModelKind::Lfm3Vl | crate::ModelKind::Inkling2Loop
    ) {
        return Err(PreparationSelectionError::MediaPreparationRequired);
    }
    if let Some(kind) = inspection
        .architecture_plan()
        .required_gguf_special_tokens()
    {
        return Err(PreparationSelectionError::UnresolvedGgufSpecialTokens(kind));
    }
    let policy = validated.preparation_policy();
    let mut facts = mechanisms.preparation_capabilities();
    if kind == crate::ModelKind::Lfm3Vl {
        facts = facts.with_session(
            crate::lfm3::vision::VL_SESSION_CAPABILITIES
                .with_output_observation(facts.session().output_observation()),
        );
    }
    let admission = admit_inspected_preparation(inspection, policy, facts)?;

    let missing_grouped = inspection
        .architecture_plan()
        .grouped_operation_requirements(policy.topology())
        .into_iter()
        .filter(|required| !mechanisms.supports_grouped_operation(*required))
        .collect::<Vec<_>>();
    if !missing_grouped.is_empty() {
        return Err(PreparationSelectionError::MissingGroupedOperations(
            missing_grouped,
        ));
    }

    if request.prediction_source().is_some()
        && (inspection.architecture_plan().model_kind() != crate::ModelKind::Qwen4Exp
            || inspection.format() != ArtifactFormat::Gguf)
    {
        return Err(PreparationSelectionError::PredictionSourceUnsupported);
    }
    if kind == crate::ModelKind::Qwen4Exp {
        return qwen4::select(inspection, request, mechanisms, admission);
    }
    if kind == crate::ModelKind::Lfm3Vl {
        return select_lfm3_vl(inspection, request, mechanisms, admission);
    }

    select_text_preparation(inspection, request, mechanisms, policy, admission)
}

fn select_text_preparation(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &impl PreparationMechanismProvider,
    policy: oi_kit_inference_core::PreparationPolicy,
    admission: oi_kit_inference_core::PreparationAdmission,
) -> Result<SelectedPreparation, PreparationSelectionError> {
    let projection = inspection
        .architecture_plan()
        .prediction_target_projection_ref()
        .map_err(|error| PreparationSelectionError::PredictionProjection(error.into()))?;
    let discovered_extension = projection.map(|(_, extension)| extension);
    let prediction_extension = match request.drafting() {
        DraftingLoadRequest::ArchitectureDefault => discovered_extension,
        DraftingLoadRequest::Disabled | DraftingLoadRequest::ExternalTarget => None,
        DraftingLoadRequest::Embedded { .. } => Some(
            discovered_extension.ok_or(PreparationSelectionError::MissingPredictionExtension)?,
        ),
    };
    let prediction_realization = prediction_extension
        .map(|extension| {
            select_embedded_prediction_realization(inspection, extension, request, mechanisms)
        })
        .transpose()?;
    let projected_inspection = projection.map(|(target, _)| {
        let target = target.clone();
        let target = if prediction_extension.is_some() {
            target
        } else {
            target.without_prediction_extension()
        };
        inspection.clone().map_architecture_plan(|_complete| target)
    });
    let execution_inspection = projected_inspection.as_ref().unwrap_or(inspection);

    let parallel = request
        .parallel_topology()
        .filter(|topology| !topology.is_replicated());
    let mini =
        execution_inspection.architecture_plan().model_kind() == crate::ModelKind::Inkling2Loop;
    let media = request.media_execution();
    let mini_media = mini
        && !matches!(media, oi_kit_inference_runtime::MediaLoadRequest::Disabled)
        && (execution_inspection.architecture_plan().has_processor()
            || (execution_inspection.format()
                == oi_kit_inference_core::ArtifactFormat::SafeTensors
                && matches!(
                    media,
                    oi_kit_inference_runtime::MediaLoadRequest::Required(_)
                )));
    let mini_assistant =
        mini && parallel.is_none() && request.drafting() == DraftingLoadRequest::ExternalTarget;
    let (processor, routed_ingress) = if mini_media || mini_assistant {
        let composite = crate::replicated_text::composite_text_requirements(execution_inspection)
            .map_err(PreparationSelectionError::ProcessorRequirements)?;
        let processor = match media {
            oi_kit_inference_runtime::MediaLoadRequest::Required(media) => media
                .processor()
                .clone()
                .with_additional_modalities([oi_kit_inference_core::InputModality::Text]),
            _ if mini_media => oi_kit_inference_runtime::ProcessorSelectionRequest::new([
                oi_kit_inference_core::InputModality::Text,
                oi_kit_inference_core::InputModality::Image,
            ])
            .with_prepared_tensors(true)
            .with_available_raw_media(execution_inspection.architecture_plan().has_processor()),
            _ => oi_kit_inference_runtime::ProcessorSelectionRequest::new([
                oi_kit_inference_core::InputModality::Text,
            ])
            .with_prepared_tensors(true),
        };
        let selected = oi_kit_inference_runtime::select_processor_execution(
            composite.processor_execution(),
            &processor,
            &mechanisms.processor_capabilities(),
        )?;
        let selected = match media {
            oi_kit_inference_runtime::MediaLoadRequest::Required(media) => match media
                .processor_budget()
            {
                Some(budget) if selected.raw_media() => selected.with_request_budget(budget),
                Some(_) => {
                    return Err(PreparationSelectionError::ExecutionClass(
                        "Inkling 2 processor budgets require selected raw media preparation".into(),
                    ));
                }
                None => selected,
            },
            _ => selected,
        };
        let routed_ingress = if parallel.is_some()
            && selected
                .modalities()
                .contains(&oi_kit_inference_core::InputModality::Image)
        {
            composite.routed_execution().cloned()
        } else {
            None
        };
        (Some(selected), routed_ingress)
    } else {
        if mini
            && matches!(
                request.media_execution(),
                oi_kit_inference_runtime::MediaLoadRequest::Required(_)
            )
        {
            return Err(PreparationSelectionError::ExecutionClass(
                "Inkling 2 image execution requires an admitted vision tower".into(),
            ));
        }
        (
            select_processor(
                execution_inspection,
                &policy,
                request.media_execution(),
                mechanisms,
            )?,
            None,
        )
    };
    if let (Some(extension), Some(topology)) = (prediction_extension, parallel) {
        validate_partitioned_prediction_extension(extension, topology)
            .map_err(|error| PreparationSelectionError::Prediction(error.into()))?;
    }
    let base = ExecutionClassSelection {
        inspection: execution_inspection,
        request,
        admitted_session: admission.session_capabilities(),
        processor,
        partitioned_base: parallel.is_some(),
        mechanisms,
    };
    let mut execution = match parallel {
        Some(topology) => {
            let (maximum_batch_size, maximum_sequence_length) = request
                .partitioned_invocation_limits()
                .expect("parallel topology and invocation limits are atomic");
            let activation_dtype = request
                .pipeline_wire_contract()
                .expect("parallel topology and activation wire are atomic")
                .activation_dtype();
            let completion = request
                .communication_completion_policy()?
                .expect("parallel topology and completion policy are atomic");
            let partitioned = PartitionedSelectionRequest::new(
                topology.topology(),
                topology.global_rank(),
                maximum_batch_size,
                maximum_sequence_length,
                activation_dtype,
            )
            .map_err(PreparationSelectionError::PartitionedAdmission)?
            .with_completion_policy(completion);
            match dispatch_partitioned_admission_with_ingress(
                execution_inspection,
                partitioned,
                routed_ingress,
                PartitionedSelection {
                    inspection: execution_inspection,
                    base,
                    communication: mechanisms.communication_capabilities(),
                },
            ) {
                Ok(selected) => selected,
                Err(PartitionedAdmissionError::Unsupported(reason)) => {
                    let reason = if prediction_extension.is_some() {
                        format!("prediction target: {reason}")
                    } else {
                        reason
                    };
                    return Err(PreparationSelectionError::PartitionedAdmission(reason));
                }
                Err(PartitionedAdmissionError::Dispatch(error)) => return Err(error),
            }
        }
        None => {
            let selected = dispatch_replicated_text_execution_class(
                execution_inspection,
                policy.topology(),
                mini_media || mini_assistant,
                base,
            )
            .map_err(map_execution_class_error)?;
            SelectedExecution::ordinary(selected)
        }
    };
    if let Some(extension) = prediction_extension {
        let rank = request.parallel_topology().unwrap_or(
            oi_kit_inference_core::ParallelRankTopology::new(
                oi_kit_inference_core::ParallelTopology::new(1, 1, 1, 1)
                    .map_err(prediction_error)?,
                0,
            )
            .map_err(prediction_error)?,
        );
        execution.prediction_parameters = Some(std::sync::Arc::new(
            crate::prediction_extension::SelectedPredictionParameters::new(
                extension,
                execution
                    .text_realization()
                    .auxiliary_materialization_tasks(),
                rank,
            )
            .map_err(prediction_error)?,
        ));
    }
    execution.input_score_attention_workspace = mechanisms.input_score_attention_workspace();
    Ok(SelectedPreparation::new(
        inspection.admission_token(),
        execution,
        admission,
        prediction_extension.cloned(),
        prediction_realization,
    )
    .with_retained_architecture(inspection.architecture_plan().clone()))
}

fn select_lfm3_vl(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    load: &NormalizedLoadRequest,
    mechanisms: &impl PreparationMechanismProvider,
    admission: oi_kit_inference_core::PreparationAdmission,
) -> Result<SelectedPreparation, PreparationSelectionError> {
    use oi_kit_inference_core::InputModality;
    use oi_kit_inference_runtime::{MediaLoadRequest, ProcessorSelectionRequest};

    if !matches!(
        load.drafting(),
        DraftingLoadRequest::ArchitectureDefault | DraftingLoadRequest::Disabled
    ) {
        return Err(PreparationSelectionError::ExecutionClass(
            "the retained VL session has no speculative prediction route".into(),
        ));
    }
    if load.prompt_cache_persistence() {
        return Err(PreparationSelectionError::ExecutionClass(
            "the retained VL session has no prompt-cache persistence route".into(),
        ));
    }
    let processor = match load.media_execution() {
        MediaLoadRequest::Disabled => {
            return Err(PreparationSelectionError::MediaDisabledForComposite)
        }
        MediaLoadRequest::ArchitectureDefault => ProcessorSelectionRequest::new([
            InputModality::Text,
            InputModality::Image,
            InputModality::Video,
        ])
        .with_available_raw_media(true),
        MediaLoadRequest::Required(media) => {
            if media.processor_budget().is_some() {
                return Err(PreparationSelectionError::ExecutionClass(
                    "the VL processor has no bounded processor admission".into(),
                ));
            }
            media
                .processor()
                .clone()
                .with_additional_modalities([InputModality::Text])
        }
    };
    let parallel = load
        .parallel_topology()
        .filter(|rank| !rank.is_replicated());
    let placement = parallel
        .map(|rank| {
            let invalid =
                |reason: &str| PreparationSelectionError::PartitionedAdmission(reason.into());
            let (batch, sequence) = load
                .partitioned_invocation_limits()
                .expect("parallel limits are retained");
            if batch != 1
                || load
                    .pipeline_wire_contract()
                    .expect("parallel wire")
                    .activation_dtype()
                    != oi_kit_inference_core::communication::PipelineActivationDtype::Float32
            {
                return Err(invalid(
                    "VL distributed generation requires batch one and an F32 wire",
                ));
            }
            let prefix = std::num::NonZeroUsize::new(sequence as usize)
                .expect("validated maximum sequence is positive");
            let completion = load
                .communication_completion_policy()?
                .expect("parallel completion policy");
            let placement = inspection
                .architecture_plan()
                .lfm3_vl_declaration()
                .expect("admitted VL architecture")
                .select_rank_placement(rank, prefix)
                .map_err(|error| {
                    PreparationSelectionError::PartitionedAdmission(error.to_string())
                })?
                .with_completion_policy(completion);
            mechanisms
                .communication_capabilities()
                .validate_manifest(placement.communication_manifest())
                .map_err(|error| {
                    PreparationSelectionError::PartitionedAdmission(error.to_string())
                })?;
            Ok(placement)
        })
        .transpose()?;
    let request = load
        .validate_model_preparation()?
        .text_selection_request(admission.session_capabilities(), parallel.is_some());
    let graph =
        crate::lfm3::vision::SelectedVlGraph::select(inspection, &request, &processor, mechanisms)
            .map_err(|error| PreparationSelectionError::ExecutionClass(error.to_string()))?;
    let graph = graph.into_realization();
    if placement.is_some() {
        crate::lfm3::vision::validate_rank_state(graph.execution())
            .map_err(|error| PreparationSelectionError::PartitionedAdmission(error.to_string()))?;
    }
    let mut execution =
        SelectedExecution::composite(SelectedCompositeTextRealization::Direct(graph));
    execution.vl_rank = placement;
    execution.input_score_attention_workspace = mechanisms.input_score_attention_workspace();
    Ok(SelectedPreparation::new(
        inspection.admission_token(),
        execution,
        admission,
        None,
        None,
    ))
}

fn admit_inspected_preparation(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    policy: oi_kit_inference_core::PreparationPolicy,
    mechanisms: PreparationMechanismCapabilities,
) -> Result<oi_kit_inference_core::PreparationAdmission, PreparationSelectionError> {
    let capabilities = match inspection.format() {
        ArtifactFormat::SafeTensors => prepared_safetensors_capabilities(
            inspection
                .architecture_plan()
                .safetensors_architecture()
                .ok_or(PreparationSelectionError::MissingArchitecturePlan {
                    format: ArtifactFormat::SafeTensors,
                })?,
        )?,
        ArtifactFormat::Gguf => {
            prepared_gguf_capabilities(inspection.architecture_plan().gguf_plan().ok_or(
                PreparationSelectionError::MissingArchitecturePlan {
                    format: ArtifactFormat::Gguf,
                },
            )?)
        }
        format => {
            return Err(PreparationSelectionError::MissingArchitecturePlan { format });
        }
    };
    let request = PreparationAdmissionRequest::new(
        inspection.configuration().loading_protocol(),
        inspection.format(),
        policy,
        architecture_admission_capabilities(capabilities),
    )
    .with_exact_completion(true);
    admit_preparation(request, mechanisms).map_err(Into::into)
}

fn architecture_admission_capabilities(
    capabilities: ArchitectureCapabilities,
) -> ArchitecturePreparationCapabilities {
    let parallel = capabilities.parallel_plan();
    ArchitecturePreparationCapabilities::new(
        capabilities.independently_addressable_experts(),
        capabilities.nonresident_safetensors_quantization(),
        parallel.tensor_parallel(),
        parallel.pipeline_parallel(),
        parallel.expert_parallel(),
        capabilities.input_modalities(),
    )
}

fn select_processor<P>(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    policy: &oi_kit_inference_core::PreparationPolicy,
    media: &oi_kit_inference_runtime::MediaLoadRequest,
    mechanisms: &P,
) -> Result<Option<SelectedProcessorExecution>, PreparationSelectionError>
where
    P: PreparationMechanismProvider,
{
    composite_processor_execution_requirements(inspection.architecture_plan())
        .map_err(PreparationSelectionError::ProcessorRequirements)?
        .map(|requirements| {
            if matches!(media, oi_kit_inference_runtime::MediaLoadRequest::Disabled) {
                return Err(PreparationSelectionError::MediaDisabledForComposite);
            }
            let request = oi_kit_inference_runtime::ProcessorSelectionRequest::new(
                requirements
                    .modalities()
                    .iter()
                    .map(oi_kit_inference_runtime::ModalityProcessorRequirements::modality),
            )
            .with_prepared_tensors(true)
            .with_projected_modalities(
                requirements
                    .modalities()
                    .iter()
                    .filter(|requirement| requirement.projected_embeddings())
                    .map(oi_kit_inference_runtime::ModalityProcessorRequirements::modality),
            )
            .with_available_raw_media(
                policy
                    .topology()
                    .is_none_or(ParallelTopology::is_replicated)
                    && inspection.architecture_plan().has_processor(),
            );
            oi_kit_inference_runtime::select_processor_execution(
                &requirements,
                &request,
                &mechanisms.processor_capabilities(),
            )
            .map_err(Into::into)
        })
        .transpose()
}

fn select_embedded_prediction_realization<P>(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    extension: &PredictionExtensionPlan,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
) -> Result<oi_kit_inference_runtime::SelectedSpeculativeRealization, PreparationSelectionError>
where
    P: PreparationMechanismProvider,
{
    let identity = |value: String| {
        oi_kit_inference_runtime::SpeculativeIdentity::new(value).map_err(prediction_error)
    };
    let topology = request.parallel_topology().map_or_else(
        || {
            ParallelTopology::new(1, 1, 1, 1)
                .map_err(prediction_error)
                .and_then(|topology| {
                    ParallelRankTopology::new(topology, 0).map_err(prediction_error)
                })
        },
        Ok,
    )?;
    let (maximum_batch_size, maximum_sequence_length) = match request
        .partitioned_invocation_limits()
    {
        Some(limits) => limits,
        None => {
            let capability = prediction_extension_capability(extension)
                .map_err(|error| PreparationSelectionError::Prediction(error.into()))?;
            let maximum_sequence_length = capability
                .capabilities()
                .effective_max_context
                .value()
                .copied()
                .ok_or_else(|| {
                    prediction_error("embedded prediction target has no effective context bound")
                })?;
            let maximum_sequence_length = i32::try_from(maximum_sequence_length).map_err(|_| {
                prediction_error(
                    "embedded prediction effective context exceeds portable dimensions",
                )
            })?;
            (1, maximum_sequence_length)
        }
    };
    let maximum_batch_size = positive_bound("maximum batch size", maximum_batch_size)?;
    let maximum_sequence_length =
        positive_bound("maximum sequence length", maximum_sequence_length)?;
    let maximum_draft_tokens = request
        .drafting()
        .embedded_capacity()
        .map_or_else(|| embedded_prediction_capacity(extension), Ok)
        .map_err(|error| PreparationSelectionError::Prediction(error.into()))?;
    // Cold selection is deliberately header-only. The opaque admission token
    // protects the exact artifact pairing and the prepared-source factory later
    // computes the content fingerprint once, before native materialization.
    let artifact = match inspection.format() {
        ArtifactFormat::SafeTensors | ArtifactFormat::Gguf => {
            format!("header/{:?}/{:?}", inspection.format(), extension.kind())
        }
        format => return Err(PreparationSelectionError::MissingArchitecturePlan { format }),
    };
    let contract = embedded_speculative_contract(
        extension,
        EmbeddedSpeculativeContractRequest::new(
            identity(format!("target/{:?}", extension.kind()))?,
            identity(format!("artifact/{artifact}"))?,
            identity(format!("format/{:?}", inspection.format()))?,
            topology,
            identity("prepared-input/text-token-ids/v1".into())?,
            maximum_batch_size,
            maximum_sequence_length,
            maximum_draft_tokens,
        ),
    )
    .map_err(|error| PreparationSelectionError::Prediction(error.into()))?;
    oi_kit_inference_runtime::select_speculative_realization(
        contract.requirements(),
        &contract.selection_request(oi_kit_inference_runtime::SpeculativePlacementRequest::Single),
        &mechanisms.speculative_capabilities(),
    )
    .map_err(Into::into)
}

fn positive_bound(
    name: &'static str,
    value: i32,
) -> Result<NonZeroUsize, PreparationSelectionError> {
    usize::try_from(value)
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| prediction_error(format!("{name} must be positive")))
}

fn prediction_error(error: impl std::fmt::Display) -> PreparationSelectionError {
    PreparationSelectionError::Prediction(
        oi_kit_inference_core::artifact::ArtifactError::InvalidArchitecturePlan(error.to_string())
            .into(),
    )
}

fn map_execution_class_error(
    error: ReplicatedTextDispatchError<PreparationSelectionError>,
) -> PreparationSelectionError {
    match error {
        ReplicatedTextDispatchError::Backend(error) => error,
        ReplicatedTextDispatchError::Ineligible(error) => {
            PreparationSelectionError::ExecutionClass(error.to_string())
        }
        ReplicatedTextDispatchError::Architecture(error) => {
            PreparationSelectionError::ExecutionClass(error)
        }
    }
}
