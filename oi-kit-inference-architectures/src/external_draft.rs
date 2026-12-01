//! Cold selection of feature-conditioned assistants and ordinary autoregressive drafts.
use crate::{prepared_sources::PreparedModelSources, processor_plan::ArtifactArchitecturePlan};
use oi_kit_inference_core::{
    artifact::ArtifactError, ArtifactInspection, AutomaticPlanningError, DraftingPlan,
    ExecutionPlan, ExternalDraftArtifact, ModelLoadAdmission, ModelPreparationPlan,
};
use oi_kit_inference_runtime::*;

use oi_kit_inference_core::speculative::assistant::ExternalAssistantBinder;
/// Inspected external draft, before backend resources exist.
pub enum ExternalDraftPreparation {
    /// A publisher-trained assistant consuming target features.
    Assistant(crate::ExternalAssistantPreparation),
    /// An independently executable tokenizer-compatible language model.
    Autoregressive(ArtifactInspection<ArtifactArchitecturePlan>),
}

/// Ownership of the tokenizer used to interpret an external draft's global token IDs.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ExternalDraftTokenizerSource {
    /// Borrows the target tokenizer and verifies any vocabulary supplied by the assistant.
    Target,
    /// An independent tokenizer is reconstructed from the selected draft artifact.
    Artifact {
        /// Architecture-declared tokenizer reconstruction identity.
        model_type: &'static str,
    },
}

impl ExternalDraftPreparation {
    /// Declares whether preparation borrows the target tokenizer or proves an independent one.
    pub fn tokenizer_source(&self) -> ExternalDraftTokenizerSource {
        match self {
            Self::Assistant(p) => p.tokenizer_source(),
            Self::Autoregressive(p) => ExternalDraftTokenizerSource::Artifact {
                model_type: p.architecture_plan().model_kind().canonical_name(),
            },
        }
    }
}
/// Inspects an external draft using its architecture's complete artifact contract.
pub fn prepare_external_draft(
    path: impl AsRef<std::path::Path>,
) -> Result<ExternalDraftPreparation, ArtifactError> {
    let path = path.as_ref();
    match crate::prepare_external_assistant(path) {
        Ok(assistant) => Ok(ExternalDraftPreparation::Assistant(assistant)),
        Err(
            ArtifactError::UnsupportedModelType(_) | ArtifactError::UnsupportedGgufArchitecture(_),
        ) => crate::configuration::inspect_artifact(path)
            .map(ExternalDraftPreparation::Autoregressive),
        Err(error) => Err(error),
    }
}
/// Exact prepared source and independent-draft selection.
pub type PreparedAutoregressiveDraft =
    oi_kit_inference_runtime::speculative::PreparedAutoregressiveDraft<PreparedModelSources>;

/// Selected external execution with architecture-owned prepared sources.
pub type PreparedExternalDraft = oi_kit_inference_runtime::speculative::PreparedExternalDraft<
    crate::PreparedExternalAssistantExecution,
    PreparedModelSources,
>;

impl<F, D> oi_kit_inference_core::automatic::ExecutionPlanComposition<F>
    for ArtifactArchitecturePlan
where
    F: oi_kit_inference_runtime::PlanMechanismFacts
        + oi_kit_inference_core::automatic::ExecutionPlanNativeFactory,
    D: 'static,
    F::Backend<D>: oi_kit_inference_core::checkpoint_mechanisms::ModelBindingResources<
        TextValues: oi_kit_inference_core::backend::NativeTextValues,
    >,
    crate::PreparedExternalAssistantExecution: speculative::PreparedAssistantExecution<
        F::AssistantBinder,
        Output = speculative::BoundAssistant<D>,
    >,
    F::AssistantBinder: ExternalAssistantBinder,
    oi_kit_inference_runtime::AutomaticModelFacts<F::Preparation>:
        oi_kit_inference_core::ExecutionPlanTargetAdmission<
            Self,
            Preparation = crate::SelectedPreparation,
        >,
    crate::SelectedPreparation: oi_kit_inference_core::ModelSourcePreparation<
        Self,
        Prepared: oi_kit_inference_core::BindModelSources<F::Backend<D>>,
    >,
    ExternalDraftFacts<F::Preparation>: oi_kit_inference_core::ExternalDraftConstruction<
        Self,
        F::Backend<D>,
        F::DraftBinding<
            D,
            speculative::InstalledExternalDraft<
                D,
                oi_kit_inference_runtime::executable_binding::TextTypesFor<F::Backend<D>>,
            >,
        >,
        TargetPreparation = crate::SelectedPreparation,
    >,
{
    type Dispatch = D;
    type DraftPayload = speculative::InstalledExternalDraft<
        D,
        oi_kit_inference_runtime::executable_binding::TextTypesFor<F::Backend<D>>,
    >;
    type Preparation = crate::SelectedPreparation;
    type TargetFacts = oi_kit_inference_runtime::AutomaticModelFacts<F::Preparation>;
    type DraftFacts = ExternalDraftFacts<F::Preparation>;

    type TargetOptions = Option<ParallelLoadRequest>;

    fn target_rank(parallel: &Self::TargetOptions) -> Option<(usize, usize)> {
        oi_kit_inference_runtime::execution_plan::execution_plan_world_rank(*parallel)
    }

    fn target_inputs(
        factory: &F,
        device: Option<&oi_kit_inference_core::DevicePlan>,
        parallel: Self::TargetOptions,
        support: Result<(), AutomaticPlanningError>,
    ) -> <Self::TargetFacts as oi_kit_inference_core::backend::AdmissionFacts>::Inputs {
        (
            oi_kit_inference_runtime::execution_plan::ExecutionPlanPreparation {
                diagnostics: factory.residency_diagnostics(),
                parallel,
                native_support: support,
            },
            factory.preparation_mechanisms(device),
            factory.media_features(),
        )
    }

    fn draft_inputs(
        factory: &F,
        plan: &ExecutionPlan,
    ) -> Result<
        <Self::DraftFacts as oi_kit_inference_core::backend::AdmissionFacts>::Inputs,
        AutomaticPlanningError,
    > {
        match plan.drafting() {
            DraftingPlan::External { placement, .. } => {
                factory.draft_preparation_mechanisms(placement.execution_device(plan.device()))
            }
            _ => Ok(factory.preparation_mechanisms(Some(plan.device()))),
        }
    }
}

/// Resolves draft ownership from the target's exact retained cold selection.
pub(crate) fn external_draft_target_rank(
    plan: &ExecutionPlan,
    target: &ArtifactInspection<ArtifactArchitecturePlan>,
    selected: &crate::SelectedPreparation,
) -> Result<oi_kit_inference_core::ParallelRankTopology, AutomaticPlanningError> {
    plan.validate_structure()
        .map_err(|e| AutomaticPlanningError::Invalid(e.to_string()))?;
    if !target
        .admission_token()
        .same_admission(&selected.admission_token())
    {
        return Err(AutomaticPlanningError::Invalid(
            "external draft target selection belongs to a different artifact admission".into(),
        ));
    }
    let rank = selected.execution().parallel_topology().unwrap_or_else(|| {
        oi_kit_inference_core::ParallelRankTopology::new(
            oi_kit_inference_core::ParallelTopology::new(1, 1, 1, 1).expect("singleton topology"),
            0,
        )
        .expect("singleton rank")
    });
    if rank.topology() != *plan.topology() {
        return Err(AutomaticPlanningError::Invalid(
            "external draft plan topology differs from the retained target selection".into(),
        ));
    }
    Ok(rank)
}

impl<B, M> oi_kit_inference_core::ExecutionPlanDraftAdmission<ArtifactArchitecturePlan, B>
    for ExternalDraftFacts<M>
where
    B: oi_kit_inference_core::ModelLoadingBackend,

    M: PreparationMechanismProvider,
{
    type TargetPreparation = crate::SelectedPreparation;
    type Inspection = ExternalDraftPreparation;
    type Selection = PreparedExternalDraft;

    fn select(
        self,
        plan: &ExecutionPlan,
        target: &oi_kit_inference_core::SelectedExecutionPlanTarget<
            B,
            ArtifactArchitecturePlan,
            Self::TargetPreparation,
        >,
        artifact: Option<ExternalDraftArtifact<ExternalDraftPreparation>>,
    ) -> Result<Option<ExternalDraftArtifact<PreparedExternalDraft>>, AutomaticPlanningError> {
        artifact
            .map(|artifact| {
                prepare_execution_plan_draft(
                    plan,
                    target.inspection(),
                    target.selected_preparation().as_ref(),
                    artifact,
                    self.mechanisms,
                )
            })
            .transpose()
    }
}

impl<B, M, N, D, E> oi_kit_inference_core::ExternalDraftConstruction<ArtifactArchitecturePlan, B, N>
    for ExternalDraftFacts<M>
where
    B: oi_kit_inference_core::ModelLoadingBackend,

    M: PreparationMechanismProvider,
    N: oi_kit_inference_core::automatic::DraftBindingResources<
        Payload = speculative::InstalledExternalDraft<D, E>,
        AssistantBinder: ExternalAssistantBinder<
            Error = <N::Backend as oi_kit_inference_core::BackendProvider>::Error,
        >,
    >,
    D: 'static,
    E: oi_kit_inference_core::backend::TextExecutableTypes,
    crate::PreparedExternalAssistantExecution: speculative::PreparedAssistantExecution<
        N::AssistantBinder,
        Output = speculative::BoundAssistant<D>,
    >,
    PreparedModelSources: oi_kit_inference_core::BindModelSources<
        N::Backend,
        Model: speculative::IndependentDraftModel<E> + 'static,
    >,
    N::Generation: speculative::DraftSessionInstallation<B, N::AssistantBinder, N::Resources>,
{
    type Drafter = <N::Generation as speculative::DraftSessionInstallation<
        B,
        N::AssistantBinder,
        N::Resources,
    >>::Draft;

    fn construct_external_draft(
        artifact: ExternalDraftArtifact<PreparedExternalDraft>,
        mechanisms: N,
        target_identity: &str,
    ) -> Result<Self::Drafter, AutomaticPlanningError> {
        artifact
            .preparation
            .construct(mechanisms, target_identity)
            .and_then(
                <N::Generation as speculative::DraftSessionInstallation<
                    B,
                    N::AssistantBinder,
                    N::Resources,
                >>::install,
            )
    }
}

/// Selects sources, equations, placement and tokenizer compatibility before native loading.
pub fn prepare_execution_plan_draft(
    plan: &ExecutionPlan,
    target: &ArtifactInspection<ArtifactArchitecturePlan>,
    target_selection: &crate::SelectedPreparation,
    artifact: ExternalDraftArtifact<ExternalDraftPreparation>,
    mechanisms: impl crate::PreparationMechanismProvider,
) -> Result<ExternalDraftArtifact<PreparedExternalDraft>, AutomaticPlanningError> {
    let invalid = |e: &dyn std::fmt::Display| AutomaticPlanningError::Invalid(e.to_string());
    let target_rank = external_draft_target_rank(plan, target, target_selection)?;
    let tokenizer = artifact.tokenizer_compatibility;
    let inspection = match artifact.preparation {
        ExternalDraftPreparation::Assistant(preparation) => {
            let prepared = crate::prepare_execution_plan_assistant(
                plan,
                target,
                target_selection,
                ExternalDraftArtifact {
                    preparation,
                    tokenizer_compatibility: tokenizer,
                },
                |descriptor, transforms| {
                    let support = mechanisms.replicated_text_support()?;
                    if transforms {
                        support
                            .supports_transform(descriptor)
                            .then_some(WeightLoweringKind::Transform)
                    } else {
                        support
                            .supports_direct(descriptor)
                            .then_some(WeightLoweringKind::Direct)
                    }
                },
                &mechanisms.speculative_capabilities(),
            )?;
            return Ok(ExternalDraftArtifact {
                preparation: PreparedExternalDraft::Assistant(prepared.preparation),
                tokenizer_compatibility: tokenizer,
            });
        }
        ExternalDraftPreparation::Autoregressive(p) => p,
    };
    let (placement, capacity, residency) = match plan.drafting() {
        DraftingPlan::External {
            placement,
            max_draft_tokens,
            residency,
            ..
        } => (placement, *max_draft_tokens, residency),
        _ => {
            return Err(invalid(
                &"independent drafting requires an external drafting plan",
            ))
        }
    };
    let capacity = std::num::NonZeroUsize::new(capacity)
        .ok_or_else(|| invalid(&"draft capacity must be positive"))?;
    let draft_capabilities = match (
        inspection.architecture_plan().safetensors_architecture(),
        inspection.architecture_plan().gguf_plan(),
    ) {
        (Some(p), _) => {
            crate::preparation::prepared_safetensors_capabilities(p).map_err(|e| invalid(&e))?
        }
        (_, Some(p)) => crate::preparation::prepared_gguf_capabilities(p),
        _ => return Err(invalid(&"draft omitted its admitted architecture")),
    };
    let mut draft_plan = plan
        .clone()
        .with_device(placement.execution_device(plan.device()).clone())
        .with_drafting(DraftingPlan::Disabled)
        .with_residency(residency.clone());
    if !draft_capabilities.independently_addressable_experts() {
        draft_plan = draft_plan.with_expert_cache(None);
    }
    let request = NormalizedLoadRequest::from_execution_plan(
        &draft_plan,
        ResidencyDiagnostics::default(),
        None,
    )
    .map_err(|e| invalid(&e))?;
    let facts = ModelLoadFacts {
        request,
        mechanisms,
    };
    let inspection = facts
        .project_inspection(inspection)
        .map_err(|e| invalid(&e))?;
    let selection = crate::select_preparation(&inspection, &facts.request, &facts.mechanisms)
        .map_err(|e| invalid(&e))?;
    // Cold identities describe admitted equations and tensor encodings. Content
    // hashes remain deferred on the prepared sources, as for conditioned drafts.
    // Never format the deferred identity itself: its debug state changes after
    // resolution and contains filesystem locations.
    let admission_identity = format!(
        "admission/independent-autoregressive/{:?}/{:?}/{:?}",
        inspection.format(),
        inspection.architecture_plan(),
        inspection.tensors()
    );
    let prepared = ModelPreparationPlan::from_retained_admission(inspection, selection.admission())
        .map_err(|e| invalid(&e))?;
    let sources = crate::prepared_sources::prepare_model_sources(prepared, selection)
        .map_err(|e| invalid(&e))?;
    let identity = |s: String| SpeculativeIdentity::new(s).map_err(|e| invalid(&e));
    let target_identity = identity(format!("ordinary-target/{:?}", target.architecture_plan()))?;
    let draft_identity = identity(format!("ordinary-draft/{}", sources.execution_identity()))?;
    let strategy_identity = identity("independent-autoregressive/v1".into())?;
    let capture = SpeculativeCaptureSchema::independent(identity(
        "independent-autoregressive/no-target-features/v1".into(),
    )?);
    let topology = identity(format!("{:?}", plan.topology()))?;
    let cache = SpeculativeStateCacheIdentityIngredients::new(
        target_identity.clone(),
        strategy_identity.clone(),
        Some(draft_identity.clone()),
        Some(tokenizer.fingerprint()),
        identity(admission_identity)?,
        identity(format!(
            "{:?}/{}",
            sources.format(),
            sources.execution_identity()
        ))?,
        topology,
        target_rank.global_rank(),
        identity("prepared-chat/text-token-ids/v1".into())?,
        [
            "target.cache",
            "draft.cache",
            "draft.proposal",
            "target.rollback",
        ]
        .into_iter()
        .map(|s| identity(s.into()))
        .collect::<Result<Vec<_>, _>>()?,
    )
    .map_err(|e| invalid(&e))?;
    let requirements = SpeculativeRealizationRequirements::new(
        target_identity.clone(),
        SpeculativeStrategyRequirements::external(
            strategy_identity.clone(),
            capacity,
            tokenizer.fingerprint(),
        ),
        capture.clone(),
        SpeculativeMechanismRequirements::new([
            oi_kit_inference_core::speculative::SpeculativeMechanism::ExactCompletion,
            oi_kit_inference_core::speculative::SpeculativeMechanism::QueueBinding,
        ]),
        cache,
    )
    .map_err(|e| invalid(&e))?;
    let proof = SpeculativeArchitectureCompatibilityProof::new(
        target_identity,
        strategy_identity,
        capture.identity().clone(),
    );
    let selection = SpeculativeSelectionRequest::new(
        SpeculativePlacementRequest::from_topology(placement.execution_topology(plan.device()))
            .map_err(|e| invalid(&e))?,
        capture,
    )
    .with_architecture_proof(proof)
    .with_tokenizer_proof(tokenizer);
    let selected = select_speculative_realization(
        &requirements,
        &selection,
        &facts.mechanisms.speculative_capabilities(),
    )
    .map_err(|e| invalid(&e))?;
    Ok(ExternalDraftArtifact {
        preparation: PreparedExternalDraft::Autoregressive(PreparedAutoregressiveDraft::new(
            sources, selected, tokenizer,
        )),
        tokenizer_compatibility: tokenizer,
    })
}
