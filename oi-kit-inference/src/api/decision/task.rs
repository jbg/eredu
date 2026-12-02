use std::path::Path;

use anyhow::{ensure, Result};
use oi_kit_inference_architectures::decision_task::{
    DecisionInput, DecisionMedia, PreparedDecisionModel,
};
use oi_kit_inference_core::{ExecutionPlan, Media, ModelLoadingBackend, WeightTransformationPlan};
use oi_kit_inference_runtime::{execution_plan_layer_residency, ResidencyDiagnostics};

use super::*;

/// Evaluates a request using the artifact's declared decision or refinement capability.
/// The optional callback runs after binding and synchronization.
pub fn evaluate_decisions<F>(
    factory: &F,
    path: &Path,
    assets: Option<&Path>,
    request: &DecisionRequest,
    plan: &ExecutionPlan,
    on_loaded: Option<&mut dyn FnMut()>,
) -> Result<DecisionResponse>
where
    F: DecisionBackendFactory<
        DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            F::Backend,
            Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
        >,
    >,
    F::Backend: ModelLoadingBackend
        + crate::api::TextSessionComposition<
            Model = crate::runtime::model_loading::PreparedTextProduct<
                F::Backend,
                F::SourcePreparation,
            >,
        >,
{
    LoadedDecisionModel::load(factory, path, assets, request, plan, on_loaded)?.evaluate(request)
}

type Backend<F> = <F as oi_kit_inference_core::ExecutionPlanBackendFactory<
    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
>>::Backend;
type Drafter<F> = <F as oi_kit_inference_core::ExecutionPlanBackendFactory<
    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
>>::Drafter;
type Refinement<F> = crate::api::PlannedModel<
    Backend<F>,
    <Backend<F> as crate::api::TextSessionComposition>::Installed,
    oi_kit_inference_core::RealizedDrafting<Drafter<F>>,
>;

/// A decision checkpoint bound once for independent requests on the selected device.
pub struct LoadedDecisionModel<F: DecisionBackendFactory>
where
    Backend<F>: crate::api::TextSessionComposition,
{
    execution: DecisionExecution<F>,
}

enum DecisionExecution<F: DecisionBackendFactory>
where
    Backend<F>: crate::api::TextSessionComposition,
{
    Native(
        Box<dyn oi_kit_inference_architectures::decision_task::BoundDecisionModel>,
        DecisionMedia,
    ),
    Refinement(Box<Refinement<F>>),
}

fn media_for(request: &DecisionRequest) -> DecisionMedia {
    DecisionMedia {
        audio: request
            .media
            .iter()
            .any(|item| matches!(item, Media::Audio(_)))
            || request.questions.iter().any(|item| item.spoken.is_some()),
        visual: request
            .media
            .iter()
            .any(|item| matches!(item, Media::Image(_) | Media::Video(_))),
    }
}

impl<F> LoadedDecisionModel<F>
where
    F: DecisionBackendFactory<
        DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            F::Backend,
            Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
        >,
    >,
    F::Backend: ModelLoadingBackend
        + crate::api::TextSessionComposition<
            Model = crate::runtime::model_loading::PreparedTextProduct<
                F::Backend,
                F::SourcePreparation,
            >,
        >,
{
    /// Loads the native or refinement checkpoint. The first request selects required media capabilities.
    pub fn load(
        factory: &F,
        path: &Path,
        assets: Option<&Path>,
        request: &DecisionRequest,
        plan: &ExecutionPlan,
        on_loaded: Option<&mut dyn FnMut()>,
    ) -> Result<Self> {
        request.validate()?;
        let media = media_for(request);
        if let Some(prepared) = PreparedDecisionModel::discover(
            path,
            plan.media_companions(),
            assets,
            media,
            plan.max_cached_shards(),
            plan.prepared_checkpoint_cache(),
        )? {
            ensure!(
                plan.topology().is_replicated(),
                "local decision evaluation requires a single rank"
            );
            ensure!(
                plan.weight_transformation() == WeightTransformationPlan::PreserveCheckpoint,
                "native decision evaluation requires checkpoint weight encodings"
            );
            ensure!(
                request.refinement_steps.is_none() && request.seed.is_none(),
                "native decisions do not use refinement_steps or seed"
            );
            let residency = execution_plan_layer_residency(
                plan.residency(),
                plan.max_cached_shards(),
                ResidencyDiagnostics::default(),
            )?;
            let model = factory.bind_decision(
                prepared,
                plan.device(),
                residency.into(),
                on_loaded.is_some(),
            )?;
            if let Some(callback) = on_loaded {
                callback();
            }

            return Ok(Self {
                execution: DecisionExecution::Native(model, media),
            });
        }
        ensure!(
            assets.is_none(),
            "decision sidecars require a native decision artifact"
        );
        let mut loaded =
            crate::api::LoadedModel::load_execution_plan(factory, path, plan, Default::default())?;
        if let Some(callback) = on_loaded {
            loaded.model_mut().synchronize()?;
            callback();
        }
        Ok(Self {
            execution: DecisionExecution::Refinement(Box::new(loaded)),
        })
    }

    /// Evaluates a fresh request while retaining checkpoint weights and device resources.
    pub fn evaluate(&mut self, request: &DecisionRequest) -> Result<DecisionResponse> {
        request.validate()?;
        let (model, admitted) = match &mut self.execution {
            DecisionExecution::Native(model, media) => (model, media),
            DecisionExecution::Refinement(loaded) => {
                let model = loaded.model_mut();
                model.reset()?;
                return evaluate_refinement(model, request);
            }
        };
        let media = media_for(request);
        ensure!(
            (!media.audio || admitted.audio) && (!media.visual || admitted.visual),
            "decision request requires media that was not loaded"
        );
        ensure!(
            request.refinement_steps.is_none() && request.seed.is_none(),
            "native decisions do not use refinement_steps or seed"
        );
        let questions = request
            .questions
            .iter()
            .map(|item| item.question.clone())
            .collect::<Vec<_>>();
        let spoken = request
            .questions
            .iter()
            .map(|item| item.spoken.as_ref())
            .collect::<Vec<_>>();
        let mut progress = model.start(DecisionInput {
            state: request.state.as_deref(),
            media: &request.media,
            questions: &questions,
            spoken: &spoken,
        })?;
        let evaluation = loop {
            if let Some(result) = progress.advance()? {
                break result;
            }
            ensure!(
                !progress.is_finished(),
                "decision finished without publishing a result"
            );
        };
        Ok(DecisionResponse {
            answers: request
                .questions
                .iter()
                .zip(evaluation.answers)
                .map(|(item, answer)| DecisionResult {
                    id: item.id.clone(),
                    answer,
                    label_mass: None,
                })
                .collect(),
            input_tokens: evaluation.input_tokens,
            generated_tokens: evaluation.generated_tokens,
            calibration_sha256: Some(
                evaluation
                    .calibration_sha256
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
            ),
        })
    }
}
