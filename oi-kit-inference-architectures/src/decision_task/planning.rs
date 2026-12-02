//! Automatic residency selection over retained native decision bindings.

use std::path::Path;

use oi_kit_inference_core::{
    backend::AdmissionFacts, decision::DecisionPlanningFactory, ArtifactFormat,
    AutomaticMemoryWorkload, AutomaticModelPlanning, AutomaticPlanRequest, AutomaticPlanner,
    AutomaticPlanningBackend, AutomaticPlanningError, BackendHardware, BackendId,
    BoundedResidencyRequirement, CandidateAdmission, CandidateMemoryPeaks, ExecutionPlan,
    ExecutionPlanReport, HardwareDeviceKind, HardwareMemorySemantics, HardwareProfile,
    ModelResourceProfile, Observed, PlanningMemoryRange, PlanningPoolPeaks,
};
use oi_kit_inference_runtime::{execution_plan_layer_residency, LayerWeightResidency};

use oi_kit_inference_core::{
    admit_preparation, preparation::NativePreparation, ArchitecturePreparationCapabilities,
    InputModalities, LoadingProtocol, PreparationAdmissionRequest,
    PreparationMechanismCapabilities,
};

use super::{BoundDecisionModel, DecisionBackendFactory, DecisionTaskError, PreparedDecisionModel};
use crate::lfm3::decision::planning::DecisionGeometry;

fn invalid(error: impl std::fmt::Display) -> AutomaticPlanningError {
    AutomaticPlanningError::Invalid(error.to_string())
}

fn residency(plan: &ExecutionPlan) -> Result<LayerWeightResidency, AutomaticPlanningError> {
    execution_plan_layer_residency(
        plan.residency(),
        plan.max_cached_shards(),
        Default::default(),
    )
    .map(Into::into)
    .map_err(invalid)
}

/// A native decision artifact paired with its selected execution plan and factory.
pub struct PlannedDecisionModel<'a, F> {
    factory: &'a F,
    model: PreparedDecisionModel,
    report: ExecutionPlanReport,
    residency: LayerWeightResidency,
}

impl<F: DecisionBackendFactory> PlannedDecisionModel<'_, F> {
    /// Hardware, selected parameter sizes, plan and admission explanations.
    pub fn report(&self) -> &ExecutionPlanReport {
        &self.report
    }

    /// Consumes the same prepared weights used for planning and binds the selected residency.
    pub fn bind(
        self,
        synchronize_load: bool,
    ) -> Result<Box<dyn BoundDecisionModel>, DecisionTaskError> {
        self.factory.bind_decision(
            self.model,
            self.report.plan.device(),
            self.residency,
            synchronize_load,
        )
    }
}

impl PreparedDecisionModel {
    /// Chooses residency for this native artifact with the shared automatic planner.
    ///
    /// The workload input counts all positions in a packed decision row, including media
    /// and answer slots. Batch size reserves simultaneous rows. A finite decision generates
    /// no additional tokens, so the output-token allowance does not affect its forecast.
    /// The override sees this artifact's reader limit, prepared cache and media sources.
    /// These source choices are fixed at discovery. Overrides must be deterministic and
    /// idempotent and preserve the device, topology and decision execution contract.
    pub fn plan_retained_with_overrides<'a, F: DecisionBackendFactory + DecisionPlanningFactory>(
        self,
        planner: &AutomaticPlanner,
        factory: &'a F,
        request: &AutomaticPlanRequest,
        overrides: impl Fn(
            &ExecutionPlan,
            &ModelResourceProfile,
        ) -> Result<ExecutionPlan, AutomaticPlanningError>,
    ) -> Result<PlannedDecisionModel<'a, F>, AutomaticPlanningError> {
        if request.model_path != self.path {
            return Err(invalid(
                "decision planning request differs from the prepared artifact path",
            ));
        }
        if (self.media.visual && !cfg!(feature = "image"))
            || (self.media.audio && !cfg!(all(feature = "image", feature = "audio")))
        {
            return Err(invalid(
                "requested decision media processing is unavailable",
            ));
        }
        factory.plan_placement(&request.device, None)?;
        let retained_sources = |plan: ExecutionPlan| {
            let mut plan = plan
                .with_media_companions(self.companions.clone())
                .with_max_cached_shards(self.max_cached_shards);
            if let Some(cache) = &self.prepared_cache {
                plan = plan.with_prepared_checkpoint_cache(cache.clone());
            }
            plan
        };
        let backend = DecisionPlanning {
            factory,
            model: &self,
            mechanisms: factory
                .preparation_mechanisms(Some(&request.device))
                .preparation_capabilities(),
            source_plan: retained_sources(ExecutionPlan::fully_resident(request.device.clone())),
            workload: request.memory_workload,
        };
        let (report, resources) = planner
            .plan_retained_with_overrides(&backend, request, |candidate, resources| {
                overrides(&retained_sources(candidate.clone()), resources)
            })?
            .into_parts();
        let residency: LayerWeightResidency = execution_plan_layer_residency(
            report.plan.residency(),
            report.plan.max_cached_shards(),
            factory.residency_diagnostics(),
        )
        .map_err(invalid)?
        .into();
        // Keep optional cached units within the windows charged by the workload forecast.
        let (device, host) = resources
            .geometry
            .requirements(residency)
            .map_err(invalid)?;
        let residency = residency
            .with_component_budgets(device.required_bytes, Some(host))
            .map_err(invalid)?;
        Ok(PlannedDecisionModel {
            factory,
            model: self,
            residency,
            report,
        })
    }
}

struct DecisionPlanning<'a, F> {
    factory: &'a F,
    model: &'a PreparedDecisionModel,
    mechanisms: PreparationMechanismCapabilities,
    source_plan: ExecutionPlan,
    workload: AutomaticMemoryWorkload,
}

impl<F: BackendHardware> BackendHardware for DecisionPlanning<'_, F> {
    fn backend_id(&self) -> BackendId {
        self.factory.backend_id()
    }
    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        self.factory.discover_hardware()
    }
}

impl<F: DecisionPlanningFactory> AutomaticPlanningBackend<PreparedDecisionModel>
    for DecisionPlanning<'_, F>
{
    type Inspection = DecisionResources;
    type ModelFacts<'a>
        = &'a Self
    where
        Self: 'a;

    fn planning_inputs(&self, _: Option<&ExecutionPlan>) -> Result<&Self, AutomaticPlanningError> {
        Ok(self)
    }
}

impl<'a, F> AdmissionFacts for &'a DecisionPlanning<'_, F> {
    type Inputs = Self;
    fn from_inputs(input: Self) -> Self {
        input
    }
}

struct DecisionResources {
    format: ArtifactFormat,
    geometry: DecisionGeometry,
    full_bytes: u64,
    workload_bytes: u64,
}

impl<F: DecisionPlanningFactory> AutomaticModelPlanning<PreparedDecisionModel>
    for &DecisionPlanning<'_, F>
{
    type Artifact = DecisionResources;

    fn inspect(
        self,
        path: &Path,
    ) -> Result<(ModelResourceProfile, Self::Artifact), AutomaticPlanningError> {
        let geometry = self
            .model
            .model
            .planning_geometry(self.model.media, |unit| {
                self.factory.decision_unit_host_capacity(unit)
            })
            .map_err(invalid)?;
        let (full, _) = geometry
            .requirements(LayerWeightResidency::FullyResident)
            .map_err(invalid)?;
        let format = if path.extension().is_some_and(|ext| ext == "gguf") {
            ArtifactFormat::Gguf
        } else {
            ArtifactFormat::SafeTensors
        };
        let mut resources = ModelResourceProfile::unmeasured(path.to_owned(), format);
        resources.model_family = Some("lfm3".into());
        resources.architecture = Some("D1Model".into());
        resources.materialized_parameter_bytes =
            Observed::exact(full.required_bytes, "prepared decision parameter bindings");
        resources.pinned_parameter_bytes =
            Observed::exact(full.static_bytes, "pinned decision parameter bindings");
        let workload_bytes = geometry.workload_bytes(self.workload).map_err(invalid)?;
        Ok((
            resources,
            DecisionResources {
                format,
                geometry,
                full_bytes: full.required_bytes,
                workload_bytes,
            },
        ))
    }

    fn admit(
        self,
        artifact: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError> {
        let rejection = if self
            .source_plan
            .clone()
            .with_residency(plan.residency().clone())
            != *plan
        {
            Some("native decision planning supports residency overrides on the retained checkpoint sources".to_owned())
        } else {
            let request = oi_kit_inference_runtime::NormalizedLoadRequest::from_execution_plan(
                plan,
                self.factory.residency_diagnostics(),
                None,
            )
            .map_err(invalid)?;
            let modalities = InputModalities {
                image: self.model.media.visual,
                video: self.model.media.visual,
                audio: self.model.media.audio,
                ..InputModalities::TEXT
            };
            let admission = PreparationAdmissionRequest::new(
                LoadingProtocol::Model,
                artifact.format,
                request.preparation_policy().map_err(invalid)?,
                ArchitecturePreparationCapabilities::new(
                    false, false, false, false, false, modalities,
                ),
            )
            .with_required_input_modalities(modalities)
            .with_exact_completion(plan.required_device_capabilities().exact_completion());
            if let Err(error) = admit_preparation(admission, self.mechanisms) {
                Some(error.to_string())
            } else {
                let policy = request.weight_residency().layers();
                let (_, host) = artifact.geometry.requirements(policy).map_err(invalid)?;
                policy.offload().map_err(invalid)?.host_budget_bytes().filter(|&budget| host > budget)
                    .map(|budget| format!("decision components require {host} host bytes with a budget of {budget}"))
            }
        };
        Ok(CandidateAdmission {
            supported: rejection.is_none(),
            rejection,
        })
    }

    fn memory_peaks(
        self,
        artifact: &Self::Artifact,
        plan: &ExecutionPlan,
        hardware: &HardwareProfile,
        _: AutomaticMemoryWorkload,
    ) -> Option<CandidateMemoryPeaks> {
        let (weights, host) = artifact.geometry.requirements(residency(plan).ok()?).ok()?;
        let cpu = hardware
            .backends
            .iter()
            .filter(|b| &b.backend == plan.device().backend())
            .flat_map(|b| &b.devices)
            .any(|d| d.id == plan.device().device() && d.kind == HardwareDeviceKind::Cpu);
        let separate =
            !cpu && hardware.physical_memory_semantics == HardwareMemorySemantics::SeparateTiers;
        let device = weights
            .required_bytes
            .saturating_add(if separate { 0 } else { host });
        let phases = |weights: u64, workspace: u64| PlanningPoolPeaks {
            loading: PlanningMemoryRange {
                lower_bytes: weights,
                upper_bytes: None,
            },
            generation: PlanningMemoryRange {
                lower_bytes: weights.saturating_add(workspace),
                upper_bytes: None,
            },
        };
        Some(CandidateMemoryPeaks {
            execution: phases(device, artifact.workload_bytes),
            separate_host: separate.then(|| phases(host, 0)),
            materialized_bytes: Some(artifact.full_bytes),
            ..Default::default()
        })
    }

    fn bounded_requirement(
        self,
        artifact: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
        artifact
            .geometry
            .requirements(residency(plan)?)
            .map(|(device, _)| device)
            .map_err(invalid)
    }
}
