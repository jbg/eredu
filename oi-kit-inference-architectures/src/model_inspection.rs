//! Architecture-aware total inspection over portable artifacts and mechanism facts.

use std::path::Path;

use oi_kit_inference_core::{
    ArtifactFormat, ArtifactInspection, InspectionIssueCode, InspectionReadiness,
    InspectionSeverity, MediaFeatureAvailability, MediaProjectorRequirement, ModelInspectionReport,
};
use oi_kit_inference_runtime::{NormalizedLoadRequest, NormalizedLoadRequestError};

use crate::{
    preparation::{
        gguf_composite_artifact_plan, prepared_gguf_capabilities,
        prepared_safetensors_capabilities, ArchitectureCapabilities, GgufArtifactComposition,
        GgufMediaProjectorRequirement,
    },
    preparation_selection::{
        select_preparation, PreparationMechanismProvider, PreparationSelectionError,
    },
    prepared_sources::{prepare_model_sources, PreparedModelSources, PreparedModelSourcesError},
    processor_plan::ArtifactArchitecturePlan,
    SelectedPreparation,
};

/// A structurally inspected artifact paired with its exact neutral preparation selection.
#[derive(Debug, Clone)]
pub struct SelectedModelInspection {
    inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    preparation: SelectedPreparation,
    memory_materialization_workspace:
        oi_kit_inference_core::Observed<oi_kit_inference_core::ParameterMaterializationWorkspace>,
}

impl SelectedModelInspection {
    /// Returns the authoritative portable artifact inspection.
    pub const fn inspection(&self) -> &ArtifactInspection<ArtifactArchitecturePlan> {
        &self.inspection
    }

    /// Returns the exact selection retained from report generation.
    pub const fn preparation(&self) -> &SelectedPreparation {
        &self.preparation
    }

    /// Cold recipe and conversion buffers for request memory planning.
    pub const fn memory_materialization_workspace(
        &self,
    ) -> &oi_kit_inference_core::Observed<oi_kit_inference_core::ParameterMaterializationWorkspace>
    {
        &self.memory_materialization_workspace
    }

    /// Consumes both retained inputs for later source preparation and materialization.
    pub fn into_parts(
        self,
    ) -> (
        ArtifactInspection<ArtifactArchitecturePlan>,
        SelectedPreparation,
    ) {
        (self.inspection, self.preparation)
    }

    /// Consumes the exact retained inspection and admission into prepared
    /// sources without re-running request normalization or cold selection.
    pub fn prepare_sources(self) -> Result<PreparedModelSources, PreparedModelSourcesError> {
        let (inspection, preparation) = self.into_parts();
        let plan = oi_kit_inference_core::ModelPreparationPlan::from_retained_admission(
            inspection,
            preparation.admission(),
        )?;
        prepare_model_sources(plan, preparation)
    }
}

/// Consumes the ready selection retained by a total inspection outcome.
///
/// Non-ready reports return `Ok(None)` and perform no source construction.
pub fn prepare_inspected_model_sources(
    outcome: ModelInspectionOutcome,
) -> Result<Option<PreparedModelSources>, PreparedModelSourcesError> {
    outcome
        .into_selected()
        .map(SelectedModelInspection::prepare_sources)
        .transpose()
}

impl<P: PreparationMechanismProvider>
    oi_kit_inference_core::ExecutionPlanTargetAdmission<ArtifactArchitecturePlan>
    for oi_kit_inference_runtime::AutomaticModelFacts<P>
{
    type Preparation = SelectedPreparation;

    fn project_inspection(
        &self,
        inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    ) -> Result<
        ArtifactInspection<ArtifactArchitecturePlan>,
        oi_kit_inference_core::artifact::ArtifactError,
    > {
        crate::preparation_selection::project_text_inspection(inspection, &self.mechanisms)
    }

    fn select(
        self,
        inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
        plan: &oi_kit_inference_core::ExecutionPlan,
    ) -> Result<
        oi_kit_inference_core::ExecutionPlanTargetSelection<Self::Preparation>,
        oi_kit_inference_core::AutomaticPlanningError,
    > {
        let request = self.preparation.normalize(plan)?;
        let outcome =
            inspect_projected_model(inspection.clone(), &request, &self.mechanisms, self.media);
        let (report, selected) = outcome.into_parts();
        let selected = selected.ok_or_else(|| {
            oi_kit_inference_core::AutomaticPlanningError::Invalid(
                report
                    .issues
                    .iter()
                    .map(|issue| issue.detail.as_str())
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        })?;
        let (_, selected) = selected.into_parts();
        let policy = selected.admission().request().policy();
        let capabilities = selected.session_capabilities();
        Ok(oi_kit_inference_core::ExecutionPlanTargetSelection::new(
            policy,
            selected,
            capabilities,
            report,
        ))
    }
}

impl<M: PreparationMechanismProvider>
    oi_kit_inference_core::AutomaticModelPlanning<ArtifactArchitecturePlan>
    for oi_kit_inference_runtime::AutomaticModelFacts<M>
{
    type Artifact = ArtifactInspection<ArtifactArchitecturePlan>;

    fn inspect(
        self,
        path: &Path,
    ) -> Result<
        (oi_kit_inference_core::ModelResourceProfile, Self::Artifact),
        oi_kit_inference_core::AutomaticPlanningError,
    > {
        let request = NormalizedLoadRequest::default();
        let inspection = crate::configuration::inspect_artifact(path).map_err(|error| {
            oi_kit_inference_core::AutomaticPlanningError::Backend {
                operation: "inspect_resources",
                message: error.to_string(),
            }
        })?;
        let report =
            inspect_selected_model(inspection.clone(), &request, &self.mechanisms, self.media)
                .into_report();
        Ok((report.resources, inspection))
    }

    fn admit(
        self,
        artifact: &Self::Artifact,
        plan: &oi_kit_inference_core::ExecutionPlan,
    ) -> Result<
        oi_kit_inference_core::CandidateAdmission,
        oi_kit_inference_core::AutomaticPlanningError,
    > {
        let request = self.preparation.normalize(plan)?;
        Ok(
            crate::preparation_selection::ArchitectureLoadAdmission::new(request, self.mechanisms)
                .candidate_admission(artifact),
        )
    }

    fn bounded_requirement(
        self,
        artifact: &Self::Artifact,
        plan: &oi_kit_inference_core::ExecutionPlan,
    ) -> Result<
        oi_kit_inference_core::BoundedResidencyRequirement,
        oi_kit_inference_core::AutomaticPlanningError,
    > {
        let request = self.preparation.normalize(plan).map_err(|error| {
            oi_kit_inference_core::AutomaticPlanningError::Backend {
                operation: "bounded_residency_options",
                message: error.to_string(),
            }
        })?;
        crate::preparation_selection::ArchitectureLoadAdmission::new(request, self.mechanisms)
            .bounded_residency_requirement(artifact)
    }

    fn memory_peaks(
        self,
        artifact: &Self::Artifact,
        plan: &oi_kit_inference_core::ExecutionPlan,
        hardware: &oi_kit_inference_core::HardwareProfile,
        workload: oi_kit_inference_core::AutomaticMemoryWorkload,
    ) -> Option<oi_kit_inference_core::CandidateMemoryPeaks> {
        use oi_kit_inference_runtime::memory_estimation::{
            estimate_generation_memory, AttentionWorkspace, CacheUpdateWorkspace, MemoryBytes,
            MemoryDomain, WorkspaceOverlap,
        };
        let request = self.preparation.normalize(plan).ok()?;
        let report =
            inspect_selected_model(artifact.clone(), &request, &self.mechanisms, self.media);
        let selected = report.selected()?;
        let devices = hardware
            .backends
            .iter()
            .find(|b| &b.backend == plan.device().backend())?;
        let device = devices
            .devices
            .iter()
            .find(|device| device.id == plan.device().device())?;
        let host = device.kind == oi_kit_inference_core::HardwareDeviceKind::Cpu;
        let mut options = crate::cold_memory::GenerationMemoryOptions::for_hardware_device(
            workload.input,
            hardware,
            plan.device(),
            host,
        )
        .ok()?;
        options.batch_size = workload.batch_size;
        options.max_output_tokens = Some(workload.output_tokens);
        options.attention = AttentionWorkspace::ScoreMatrixUpperBound;
        options.cache_update = CacheUpdateWorkspace::CopyState;
        let visits = selected
            .preparation()
            .execution()
            .text_realization()
            .requirements()
            .execution_units()
            .len() as u64;
        options.workspace_overlap = WorkspaceOverlap {
            upper_live_copies: Some(visits.max(1)),
            detail: "automatic planning allows all decoder visit workspaces to overlap".into(),
        };
        // The planner reserves backend/allocator headroom in physical capacity.
        options.backend_overhead = MemoryBytes::exact(0);
        let resident = plan.expert_cache().is_none()
            && matches!(
                plan.residency(),
                oi_kit_inference_core::ResidencyPlan::FullyResident
            );
        let bytes = if resident {
            report
                .report()
                .resources
                .expert_parameter_bytes
                .value()
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        let mut peaks = oi_kit_inference_core::CandidateMemoryPeaks {
            materialized_bytes: report
                .report()
                .resources
                .materialized_parameter_bytes
                .value()
                .copied(),
            conversion_bytes: selected.memory_materialization_workspace().value().map(
                |workspace| {
                    workspace
                        .conversion_workspace_bytes
                        .max(workspace.ordinary_recipe_peak_bytes)
                        .max(workspace.expert_member_recipe_peak_bytes)
                        .max(workspace.ordinary_native_peak_bytes)
                        .max(workspace.expert_member_native_peak_bytes)
                        .max(workspace.compact_bank_bytes)
                },
            ),
            separate_host: matches!(
                options.placement,
                crate::cold_memory::GenerationMemoryPlacement::Separate { .. }
            )
            .then(Default::default),
            resident_expert_bytes: bytes,
            ..Default::default()
        };
        let forecast = crate::cold_memory::inspected_generation_memory_request(&report, &options)
            .and_then(|request| estimate_generation_memory(&request));
        if let Ok(forecast) = forecast {
            let range = |bytes: &MemoryBytes| oi_kit_inference_core::PlanningMemoryRange {
                lower_bytes: bytes.lower_bytes,
                upper_bytes: bytes.upper_bytes,
            };
            for domain in forecast.domains {
                let phases = oi_kit_inference_core::PlanningPoolPeaks {
                    loading: domain
                        .phases
                        .iter()
                        .find(|p| {
                            p.phase
                                == oi_kit_inference_runtime::memory_estimation::MemoryPhase::Loading
                        })
                        .map(|p| range(&p.total))
                        .unwrap_or_default(),
                    generation: range(&domain.generation_peak),
                };
                if matches!(domain.domain, MemoryDomain::Host) && !host {
                    peaks.separate_host = Some(phases);
                } else {
                    peaks.execution = phases;
                }
            }
        }
        if resident {
            let weights = peaks.materialized_bytes.unwrap_or(0);
            peaks.execution.loading.lower_bytes = peaks.execution.loading.lower_bytes.max(weights);
            peaks.execution.generation.lower_bytes =
                peaks.execution.generation.lower_bytes.max(weights);
        }
        Some(peaks)
    }
}

/// Total inspection result for valid, unsupported, missing, and invalid artifacts.
#[derive(Debug, Clone)]
pub struct ModelInspectionOutcome {
    report: ModelInspectionReport,
    selected: Option<SelectedModelInspection>,
}

impl ModelInspectionOutcome {
    /// Returns the stable compatibility report for every inspection outcome.
    pub const fn report(&self) -> &ModelInspectionReport {
        &self.report
    }

    /// Returns the retained exact selection only when the requested load is ready.
    pub const fn selected(&self) -> Option<&SelectedModelInspection> {
        self.selected.as_ref()
    }

    /// Consumes the outcome into its stable report.
    pub fn into_report(self) -> ModelInspectionReport {
        self.report
    }

    /// Consumes the retained selection when inspection and cold selection succeeded.
    pub fn into_selected(self) -> Option<SelectedModelInspection> {
        self.selected
    }

    /// Consumes the report and optional retained selection together.
    pub fn into_parts(self) -> (ModelInspectionReport, Option<SelectedModelInspection>) {
        (self.report, self.selected)
    }
}

/// Inspects a local SafeTensors directory or GGUF checkpoint through one neutral driver.
///
/// Missing, unsupported, and invalid artifacts are represented in the returned
/// report instead of escaping through a backend-specific error path.
pub fn inspect_model<P>(
    path: impl AsRef<Path>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
    media: MediaFeatureAvailability,
) -> ModelInspectionOutcome
where
    P: PreparationMechanismProvider,
{
    let path = path.as_ref();
    if !path.exists() {
        let format = submitted_format(path);
        let mut report = ModelInspectionReport::unverified(path, format);
        reject_artifact(
            &mut report,
            path,
            format,
            &oi_kit_inference_core::artifact::ArtifactError::MissingArtifact(path.to_owned()),
        );
        return ModelInspectionOutcome {
            report,
            selected: None,
        };
    }
    match crate::configuration::inspect_artifact(path) {
        Ok(inspection) => inspect_selected_model(inspection, request, mechanisms, media),
        Err(error) => {
            let format = submitted_format(path);
            let mut report = ModelInspectionReport::unverified(path, format);
            reject_artifact(&mut report, path, format, &error);
            ModelInspectionOutcome {
                report,
                selected: None,
            }
        }
    }
}

/// Inspects supplied immutable headers through the shared cold selection driver.
/// Primary artifact headers require no filesystem or payload access. Explicitly
/// requested companion sources receive separate header admission. No device or
/// stream is realized. Source preparation for a metadata-only primary returns
/// `ArtifactError::MetadataOnly`.
pub fn inspect_model_metadata<P: PreparationMechanismProvider>(
    metadata: &oi_kit_inference_core::artifact::ArtifactMetadata,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
    media: MediaFeatureAvailability,
) -> ModelInspectionOutcome {
    match oi_kit_inference_core::artifact::inspect_artifact_metadata(
        metadata,
        &crate::configuration::MODEL_CONFIGURATIONS,
    ) {
        Ok(inspection) => inspect_selected_model(inspection, request, mechanisms, media),
        Err(error) => {
            let path = Path::new(&metadata.provenance.source);
            let format = metadata.format();
            let mut report = ModelInspectionReport::unverified(path, format);
            report.metadata_provenance = Some(metadata.provenance.clone());
            reject_artifact(&mut report, path, format, &error);
            ModelInspectionOutcome {
                report,
                selected: None,
            }
        }
    }
}

/// Applies one normalized request and mechanism report to an admitted artifact.
///
/// `select_preparation` is invoked exactly once. Its returned admission and
/// execution selection are used both for readiness reporting and later loading.
pub fn inspect_selected_model<P>(
    inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
    media: MediaFeatureAvailability,
) -> ModelInspectionOutcome
where
    P: PreparationMechanismProvider,
{
    match crate::preparation_selection::project_text_inspection(inspection.clone(), mechanisms) {
        Ok(inspection) => inspect_projected_model(inspection, request, mechanisms, media),
        Err(error) => {
            let path = inspection.path();
            let format = inspection.format();
            let mut report = ModelInspectionReport::unverified(path, format);
            reject_artifact(&mut report, path, format, &error);
            ModelInspectionOutcome {
                report,
                selected: None,
            }
        }
    }
}

fn inspect_projected_model<P: PreparationMechanismProvider>(
    inspection: ArtifactInspection<ArtifactArchitecturePlan>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
    media: MediaFeatureAvailability,
) -> ModelInspectionOutcome {
    let descriptor = inspection.architecture_plan().architecture_descriptor();
    let capabilities = architecture_capabilities(&inspection).and_then(|capabilities| {
        let capacity = inspection
            .architecture_plan()
            .prediction_target_projection_ref()
            .map_err(|error| PreparationSelectionError::PredictionProjection(error.into()))?
            .map(|(_, extension)| {
                crate::prediction_extension::embedded_prediction_capacity(extension)
            })
            .transpose()
            .map_err(|error| PreparationSelectionError::PredictionProjection(error.into()))?
            .map_or(
                capabilities.embedded_draft_layers().unwrap_or(0),
                |capacity| capacity.get(),
            );
        Ok((capabilities, capacity))
    });
    let (capabilities, embedded_capacity) = match capabilities {
        Ok(capabilities) => capabilities,
        Err(error) => {
            let mut report =
                ModelInspectionReport::unverified(inspection.path(), inspection.format());
            report.record_artifact_inspection(&inspection);
            invalidate_architecture(&mut report, error.to_string());
            record_media(&mut report, &inspection, media);
            record_discovery(&mut report, descriptor, None, mechanisms);
            return ModelInspectionOutcome {
                report,
                selected: None,
            };
        }
    };

    match select_preparation(&inspection, request, mechanisms) {
        Ok(preparation) => {
            let inspection = preparation.retained_architecture().map_or_else(
                || inspection.clone(),
                |architecture| {
                    inspection
                        .clone()
                        .map_architecture_plan(|_| architecture.clone())
                },
            );
            let descriptor = inspection.architecture_plan().architecture_descriptor();
            let mut report = oi_kit_inference_core::assemble_portable_model_inspection(
                &inspection,
                preparation.admission(),
                if preparation.qwen4_construction().is_some()
                    || inspection.architecture_plan().model_kind() == crate::ModelKind::Lfm3Vl
                {
                    match preparation.execution().processor() {
                        Some(processor) => {
                            let modalities = processor.modalities();
                            oi_kit_inference_core::InputModalities {
                                text: modalities
                                    .contains(&oi_kit_inference_core::InputModality::Text),
                                image: modalities
                                    .contains(&oi_kit_inference_core::InputModality::Image),
                                audio: modalities
                                    .contains(&oi_kit_inference_core::InputModality::Audio),
                                video: modalities
                                    .contains(&oi_kit_inference_core::InputModality::Video),
                            }
                        }
                        None => oi_kit_inference_core::InputModalities::TEXT,
                    }
                } else {
                    inspection
                        .architecture_plan()
                        .muse_input_modalities()
                        .unwrap_or_else(|| capabilities.input_modalities())
                },
                capabilities.embedded_draft_layers(),
                safetensors_processor(&inspection, media),
            );
            report.resources.embedded_draft_capacity = oi_kit_inference_core::Observed::exact(
                embedded_capacity,
                "normalized architecture prediction contract",
            );
            record_parameter_resources(&mut report.resources, preparation.execution());
            record_rank_resources(
                &mut report.resources,
                &inspection,
                preparation.execution(),
                mechanisms,
            );
            record_gguf_media(&mut report, &inspection, media);
            record_media_companions(&mut report, &inspection);
            record_discovery(&mut report, descriptor, Some(&preparation), mechanisms);
            let memory_materialization_workspace =
                if let Some(rank) = report.resources.selected_rank.value() {
                    rank.materialization_workspace.clone()
                } else if preparation.execution().parallel_topology().is_some() {
                    oi_kit_inference_core::Observed::unavailable(
                        "rank-local conversion workspace is not projected for this architecture",
                    )
                } else {
                    let workspace = if let Some(target) = preparation.qwen4_construction() {
                        target.parameter_materialization_workspace(mechanisms)
                    } else {
                        forecast_materialization_workspace(
                            &inspection,
                            preparation.execution(),
                            mechanisms,
                        )
                    };
                    match workspace {
                        Ok(value) => oi_kit_inference_core::Observed::Available {
                            value,
                            kind: oi_kit_inference_core::ObservationKind::Conservative,
                            source: "selected checkpoint recipes and backend materialization facts"
                                .into(),
                        },
                        Err(reason) => oi_kit_inference_core::Observed::unavailable(reason),
                    }
                };
            ModelInspectionOutcome {
                report,
                selected: Some(SelectedModelInspection {
                    inspection,
                    preparation,
                    memory_materialization_workspace,
                }),
            }
        }
        Err(error) => {
            let mut report =
                ModelInspectionReport::unverified(inspection.path(), inspection.format());
            report.record_artifact_inspection(&inspection);
            report.record_architecture_capabilities(
                capabilities.input_modalities(),
                capabilities.embedded_draft_layers(),
            );
            report.resources.embedded_draft_capacity = oi_kit_inference_core::Observed::exact(
                embedded_capacity,
                "normalized architecture prediction contract",
            );
            if inspection.architecture_plan().model_kind() == crate::ModelKind::Inkling2Loop {
                match crate::artifact_preparation::source_declarations(&inspection)
                    .map_err(|error| error.to_string())
                    .and_then(|sources| {
                        sources
                            .projected_expert_bytes()
                            .map_err(|error| error.to_string())
                    }) {
                    Ok(Some(bytes)) => {
                        report.resources.expert_parameter_bytes =
                            oi_kit_inference_core::Observed::exact(
                                bytes,
                                "decoded expert projection metadata from the admitted checkpoint",
                            )
                    }
                    Err(reason) => {
                        report.resources.expert_parameter_bytes =
                            oi_kit_inference_core::Observed::unavailable(reason)
                    }
                    Ok(None) => {}
                }
            }
            reject_selection(&mut report, error);
            record_media(&mut report, &inspection, media);
            record_discovery(&mut report, descriptor, None, mechanisms);
            ModelInspectionOutcome {
                report,
                selected: None,
            }
        }
    }
}

fn record_parameter_resources(
    report: &mut oi_kit_inference_core::ModelResourceProfile,
    selected: &crate::SelectedExecution,
) {
    match selected.parameter_resources() {
        Ok(resources) => {
            let source = "unsharded selected executable tasks, including both ordinary and independently acquired parameters";
            report.materialized_parameter_bytes =
                oi_kit_inference_core::Observed::exact(resources.parameter_bytes, source);
            report.pinned_parameter_bytes =
                oi_kit_inference_core::Observed::exact(resources.pinned_bytes, source);
            report.largest_execution_group_bytes =
                oi_kit_inference_core::Observed::exact(resources.largest_unit_bytes, source);
            report.largest_adjacent_execution_groups_bytes = oi_kit_inference_core::Observed::exact(
                resources.largest_adjacent_units_bytes,
                source,
            );
            report.expert_parameter_bytes =
                oi_kit_inference_core::Observed::exact(resources.expert_bytes, source);
        }
        Err(error) => {
            let unavailable = oi_kit_inference_core::Observed::unavailable(error.to_string());
            report.materialized_parameter_bytes = unavailable.clone();
            report.pinned_parameter_bytes = unavailable.clone();
            report.largest_execution_group_bytes = unavailable.clone();
            report.largest_adjacent_execution_groups_bytes = unavailable.clone();
            report.expert_parameter_bytes = unavailable;
        }
    }
}

fn forecast_materialization_workspace(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    selected: &crate::SelectedExecution,
    mechanisms: &impl PreparationMechanismProvider,
) -> Result<oi_kit_inference_core::ParameterMaterializationWorkspace, String> {
    let (catalog, scratch) = crate::replicated_text::artifact::materialization_catalog(inspection)
        .map_err(|error| error.to_string())?;
    let mut workspace =
        selected.parameter_materialization_workspace(catalog.as_ref(), mechanisms)?;
    let peak = match selected.routed_realization().map(|r| r.bank_residency()) {
        Some(oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(_)) => {
            &mut workspace.expert_member_native_peak_bytes
        }
        _ => &mut workspace.ordinary_native_peak_bytes,
    };
    *peak = peak
        .checked_add(scratch)
        .ok_or("expert source workspace overflow")?;
    Ok(workspace)
}

fn record_rank_resources(
    report: &mut oi_kit_inference_core::ModelResourceProfile,
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    selected: &crate::SelectedExecution,
    mechanisms: &impl PreparationMechanismProvider,
) {
    let plan = inspection.architecture_plan();
    if !matches!(
        plan.model_kind(),
        crate::ModelKind::K2Horizon
            | crate::ModelKind::NemotronLabsDiffusion
            | crate::ModelKind::MuseGlimmer
            | crate::ModelKind::MuseSpark
    ) {
        return;
    }
    let project = || -> Result<oi_kit_inference_core::SelectedRankResourceProfile, String> {
        let resources = match selected.partition_parameter_resources()? {
            Some((resources, _)) => resources,
            None => selected.parameter_resources().map_err(|e| e.to_string())?,
        };
        let cache_bytes_per_position = selected.rank_attention_cache_bytes_per_position()?;
        let workspace = forecast_materialization_workspace(inspection, selected, mechanisms);
        Ok(oi_kit_inference_core::SelectedRankResourceProfile {
            topology: selected.parallel_topology(),
            materialized_parameter_bytes: resources.parameter_bytes,
            pinned_parameter_bytes: resources.pinned_bytes,
            largest_execution_group_bytes: resources.largest_unit_bytes,
            largest_adjacent_execution_groups_bytes: resources.largest_adjacent_units_bytes,
            expert_parameter_bytes: resources.expert_bytes,
            cache_bytes_per_position,
            materialization_workspace: match workspace {
                Ok(value) => oi_kit_inference_core::Observed::Available {
                    value,
                    kind: oi_kit_inference_core::ObservationKind::Conservative,
                    source: "live source-recipe values and bounded compact-bank assembly".into(),
                },
                Err(error) => oi_kit_inference_core::Observed::unavailable(error),
            },
        })
    };
    report.selected_rank = match project() {
        Ok(resources) => oi_kit_inference_core::Observed::exact(
            resources,
            "selected physical parameter topology and rank-local head ownership",
        ),
        Err(error) => oi_kit_inference_core::Observed::unavailable(error),
    };
}

fn record_discovery(
    report: &mut ModelInspectionReport,
    descriptor: oi_kit_inference_core::ArchitectureDescriptor,
    selected: Option<&SelectedPreparation>,
    mechanisms: &impl PreparationMechanismProvider,
) {
    report.observation_support = Some(oi_kit_inference_runtime::inspection::observation_support(
        &descriptor.observations,
        oi_kit_inference_runtime::inspection::ObservationExecutionContext {
            selected: selected.is_some(),
            activation_inspection: selected
                .is_some_and(|s| s.session_capabilities().activation_inspection()),
            prediction_inspection: false,
            partitioned: selected.is_some_and(|s| s.execution().parallel_topology().is_some()),
            mechanisms: mechanisms.observation_mechanisms(),
        },
    ));
    report.architecture_descriptor = Some(descriptor);
    if let Some(support) = &mut report.observation_support {
        support.capture = mechanisms.capture_capabilities();
    }
}

fn submitted_format(path: &Path) -> ArtifactFormat {
    if path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
    {
        ArtifactFormat::Gguf
    } else {
        ArtifactFormat::SafeTensors
    }
}

fn architecture_capabilities(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
) -> Result<ArchitectureCapabilities, PreparationSelectionError> {
    match inspection.format() {
        ArtifactFormat::SafeTensors => prepared_safetensors_capabilities(
            inspection
                .architecture_plan()
                .safetensors_architecture()
                .ok_or(PreparationSelectionError::MissingArchitecturePlan {
                    format: ArtifactFormat::SafeTensors,
                })?,
        )
        .map_err(Into::into),
        ArtifactFormat::Gguf => inspection
            .architecture_plan()
            .gguf_plan()
            .map(prepared_gguf_capabilities)
            .ok_or(PreparationSelectionError::MissingArchitecturePlan {
                format: ArtifactFormat::Gguf,
            }),
        format => Err(PreparationSelectionError::MissingArchitecturePlan { format }),
    }
}

fn safetensors_processor(
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    media: MediaFeatureAvailability,
) -> Option<(bool, MediaFeatureAvailability)> {
    (inspection.format() == ArtifactFormat::SafeTensors)
        .then(|| (inspection.architecture_plan().has_processor(), media))
}

fn record_media(
    report: &mut ModelInspectionReport,
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    media: MediaFeatureAvailability,
) {
    record_media_companions(report, inspection);
    match inspection.format() {
        ArtifactFormat::SafeTensors => oi_kit_inference_core::record_processor_inspection(
            report,
            inspection.architecture_plan().has_processor(),
            media,
        ),
        ArtifactFormat::Gguf => record_gguf_media(report, inspection, media),
        _ => {}
    }
}

fn record_media_companions(
    report: &mut ModelInspectionReport,
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
) {
    for missing in inspection.architecture_plan().missing_media_companions() {
        report.issue(
            InspectionIssueCode::MissingMediaCompanion,
            InspectionSeverity::Info,
            missing.to_string(),
            None,
        );
    }
}

fn record_gguf_media(
    report: &mut ModelInspectionReport,
    inspection: &ArtifactInspection<ArtifactArchitecturePlan>,
    media: MediaFeatureAvailability,
) {
    if inspection.format() != ArtifactFormat::Gguf {
        return;
    }
    let Some(architecture) = inspection.architecture_plan().gguf_architecture() else {
        return;
    };
    let plan = if inspection.architecture_plan().model_kind() == crate::ModelKind::Lfm3Vl {
        crate::preparation::LFM3_VL_GGUF_COMPOSITION
    } else {
        gguf_composite_artifact_plan(architecture)
    };
    let requirement = match plan.media_projector_requirement() {
        GgufMediaProjectorRequirement::NotApplicable => MediaProjectorRequirement::NotApplicable,
        GgufMediaProjectorRequirement::Optional => MediaProjectorRequirement::Optional,
        GgufMediaProjectorRequirement::Required => MediaProjectorRequirement::Required,
    };
    // Explicit component sources can satisfy media without a sibling GGUF.
    // Their retained configuration/processor is the authority for coverage.
    if !inspection.architecture_plan().media_companions().is_empty() {
        if let Some(modalities) = inspection.architecture_plan().muse_input_modalities() {
            report.expected_modalities =
                oi_kit_inference_core::inspection::artifact_modalities(modalities);
            oi_kit_inference_core::record_processor_inspection(
                report,
                inspection.architecture_plan().has_processor(),
                media,
            );
            return;
        }
    }
    let projector = inspection
        .validated_gguf()
        .and_then(|validated| {
            validated.companion(&oi_kit_inference_core::ArtifactCompanionRole::MediaProjector)
        })
        .map(|companion| companion.path().to_owned());
    let composition = if oi_kit_inference_core::record_media_projector_inspection(
        report,
        inspection.path(),
        requirement,
        projector,
    ) {
        GgufArtifactComposition::ValidatedMediaProjector
    } else {
        GgufArtifactComposition::ModelOnly
    };
    report.expected_modalities = oi_kit_inference_core::inspection::artifact_modalities(
        inspection
            .architecture_plan()
            .muse_input_modalities()
            .unwrap_or_else(|| plan.input_modalities(composition)),
    );
    if composition == GgufArtifactComposition::ValidatedMediaProjector {
        report.multimodal =
            oi_kit_inference_core::media_feature_readiness(&report.expected_modalities, media);
    }
}

fn reject_artifact(
    report: &mut ModelInspectionReport,
    path: &Path,
    format: ArtifactFormat,
    error: &oi_kit_inference_core::artifact::ArtifactError,
) {
    use oi_kit_inference_core::artifact::ArtifactError;

    if matches!(error, ArtifactError::MissingArtifact(_))
        || matches!(error, ArtifactError::Io(io) if io.kind() == std::io::ErrorKind::NotFound)
    {
        report.container = InspectionReadiness::Missing;
        report.architecture_support = InspectionReadiness::Unverified;
        report.structural_binding = InspectionReadiness::Missing;
        report.model_loadability = InspectionReadiness::Missing;
        report.requested_load = InspectionReadiness::Missing;
        report.issue(
            InspectionIssueCode::MissingCheckpointShard,
            InspectionSeverity::Error,
            error.to_string(),
            Some(path.to_owned()),
        );
        return;
    }
    if let ArtifactError::UnsupportedContainer(_) = error {
        report.container = InspectionReadiness::Unsupported;
        report.architecture_support = InspectionReadiness::Unverified;
        report.structural_binding = InspectionReadiness::Unsupported;
        report.model_loadability = InspectionReadiness::Unsupported;
        report.requested_load = InspectionReadiness::Unsupported;
        report.issue(
            InspectionIssueCode::InvalidContainer,
            InspectionSeverity::Error,
            error.to_string(),
            Some(path.to_owned()),
        );
        return;
    }
    if format == ArtifactFormat::SafeTensors {
        reject_safetensors_artifact(report, path, error);
    } else {
        oi_kit_inference_core::reject_portable_artifact_inspection(report, path, error);
    }
}

fn reject_safetensors_artifact(
    report: &mut ModelInspectionReport,
    path: &Path,
    error: &oi_kit_inference_core::artifact::ArtifactError,
) {
    use oi_kit_inference_core::artifact::ArtifactError;

    let invalid_plan = matches!(error, ArtifactError::InvalidArchitecturePlan(_));
    let (code, container, architecture) = match error {
        ArtifactError::UnsupportedModelType(_) => (
            InspectionIssueCode::UnsupportedArchitecture,
            InspectionReadiness::Ready,
            InspectionReadiness::Unsupported,
        ),
        ArtifactError::SafetensorsShards(
            oi_kit_inference_checkpoint::safetensors::SafetensorsShardError::MissingShard {
                ..
            },
        ) => (
            InspectionIssueCode::MissingCheckpointShard,
            InspectionReadiness::Missing,
            InspectionReadiness::Unverified,
        ),
        ArtifactError::Json(_) => (
            InspectionIssueCode::InvalidConfiguration,
            InspectionReadiness::Invalid,
            InspectionReadiness::Invalid,
        ),
        ArtifactError::InvalidArchitecturePlan(_) => (
            InspectionIssueCode::InvalidConfiguration,
            InspectionReadiness::Ready,
            InspectionReadiness::Invalid,
        ),
        ArtifactError::DuplicateTensor(_)
        | ArtifactError::SafetensorsShards(_)
        | ArtifactError::Catalog(_) => (
            InspectionIssueCode::InvalidContainer,
            InspectionReadiness::Invalid,
            InspectionReadiness::Unverified,
        ),
        _ => (
            InspectionIssueCode::InvalidContainer,
            InspectionReadiness::Invalid,
            InspectionReadiness::Invalid,
        ),
    };
    report.container = container;
    report.architecture_support = architecture;
    report.structural_binding = if invalid_plan {
        InspectionReadiness::Invalid
    } else {
        container
    };
    report.multimodal = if invalid_plan {
        InspectionReadiness::Invalid
    } else {
        InspectionReadiness::Unverified
    };
    report.model_loadability = if architecture == InspectionReadiness::Unsupported {
        InspectionReadiness::Unsupported
    } else if container == InspectionReadiness::Missing {
        InspectionReadiness::Missing
    } else {
        InspectionReadiness::Invalid
    };
    report.requested_load = report.model_loadability;
    report.issue(
        code,
        InspectionSeverity::Error,
        error.to_string(),
        Some(path.to_owned()),
    );
}

fn reject_selection(report: &mut ModelInspectionReport, error: PreparationSelectionError) {
    if let PreparationSelectionError::Admission(admission) = error {
        report.reject_preparation_admission(admission);
        return;
    }
    let invalid = matches!(
        error,
        PreparationSelectionError::ArchitectureCapabilities(_)
            | PreparationSelectionError::MissingArchitecturePlan { .. }
            | PreparationSelectionError::PredictionProjection(_)
    );
    if invalid {
        invalidate_architecture(report, error.to_string());
        return;
    }
    report.preparation_admission = None;
    report.requested_load = InspectionReadiness::Unsupported;
    let code = match &error {
        PreparationSelectionError::Request(NormalizedLoadRequestError::Quantization(_)) => {
            InspectionIssueCode::UnsupportedQuantizationRequest
        }
        PreparationSelectionError::Request(_)
        | PreparationSelectionError::PartitionedAdmission(_)
        | PreparationSelectionError::PartitionedMechanisms(_)
        | PreparationSelectionError::UnsupportedProductionRoute { .. } => {
            InspectionIssueCode::UnsupportedParallelTopology
        }
        PreparationSelectionError::Processor(_) | PreparationSelectionError::MissingProcessor => {
            InspectionIssueCode::MissingProcessor
        }
        _ => InspectionIssueCode::UnsupportedArchitecture,
    };
    report.issue(
        code,
        InspectionSeverity::Error,
        error.to_string(),
        Some(report.path.clone()),
    );
}

fn invalidate_architecture(report: &mut ModelInspectionReport, detail: String) {
    report.architecture_support = InspectionReadiness::Invalid;
    report.structural_binding = InspectionReadiness::Invalid;
    report.model_loadability = InspectionReadiness::Invalid;
    report.requested_load = InspectionReadiness::Invalid;
    report.preparation_admission = None;
    report.issue(
        InspectionIssueCode::InvalidConfiguration,
        InspectionSeverity::Error,
        detail,
        Some(report.path.clone()),
    );
}

pub use oi_kit_inference_runtime::BackendInspection;
