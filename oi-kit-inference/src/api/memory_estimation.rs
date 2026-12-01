//! Cold request memory planning composed from retained architecture selection.

use oi_kit_inference_architectures::{ModelInspectionOutcome, PreparationMechanismProvider};
use oi_kit_inference_core::{CapabilityError, MediaFeatureAvailability};
pub use oi_kit_inference_runtime::memory_estimation::*;
use oi_kit_inference_runtime::NormalizedLoadRequest;
use std::path::Path;

use oi_kit_inference_architectures::cold_memory::inspected_generation_memory_request_for_target;
pub use oi_kit_inference_architectures::cold_memory::{
    inspected_generation_memory_request, GenerationMemoryOptions, GenerationMemoryPlacement,
};

/// Inspects metadata, selects execution from cold backend facts, and estimates the request.
/// No native device or tensor is constructed and checkpoint payloads are not loaded.
pub fn inspect_generation_memory<P: PreparationMechanismProvider>(
    path: impl AsRef<Path>,
    request: &NormalizedLoadRequest,
    mechanisms: &P,
    media: MediaFeatureAvailability,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryEstimate, CapabilityError> {
    let inspection =
        oi_kit_inference_architectures::inspect_model(path, request, mechanisms, media);
    estimate_inspected_generation_memory(&inspection, options)
}

/// Estimates an already inspected selection, preserving checkpoint and mechanism choices.
/// Unknown coverage affects fit advice only; it never changes load or generation admission.
pub fn estimate_inspected_generation_memory(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryEstimate, CapabilityError> {
    let selected_embedded = inspection
        .selected()
        .is_some_and(|s| s.preparation().prediction_realization().is_some());
    let (request, mut report) = if selected_embedded {
        let capacity = inspection
            .selected()
            .unwrap()
            .preparation()
            .prediction_realization()
            .unwrap()
            .requirements()
            .strategy()
            .proposal_capacity()
            .get() as u64;
        let (request, plan) = inspected_speculative_generation_memory_plan(
            inspection, options, capacity,
            oi_kit_inference_core::generation::SpeculativeSchedulerOptions::default(),
            MemoryBytes::unknown("cold speculative sampling scratch has no backend calibration; supply an explicit sampling bound through inspected_speculative_generation_memory_plan"),
        )?;
        let estimate = oi_kit_inference_runtime::memory_forecast::estimate_speculative_memory(
            &request, &plan,
        )?;
        (request, estimate)
    } else {
        let request = inspected_generation_memory_request(inspection, options)?;
        let estimate = estimate_generation_memory(&request)?;
        (request, estimate)
    };
    if request.prefill_chunk_tokens != options.prefill_chunk_tokens {
        report.assumptions.push("selected execution does not have modeled chunked-prefill support; full-prompt workspace was used".into());
    }
    if let Some(selected) = inspection.selected() {
        if selected
            .preparation()
            .execution()
            .parallel_topology()
            .is_some()
        {
            report.uncertainties.push("rank-local persistent state and workspace are unavailable; zero persistent bytes is only the known lower contribution".into());
        }
        report.assumptions.extend(
            oi_kit_inference_architectures::memory_estimation::generation_memory_geometry(
                selected.inspection().architecture_plan(),
            )?
            .assumptions,
        );
    }
    Ok(report)
}

/// Builds a recomputable embedded startup plan from an exact cold selection.
/// Sampling scratch is a backend calibration, not a fact inferred from a family.
/// The returned target request must be estimated together with the returned plan.
pub fn inspected_speculative_generation_memory_plan(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
    max_draft_tokens: u64,
    scheduler: oi_kit_inference_core::generation::SpeculativeSchedulerOptions,
    sampling_bytes_per_vocabulary_entry: MemoryBytes,
) -> Result<
    (
        GenerationMemoryRequest,
        oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryPlan,
    ),
    CapabilityError,
> {
    use oi_kit_inference_runtime::memory_forecast::{
        EmbeddedPredictionMemoryPlan, ForecastCalibration, SpeculativeMemoryPlan,
    };
    let selected = inspection.selected().ok_or_else(|| {
        CapabilityError::Observation("embedded forecast requires a valid cold selection".into())
    })?;
    let topology = selected
        .preparation()
        .embedded_prediction_topology()
        .map_err(|e| CapabilityError::Observation(e.to_string()))?
        .ok_or_else(|| {
            CapabilityError::Observation("selection has no embedded prediction topology".into())
        })?;
    if max_draft_tokens == 0 || max_draft_tokens > topology.proposal_capacity as u64 {
        return Err(CapabilityError::InvalidConfiguration {
            field: "max_draft_tokens",
            detail: "must be positive and within the selected proposal capacity".into(),
        });
    }
    scheduler
        .validate()
        .map_err(|e| CapabilityError::Observation(e.to_string()))?;
    if sampling_bytes_per_vocabulary_entry
        .upper_bytes
        .is_some_and(|upper| upper < sampling_bytes_per_vocabulary_entry.lower_bytes)
    {
        return Err(CapabilityError::InvalidConfiguration {
            field: "sampling_bytes_per_vocabulary_entry",
            detail: "upper bound is below lower bound".into(),
        });
    }
    let mut request = inspected_generation_memory_request_for_target(inspection, options, true)?;
    request.prefill_chunk_tokens = request.input.model_positions.max(1);
    for execution in request.domains.iter_mut().flat_map(|d| &mut d.executions) {
        execution.logits = LogitsWorkspace::EveryPosition;
    }
    let calibration = ForecastCalibration {
        attention: options.attention.clone(),
        cache_update: options.cache_update,
        workspace_overlap: Some(options.workspace_overlap.clone()),
        ..Default::default()
    };
    let embedded = EmbeddedPredictionMemoryPlan::from_topology(&topology, &request, &calibration)?;
    if let Some(retention) = &mut request.parameter_conversion_retention {
        retention.refresh(
            &request
                .domains
                .iter()
                .flat_map(|d| &d.executions)
                .chain(std::iter::once(&embedded.execution))
                .filter_map(|e| e.execution_topology.as_ref())
                .collect::<Vec<_>>(),
        )?;
    }
    Ok((
        request,
        SpeculativeMemoryPlan {
            conditioned: None,
            shared_backbone: None,
            embedded: Some(embedded),
            draft: None,
            auxiliary_bytes_per_position: MemoryBytes::exact(0),
            sampling_bytes_per_vocabulary_entry,
            max_draft_tokens,
            scheduler,
            shared_allocator: true,
        },
    ))
}
