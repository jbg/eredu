//! Shared forecast calibration and loaded execution observations.

use crate::memory_estimation::*;
use oi_kit_inference_core::{
    capability::ExecutionMemoryPlacement, AvailableMemory, CapabilityError, ModelRuntime, Observed,
    StaticMemoryReport,
};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU8;

mod retention;
pub use retention::*;
mod parameter_loading;
pub use parameter_loading::ParameterLoadingMemoryProfile;
mod parameter_residency;
pub use parameter_residency::ParameterResidencyMemoryBounds;
mod loaded;
pub use loaded::*;
mod continuation;
pub use continuation::*;
mod capture;
pub use capture::{apply_capture_memory_bound, CaptureMemoryPlan};
mod speculative;
pub use speculative::*;
mod refinement;
pub use refinement::*;
mod decoding;
pub use decoding::*;

/// Portable forecast failures retain native sources and typed policy errors.
#[derive(Debug, thiserror::Error)]
pub enum GenerationForecastError {
    /// Invalid or unavailable portable geometry/accounting.
    #[error(transparent)]
    Capability(#[from] CapabilityError),
    /// The requested boundary cannot be observed without advancing execution.
    #[error("continuation forecast unavailable: {0}")]
    UnsupportedContinuation(String),
    /// Invalid resolved generation settings.
    #[error(transparent)]
    Generation(#[from] oi_kit_inference_core::generation::GenerationError),
    /// Native observation failure with its original source.
    #[error(transparent)]
    Backend(#[from] oi_kit_inference_core::BackendFailure),
}

/// Versioned planning assumptions, independently overrideable by calibrated consumers.
#[derive(Debug, Clone)]
pub struct ForecastCalibration {
    /// Selected attention scratch assumption.
    pub attention: AttentionWorkspace,
    /// Selected cache replacement overlap.
    pub cache_update: CacheUpdateWorkspace,
    /// Override the default one-set-per-layer plus 25 percent overlap envelope.
    pub workspace_overlap: Option<WorkspaceOverlap>,
    /// Graph/driver allowance in addition to allocator retention, not a process bound.
    pub graph_driver_bytes: u64,
}

impl Default for ForecastCalibration {
    fn default() -> Self {
        Self {
            attention: AttentionWorkspace::ScoreMatrixUpperBound,
            cache_update: CacheUpdateWorkspace::CopyState,
            workspace_overlap: None,
            graph_driver_bytes: 64 * 1024 * 1024,
        }
    }
}

impl ForecastCalibration {
    /// Combines observed allocator retention with the labeled driver allowance.
    pub fn allocator_overhead(&self, limit: u64, retained: u64) -> MemoryBytes {
        match limit.max(retained).checked_add(self.graph_driver_bytes) {
            Some(upper) => MemoryBytes::estimated(0, upper, format!(
                "forecast calibration v1: allocator-cache limit {limit} bytes, retained cache {retained} bytes; their maximum plus {} bytes graph/driver allowance; planning assumption, not a total-process bound", self.graph_driver_bytes)),
            None => MemoryBytes::unknown("allocator-cache and graph/driver allowance overflow"),
        }
    }

    /// Interprets placement-specific cache policy and observed occupancy once.
    pub fn allocator_overhead_from_counters(
        &self,
        limit: &Observed<u64>,
        retained: &Observed<u64>,
    ) -> MemoryBytes {
        match (limit, retained) {
            (
                Observed::Available {
                    value: limit,
                    source,
                    ..
                },
                Observed::Available {
                    value: retained, ..
                },
            ) => {
                let mut overhead = self.allocator_overhead(*limit, *retained);
                overhead.detail.push_str("; cache-limit provenance: ");
                overhead.detail.push_str(source);
                overhead
            }
            (Observed::Unavailable { reason } | Observed::Unsupported { reason }, _)
            | (_, Observed::Unavailable { reason } | Observed::Unsupported { reason }) => {
                MemoryBytes::unknown(format!("allocator overhead unavailable: {reason}"))
            }
        }
    }

    /// Projects the same calibration for a cold native allocator observation.
    pub fn allocator_overhead_from_observation(
        &self,
        observation: Option<oi_kit_inference_core::AllocatorObservation>,
    ) -> MemoryBytes {
        let Some(observation) = observation else {
            return MemoryBytes::unknown("backend allocator observation unavailable");
        };
        let limit = observation.cache_policy.map_or_else(
            || Observed::unavailable("native allocator cache policy unavailable"),
            |policy| Observed::exact(policy.limit_bytes, format!("{:?}", policy.source)),
        );
        let cache = observation.telemetry.cache_bytes.map_or_else(
            || Observed::unavailable("native allocator cache occupancy unavailable"),
            |bytes| Observed::exact(bytes, "observed native allocator-cache occupancy"),
        );
        self.allocator_overhead_from_counters(&limit, &cache)
    }

    /// Applies one shared calibration to every execution in a physical pool.
    pub fn apply(&self, request: &mut GenerationMemoryRequest) -> Result<(), CapabilityError> {
        for domain in &mut request.domains {
            for execution in &mut domain.executions {
                let layers = execution.execution_topology.as_ref().map_or_else(
                    || execution.state_layout.layer_layout().len(),
                    |topology| topology.layers.len(),
                ) as u64;
                let upper = layers
                    .checked_add(layers.div_ceil(4))
                    .ok_or(CapabilityError::ArithmeticOverflow {
                        operation: "forecast layer overlap",
                    })?
                    .max(1);
                execution.attention = self.attention.clone();
                execution.cache_update = self.cache_update;
                execution.workspace_overlap = self.workspace_overlap.clone().unwrap_or(WorkspaceOverlap {
                    upper_live_copies: Some(upper),
                    detail: "forecast calibration v1: one activation set per selected invocation layer plus 25% scratch; calibrated on SmolLM-135M Metal original/4-bit and dense LFM2.5-1.2B Metal BF16, not a universal bound".into(),
                });
            }
        }
        Ok(())
    }
}

/// Architecture-selected geometry retained at preparation, without reopening sources.
#[derive(Debug, Clone)]
pub struct LoadedMemoryGeometry {
    /// Architecture-owned selected persistent-state layout.
    pub state_layout: oi_kit_inference_core::StateMemoryLayout,
    /// Architecture workspace geometry, absent for uncovered equations.
    pub workspace: Option<WorkspaceGeometry>,
    /// Ordinary selected module topology used by generic workspace composition.
    pub execution_topology: Option<crate::execution_topology::TextExecutionTopology>,
    /// Selected native input-score attention implementation, independent of family.
    pub input_score_attention_mechanism: Option<InputScoreAttentionMechanism>,
    /// Actual selected floating-state element width.
    pub scalar_bytes: NonZeroU8,
    /// Execution-pool staging when parameters materialize during generation.
    /// A selected resident route without transfers has no staging contribution.
    pub generation_staging: Option<MemoryBytes>,
    /// Whether parameters stay resident rather than materializing during generation.
    pub fully_resident: bool,
    /// Retained architecture coverage explanations.
    pub assumptions: Vec<String>,
}

impl LoadedMemoryGeometry {
    /// Combines local immutable parameter observations with selected topology.
    pub fn apply_resident_storage(
        &mut self,
        local_unmodified_parameters: bool,
        report: Option<&crate::ResidencyReport>,
    ) {
        if self.fully_resident && local_unmodified_parameters {
            if let (Some(topology), Some(report)) = (self.execution_topology.as_mut(), report) {
                topology.projection_storage = report.projection_storage().clone();
                topology.f32_rms_normalization_gains = report.f32_rms_normalization_gains().clone();
            }
        }
    }
}

/// Native observations; portable policy performs the physical-pool accounting.
#[derive(Clone)]
pub struct LoadedMemoryProfile {
    /// Fresh allocation/binding observations from this execution's retaining
    /// owners. None means unavailable, not an empty cache. Queries never populate it.
    pub parameter_conversions: Option<Vec<crate::ResidentParameterConversion>>,
    /// Geometry retained by architecture-owned preparation.
    pub geometry: LoadedMemoryGeometry,
    /// Current model parameter residency; never inferred from process counters.
    pub parameters: StaticMemoryReport,
    /// Point-in-time observed capacity.
    pub available: AvailableMemory,
    /// Where execution and the native allocator are retained.
    pub placement: ExecutionMemoryPlacement,
    /// Current native cache policy, including an explicit unavailable observation.
    pub allocator_cache_limit: oi_kit_inference_core::Observed<u64>,
}

/// Input roots retained between consecutive decoder prefill invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefillInputRetention {
    /// Only the original token IDs are retained for a text request.
    TokenIds,
    /// Prepared decoder inputs remain live alongside the original request.
    /// Their physical backing and precision require a separate observation.
    PreparedProducts,
}

/// The selected executor's actual prefill contract for this prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForecastExecutionContract {
    /// Selected ownership of inputs between decoder prefix invocations.
    pub input_retention: PrefillInputRetention,
    /// Absent when bounded ordinary prefill is supported.
    pub full_pass_reason: Option<String>,
    /// Rows actually projected by one prefill invocation.
    pub logits: LogitsWorkspace,
}

/// Backend facts needed to forecast an already loaded request. No inference is submitted.
pub trait GenerationForecastSession<B: oi_kit_inference_core::TextGenerationBackend>:
    oi_kit_inference_core::ModelCapabilitySession<B>
{
    /// Retained full-canvas geometry and native numerical-storage envelope.
    fn refinement_memory_plan(
        _runtime: &ModelRuntime<B, Self>,
        _policy: Option<oi_kit_inference_core::refinement::RefinementPolicy>,
    ) -> Result<Option<RefinementMemoryPlan>, GenerationForecastError> {
        Ok(None)
    }
    /// Retained shared-backbone proposal geometry for the ordinary mode driver.
    /// None means invocation overlap remains unbounded in the forecast.
    fn shared_backbone_memory_profile(
        _runtime: &ModelRuntime<B, Self>,
    ) -> Result<Option<SpeculativeMemoryProfile>, GenerationForecastError> {
        Ok(None)
    }

    /// Complete ordinary capture sizing, including source creation where needed.
    /// None retains the admitted ceilings. No submission or reservation is allowed.
    fn capture_memory_projection(
        _runtime: &ModelRuntime<B, Self>,
        _capture: &oi_kit_inference_core::capture::AdmittedCapturePlan,
        _intervention: Option<&oi_kit_inference_core::intervention::AdmittedInterventionPlan>,
        _first_prediction: u64,
    ) -> Result<Option<crate::capture::CaptureUsageProjection>, GenerationForecastError> {
        Ok(None)
    }

    /// Whether capture/intervention native temporaries are completed and released
    /// before the next prediction. This excludes allocator cache, accounted for
    /// separately. The conservative default uses the cumulative retained limit.
    fn capture_transforms_complete_per_step(_runtime: &ModelRuntime<B, Self>) -> bool {
        false
    }

    /// Observes retained geometry and current native memory facts. Existing
    /// mutable state must be projected or leave the workspace upper end unknown;
    /// a continuation must never silently be treated as a fresh request.
    fn loaded_memory_profile(
        runtime: &ModelRuntime<B, Self>,
    ) -> Result<LoadedMemoryProfile, GenerationForecastError>;
    /// Reports the actual prompt and instrumentation contract without submission.
    fn forecast_execution_contract(
        runtime: &ModelRuntime<B, Self>,
        prompt: Option<&Self::Prompt>,
        instrumented: bool,
    ) -> ForecastExecutionContract;
}
