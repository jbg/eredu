//! Portable execution-plan policy derivation before backend resource realization.

use oi_kit_inference_core::{
    residency::OffloadConfig, ExecutionPlan, ResidencyPlan, WeightTransformationPlan,
};

use crate::{
    DenseDiskStreamLoadOptions, LayerwiseLoadOptions, NormalizedLoadRequest,
    NormalizedLoadRequestError, OrdinaryWeightResidency, ParallelLoadRequest,
};

pub use oi_kit_inference_core::preparation::ResidencyDiagnostics;

/// Portable load options paired with exact native placement support.
pub struct ExecutionPlanPreparation {
    /// Observations enabled for this backend.
    pub diagnostics: ResidencyDiagnostics,
    /// Explicit rank, wire and completion inputs for a distributed plan.
    pub parallel: Option<ParallelLoadRequest>,
    /// Native support for the proposed device and communication binding.
    pub native_support: Result<(), oi_kit_inference_core::AutomaticPlanningError>,
}

/// Projects portable parallel policy to the exact world assignment needed by native placement.
pub fn execution_plan_world_rank(parallel: Option<ParallelLoadRequest>) -> Option<(usize, usize)> {
    parallel.map(|request| {
        let rank = request.rank();
        (rank.world_size(), rank.global_rank())
    })
}

impl ExecutionPlanPreparation {
    /// Resolves portable policy before reporting native binding rejection.
    pub fn normalize(
        self,
        plan: &ExecutionPlan,
    ) -> Result<NormalizedLoadRequest, oi_kit_inference_core::AutomaticPlanningError> {
        let request =
            NormalizedLoadRequest::from_execution_plan(plan, self.diagnostics, self.parallel)
                .map_err(|error| {
                    oi_kit_inference_core::AutomaticPlanningError::Invalid(error.to_string())
                })?;
        self.native_support?;
        Ok(request)
    }
}

/// Portable failure deriving a load request; backend support is checked separately.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExecutionPlanLoadError {
    /// The serialized or caller-built plan violates its portable contract.
    #[error(transparent)]
    Plan(#[from] oi_kit_inference_core::ExecutionPlanError),
    /// Complete rank, wire, invocation and completion policy is required.
    #[error("single-device automatic plans require a 1x1x1 parallel topology; distributed plans require an explicit parallel load request")]
    MissingParallelRequest,
    /// The supplied parallel request does not belong to the plan's topology.
    #[error("parallel load request topology differs from the execution plan")]
    ParallelTopologyMismatch,
    /// The plan selected policy not understood by this runtime.
    #[error("unsupported execution-plan {0}")]
    Unsupported(&'static str),
    /// An invalid offload policy cannot become a load request.
    #[error(transparent)]
    Offload(#[from] oi_kit_inference_core::residency::OffloadError),
    /// Invalid ordinary or parameter-bank residency controls.
    #[error(transparent)]
    Residency(#[from] crate::WeightResidencyPolicyError),
    /// Invalid quantization, drafting, or completion controls.
    #[error(transparent)]
    Request(#[from] NormalizedLoadRequestError),
}

/// Derives the exact load-time transformation without backend capability policy.
pub fn execution_plan_quantization(
    transformation: WeightTransformationPlan,
) -> Result<Option<oi_kit_inference_core::QuantizationRequest>, ExecutionPlanLoadError> {
    use oi_kit_inference_core::QuantizationRequest;
    let request = match transformation {
        WeightTransformationPlan::PreserveCheckpoint => return Ok(None),
        WeightTransformationPlan::Affine { bits, group_size } => QuantizationRequest::Affine {
            group_size: u32::try_from(group_size).map_err(|_| {
                NormalizedLoadRequestError::Quantization(format!(
                    "group_size must be non-negative, got {group_size}"
                ))
            })?,
            bits: u8::try_from(bits).map_err(|_| {
                NormalizedLoadRequestError::Quantization(format!("bits must fit in u8, got {bits}"))
            })?,
        },
        WeightTransformationPlan::MxFp4 => QuantizationRequest::MxFp4,
        _ => return Err(ExecutionPlanLoadError::Unsupported("weight transformation")),
    };
    NormalizedLoadRequest::with_quantization(request).weight_quantization()?;
    Ok(Some(request))
}

/// Normalizes ordinary layer residency for any independently loaded parameter owner.
/// No device resources are acquired; native support remains an exact selection fact.
pub fn execution_plan_layer_residency(
    residency: &ResidencyPlan,
    max_cached_shards: usize,
    diagnostics: ResidencyDiagnostics,
) -> Result<OrdinaryWeightResidency, ExecutionPlanLoadError> {
    if max_cached_shards == 0 {
        return Err(NormalizedLoadRequestError::ZeroCachedShards.into());
    }
    match residency {
        ResidencyPlan::FullyResident => Ok(OrdinaryWeightResidency::FullyResident),
        ResidencyPlan::LayerwiseHost {
            device_layer_window,
            device_budget_bytes,
            host_budget_bytes,
        } => Ok(OrdinaryWeightResidency::LayerwiseHost(
            LayerwiseLoadOptions::new(OffloadConfig::new(
                *device_budget_bytes,
                *host_budget_bytes,
                *device_layer_window,
            )?)
            .with_max_cached_shards(max_cached_shards)
            .with_memory_sampling(diagnostics.backend_memory(), diagnostics.process_memory()),
        )),
        ResidencyPlan::DenseDiskStream {
            device_budget_bytes,
            host_budget_bytes,
            host_lookahead,
            background_queue,
        } => Ok(OrdinaryWeightResidency::DenseDiskStream(
            DenseDiskStreamLoadOptions::new(
                *device_budget_bytes,
                *host_budget_bytes,
                *host_lookahead,
                *background_queue,
            )?
            .with_max_cached_shards(max_cached_shards)
            .with_memory_sampling(diagnostics.backend_memory(), diagnostics.process_memory()),
        )),
        _ => Err(ExecutionPlanLoadError::Unsupported("residency")),
    }
}

#[cfg(test)]
mod tests;
