//! Portable execution-plan policy derivation before backend resource realization.

use oi_kit_inference_core::{
    residency::OffloadConfig, ExecutionPlan, ResidencyPlan, WeightTransformationPlan,
};

use crate::{
    DenseDiskStreamLoadOptions, LayerwiseLoadOptions, NormalizedLoadRequest,
    NormalizedLoadRequestError, OrdinaryWeightResidency, ParallelLoadRequest,
    ParameterBankLoadOptions, WeightResidency,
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

impl NormalizedLoadRequest {
    /// Derives all portable load policy from a plan and optional complete rank request.
    ///
    /// Distributed plans supply their exact rank, wire, invocation limits and completion
    /// policy explicitly because an execution plan does not contain those values. Native
    /// device identity and realized resources never enter this conversion.
    pub fn from_execution_plan(
        plan: &ExecutionPlan,
        diagnostics: ResidencyDiagnostics,
        parallel: Option<ParallelLoadRequest>,
    ) -> Result<Self, ExecutionPlanLoadError> {
        plan.validate_structure()?;
        match parallel {
            Some(parallel) if parallel.rank().topology() != *plan.topology() => {
                return Err(ExecutionPlanLoadError::ParallelTopologyMismatch);
            }
            None if !plan.topology().is_replicated() => {
                return Err(ExecutionPlanLoadError::MissingParallelRequest);
            }
            _ => {}
        }
        let ordinary = execution_plan_layer_residency(
            plan.residency(),
            plan.max_cached_shards(),
            diagnostics,
        )?;
        let residency = match plan.expert_cache() {
            Some(bank) => WeightResidency::with_independent_parameter_banks(
                ordinary,
                ParameterBankLoadOptions::new(
                    OffloadConfig::new(bank.device_budget_bytes(), bank.host_budget_bytes(), 1)?
                        .with_eviction_policy(bank.eviction_policy()),
                    bank.scratch_bytes(),
                    bank.prefill_bank_bytes(),
                )?,
            ),
            None => WeightResidency::with_layers(ordinary.layers()),
        };
        let mut request = execution_plan_quantization(plan.weight_transformation())?
            .map_or_else(Self::default, Self::with_quantization)
            .with_weight_residency(residency)
            .with_parameter_conversion_retention(plan.parameter_conversion_retention())
            .with_max_cached_shards(
                std::num::NonZeroUsize::new(plan.max_cached_shards())
                    .expect("plan structure validates a positive reader limit"),
            )
            .with_required_session_capabilities(*plan.required_session_capabilities())
            .with_prompt_cache_persistence(plan.prompt_cache_persistence())
            .with_drafting_plan(plan.drafting())?
            .with_media_companions(plan.media_companions().clone());
        if let Some(policy) = plan.prepared_checkpoint_cache() {
            request = request.with_prepared_checkpoint_cache(policy.clone());
        }
        if let Some(state) = plan.paged_state() {
            let options = crate::PagedCacheOptions::new(
                state.block_size_tokens as i32,
                state.device_bytes,
                state.host_bytes,
                1,
            )
            .map_err(|_| ExecutionPlanLoadError::Unsupported("paged-state limits"))?
            .with_full_attention(true)
            .with_persistence_retention(plan.prompt_cache_persistence());
            request = request.with_state_residency(crate::CacheResidencyPolicy::Paged(options));
        }
        if let Some(source) = plan.draft_adapter() {
            request = request.with_draft_adapter(source.clone());
        }
        if let Some(source) = plan.prediction_source() {
            request = request.with_prediction_source(source);
        }
        if let Some(parallel) = parallel {
            request = request.with_parallel_execution(parallel)?;
        }
        request.validate_model_preparation()?;
        Ok(request)
    }
}

#[cfg(test)]
mod tests;
