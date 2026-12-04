//! Portable composition of native residency facts and request calibration.
use super::*;
use oi_kit_inference_core::{InputTokenCount, Observed};
fn observed(value: &Observed<u64>) -> Option<u64> {
    value.value().copied()
}
fn failure(error: impl std::fmt::Display) -> GenerationForecastError {
    CapabilityError::Observation(error.to_string()).into()
}
fn chunk_tokens(policy: oi_kit_inference_core::PrefillChunkPolicy, positions: u64) -> u64 {
    match policy {
        oi_kit_inference_core::PrefillChunkPolicy::Unchunked => positions.max(1),
        bounded => bounded.unresolved_limit().get() as u64,
    }
}
/// Application comparisons and optional calibration overrides. Missing available
/// bytes are filled from backend observations, never from installed capacity.
#[derive(Debug, Clone, Default)]
pub struct GenerationForecastOptions {
    /// Execution-pool budget and reserve.
    pub budget: MemoryBudget,
    /// Independent host budget for a discrete accelerator.
    pub host_budget: MemoryBudget,
    /// Overrides the observed allocator plus graph/driver allowance.
    pub backend_overhead: Option<MemoryBytes>,
    /// Shared, labeled planning assumptions.
    pub calibration: ForecastCalibration,
}

impl GenerationForecastOptions {
    pub(super) fn pool_budget(
        &self,
        available: &AvailableMemory,
        domain: &MemoryDomain,
        executes: bool,
    ) -> MemoryBudget {
        let mut budget = if executes {
            self.budget.clone()
        } else {
            self.host_budget.clone()
        };
        budget.fill_observed_headroom(available, domain);
        budget
    }
}

/// Returns the observed pinned allocation and the resident baseline for this pool.
pub(super) fn host_transfer_baseline(
    domain: &MemoryDomain,
    observed: &Observed<u64>,
    parameters: u64,
) -> Result<(u64, u64), CapabilityError> {
    let pinned = match domain {
        MemoryDomain::Device(_) => 0,
        MemoryDomain::Host | MemoryDomain::Unified => observed.value().copied().unwrap_or(0),
    };
    let baseline = parameters
        .checked_add(pinned)
        .ok_or(CapabilityError::ArithmeticOverflow {
            operation: "resident parameters plus pinned host buffers",
        })?;
    Ok((pinned, baseline))
}

/// Composes loaded request geometry and native residency without allocation or execution.
pub fn loaded_generation_request(
    profile: LoadedMemoryProfile,
    input: InputTokenCount,
    output: u64,
    prefill: oi_kit_inference_core::PrefillChunkPolicy,
    contract: ForecastExecutionContract,
    options: &GenerationForecastOptions,
) -> Result<(GenerationMemoryRequest, Vec<String>), GenerationForecastError> {
    let (execution_domain, placements) =
        static_parameter_placement(&profile.parameters, &profile.placement, None)?;
    let mut geometry = profile.geometry;
    let retention_reports = profile.parameters.parameter_conversion_retention.value();
    if let Some(reports) = retention_reports {
        if let Some(conversions) = &profile.parameter_conversions {
            let cached =
                crate::residency::conversion_payload_bytes(conversions).map_err(failure)?;
            if observed(&profile.parameters.current_device_resident_bytes)
                .is_some_and(|n| cached > n)
            {
                return Err(failure("conversion backing exceeds resident parameters"));
            }
            if let Some(topology) = &mut geometry.execution_topology {
                let reused =
                    super::retention::credit_topology(topology, conversions, Some(reports))?;
                geometry.assumptions.push(format!("{reused} bytes of exact scoped retained conversion bindings replace future conversion work; retained payload remains in resident parameters."));
            }
        }
    } else if let Some(cached) =
        observed(&profile.parameters.current_device_parameter_conversion_bytes)
    {
        if observed(&profile.parameters.current_device_resident_bytes)
            .is_some_and(|resident| cached > resident)
        {
            return Err(failure(
                "parameter conversions exceed the declared device residency",
            ));
        }
        if let Some(potential) = geometry
            .execution_topology
            .as_mut()
            .and_then(|g| g.selected_parameter_promotion_bytes.as_mut())
        {
            *potential = potential.saturating_sub(cached);
        }
        if let Some(potential) = geometry
            .workspace
            .as_mut()
            .and_then(|g| g.mixed_precision_parameter_bytes.as_mut())
        {
            // These retained conversions are already in the parameter baseline.
            // Keep Some(0) when complete: mixed-width activation/state promotion
            // still applies even when no further parameter conversion is needed.
            let reused = (*potential).min(cached);
            *potential -= reused;
            if reused != 0 {
                geometry.assumptions.push(format!("{reused} bytes of resident F32 parameter conversions are reused; only uncached conversions remain in workspace."));
            }
        }
    }
    let overhead = options.backend_overhead.clone().unwrap_or_else(|| {
        options.calibration.allocator_overhead_from_counters(
            &profile.allocator_cache_limit,
            &profile.parameters.backend_allocator_cache_bytes,
        )
    });
    let mut executions = vec![ExecutionMemoryPlan {
        execution_topology: geometry.execution_topology,
        input_score_attention_mechanism: geometry.input_score_attention_mechanism,
        state_layout: geometry.state_layout,
        workspace: geometry.workspace,
        attention: AttentionWorkspace::Unknown,
        cache_update: CacheUpdateWorkspace::Unknown,
        logits: contract.logits,
        workspace_overlap: WorkspaceOverlap::unknown(),
    }];
    let mut domains = Vec::with_capacity(placements.len());
    for (domain, mut parameters) in placements {
        let executes = domain == execution_domain;
        let (pinned_host_bytes, already_resident_bytes) = host_transfer_baseline(
            &domain,
            &profile.parameters.backend_pinned_host_bytes,
            parameters.lower_bytes,
        )?;
        if !geometry.fully_resident {
            parameters.upper_bytes = observed(&profile.parameters.logical_parameter_bytes)
                .and_then(|bytes| bytes.checked_mul(2))
                .map(|n| n.max(parameters.lower_bytes));
            parameters.detail =
                "current residency through possible host/device parameter copies".into();
        }
        let budget = options.pool_budget(&profile.available, &domain, executes);
        let token_bytes =
            input
                .text_tokens
                .checked_mul(4)
                .ok_or(CapabilityError::ArithmeticOverflow {
                    operation: "retained prompt bytes",
                })?;
        let retained_input = if input.model_positions != input.text_tokens
            || contract.input_retention == PrefillInputRetention::PreparedProducts
        {
            let mut retained = MemoryBytes::unknown(
                "prepared input retention, backing precision, and transformations are not fully projected; lower end includes token IDs",
            );
            retained.lower_bytes = token_bytes;
            retained
        } else {
            MemoryBytes::exact(token_bytes)
        };
        domains.push(DomainMemoryPlan {
            pinned_host_bytes,
            domain,
            resident_parameters: parameters,
            already_resident_bytes,
            retained_input,
            staging: match &geometry.generation_staging {
                None => MemoryBytes::exact(0),
                Some(staging) if executes => staging.clone(),
                Some(_) => MemoryBytes::unknown(
                    "host-side transfer and materialization scratch is not separately attributed",
                ),
            },
            backend_overhead: if executes {
                overhead.clone()
            } else {
                MemoryBytes::exact(0)
            },
            loading_peak: MemoryBytes::exact(0),
            executions: if executes {
                std::mem::take(&mut executions)
            } else {
                vec![]
            },
            budget,
        });
    }
    let requested_chunk_tokens = chunk_tokens(prefill, input.model_positions);
    let mut request = GenerationMemoryRequest {
        parameter_conversion_retention: retention_reports
            .map(|reports| {
                ConversionRetentionMemoryPlan::observe(
                    reports,
                    profile.parameter_conversions,
                    &domains
                        .iter()
                        .flat_map(|domain| &domain.executions)
                        .filter_map(|execution| execution.execution_topology.as_ref())
                        .collect::<Vec<_>>(),
                )
            })
            .transpose()?,
        input,
        max_output_tokens: Some(output),
        forecast_output_tokens: output,
        batch_size: 1,
        prefill_chunk_tokens: if contract.full_pass_reason.is_some() {
            input.model_positions.max(1)
        } else {
            requested_chunk_tokens
        },
        scalar_bytes: geometry.scalar_bytes,
        domains,
    };
    options.calibration.apply(&mut request)?;
    Ok((request, geometry.assumptions))
}
