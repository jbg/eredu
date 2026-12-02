//! Request memory projection shared by automatic loading and cold forecasts.
use crate::ModelInspectionOutcome;
use oi_kit_inference_core::{
    CapabilityError, DevicePlan, HardwareMemorySemantics, HardwareProfile, InputTokenCount,
    Observed,
};
use oi_kit_inference_runtime::{
    memory_estimation::*,
    memory_forecast::{ForecastCalibration, GenerationForecastError},
    BackendInspection, LayerWeightResidency,
};

/// Physical capacities used by the selected backend.
#[derive(Debug, Clone)]
pub enum GenerationMemoryPlacement {
    /// Host and device allocations consume one shared physical capacity.
    Unified,
    /// Execution is entirely in host memory.
    Host,
    /// Physical capacity relationship is unavailable; fit remains indeterminate.
    Unknown,
    /// Host and the named execution device have distinct capacities.
    Separate {
        /// Stable device label.
        device: String,
    },
}

/// Request geometry and explicitly supplied backend estimation assumptions.
#[derive(Debug, Clone)]
pub struct GenerationMemoryOptions {
    /// Exact text and prepared-media position count.
    pub input: InputTokenCount,
    /// Output allowance; `None` uses a labeled forecast horizon.
    pub max_output_tokens: Option<u64>,
    /// Horizon used only when output length is unspecified.
    pub forecast_output_tokens: u64,
    /// Concurrent sequences in this request.
    pub batch_size: u64,
    /// Maximum positions submitted by one prefill invocation.
    pub prefill_chunk_tokens: u64,
    /// Legacy hint, ignored: cold selection now determines prefix support.
    #[deprecated(
        note = "cold prefix support is derived from SelectedPreparation::prefill_chunking_support"
    )]
    pub chunked_prefill_supported: bool,
    /// Physical backing relationship reported by the backend.
    pub placement: GenerationMemoryPlacement,
    /// Selected attention mechanism or an explicit conservative assumption.
    pub attention: AttentionWorkspace,
    /// Simultaneously retained activation workspaces, including lazy graph overlap.
    pub workspace_overlap: WorkspaceOverlap,
    /// Cache-update mechanism or an explicit conservative assumption.
    pub cache_update: CacheUpdateWorkspace,
    /// Actual prefill output contract.
    pub logits: LogitsWorkspace,
    /// Native allocator, graph and driver overhead allowance.
    pub backend_overhead: MemoryBytes,
    /// Execution-domain capacity and uncertainty reserve.
    pub budget: MemoryBudget,
    /// Host capacity, used only for separate host/device memory.
    pub host_budget: MemoryBudget,
    /// Already-resident bytes included in this forecast's execution-domain costs.
    /// Leave zero for a model that has not been loaded. On unified memory count
    /// host/device parameter backing once: host + device - known shared bytes,
    /// or `max(host, device)` when overlap is unknown. Use
    /// [`static_parameter_placement`]'s lower end, not RSS or global allocator
    /// counters. For separate host/device domains this field applies only to
    /// the device; use explicit domain plans or a loaded-model forecast for
    /// independently resident host bytes. This reduces additional-memory demand
    /// against observed availability, never the total application-budget demand.
    pub already_resident_bytes: u64,
    /// Additional retained prepared input, excluding token IDs counted below.
    pub retained_input: MemoryBytes,
}

impl GenerationMemoryOptions {
    /// Derives physical placement and point-in-time availability from an exact
    /// backend/device observation. This pure constructor performs no discovery.
    ///
    /// `host_execution` is a backend-supplied fact about the selected device;
    /// opaque device identifiers and family names are not interpreted here.
    /// Missing capacity stays unknown, including when installed capacity is
    /// known. Application limits/reserves remain unset and overhead remains
    /// unknown. An absent or unavailable backend/device is a typed error.
    pub fn for_hardware_device(
        input: InputTokenCount,
        hardware: &HardwareProfile,
        device: &DevicePlan,
        host_execution: bool,
    ) -> Result<Self, CapabilityError> {
        let backend = hardware
            .backends
            .iter()
            .find(|backend| &backend.backend == device.backend() && backend.available)
            .ok_or_else(|| CapabilityError::InvalidConfiguration {
                field: "hardware.backend",
                detail: format!(
                    "selected backend {} is absent or unavailable",
                    device.backend()
                ),
            })?;
        let selected = backend
            .devices
            .iter()
            .find(|candidate| candidate.id == device.device())
            .ok_or_else(|| CapabilityError::InvalidConfiguration {
                field: "hardware.device",
                detail: format!(
                    "device {} was not discovered for backend {}",
                    device.device(),
                    device.backend()
                ),
            })?;
        let placement = if host_execution {
            GenerationMemoryPlacement::Host
        } else {
            match hardware.physical_memory_semantics {
                HardwareMemorySemantics::Unified => GenerationMemoryPlacement::Unified,
                HardwareMemorySemantics::SeparateTiers => GenerationMemoryPlacement::Separate {
                    device: selected.id.clone(),
                },
                HardwareMemorySemantics::Unknown => GenerationMemoryPlacement::Unknown,
            }
        };
        let available = match placement {
            GenerationMemoryPlacement::Host | GenerationMemoryPlacement::Unified => {
                hardware.available_memory_bytes.value().copied()
            }
            GenerationMemoryPlacement::Separate { .. } => {
                selected.available_memory_bytes.value().copied()
            }
            GenerationMemoryPlacement::Unknown => None,
        };
        let mut options = Self::new(input, placement);
        options.budget.available_bytes = available;
        options.host_budget.available_bytes = hardware.available_memory_bytes.value().copied();
        Ok(options)
    }

    /// Creates an estimate with explicit unknown backend mechanisms and overhead.
    /// `Self::for_hardware_device` derives placement and available capacities
    /// from supplied observations. `Self::for_backend_device` also observes
    /// the selected backend and samples allocator overhead.
    #[allow(deprecated)]
    pub fn new(input: InputTokenCount, placement: GenerationMemoryPlacement) -> Self {
        Self {
            input,
            max_output_tokens: None,
            forecast_output_tokens: 256,
            batch_size: 1,
            prefill_chunk_tokens: 512,
            chunked_prefill_supported: false,
            placement,
            attention: AttentionWorkspace::Unknown,
            workspace_overlap: WorkspaceOverlap {
                upper_live_copies: None,
                detail: "backend lazy activation overlap has not been calibrated".into(),
            },
            cache_update: CacheUpdateWorkspace::Unknown,
            logits: LogitsWorkspace::EveryPosition,
            backend_overhead: MemoryBytes::unknown(
                "backend allocator and graph overhead has not been calibrated",
            ),
            budget: MemoryBudget::default(),
            host_budget: MemoryBudget::default(),
            already_resident_bytes: 0,
            retained_input: MemoryBytes::exact(0),
        }
    }
}

fn add(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_add(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "cold memory projection",
    })
}
fn mul(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_mul(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "cold memory projection",
    })
}
fn observed_bytes(value: &Observed<u64>) -> MemoryBytes {
    match value {
        Observed::Available { value, .. } => MemoryBytes::exact(*value),
        Observed::Unavailable { reason } | Observed::Unsupported { reason } => {
            MemoryBytes::unknown(reason)
        }
    }
}

/// Builds a reusable request so applications can recompute supported chunk candidates.
pub fn inspected_generation_memory_request(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    inspected_generation_memory_request_for_target(inspection, options, false)
}

/// Projects the target request, with optional embedded-prediction geometry.
pub fn inspected_generation_memory_request_for_target(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
    embedded_target: bool,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let selected = inspection.selected().ok_or_else(|| CapabilityError::Observation("memory estimation requires a valid cold execution selection; inspect model issues for the admission failure".into()))?;
    let execution = selected.preparation().execution();
    let text = execution.text_realization();
    let geometry = crate::memory_estimation::selected_generation_memory_geometry(
        selected.inspection().architecture_plan(),
        execution,
    )?;
    let scalar_bytes = geometry.scalar_bytes;
    let resources = &inspection.report().resources;
    let partitioned = execution.parallel_topology().is_some();
    let mut workspace = geometry.workspace;
    let mut execution_topology = geometry.execution_topology;
    let state_layout = geometry.state_layout;
    if selected.preparation().prediction_realization().is_some() && !embedded_target {
        workspace = None;
        execution_topology = None;
    }
    let total = if partitioned {
        resources
            .selected_rank
            .value()
            .map(|rank| rank.materialized_parameter_bytes)
    } else {
        resources.materialized_parameter_bytes.value().copied()
    };
    let independent =
        execution
            .routed_realization()
            .and_then(|routed| match routed.bank_residency() {
                oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(cache)
                    if !partitioned =>
                {
                    Some((routed, cache))
                }
                _ => None,
            });
    let cache = independent.map(|(_, cache)| cache);
    let cached_experts = independent
        .map(|(routed, _)| {
            routed
                .banks()
                .values()
                .flat_map(|bank| bank.addressable_members())
                .try_fold(0, |bytes, member| add(bytes, member.selected_bytes()))
        })
        .transpose()?;
    let ordinary_total = match (total, cached_experts) {
        (Some(total), Some(experts)) => total.checked_sub(experts),
        (total, None) => total,
        _ => None,
    };
    let pinned = resources.pinned_parameter_bytes.value().copied();
    let group = resources.largest_execution_group_bytes.value().copied();
    let mut host_parameters = 0;
    let mut resident_parameters = if partitioned || cache.is_some() {
        ordinary_total.map_or_else(
            || MemoryBytes::unknown("selected ordinary materialized parameters are unavailable"),
            MemoryBytes::exact,
        )
    } else {
        observed_bytes(&resources.materialized_parameter_bytes)
    };
    match (text.residency(), ordinary_total, pinned, group) {
        (LayerWeightResidency::FullyResident, _, _, _) => {}
        (LayerWeightResidency::LayerwiseHost(load), Some(total), Some(pinned), Some(group))
            if !partitioned =>
        {
            host_parameters = total.saturating_sub(pinned);
            let window = mul(
                group,
                u64::try_from(load.offload().prefetch_depth()).map_err(|_| {
                    CapabilityError::ArithmeticOverflow {
                        operation: "prefetch depth",
                    }
                })?,
            )?;
            let upper = add(pinned, window.min(host_parameters))?;
            resident_parameters = MemoryBytes::estimated(
                pinned,
                upper,
                "selected host-backed layer window; physical host/device copies may overlap",
            );
        }
        (LayerWeightResidency::DenseDiskStream(load), Some(total), Some(pinned), _)
            if !partitioned =>
        {
            host_parameters = load.host_budget_bytes().min(total.saturating_sub(pinned));
            resident_parameters = MemoryBytes::estimated(
                pinned,
                total.min(load.device_budget_bytes()).max(pinned),
                "selected bounded device parameter cache",
            );
        }
        _ => {
            resident_parameters =
                MemoryBytes::unknown("selected bounded rank residency has no resource projection")
        }
    }
    if let (Some(cache), Some(experts)) = (cache, cached_experts) {
        let device_maximum = cache
            .offload()
            .device_budget_bytes()
            .unwrap_or(experts)
            .min(experts);
        let host_maximum = cache
            .offload()
            .host_budget_bytes()
            .unwrap_or(experts)
            .min(experts);
        host_parameters = add(host_parameters, host_maximum)?;
        resident_parameters.upper_bytes = resident_parameters
            .upper_bytes
            .map(|bytes| add(bytes, device_maximum))
            .transpose()?;
        resident_parameters.kind = oi_kit_inference_core::ObservationKind::Conservative;
        resident_parameters
            .detail
            .push_str("; includes independently cached expert capacity on the execution device");
    } else if !execution.bounded_residency_exclusions().is_empty() {
        resident_parameters = total.map_or_else(
            || MemoryBytes::unknown("independent expert cache placement unavailable"),
            |total| {
                MemoryBytes::estimated(
                    0,
                    total,
                    "independently cached expert parameters; exact live bank occupancy unavailable",
                )
            },
        );
        workspace = None;
        execution_topology = None;
    }
    let fully_resident = matches!(text.residency(), LayerWeightResidency::FullyResident);
    let mut staging = if fully_resident {
        MemoryBytes::exact(0)
    } else {
        MemoryBytes::unknown("native transfer and recipe staging is unavailable")
    };
    let mut loading_peak = MemoryBytes::unknown("loading/conversion overlap is unavailable");
    if let (Some(parameters), Some(stored), Some(materialization)) = (
        total,
        resources.stored_tensor_bytes.value(),
        selected.memory_materialization_workspace().value(),
    ) {
        let native = mul(
            materialization.ordinary_native_peak_bytes,
            materialization.ordinary_materializations as u64,
        )?;
        let scratch = add(
            add(native, materialization.expert_member_native_peak_bytes)?,
            materialization.compact_bank_bytes,
        )?;
        if !fully_resident || cache.is_some() {
            staging = MemoryBytes::estimated(
                0,
                scratch,
                "overlapping selected materialization and transfer buffers",
            );
        }
        let conversion = scratch
            .max(materialization.conversion_workspace_bytes)
            .max(materialization.ordinary_recipe_peak_bytes)
            .max(materialization.expert_member_recipe_peak_bytes);
        loading_peak = if cache.is_some() && !partitioned {
            let destinations = resident_parameters.upper_bytes.ok_or_else(|| {
                CapabilityError::Observation(
                    "selected expert-cache parameter bound is unavailable".into(),
                )
            })?;
            let loading_host = if matches!(
                options.placement,
                GenerationMemoryPlacement::Separate { .. }
            ) {
                0
            } else {
                host_parameters
            };
            MemoryBytes::estimated(
                resident_parameters.lower_bytes,
                add(add(destinations, loading_host)?, conversion)?,
                "selected resident destinations, bounded expert caches, and live recipe buffers",
            )
        } else {
            MemoryBytes::estimated(resident_parameters.lower_bytes, add(add(parameters, *stored)?, conversion)?, "materialized destinations plus checkpoint source payload and conversion scratch; file pages may be reclaimable")
        };
    }
    let chunk_tokens = if selected.preparation().prefill_chunking_support().is_ok()
        && (options.input.model_positions == options.input.text_tokens
            || text.requirements().prefill_input_retention()
                == oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::PreparedProducts)
    {
        options.prefill_chunk_tokens
    } else {
        options.input.model_positions.max(1)
    };
    let token_bytes = mul(mul(options.input.text_tokens, options.batch_size)?, 4)?;
    let mut retained_input = options.retained_input.clone();
    // Input geometry alone cannot infer arbitrary image/audio buffers.
    if options.input.model_positions != options.input.text_tokens
        || text.requirements().prefill_input_retention()
            == oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::PreparedProducts
    {
        retained_input = MemoryBytes::unknown(
            "prepared input retention requires actual host/tensor buffer sizes and backing precision",
        );
    }
    let execution_plan = ExecutionMemoryPlan {
        state_layout,
        workspace,
        execution_topology,
        input_score_attention_mechanism: geometry.input_score_attention_mechanism,
        attention: options.attention.clone(),
        workspace_overlap: options.workspace_overlap.clone(),
        cache_update: options.cache_update,
        logits: options.logits,
    };
    let mut domain = DomainMemoryPlan {
        domain: MemoryDomain::Unified,
        resident_parameters,
        already_resident_bytes: options.already_resident_bytes,
        retained_input,
        staging,
        backend_overhead: options.backend_overhead.clone(),
        loading_peak,
        executions: vec![execution_plan],
        budget: options.budget.clone(),
    };
    let host_bytes = add(host_parameters, token_bytes)?;
    let domains = match &options.placement {
        GenerationMemoryPlacement::Unified
        | GenerationMemoryPlacement::Host
        | GenerationMemoryPlacement::Unknown => {
            if matches!(options.placement, GenerationMemoryPlacement::Host) {
                domain.domain = MemoryDomain::Host;
            }
            if matches!(options.placement, GenerationMemoryPlacement::Unknown) {
                domain.backend_overhead =
                    MemoryBytes::unknown("physical host/device memory relationship unavailable");
            }
            // Host parameter backing and retained token IDs share this capacity.
            if host_parameters > 0 {
                domain.resident_parameters = MemoryBytes {
                    lower_bytes: domain.resident_parameters.lower_bytes.max(host_parameters),
                    upper_bytes: domain.resident_parameters.upper_bytes.map(|upper| add(upper, host_parameters)).transpose()?,
                    kind: oi_kit_inference_core::ObservationKind::Estimated,
                    detail: "one shared backing at lower end; distinct host and execution parameter copies at upper end".into(),
                };
            }
            domain.retained_input = sum_bytes(domain.retained_input, token_bytes)?;
            vec![domain]
        }
        GenerationMemoryPlacement::Separate { device } => {
            domain.domain = MemoryDomain::Device(device.clone());
            let host_loading = match resources.stored_tensor_bytes.value() {
                Some(stored) => MemoryBytes::estimated(
                    host_bytes,
                    add(host_bytes, *stored)?,
                    "host source mapping and retained parameter store",
                ),
                None => MemoryBytes::unknown("host loading source bytes unavailable"),
            };
            let host = DomainMemoryPlan {
                domain: MemoryDomain::Host,
                resident_parameters: MemoryBytes::exact(host_parameters),
                already_resident_bytes: 0,
                retained_input: MemoryBytes::exact(token_bytes),
                staging: MemoryBytes::unknown(
                    "host-side native conversion and transfer scratch is not separately attributed",
                ),
                backend_overhead: MemoryBytes::exact(0),
                loading_peak: host_loading,
                executions: Vec::new(),
                budget: options.host_budget.clone(),
            };
            vec![host, domain]
        }
    };
    use oi_kit_inference_core::residency::{
        ParameterConversionRetentionEligibility as Eligibility, ParameterConversionRetentionGroup,
        ParameterConversionRetentionPolicyReport, ParameterConversionRetentionReport,
        ParameterConversionRetentionUsage,
    };
    let eligibility = match text.residency() {
        LayerWeightResidency::FullyResident => Some(Eligibility::Eligible),
        LayerWeightResidency::LayerwiseHost(load)
            if load.offload().device_budget_bytes().is_some() =>
        {
            Some(Eligibility::DeviceResidencyLimit)
        }
        LayerWeightResidency::LayerwiseHost(_) => Some(Eligibility::HostLayerwise),
        LayerWeightResidency::DenseDiskStream(_) => Some(Eligibility::DeviceResidencyLimit),
        _ => None,
    };
    let policy = if partitioned && matches!(eligibility, Some(Eligibility::Eligible)) {
        oi_kit_inference_core::Observed::unavailable(
            "cold selection has no cross-rank conversion retention authority fact",
        )
    } else if let Some(eligibility) = eligibility {
        oi_kit_inference_core::Observed::exact(
            ParameterConversionRetentionPolicyReport::resolve(
                text.parameter_conversion_retention(),
                eligibility,
            ),
            "retained cold execution policy",
        )
    } else {
        oi_kit_inference_core::Observed::unavailable(
            "selected residency has no conversion retention policy projection",
        )
    };
    let report = ParameterConversionRetentionReport {
        group: ParameterConversionRetentionGroup(
            oi_kit_inference_core::resources::ResourceIdentity {
                scope: "cold_selected_execution".into(),
                key: "parameter_conversions".into(),
            },
        ),
        policy,
        usage: oi_kit_inference_core::Observed::exact(
            ParameterConversionRetentionUsage {
                retained_claims: 0,
                retained_payload_bytes: 0,
                reserved_payload_bytes: 0,
                retained_backing_capacity_bytes: oi_kit_inference_core::Observed::exact(
                    0,
                    "before loading",
                ),
            },
            "before loading; plan-local scope, not a native allocation identity",
        ),
    };
    let parameter_conversion_retention = Some(
        oi_kit_inference_runtime::memory_forecast::ConversionRetentionMemoryPlan::observe(
            &[report],
            Some(Vec::new()),
            &domains
                .iter()
                .flat_map(|d| &d.executions)
                .filter_map(|e| e.execution_topology.as_ref())
                .collect::<Vec<_>>(),
        )?,
    );
    Ok(GenerationMemoryRequest {
        parameter_conversion_retention,
        input: options.input,
        max_output_tokens: options.max_output_tokens,
        forecast_output_tokens: options.forecast_output_tokens,
        batch_size: options.batch_size,
        prefill_chunk_tokens: chunk_tokens,
        scalar_bytes,
        domains,
    })
}

fn sum_bytes(bytes: MemoryBytes, extra: u64) -> Result<MemoryBytes, CapabilityError> {
    Ok(MemoryBytes {
        lower_bytes: add(bytes.lower_bytes, extra)?,
        upper_bytes: bytes
            .upper_bytes
            .map(|upper| add(upper, extra))
            .transpose()?,
        kind: bytes.kind,
        detail: format!("{}; includes retained token IDs", bytes.detail),
    })
}

impl GenerationMemoryOptions {
    /// Observes the selected backend and derives memory options for a device.
    /// Availability is a point-in-time observation. Allocation policy is unchanged.
    pub fn for_backend_device(
        backend: &impl BackendInspection,
        input: InputTokenCount,
        device: &DevicePlan,
    ) -> Result<Self, GenerationForecastError> {
        let host_execution = backend.device_uses_host_memory(device).map_err(|error| {
            oi_kit_inference_core::CapabilityError::InvalidConfiguration {
                field: "device",
                detail: error.to_string(),
            }
        })?;
        let hardware = backend.discover_hardware().map_err(|error| {
            oi_kit_inference_core::CapabilityError::InvalidConfiguration {
                field: "hardware",
                detail: error.to_string(),
            }
        })?;
        let mut options = Self::for_hardware_device(input, &hardware, device, host_execution)?;
        options.backend_overhead = observed_allocator_overhead(backend);
        Ok(options)
    }

    /// Uses explicit placement and observes the selected backend's allocator overhead.
    pub fn for_backend(
        backend: &impl BackendInspection,
        input: InputTokenCount,
        placement: GenerationMemoryPlacement,
    ) -> Self {
        let mut options = Self::new(input, placement);
        options.backend_overhead = observed_allocator_overhead(backend);
        options
    }
}

fn observed_allocator_overhead(backend: &impl BackendInspection) -> MemoryBytes {
    let mut observation = match backend.allocator_observation() {
        Ok(value) => value,
        Err(error) => {
            return MemoryBytes::unknown(format!("allocator-cache observation failed: {error}"))
        }
    };
    let calibration = ForecastCalibration::default();
    let policy = observation
        .as_mut()
        .and_then(|obs| obs.cache_policy.as_mut());
    if let Some(policy) = policy
        .filter(|p| p.source == oi_kit_inference_core::AllocatorCachePolicySource::NativeDefault)
    {
        match backend.initial_allocator_cache_facts() {
            Ok(Some(facts)) => {
                let ceiling =
                    oi_kit_inference_runtime::automatic_support::default_allocator_cache_bytes(
                        facts.available_memory_bytes,
                    );
                policy.limit_bytes = policy.limit_bytes.min(ceiling);
                let mut overhead = calibration.allocator_overhead_from_observation(observation);
                overhead
                    .detail
                    .push_str("; projected managed ceiling at model load");
                return overhead;
            }
            Err(error) => {
                return MemoryBytes::unknown(format!(
                    "load-time allocator cache observation failed: {error}"
                ))
            }
            Ok(None) => {}
        }
    }
    calibration.allocator_overhead_from_observation(observation)
}
