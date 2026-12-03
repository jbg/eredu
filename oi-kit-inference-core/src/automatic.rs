//! Backend-neutral automatic execution planning.
//!
//! Backends report hardware, artifact resources, and candidate admission. This
//! module owns policy validation, resource budgeting, plan selection, feedback
//! matching, and the serialized planning and telemetry documents.

use crate::backend::AdmissionFacts;

use crate::{
    artifact::{plan_model_preparation, ArtifactFormat, ArtifactInspection, PreparationPolicy},
    backend::{
        BackendProvider, BackendSession, ModelLoadingBackend, ModelRuntime, SessionCapabilities,
    },
    execution::{
        DevicePlan, DraftingPlan, ExecutionPlan, ExpertCachePlan, ResidencyPlan,
        DEFAULT_MAX_CACHED_SHARDS,
    },
    speculative::SpeculativeDraft,
};
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

static NEXT_EXECUTION_PLAN_TARGET_ID: AtomicU64 = AtomicU64::new(1);

#[allow(
    deprecated,
    reason = "The replacement for fetch_update is unavailable on Rust 1.89"
)]
fn next_execution_plan_target_id() -> Result<u64, AutomaticPlanningError> {
    NEXT_EXECUTION_PLAN_TARGET_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| {
            AutomaticPlanningError::Invalid(
                "execution-plan target identity space is exhausted".into(),
            )
        })
}

/// Schema version shared by automatic-planning and telemetry documents.
pub const AUTOMATIC_SCHEMA_VERSION: u32 = 8;

/// Confidence attached to an observed or derived value.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationKind {
    /// Derived exactly from validated metadata or an exact counter.
    Exact,
    /// An upper bound chosen to avoid understating a resource requirement.
    Conservative,
    /// A point-in-time observation which may immediately change.
    Observational,
    /// A platform or model-derived estimate.
    Estimated,
}

/// A value which remains explicit when the runtime cannot produce it.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Observed<T> {
    /// A usable value with documented provenance.
    Available {
        /// Observed value.
        value: T,
        /// Confidence and measurement semantics.
        kind: ObservationKind,
        /// Stable human-readable provenance.
        source: String,
    },
    /// The platform or artifact cannot provide this measurement.
    Unsupported {
        /// Reason the measurement is unsupported.
        reason: String,
    },
    /// The measurement is meaningful but was not available.
    Unavailable {
        /// Reason the value could not be obtained.
        reason: String,
    },
}

impl<T> Observed<T> {
    /// Creates an exact observation.
    pub fn exact(value: T, source: impl Into<String>) -> Self {
        Self::Available {
            value,
            kind: ObservationKind::Exact,
            source: source.into(),
        }
    }

    /// Creates an unavailable observation without inventing a default value.
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self::Unavailable {
            reason: reason.into(),
        }
    }

    /// Creates an unsupported observation without inventing a default value.
    pub fn unsupported(reason: impl Into<String>) -> Self {
        Self::Unsupported {
            reason: reason.into(),
        }
    }

    /// Borrows the available value, returning `None` when no value was reported.
    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Available { value, .. } => Some(value),
            Self::Unsupported { .. } | Self::Unavailable { .. } => None,
        }
    }
}

fn unobserved_embedded_draft_layers() -> Observed<usize> {
    Observed::unavailable("embedded drafting requires normalized architecture inspection")
}

/// Architecture and header-derived planning facts used before a model is loaded.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModelResourceProfile {
    /// Version of this serialized resource schema.
    pub schema_version: u32,
    /// Inspected checkpoint path.
    pub path: PathBuf,
    /// Physical checkpoint container.
    pub artifact_format: ArtifactFormat,
    /// Resolved model family, when architecture inspection succeeded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    /// Resolved architecture name, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Number of logical tensors exposed by the checkpoint catalog.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_count: Option<usize>,
    /// Number of physical checkpoint shards.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_shards: Option<usize>,
    /// Embedded prediction depth derived from normalized architecture policy.
    #[serde(default = "unobserved_embedded_draft_layers")]
    pub embedded_draft_layers: Observed<usize>,
    /// Maximum embedded proposal width, which can differ from physical prediction depth.
    #[serde(default = "unobserved_embedded_draft_layers")]
    pub embedded_draft_capacity: Observed<usize>,
    /// Sum of encoded tensor payload bytes, excluding container metadata.
    pub stored_tensor_bytes: Observed<u64>,
    /// Largest encoded logical or physical tensor payload.
    pub largest_stored_tensor_bytes: Observed<u64>,
    /// Expected execution-time parameter bytes after translation or quantization.
    pub materialized_parameter_bytes: Observed<u64>,
    /// Bytes in parameters pinned outside repeated execution groups.
    pub pinned_parameter_bytes: Observed<u64>,
    /// Largest single repeated execution group.
    pub largest_execution_group_bytes: Observed<u64>,
    /// Largest adjacent pair required by dense streaming's device window.
    pub largest_adjacent_execution_groups_bytes: Observed<u64>,
    /// Total routed-expert bytes, where the architecture exposes an exact plan.
    pub expert_parameter_bytes: Observed<u64>,
    /// Resources of the retained rank, including replicas and physical companions.
    pub selected_rank: Observed<SelectedRankResourceProfile>,
}

/// Cold resources for one selected execution rank, before native allocation.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelectedRankResourceProfile {
    /// Distributed coordinates; absent for ordinary single-rank execution.
    pub topology: Option<crate::ParallelRankTopology>,
    /// Every local executable parameter, including independently acquired banks.
    pub materialized_parameter_bytes: u64,
    /// Local parameters outside repeated execution groups.
    pub pinned_parameter_bytes: u64,
    /// Largest local ordinary execution group.
    pub largest_execution_group_bytes: u64,
    /// Largest adjacent pair of local ordinary groups.
    pub largest_adjacent_execution_groups_bytes: u64,
    /// Local routed banks, excluding always-on shared feed-forward experts.
    pub expert_parameter_bytes: u64,
    /// KV bytes per cached position and batch element on this rank.
    pub cache_bytes_per_position: u64,
    /// Physical recipe and compact-bank temporary bounds for this rank.
    pub materialization_workspace: Observed<ParameterMaterializationWorkspace>,
}

/// Temporary allocations implied by selected source recipes and bank assembly.
/// Values include recipe outputs, so adding them to resident parameters is a
/// conservative bound. These are parameter preparation buffers; request-sized
/// inference activations and opaque native driver allocations are separate.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ParameterMaterializationWorkspace {
    /// Largest ordinary parameter recipe's simultaneously live values.
    pub ordinary_recipe_peak_bytes: u64,
    /// Largest individual expert materialization across all independently acquired banks.
    pub expert_member_recipe_peak_bytes: u64,
    /// Sum of the selected banks' bounded compact output buffers.
    pub compact_bank_bytes: u64,
    /// Largest ordinary group of native recipe buffers, including retained
    /// sources, copies and indices. Multiply by `ordinary_materializations`
    /// when bounding concurrent ordinary materialization.
    pub ordinary_native_peak_bytes: u64,
    /// Native buffers retained while preparing one independently acquired expert.
    pub expert_member_native_peak_bytes: u64,
    /// Conservative load-time conversion buffers, including encoded outputs.
    pub conversion_workspace_bytes: u64,
    /// Maximum queued and foreground ordinary materializations.
    pub ordinary_materializations: usize,
}

impl ParameterMaterializationWorkspace {
    /// Concurrent ordinary buffers plus one expert acquisition and compact bank assembly.
    pub fn concurrent_workspace_bytes(&self) -> Result<u64, crate::CapabilityError> {
        self.ordinary_native_peak_bytes
            .checked_mul(self.ordinary_materializations as u64)
            .and_then(|bytes| bytes.checked_add(self.expert_member_native_peak_bytes))
            .and_then(|bytes| bytes.checked_add(self.compact_bank_bytes))
            .ok_or(crate::CapabilityError::ArithmeticOverflow {
                operation: "concurrent parameter materialization workspace",
            })
    }
}

impl ModelResourceProfile {
    /// Creates an explicitly unmeasured resource profile.
    pub fn unmeasured(path: PathBuf, artifact_format: ArtifactFormat) -> Self {
        let unavailable = || {
            Observed::unavailable("resource value requires a validated checkpoint parameter plan")
        };
        Self {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            path,
            artifact_format,
            model_family: None,
            architecture: None,
            tensor_count: None,
            checkpoint_shards: None,
            embedded_draft_layers: unobserved_embedded_draft_layers(),
            embedded_draft_capacity: unobserved_embedded_draft_layers(),
            stored_tensor_bytes: Observed::unavailable(
                "checkpoint tensor catalog was not established",
            ),
            largest_stored_tensor_bytes: Observed::unavailable(
                "checkpoint tensor catalog was not established",
            ),
            materialized_parameter_bytes: unavailable(),
            pinned_parameter_bytes: unavailable(),
            largest_execution_group_bytes: unavailable(),
            largest_adjacent_execution_groups_bytes: unavailable(),
            expert_parameter_bytes: unavailable(),
            selected_rank: Observed::unavailable(
                "selected rank parameter topology is not available",
            ),
        }
    }
}

/// Execution device class reported by the backend independently of memory placement.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum HardwareDeviceKind {
    /// Host processor.
    Cpu,
    /// Graphics processor.
    Gpu,
    /// A device outside the CPU and GPU classes.
    Other,
}

/// One logical device visible to an execution backend.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct HardwareDeviceProfile {
    /// Backend-stable device identifier.
    pub id: String,
    /// Portable device class.
    pub kind: HardwareDeviceKind,
    /// Backend-defined device family.
    pub family: String,
    /// Backend-reported process-local index within this device kind.
    pub index: usize,
    /// Total physical device capacity, if independently observable.
    pub total_memory_bytes: Observed<u64>,
    /// Point-in-time available device capacity, if independently observable.
    pub available_memory_bytes: Observed<u64>,
}

/// Availability and devices for one execution backend.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct HardwareBackendProfile {
    /// Backend identity.
    pub backend: crate::execution::BackendId,
    /// Whether the runtime can execute through this backend.
    pub available: bool,
    /// Reason discovery could not establish availability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Devices which discovery can enumerate without guessing.
    pub devices: Vec<HardwareDeviceProfile>,
}

/// Hardware and memory observations used as automatic-planning inputs.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Version of this serialized hardware schema.
    pub schema_version: u32,
    /// Rust target operating-system name.
    pub operating_system: String,
    /// Rust target architecture name.
    pub architecture: String,
    /// Logical CPU parallelism available to the process.
    pub logical_cpu_count: Observed<u64>,
    /// Installed host or unified physical memory.
    pub physical_memory_bytes: Observed<u64>,
    /// Point-in-time host or unified available memory.
    pub available_memory_bytes: Observed<u64>,
    /// Whether logical host and accelerator allocations share capacity.
    pub physical_memory_semantics: HardwareMemorySemantics,
    /// Execution backends visible to the selected adapter.
    pub backends: Vec<HardwareBackendProfile>,
}

impl HardwareProfile {
    /// Adds portable host observations to explicitly supplied memory and backend facts.
    ///
    /// Only operating-system, architecture, and logical CPU observations are
    /// discovered here. Accelerator discovery and memory measurements remain
    /// the responsibility of the mechanism providing these inputs.
    pub fn observe_host(
        physical_memory_bytes: Observed<u64>,
        available_memory_bytes: Observed<u64>,
        physical_memory_semantics: HardwareMemorySemantics,
        backends: Vec<HardwareBackendProfile>,
    ) -> Self {
        let logical_cpu_count = std::thread::available_parallelism().map_or_else(
            |error| Observed::unavailable(error.to_string()),
            |count| Observed::exact(count.get() as u64, "std::thread::available_parallelism"),
        );
        Self {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            operating_system: std::env::consts::OS.into(),
            architecture: std::env::consts::ARCH.into(),
            logical_cpu_count,
            physical_memory_bytes,
            available_memory_bytes,
            physical_memory_semantics,
            backends,
        }
    }
}

/// Serializable form of physical host/device memory semantics.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareMemorySemantics {
    /// Host and device allocations share one physical capacity.
    Unified,
    /// Host and accelerator memory are physically separate.
    SeparateTiers,
    /// The relationship cannot be established.
    Unknown,
}

impl From<crate::capability::PhysicalMemorySemantics> for HardwareMemorySemantics {
    fn from(value: crate::capability::PhysicalMemorySemantics) -> Self {
        match value {
            crate::capability::PhysicalMemorySemantics::Unified => Self::Unified,
            crate::capability::PhysicalMemorySemantics::SeparateTiers => Self::SeparateTiers,
            crate::capability::PhysicalMemorySemantics::Unknown => Self::Unknown,
        }
    }
}

/// Severity of one planner explanation entry.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanExplanationLevel {
    /// Normal selection rationale.
    Decision,
    /// A limitation or risk worth surfacing to the caller.
    Warning,
    /// A candidate rejected by compatibility or resource admission.
    Rejection,
}

/// One stable, machine-routable planner explanation entry.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanExplanationEntry {
    /// Severity/category of the explanation.
    pub level: PlanExplanationLevel,
    /// Stable machine-readable code.
    pub code: String,
    /// Human-readable explanation.
    pub detail: String,
}

/// Explanation accompanying a selected execution plan.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanExplanation {
    /// Short description of the selected plan.
    pub summary: String,
    /// Ordered decisions, warnings, and candidate rejections.
    pub entries: Vec<PlanExplanationEntry>,
}

/// Complete automatic-planning document suitable for JSON persistence.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlanReport {
    /// Version of this serialized planning document.
    pub schema_version: u32,
    /// Hardware observations used by the planner.
    pub hardware: HardwareProfile,
    /// Header-only model resource observations used by the planner.
    pub resources: ModelResourceProfile,
    /// Concrete selected execution settings.
    pub plan: ExecutionPlan,
    /// Ordered rationale and rejected alternatives.
    pub explanation: PlanExplanation,
}

/// Tunable, serializable automatic-planning policy.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct AutomaticPlannerPolicy {
    /// Device budget used when current device availability is unavailable.
    pub device_memory_fallback_bytes: u64,
    /// Host budget used when current host availability is unavailable.
    pub host_memory_fallback_bytes: u64,
    /// Percentage of observed free memory reserved for runtime state and drift.
    pub memory_headroom_percent: u8,
    /// Percentage of bounded residency budgets assigned to routed experts.
    pub expert_cache_share_percent: u8,
    /// Repeated execution groups retained in the layerwise device window.
    pub device_layer_window: usize,
    /// Maximum simultaneously cached checkpoint shards or readers.
    pub max_cached_shards: usize,
    /// Maximum proposals used when embedded MTP is available.
    pub embedded_mtp_draft_tokens: usize,
    /// Minimum generated-token count for one prior run to influence planning.
    pub minimum_feedback_tokens: usize,
}

impl Default for AutomaticPlannerPolicy {
    fn default() -> Self {
        Self {
            device_memory_fallback_bytes: 4 << 30,
            host_memory_fallback_bytes: 16 << 30,
            memory_headroom_percent: 10,
            expert_cache_share_percent: 40,
            device_layer_window: 1,
            max_cached_shards: DEFAULT_MAX_CACHED_SHARDS,
            embedded_mtp_draft_tokens: 3,
            minimum_feedback_tokens: 1,
        }
    }
}

/// Timings reported for one generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingTelemetry {
    /// Model load duration in seconds.
    pub load_seconds: f64,
    /// Generation duration in seconds.
    pub generation_seconds: f64,
    /// Time to the first emitted token in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_seconds: Option<f64>,
    /// Complete operation duration in seconds.
    pub total_seconds: f64,
    /// Overall generated-token rate.
    pub token_rate: f64,
    /// Post-first-token decode rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_token_rate: Option<f64>,
}

impl TimingTelemetry {
    /// Builds stable timing metrics from monotonic durations.
    pub fn new(
        load: Duration,
        generation: Duration,
        time_to_first_token: Option<Duration>,
        generated_tokens: usize,
        total: Duration,
    ) -> Self {
        fn rate(tokens: usize, elapsed: Duration) -> f64 {
            if elapsed.is_zero() {
                0.0
            } else {
                tokens as f64 / elapsed.as_secs_f64()
            }
        }
        Self {
            load_seconds: load.as_secs_f64(),
            generation_seconds: generation.as_secs_f64(),
            time_to_first_token_seconds: time_to_first_token.map(|value| value.as_secs_f64()),
            total_seconds: total.as_secs_f64(),
            token_rate: rate(generated_tokens, generation),
            decode_token_rate: time_to_first_token.map(|first| {
                rate(
                    generated_tokens.saturating_sub(1),
                    generation.saturating_sub(first),
                )
            }),
        }
    }
}

/// Independently observable allocator and device counters for one execution.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AllocatorTelemetry {
    /// Peak active backend-managed bytes, when the allocator tracks a high-water mark.
    pub peak_bytes: Option<u64>,
    /// Active backend-managed bytes, excluding cached blocks.
    pub active_bytes: Option<u64>,
    /// Bytes retained by the backend allocator cache.
    pub cache_bytes: Option<u64>,
    /// Device-level allocated bytes, including cached buffers and other device allocations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_allocated_bytes: Option<u64>,
    /// Current process RSS, including allocations outside the selected backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_rss_bytes: Option<u64>,
}

impl From<crate::residency::AllocatorMemoryMetrics> for AllocatorTelemetry {
    fn from(memory: crate::residency::AllocatorMemoryMetrics) -> Self {
        Self {
            peak_bytes: Some(memory.peak_bytes()),
            active_bytes: Some(memory.active_bytes()),
            cache_bytes: Some(memory.cached_bytes()),
            ..Self::default()
        }
    }
}

/// Cache policy and current telemetry, which may be available independently.
pub struct AllocatorObservation {
    /// Retained native policy when the backend can establish a cache limit.
    pub cache_policy: Option<crate::AllocatorCachePolicyReport>,
    /// Backend or operating-system memory counters.
    pub telemetry: AllocatorTelemetry,
}

/// Logical bytes and transfers reported by bounded parameter residency.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResidencyTelemetry {
    /// Load-selected conversion-retention scopes and live admission usage.
    #[serde(default = "crate::residency::unreported_parameter_conversion_retention")]
    pub parameter_conversion_retention:
        Observed<Vec<crate::residency::ParameterConversionRetentionReport>>,
    /// Planned logical disk bytes.
    pub planned_disk_bytes: u64,
    /// Planned logical host bytes.
    pub planned_host_bytes: u64,
    /// Planned logical device bytes.
    pub planned_device_bytes: u64,
    /// Current logical host-resident bytes.
    pub current_host_bytes: u64,
    /// Current original-parameter bytes in the residency admission ledger.
    /// Excludes optional conversions; use `total_current_device_parameter_bytes`
    /// for the current parameter total including those copies.
    pub current_device_bytes: u64,
    /// Current retained conversion payload, already included in the total below.
    /// Uses deduplicated allocations rather than summing independent budget claims.
    #[serde(default = "unreported_conversion_payload")]
    pub current_device_parameter_conversion_bytes: Observed<u64>,
    /// Ordinary residency ledger parameters plus retained conversion payload.
    /// Independently managed routed banks are reported separately; use
    /// `StaticMemoryReport` for whole-model parameter composition. Unknown on
    /// overflow. This excludes request state, temporary workspace and allocator cache.
    #[serde(default = "unreported_conversion_payload")]
    pub total_current_device_parameter_bytes: Observed<u64>,
    /// Peak logical host-resident bytes.
    pub peak_host_bytes: u64,
    /// Peak original-parameter bytes in the residency admission ledger.
    /// This is not a historical peak including optional conversions.
    pub peak_device_bytes: u64,
    /// Transfers in stable source-to-destination order.
    pub transfers: Vec<TransferTelemetry>,
}

fn unreported_conversion_payload() -> Observed<u64> {
    Observed::unavailable("parameter conversion payload was not reported")
}

/// One logical residency transfer counter.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TransferTelemetry {
    /// Stable direction label.
    pub direction: String,
    /// Completed transfer count.
    pub count: u64,
    /// Logical bytes transferred.
    pub bytes: u64,
    /// Accumulated transfer time in seconds.
    pub seconds: DurationSeconds,
}

/// Floating-point duration wrapper with equality based on its bit pattern.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DurationSeconds(pub f64);

impl PartialEq for DurationSeconds {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for DurationSeconds {}

/// Routed-expert cache occupancy summary.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheTelemetry {
    /// Owned expert count.
    pub owned_experts: usize,
    /// Owned logical expert bytes.
    pub owned_bytes: u64,
    /// Current host-resident expert count.
    pub host_resident_experts: usize,
    /// Current device-resident expert count.
    pub device_resident_experts: usize,
    /// Current host allocation capacity for experts.
    pub host_resident_bytes: u64,
    /// Current logical device expert bytes.
    pub device_resident_bytes: u64,
    /// Peak host expert bytes.
    pub peak_host_resident_bytes: u64,
    /// Peak device expert bytes.
    pub peak_device_resident_bytes: u64,
}

/// Speculative-decoding observations for one request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeDecodingTelemetry {
    /// Stable target/assistant execution-placement topology label.
    pub execution_topology: String,
    /// Target tokens evaluated.
    pub target_tokens: usize,
    /// Complete ordinary refinement canvas positions evaluated.
    #[serde(default)]
    pub refinement_tokens: usize,
    /// Ordinary refinement invocations.
    #[serde(default)]
    pub refinement_steps: usize,
    /// Assistant proposals.
    pub draft_tokens: usize,
    /// Accepted assistant proposals.
    pub accepted_tokens: usize,
    /// Proposal acceptance fraction.
    pub accept_rate: f64,
    /// Verification rounds.
    pub rounds: usize,
    /// Accepted proposal count per round.
    pub accept_lens: Vec<usize>,
    /// Emitted tokens, including terminal EOS where applicable.
    pub emitted_tokens: usize,
    /// Optimistically drafted tokens.
    pub optimistic_draft_tokens: usize,
    /// Optimistically reused tokens.
    pub reused_optimistic_tokens: usize,
    /// Optimistically discarded tokens.
    pub discarded_optimistic_tokens: usize,
    /// Whether adaptive accounting disabled further lookahead.
    pub adaptive_lookahead_disabled: bool,
    /// Host time spent in optimistic drafting.
    pub optimistic_draft_seconds: f64,
    /// Target verification in-flight wall time.
    pub verification_in_flight_seconds: f64,
}

/// Projects neutral speculative statistics into the stable telemetry document.
pub fn speculative_decoding_telemetry(
    stats: &crate::speculative::SpeculativeStats,
) -> SpeculativeDecodingTelemetry {
    SpeculativeDecodingTelemetry {
        execution_topology: stats.execution_topology().to_string(),
        target_tokens: stats.target_tokens(),
        refinement_tokens: stats.refinement_tokens(),
        refinement_steps: stats.refinement_steps(),
        draft_tokens: stats.draft_tokens(),
        accepted_tokens: stats.accepted_tokens(),
        accept_rate: stats.accept_rate(),
        rounds: stats.rounds(),
        accept_lens: stats.accept_lens().to_vec(),
        emitted_tokens: stats.emitted_tokens(),
        optimistic_draft_tokens: stats.optimistic_draft_tokens(),
        reused_optimistic_tokens: stats.reused_optimistic_tokens(),
        discarded_optimistic_tokens: stats.discarded_optimistic_tokens(),
        adaptive_lookahead_disabled: stats.adaptive_lookahead_disabled(),
        optimistic_draft_seconds: stats.optimistic_draft_time().as_secs_f64(),
        verification_in_flight_seconds: stats.verification_in_flight_time().as_secs_f64(),
    }
}

/// Stable JSON telemetry for one completed model execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionTelemetry {
    /// Version of this serialized telemetry schema.
    pub schema_version: u32,
    /// Parsed implementation or nested text-model type used by the runtime.
    pub effective_model_type: String,
    /// Concrete execution choices used by the run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<ExecutionPlan>,
    /// Explanation of how the recorded plan was selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_explanation: Option<PlanExplanation>,
    /// Pre-load hardware observations used or available to the caller.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<HardwareProfile>,
    /// Header-only model resource observations for the selected load policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources: Option<ModelResourceProfile>,
    /// Input token count.
    pub prompt_tokens: usize,
    /// Emitted token count after terminal-token normalization.
    pub generated_tokens: usize,
    /// Stable completion reason.
    pub stop_reason: String,
    /// Load and generation timings.
    pub timing: TimingTelemetry,
    /// Backend allocator observations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allocator: Option<AllocatorTelemetry>,
    /// Bounded ordinary-weight residency observations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residency: Option<ResidencyTelemetry>,
    /// Independent routed-expert cache observations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_cache: Option<ExpertCacheTelemetry>,
    /// Speculative-decoding observations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpeculativeDecodingTelemetry>,
}

/// Owned input to one automatic planning session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AutomaticPlanRequest {
    /// Version of this serialized request.
    pub schema_version: u32,
    /// Local model directory or GGUF checkpoint to inspect.
    pub model_path: PathBuf,
    /// Single execution device to plan for.
    pub device: DevicePlan,
    /// Request envelope used to compare automatic residency candidates.
    #[serde(default)]
    pub memory_workload: AutomaticMemoryWorkload,
    /// Completed runtime observations from earlier sessions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_telemetry: Vec<ExecutionTelemetry>,
}

impl AutomaticPlanRequest {
    /// Creates a request with no historical runtime feedback.
    pub fn new(model_path: impl Into<PathBuf>, device: DevicePlan) -> Self {
        Self {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            model_path: model_path.into(),
            device,
            memory_workload: AutomaticMemoryWorkload::default(),
            prior_telemetry: Vec::new(),
        }
    }

    /// Selects the input, generation, and batch envelope for residency planning.
    pub fn with_memory_workload(mut self, workload: AutomaticMemoryWorkload) -> Self {
        self.memory_workload = workload;
        self
    }

    /// Adds completed telemetry for consideration during this planning session.
    pub fn with_prior_telemetry(
        mut self,
        telemetry: impl IntoIterator<Item = ExecutionTelemetry>,
    ) -> Self {
        self.prior_telemetry.extend(telemetry);
        self
    }
}

/// Finite workload used by the automatic loader's memory forecast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutomaticMemoryWorkload {
    /// Text and prepared model positions in one prompt.
    pub input: crate::InputTokenCount,
    /// Maximum additional tokens per sequence in the forecast.
    pub output_tokens: u64,
    /// Simultaneous sequences.
    pub batch_size: u64,
}

impl Default for AutomaticMemoryWorkload {
    fn default() -> Self {
        Self {
            input: crate::InputTokenCount::text(2048),
            output_tokens: 256,
            batch_size: 1,
        }
    }
}

/// Cold forecast for one phase in one physical memory pool.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct PlanningMemoryRange {
    /// Known modeled minimum.
    pub lower_bytes: u64,
    /// Modeled maximum when coverage permits one.
    pub upper_bytes: Option<u64>,
}

impl PlanningMemoryRange {
    fn fits(self, budget: u64) -> Option<bool> {
        if self.lower_bytes > budget {
            Some(false)
        } else {
            self.upper_bytes
                .filter(|upper| *upper <= budget)
                .map(|_| true)
        }
    }

    fn uncertain_budget(budget: u64) -> u64 {
        // Reserve a further quarter of the post-reserve budget for unmodeled work.
        budget - budget.div_ceil(4)
    }

    fn allows_attempt(self, budget: u64, known_bytes: u64) -> bool {
        self.fits(budget)
            .unwrap_or_else(|| self.lower_bytes.max(known_bytes) <= Self::uncertain_budget(budget))
    }
}

impl std::fmt::Display for PlanningMemoryRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.upper_bytes {
            Some(upper) => write!(f, "{}..{upper} bytes", self.lower_bytes),
            None => write!(f, "{} bytes to unknown", self.lower_bytes),
        }
    }
}

/// Loading and generation draw on a pool at different times.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct PlanningPoolPeaks {
    /// Checkpoint preparation and materialization.
    pub loading: PlanningMemoryRange,
    /// Prefill and decode for the planning workload.
    pub generation: PlanningMemoryRange,
}

impl PlanningPoolPeaks {
    fn upper(self) -> Option<u64> {
        Some(self.loading.upper_bytes?.max(self.generation.upper_bytes?))
    }

    fn fits(self, budget: u64) -> Option<bool> {
        match (self.loading.fits(budget), self.generation.fits(budget)) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    }
}

/// Selected parameter evidence and forecasts from one admitted candidate.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct CandidateMemoryPeaks {
    /// Pool used by the selected execution device.
    pub execution: PlanningPoolPeaks,
    /// Independent host pool, when applicable.
    pub separate_host: Option<PlanningPoolPeaks>,
    /// Selected executable weights, including decoded routed banks.
    pub materialized_bytes: Option<u64>,
    /// Largest known conversion workspace during loading.
    pub conversion_bytes: Option<u64>,
    /// Expert weights included in the execution peak under full residency.
    pub resident_expert_bytes: u64,
}

impl CandidateMemoryPeaks {
    fn fits(self, device: u64, host: u64) -> Option<bool> {
        match (
            self.execution.fits(device),
            self.separate_host
                .map_or(Some(true), |pool| pool.fits(host)),
        ) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    }

    fn allows_resident_attempt(self, device: u64, host: u64) -> bool {
        let Some(weights) = self.materialized_bytes else {
            return false;
        };
        let Some(loading) = weights.checked_add(self.conversion_bytes.unwrap_or(0)) else {
            return false;
        };
        self.execution.loading.allows_attempt(device, loading)
            && self.execution.generation.allows_attempt(device, weights)
            && self.separate_host.is_none_or(|pool| {
                pool.loading.allows_attempt(host, 0) && pool.generation.allows_attempt(host, 0)
            })
    }

    fn bounded_fit(self, device: u64, host: u64) -> Option<bool> {
        if self.execution.upper().is_some_and(|upper| upper > device)
            || self
                .separate_host
                .and_then(|pool| pool.upper())
                .is_some_and(|upper| upper > host)
        {
            return Some(false);
        }
        self.fits(device, host)
    }

    fn bounded_experts(
        self,
        device: u64,
        host: u64,
        semantics: HardwareMemorySemantics,
    ) -> Option<ExpertCachePlan> {
        if self.resident_expert_bytes == 0 {
            return None;
        }
        let ordinary_peak = self
            .execution
            .upper()?
            .checked_sub(self.resident_expert_bytes)?;
        let remaining = device.checked_sub(ordinary_peak)?;
        if remaining < 2 {
            return None;
        }
        let scratch = (remaining / 2).min(1 << 30);
        let host_cache = if semantics == HardwareMemorySemantics::SeparateTiers {
            host.saturating_sub(self.separate_host?.upper()?)
                .min(self.resident_expert_bytes)
        } else {
            0
        };
        Some(ExpertCachePlan::new(
            Some((remaining - scratch).min(self.resident_expert_bytes)),
            Some(host_cache),
            scratch,
            scratch,
            crate::residency::CacheEvictionPolicy::LeastRecentlyUsed,
        ))
    }
}

/// Backend candidate-admission result consumed by the neutral planner.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CandidateAdmission {
    /// Whether the backend can materialize and execute this plan.
    pub supported: bool,
    /// Stable rejection detail when unsupported.
    pub rejection: Option<String>,
}

/// Exact bounded device-window requirement established by a backend probe.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct BoundedResidencyRequirement {
    /// Bytes pinned outside the repeated execution window.
    pub static_bytes: u64,
    /// Bytes in the required repeated execution window.
    pub window_bytes: u64,
    /// Total required bytes.
    pub required_bytes: u64,
    /// Number of adjacent repeated groups in the window.
    pub depth: usize,
}

/// Portable model analysis used by the automatic planner.
pub trait AutomaticModelPlanning<Catalog> {
    /// Exact inspection shared by resource reporting and every candidate probe.
    type Artifact;

    /// Inspects a model artifact and projects its resource requirements.
    fn inspect(
        self,
        path: &std::path::Path,
    ) -> Result<(ModelResourceProfile, Self::Artifact), AutomaticPlanningError>;

    /// Tests an exact candidate against the retained artifact and mechanism facts.
    fn admit(
        self,
        artifact: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError>;

    /// Forecasts the admitted candidate using its selected execution representation.
    fn memory_peaks(
        self,
        _artifact: &Self::Artifact,
        _plan: &ExecutionPlan,
        _hardware: &HardwareProfile,
        _workload: AutomaticMemoryWorkload,
    ) -> Option<CandidateMemoryPeaks>
    where
        Self: Sized,
    {
        None
    }

    /// Derives the bounded window for the selected realization.
    fn bounded_requirement(
        self,
        artifact: &Self::Artifact,
        plan: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError>;
}

/// High-level observations a backend supplies to the neutral planner.
pub trait BackendHardware {
    /// Stable identity used by execution plans for this backend adapter.
    fn backend_id(&self) -> crate::execution::BackendId;
    /// Discovers the devices and memory facts visible to this backend adapter.
    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError>;
}

/// Backend facts used by automatic planning for the caller's catalog.
pub trait AutomaticPlanningBackend<P>: BackendHardware {
    /// Backend-neutral artifact inspection retained across every candidate probe.
    type Inspection;
    /// Side-effect-free mechanism and request facts for one planning operation.
    type ModelFacts<'a>: AutomaticModelPlanning<P, Artifact = Self::Inspection> + AdmissionFacts
    where
        Self: 'a;
    /// Supplies the cold facts for resource inspection or one exact candidate.
    fn planning_inputs(
        &self,
        plan: Option<&ExecutionPlan>,
    ) -> Result<<Self::ModelFacts<'_> as AdmissionFacts>::Inputs, AutomaticPlanningError>;
    /// Projects the cold inputs into the portable catalog's planning facts.
    fn model_facts(
        &self,
        plan: Option<&ExecutionPlan>,
    ) -> Result<Self::ModelFacts<'_>, AutomaticPlanningError> {
        self.planning_inputs(plan)
            .map(Self::ModelFacts::from_inputs)
    }
    /// Inspects an artifact without materializing its tensor payloads.
    fn inspect_resources(
        &self,
        model_path: &std::path::Path,
    ) -> Result<(ModelResourceProfile, Self::Inspection), AutomaticPlanningError> {
        self.model_facts(None)?.inspect(model_path)
    }
    /// Checks whether this backend can load a concrete portable plan.
    fn admit_candidate(
        &self,
        inspection: &Self::Inspection,
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError> {
        self.model_facts(Some(plan))?.admit(inspection, plan)
    }
    /// Establishes the exact bounded window needed by a non-resident plan.
    fn bounded_residency_requirement(
        &self,
        inspection: &Self::Inspection,
        plan: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
        if matches!(plan.residency(), ResidencyPlan::FullyResident) {
            return Err(AutomaticPlanningError::Invalid(
                "fully resident execution has no bounded device window".into(),
            ));
        }
        let facts = self.model_facts(Some(plan))?;
        facts.bounded_requirement(inspection, plan)
    }
}

// One planning call owns one inspection. Admission and bounded geometry are
// facts about an exact candidate, so feedback and final selection can consume
// the same results without probing that candidate a second time.
struct PlanningValidation<'a, B, P> {
    backend: &'a B,
    catalog: std::marker::PhantomData<fn() -> P>,
    admissions: std::cell::RefCell<
        Vec<(
            ExecutionPlan,
            Result<CandidateAdmission, AutomaticPlanningError>,
        )>,
    >,
    bounds: std::cell::RefCell<
        Vec<(
            ExecutionPlan,
            Result<BoundedResidencyRequirement, AutomaticPlanningError>,
        )>,
    >,
    peaks: std::cell::RefCell<Vec<(ExecutionPlan, Option<CandidateMemoryPeaks>)>>,
}

impl<B: AutomaticPlanningBackend<P>, P> PlanningValidation<'_, B, P> {
    fn backend_id(&self) -> crate::execution::BackendId {
        self.backend.backend_id()
    }

    fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
        self.backend.discover_hardware()
    }
    fn inspect_resources(
        &self,
        path: &std::path::Path,
    ) -> Result<(ModelResourceProfile, B::Inspection), AutomaticPlanningError> {
        self.backend.inspect_resources(path)
    }

    fn admit_candidate(
        &self,
        inspection: &B::Inspection,
        plan: &ExecutionPlan,
    ) -> Result<CandidateAdmission, AutomaticPlanningError> {
        let mut admissions = self.admissions.borrow_mut();
        if let Some((_, admission)) = admissions.iter().find(|(candidate, _)| candidate == plan) {
            return admission.clone();
        }
        let admission = match self.backend.admit_candidate(inspection, plan) {
            Err(AutomaticPlanningError::Unsupported { reason }) => Ok(CandidateAdmission {
                supported: false,
                rejection: Some(reason),
            }),
            result => result,
        };
        admissions.push((plan.clone(), admission.clone()));
        admission
    }

    fn memory_peaks(
        &self,
        inspection: &B::Inspection,
        plan: &ExecutionPlan,
        hardware: &HardwareProfile,
        workload: AutomaticMemoryWorkload,
    ) -> Option<CandidateMemoryPeaks> {
        let mut estimates = self.peaks.borrow_mut();
        if let Some((_, peaks)) = estimates.iter().find(|(candidate, _)| candidate == plan) {
            return *peaks;
        }
        let peaks = self
            .backend
            .model_facts(Some(plan))
            .ok()
            .and_then(|facts| facts.memory_peaks(inspection, plan, hardware, workload));
        estimates.push((plan.clone(), peaks));
        peaks
    }

    fn bounded_residency_requirement(
        &self,
        inspection: &B::Inspection,
        plan: &ExecutionPlan,
    ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
        let mut bounds = self.bounds.borrow_mut();
        if let Some((_, bound)) = bounds.iter().find(|(candidate, _)| candidate == plan) {
            return bound.clone();
        }
        let bound = self.backend.bounded_residency_requirement(inspection, plan);
        bounds.push((plan.clone(), bound.clone()));
        bound
    }
}

/// A portable report paired with the one artifact inspection used by every probe.
pub struct RetainedAutomaticPlan<I> {
    report: ExecutionPlanReport,
    inspection: I,
}

impl<I> RetainedAutomaticPlan<I> {
    /// Returns the exact report paired with the retained artifact inspection.
    pub const fn report(&self) -> &ExecutionPlanReport {
        &self.report
    }

    /// Consumes the result into its portable report and authoritative inspection.
    pub fn into_parts(self) -> (ExecutionPlanReport, I) {
        (self.report, self.inspection)
    }
}

/// Portable preparation selected before native target realization.
pub struct ExecutionPlanTargetSelection<S> {
    policy: PreparationPolicy,
    selected: S,
    capabilities: SessionCapabilities,
    report: crate::ModelInspectionReport,
}

impl<S> ExecutionPlanTargetSelection<S> {
    /// Retains the exact policy, preparation, and capability report.
    pub fn new(
        policy: PreparationPolicy,
        selected: S,
        capabilities: SessionCapabilities,
        report: crate::ModelInspectionReport,
    ) -> Self {
        Self {
            policy,
            selected,
            capabilities,
            report,
        }
    }
}

/// Portable admission of an inspected execution-plan target.
pub trait ExecutionPlanTargetAdmission<P> {
    /// Portable preparation retained from the inspection.
    type Preparation;

    /// Projects the selected checkpoint representation before retaining admission.
    fn project_inspection(
        &self,
        inspection: ArtifactInspection<P>,
    ) -> Result<ArtifactInspection<P>, crate::artifact::ArtifactError> {
        Ok(inspection)
    }

    /// Selects and reports one exact preparation without realizing resources.
    fn select(
        self,
        inspection: &ArtifactInspection<P>,
        plan: &ExecutionPlan,
    ) -> Result<ExecutionPlanTargetSelection<Self::Preparation>, AutomaticPlanningError>;
}

/// An inspected artifact and authoritative backend selection ready for native realization.
pub struct SelectedExecutionPlanTarget<B: ModelLoadingBackend, P, S> {
    execution_plan: ExecutionPlan,
    preparation: Box<crate::backend::SelectedModelPreparation<B, P, S>>,
    target_id: u64,
    report: crate::ModelInspectionReport,
}

impl<B: ModelLoadingBackend, P, S> SelectedExecutionPlanTarget<B, P, S> {
    /// Compatibility and resource facts produced by this exact selection.
    pub fn report(&self) -> &crate::ModelInspectionReport {
        &self.report
    }

    fn into_preparation(self) -> crate::backend::SelectedModelPreparation<B, P, S> {
        *self.preparation
    }

    /// Borrows the exact target inspection retained by this selection.
    pub fn inspection(&self) -> &ArtifactInspection<P> {
        self.preparation.plan().inspection()
    }

    /// Borrows the admitted backend selection without consuming or replacing it.
    ///
    /// Cold drafting adapters use its retained portable placement decisions;
    /// borrowing this value does not realize native resources.
    pub const fn selected_preparation(&self) -> &crate::SelectedModelBinding<S, B::Binding> {
        self.preparation.selected()
    }

    /// Borrows the exact complete execution plan retained by this selection.
    pub const fn execution_plan(&self) -> &ExecutionPlan {
        &self.execution_plan
    }
}

/// Target selected using the factory's portable catalog.
pub type SelectedExecutionPlanTargetFor<F, P> = SelectedExecutionPlanTarget<
    <F as ExecutionPlanBackendFactory<P>>::Backend,
    P,
    <F as ExecutionPlanBackendFactory<P>>::SourcePreparation,
>;

/// One target-backend instance and retained selection realized from a portable execution plan.
///
/// The backend owns its selected device, execution queues, transfer queues, and
/// optional communication state. The authoritative selection was completed
/// before those resources existed and is retained unchanged for materialization.
pub struct ExecutionPlanTarget<B: ModelLoadingBackend, P, S> {
    backend: B,
    selected: SelectedExecutionPlanTarget<B, P, S>,
}

/// Failure while preparing the model retained by an execution-plan target.
pub type ExecutionPlanTargetLoadError<B> =
    crate::backend::ModelLoadError<<B as BackendProvider>::Error>;

impl<B: ModelLoadingBackend, P, S> ExecutionPlanTarget<B, P, S>
where
    P: Clone + std::fmt::Debug,
    S: crate::ModelSourcePreparation<P, Prepared: crate::BindModelSources<B>>,
{
    fn new(backend: B, selected: SelectedExecutionPlanTarget<B, P, S>) -> Self {
        Self { backend, selected }
    }

    /// Borrows the selected backend.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Materializes the retained selection and creates its inseparably paired runtime.
    pub fn install<I>(self) -> Result<ModelRuntime<B, I::Session>, ExecutionPlanTargetLoadError<B>>
    where
        I: crate::backend::ModelSessionInstaller<
            B,
            Model = crate::backend::LoadedModelFor<B, P, S>,
        >,
    {
        let target_id = self.selected.target_id;
        let preparation = self.selected.into_preparation();
        let prepared = crate::backend::prepare_selected_model(&self.backend, preparation)?;
        ModelRuntime::install_with_target::<I>(self.backend, prepared, Some(target_id))
            .map_err(crate::backend::ModelLoadError::Backend)
    }
}

/// Proof that a target and external assistant use the same token-id vocabulary mapping.
///
/// The fingerprint is exposed only after both portable tokenizer identities have
/// been compared. Backend factories consume this proof instead of deciding
/// tokenizer compatibility themselves.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct TokenizerCompatibilityProof {
    fingerprint: [u8; 32],
}

impl TokenizerCompatibilityProof {
    /// Establishes compatibility from independently reconstructed tokenizer identities.
    pub fn prove(
        target_fingerprint: [u8; 32],
        assistant_fingerprint: [u8; 32],
    ) -> Result<Self, TokenizerCompatibilityError> {
        if target_fingerprint != assistant_fingerprint {
            return Err(TokenizerCompatibilityError);
        }
        Ok(Self {
            fingerprint: target_fingerprint,
        })
    }

    /// Returns the shared token-id vocabulary fingerprint established by this proof.
    pub const fn fingerprint(self) -> [u8; 32] {
        self.fingerprint
    }

    /// Verifies that this proof is being applied to the target it was established for.
    pub fn validate_target(
        self,
        target_fingerprint: [u8; 32],
    ) -> Result<(), TokenizerCompatibilityError> {
        if self.fingerprint != target_fingerprint {
            return Err(TokenizerCompatibilityError);
        }
        Ok(())
    }
}

/// A target and external assistant do not share the same token-id vocabulary mapping.
#[derive(Debug, Clone, Copy, Eq, PartialEq, thiserror::Error)]
#[error("assistant token-id vocabulary mapping does not match the target")]
pub struct TokenizerCompatibilityError;

/// Architecture-prepared assistant artifact and proven portable tokenizer compatibility.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExternalDraftArtifact<P> {
    /// Inspected, backend-neutral assistant materialization plan.
    pub preparation: P,
    /// Proof that the target and external assistant share one token-id vocabulary mapping.
    pub tokenizer_compatibility: TokenizerCompatibilityProof,
}

/// An external-drafting selection inseparably bound to its complete execution plan.
///
/// Core creates this value after validating the target selection and drafting
/// mode together. Native realization can therefore reject attempts to reuse a
/// selected assistant under another model, transformation, placement, or
/// proposal policy.
pub struct SelectedExecutionPlanDrafting<P> {
    execution_plan: ExecutionPlan,
    target_id: u64,
    external_artifact: Option<Box<ExternalDraftArtifact<P>>>,
}

impl<P> std::fmt::Debug for SelectedExecutionPlanDrafting<P> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SelectedExecutionPlanDrafting")
            .field("execution_plan", &self.execution_plan)
            .field("has_external_artifact", &self.external_artifact.is_some())
            .finish()
    }
}

impl<P> SelectedExecutionPlanDrafting<P> {
    /// Consumes this selection after proving it belongs to `plan`.
    ///
    /// Backend factory implementations use this at their realization boundary;
    /// a caller cannot extract and re-pair the selected assistant with another
    /// execution plan.
    pub fn into_external_artifact<B: BackendProvider, S: BackendSession<B>>(
        self,
        plan: &ExecutionPlan,
        target: &ModelRuntime<B, S>,
    ) -> Result<Option<ExternalDraftArtifact<P>>, AutomaticPlanningError> {
        if self.execution_plan != *plan {
            return Err(AutomaticPlanningError::Invalid(
                "selected drafting was established for a different execution plan".into(),
            ));
        }
        if target.execution_plan_target_id() != Some(self.target_id) {
            return Err(AutomaticPlanningError::Invalid(
                "selected drafting was established for a different realized target".into(),
            ));
        }
        Ok(self.external_artifact.map(|artifact| *artifact))
    }
}

/// Validated external-draft input bound to the exact realized target and plan.
pub struct ExternalDraftBinding<'a, B: BackendProvider> {
    placement: &'a crate::DraftPlacementPlan,
    backend: &'a B,
}

impl<'a, B: BackendProvider> ExternalDraftBinding<'a, B> {
    /// Returns the selected placement and native target.
    pub fn into_parts(self) -> (&'a crate::DraftPlacementPlan, &'a B) {
        (self.placement, self.backend)
    }
}

/// Backend-owned drafting resources realized for one complete execution plan.
pub enum RealizedDrafting<D> {
    /// Ordinary target-only decoding.
    Disabled,
    /// Draft heads embedded in the prepared target model.
    Embedded,
    /// Separately prepared assistant owned by the selected backend.
    External(D),
}

impl<D> RealizedDrafting<D> {
    /// Returns whether speculative execution is enabled.
    pub const fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Borrows the request-level draft selection when speculative execution is enabled.
    pub fn as_speculative_draft(&mut self) -> Option<SpeculativeDraft<'_, D>> {
        match self {
            Self::Disabled => None,
            Self::Embedded => Some(SpeculativeDraft::Embedded),
            Self::External(drafter) => Some(SpeculativeDraft::External(drafter)),
        }
    }

    /// Returns whether this plan owns a separately prepared assistant.
    pub const fn is_external(&self) -> bool {
        matches!(self, Self::External(_))
    }
}

/// Native placement and retirement for an already selected secondary execution payload.
pub trait DraftBindingResources: Sized {
    /// Selects the portable execution adapter appropriate for these native resources.
    type Generation;
    /// Provider that materializes independent decoder resources.
    type Backend: ModelLoadingBackend;
    /// Native parameter and queue context used by conditioned assistants.
    type AssistantBinder;
    /// Opaque value to retain while native work can reference it.
    type Payload: 'static;
    /// Retirement owner for the exact payload and queues.
    type Resources: crate::session_authority::RetainedExecutionPayload<Payload = Self::Payload>;

    /// Retains the selected assistant parameter context.
    fn assistant_binder(&self) -> Self::AssistantBinder;
    /// Supplies the exact native placement for an independent model.
    fn model_binding(
        &self,
    ) -> (
        &Self::Backend,
        <Self::Backend as ModelLoadingBackend>::Binding,
    );
    /// Settles initial materialization or transfers it to native retirement.
    fn finish_binding(
        self,
        payload: Self::Payload,
    ) -> Result<Self::Resources, AutomaticPlanningError>;
}

/// Portable external drafting selection over the exact retained target.
pub trait ExecutionPlanDraftAdmission<Catalog, B: ModelLoadingBackend> {
    /// Exact preparation retained by target admission.
    type TargetPreparation;
    /// Portable inspected preparation accepted by this policy.
    type Inspection;
    /// Exact prepared draft retained through native binding.
    type Selection;

    /// Selects the external artifact, when present, without creating native resources.
    fn select(
        self,
        plan: &ExecutionPlan,
        target: &SelectedExecutionPlanTarget<B, Catalog, Self::TargetPreparation>,
        artifact: Option<ExternalDraftArtifact<Self::Inspection>>,
    ) -> Result<Option<ExternalDraftArtifact<Self::Selection>>, AutomaticPlanningError>;
}

/// Portable construction of the selected draft through native binding mechanisms.
pub trait ExternalDraftConstruction<P, B, M>: ExecutionPlanDraftAdmission<P, B>
where
    B: ModelLoadingBackend,
{
    /// Installed draft returned by the mechanism provider.
    type Drafter;

    /// Calls the mechanisms required by the selected draft route.
    fn construct_external_draft(
        artifact: ExternalDraftArtifact<Self::Selection>,
        mechanisms: M,
        target_identity: &str,
    ) -> Result<Self::Drafter, AutomaticPlanningError>;
}

/// Draft inspection accepted by the factory's portable policy.
pub type DraftInspectionFor<F, P> =
    <<F as ExecutionPlanBackendFactory<P>>::DraftFacts as ExecutionPlanDraftAdmission<
        P,
        <F as ExecutionPlanBackendFactory<P>>::Backend,
    >>::Inspection;

/// Draft selection produced by the factory's portable policy.
pub type DraftSelectionFor<F, P> =
    <<F as ExecutionPlanBackendFactory<P>>::DraftFacts as ExecutionPlanDraftAdmission<
        P,
        <F as ExecutionPlanBackendFactory<P>>::Backend,
    >>::Selection;

/// Selects and creates an executable whole-model backend from a portable execution plan.
///
/// This deliberately operates above tensor primitives. An implementation maps
/// one complete [`DevicePlan`] and [`ExecutionPlan`] to mechanism facts and native
/// placement. The portable caller supplies the catalog through its retained
/// artifact inspection. Core verifies the preparation and target identities.
pub trait ExecutionPlanBackendFactory<P: Clone + std::fmt::Debug>: BackendHardware {
    /// Backend implementation created for the selected model/session.
    type Backend: ModelLoadingBackend;
    /// Portable preparation selected for the target artifact.
    type SourcePreparation: crate::ModelSourcePreparation<
        P,
        Prepared: crate::BindModelSources<Self::Backend>,
    >;
    /// Backend-owned separately prepared assistant type.
    type Drafter;

    /// Side-effect-free request and mechanism facts consumed by target admission.
    type TargetFacts: AdmissionFacts
        + ExecutionPlanTargetAdmission<P, Preparation = Self::SourcePreparation>;

    /// Portable per-load options owned by the caller and interpreted by composition.
    type TargetOptions: Default;

    /// Backend placement data paired with the cold admission request.
    type TargetBinding;

    /// Supplies portable admission inputs and retains backend placement data.
    fn target_inputs(
        &self,
        plan: &ExecutionPlan,
        options: Self::TargetOptions,
    ) -> Result<
        (
            <Self::TargetFacts as AdmissionFacts>::Inputs,
            Self::TargetBinding,
        ),
        AutomaticPlanningError,
    >;

    /// Retains native placement for later realization.
    fn bind_target_placement(
        &self,
        binding: Self::TargetBinding,
    ) -> Result<<Self::Backend as ModelLoadingBackend>::Binding, AutomaticPlanningError>;

    /// Side-effect-free mechanism facts consumed by external draft admission.
    type DraftFacts: AdmissionFacts
        + ExternalDraftConstruction<
            P,
            Self::Backend,
            Self::DraftBinding,
            Drafter = Self::Drafter,
            TargetPreparation = Self::SourcePreparation,
        >;

    /// Native resources and completion scope for the selected draft placement.
    type DraftBinding;

    /// Supplies native mechanism facts for portable external draft selection.
    fn draft_inputs(
        &self,
        plan: &ExecutionPlan,
    ) -> Result<<Self::DraftFacts as AdmissionFacts>::Inputs, AutomaticPlanningError>;

    /// Backend hook which owns device/queue construction for an established selection.
    ///
    /// Applications should call [`realize_execution_plan_target`] so portable
    /// validation cannot be bypassed accidentally.
    fn realize_target(
        &self,
        device: &DevicePlan,
        placement: &<Self::Backend as ModelLoadingBackend>::Binding,
    ) -> Result<Self::Backend, AutomaticPlanningError>;

    /// Opens the native binding scope for a draft on the retained target.
    fn begin_external_draft(
        &self,
        binding: ExternalDraftBinding<'_, Self::Backend>,
    ) -> Result<Self::DraftBinding, AutomaticPlanningError>;
}

/// Side-effect-free placement for an exact device and world assignment.
pub trait ColdPlanPlacement: BackendHardware {
    /// Native placement paired with a cold selection.
    type Placement;
    /// Validates an exact device and optional world-size/global-rank assignment.
    /// This query creates no device, queue, or communicator.
    fn plan_placement(
        &self,
        device: &DevicePlan,
        rank: Option<(usize, usize)>,
    ) -> Result<Self::Placement, AutomaticPlanningError>;
}

/// Parses a canonical `family:index` identifier for an adapter that uses indexed devices.
/// Family support, index limits, and physical discovery are adapter facts.
pub fn parse_indexed_device<'a>(
    device: &'a DevicePlan,
    backend: &str,
) -> Result<(&'a str, usize), AutomaticPlanningError> {
    let invalid = AutomaticPlanningError::Invalid;
    if device.backend().as_str() != backend {
        return Err(invalid(format!(
            "{backend} cannot bind backend {}",
            device.backend()
        )));
    }
    let id = device.device();
    let (family, index) = id
        .split_once(':')
        .filter(|(family, _)| !family.is_empty())
        .ok_or_else(|| invalid(format!("device identifier {id:?} must be family:index")))?;
    let index = index
        .parse::<usize>()
        .map_err(|error| invalid(format!("invalid device index: {error}")))?;
    let canonical = format!("{family}:{index}");
    if id != canonical {
        return Err(invalid(format!(
            "device identifier {id:?} is not canonical; use {canonical:?}"
        )));
    }
    Ok((family, index))
}

/// Compares the observed native world to the selected size and global rank.
pub fn validate_realized_world(
    selected: (usize, usize),
    realized: (usize, usize),
) -> Result<(), AutomaticPlanningError> {
    if selected != realized {
        return Err(AutomaticPlanningError::Invalid(format!(
            "native world size/rank {}/{} differs from retained selection {}/{}",
            realized.0, realized.1, selected.0, selected.1
        )));
    }
    Ok(())
}

/// Opens exact native resources for a portable execution plan.
pub trait ExecutionPlanNativeFactory: ColdPlanPlacement {
    /// Realized backend with its opaque draft payload representation.
    type Backend<D: 'static>: ModelLoadingBackend<Binding = Self::Placement>;
    /// Native parameter binding resources for a secondary model.
    type AssistantBinder;
    /// Native scope retaining exactly the supplied draft payload.
    type DraftBinding<D: 'static, P: 'static>: DraftBindingResources<
        Backend = Self::Backend<D>,
        AssistantBinder = Self::AssistantBinder,
        Payload = P,
    >;

    /// Realizes the already admitted placement.
    fn realize_placement<D: 'static>(
        &self,
        device: &DevicePlan,
        placement: &Self::Placement,
    ) -> Result<Self::Backend<D>, AutomaticPlanningError>;
    /// Opens native resources on the selected secondary placement.
    fn open_draft<D: 'static, P: 'static>(
        &self,
        binding: ExternalDraftBinding<'_, Self::Backend<D>>,
    ) -> Result<Self::DraftBinding<D, P>, AutomaticPlanningError>;
}

/// Portable policy composing a model catalog with independent native mechanisms.
pub trait ExecutionPlanComposition<F: ExecutionPlanNativeFactory>: Clone + std::fmt::Debug {
    /// Exact selected secondary dispatcher carried as an opaque type by the backend.
    type Dispatch: 'static;
    /// Model-independent retirement mechanisms protect this portable draft.
    type DraftPayload: 'static;
    /// Prepared checkpoint and execution selection retained through realization.
    type Preparation: crate::ModelSourcePreparation<
        Self,
        Prepared: crate::BindModelSources<F::Backend<Self::Dispatch>>,
    >;
    /// Portable target and cold inspection facts.
    type TargetFacts: AdmissionFacts
        + ExecutionPlanTargetAdmission<Self, Preparation = Self::Preparation>;
    /// Portable secondary-model admission and construction.
    type DraftFacts: AdmissionFacts
        + ExternalDraftConstruction<
            Self,
            F::Backend<Self::Dispatch>,
            F::DraftBinding<Self::Dispatch, Self::DraftPayload>,
            TargetPreparation = Self::Preparation,
        >;

    /// Portable options for one exact target.
    type TargetOptions: Default;
    /// Projects the optional world-size/global-rank assignment from caller policy.
    fn target_rank(options: &Self::TargetOptions) -> Option<(usize, usize)>;

    /// Projects exact mechanism inputs into the portable target policy.
    fn target_inputs(
        factory: &F,
        device: Option<&DevicePlan>,
        options: Self::TargetOptions,
        support: Result<(), AutomaticPlanningError>,
    ) -> <Self::TargetFacts as AdmissionFacts>::Inputs;
    /// Projects exact mechanism inputs into the portable secondary-model policy.
    fn draft_inputs(
        factory: &F,
        plan: &ExecutionPlan,
    ) -> Result<<Self::DraftFacts as AdmissionFacts>::Inputs, AutomaticPlanningError>;
}

impl<F, P> ExecutionPlanBackendFactory<P> for F
where
    F: ExecutionPlanNativeFactory,
    P: ExecutionPlanComposition<F>,
{
    type Backend = F::Backend<P::Dispatch>;
    type SourcePreparation = P::Preparation;
    type TargetFacts = P::TargetFacts;
    type TargetOptions = P::TargetOptions;
    type TargetBinding = Result<F::Placement, AutomaticPlanningError>;
    type DraftFacts = P::DraftFacts;
    type DraftBinding = F::DraftBinding<P::Dispatch, P::DraftPayload>;
    type Drafter =
        <P::DraftFacts as ExternalDraftConstruction<P, Self::Backend, Self::DraftBinding>>::Drafter;

    fn target_inputs(
        &self,
        plan: &ExecutionPlan,
        options: Self::TargetOptions,
    ) -> Result<
        (
            <Self::TargetFacts as AdmissionFacts>::Inputs,
            Self::TargetBinding,
        ),
        AutomaticPlanningError,
    > {
        let placement = self.plan_placement(plan.device(), P::target_rank(&options));
        let support = placement.as_ref().map(|_| ()).map_err(Clone::clone);
        Ok((
            P::target_inputs(self, Some(plan.device()), options, support),
            placement,
        ))
    }

    fn bind_target_placement(
        &self,
        placement: Self::TargetBinding,
    ) -> Result<F::Placement, AutomaticPlanningError> {
        placement
    }

    fn draft_inputs(
        &self,
        plan: &ExecutionPlan,
    ) -> Result<<Self::DraftFacts as AdmissionFacts>::Inputs, AutomaticPlanningError> {
        P::draft_inputs(self, plan)
    }

    fn realize_target(
        &self,
        device: &DevicePlan,
        placement: &F::Placement,
    ) -> Result<Self::Backend, AutomaticPlanningError> {
        self.realize_placement(device, placement)
    }

    fn begin_external_draft(
        &self,
        binding: ExternalDraftBinding<'_, Self::Backend>,
    ) -> Result<Self::DraftBinding, AutomaticPlanningError> {
        self.open_draft(binding)
    }
}

impl<F, P> AutomaticPlanningBackend<P> for F
where
    F: ExecutionPlanNativeFactory,
    P: ExecutionPlanComposition<F>,
    P::TargetFacts: AutomaticModelPlanning<P>,
{
    type Inspection = <P::TargetFacts as AutomaticModelPlanning<P>>::Artifact;
    type ModelFacts<'a>
        = P::TargetFacts
    where
        F: 'a;

    fn planning_inputs(
        &self,
        plan: Option<&ExecutionPlan>,
    ) -> Result<<Self::ModelFacts<'_> as AdmissionFacts>::Inputs, AutomaticPlanningError> {
        let support = match plan {
            Some(plan) => self.plan_placement(plan.device(), None).map(|_| ()),
            None => Ok(()),
        };
        Ok(P::target_inputs(
            self,
            plan.map(ExecutionPlan::device),
            P::TargetOptions::default(),
            support,
        ))
    }
}

/// Validates and selects the target portion before any native realization.
pub fn select_execution_plan_target<
    F: ExecutionPlanBackendFactory<P>,
    P: Clone + std::fmt::Debug,
>(
    factory: &F,
    plan: &ExecutionPlan,
    inspection: ArtifactInspection<P>,
    options: F::TargetOptions,
) -> Result<SelectedExecutionPlanTargetFor<F, P>, AutomaticPlanningError> {
    let expected_backend = factory.backend_id();
    if plan.device.backend != expected_backend {
        return Err(AutomaticPlanningError::Invalid(format!(
            "execution plan selects backend {} but factory owns {}",
            plan.device.backend, expected_backend
        )));
    }
    plan.validate_structure()
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;

    let (inputs, binding) = factory.target_inputs(plan, options)?;
    let facts = F::TargetFacts::from_inputs(inputs);
    let inspection = facts
        .project_inspection(inspection)
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;
    let selection = facts.select(&inspection, plan)?;
    selection
        .policy
        .validate_session_capabilities(&selection.capabilities)
        .map_err(|error| AutomaticPlanningError::Unsupported {
            reason: error.to_string(),
        })?;
    let preparation = plan_model_preparation(inspection, selection.policy, selection.capabilities)
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;
    let placement = factory.bind_target_placement(binding)?;
    let selected = crate::SelectedModelBinding::new(selection.selected, placement);
    Ok(SelectedExecutionPlanTarget {
        execution_plan: plan.clone(),
        preparation: Box::new(crate::backend::SelectedModelPreparation::new(
            preparation,
            selected,
        )),
        target_id: next_execution_plan_target_id()?,
        report: selection.report,
    })
}

/// Realizes native target resources for an already validated selection.
pub fn realize_execution_plan_target<
    F: ExecutionPlanBackendFactory<P>,
    P: Clone + std::fmt::Debug,
>(
    factory: &F,
    plan: &ExecutionPlan,
    selected: SelectedExecutionPlanTargetFor<F, P>,
) -> Result<ExecutionPlanTarget<F::Backend, P, F::SourcePreparation>, AutomaticPlanningError> {
    let expected_backend = factory.backend_id();
    if plan.device.backend != expected_backend {
        return Err(AutomaticPlanningError::Invalid(format!(
            "execution plan selects backend {} but factory owns {}",
            plan.device.backend, expected_backend
        )));
    }
    plan.validate_structure()
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;
    if selected.execution_plan != *plan {
        return Err(AutomaticPlanningError::Invalid(
            "selected target was established for a different execution plan".into(),
        ));
    }
    let backend =
        factory.realize_target(plan.device(), selected.selected_preparation().native())?;
    let descriptor = backend.descriptor();
    if descriptor.name() != expected_backend.as_str() {
        return Err(AutomaticPlanningError::Invalid(format!(
            "factory identity {} does not match realized backend {}",
            expected_backend,
            descriptor.name()
        )));
    }
    let devices = backend
        .devices()
        .map_err(|error| AutomaticPlanningError::Backend {
            operation: "realize_execution_plan_devices",
            message: error.to_string(),
        })?;
    let capabilities = devices
        .iter()
        .find_map(|(device, capabilities)| {
            (device.id() == plan.device.device).then_some(capabilities)
        })
        .ok_or_else(|| {
            AutomaticPlanningError::Invalid(format!(
                "realized backend {} does not expose selected device {}",
                expected_backend, plan.device.device
            ))
        })?;
    plan.validate_device_capabilities(capabilities)
        .map_err(|error| AutomaticPlanningError::Unsupported {
            reason: error.to_string(),
        })?;
    Ok(ExecutionPlanTarget::new(backend, selected))
}

/// Validates and realizes the drafting portion of a portable execution plan.
pub fn realize_execution_plan_drafting<
    F: ExecutionPlanBackendFactory<P>,
    P: Clone + std::fmt::Debug,
    S: BackendSession<F::Backend>,
>(
    factory: &F,
    plan: &ExecutionPlan,
    target: &ModelRuntime<F::Backend, S>,
    selected: SelectedExecutionPlanDrafting<DraftSelectionFor<F, P>>,
) -> Result<RealizedDrafting<F::Drafter>, AutomaticPlanningError> {
    let artifact = selected.into_external_artifact(plan, target)?;
    match (&plan.drafting, artifact) {
        (DraftingPlan::Disabled, None) => Ok(RealizedDrafting::Disabled),
        (DraftingPlan::Embedded { .. }, None) => {
            let capability = target.session().speculative_capability();
            if !capability.is_ready_for(crate::SpeculativeDraftSource::Embedded) {
                return Err(AutomaticPlanningError::Invalid(format!(
                    "execution plan selects embedded drafting but target capability is {capability:?}"
                )));
            }
            Ok(RealizedDrafting::Embedded)
        }
        (DraftingPlan::External { placement, .. }, Some(artifact)) => {
            let target_identity = target.session().draft_target_identity().ok_or_else(|| {
                AutomaticPlanningError::Invalid(
                    "selected target session cannot bind an external draft".into(),
                )
            })?;
            let mechanisms = factory.begin_external_draft(ExternalDraftBinding {
                placement,
                backend: target.backend(),
            })?;
            F::DraftFacts::construct_external_draft(artifact, mechanisms, target_identity)
                .map(RealizedDrafting::External)
        }
        (DraftingPlan::External { .. }, None) => Err(AutomaticPlanningError::Invalid(
            "external drafting requires proven tokenizer compatibility".into(),
        )),
        (DraftingPlan::Disabled | DraftingPlan::Embedded { .. }, Some(_)) => {
            Err(AutomaticPlanningError::Invalid(
                "tokenizer compatibility was supplied for a plan without an external assistant"
                    .into(),
            ))
        }
    }
}

/// Selects drafting materialization before any native target realization.
pub fn select_execution_plan_drafting<
    F: ExecutionPlanBackendFactory<P>,
    P: Clone + std::fmt::Debug,
>(
    factory: &F,
    plan: &ExecutionPlan,
    target: &SelectedExecutionPlanTargetFor<F, P>,
    external_artifact: Option<ExternalDraftArtifact<DraftInspectionFor<F, P>>>,
) -> Result<SelectedExecutionPlanDrafting<DraftSelectionFor<F, P>>, AutomaticPlanningError> {
    if target.execution_plan != *plan {
        return Err(AutomaticPlanningError::Invalid(
            "selected target was established for a different execution plan".into(),
        ));
    }
    match (&plan.drafting, external_artifact.as_ref()) {
        (DraftingPlan::External { .. }, None) => {
            return Err(AutomaticPlanningError::Invalid(
                "external drafting requires proven tokenizer compatibility".into(),
            ));
        }
        (DraftingPlan::Disabled | DraftingPlan::Embedded { .. }, Some(_)) => {
            return Err(AutomaticPlanningError::Invalid(
                "tokenizer compatibility was supplied for a plan without an external assistant"
                    .into(),
            ));
        }
        _ => {}
    }
    let external_artifact = F::DraftFacts::from_inputs(factory.draft_inputs(plan)?).select(
        plan,
        target,
        external_artifact,
    )?;
    Ok(SelectedExecutionPlanDrafting {
        execution_plan: plan.clone(),
        target_id: target.target_id,
        external_artifact: external_artifact.map(Box::new),
    })
}

/// Failure produced by portable planning or its selected backend adapter.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum AutomaticPlanningError {
    /// A portable request or policy invariant is invalid.
    #[error("automatic planning error: {0}")]
    Invalid(String),
    /// The selected policies cannot be admitted within the planning memory budgets.
    #[error("automatic planning memory limit: {reason}")]
    ResourceExhausted {
        /// Memory evidence and per-policy rejection details.
        reason: String,
    },
    /// The selected backend or hardware lacks a required capability.
    #[error("automatic planning unsupported: {reason}")]
    Unsupported {
        /// Capability or policy rejection details.
        reason: String,
    },
    /// A selected backend observation or admission operation failed.
    #[error("automatic planning backend failed during {operation}: {message}")]
    Backend {
        /// Stable high-level operation name.
        operation: &'static str,
        /// Backend-provided context.
        message: String,
    },
}

/// Backend-neutral automatic planner.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize, Default)]
pub struct AutomaticPlanner {
    policy: AutomaticPlannerPolicy,
}

impl AutomaticPlanner {
    /// Creates a planner with an explicit, serializable policy.
    pub fn new(policy: AutomaticPlannerPolicy) -> Self {
        Self { policy }
    }

    /// Returns the policy used for subsequent planning calls.
    pub fn policy(&self) -> &AutomaticPlannerPolicy {
        &self.policy
    }

    /// Selects a plan using only portable policy and backend observations.
    pub fn plan<B: AutomaticPlanningBackend<P>, P>(
        &self,
        backend: &B,
        request: &AutomaticPlanRequest,
    ) -> Result<ExecutionPlanReport, AutomaticPlanningError> {
        Ok(self.plan_retained(backend, request)?.into_parts().0)
    }

    /// Selects a plan and retains the one artifact inspection shared by every probe.
    pub fn plan_retained<B: AutomaticPlanningBackend<P>, P>(
        &self,
        backend: &B,
        request: &AutomaticPlanRequest,
    ) -> Result<RetainedAutomaticPlan<B::Inspection>, AutomaticPlanningError> {
        self.plan_retained_with_overrides(backend, request, |plan, _| Ok(plan.clone()))
    }

    /// Plans with caller-owned overrides applied before every candidate admission and probe.
    ///
    /// The override function must be deterministic and idempotent. It receives the retained
    /// architecture observations and must preserve the request's device and single-device
    /// topology. Feedback is eligible only when its measured plan already satisfies overrides.
    pub fn plan_retained_with_overrides<B: AutomaticPlanningBackend<P>, P>(
        &self,
        backend: &B,
        request: &AutomaticPlanRequest,
        overrides: impl Fn(
            &ExecutionPlan,
            &ModelResourceProfile,
        ) -> Result<ExecutionPlan, AutomaticPlanningError>,
    ) -> Result<RetainedAutomaticPlan<B::Inspection>, AutomaticPlanningError> {
        validate_request(request, &self.policy)?;
        let backend = &PlanningValidation {
            backend,
            catalog: std::marker::PhantomData::<fn() -> P>,
            admissions: Default::default(),
            bounds: Default::default(),
            peaks: Default::default(),
        };
        let backend_id = backend.backend_id();
        if request.device.backend != backend_id {
            return Err(AutomaticPlanningError::Invalid(format!(
                "selected planning backend {} cannot plan device owned by {}",
                backend_id, request.device.backend
            )));
        }
        let hardware = backend.discover_hardware()?;
        validate_device(&hardware, &request.device)?;
        let (mut resources, inspection) = backend.inspect_resources(&request.model_path)?;
        let selected_device =
            selected_device(&hardware, &request.device).expect("validated device is present");
        let device_capacity = memory_basis(
            observed_u64(&selected_device.available_memory_bytes),
            observed_u64(&selected_device.total_memory_bytes)
                .or_else(|| observed_u64(&hardware.physical_memory_bytes)),
            hardware.physical_memory_semantics,
        );
        let host_capacity = memory_basis(
            observed_u64(&hardware.available_memory_bytes),
            observed_u64(&hardware.physical_memory_bytes),
            hardware.physical_memory_semantics,
        );
        let device_capacity =
            if hardware.physical_memory_semantics == HardwareMemorySemantics::Unified {
                match (device_capacity, host_capacity) {
                    (Some(device), Some(host)) => Some(device.min(host)),
                    (device, host) => device.or(host),
                }
            } else {
                device_capacity
            };
        let device_budget = budget(
            device_capacity,
            self.policy.device_memory_fallback_bytes,
            self.policy.memory_headroom_percent,
        );
        let host_budget = budget(
            host_capacity,
            self.policy.host_memory_fallback_bytes,
            self.policy.memory_headroom_percent,
        );
        let model_bytes = observed_u64(&resources.materialized_parameter_bytes)
            .or_else(|| observed_u64(&resources.stored_tensor_bytes));
        let embedded_capacity = resources.embedded_draft_capacity.value().copied();
        let drafting = match embedded_capacity.filter(|capacity| *capacity > 0) {
            Some(capacity) => DraftingPlan::Embedded {
                max_draft_tokens: self.policy.embedded_mtp_draft_tokens.min(capacity),
                lookahead: true,
                adaptive_lookahead: true,
            },
            None => DraftingPlan::Disabled,
        };
        let mut candidates = base_candidates(
            request.device.clone(),
            device_budget,
            host_budget,
            &self.policy,
        );
        for candidate in &mut candidates {
            candidate.drafting = drafting.clone();
            *candidate = overrides(candidate, &resources)?;
        }
        let forced_full_residency = candidates
            .iter()
            .all(|candidate| matches!(candidate.residency(), ResidencyPlan::FullyResident));
        let mut entries = vec![PlanExplanationEntry {
            level: PlanExplanationLevel::Decision,
            code: "single_device_scope".into(),
            detail: format!(
                "automatic planning is restricted to {}:{} with {}% memory headroom",
                request.device.backend, request.device.device, self.policy.memory_headroom_percent
            ),
        }];
        entries.push(PlanExplanationEntry {
            level: PlanExplanationLevel::Decision,
            code: "residency_memory_budget".into(),
            detail: format!(
                "parameter estimate: {}; device budget: {} bytes; host budget: {} bytes after headroom",
                model_bytes.map_or_else(|| "unavailable".into(), |bytes| format!("{bytes} bytes")),
                device_budget,
                host_budget,
            ),
        });
        let default_weights = observed_u64(&resources.materialized_parameter_bytes);
        let resident_evidence = |peaks: Option<CandidateMemoryPeaks>| {
            peaks.unwrap_or(CandidateMemoryPeaks {
                materialized_bytes: default_weights,
                ..Default::default()
            })
        };
        let resident_fits = |peaks| {
            let peaks = resident_evidence(peaks);
            peaks
                .fits(device_budget, host_budget)
                .unwrap_or_else(|| peaks.allows_resident_attempt(device_budget, host_budget))
        };
        let mut selected = None;
        let mut provisional_resident = false;
        let mut rejected_device_minima = Vec::new();
        for candidate in candidates {
            validate_candidate(&candidate, request)?;
            let mut admission = backend.admit_candidate(&inspection, &candidate)?;
            let peaks = admission
                .supported
                .then(|| {
                    backend.memory_peaks(
                        &inspection,
                        &candidate,
                        &hardware,
                        request.memory_workload,
                    )
                })
                .flatten();
            let fit = peaks.and_then(|p| p.fits(device_budget, host_budget));
            let resident = matches!(candidate.residency(), ResidencyPlan::FullyResident);
            let fits = if resident {
                resident_fits(peaks)
            } else {
                peaks
                    .and_then(|p| p.bounded_fit(device_budget, host_budget))
                    .unwrap_or_else(|| match candidate.residency() {
                        ResidencyPlan::FullyResident => unreachable!(),
                        ResidencyPlan::LayerwiseHost {
                            host_budget_bytes, ..
                        } => {
                            let capacity = host_budget_bytes.unwrap_or(host_budget);
                            model_bytes.is_some_and(|bytes| {
                                bytes
                                    <= if hardware.physical_memory_semantics
                                        == HardwareMemorySemantics::Unified
                                    {
                                        capacity.saturating_mul(2)
                                    } else {
                                        capacity
                                    }
                            })
                        }
                        ResidencyPlan::DenseDiskStream { .. } => true,
                    })
            };
            if let Some(peaks) = peaks {
                let bytes = |value: Option<u64>| {
                    value.map_or_else(|| "unknown".into(), |n| format!("{n} bytes"))
                };
                let host = peaks.separate_host.map_or_else(String::new, |p| {
                    format!(
                        "; separate host loading {}, generation {}, budget {host_budget} bytes",
                        p.loading, p.generation
                    )
                });
                entries.push(PlanExplanationEntry {
                    level: PlanExplanationLevel::Decision,
                    code: "candidate_memory_peak".into(),
                    detail: format!(
                        "{:?}: materialized weights {}, largest conversion workspace {}; loading {}, generation {}, budget {device_budget} bytes{host}",
                        candidate.residency(), bytes(peaks.materialized_bytes), bytes(peaks.conversion_bytes), peaks.execution.loading, peaks.execution.generation,
                    ),
                });
            }
            if !fits
                && admission.supported
                && !forced_full_residency
                && candidate.expert_cache().is_none()
                && matches!(candidate.residency(), ResidencyPlan::FullyResident)
            {
                if let Some(cache) = peaks.and_then(|p| {
                    p.bounded_experts(
                        device_budget,
                        host_budget,
                        hardware.physical_memory_semantics,
                    )
                }) {
                    let bounded = overrides(
                        &candidate.clone().with_expert_cache(Some(cache)),
                        &resources,
                    )?;
                    validate_candidate(&bounded, request)?;
                    if bounded.expert_cache().is_some()
                        && backend.admit_candidate(&inspection, &bounded)?.supported
                        && backend
                            .memory_peaks(&inspection, &bounded, &hardware, request.memory_workload)
                            .and_then(|p| p.fits(device_budget, host_budget))
                            == Some(true)
                    {
                        entries.push(PlanExplanationEntry {
                            level: PlanExplanationLevel::Decision,
                            code: "expert_cache_selected".into(),
                            detail: "ordinary weights fit, with remaining headroom assigned to an independent expert cache".into(),
                        });
                        selected = Some(bounded);
                        break;
                    }
                }
            }
            if !fits && admission.supported {
                let evidence = if resident {
                    resident_evidence(peaks)
                } else {
                    peaks.unwrap_or_default()
                };
                let mut device_minimum = evidence
                    .execution
                    .loading
                    .lower_bytes
                    .max(evidence.execution.generation.lower_bytes);
                if resident {
                    if let Some(weights) = evidence.materialized_bytes {
                        device_minimum = device_minimum
                            .max(weights.saturating_add(evidence.conversion_bytes.unwrap_or(0)));
                    }
                }
                rejected_device_minima.push(device_minimum);
                let mut detail = if peaks.is_none()
                    && (!resident || evidence.materialized_bytes.is_none())
                {
                    format!("device minimum unknown, budget {device_budget} bytes")
                } else {
                    format!("device minimum {device_minimum} bytes, budget {device_budget} bytes")
                };
                if peaks.is_some() {
                    detail.push_str(&format!(
                        " (loading {}, generation {})",
                        evidence.execution.loading, evidence.execution.generation
                    ));
                }
                if let Some(pool) = evidence.separate_host {
                    detail.push_str(&format!(
                        ", host loading {}, generation {}, budget {host_budget} bytes",
                        pool.loading, pool.generation
                    ));
                } else if let ResidencyPlan::LayerwiseHost {
                    host_budget_bytes, ..
                } = candidate.residency()
                {
                    if let Some(bytes) = model_bytes {
                        detail.push_str(&format!(
                            ", parameter estimate {bytes} bytes, host budget {} bytes",
                            host_budget_bytes.unwrap_or(host_budget)
                        ));
                    }
                }
                if resident && fit.is_none() {
                    detail.push_str(&format!(", uncertain peak: {} bytes of device budget available for known work after the additional uncertainty reserve", PlanningMemoryRange::uncertain_budget(device_budget)));
                }
                admission.supported = false;
                admission.rejection = Some(detail);
            }
            if let Some(required) = probe_candidate(
                backend,
                &inspection,
                &candidate,
                device_budget,
                &mut admission,
                &mut resources,
            )? {
                rejected_device_minima.push(required);
            }
            if admission.supported {
                provisional_resident = resident && fit.is_none();
                selected = Some(candidate);
                break;
            }
            entries.push(PlanExplanationEntry {
                level: PlanExplanationLevel::Rejection,
                code: match candidate.residency() {
                    ResidencyPlan::FullyResident => "fully_resident_not_admitted",
                    ResidencyPlan::LayerwiseHost { .. } => "layerwise_not_admitted",
                    ResidencyPlan::DenseDiskStream { .. } => "disk_stream_not_admitted",
                }
                .into(),
                detail: format!("{:?}: {}", candidate.residency(), rejection(&admission)),
            });
        }
        let mut plan = selected.ok_or_else(|| {
            let details = entries
                .iter()
                .filter(|entry| entry.level == PlanExplanationLevel::Rejection)
                .map(|entry| entry.detail.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            let Some(minimum) = rejected_device_minima.into_iter().min() else {
                return AutomaticPlanningError::Unsupported { reason: details };
            };
            let summary = if minimum > device_budget {
                format!("needs at least {minimum} bytes of device memory within the planning budget")
            } else {
                "no policy fits the planning memory limits with the available evidence".into()
            };
            let free = observed_u64(&selected_device.available_memory_bytes)
                .map_or_else(|| "unknown".into(), |n| format!("{n} bytes"));
            let capacity = device_capacity.map_or_else(
                || format!("fallback budget {device_budget} bytes"),
                |n| format!("planning capacity {n} bytes, {} bytes reserved ({}% headroom), budget {device_budget} bytes",
                    n.saturating_sub(device_budget), self.policy.memory_headroom_percent),
            );
            AutomaticPlanningError::ResourceExhausted {
                reason: format!("{summary}; free device memory {free}, {capacity}; {details}"),
            }
        })?;
        let mut summary = match plan.residency() {
            ResidencyPlan::FullyResident if plan.expert_cache().is_some() => {
                "selected resident ordinary weights and a bounded expert cache"
            }
            ResidencyPlan::FullyResident if provisional_resident => {
                "selected fully resident execution provisionally with headroom for uncertain peak memory"
            }
            ResidencyPlan::FullyResident => {
                "selected fully resident execution for the lowest expected latency"
            }
            ResidencyPlan::LayerwiseHost { .. } => {
                "selected host-backed layerwise execution with a validated bounded device window"
            }
            ResidencyPlan::DenseDiskStream { .. } => "selected bounded dense disk streaming",
        }
        .to_string();

        if !matches!(plan.residency(), ResidencyPlan::FullyResident)
            && plan.expert_cache().is_none()
        {
            let expert_plan =
                overrides(&with_expert_cache(plan.clone(), &self.policy), &resources)?;
            validate_candidate(&expert_plan, request)?;
            let mut expert = backend.admit_candidate(&inspection, &expert_plan)?;
            probe_candidate(
                backend,
                &inspection,
                &expert_plan,
                device_budget,
                &mut expert,
                &mut resources,
            )?;
            if expert.supported
                && expert_plan.expert_cache().is_some()
                && backend
                    .memory_peaks(
                        &inspection,
                        &expert_plan,
                        &hardware,
                        request.memory_workload,
                    )
                    .and_then(|p| p.bounded_fit(device_budget, host_budget))
                    != Some(false)
            {
                plan = expert_plan;
                entries.push(PlanExplanationEntry {
                    level: PlanExplanationLevel::Decision,
                    code: "expert_cache_selected".into(),
                    detail: "the backend admitted independent routed-expert caching".into(),
                });
            }
        }

        let full_residency_fits = matches!(plan.residency(), ResidencyPlan::FullyResident)
            && plan.expert_cache().is_none()
            && backend
                .memory_peaks(&inspection, &plan, &hardware, request.memory_workload)
                .and_then(|peaks| peaks.fits(device_budget, host_budget))
                == Some(true);
        if let Some((feedback, samples, median)) = select_feedback_plan(
            backend,
            &inspection,
            request,
            &hardware,
            &resources,
            &self.policy,
            &overrides,
        )?
        .filter(|(feedback, _, _)| {
            let resident = matches!(feedback.residency(), ResidencyPlan::FullyResident);
            let peaks =
                backend.memory_peaks(&inspection, feedback, &hardware, request.memory_workload);
            (!full_residency_fits || (resident && feedback.expert_cache().is_none()))
                && if resident {
                    resident_fits(peaks)
                } else {
                    peaks.and_then(|p| p.bounded_fit(device_budget, host_budget)) != Some(false)
                }
        }) {
            plan = feedback;
            summary = format!(
                "selected a previously observed plan at {median:.2} median decode tokens/s"
            );
            entries.push(PlanExplanationEntry {
                level: PlanExplanationLevel::Decision,
                code: "prior_telemetry_selected".into(),
                detail: format!("selected using {samples} matching runtime sample(s)"),
            });
        }

        if let DraftingPlan::Embedded {
            max_draft_tokens, ..
        } = plan.drafting
        {
            entries.push(PlanExplanationEntry {
                level: PlanExplanationLevel::Decision,
                code: "embedded_mtp_selected".into(),
                detail: format!("selected {max_draft_tokens} embedded draft token(s); architecture capacity is {}", embedded_capacity.map_or_else(|| "unknown".into(), |capacity| capacity.to_string())),
            });
        }

        let final_admission = backend.admit_candidate(&inspection, &plan)?;
        if !final_admission.supported {
            return Err(AutomaticPlanningError::Unsupported {
                reason: rejection(&final_admission).into(),
            });
        }
        if !matches!(plan.residency(), ResidencyPlan::FullyResident) {
            let mut final_probe = final_admission;
            let shortfall = probe_candidate(
                backend,
                &inspection,
                &plan,
                device_budget,
                &mut final_probe,
                &mut resources,
            )?;
            if !final_probe.supported {
                let reason = rejection(&final_probe).into();
                return Err(if shortfall.is_some() {
                    AutomaticPlanningError::ResourceExhausted { reason }
                } else {
                    AutomaticPlanningError::Unsupported { reason }
                });
            }
        }
        let report = ExecutionPlanReport {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            hardware,
            resources,
            plan,
            explanation: PlanExplanation { summary, entries },
        };
        Ok(RetainedAutomaticPlan { report, inspection })
    }
}

fn observed_u64(value: &Observed<u64>) -> Option<u64> {
    value.value().copied()
}

fn validate_request(
    request: &AutomaticPlanRequest,
    policy: &AutomaticPlannerPolicy,
) -> Result<(), AutomaticPlanningError> {
    if request.schema_version != AUTOMATIC_SCHEMA_VERSION {
        return Err(AutomaticPlanningError::Invalid(format!(
            "automatic request schema {} does not match supported schema {}",
            request.schema_version, AUTOMATIC_SCHEMA_VERSION
        )));
    }
    if policy.device_memory_fallback_bytes == 0 || policy.host_memory_fallback_bytes == 0 {
        return Err(AutomaticPlanningError::Invalid(
            "automatic fallback memory budgets must be greater than zero".into(),
        ));
    }
    if request.memory_workload.batch_size == 0 || request.memory_workload.input.model_positions == 0
    {
        return Err(AutomaticPlanningError::Invalid(
            "automatic memory workload requires positive input positions and batch size".into(),
        ));
    }
    if policy.memory_headroom_percent >= 100
        || policy.expert_cache_share_percent == 0
        || policy.expert_cache_share_percent >= 100
        || policy.device_layer_window == 0
        || policy.max_cached_shards == 0
        || policy.embedded_mtp_draft_tokens == 0
        || policy.minimum_feedback_tokens == 0
    {
        return Err(AutomaticPlanningError::Invalid(
            "automatic percentage and count policy values are outside their valid ranges".into(),
        ));
    }
    Ok(())
}

fn selected_device<'a>(
    hardware: &'a HardwareProfile,
    device: &DevicePlan,
) -> Option<&'a HardwareDeviceProfile> {
    hardware
        .backends
        .iter()
        .find(|backend| backend.backend == device.backend && backend.available)
        .and_then(|backend| backend.devices.iter().find(|item| item.id == device.device))
}

fn validate_device(
    hardware: &HardwareProfile,
    device: &DevicePlan,
) -> Result<(), AutomaticPlanningError> {
    selected_device(hardware, device)
        .map(|_| ())
        .ok_or_else(|| AutomaticPlanningError::Unsupported {
            reason: format!(
                "hardware discovery did not report available {} device {}",
                device.backend, device.device
            ),
        })
}

fn memory_basis(
    available: Option<u64>,
    physical: Option<u64>,
    semantics: HardwareMemorySemantics,
) -> Option<u64> {
    available.or_else(|| {
        (semantics == HardwareMemorySemantics::Unified)
            .then_some(physical)
            .flatten()
    })
}

fn budget(available: Option<u64>, fallback: u64, headroom_percent: u8) -> u64 {
    available
        .map(|bytes| bytes.saturating_mul(u64::from(100 - headroom_percent)) / 100)
        .unwrap_or(fallback)
        .max(1)
}

fn base_candidates(
    device: DevicePlan,
    device_budget: u64,
    host_budget: u64,
    policy: &AutomaticPlannerPolicy,
) -> [ExecutionPlan; 3] {
    let mut resident = ExecutionPlan::fully_resident(device);
    resident.max_cached_shards = policy.max_cached_shards;
    let mut layerwise = resident.clone();
    layerwise.residency = ResidencyPlan::LayerwiseHost {
        device_layer_window: policy.device_layer_window,
        device_budget_bytes: Some(device_budget),
        host_budget_bytes: Some(host_budget),
    };
    let mut disk = resident.clone();
    disk.residency = ResidencyPlan::DenseDiskStream {
        device_budget_bytes: device_budget,
        host_budget_bytes: host_budget,
        host_lookahead: usize::from(host_budget > 0) * 2,
        background_queue: usize::from(host_budget > 0) * 2,
    };
    [resident, layerwise, disk]
}

fn validate_candidate(
    plan: &ExecutionPlan,
    request: &AutomaticPlanRequest,
) -> Result<(), AutomaticPlanningError> {
    plan.validate_structure()
        .map_err(|error| AutomaticPlanningError::Invalid(error.to_string()))?;
    if plan.device != request.device
        || plan.topology
            != crate::topology::ParallelTopology::new(1, 1, 1, 1).expect("singleton topology")
    {
        return Err(AutomaticPlanningError::Invalid(
            "automatic overrides must preserve the selected device and singleton topology".into(),
        ));
    }
    Ok(())
}

fn probe_candidate<B: AutomaticPlanningBackend<P>, P>(
    backend: &PlanningValidation<'_, B, P>,
    inspection: &B::Inspection,
    plan: &ExecutionPlan,
    default_device_budget: u64,
    admission: &mut CandidateAdmission,
    resources: &mut ModelResourceProfile,
) -> Result<Option<u64>, AutomaticPlanningError> {
    let budget = match plan.residency() {
        ResidencyPlan::FullyResident => return Ok(None),
        ResidencyPlan::LayerwiseHost {
            device_budget_bytes,
            ..
        } => device_budget_bytes.unwrap_or(default_device_budget),
        ResidencyPlan::DenseDiskStream {
            device_budget_bytes,
            ..
        } => *device_budget_bytes,
    };
    if !admission.supported {
        return Ok(None);
    }
    let requirement = match backend.bounded_residency_requirement(inspection, plan) {
        Err(AutomaticPlanningError::Unsupported { reason }) => {
            admission.supported = false;
            admission.rejection = Some(reason);
            return Ok(None);
        }
        result => result?,
    };
    if requirement.required_bytes > budget {
        admission.supported = false;
        admission.rejection = Some(format!(
            "device budget {budget} bytes cannot contain {} pinned static bytes plus the depth-{} device window ({} bytes, {} total)",
            requirement.static_bytes,
            requirement.depth,
            requirement.window_bytes,
            requirement.required_bytes
        ));
    }
    resources.pinned_parameter_bytes =
        Observed::exact(requirement.static_bytes, "validated backend parameter plan");
    if matches!(plan.residency(), ResidencyPlan::DenseDiskStream { .. }) {
        resources.largest_adjacent_execution_groups_bytes =
            Observed::exact(requirement.window_bytes, "validated backend parameter plan");
    } else {
        resources.largest_execution_group_bytes =
            Observed::exact(requirement.window_bytes, "validated backend parameter plan");
    }
    Ok((requirement.required_bytes > budget).then_some(requirement.required_bytes))
}

fn rejection(admission: &CandidateAdmission) -> &str {
    admission.rejection.as_deref().unwrap_or("not admitted")
}

fn with_expert_cache(mut plan: ExecutionPlan, policy: &AutomaticPlannerPolicy) -> ExecutionPlan {
    let split = |bytes: u64, percent: u8| bytes.saturating_mul(u64::from(percent)) / 100;
    let ordinary_share = 100 - policy.expert_cache_share_percent;
    let (device_budget, host_budget) = match &mut plan.residency {
        ResidencyPlan::FullyResident => (
            policy.device_memory_fallback_bytes,
            policy.host_memory_fallback_bytes,
        ),
        ResidencyPlan::LayerwiseHost {
            device_budget_bytes,
            host_budget_bytes,
            ..
        } => {
            let device = device_budget_bytes.unwrap_or(policy.device_memory_fallback_bytes);
            let host = host_budget_bytes.unwrap_or(policy.host_memory_fallback_bytes);
            *device_budget_bytes = Some(split(device, ordinary_share).max(1));
            *host_budget_bytes = Some(split(host, ordinary_share).max(1));
            (device, host)
        }
        ResidencyPlan::DenseDiskStream {
            device_budget_bytes,
            host_budget_bytes,
            ..
        } => {
            let (device, host) = (*device_budget_bytes, *host_budget_bytes);
            *device_budget_bytes = split(device, ordinary_share).max(1);
            *host_budget_bytes = split(host, ordinary_share).max(1);
            (device, host)
        }
    };
    let scratch = (1_u64 << 30).min(device_budget.max(1));
    plan.expert_cache = Some(ExpertCachePlan {
        device_budget_bytes: Some(split(device_budget, policy.expert_cache_share_percent).max(1)),
        host_budget_bytes: Some(split(host_budget, policy.expert_cache_share_percent).max(1)),
        scratch_bytes: scratch,
        prefill_bank_bytes: scratch,
        eviction_policy: crate::residency::CacheEvictionPolicy::LeastRecentlyUsed,
    });
    plan
}

fn select_feedback_plan<B: AutomaticPlanningBackend<P>, P>(
    backend: &PlanningValidation<'_, B, P>,
    inspection: &B::Inspection,
    request: &AutomaticPlanRequest,
    hardware: &HardwareProfile,
    resources: &ModelResourceProfile,
    policy: &AutomaticPlannerPolicy,
    overrides: &impl Fn(
        &ExecutionPlan,
        &ModelResourceProfile,
    ) -> Result<ExecutionPlan, AutomaticPlanningError>,
) -> Result<Option<(ExecutionPlan, usize, f64)>, AutomaticPlanningError> {
    let mut groups: Vec<(ExecutionPlan, Vec<f64>)> = Vec::new();
    for telemetry in &request.prior_telemetry {
        let (Some(plan), Some(prior_hardware), Some(prior_resources)) = (
            telemetry.plan.as_ref(),
            telemetry.hardware.as_ref(),
            telemetry.resources.as_ref(),
        ) else {
            continue;
        };
        if telemetry.schema_version != AUTOMATIC_SCHEMA_VERSION
            || telemetry.generated_tokens < policy.minimum_feedback_tokens
            || plan.device != request.device
            || prior_resources.path != resources.path
            || prior_resources.artifact_format != resources.artifact_format
            || prior_resources.model_family != resources.model_family
            || prior_hardware.operating_system != hardware.operating_system
            || prior_hardware.architecture != hardware.architecture
            || matches!(plan.drafting, DraftingPlan::External { .. })
            || overrides(plan, resources)? != *plan
            || matches!(plan.drafting, DraftingPlan::Embedded { max_draft_tokens, .. }
                if !resources.embedded_draft_capacity.value().is_some_and(|capacity| max_draft_tokens <= *capacity))
        {
            continue;
        }
        let rate = telemetry
            .timing
            .decode_token_rate
            .filter(|value| value.is_finite() && *value > 0.0)
            .or_else(|| {
                (telemetry.timing.token_rate.is_finite() && telemetry.timing.token_rate > 0.0)
                    .then_some(telemetry.timing.token_rate)
            });
        let Some(rate) = rate else { continue };
        if let Some((_, rates)) = groups.iter_mut().find(|(candidate, _)| candidate == plan) {
            rates.push(rate);
        } else {
            groups.push((plan.clone(), vec![rate]));
        }
    }
    let mut accepted = Vec::new();
    for (plan, mut rates) in groups {
        if validate_candidate(&plan, request).is_err()
            || !backend.admit_candidate(inspection, &plan)?.supported
        {
            continue;
        }
        rates.sort_by(f64::total_cmp);
        let middle = rates.len() / 2;
        let median = if rates.len() % 2 == 0 {
            (rates[middle - 1] + rates[middle]) / 2.0
        } else {
            rates[middle]
        };
        accepted.push((plan, rates.len(), median));
    }
    Ok(accepted
        .into_iter()
        .max_by(|left, right| left.2.total_cmp(&right.2)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::BackendId;

    #[test]
    fn physical_memory_semantics_preserve_unknown_and_separate_capacity() {
        use crate::capability::PhysicalMemorySemantics;
        for (physical, hardware) in [
            (
                PhysicalMemorySemantics::Unified,
                HardwareMemorySemantics::Unified,
            ),
            (
                PhysicalMemorySemantics::SeparateTiers,
                HardwareMemorySemantics::SeparateTiers,
            ),
            (
                PhysicalMemorySemantics::Unknown,
                HardwareMemorySemantics::Unknown,
            ),
        ] {
            assert_eq!(HardwareMemorySemantics::from(physical), hardware);
        }
    }

    struct MockPlanningBackend {
        model_bytes: u64,
        embedded_layers: usize,
        embedded_capacity: Option<usize>,
        required_cached_shards: Option<usize>,
    }

    impl Default for MockPlanningBackend {
        fn default() -> Self {
            Self {
                model_bytes: 2 << 30,
                embedded_layers: 0,
                embedded_capacity: Some(0),
                required_cached_shards: None,
            }
        }
    }

    impl BackendHardware for MockPlanningBackend {
        fn backend_id(&self) -> BackendId {
            BackendId::new("mock").unwrap()
        }

        fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
            Ok(HardwareProfile {
                schema_version: AUTOMATIC_SCHEMA_VERSION,
                operating_system: "test".into(),
                architecture: "mock".into(),
                logical_cpu_count: Observed::exact(8, "fixture"),
                physical_memory_bytes: Observed::exact(32 << 30, "fixture"),
                available_memory_bytes: Observed::exact(24 << 30, "fixture"),
                physical_memory_semantics: HardwareMemorySemantics::SeparateTiers,
                backends: vec![HardwareBackendProfile {
                    backend: BackendId::new("mock").unwrap(),
                    available: true,
                    detail: None,
                    devices: vec![HardwareDeviceProfile {
                        id: "gpu:0".into(),
                        kind: HardwareDeviceKind::Gpu,
                        family: "gpu".into(),
                        index: 0,
                        total_memory_bytes: Observed::exact(16 << 30, "fixture"),
                        available_memory_bytes: Observed::exact(12 << 30, "fixture"),
                    }],
                }],
            })
        }
    }

    impl AutomaticPlanningBackend<()> for MockPlanningBackend {
        type Inspection = ();

        type ModelFacts<'a> = &'a Self;

        fn planning_inputs(
            &self,
            _: Option<&ExecutionPlan>,
        ) -> Result<&Self, AutomaticPlanningError> {
            Ok(self)
        }
    }

    impl<'a> AdmissionFacts for &'a MockPlanningBackend {
        type Inputs = &'a MockPlanningBackend;
        fn from_inputs(input: Self::Inputs) -> Self {
            input
        }
    }

    impl AutomaticModelPlanning<()> for &MockPlanningBackend {
        type Artifact = ();

        fn inspect(
            self,
            path: &std::path::Path,
        ) -> Result<(ModelResourceProfile, Self::Artifact), AutomaticPlanningError> {
            let mut profile =
                ModelResourceProfile::unmeasured(path.into(), ArtifactFormat::SafeTensors);
            profile.model_family = Some("llama".into());
            profile.embedded_draft_layers =
                Observed::exact(self.embedded_layers, "normalized architecture fixture");
            profile.embedded_draft_capacity = self.embedded_capacity.map_or_else(
                || Observed::unavailable("unknown fixture capacity"),
                |capacity| Observed::exact(capacity, "architecture contract fixture"),
            );
            profile.stored_tensor_bytes = Observed::exact(self.model_bytes, "fixture");
            profile.materialized_parameter_bytes = Observed::exact(self.model_bytes, "fixture");
            Ok((profile, ()))
        }

        fn admit(
            self,
            _inspection: &Self::Artifact,
            plan: &ExecutionPlan,
        ) -> Result<CandidateAdmission, AutomaticPlanningError> {
            let rejection = if matches!(plan.drafting(), DraftingPlan::Embedded { max_draft_tokens, .. } if *max_draft_tokens > self.embedded_capacity.unwrap_or(0))
            {
                Some("draft capacity exceeded".into())
            } else if self
                .required_cached_shards
                .is_some_and(|required| plan.max_cached_shards() != required)
            {
                Some("cached-shard override missing".into())
            } else {
                None
            };
            Ok(CandidateAdmission {
                supported: rejection.is_none(),
                rejection,
            })
        }

        fn bounded_requirement(
            self,
            _inspection: &Self::Artifact,
            _plan: &ExecutionPlan,
        ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
            Ok(BoundedResidencyRequirement {
                static_bytes: 1 << 20,
                window_bytes: 2 << 20,
                required_bytes: 3 << 20,
                depth: 1,
            })
        }
    }

    #[test]
    fn neutral_planner_selects_bounded_residency_and_embedded_drafting() {
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let report = AutomaticPlanner::default()
            .plan(
                &MockPlanningBackend {
                    model_bytes: 11 << 30,
                    embedded_layers: 2,
                    embedded_capacity: Some(2),
                    ..MockPlanningBackend::default()
                },
                &request,
            )
            .unwrap();
        assert!(matches!(
            report.plan.residency,
            ResidencyPlan::LayerwiseHost { .. }
        ));
        assert!(matches!(
            report.plan.drafting,
            DraftingPlan::Embedded { .. }
        ));
        assert_eq!(
            observed_u64(&report.resources.pinned_parameter_bytes),
            Some(1 << 20)
        );
    }

    #[test]
    fn automatic_resident_selection_reserves_headroom_from_available_memory() {
        // The device has 16 GiB total but only 12 GiB available. Ten GiB would fit
        // with a complete forecast; without one, three quarters of the post-reserve budget is available.
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        for (model_gib, resident) in [(8, true), (9, false), (11, false)] {
            let report = AutomaticPlanner::default()
                .plan(
                    &MockPlanningBackend {
                        model_bytes: model_gib << 30,
                        ..MockPlanningBackend::default()
                    },
                    &request,
                )
                .unwrap();
            assert_eq!(
                matches!(report.plan.residency(), ResidencyPlan::FullyResident),
                resident,
            );
        }
    }

    #[test]
    fn automatic_draft_width_respects_capacity_instead_of_physical_depth() {
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        for (capacity, expected) in [
            (Some(1), 1),
            (Some(2), 2),
            (Some(8), 3),
            (Some(0), 0),
            (None, 0),
        ] {
            let backend = MockPlanningBackend {
                embedded_layers: 1,
                embedded_capacity: capacity,
                ..MockPlanningBackend::default()
            };
            let report = AutomaticPlanner::default()
                .plan(&backend, &request)
                .unwrap();
            match report.plan.drafting() {
                DraftingPlan::Embedded {
                    max_draft_tokens, ..
                } => assert_eq!(*max_draft_tokens, expected),
                DraftingPlan::Disabled => assert_eq!(expected, 0),
                other => panic!("unexpected drafting {other:?}"),
            }
        }
    }

    #[test]
    fn explicit_draft_width_is_validated_without_silent_clamping() {
        let backend = MockPlanningBackend {
            embedded_layers: 1,
            embedded_capacity: Some(1),
            ..MockPlanningBackend::default()
        };
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let error = AutomaticPlanner::default()
            .plan_retained_with_overrides(&backend, &request, |plan, _| {
                Ok(plan.clone().with_drafting(DraftingPlan::Embedded {
                    max_draft_tokens: 3,
                    lookahead: false,
                    adaptive_lookahead: false,
                }))
            })
            .err()
            .unwrap();
        assert!(
            matches!(error, AutomaticPlanningError::Unsupported { reason } if reason.contains("draft capacity exceeded"))
        );
    }

    #[test]
    fn resource_documents_without_capacity_remain_unknown() {
        let mut profile =
            ModelResourceProfile::unmeasured("model".into(), ArtifactFormat::SafeTensors);
        profile.embedded_draft_layers = Observed::exact(1, "legacy depth");
        let mut encoded = serde_json::to_value(profile).unwrap();
        encoded
            .as_object_mut()
            .unwrap()
            .remove("embedded_draft_capacity");
        let decoded: ModelResourceProfile = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded.embedded_draft_layers.value(), Some(&1));
        assert_eq!(decoded.embedded_draft_capacity.value(), None);
    }

    #[test]
    fn selected_backend_identity_fails_closed() {
        let request =
            AutomaticPlanRequest::new("model", DevicePlan::new("other", "gpu:0").unwrap());
        assert!(matches!(
            AutomaticPlanner::default().plan(&MockPlanningBackend::default(), &request),
            Err(AutomaticPlanningError::Invalid(message))
                if message.contains("cannot plan device")
        ));
    }

    #[test]
    fn tokenizer_compatibility_requires_identical_vocabularies() {
        let fingerprint = [7; 32];
        let proof = TokenizerCompatibilityProof::prove(fingerprint, fingerprint).unwrap();
        assert_eq!(proof.fingerprint(), fingerprint);
        assert_eq!(proof.validate_target(fingerprint), Ok(()));
        assert_eq!(
            proof.validate_target([8; 32]),
            Err(TokenizerCompatibilityError)
        );
        assert_eq!(
            TokenizerCompatibilityProof::prove(fingerprint, [8; 32]),
            Err(TokenizerCompatibilityError)
        );
    }

    struct RetainedPlanningBackend {
        inner: MockPlanningBackend,
        inspections: std::cell::Cell<usize>,
        admissions: std::cell::RefCell<Vec<ExecutionPlan>>,
        bounded_probes: std::cell::RefCell<Vec<ExecutionPlan>>,
    }

    impl BackendHardware for RetainedPlanningBackend {
        fn backend_id(&self) -> BackendId {
            self.inner.backend_id()
        }

        fn discover_hardware(&self) -> Result<HardwareProfile, AutomaticPlanningError> {
            self.inner.discover_hardware()
        }
    }

    impl AutomaticPlanningBackend<()> for RetainedPlanningBackend {
        type Inspection = usize;

        type ModelFacts<'a> = &'a Self;

        fn planning_inputs(
            &self,
            _: Option<&ExecutionPlan>,
        ) -> Result<&Self, AutomaticPlanningError> {
            Ok(self)
        }
    }

    impl<'a> AdmissionFacts for &'a RetainedPlanningBackend {
        type Inputs = &'a RetainedPlanningBackend;
        fn from_inputs(input: Self::Inputs) -> Self {
            input
        }
    }

    impl AutomaticModelPlanning<()> for &RetainedPlanningBackend {
        type Artifact = usize;

        fn inspect(
            self,
            path: &std::path::Path,
        ) -> Result<(ModelResourceProfile, Self::Artifact), AutomaticPlanningError> {
            self.inspections.set(self.inspections.get() + 1);
            self.inner
                .inspect_resources(path)
                .map(|(resources, ())| (resources, 7))
        }

        fn admit(
            self,
            inspection: &Self::Artifact,
            plan: &ExecutionPlan,
        ) -> Result<CandidateAdmission, AutomaticPlanningError> {
            assert_eq!(*inspection, 7, "every admission must reuse one inspection");
            self.admissions.borrow_mut().push(plan.clone());
            self.inner.admit_candidate(&(), plan)
        }

        fn bounded_requirement(
            self,
            inspection: &Self::Artifact,
            plan: &ExecutionPlan,
        ) -> Result<BoundedResidencyRequirement, AutomaticPlanningError> {
            assert_eq!(
                *inspection, 7,
                "every bounded probe must reuse one inspection"
            );
            self.bounded_probes.borrow_mut().push(plan.clone());
            self.inner.bounded_residency_requirement(&(), plan)
        }
    }

    #[test]
    fn automatic_planning_validates_each_exact_candidate_once_and_retains_the_final_proof() {
        let backend = RetainedPlanningBackend {
            inner: MockPlanningBackend {
                model_bytes: 11 << 30,
                embedded_layers: 2,
                embedded_capacity: Some(2),
                ..MockPlanningBackend::default()
            },
            inspections: std::cell::Cell::new(0),
            admissions: std::cell::RefCell::new(Vec::new()),
            bounded_probes: std::cell::RefCell::new(Vec::new()),
        };
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let retained = AutomaticPlanner::default()
            .plan_retained(&backend, &request)
            .unwrap();
        assert_eq!(backend.inspections.get(), 1);
        for candidates in [&backend.admissions, &backend.bounded_probes] {
            let candidates = candidates.borrow();
            for (index, candidate) in candidates.iter().enumerate() {
                assert!(
                    !candidates[..index].contains(candidate),
                    "candidate was validated twice: {candidate:?}"
                );
            }
        }
        assert_eq!(
            backend.admissions.borrow().last(),
            Some(&retained.report().plan)
        );
        assert_eq!(
            backend.bounded_probes.borrow().last(),
            Some(&retained.report().plan),
            "drafting/expert/feedback mutations must be exact-probed, not only their base candidate"
        );
        assert!(matches!(
            retained.report().plan.drafting(),
            DraftingPlan::Embedded { .. }
        ));
        let (_, inspection) = retained.into_parts();
        assert_eq!(inspection, 7);
    }

    #[test]
    fn overrides_precede_every_admission_and_probe_including_expert_cache() {
        let backend = RetainedPlanningBackend {
            inner: MockPlanningBackend {
                model_bytes: 64 << 30,
                embedded_layers: 1,
                embedded_capacity: Some(1),
                required_cached_shards: Some(7),
            },
            inspections: std::cell::Cell::new(0),
            admissions: std::cell::RefCell::new(Vec::new()),
            bounded_probes: std::cell::RefCell::new(Vec::new()),
        };
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        assert!(AutomaticPlanner::default()
            .plan(&backend, &request)
            .is_err());
        backend.admissions.borrow_mut().clear();
        backend.inspections.set(0);
        let retained = AutomaticPlanner::default()
            .plan_retained_with_overrides(&backend, &request, |plan, _| {
                Ok(plan
                    .clone()
                    .with_drafting(DraftingPlan::Disabled)
                    .with_max_cached_shards(7)
                    .with_residency(ResidencyPlan::DenseDiskStream {
                        device_budget_bytes: 8 << 20,
                        host_budget_bytes: 16 << 20,
                        host_lookahead: 1,
                        background_queue: 1,
                    }))
            })
            .unwrap();
        assert_eq!(backend.inspections.get(), 1);
        assert!(retained.report().plan.expert_cache().is_some());
        for plan in backend
            .admissions
            .borrow()
            .iter()
            .chain(backend.bounded_probes.borrow().iter())
        {
            assert_eq!(plan.max_cached_shards(), 7);
            assert_eq!(plan.drafting(), &DraftingPlan::Disabled);
            assert!(
                matches!(plan.residency(), ResidencyPlan::DenseDiskStream { device_budget_bytes, .. } if *device_budget_bytes == 8 << 20)
            );
        }
        assert_eq!(
            backend.bounded_probes.borrow().last(),
            Some(&retained.report().plan)
        );
    }

    #[test]
    fn overridden_device_budget_is_used_for_candidate_probes() {
        let backend = MockPlanningBackend::default();
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let error = AutomaticPlanner::default()
            .plan_retained_with_overrides(&backend, &request, |plan, _| {
                Ok(plan.clone().with_residency(ResidencyPlan::DenseDiskStream {
                    device_budget_bytes: 1 << 20,
                    host_budget_bytes: 16 << 20,
                    host_lookahead: 1,
                    background_queue: 1,
                }))
            })
            .err()
            .unwrap();
        assert!(error
            .to_string()
            .contains("device budget 1048576 bytes cannot contain"));
    }

    #[test]
    fn automatic_feedback_cannot_select_an_uninspected_external_assistant() {
        let backend = MockPlanningBackend::default();
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let hardware = backend.discover_hardware().unwrap();
        let resources = backend.inspect_resources(&request.model_path).unwrap().0;
        let external = ExecutionPlan::fully_resident(request.device.clone()).with_drafting(
            DraftingPlan::External {
                residency: crate::ResidencyPlan::FullyResident,
                model: "missing-assistant".into(),
                placement: crate::execution::DraftPlacementPlan::Target,
                max_draft_tokens: 2,
                lookahead: false,
                adaptive_lookahead: false,
            },
        );
        let telemetry = ExecutionTelemetry {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            effective_model_type: "fixture".into(),
            plan: Some(external),
            plan_explanation: None,
            hardware: Some(hardware),
            resources: Some(resources),
            prompt_tokens: 1,
            generated_tokens: 1,
            stop_reason: "length".into(),
            timing: TimingTelemetry::new(
                Duration::from_secs(1),
                Duration::from_secs(1),
                None,
                100,
                Duration::from_secs(2),
            ),
            allocator: None,
            residency: None,
            expert_cache: None,
            speculative: None,
        };

        let report = AutomaticPlanner::default()
            .plan(&backend, &request.with_prior_telemetry([telemetry]))
            .unwrap();

        assert!(matches!(report.plan.drafting(), DraftingPlan::Disabled));
        assert!(!report
            .explanation
            .entries
            .iter()
            .any(|entry| entry.code == "prior_telemetry_selected"));
    }

    #[test]
    fn feedback_must_satisfy_current_capacity_and_explicit_overrides() {
        let backend = MockPlanningBackend {
            embedded_layers: 1,
            embedded_capacity: Some(1),
            ..MockPlanningBackend::default()
        };
        let request = AutomaticPlanRequest::new("model", DevicePlan::new("mock", "gpu:0").unwrap());
        let measured = |width| ExecutionTelemetry {
            schema_version: AUTOMATIC_SCHEMA_VERSION,
            effective_model_type: "fixture".into(),
            plan: Some(
                ExecutionPlan::fully_resident(request.device.clone()).with_drafting(
                    DraftingPlan::Embedded {
                        max_draft_tokens: width,
                        lookahead: false,
                        adaptive_lookahead: false,
                    },
                ),
            ),
            plan_explanation: None,
            hardware: Some(backend.discover_hardware().unwrap()),
            resources: Some(backend.inspect_resources(&request.model_path).unwrap().0),
            prompt_tokens: 1,
            generated_tokens: 10,
            stop_reason: "length".into(),
            timing: TimingTelemetry::new(
                Duration::from_secs(1),
                Duration::from_secs(1),
                None,
                100,
                Duration::from_secs(2),
            ),
            allocator: None,
            residency: None,
            expert_cache: None,
            speculative: None,
        };
        let request = request
            .clone()
            .with_prior_telemetry([measured(1), measured(8)]);
        let report = AutomaticPlanner::default()
            .plan(&backend, &request)
            .unwrap();
        assert!(report
            .explanation
            .entries
            .iter()
            .any(|entry| entry.code == "prior_telemetry_selected"));
        assert!(matches!(
            report.plan.drafting(),
            DraftingPlan::Embedded {
                max_draft_tokens: 1,
                lookahead: false,
                ..
            }
        ));
        let retained = AutomaticPlanner::default()
            .plan_retained_with_overrides(&backend, &request, |plan, _| {
                Ok(plan.clone().with_drafting(DraftingPlan::Disabled))
            })
            .unwrap();
        assert_eq!(retained.report().plan.drafting(), &DraftingPlan::Disabled);
        assert!(!retained
            .report()
            .explanation
            .entries
            .iter()
            .any(|entry| entry.code == "prior_telemetry_selected"));
    }

    #[test]
    fn zero_duration_rates_are_finite() {
        let timing = TimingTelemetry::new(
            Duration::ZERO,
            Duration::ZERO,
            Some(Duration::ZERO),
            3,
            Duration::ZERO,
        );
        assert_eq!(timing.token_rate, 0.0);
        assert_eq!(timing.decode_token_rate, Some(0.0));
    }
}
