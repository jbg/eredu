//! Portable execution-plan and telemetry schemas.

mod media_sources;
pub use media_sources::MediaCompanionSources;

use crate::{
    backend::{DeviceCapabilities, SessionCapabilities},
    residency::CacheEvictionPolicy,
    topology::ParallelTopology,
};
use serde::{Deserialize, Serialize};

/// Schema version shared by execution-plan documents.
pub const EXECUTION_PLAN_SCHEMA_VERSION: u32 = 4;

/// Default bound for simultaneously open checkpoint payload sources.
pub const DEFAULT_MAX_CACHED_SHARDS: usize = 4;

/// Stable, extensible identity of an execution backend.
///
/// Core deliberately does not enumerate implementations. Values such as
/// Concrete implementations are registered by their backend adapters.
#[derive(Debug, Clone, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct BackendId(String);

impl BackendId {
    /// Creates a non-empty backend identifier.
    pub fn new(value: impl Into<String>) -> Result<Self, ExecutionPlanError> {
        let value = value.into();
        if value.trim().is_empty() {
            return Err(ExecutionPlanError::EmptyBackendId);
        }
        Ok(Self(value))
    }

    /// Returns the stable adapter-defined identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for BackendId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for BackendId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Backend and device selected for one complete model session.
#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct DevicePlan {
    /// Backend adapter identity.
    pub(crate) backend: BackendId,
    /// Backend-stable device identifier.
    pub(crate) device: String,
}

impl<'de> Deserialize<'de> for DevicePlan {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawDevicePlan {
            backend: BackendId,
            device: String,
        }

        let raw = RawDevicePlan::deserialize(deserializer)?;
        Self::new(raw.backend.0, raw.device).map_err(serde::de::Error::custom)
    }
}

impl DevicePlan {
    /// Creates a validated backend/device selection.
    pub fn new(
        backend: impl Into<String>,
        device: impl Into<String>,
    ) -> Result<Self, ExecutionPlanError> {
        let device = device.into();
        if device.trim().is_empty() {
            return Err(ExecutionPlanError::EmptyDeviceId);
        }
        Ok(Self {
            backend: BackendId::new(backend)?,
            device,
        })
    }

    /// Selected backend identity.
    pub const fn backend(&self) -> &BackendId {
        &self.backend
    }
    /// Backend-stable device identifier.
    pub fn device(&self) -> &str {
        &self.device
    }
}

/// Static weight placement selected by an execution plan.
#[derive(Debug, Default, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResidencyPlan {
    /// Retain all selected weights on the execution device.
    #[default]
    FullyResident,
    /// Retain repeated groups on the host and promote a bounded device window.
    LayerwiseHost {
        /// Maximum repeated groups resident on the device.
        device_layer_window: usize,
        /// Logical device parameter budget.
        #[serde(skip_serializing_if = "Option::is_none")]
        device_budget_bytes: Option<u64>,
        /// Charged host-transfer budget.
        #[serde(skip_serializing_if = "Option::is_none")]
        host_budget_bytes: Option<u64>,
    },
    /// Stream repeated groups through disk, host, and device caches.
    DenseDiskStream {
        /// Finite logical device budget.
        device_budget_bytes: u64,
        /// Finite charged host budget.
        host_budget_bytes: u64,
        /// Protected host lookahead.
        host_lookahead: usize,
        /// Background materialization queue capacity.
        background_queue: usize,
    },
}

/// Optional independent routed-expert cache selected by a plan.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExpertCachePlan {
    /// Logical device expert-cache budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) device_budget_bytes: Option<u64>,
    /// Charged host expert-cache budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) host_budget_bytes: Option<u64>,
    /// Hard compact-bank scratch bound.
    pub(crate) scratch_bytes: u64,
    /// Soft prefill compact-bank target.
    pub(crate) prefill_bank_bytes: u64,
    /// Deterministic eviction ordering for independently cached experts.
    pub(crate) eviction_policy: CacheEvictionPolicy,
}

impl ExpertCachePlan {
    /// Creates one independent routed-parameter cache plan.
    pub const fn new(
        device_budget_bytes: Option<u64>,
        host_budget_bytes: Option<u64>,
        scratch_bytes: u64,
        prefill_bank_bytes: u64,
        eviction_policy: CacheEvictionPolicy,
    ) -> Self {
        Self {
            device_budget_bytes,
            host_budget_bytes,
            scratch_bytes,
            prefill_bank_bytes,
            eviction_policy,
        }
    }
    /// Logical device cache budget.
    pub const fn device_budget_bytes(&self) -> Option<u64> {
        self.device_budget_bytes
    }
    /// Charged host cache budget.
    pub const fn host_budget_bytes(&self) -> Option<u64> {
        self.host_budget_bytes
    }
    /// Hard compact-bank scratch bound.
    pub const fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }
    /// Soft prefill compact-bank target.
    pub const fn prefill_bank_bytes(&self) -> u64 {
        self.prefill_bank_bytes
    }
    /// Deterministic eviction ordering.
    pub const fn eviction_policy(&self) -> CacheEvictionPolicy {
        self.eviction_policy
    }
}

/// Speculative decoding selected by an execution plan.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum DraftingPlan {
    /// Ordinary target-only decoding.
    Disabled,
    /// Use checkpoint-embedded prediction heads.
    Embedded {
        /// Maximum proposals per verification round.
        max_draft_tokens: usize,
        /// Whether same-request optimistic lookahead is enabled.
        lookahead: bool,
        /// Whether deterministic adaptive lookahead is enabled.
        adaptive_lookahead: bool,
    },
    /// Use an explicitly supplied external assistant.
    External {
        /// Independent assistant parameter placement and budgets.
        #[serde(default)]
        residency: ResidencyPlan,
        /// Assistant artifact path or identifier.
        model: String,
        /// Backend/device placement used for assistant execution.
        placement: DraftPlacementPlan,
        /// Maximum proposals per verification round.
        max_draft_tokens: usize,
        /// Whether same-request optimistic lookahead is enabled.
        lookahead: bool,
        /// Whether deterministic adaptive lookahead is enabled.
        adaptive_lookahead: bool,
    },
}

impl DraftingPlan {
    /// Returns the maximum proposal count selected for each verification round.
    pub const fn max_draft_tokens(&self) -> Option<usize> {
        match self {
            Self::Disabled => None,
            Self::Embedded {
                max_draft_tokens, ..
            }
            | Self::External {
                max_draft_tokens, ..
            } => Some(*max_draft_tokens),
        }
    }

    /// Returns whether the selected plan enables same-request lookahead.
    pub const fn lookahead(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Embedded { lookahead, .. } | Self::External { lookahead, .. } => *lookahead,
        }
    }

    /// Returns whether deterministic adaptive lookahead is selected.
    pub const fn adaptive_lookahead(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Embedded {
                adaptive_lookahead, ..
            }
            | Self::External {
                adaptive_lookahead, ..
            } => *adaptive_lookahead,
        }
    }
}

/// External assistant placement selected by an execution plan.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum DraftPlacementPlan {
    /// Reuse the target execution context.
    Target,
    /// Use an explicit backend/device selection.
    Device {
        /// Explicit process-local assistant device.
        device: DevicePlan,
    },
}

impl DraftPlacementPlan {
    /// Returns the draft device, resolving target reuse against the selected target.
    pub fn execution_device<'a>(&'a self, target: &'a DevicePlan) -> &'a DevicePlan {
        match self {
            Self::Target => target,
            Self::Device { device } => device,
        }
    }

    /// Resolves target/draft topology from the portable plan before queue construction.
    pub fn execution_topology(&self, target: &DevicePlan) -> crate::SpeculativeExecutionTopology {
        match self {
            Self::Target => crate::SpeculativeExecutionTopology::Single,
            Self::Device { device } if device == target => {
                crate::SpeculativeExecutionTopology::SameDeviceSplit
            }
            Self::Device { .. } => crate::SpeculativeExecutionTopology::CrossDeviceSplit,
        }
    }
}

/// Optional load-time transformation applied to checkpoint weights.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[non_exhaustive]
pub enum WeightTransformationPlan {
    /// Preserve checkpoint-native weight encodings.
    PreserveCheckpoint,
    /// Convert eligible weights to grouped affine quantization while loading.
    Affine {
        /// Quantized bits per weight.
        bits: i32,
        /// Adjacent weights sharing quantization parameters.
        group_size: i32,
    },
    /// Convert eligible weights to MXFP4 while loading.
    MxFp4,
}

/// Separately stored low-rank parameters for shared-backbone drafting.
/// The architecture validates the declared base and every parameter before loading.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct DraftAdapterSource {
    path: std::path::PathBuf,
    expected_base: String,
}

impl DraftAdapterSource {
    /// Selects an adapter directory and the independently expected base repository.
    pub fn new(path: impl Into<std::path::PathBuf>, expected_base: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            expected_base: expected_base.into(),
        }
    }
    /// Directory containing adapter configuration and SafeTensors parameters.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
    /// Expected base identity checked against the adapter declaration.
    pub fn expected_base(&self) -> &str {
        &self.expected_base
    }
}

/// Finite paging limits for model execution state, independent of prompt-cache
/// storage. No disk spill is enabled by this plan.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct PagedStatePlan {
    /// Positions per sealed state block.
    pub block_size_tokens: u32,
    /// Device-resident mutable-state allowance.
    pub device_bytes: u64,
    /// Host-resident mutable-state allowance.
    pub host_bytes: u64,
}
impl PagedStatePlan {
    /// Creates validated state limits without allocating storage.
    pub fn new(
        block_size_tokens: u32,
        device_bytes: u64,
        host_bytes: u64,
    ) -> Result<Self, ExecutionPlanError> {
        let plan = Self {
            block_size_tokens,
            device_bytes,
            host_bytes,
        };
        plan.validate()?;
        Ok(plan)
    }
    fn validate(&self) -> Result<(), ExecutionPlanError> {
        if self.block_size_tokens == 0
            || self.block_size_tokens > i32::MAX as u32
            || self.device_bytes == 0
        {
            return Err(ExecutionPlanError::InvalidPagedState);
        }
        Ok(())
    }
}

/// A concrete, backend-neutral set of model/session execution choices.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    /// Version of this serialized plan schema.
    pub(crate) schema_version: u32,
    /// Backend and process-local device selected for the whole session.
    pub(crate) device: DevicePlan,
    /// Distributed Cartesian topology.
    pub(crate) topology: ParallelTopology,
    /// Ordinary static-weight placement.
    pub(crate) residency: ResidencyPlan,
    /// Optional model-scoped conversion retention override; absent selects the managed default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) parameter_conversion_retention:
        Option<crate::residency::ParameterConversionRetentionPolicy>,
    /// Explicit storage policy for file-backed prepared weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prepared_checkpoint_cache:
        Option<oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
    /// Optional transformation applied while checkpoint weights are loaded.
    pub(crate) weight_transformation: WeightTransformationPlan,
    /// Maximum number of checkpoint shards or readers retained simultaneously.
    pub(crate) max_cached_shards: usize,
    /// Independent routed-expert cache, when enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) expert_cache: Option<ExpertCachePlan>,
    /// Speculative decoding configuration.
    pub(crate) drafting: DraftingPlan,
    /// Optional artifact supplying the selected embedded prediction parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prediction_source: Option<std::path::PathBuf>,
    /// Optional separately admitted shared-backbone draft parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) draft_adapter: Option<DraftAdapterSource>,
    /// Explicit independent input-tower sources.
    #[serde(default, skip_serializing_if = "MediaCompanionSources::is_empty")]
    pub(crate) media_companions: MediaCompanionSources,
    /// Capabilities which the selected device must provide.
    pub(crate) required_device_capabilities: DeviceCapabilities,
    /// Capabilities which the exact prepared session must provide.
    pub(crate) required_session_capabilities: SessionCapabilities,
    /// Explicitly requires persisted prompt-prefix import/export independently of cache residency.
    #[serde(default, skip_serializing_if = "is_false")]
    pub(crate) prompt_cache_persistence: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) paged_state: Option<PagedStatePlan>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl ExecutionPlan {
    /// Creates the minimal fully-resident, target-only plan for one device.
    pub fn fully_resident(device: DevicePlan) -> Self {
        Self {
            schema_version: EXECUTION_PLAN_SCHEMA_VERSION,
            device,
            topology: ParallelTopology::new(1, 1, 1, 1).expect("the singleton topology is valid"),
            residency: ResidencyPlan::FullyResident,
            parameter_conversion_retention: None,
            prepared_checkpoint_cache: None,
            weight_transformation: WeightTransformationPlan::PreserveCheckpoint,
            max_cached_shards: DEFAULT_MAX_CACHED_SHARDS,
            expert_cache: None,
            drafting: DraftingPlan::Disabled,
            prediction_source: None,
            draft_adapter: None,
            media_companions: MediaCompanionSources::default(),
            required_device_capabilities: DeviceCapabilities::new(true, false, false),
            required_session_capabilities: SessionCapabilities::default(),
            prompt_cache_persistence: false,
            paged_state: None,
        }
    }

    /// Serialized schema version.
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }
    /// Selected backend and device.
    pub const fn device(&self) -> &DevicePlan {
        &self.device
    }
    /// Distributed topology.
    pub const fn topology(&self) -> &ParallelTopology {
        &self.topology
    }
    /// Static weight placement.
    pub const fn residency(&self) -> &ResidencyPlan {
        &self.residency
    }
    /// Application-provided directory and byte budget for prepared checkpoint files.
    pub const fn prepared_checkpoint_cache(
        &self,
    ) -> Option<&oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy> {
        self.prepared_checkpoint_cache.as_ref()
    }

    /// Enables persistent prepared weights using the supplied directory and byte budget.
    pub fn with_prepared_checkpoint_cache(
        mut self,
        policy: oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy,
    ) -> Self {
        self.prepared_checkpoint_cache = Some(policy);
        self
    }

    /// Requested conversion-retention policy. `None` selects the finite managed default.
    pub const fn parameter_conversion_retention(
        &self,
    ) -> Option<crate::residency::ParameterConversionRetentionPolicy> {
        self.parameter_conversion_retention
    }

    /// Selects optional retained F32 payload at load time for each loaded execution.
    /// Target and embedded owners share a budget; a separate external drafter has its own.
    /// `None` uses 256 MiB for eligible executions. This does not limit temporary casts,
    /// allocator caching, or total memory. A zero bound normalizes to disabled;
    /// unlimited reuse requires an explicit request. Host-layerwise, disk-streamed,
    /// explicit device ceilings and unsupported admission mechanisms report an
    /// effective disabled policy even when unlimited was requested.
    ///
    /// The bound covers retained payload plus reservations, with first-admitted
    /// reuse and no automatic eviction. Reset preserves conversions; explicit
    /// settled trimming releases optional claims without changing this policy.
    /// There is no live limit mutation. Inspect the loaded execution's policy and
    /// usage reports for effective eligibility and scope.
    ///
    /// ```
    /// use oi_kit_inference_core::{DevicePlan, ExecutionPlan};
    /// use oi_kit_inference_core::residency::ParameterConversionRetentionPolicy;
    /// let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", "cpu:0")?)
    ///     .with_parameter_conversion_retention(Some(
    ///         ParameterConversionRetentionPolicy::Bounded { max_bytes: 32 << 20 },
    ///     ));
    /// # Ok::<(), oi_kit_inference_core::ExecutionPlanError>(())
    /// ```
    pub fn with_parameter_conversion_retention(
        mut self,
        policy: Option<crate::residency::ParameterConversionRetentionPolicy>,
    ) -> Self {
        self.parameter_conversion_retention = policy;
        self
    }

    /// Load-time weight transformation.
    pub const fn weight_transformation(&self) -> WeightTransformationPlan {
        self.weight_transformation
    }
    /// Maximum simultaneously retained checkpoint readers.
    pub const fn max_cached_shards(&self) -> usize {
        self.max_cached_shards
    }

    /// Whether persisted prompt-prefix import/export is explicitly required.
    ///
    /// This is distinct from maintaining decode cache state between submissions.
    pub const fn prompt_cache_persistence(&self) -> bool {
        self.prompt_cache_persistence
    }
    /// Optional independent routed-parameter cache.
    pub const fn expert_cache(&self) -> Option<&ExpertCachePlan> {
        self.expert_cache.as_ref()
    }
    /// Speculative drafting selection.
    pub const fn drafting(&self) -> &DraftingPlan {
        &self.drafting
    }
    /// Explicit artifact supplying embedded prediction parameters, when separate
    /// from the target checkpoint. Architecture preparation validates the pairing.
    pub fn prediction_source(&self) -> Option<&std::path::Path> {
        self.prediction_source.as_deref()
    }

    /// Supplies an artifact for the selected embedded prediction extension.
    /// This does not enable drafting or select an external assistant.
    pub fn with_prediction_source(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.prediction_source = Some(path.into());
        self
    }

    /// Selects separately stored draft-only low-rank parameters.
    pub fn with_draft_adapter(mut self, source: DraftAdapterSource) -> Self {
        self.draft_adapter = Some(source);
        self
    }
    /// Separately stored shared-backbone draft parameters.
    pub fn draft_adapter(&self) -> Option<&DraftAdapterSource> {
        self.draft_adapter.as_ref()
    }

    /// Selects independently admitted vision and audio source directories.
    pub fn with_media_companions(mut self, sources: MediaCompanionSources) -> Self {
        self.media_companions = sources;
        self
    }
    /// Explicit media sources retained by this execution plan.
    pub fn media_companions(&self) -> &MediaCompanionSources {
        &self.media_companions
    }

    /// Required device capabilities.
    pub const fn required_device_capabilities(&self) -> &DeviceCapabilities {
        &self.required_device_capabilities
    }
    /// Required prepared-session capabilities.
    pub const fn required_session_capabilities(&self) -> &SessionCapabilities {
        &self.required_session_capabilities
    }

    /// Replaces the distributed topology.
    pub fn with_topology(mut self, topology: ParallelTopology) -> Self {
        self.topology = topology;
        self
    }
    /// Replaces the selected backend and device.
    pub fn with_device(mut self, device: DevicePlan) -> Self {
        self.device = device;
        self
    }
    /// Replaces static weight placement.
    pub fn with_residency(mut self, residency: ResidencyPlan) -> Self {
        self.residency = residency;
        self
    }
    /// Replaces load-time weight transformation.
    pub fn with_weight_transformation(mut self, transformation: WeightTransformationPlan) -> Self {
        self.weight_transformation = transformation;
        self
    }
    /// Replaces the checkpoint reader bound.
    pub fn with_max_cached_shards(mut self, maximum: usize) -> Self {
        self.max_cached_shards = maximum;
        self
    }

    /// Selects bounded paged execution state without filesystem backing.
    pub fn with_paged_state(mut self, state: PagedStatePlan) -> Self {
        self.paged_state = Some(state);
        self
    }
    /// Selected paged execution state, independent of prompt-cache store medium.
    pub fn paged_state(&self) -> Option<&PagedStatePlan> {
        self.paged_state.as_ref()
    }

    /// Requires prompt-cache import/export, independently of the chosen store medium.
    pub fn with_prompt_cache_persistence(mut self, required: bool) -> Self {
        self.prompt_cache_persistence = required;
        self
    }
    /// Replaces the independent routed-parameter cache plan.
    pub fn with_expert_cache(mut self, expert_cache: Option<ExpertCachePlan>) -> Self {
        self.expert_cache = expert_cache;
        self
    }
    /// Replaces speculative drafting selection.
    pub fn with_drafting(mut self, drafting: DraftingPlan) -> Self {
        self.drafting = drafting;
        self
    }
    /// Replaces required device capabilities.
    pub fn with_required_device_capabilities(mut self, capabilities: DeviceCapabilities) -> Self {
        self.required_device_capabilities = capabilities;
        self
    }
    /// Replaces required prepared-session capabilities.
    pub fn with_required_session_capabilities(mut self, capabilities: SessionCapabilities) -> Self {
        self.required_session_capabilities = capabilities;
        self
    }

    /// Validates portable plan invariants and fail-closed capabilities.
    pub fn validate_device_capabilities(
        &self,
        available: &DeviceCapabilities,
    ) -> Result<(), ExecutionPlanError> {
        self.validate_structure()?;
        for (required, supported, name) in [
            (
                self.required_device_capabilities.exact_completion(),
                available.exact_completion(),
                "exact_completion",
            ),
            (
                self.required_device_capabilities.transfers(),
                available.transfers(),
                "transfers",
            ),
            (
                self.required_device_capabilities.collectives(),
                available.collectives(),
                "collectives",
            ),
        ] {
            if required && !supported {
                return Err(ExecutionPlanError::Capability(name));
            }
        }
        Ok(())
    }

    /// Validates exact prepared-session requirements independently.
    pub fn validate_session_capabilities(
        &self,
        available: &SessionCapabilities,
    ) -> Result<(), ExecutionPlanError> {
        self.validate_structure()?;
        self.required_session_capabilities
            .validate(available)
            .map_err(|error| ExecutionPlanError::Capability(error.capability()))
    }

    /// Validates schema, topology, and portable resource invariants without a backend.
    pub fn validate_structure(&self) -> Result<(), ExecutionPlanError> {
        if let Some(state) = &self.paged_state {
            state.validate()?;
        }
        if self.schema_version != EXECUTION_PLAN_SCHEMA_VERSION {
            return Err(ExecutionPlanError::Schema(self.schema_version));
        }
        if self.max_cached_shards == 0 {
            return Err(ExecutionPlanError::ZeroMappedShards);
        }
        match &self.drafting {
            DraftingPlan::Disabled => {}
            DraftingPlan::Embedded {
                max_draft_tokens, ..
            } => {
                if *max_draft_tokens == 0 {
                    return Err(ExecutionPlanError::ZeroDraftTokens);
                }
            }
            DraftingPlan::External {
                model,
                max_draft_tokens,
                ..
            } => {
                if model.trim().is_empty() {
                    return Err(ExecutionPlanError::EmptyDraftModel);
                }
                if *max_draft_tokens == 0 {
                    return Err(ExecutionPlanError::ZeroDraftTokens);
                }
            }
        }
        ParallelTopology::new(
            self.topology.tensor(),
            self.topology.pipeline(),
            self.topology.expert(),
            self.topology.data(),
        )
        .map_err(|error| ExecutionPlanError::Topology(error.to_string()))?;
        Ok(())
    }
}

/// Execution plan validation error.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ExecutionPlanError {
    /// Invalid finite paged execution-state limits.
    #[error("paged state requires a positive block size fitting i32 and a positive device budget")]
    InvalidPagedState,
    /// Backend identifier is empty.
    #[error("execution-plan backend identifier must not be empty")]
    EmptyBackendId,
    /// Device identifier is empty.
    #[error("execution-plan device identifier must not be empty")]
    EmptyDeviceId,
    /// Unsupported schema version.
    #[error("unsupported execution-plan schema version {0}")]
    Schema(u32),
    /// Required capability is absent.
    #[error("execution plan requires unavailable capability {0}")]
    Capability(&'static str),
    /// Topology is invalid.
    #[error("execution-plan topology is invalid: {0}")]
    Topology(String),
    /// The checkpoint source bound is zero.
    #[error("execution-plan max_cached_shards must be greater than zero")]
    ZeroMappedShards,
    /// An external assistant artifact path or identifier is empty.
    #[error("execution-plan external draft model must not be empty")]
    EmptyDraftModel,
    /// Speculative execution has no proposal capacity.
    #[error("execution-plan max_draft_tokens must be greater than zero")]
    ZeroDraftTokens,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_cache_persistence_serde_preserves_legacy_default_and_explicit_intent() {
        let plan = ExecutionPlan::fully_resident(DevicePlan::new("foreign", "cpu:0").unwrap());
        let legacy = serde_json::to_value(&plan).unwrap();
        assert!(legacy.get("prompt_cache_persistence").is_none());
        assert_eq!(
            serde_json::from_value::<ExecutionPlan>(legacy).unwrap(),
            plan
        );
        let explicit = plan.with_prompt_cache_persistence(true);
        let encoded = serde_json::to_value(&explicit).unwrap();
        assert_eq!(encoded["prompt_cache_persistence"], true);
        assert_eq!(
            serde_json::from_value::<ExecutionPlan>(encoded).unwrap(),
            explicit
        );
    }

    #[test]
    fn embedded_prediction_source_round_trips_without_changing_drafting_intent() {
        let base = ExecutionPlan::fully_resident(DevicePlan::new("foreign", "cpu:0").unwrap());
        assert!(serde_json::to_value(&base)
            .unwrap()
            .get("prediction_source")
            .is_none());
        let plan = base.with_prediction_source("prediction/safetensors");
        assert_eq!(plan.drafting(), &DraftingPlan::Disabled);
        let encoded = serde_json::to_value(&plan).unwrap();
        assert_eq!(encoded["prediction_source"], "prediction/safetensors");
        assert_eq!(
            serde_json::from_value::<ExecutionPlan>(encoded).unwrap(),
            plan
        );
    }

    #[test]
    fn plan_round_trips_with_extensible_backend_identity() {
        let plan = ExecutionPlan::fully_resident(DevicePlan::new("iree", "vulkan:2").unwrap())
            .with_media_companions(
                MediaCompanionSources::default()
                    .with_vision("sources/vision")
                    .with_audio("sources/audio"),
            );
        let encoded = serde_json::to_vec(&plan).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&encoded).unwrap()["schema_version"],
            4
        );
        assert_eq!(
            serde_json::from_slice::<ExecutionPlan>(&encoded).unwrap(),
            plan
        );
    }

    #[test]
    fn plan_capabilities_fail_closed() {
        let mut plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", "metal:0").unwrap());
        assert_eq!(
            plan.validate_device_capabilities(&DeviceCapabilities::default()),
            Err(ExecutionPlanError::Capability("exact_completion"))
        );

        plan.required_session_capabilities = plan
            .required_session_capabilities
            .with_activation_inspection(true);
        assert_eq!(
            plan.validate_session_capabilities(&SessionCapabilities::default()),
            Err(ExecutionPlanError::Capability("activation_inspection"))
        );
        assert!(plan
            .validate_device_capabilities(&DeviceCapabilities::new(true, false, false))
            .is_ok());
        assert!(plan
            .validate_session_capabilities(
                &SessionCapabilities::default().with_activation_inspection(true),
            )
            .is_ok());
    }

    #[test]
    fn backend_and_device_identifiers_fail_closed_during_deserialization() {
        assert!(serde_json::from_str::<DevicePlan>(r#"{"backend":"","device":"cpu:0"}"#).is_err());
        assert!(serde_json::from_str::<DevicePlan>(r#"{"backend":"mlx","device":""}"#).is_err());
    }

    #[test]
    fn speculative_plan_structure_fails_closed() {
        let mut plan = ExecutionPlan::fully_resident(DevicePlan::new("mock", "gpu:0").unwrap());
        plan.drafting = DraftingPlan::Embedded {
            max_draft_tokens: 0,
            lookahead: false,
            adaptive_lookahead: false,
        };
        assert_eq!(
            plan.validate_structure(),
            Err(ExecutionPlanError::ZeroDraftTokens)
        );

        plan.drafting = DraftingPlan::External {
            residency: crate::ResidencyPlan::FullyResident,
            model: "  ".into(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 1,
            lookahead: false,
            adaptive_lookahead: false,
        };
        assert_eq!(
            plan.validate_structure(),
            Err(ExecutionPlanError::EmptyDraftModel)
        );
    }

    #[test]
    fn draft_topology_is_selected_from_the_portable_plan_before_queue_construction() {
        let target = DevicePlan::new("mlx", "metal:0").unwrap();
        assert_eq!(
            DraftPlacementPlan::Target.execution_topology(&target),
            crate::SpeculativeExecutionTopology::Single
        );
        assert_eq!(
            DraftPlacementPlan::Device {
                device: target.clone(),
            }
            .execution_topology(&target),
            crate::SpeculativeExecutionTopology::SameDeviceSplit
        );
        assert_eq!(
            DraftPlacementPlan::Device {
                device: DevicePlan::new("mlx", "cpu:0").unwrap(),
            }
            .execution_topology(&target),
            crate::SpeculativeExecutionTopology::CrossDeviceSplit
        );
    }
}
