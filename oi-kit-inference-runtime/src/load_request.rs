//! Normalized portable policy for cold model preparation.

use std::num::NonZeroUsize;

use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
use oi_kit_inference_core::{
    CompletionCancellationMode, DraftingPlan, ParallelRankTopology, PreparationPolicy,
    QuantizationRequest, ResidencyRequest, SessionCapabilities,
};

use crate::{CacheResidencyPolicy, LayerWeightResidency, PipelineWireContract, WeightResidency};
use oi_kit_inference_core::communication::CommunicationCompletionPolicy;

/// Portable drafting intent resolved before checkpoint payload selection.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum DraftingLoadRequest {
    /// Preserve direct-load behavior by installing an admitted embedded extension.
    #[default]
    ArchitectureDefault,
    /// Materialize only the ordinary target.
    Disabled,
    /// Require and install an embedded extension with this proposal bound.
    Embedded {
        /// Maximum number of draft tokens proposed per target step.
        max_draft_tokens: NonZeroUsize,
    },
    /// Prepare only the ordinary target for later external-assistant pairing.
    ExternalTarget,
}

impl DraftingLoadRequest {
    /// Creates an embedded drafting request with a positive proposal capacity.
    pub fn embedded(max_draft_tokens: usize) -> Result<Self, NormalizedLoadRequestError> {
        let max_draft_tokens = NonZeroUsize::new(max_draft_tokens)
            .ok_or(NormalizedLoadRequestError::ZeroEmbeddedDraftCapacity)?;
        Ok(Self::Embedded { max_draft_tokens })
    }

    fn from_plan(plan: &DraftingPlan) -> Result<Self, NormalizedLoadRequestError> {
        Ok(match plan {
            DraftingPlan::Disabled => DraftingLoadRequest::Disabled,
            DraftingPlan::Embedded {
                max_draft_tokens, ..
            } => DraftingLoadRequest::embedded(*max_draft_tokens)?,
            DraftingPlan::External { .. } => DraftingLoadRequest::ExternalTarget,
            _ => return Err(NormalizedLoadRequestError::UnsupportedDraftingPlan),
        })
    }

    /// Returns the selected embedded proposal capacity, when requested explicitly.
    pub const fn embedded_capacity(self) -> Option<NonZeroUsize> {
        match self {
            Self::Embedded { max_draft_tokens } => Some(max_draft_tokens),
            Self::ArchitectureDefault | Self::Disabled | Self::ExternalTarget => None,
        }
    }
}

/// Portable topology, wire, and invocation geometry selected as one atomic request.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct ParallelLoadRequest {
    rank: ParallelRankTopology,
    wire: PipelineWireContract,
    maximum_batch_size: i32,
    maximum_sequence_length: i32,
    completion: CommunicationCompletionPolicy,
}

impl ParallelLoadRequest {
    /// Binds a rank, activation wire, and maximum invocation geometry.
    pub fn new(
        rank: ParallelRankTopology,
        wire: PipelineWireContract,
        maximum_batch_size: i32,
        maximum_sequence_length: i32,
        completion: CommunicationCompletionPolicy,
    ) -> Result<Self, NormalizedLoadRequestError> {
        if rank.is_replicated() {
            return Err(NormalizedLoadRequestError::ReplicatedParallelTopology);
        }
        if maximum_batch_size <= 0 || maximum_sequence_length <= 0 {
            return Err(NormalizedLoadRequestError::InvalidInvocationLimits {
                maximum_batch_size,
                maximum_sequence_length,
            });
        }
        Ok(Self {
            rank,
            wire,
            maximum_batch_size,
            maximum_sequence_length,
            completion,
        })
    }

    /// Returns the selected portable rank.
    pub const fn rank(self) -> ParallelRankTopology {
        self.rank
    }

    /// Returns the exact pipeline activation wire contract.
    pub const fn wire(self) -> PipelineWireContract {
        self.wire
    }

    /// Returns the maximum admitted batch and sequence geometry.
    pub const fn invocation_limits(self) -> (i32, i32) {
        (self.maximum_batch_size, self.maximum_sequence_length)
    }

    /// Returns the bounded completion policy selected for this parallel request.
    pub const fn completion(self) -> CommunicationCompletionPolicy {
        self.completion
    }

    const fn with_completion(mut self, completion: CommunicationCompletionPolicy) -> Self {
        self.completion = completion;
        self
    }
}

/// Failure while validating or lowering a normalized cold-load request.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum NormalizedLoadRequestError {
    /// A prepared source must have a positive reader-cache bound.
    #[error("source reader-cache limit must be positive")]
    ZeroCachedShards,
    /// Parallel invocation limits must both be positive.
    #[error(
        "partitioned invocation limits must be positive, got batch {maximum_batch_size} and sequence {maximum_sequence_length}"
    )]
    InvalidInvocationLimits {
        /// Maximum admitted batch size.
        maximum_batch_size: i32,
        /// Maximum admitted sequence length.
        maximum_sequence_length: i32,
    },
    /// A replicated topology was incorrectly attached as parallel execution.
    #[error("explicit parallel execution requires a non-replicated topology")]
    ReplicatedParallelTopology,
    /// A local completion setting was attached before a complete parallel request.
    #[error("parallel execution cannot replace an existing local completion policy")]
    ConflictingCompletionPolicy,
    /// An ordinary model request retained a communication-only policy.
    #[error("a communication completion policy requires a parallel topology")]
    OrphanedModelCompletion,
    /// Embedded drafting requires positive capacity.
    #[error("embedded draft capacity must be positive")]
    ZeroEmbeddedDraftCapacity,
    /// A separate embedded prediction artifact was supplied without selecting embedded drafting.
    #[error("a separate prediction source requires explicit embedded drafting")]
    PredictionSourceRequiresEmbeddedDrafting,
    /// A separate prediction artifact path is empty.
    #[error("prediction source path must not be empty")]
    EmptyPredictionSource,
    /// The portable planner supplied a drafting mode this runtime does not understand.
    #[error("unsupported speculative drafting plan")]
    UnsupportedDraftingPlan,
    /// Portable invocation capacities disagree across independent request fields.
    #[error(transparent)]
    BoundedExecution(#[from] crate::BoundedExecutionPolicyError),
    /// The default realtime completion contract could not be constructed.
    #[error("{0}")]
    Completion(String),
    /// A quantization request could not be represented by the checkpoint contract.
    #[error("{0}")]
    Quantization(String),
}

/// One normalized backend-neutral request for cold model preparation.
///
/// Parallel rank, wire, and invocation fields are represented atomically. A concrete backend
/// may pair this value with a separate native device or resource token, but must not add native
/// identity to this request.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct NormalizedLoadRequest {
    quantization: Option<QuantizationRequest>,
    max_cached_shards: Option<NonZeroUsize>,
    parallel: Option<ParallelLoadRequest>,
    communication_completion: Option<CommunicationCompletionPolicy>,
    weight_residency: WeightResidency,
    parameter_conversion_retention:
        Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>,
    prepared_checkpoint_cache:
        Option<oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
    state_residency: CacheResidencyPolicy,
    required_session_capabilities: SessionCapabilities,
    prompt_cache_persistence: bool,
    exact_text_completion: bool,
    drafting: DraftingLoadRequest,
    prediction_source: Option<std::path::PathBuf>,
    draft_adapter: Option<oi_kit_inference_core::DraftAdapterSource>,
    media_companions: oi_kit_inference_core::MediaCompanionSources,
    media_execution: crate::MediaLoadRequest,
    bounded_execution: Option<crate::BoundedExecutionPolicy>,
}

/// A normalized model request whose cross-field invariants were checked once.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedModelLoadRequest<'a> {
    request: &'a NormalizedLoadRequest,
    policy: PreparationPolicy,
}

impl<'a> ValidatedModelLoadRequest<'a> {
    /// Exact portable preparation policy projected during validation.
    pub const fn preparation_policy(self) -> PreparationPolicy {
        self.policy
    }

    /// Projects exact shared text selection from the validated load policy.
    /// A partitioned base is selected locally; its global topology is bound by
    /// the partition constructor instead of ordinary replicated selection.
    pub fn text_selection_request(
        self,
        admitted_session: SessionCapabilities,
        partitioned_base: bool,
    ) -> crate::ReplicatedTextSelectionRequest {
        let mut request = crate::ReplicatedTextSelectionRequest::new(
            self.request.weight_residency().layers(),
            self.request.state_residency().clone(),
        )
        .with_max_cached_shards(
            NonZeroUsize::new(self.request.max_cached_shards())
                .expect("validated source reader limit is positive"),
        )
        .with_parameter_conversion_retention(self.request.parameter_conversion_retention())
        .with_session(admitted_session)
        .with_prompt_cache(
            self.request.prompt_cache_persistence()
                || matches!(
                    self.request.state_residency(),
                    CacheResidencyPolicy::Paged(_)
                ),
        )
        // Partitioned ranks agree on local completion failures before committing.
        .with_exact_completion(
            self.request.exact_text_completion || self.request.parallel.is_some(),
        );
        if !partitioned_base {
            if let Some(topology) = self.policy.topology() {
                request = request.with_topology(topology);
            }
        }
        if let Some(quantization) = self.policy.quantization() {
            request = request.with_quantization(quantization);
        }
        request
    }

    /// Original normalized request covered by this validation proof.
    pub const fn request(self) -> &'a NormalizedLoadRequest {
        self.request
    }
}

impl NormalizedLoadRequest {
    /// Derives all portable load policy from a plan and optional complete rank request.
    ///
    /// Distributed plans supply their exact rank, wire, invocation limits and completion
    /// policy explicitly because an execution plan does not contain those values. Native
    /// device identity and realized resources never enter this conversion.
    pub fn from_execution_plan(
        plan: &oi_kit_inference_core::ExecutionPlan,
        diagnostics: crate::ResidencyDiagnostics,
        parallel: Option<ParallelLoadRequest>,
    ) -> Result<Self, crate::ExecutionPlanLoadError> {
        use crate::{
            execution_plan_layer_residency, execution_plan_quantization, ExecutionPlanLoadError,
            ParameterBankLoadOptions,
        };
        use oi_kit_inference_core::residency::OffloadConfig;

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
        let quantization = execution_plan_quantization(plan.weight_transformation())?;
        let drafting = DraftingLoadRequest::from_plan(plan.drafting())?;
        let state_residency = if let Some(state) = plan.paged_state() {
            let options = crate::PagedCacheOptions::new(
                state.block_size_tokens as i32,
                state.device_bytes,
                state.host_bytes,
                1,
            )
            .map_err(|_| ExecutionPlanLoadError::Unsupported("paged-state limits"))?
            .with_full_attention(true)
            .with_persistence_retention(plan.prompt_cache_persistence());
            CacheResidencyPolicy::Paged(options)
        } else {
            CacheResidencyPolicy::default()
        };
        let request = Self {
            quantization,
            max_cached_shards: NonZeroUsize::new(plan.max_cached_shards()),
            weight_residency: residency,
            parameter_conversion_retention: plan.parameter_conversion_retention(),
            required_session_capabilities: *plan.required_session_capabilities(),
            prompt_cache_persistence: plan.prompt_cache_persistence(),
            drafting,
            media_companions: plan.media_companions().clone(),
            prepared_checkpoint_cache: plan.prepared_checkpoint_cache().cloned(),
            state_residency,
            draft_adapter: plan.draft_adapter().cloned(),
            prediction_source: plan.prediction_source().map(ToOwned::to_owned),
            parallel,
            ..Self::default()
        };
        request.validate_model_preparation()?;
        Ok(request)
    }

    /// Selects conditional input readiness and its explicit logical resource ceilings.
    /// Architecture preparation must admit this intent before binding media sources.
    pub fn with_media_execution(mut self, request: crate::MediaLoadRequest) -> Self {
        self.media_execution = request;
        self
    }

    /// Returns the exact conditional-input intent retained by cold selection.
    pub const fn media_execution(&self) -> &crate::MediaLoadRequest {
        &self.media_execution
    }

    /// Retains explicit finite invocation and streaming-mechanism controls.
    /// Architecture preparation decides whether these mechanisms are required.
    pub const fn with_bounded_execution(mut self, policy: crate::BoundedExecutionPolicy) -> Self {
        self.bounded_execution = Some(policy);
        self
    }

    /// Returns exact finite bounds, if the caller explicitly supplied them.
    pub const fn bounded_execution(&self) -> Option<crate::BoundedExecutionPolicy> {
        self.bounded_execution
    }

    /// Waits for the output and state of every text forward before publication.
    /// Ordinary replicated forwards defer completion by default. Operations such as
    /// transactional observation and completed prefill still require it independently.
    pub const fn with_exact_text_completion(mut self, required: bool) -> Self {
        self.exact_text_completion = required;
        self
    }

    /// Requires persisted prompt-prefix import/export independently of state residency.
    pub const fn with_prompt_cache_persistence(mut self, required: bool) -> Self {
        self.prompt_cache_persistence = required;
        self
    }

    /// Returns explicit persisted prompt-prefix import/export intent.
    pub const fn prompt_cache_persistence(&self) -> bool {
        self.prompt_cache_persistence
    }

    /// Selects the exact reader-cache limit, including fully resident execution.
    pub const fn with_max_cached_shards(mut self, maximum: NonZeroUsize) -> Self {
        self.max_cached_shards = Some(maximum);
        self
    }

    /// Returns the source reader-cache bound retained by cold selection.
    pub const fn max_cached_shards(&self) -> usize {
        match self.max_cached_shards {
            Some(maximum) => maximum.get(),
            None => self.weight_residency.max_cached_shards(),
        }
    }

    /// Creates a request that quantizes eligible dense weights on load.
    pub fn with_quantization(quantization: QuantizationRequest) -> Self {
        Self {
            quantization: Some(quantization),
            ..Self::default()
        }
    }

    /// Attaches one complete portable parallel-execution request.
    pub fn with_parallel_execution(
        mut self,
        parallel: ParallelLoadRequest,
    ) -> Result<Self, NormalizedLoadRequestError> {
        if self.communication_completion.is_some() {
            return Err(NormalizedLoadRequestError::ConflictingCompletionPolicy);
        }
        self.parallel = Some(parallel);
        Ok(self)
    }

    /// Selects the bounded completion policy used by communication or local realtime work.
    pub const fn with_communication_completion_policy(
        mut self,
        policy: CommunicationCompletionPolicy,
    ) -> Self {
        self.set_communication_completion_policy(policy);
        self
    }

    /// Replaces the bounded completion policy without changing another request field.
    pub const fn set_communication_completion_policy(
        &mut self,
        policy: CommunicationCompletionPolicy,
    ) {
        match self.parallel {
            Some(parallel) => self.parallel = Some(parallel.with_completion(policy)),
            None => self.communication_completion = Some(policy),
        }
    }

    /// Selects fully resident or bounded checkpoint-weight execution.
    pub fn with_weight_residency(mut self, residency: WeightResidency) -> Self {
        self.weight_residency = residency;
        self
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
    ) -> Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy> {
        self.parameter_conversion_retention
    }

    /// Selects optional retained F32 payload at load time for each loaded execution.
    /// Target and embedded owners share a budget; a separate external drafter has its own.
    /// `None` uses 256 MiB for eligible executions. This does not limit temporary casts,
    /// allocator caching, or total memory. Zero normalizes to disabled; unlimited
    /// requires an explicit request. Host-layerwise, disk-streamed, explicit device
    /// ceilings and unsupported admission mechanisms report effective disabled
    /// retention. Inspect loaded policy/usage reports rather than assuming eligibility.
    ///
    /// The bound covers retained payload plus reservations without automatic
    /// eviction. Reset preserves conversions; settled trimming releases optional
    /// claims and preserves this immutable policy and future admission eligibility.
    pub fn with_parameter_conversion_retention(
        mut self,
        policy: Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>,
    ) -> Self {
        self.parameter_conversion_retention = policy;
        self
    }

    /// Selects mutable-state residency and paging controls.
    pub fn with_state_residency(mut self, residency: CacheResidencyPolicy) -> Self {
        self.state_residency = residency;
        self
    }

    /// Requires capabilities from the exact inspected and realized session.
    pub const fn with_required_session_capabilities(
        mut self,
        capabilities: SessionCapabilities,
    ) -> Self {
        self.required_session_capabilities = capabilities;
        self
    }

    /// Selects portable drafting intent.
    pub const fn with_drafting(mut self, drafting: DraftingLoadRequest) -> Self {
        self.drafting = drafting;
        self
    }

    /// Supplies the separate artifact for an embedded prediction extension.
    /// Retains separately stored shared-backbone draft parameters for cold admission.
    pub fn with_draft_adapter(mut self, source: oi_kit_inference_core::DraftAdapterSource) -> Self {
        self.draft_adapter = Some(source);
        self
    }
    /// Optional draft-only adapter source, distinct from prediction heads.
    pub fn draft_adapter(&self) -> Option<&oi_kit_inference_core::DraftAdapterSource> {
        self.draft_adapter.as_ref()
    }

    /// Selects independent media artifacts before architecture and processor admission.
    pub fn with_media_companions(
        mut self,
        sources: oi_kit_inference_core::MediaCompanionSources,
    ) -> Self {
        self.media_companions = sources;
        self
    }
    /// Exact explicit source selection retained through cold preparation.
    pub fn media_companions(&self) -> &oi_kit_inference_core::MediaCompanionSources {
        &self.media_companions
    }

    /// Architecture preparation validates its format and compatibility with the target.
    pub fn with_prediction_source(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.prediction_source = Some(path.into());
        self
    }

    /// Removes the separate prediction artifact when projecting target-only preparation.
    pub fn without_prediction_source(mut self) -> Self {
        self.prediction_source = None;
        self
    }

    /// Explicit embedded prediction artifact, retained through cold selection.
    pub fn prediction_source(&self) -> Option<&std::path::Path> {
        self.prediction_source.as_deref()
    }

    /// Applies a portable execution plan's drafting mode before payload selection.
    pub fn with_drafting_plan(
        self,
        plan: &DraftingPlan,
    ) -> Result<Self, NormalizedLoadRequestError> {
        let drafting = DraftingLoadRequest::from_plan(plan)?;
        Ok(self.with_drafting(drafting))
    }

    /// Returns the requested dense-weight transformation.
    pub const fn quantization(&self) -> Option<QuantizationRequest> {
        self.quantization
    }

    /// Returns the complete portable parallel request.
    pub const fn parallel_execution(&self) -> Option<ParallelLoadRequest> {
        self.parallel
    }

    /// Returns the selected portable rank, when parallel execution was attached.
    pub const fn parallel_topology(&self) -> Option<ParallelRankTopology> {
        match self.parallel {
            Some(parallel) => Some(parallel.rank()),
            None => None,
        }
    }

    /// Returns the activation wire contract for parallel execution.
    pub const fn pipeline_wire_contract(&self) -> Option<PipelineWireContract> {
        match self.parallel {
            Some(parallel) => Some(parallel.wire()),
            None => None,
        }
    }

    /// Reports whether a portable parallel execution request is attached.
    pub const fn has_parallel_execution(&self) -> bool {
        self.parallel.is_some()
    }

    /// Returns invocation limits already validated by parallel construction.
    pub fn partitioned_invocation_limits(&self) -> Option<(i32, i32)> {
        self.parallel.map(ParallelLoadRequest::invocation_limits)
    }

    /// Returns bounded communication completion for model preparation.
    pub fn communication_completion_policy(
        &self,
    ) -> Result<Option<CommunicationCompletionPolicy>, NormalizedLoadRequestError> {
        match (self.parallel, self.communication_completion) {
            (Some(parallel), None) => Ok(Some(parallel.completion())),
            (None, None) => Ok(None),
            (None, Some(_)) => Err(NormalizedLoadRequestError::OrphanedModelCompletion),
            (Some(_), Some(_)) => Err(NormalizedLoadRequestError::ConflictingCompletionPolicy),
        }
    }

    /// Returns completion policy for realtime work, including local async evaluation.
    pub fn realtime_completion_policy(
        &self,
    ) -> Result<CommunicationCompletionPolicy, NormalizedLoadRequestError> {
        if let Some(parallel) = self.parallel {
            return Ok(parallel.completion());
        }
        self.communication_completion.map_or_else(
            || {
                CommunicationCompletionPolicy::new(
                    std::time::Duration::from_secs(30),
                    CompletionCancellationMode::QuarantineUntilComplete,
                )
                .map_err(|error| NormalizedLoadRequestError::Completion(error.to_string()))
            },
            Ok,
        )
    }

    /// Returns selected immutable-weight residency.
    pub const fn weight_residency(&self) -> WeightResidency {
        self.weight_residency
    }

    /// Returns selected mutable-state residency.
    pub const fn state_residency(&self) -> &CacheResidencyPolicy {
        &self.state_residency
    }

    /// Returns capabilities required from the realized session.
    pub const fn required_session_capabilities(&self) -> SessionCapabilities {
        self.required_session_capabilities
    }

    /// Returns the selected pre-payload drafting intent.
    pub const fn drafting(&self) -> DraftingLoadRequest {
        self.drafting
    }

    /// Converts the requested transformation to the checkpoint lowering vocabulary.
    pub fn weight_quantization(
        &self,
    ) -> Result<Option<WeightQuantization>, NormalizedLoadRequestError> {
        self.quantization
            .map(|request| match request {
                QuantizationRequest::Affine { group_size, bits } => {
                    let group_size = i32::try_from(group_size).map_err(|_| {
                        NormalizedLoadRequestError::Quantization(format!(
                            "group_size must fit in i32, got {group_size}"
                        ))
                    })?;
                    AffineQuantization::new(group_size, i32::from(bits))
                        .map(WeightQuantization::Affine)
                        .map_err(|error| {
                            NormalizedLoadRequestError::Quantization(error.to_string())
                        })
                }
                QuantizationRequest::MxFp4 => Ok(WeightQuantization::MxFp4),
                _ => Err(NormalizedLoadRequestError::Quantization(
                    "unknown load-time transformation request".into(),
                )),
            })
            .transpose()
    }

    /// Validates the complete ordinary model-preparation request.
    pub fn validate_model_preparation(
        &self,
    ) -> Result<ValidatedModelLoadRequest<'_>, NormalizedLoadRequestError> {
        if self.max_cached_shards() == 0 {
            return Err(NormalizedLoadRequestError::ZeroCachedShards);
        }
        if let Some(source) = self.prediction_source() {
            if source.as_os_str().is_empty() {
                return Err(NormalizedLoadRequestError::EmptyPredictionSource);
            }
            if !matches!(self.drafting, DraftingLoadRequest::Embedded { .. }) {
                return Err(NormalizedLoadRequestError::PredictionSourceRequiresEmbeddedDrafting);
            }
        }
        self.weight_quantization()?;
        self.communication_completion_policy()?;
        if let (Some(parallel), Some(bounded)) = (self.parallel, self.bounded_execution) {
            let invocation = bounded.invocation();
            if parallel.invocation_limits() != (invocation.batch(), invocation.chunk_tokens()) {
                return Err(crate::BoundedExecutionPolicyError::Conflict(
                    "parallel and bounded invocation geometry differ",
                )
                .into());
            }
        }
        Ok(ValidatedModelLoadRequest {
            request: self,
            policy: self.project_preparation_policy(),
        })
    }

    /// Converts this normalized request into core's portable preparation policy.
    pub fn preparation_policy(&self) -> Result<PreparationPolicy, NormalizedLoadRequestError> {
        self.validate_model_preparation()
            .map(ValidatedModelLoadRequest::preparation_policy)
    }

    fn project_preparation_policy(&self) -> PreparationPolicy {
        let residency = if self.weight_residency.parameter_bank_cache().is_some() {
            ResidencyRequest::AddressableParameterBanks
        } else {
            match self.weight_residency.layers() {
                LayerWeightResidency::FullyResident => ResidencyRequest::FullyResident,
                LayerWeightResidency::LayerwiseHost(_) => ResidencyRequest::LayerwiseHost,
                LayerWeightResidency::DenseDiskStream(_) => ResidencyRequest::DenseDiskStream,
            }
        };
        let mut policy = PreparationPolicy::new(self.quantization, residency)
            .with_required_session_capabilities(self.required_session_capabilities);
        if let Some(topology) = self.parallel_topology() {
            policy = policy.with_topology(topology.topology());
        }
        policy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oi_kit_inference_core::{ParallelTopology, QuantizationRequest};

    fn completion() -> CommunicationCompletionPolicy {
        CommunicationCompletionPolicy::new(
            std::time::Duration::from_secs(1),
            CompletionCancellationMode::QuarantineUntilComplete,
        )
        .unwrap()
    }

    #[test]
    fn parallel_policy_is_atomic_and_exact() {
        let rank =
            ParallelRankTopology::new(ParallelTopology::new(2, 1, 1, 1).unwrap(), 1).unwrap();
        let parallel = ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            2,
            128,
            completion(),
        )
        .unwrap();
        let request = NormalizedLoadRequest::with_quantization(QuantizationRequest::MxFp4)
            .with_parallel_execution(parallel)
            .unwrap()
            .with_required_session_capabilities(SessionCapabilities::new(true, false, true));

        request.validate_model_preparation().unwrap();
        assert_eq!(request.parallel_execution(), Some(parallel));
        assert_eq!(request.parallel_topology(), Some(rank));
        assert_eq!(request.partitioned_invocation_limits(), Some((2, 128)));
        assert_eq!(
            request.communication_completion_policy().unwrap(),
            Some(completion())
        );
        assert_eq!(
            request.preparation_policy().unwrap().topology(),
            Some(rank.topology())
        );
    }

    #[test]
    fn text_selection_preserves_validated_normalized_authority() {
        let rank =
            ParallelRankTopology::new(ParallelTopology::new(2, 1, 1, 1).unwrap(), 0).unwrap();
        let parallel = ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            2,
            128,
            completion(),
        )
        .unwrap();
        let session = SessionCapabilities::new(true, true, true);
        let request = NormalizedLoadRequest::with_quantization(QuantizationRequest::MxFp4)
            .with_parallel_execution(parallel)
            .unwrap()
            .with_max_cached_shards(NonZeroUsize::new(3).unwrap())
            .with_required_session_capabilities(session)
            .with_prompt_cache_persistence(true);
        let proof = request.validate_model_preparation().unwrap();
        let expected = crate::ReplicatedTextSelectionRequest::new(
            request.weight_residency().layers(),
            request.state_residency().clone(),
        )
        .with_max_cached_shards(NonZeroUsize::new(3).unwrap())
        .with_session(session)
        .with_prompt_cache(true)
        .with_exact_completion(true)
        .with_quantization(QuantizationRequest::MxFp4)
        .with_topology(rank.topology());
        assert_eq!(proof.text_selection_request(session, false), expected);
        let local = proof.text_selection_request(session, true);
        assert_eq!(local.topology(), None);
        assert!(local.prompt_cache());
        assert_eq!(local.max_cached_shards(), 3);
    }

    #[test]
    fn invalid_parallel_geometry_fails_at_parallel_construction() {
        let rank =
            ParallelRankTopology::new(ParallelTopology::new(2, 1, 1, 1).unwrap(), 0).unwrap();
        let request = ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            0,
            128,
            completion(),
        );
        assert!(matches!(
            request,
            Err(NormalizedLoadRequestError::InvalidInvocationLimits { .. })
        ));

        let request = ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            1,
            -1,
            completion(),
        );
        assert!(matches!(
            request,
            Err(NormalizedLoadRequestError::InvalidInvocationLimits { .. })
        ));
    }

    #[test]
    fn replicated_topology_is_rejected_at_parallel_construction() {
        let rank =
            ParallelRankTopology::new(ParallelTopology::new(1, 1, 1, 1).unwrap(), 0).unwrap();
        assert!(matches!(
            ParallelLoadRequest::new(
                rank,
                PipelineWireContract::new(
                    oi_kit_inference_core::communication::PipelineActivationDtype::Float32
                ),
                1,
                128,
                completion(),
            ),
            Err(NormalizedLoadRequestError::ReplicatedParallelTopology)
        ));
    }

    #[test]
    fn local_completion_cannot_be_reinterpreted_as_parallel_completion() {
        let rank =
            ParallelRankTopology::new(ParallelTopology::new(2, 1, 1, 1).unwrap(), 0).unwrap();
        let parallel = ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            1,
            128,
            completion(),
        )
        .unwrap();
        let request =
            NormalizedLoadRequest::default().with_communication_completion_policy(completion());
        assert!(matches!(
            request.with_parallel_execution(parallel),
            Err(NormalizedLoadRequestError::ConflictingCompletionPolicy)
        ));
    }

    #[test]
    fn prediction_source_requires_nonempty_path_and_explicit_embedded_drafting() {
        for drafting in [
            DraftingLoadRequest::ArchitectureDefault,
            DraftingLoadRequest::Disabled,
            DraftingLoadRequest::ExternalTarget,
        ] {
            let request = NormalizedLoadRequest::default()
                .with_drafting(drafting)
                .with_prediction_source("prediction");
            assert!(matches!(
                request.validate_model_preparation(),
                Err(NormalizedLoadRequestError::PredictionSourceRequiresEmbeddedDrafting)
            ));
        }
        let request = NormalizedLoadRequest::default()
            .with_drafting(DraftingLoadRequest::embedded(2).unwrap())
            .with_prediction_source("");
        assert!(matches!(
            request.validate_model_preparation(),
            Err(NormalizedLoadRequestError::EmptyPredictionSource)
        ));
        let request = request.with_prediction_source("prediction");
        assert_eq!(
            request
                .validate_model_preparation()
                .unwrap()
                .request()
                .prediction_source(),
            Some(std::path::Path::new("prediction"))
        );
    }

    #[test]
    fn embedded_drafting_capacity_is_positive_by_construction() {
        assert!(matches!(
            DraftingLoadRequest::embedded(0),
            Err(NormalizedLoadRequestError::ZeroEmbeddedDraftCapacity)
        ));
        assert_eq!(
            DraftingLoadRequest::embedded(4)
                .unwrap()
                .embedded_capacity()
                .unwrap()
                .get(),
            4
        );
    }

    #[test]
    fn local_realtime_completion_does_not_become_valid_model_communication() {
        let request =
            NormalizedLoadRequest::default().with_communication_completion_policy(completion());
        assert_eq!(request.realtime_completion_policy().unwrap(), completion());
        assert!(matches!(
            request.validate_model_preparation(),
            Err(NormalizedLoadRequestError::OrphanedModelCompletion)
        ));
    }
}
