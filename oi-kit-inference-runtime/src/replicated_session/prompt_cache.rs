//! Store and input-identity policy for persisted prefixes of a bound text session.

use super::*;
use crate::cache::live::RestoreCache;
use oi_kit_inference_core::{
    cache::{PromptCacheRead, PromptCacheStore, PromptCacheTokenDigest},
    BackendFailure,
};

fn persistence_unavailable(error: PromptCacheError) -> BackendFailure {
    BackendFailure::new(
        oi_kit_inference_core::BackendFailureKind::Unsupported,
        error,
    )
    .with_model_state_preserved(true)
}

pub(super) fn empty_store() -> PromptCacheError {
    PromptCacheError::Incompatible("prompt cache store is empty".into())
}

/// The input identity required to persist or restore a selected prefix.
#[derive(Clone, Copy)]
pub enum PromptCacheInput {
    /// Token IDs identify a local text-only prefix.
    Tokens,
    /// Prepared-input identity also binds the semantic contents of composite input.
    PreparedInput,
}

/// Borrowed access to the portable persistence driver for an erased text session.
pub struct TextPromptCache<'a, C: ?Sized> {
    session: &'a mut dyn PromptCacheSession<C>,
    context: &'a C,
    input: PromptCacheInput,
}

impl<C: ?Sized> TextPromptCache<'_, C> {
    /// Restores the prefix, validating the prepared-input identity when supplied.
    pub fn restore(
        self,
        read: &dyn PromptCacheRead,
        expected: &PromptCacheDescriptor,
        prefix: &[u32],
        input: Option<PreparedInputCacheIdentity>,
    ) -> Result<PromptCacheManifest, BackendFailure> {
        self.session
            .restore_prefix(read, expected, prefix, self.input, input, self.context)
    }

    /// Persists the prefix under the store budget and the session input contract.
    pub fn save(
        self,
        store: &dyn PromptCacheStore,
        descriptor: PromptCacheDescriptor,
        prefix: &[u32],
        options: &PromptCacheOptions,
    ) -> Result<PromptCacheManifest, BackendFailure> {
        self.session
            .persist_prefix(store, descriptor, prefix, options, self.input, self.context)
    }
}

pub(crate) trait PromptCacheSession<C: ?Sized> {
    fn restore_prefix(
        &mut self,
        read: &dyn PromptCacheRead,
        expected: &PromptCacheDescriptor,
        prefix: &[u32],
        requirement: PromptCacheInput,
        input: Option<PreparedInputCacheIdentity>,
        context: &C,
    ) -> Result<PromptCacheManifest, BackendFailure>;

    fn persist_prefix(
        &mut self,
        store: &dyn PromptCacheStore,
        descriptor: PromptCacheDescriptor,
        prefix: &[u32],
        options: &PromptCacheOptions,
        requirement: PromptCacheInput,
        context: &C,
    ) -> Result<PromptCacheManifest, BackendFailure>;
}

#[derive(Debug, thiserror::Error)]
enum PersistenceError {
    #[error("process-local memory stores do not provide all-rank atomic prompt-cache control")]
    LocalStore,
    #[error("prompt-cache prefix differs from committed token input")]
    TokenPrefix,
    #[error("composite prompt-cache loading requires the prepared-input identity")]
    MissingInput,
    #[error("composite prompt cache requires a committed prepared-input identity")]
    MissingCommittedInput,
}

impl PersistenceError {
    fn preserving_state(self) -> BackendFailure {
        BackendFailure::new(
            oi_kit_inference_core::BackendFailureKind::InvalidInput,
            self,
        )
        .with_model_state_preserved(true)
    }
}

// Keep prefix admission shared across the concrete session implementations.
#[inline(never)]
fn validate_restore_input(
    requirement: PromptCacheInput,
    partitioned: bool,
    expected: &PromptCacheDescriptor,
    prefix: &[u32],
    input: Option<PreparedInputCacheIdentity>,
) -> Result<Option<PreparedInputCacheIdentity>, BackendFailure> {
    if partitioned {
        return Err(PersistenceError::LocalStore.preserving_state());
    }
    match requirement {
        PromptCacheInput::Tokens => {
            let fingerprint = oi_kit_inference_core::cache::prompt_cache_token_fingerprint(prefix);
            if expected.prefix_content_fingerprint() != fingerprint
                || input
                    .as_ref()
                    .is_some_and(|value| value.semantic_content_fingerprint() != fingerprint)
            {
                return Err(PersistenceError::TokenPrefix.preserving_state());
            }
            Ok(None)
        }
        PromptCacheInput::PreparedInput => input
            .map(Some)
            .ok_or_else(|| PersistenceError::MissingInput.preserving_state()),
    }
}

#[inline(never)]
fn prepare_save_input(
    requirement: PromptCacheInput,
    partitioned: bool,
    descriptor: &PromptCacheDescriptor,
    prefix: &[u32],
    options: &PromptCacheOptions,
    store: &dyn PromptCacheStore,
    committed_prefix: Option<&PromptCacheTokenDigest>,
    committed_input: Option<&PreparedInputCacheIdentity>,
) -> Result<(PromptCacheOptions, Option<PreparedInputCacheIdentity>), BackendFailure> {
    if matches!(requirement, PromptCacheInput::Tokens) && !partitioned {
        let fingerprint = oi_kit_inference_core::cache::prompt_cache_token_fingerprint(prefix);
        if descriptor.prefix_content_fingerprint() != fingerprint
            || committed_prefix.is_none_or(|committed| committed.fingerprint() != fingerprint)
        {
            return Err(PersistenceError::TokenPrefix.preserving_state());
        }
    }
    let options = options.clone().with_capture_limit(store.max_bytes());
    let input =
        match requirement {
            PromptCacheInput::Tokens => None,
            PromptCacheInput::PreparedInput => Some(committed_input.cloned().ok_or_else(|| {
                BackendFailure::from_error(PersistenceError::MissingCommittedInput)
            })?),
        };
    Ok((options, input))
}

impl<A, B, M, D> ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    M::PolicyError: std::error::Error + Send + Sync + 'static,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    /// Uses the selected model's input contract and the retained session topology.
    pub fn prompt_cache<'a>(
        &'a mut self,
        context: &'a B::Executor,
        input: PromptCacheInput,
    ) -> TextPromptCache<'a, B::Executor> {
        TextPromptCache {
            session: self,
            context,
            input,
        }
    }
}

impl<A, B, M, D> PromptCacheSession<B::Executor> for ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::error::Error + Send + Sync + 'static,
    M::PolicyError: std::error::Error + Send + Sync + 'static,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    fn restore_prefix(
        &mut self,
        read: &dyn PromptCacheRead,
        expected: &PromptCacheDescriptor,
        prefix: &[u32],
        requirement: PromptCacheInput,
        input: Option<PreparedInputCacheIdentity>,
        context: &B::Executor,
    ) -> Result<PromptCacheManifest, BackendFailure> {
        let input =
            validate_restore_input(requirement, D::PARTITIONED_SESSION, expected, prefix, input)?;
        self.restore_prompt_cache(read, expected, prefix, input, context)
            .map_err(|error| BackendFailure::from_error(error).with_model_state_preserved(true))
    }

    fn persist_prefix(
        &mut self,
        store: &dyn PromptCacheStore,
        descriptor: PromptCacheDescriptor,
        prefix: &[u32],
        options: &PromptCacheOptions,
        requirement: PromptCacheInput,
        context: &B::Executor,
    ) -> Result<PromptCacheManifest, BackendFailure> {
        // Partitioned ranks check selection together in distributed save preflight.
        if !D::PARTITIONED_SESSION {
            self.require_prompt_cache_persistence()
                .map_err(persistence_unavailable)?;
        }
        let (options, input) = prepare_save_input(
            requirement,
            D::PARTITIONED_SESSION,
            &descriptor,
            prefix,
            options,
            store,
            self.local_token_prefix.as_ref(),
            self.committed_prompt_input_identity(),
        )?;
        if D::PARTITIONED_SESSION {
            let directory = store
                .directory()
                .ok_or_else(|| BackendFailure::from_error(PersistenceError::LocalStore))?;
            return self
                .save_prompt_cache_distributed_inner(
                    directory,
                    descriptor,
                    prefix,
                    &options,
                    input.as_ref(),
                    context,
                )
                .map_err(BackendFailure::from_error)?
                .ok_or_else(|| BackendFailure::from_error(PromptCacheError::StatelessPartition));
        }
        match input.as_ref() {
            Some(identity) => self.save_prompt_cache_for_input(
                store, descriptor, prefix, &options, identity, context,
            ),
            None => self.save_prompt_cache(store, descriptor, prefix, &options, context),
        }
        .map_err(BackendFailure::from_error)
    }
}

pub(super) fn restore_cached_state<A, B, M>(
    mechanisms: &mut M,
    read: &dyn PromptCacheRead,
    expected: &PromptCacheDescriptor,
    identity: &PromptCacheModelIdentity,
    prefix: &[u32],
    selected: &SelectedStateRealization,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<
    (M::State, PromptCacheManifest),
    ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSessionMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    let paged = selected
        .paging_options()
        .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
    let allocation = selected
        .allocation()
        .map_err(|error| ReplicatedTextSessionError::Contract(error.to_string()))?;
    let restore = crate::PromptCacheRestore::new(
        read,
        expected,
        identity,
        prefix,
        paged.map_or(
            read.manifest().block_size_tokens,
            crate::PagedCacheOptions::block_size_tokens,
        ),
    )?;
    let manifest = restore.manifest();
    let prefix_len = i32::try_from(manifest.total_prefix_tokens)
        .map_err(|_| PromptCacheError::Malformed("prompt-cache prefix exceeds i32".into()))?;
    let layer_frontiers = expected.layer_frontiers(manifest.total_prefix_tokens)?;
    let Some(options) = paged else {
        if expected.topology().cache_rank_identity().is_some() {
            return Err(ReplicatedTextSessionError::Contract(
                "resident prompt cache requires local state".into(),
            ));
        }
        let mut state = mechanisms
            .allocate_state(&allocation, None, None, 0, context)
            .map_err(ReplicatedTextSessionError::Mechanism)?;
        mechanisms
            .install_resident_cache(&mut state, &restore, &layer_frontiers, context)
            .map_err(ReplicatedTextSessionError::Mechanism)?;
        return Ok((state, manifest.clone()));
    };
    let mut target =
        M::CacheRestore::begin(options, context).map_err(ReplicatedTextSessionError::LiveCache)?;
    restore.restore_blocks(&mut target)?;
    restore.restore_states(&mut target)?;
    let restored = target
        .complete(manifest)
        .map_err(ReplicatedTextSessionError::LiveCache)?;
    let state = mechanisms
        .install_restored_cache(
            restored,
            manifest.topology.cache_rank_identity(),
            manifest.global_layer_start,
            prefix_len,
            &layer_frontiers,
            &allocation,
        )
        .map_err(ReplicatedTextSessionError::Mechanism)?;
    Ok((state, manifest.clone()))
}

pub(super) fn publish_cached_state<B, M, A, P>(
    mechanisms: &mut M,
    state: &mut M::State,
    store: &dyn PromptCacheStore,
    descriptor: PromptCacheDescriptor,
    prefix: &[u32],
    options: &PromptCacheOptions,
) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A, P, M::Error>>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextState<B>,
    A: std::fmt::Display,
    P: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    let layer_frontiers = descriptor.layer_frontiers(prefix.len())?;
    let inventory = mechanisms
        .cache_export(state, &descriptor, &layer_frontiers)
        .map_err(ReplicatedTextSessionError::Mechanism)?;
    Ok(crate::publish_prompt_cache(
        &inventory, store, descriptor, prefix, options,
    )?)
}

// Publication depends on the state mechanism and is shared across session routes.
#[inline(never)]
pub(super) fn save_selected_state<B, M, A, P>(
    mechanisms: &mut M,
    state: &mut M::State,
    policy: &crate::CacheResidencyPolicy,
    store: &dyn PromptCacheStore,
    descriptor: PromptCacheDescriptor,
    prefix_token_ids: &[u32],
    options: &PromptCacheOptions,
    context: &B::Executor,
) -> Result<PromptCacheManifest, ReplicatedTextSessionError<A, P, M::Error>>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextState<B>,
    A: std::fmt::Display,
    P: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    let manifest = match policy {
        crate::CacheResidencyPolicy::Device => mechanisms
            .publish_resident_cache(
                state,
                store,
                descriptor.clone(),
                prefix_token_ids,
                options,
                context,
            )
            .map_err(ReplicatedTextSessionError::Mechanism)?,
        crate::CacheResidencyPolicy::Paged(_) => {
            crate::cache::with_rank_prompt_cache_store(store, descriptor.topology(), |store| {
                publish_cached_state::<B, M, A, P>(
                    mechanisms,
                    state,
                    store,
                    descriptor.clone(),
                    prefix_token_ids,
                    options,
                )
            })?
        }
    };
    manifest.validate_compatibility(&descriptor, prefix_token_ids)?;
    Ok(manifest)
}
