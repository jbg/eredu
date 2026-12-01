//! Portable cache/state policy and prompt-cache schemas.
//!
//! Runtime ownership, admission, storage transitions, and backing-store
//! scheduling live in `oi-kit-inference-runtime` so this crate remains declarative.

/// Exact append-stream storage geometry and operations.
pub mod append_stream;
/// Native transfer interfaces for cache storage and restoration.
pub mod mechanisms;
mod policy;
mod prompt;
mod store;
pub use store::{
    PromptCacheRead, PromptCacheReader, PromptCacheStore, PromptCacheStoreError, PromptCacheWrite,
};

pub use policy::{
    AppendStreamPolicy, CacheBlockId, CachePolicyError, CacheRankIdentity, CacheRepresentation,
    CacheStreamId, CacheTier, LayerCachePolicy, MutableStateResidency, PoolingStateComponent,
    StateComponentPolicy, StateComponentRole, StateElementBounds, StateResidencyClass,
    StateTensorDimension, StateTensorDtype, StateTensorOwner, StateTensorPolicy,
    StateTensorPresence, StateTensorRole,
};
pub use prompt::{
    derive_prompt_cache_architecture_fingerprint, prompt_cache_token_fingerprint,
    validate_prompt_cache_model_identity, PromptCacheBlock, PromptCacheDescriptor,
    PromptCacheError, PromptCacheManifest, PromptCacheModelIdentity, PromptCacheOptions,
    PromptCacheStateSegment, PromptCacheStateTensor, PromptCacheStreamFrontier,
    PromptCacheTokenDigest, PromptCacheTopology, PROMPT_CACHE_SCHEMA_VERSION,
};
