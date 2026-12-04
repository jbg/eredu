//! Backend-neutral loaded-model ownership and text generation.

use oi_kit_inference_architectures::ModelKind;
use oi_kit_inference_core::generation::{
    resolve_generation_config, CheckpointGenerationConfig, GenerationConfigOverrides,
    ResolvedGenerationConfig,
};
use oi_kit_inference_core::{
    ModelRuntime, TextExecutionSession, TextGenerationBackend, TextGenerationConfig, TokenOutput,
};
use oi_kit_inference_text::tokenizer::{ModelChatTemplate, Tokenizer as ChatTokenizer};

/// Backend-independent failure from tokenizer-aware text facade operations.
#[derive(Debug, thiserror::Error)]
pub enum TextModelError {
    /// Portable generation configuration was invalid.
    #[error(transparent)]
    Generation(#[from] oi_kit_inference_core::generation::GenerationError),
    /// Chat-template selection, inspection, or rendering failed.
    #[error(transparent)]
    Template(#[from] oi_kit_inference_text::error::Error),
    /// Tokenizer encoding or decoding failed.
    #[error(transparent)]
    Tokenizer(#[from] Box<dyn std::error::Error + Send + Sync>),
    /// No chat template is attached to the loaded model.
    #[error("the loaded model does not provide a chat template")]
    MissingChatTemplate,
    /// The request contains invalid declarations, history, or options.
    #[error(transparent)]
    InvalidRequest(#[from] ChatRequestError),
    /// The selected protocol cannot honor a valid requested capability.
    #[error(transparent)]
    UnsupportedCapability(#[from] ChatCapabilityRejection),
    /// Native protocol or constraint construction failed.
    #[error(transparent)]
    ConstraintPreparation(#[from] ConstraintPreparationError),
}

/// Invalid input; applications must correct the request rather than retry without tools.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatRequestError {
    /// A declaration or history name is missing, empty or not a string.
    #[error("{path} must be a non-empty tool name string")]
    InvalidToolName {
        /// Exact declaration or history field.
        path: String,
    },
    /// Two declarations use the same application name.
    #[error("duplicate tool function name {name:?}")]
    DuplicateToolName {
        /// Repeated application name.
        name: String,
    },
    /// A tool declaration or parameter schema is invalid.
    #[error("{reason}")]
    ToolDefinition {
        /// Index in the supplied declarations.
        index: usize,
        /// Validation diagnostic.
        reason: String,
    },
    /// An option has the wrong type or an invalid value.
    #[error("invalid {field}: {reason}")]
    InvalidOption {
        /// Request field or template kwarg.
        field: String,
        /// Validation diagnostic.
        reason: String,
    },
    /// Individually valid options contradict each other.
    #[error("{first} cannot be combined with {second}")]
    ConflictingOptions {
        /// First conflicting field.
        first: String,
        /// Second conflicting field.
        second: String,
    },
    /// A required call has no declared tools.
    #[error("tool_choice is required but no tools were supplied")]
    RequiredToolsMissing,
    /// History cannot be represented safely by the selected protocol.
    #[error("messages[{message_index}].tool_calls[{call_index}]: {reason}")]
    ToolHistory {
        /// Message containing the call.
        message_index: usize,
        /// Call within the message.
        call_index: usize,
        /// Validation diagnostic.
        reason: String,
    },
}

/// A valid request asks for a capability unavailable in the selected protocol.
/// Only `NativeTools` rejections describe limitations removable by tool emulation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChatCapabilityRejection {
    /// Native tools are unavailable; applications may prepare their own emulated request.
    #[error(transparent)]
    NativeTools(#[from] crate::runtime::chat::NativeToolRejection),
    /// The protocol cannot apply the requested reasoning control.
    #[error("reasoning control {control} is unavailable: {reason}")]
    ReasoningControl {
        /// Requested control.
        control: String,
        /// Protocol diagnostic.
        reason: String,
    },
    /// Explicit reasoning requires a parser unless raw reasoning was allowed.
    #[error("unsupported reasoning: {reason}")]
    ReasoningParsing {
        /// Parsing diagnostic.
        reason: String,
    },
}

/// Protocol/tokenizer or compiler failures, without an automatic emulation guarantee.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConstraintPreparationError {
    /// Required response tokens do not satisfy the selected protocol.
    #[error("invalid structural tokens: {reason}")]
    StructuralTokens {
        /// Token validation diagnostic.
        reason: String,
    },
    /// Protocol construction violated its contract.
    #[error("invalid protocol: {reason}")]
    Protocol {
        /// Protocol diagnostic.
        reason: String,
    },
    /// Tokenizer grammar data or request grammar construction failed.
    #[error("native constraint compilation failed: {reason}")]
    Compiler {
        /// Compiler diagnostic.
        reason: String,
    },
}

impl From<crate::runtime::chat::ToolNameNormalizationError> for TextModelError {
    fn from(error: crate::runtime::chat::ToolNameNormalizationError) -> Self {
        use crate::runtime::chat::{NativeToolRejection, ToolNameNormalizationError};
        match error {
            ToolNameNormalizationError::InvalidName { path } => {
                ChatRequestError::InvalidToolName { path }.into()
            }
            ToolNameNormalizationError::DuplicateDeclaration { name } => {
                ChatRequestError::DuplicateToolName { name }.into()
            }
            ToolNameNormalizationError::UnsupportedDialect { name } => {
                ChatCapabilityRejection::NativeTools(
                    NativeToolRejection::ToolNameRulesUnavailable { name },
                )
                .into()
            }
            ToolNameNormalizationError::AliasUnavailable { name } => {
                ChatCapabilityRejection::NativeTools(
                    NativeToolRejection::ToolNameAliasUnavailable { name },
                )
                .into()
            }
        }
    }
}

/// Asynchronous token generation with backend-independent errors.
pub struct TextGeneration<'a, B: TextGenerationBackend, S: TextExecutionSession<B>> {
    pub(super) inner: oi_kit_inference_core::TextGeneration<'a, B, S>,
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> TextGeneration<'_, B, S> {
    /// Largest completed plain-text prefill chunk, if its size is known.
    pub fn prefill_chunk_tokens(&self) -> Option<usize> {
        self.inner.prefill_chunk_tokens()
    }

    /// Settles retained submissions without consuming another token. Useful before
    /// observing a continuation forecast; failures close the iterator.
    pub fn synchronize(&mut self) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.inner.synchronize()
    }
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> Iterator for TextGeneration<'_, B, S> {
    type Item = Result<GeneratedToken<B>, oi_kit_inference_core::BackendFailure>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|result| {
            result
                .map(|inner| GeneratedToken { inner })
                .map_err(oi_kit_inference_core::BackendFailure::from_error)
        })
    }
}

/// Backend-owned token whose host observation has a portable error boundary.
pub struct GeneratedToken<B: TextGenerationBackend> {
    inner: B::Token,
}

impl<B: TextGenerationBackend> Clone for GeneratedToken<B> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<B: TextGenerationBackend> GeneratedToken<B> {
    /// Observes the generated ID, preserving any backend failure as its source.
    pub fn token_id(&self) -> Result<u32, oi_kit_inference_core::BackendFailure> {
        self.inner
            .token_id()
            .map_err(oi_kit_inference_core::BackendFailure::from_error)
    }
}

impl<B: TextGenerationBackend> TokenOutput for GeneratedToken<B> {
    type Error = oi_kit_inference_core::BackendFailure;
    fn token_id(&self) -> Result<u32, Self::Error> {
        self.token_id()
    }
}

/// Failure while incrementally decoding tokenizer output.
#[derive(Debug, thiserror::Error)]
pub enum TextDecoderError {
    /// The checkpoint tokenizer rejected the token stream.
    #[error(transparent)]
    Tokenizer(#[from] Box<dyn std::error::Error + Send + Sync>),
    /// Decoding ended with a partial byte-fallback sequence.
    #[error("generated token stream ended with an incomplete tokenizer byte sequence")]
    IncompleteByteSequence,
}

/// Stateful tokenizer decoder for incrementally generated token ids.
#[derive(Clone)]
pub struct TextDecoder {
    // Immutable tokenizer configuration is shared between exact decoder forks;
    // only the incremental IDs/prefix below are independently copied.
    pub(crate) tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    pub(crate) skip_special_tokens: bool,
    pub(crate) ids: Vec<u32>,
    pub(crate) prefix: String,
    pub(crate) prefix_index: usize,
}

impl TextDecoder {
    /// Creates independent incremental state over an immutable tokenizer.
    pub(crate) fn from_shared_tokenizer(
        tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
        skip_special_tokens: bool,
    ) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    fn decode_window(&self) -> Result<String, TextDecoderError> {
        Ok(self.tokenizer.decode(&self.ids, self.skip_special_tokens)?)
    }

    /// The tokenizer may withhold a whole chunk ending in U+FFFD until another
    /// token arrives. At normal generation completion its final decode is authoritative.
    pub(crate) fn final_suffix(&self) -> Result<String, TextDecoderError> {
        let decoded = self.decode_window()?;
        decoded
            .strip_prefix(&self.prefix)
            .map(str::to_owned)
            .ok_or_else(|| {
                TextDecoderError::Tokenizer(
                    "final tokenizer decoding changed the streamed prefix".into(),
                )
            })
    }

    /// Checks that no incomplete tokenizer bytes remain unpublished.
    pub(crate) fn finish(&self) -> Result<(), TextDecoderError> {
        let decoded = self.decode_window()?;
        if decoded.len() > self.prefix.len() {
            return Err(TextDecoderError::IncompleteByteSequence);
        }
        Ok(())
    }

    /// Starts a separate text segment without changing its immutable tokenizer.
    pub(crate) fn reset(&mut self) {
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
    }

    /// Bounds decoder retention and all text it can hand to an incremental
    /// parser during a finite generated-token run. Decoder chains may expand
    /// strings; price each stage, including empty-pattern replacements. Counting
    /// the maximum full decode once per decision is conservative for incremental
    /// lookbehind and avoids assuming prefix-stable tokenizer cleanup.
    pub(crate) fn continuation_storage_bounds(&self, max_tokens: u64) -> Option<(u64, u64)> {
        use tokenizers::decoders::DecoderWrapper as D;
        fn decoded_bound(decoder: &D, bytes: u64, count: u64) -> Option<u64> {
            match decoder {
                D::Sequence(sequence) => sequence
                    .get_decoders()
                    .iter()
                    .try_fold(bytes, |bytes, decoder| decoded_bound(decoder, bytes, count)),
                D::ByteLevel(_) | D::ByteFallback(_) => bytes.checked_mul(3),
                D::BPE(bpe) if bpe.suffix.is_empty() => bytes.checked_mul(2)?.checked_add(count),
                D::BPE(_) | D::Metaspace(_) | D::Fuse(_) | D::Strip(_) => Some(bytes),
                D::WordPiece(_) => bytes.checked_add(count),
                D::CTC(_) => bytes.checked_mul(2)?.checked_add(count),
                D::Replace(replace) => bytes.checked_add(
                    bytes
                        .checked_add(count)?
                        .checked_mul(replace.content.len() as u64)?,
                ),
            }
        }
        let token_bytes = self
            .tokenizer
            .get_vocab(true)
            .keys()
            .map(String::len)
            .max()? as u64;
        let raw = token_bytes.checked_mul(max_tokens)?;
        let decoded = match self.tokenizer.get_decoder() {
            Some(decoder) => decoded_bound(decoder, raw, max_tokens)?,
            None => raw.checked_add(max_tokens)?,
        };
        let storage = max_tokens.checked_mul(4)?.checked_add(decoded)?;
        // Include tokenizer-confirmed structural spellings in the same bound.
        let emitted = decoded.checked_mul(max_tokens)?.checked_add(raw)?;
        Some((storage, emitted))
    }

    pub(crate) fn snapshot_storage_bytes(&self) -> Option<u64> {
        let Self {
            tokenizer: _,
            skip_special_tokens: _,
            ids,
            prefix,
            prefix_index: _,
        } = self;
        // The immutable tokenizer is shared by Arc; only mutable decoding state
        // is copied, including text not yet emitted as a complete UTF-8 chunk.
        (std::mem::size_of::<Self>() as u64)
            .checked_add((ids.len() as u64).checked_mul(4)?)?
            .checked_add(prefix.len() as u64)
    }
    /// Decodes one token, returning text only when the token completes a chunk.
    pub fn step(&mut self, id: u32) -> Result<Option<String>, TextDecoderError> {
        tokenizers::tokenizer::step_decode_stream(
            &self.tokenizer,
            vec![id],
            self.skip_special_tokens,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(TextDecoderError::Tokenizer)
    }
}

/// Facade-owned text options shared by pre-load inspection and model loading.
///
/// Supply these options once to [`super::PreparedTextModel::from_artifact`].
/// Inspection and loading then share the resolved text metadata.
#[derive(Debug, Clone, Default)]
pub struct TextModelOptions {
    /// Replaces checkpoint chat-template selection with a caller-supplied Jinja
    /// template or named-template collection, including application builtins.
    /// Tokenizer variables, EOS ids, and generation defaults still come from
    /// the checkpoint. Template selection and rendering are checked by
    /// [`LoadedModel::prepare_chat`].
    ///
    /// `None` uses checkpoint metadata. If it supplies no template, loading
    /// succeeds and chat preparation returns [`TextModelError::MissingChatTemplate`].
    /// No model family receives an implicit template. Raw token generation
    /// remains available.
    pub chat_template: Option<ModelChatTemplate>,
}

/// Backend-neutral tokenizer and chat metadata attached to a prepared runtime.
pub struct LoadedTextModelConfig {
    /// Canonical architecture family reported to clients.
    pub model_family: ModelKind,
    /// Parsed implementation or nested text-model type.
    pub effective_model_type: String,
    /// Model identity supplied to chat-template rendering.
    pub model_id: String,
    /// Optional checkpoint or caller-supplied chat template or named collection.
    pub chat_template: Option<ModelChatTemplate>,
    /// Checkpoint EOS vocabulary ids.
    pub eos_token_ids: Vec<u32>,
    /// Optional checkpoint sampling recommendations.
    pub checkpoint_generation_config: Option<CheckpointGenerationConfig>,
}

/// A prepared backend model together with its portable text metadata.
///
/// The type contains no backend tensor, device, stream, or completion type.
/// Backend-specific state remains owned by [`ModelRuntime`].
pub struct LoadedModel<B: TextGenerationBackend, S: TextExecutionSession<B>> {
    pub(crate) session_identity: String,
    pub(super) prompt_cache_store: Option<super::prompt_cache::AttachedPromptCache<B, S>>,
    pub(crate) runtime: ModelRuntime<B, S>,
    pub(crate) tokenizer: ChatTokenizer,
    pub(crate) tokenizer_fingerprint: [u8; 32],
    pub(crate) token_validity: std::sync::Arc<oi_kit_inference_core::TokenFilter>,
    pub(crate) chat_template: Option<ModelChatTemplate>,
    pub(crate) model_family: ModelKind,
    pub(crate) effective_model_type: String,
    pub(crate) model_id: String,
    pub(crate) eos_token_ids: Vec<u32>,
    pub(crate) checkpoint_generation_config: Option<CheckpointGenerationConfig>,
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> LoadedModel<B, S> {
    /// Reports whether the selected executable can chunk ordinary plain-text
    /// prefill. Prepared media, captures and interventions retain a full pass.
    pub fn prefill_chunking_support(&self) -> Result<(), &'static str> {
        self.runtime.session().text_prefill_chunking_support()
    }

    /// Settles prior work and clears request state for a fresh request.
    ///
    /// Retains loaded weights, admitted parameter conversions, tokenizer, model identity
    /// and execution placement.
    /// Use [`Self::trim_parameter_conversions`] separately to release optional
    /// conversions on backends that implement that operation.
    /// Success guarantees fresh-session behavior for the next generation with
    /// the same prompt and configuration. An error does not establish safe reuse.
    /// Failures use the same [`oi_kit_inference_core::BackendFailure`] for every backend.
    pub fn reset(&mut self) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.runtime.reset()
    }

    /// Waits for this model's submitted work without clearing request state.
    ///
    /// Call after generation or cancellation to establish successful settlement
    /// before reuse or eviction with `drop(model)`. Dropping a generation iterator
    /// waits for retained work but cannot report errors; this operation can.
    /// Success means the session is healthy and has no pending submission
    /// authority. Failure leaves unresolved resources under backend ownership.
    /// This does not flush allocator caches or promise process-wide memory release.
    /// Inspect [`oi_kit_inference_core::BackendFailure::kind`] for portable error handling;
    /// the original backend detail remains available through its error source.
    pub fn synchronize(&self) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.runtime.synchronize()
    }

    /// Returns weight-residency telemetry when the loaded session provides it.
    pub fn residency_telemetry(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::ResidencyTelemetry>,
        oi_kit_inference_core::BackendFailure,
    > {
        self.runtime.session().residency_telemetry()
    }

    /// Returns expert-cache telemetry when the loaded session provides it.
    pub fn expert_cache_telemetry(
        &self,
    ) -> Result<
        Option<oi_kit_inference_core::ExpertCacheTelemetry>,
        oi_kit_inference_core::BackendFailure,
    > {
        self.runtime.session().expert_cache_telemetry()
    }

    /// Combines any prepared backend runtime with portable tokenizer metadata.
    pub fn from_runtime(
        runtime: ModelRuntime<B, S>,
        tokenizer: ChatTokenizer,
        config: LoadedTextModelConfig,
    ) -> Self {
        let (tokenizer_fingerprint, token_validity) =
            super::tokenizer::generation_vocabulary(&tokenizer);
        Self {
            session_identity: super::observed::new_identity("session"),
            prompt_cache_store: None,
            runtime,
            tokenizer,
            tokenizer_fingerprint,
            token_validity: std::sync::Arc::new(token_validity),
            chat_template: config.chat_template,
            model_family: config.model_family,
            effective_model_type: config.effective_model_type,
            model_id: config.model_id,
            eos_token_ids: config.eos_token_ids,
            checkpoint_generation_config: config.checkpoint_generation_config,
        }
    }

    pub(crate) const fn runtime(&self) -> &ModelRuntime<B, S> {
        &self.runtime
    }

    /// Returns portable metadata for the backend that owns this model.
    pub fn backend_descriptor(&self) -> oi_kit_inference_core::BackendDescriptor {
        self.runtime.backend().descriptor()
    }

    /// Returns the canonical architecture family.
    pub const fn model_family(&self) -> ModelKind {
        self.model_family
    }

    /// Returns the parsed implementation or nested text-model type.
    pub fn effective_model_type(&self) -> &str {
        &self.effective_model_type
    }

    /// Borrows the tokenizer attached to the prepared model.
    pub const fn tokenizer(&self) -> &ChatTokenizer {
        &self.tokenizer
    }

    /// Returns the stable token-id vocabulary fingerprint.
    pub const fn tokenizer_fingerprint(&self) -> &[u8; 32] {
        &self.tokenizer_fingerprint
    }

    /// Encodes text to tokenizer ids.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TextModelError> {
        Ok(self
            .tokenizer
            .encode(text, add_special_tokens)?
            .get_ids()
            .to_vec())
    }

    /// Decodes tokenizer ids back to text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TextModelError> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(TextModelError::Tokenizer)
    }

    /// Creates an independent stateful decoder for streaming generated tokens.
    pub fn text_decoder(&self, skip_special_tokens: bool) -> TextDecoder {
        TextDecoder::from_shared_tokenizer(self.tokenizer.shared_tokenizer(), skip_special_tokens)
    }

    /// Returns sampling values from `generation_config.json` or, in its absence, embedded GGUF metadata.
    pub fn checkpoint_generation_config(&self) -> Option<&CheckpointGenerationConfig> {
        self.checkpoint_generation_config.as_ref()
    }

    /// Resolves request overrides over checkpoint recommendations and fallbacks.
    pub fn resolve_generation_config(
        &self,
        overrides: GenerationConfigOverrides,
    ) -> Result<ResolvedGenerationConfig, oi_kit_inference_core::generation::GenerationError> {
        resolve_generation_config(self.checkpoint_generation_config.as_ref(), overrides)
    }

    /// Trained canvas extent reported by the selected block-refinement realization.
    pub fn refinement_canvas_length(&self) -> Option<std::num::NonZeroU32> {
        self.runtime.session().refinement_canvas_length()
    }

    /// Starts generation of committed native token handles from tokenizer ids.
    /// Only IDs with a consistent mapping in this model's tokenizer may be
    /// sampled, even when the model's output vocabulary is padded or sparse.
    /// Use [`Self::reset`] to establish fresh request state when reusing a model.
    pub fn generate_tokens(
        &mut self,
        prompt_token_ids: Vec<u32>,
        config: TextGenerationConfig,
    ) -> Result<TextGeneration<'_, B, S>, oi_kit_inference_core::BackendFailure> {
        oi_kit_inference_core::TextGeneration::with_token_filter(
            &mut self.runtime,
            prompt_token_ids,
            config,
            (*self.token_validity).clone(),
        )
        .map(|inner| TextGeneration { inner })
        .map_err(oi_kit_inference_core::BackendFailure::from_error)
    }

    /// Returns the model id passed to chat-template rendering.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Returns whether a chat template is attached to the model.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Replaces the template used by subsequent chat preparation and template
    /// inspection. Existing prepared chats retain their rendered prompt and
    /// protocol metadata. Validation occurs when the template is used.
    ///
    /// `None` disables chat preparation with [`TextModelError::MissingChatTemplate`];
    /// it does not reload checkpoint metadata or select a fallback.
    pub fn set_chat_template(&mut self, template: Option<ModelChatTemplate>) {
        self.tokenizer.clear_chat_template_cache();
        self.chat_template = template;
    }

    /// Returns the configured EOS token ids.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns true when `id` is a configured EOS token id.
    pub fn is_eos_token(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B>
            + oi_kit_inference_core::ModelCapabilitySession<B>,
    > LoadedModel<B, S>
{
    /// Settles submitted work and releases optional parameter conversions while
    /// preserving loaded weights and request state. Future inference can retain
    /// conversions again within the selected policy. Reset preserves conversions;
    /// this operation neither flushes allocator caches nor promises RSS reduction.
    ///
    /// Results contain released group claims/payload and remaining admission usage.
    /// Shared owners, snapshots or native graphs may keep backing alive. Repeated
    /// trimming is idempotent. Read [`Self::parameter_conversion_retention`] for
    /// effective policy and fresh usage, and query forecasts again after trimming
    /// so they project newly uncached casts. Unsupported backends return a typed
    /// [`oi_kit_inference_core::residency::ParameterConversionTrimError::Unsupported`].
    pub fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        Vec<oi_kit_inference_core::residency::ParameterConversionRetentionTrimReport>,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        self.runtime.trim_parameter_conversions()
    }
}
