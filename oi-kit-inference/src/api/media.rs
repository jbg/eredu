//! Backend-neutral tokenizer and media-preparation facade.

use oi_kit_inference_core::{
    MediaBinding, MediaRequestError, MultimodalPreparationFailure, MultimodalPreparationSession,
    MultimodalRequest, TextExecutionSession, TextGenerationBackend,
};

use super::{LoadedModel, TextModelError};
use crate::runtime::chat::PreparedChat;

/// Failure while preparing portable media for a selected backend session.
#[derive(Debug, thiserror::Error)]
pub enum MultimodalPreparationError {
    /// Decoded media or rendered-placeholder composition was invalid.
    #[error(transparent)]
    Request(#[from] MediaRequestError),
    /// The attached tokenizer failed to encode a text segment.
    #[error(transparent)]
    Text(#[from] TextModelError),
    /// The selected artifact or companions cannot admit the requested modality.
    #[error(transparent)]
    Capability(#[from] oi_kit_inference_core::CapabilityError),
    /// The selected backend could not preprocess the request.
    #[error("selected backend failed multimodal preparation: {0}")]
    Backend(#[source] oi_kit_inference_core::BackendFailure),
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B> + MultimodalPreparationSession<B>>
    LoadedModel<B, S>
{
    /// Tokenizes text segments and asks this model's backend to prepare media.
    pub fn prepare_multimodal_input(
        &self,
        request: &MultimodalRequest,
    ) -> Result<S::Prompt, MultimodalPreparationError> {
        let tokenized = request.tokenize(|text| self.encode(text, false))?;
        self.runtime
            .session()
            .prepare_multimodal_input(&tokenized, &mut |text| self.encode(text, false))
            .map_err(|error| match error {
                MultimodalPreparationFailure::Capability(error) => {
                    MultimodalPreparationError::Capability(error)
                }
                MultimodalPreparationFailure::Backend(error) => {
                    MultimodalPreparationError::Backend(
                        oi_kit_inference_core::BackendFailure::from_error(error),
                    )
                }
                MultimodalPreparationFailure::Text(error) => {
                    MultimodalPreparationError::Text(error)
                }
            })
    }

    /// Binds decoded media to a rendered chat and prepares its backend prompt.
    pub fn prepare_chat_multimodal_input(
        &self,
        prepared_chat: &PreparedChat,
        bindings: &[MediaBinding],
    ) -> Result<S::Prompt, MultimodalPreparationError> {
        let request = MultimodalRequest::from_chat(prepared_chat.rendered_prompt(), bindings)?;
        self.prepare_multimodal_input(&request)
    }
}
