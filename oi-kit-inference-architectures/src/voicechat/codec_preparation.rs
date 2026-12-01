//! Exact retained VoiceChat component sources projected into portable codec preparation.

use super::{
    artifact::RetainedVoiceChatArtifacts, checkpoint::Component, parameters::SpeechParameterError,
};
use oi_kit_inference_codec::{
    ear_decoder_preparation::{DecoderPreparationError, PreparedDecoderBindings},
    ear_encoder_preparation::{EncoderPreparationError, PreparedEncoderBindings},
    prvq_preparation::{PreparedQuantizerBindings, QuantizerPreparationError},
};

/// Missing component sources, invalid codec geometry or typed codec recipe failure.
#[derive(Debug, thiserror::Error)]
pub enum CodecPreparationError<E> {
    /// Selected sources do not contain the requested component.
    #[error(transparent)]
    Parameters(#[from] SpeechParameterError),
    /// Normalized codec geometry is invalid.
    #[error(transparent)]
    Geometry(#[from] oi_kit_inference_codec::Error),
    /// Canonical recipes cannot realize the selected codec component.
    #[error(transparent)]
    Preparation(E),
}

fn component_recipe<'a>(
    artifacts: &'a RetainedVoiceChatArtifacts,
    component: Component,
    name: &str,
) -> Option<&'a oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe> {
    artifacts
        .plan()
        .parameters()
        .get(name)
        .filter(|parameter| parameter.component == component)
        .map(|parameter| &parameter.recipe)
}

/// Retains only the neural decoder's admitted component source and recipes.
/// Codec-owned preparation validates its symbolic layout and selects bounded
/// F32 execution conversions without reading payloads or creating native modules.
/// Quantizer and spectral reconstruction remain separate construction roles.
pub fn prepare_neural_decoder(
    artifacts: &RetainedVoiceChatArtifacts,
) -> Result<PreparedDecoderBindings, CodecPreparationError<DecoderPreparationError>> {
    let source = artifacts.component_source(Component::CodecDecoder).ok_or(
        SpeechParameterError::MissingComponent(Component::CodecDecoder),
    )?;
    let declared = super::codec::released_declarations()?;
    PreparedDecoderBindings::from_recipes(declared.decoder.clone(), source.clone(), |name| {
        component_recipe(artifacts, Component::CodecDecoder, name)
    })
    .map_err(CodecPreparationError::Preparation)
}

/// Projects retained codec-quantizer authority into independently leased codebooks.
/// Neural encoder/decoder and the TTS feedback table retain separate source roles.
pub fn prepare_quantizer(
    artifacts: &RetainedVoiceChatArtifacts,
) -> Result<PreparedQuantizerBindings, CodecPreparationError<QuantizerPreparationError>> {
    let source = artifacts
        .component_source(Component::CodecQuantizer)
        .ok_or(SpeechParameterError::MissingComponent(
            Component::CodecQuantizer,
        ))?;
    let declared = super::codec::released_declarations()?;
    PreparedQuantizerBindings::from_recipes(declared.quantizer.clone(), source.clone(), |name| {
        component_recipe(artifacts, Component::CodecQuantizer, name)
    })
    .map_err(CodecPreparationError::Preparation)
}

/// Retains only the neural encoder's admitted component source and recipes.
/// Codec-owned preparation validates its symbolic layout and selects bounded
/// F32 execution conversions without reading payloads or creating native modules.
/// Quantizer and spectral reconstruction remain separate construction roles.
pub fn prepare_neural_encoder(
    artifacts: &RetainedVoiceChatArtifacts,
) -> Result<PreparedEncoderBindings, CodecPreparationError<EncoderPreparationError>> {
    let source = artifacts.component_source(Component::CodecEncoder).ok_or(
        SpeechParameterError::MissingComponent(Component::CodecEncoder),
    )?;
    let declared = super::codec::released_declarations()?;
    PreparedEncoderBindings::from_recipes(declared.encoder.clone(), source.clone(), |name| {
        component_recipe(artifacts, Component::CodecEncoder, name)
    })
    .map_err(CodecPreparationError::Preparation)
}
