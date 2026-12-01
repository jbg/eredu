//! Admission of the LFM3 Omni multimodal checkpoint.

use std::path::Path;

#[cfg(feature = "audio")]
use oi_kit_inference_checkpoint::recipe::RecipeDtype;
use oi_kit_inference_nn::{Error, Tensor};
use serde_json::Value;

#[cfg(feature = "audio")]
use super::{
    audio::BindingSource,
    vision::{PreparedVisionExecution, VisionPromptAdmission},
};
use super::{
    audio::{AdmittedAudioGguf, ArtifactError, PreparedAudio, ProcessorConfig},
    projected_prompt::ProjectedPrompt,
    vision::{Declaration, MediaTokens, ProjectorConfig},
};
#[cfg(feature = "audio")]
use crate::processor_execution::PreparedProcessor;
use crate::processor_plan::{MediaFraming, QwenPatchPlan, QwenProcessorPlan};

fn checkpoint(error: impl std::fmt::Display) -> ArtifactError {
    ArtifactError::Checkpoint(error.to_string())
}

mod gguf;
pub use gguf::AdmittedOmniGguf;

#[cfg(feature = "audio")]
mod turn;
#[cfg(feature = "audio")]
pub use turn::{OmniAudioSelection, OmniTurnError, PreparedOmniTurn};

fn vision_declaration(config: &Value) -> Result<Declaration, ArtifactError> {
    if config["model_type"] != "lfm3_omni"
        || config["architectures"] != serde_json::json!(["Lfm3OmniForConditionalGeneration"])
    {
        return Err(checkpoint("expected an LFM3 Omni generative checkpoint"));
    }
    Ok(Declaration::new(
        serde_json::from_value(config["vision_config"].clone())?,
        ProjectorConfig::from_config_value(config)?,
        "model.vision_tower",
        "model.multi_modal_projector",
    )?)
}

pub(super) fn marker_id(
    processor: &Value,
    tokenizer: &oi_kit_inference_text::tokenizer::Tokenizer,
    key: &str,
) -> Result<i32, Error> {
    processor[key]
        .as_str()
        .and_then(|token| tokenizer.token_to_id(token))
        .and_then(|id| i32::try_from(id).ok())
        .ok_or_else(|| Error::backend(format!("invalid Omni processor marker {key}")))
}

pub(super) fn vision_tokens(
    config: &Value,
    processor: &Value,
    tokenizer: &oi_kit_inference_text::tokenizer::Tokenizer,
) -> Result<MediaTokens, Error> {
    let tokens = MediaTokens {
        image_token_id: marker_id(processor, tokenizer, "image_token")?,
        video_token_id: marker_id(processor, tokenizer, "video_token")?,
        vision_start_token_id: marker_id(processor, tokenizer, "vision_start_token")?,
        vision_end_token_id: marker_id(processor, tokenizer, "vision_end_token")?,
    };
    let vocab = config["text_config"]["vocab_size"].as_i64();
    if processor["vision_markers"] != true
        || config["image_token_id"] != tokens.image_token_id
        || config["video_token_id"] != tokens.video_token_id
        || [tokens.vision_start_token_id, tokens.vision_end_token_id]
            .into_iter()
            .any(|id| vocab.is_none_or(|vocab| i64::from(id) >= vocab))
    {
        return Err(Error::backend(
            "Omni model and processor vision markers disagree",
        ));
    }
    Ok(tokens)
}

/// Retained Omni checkpoint with shared language, speech and vision sources.
pub struct PreparedOmni {
    speech: PreparedAudio,
    #[cfg(feature = "audio")]
    vision: Declaration,
    #[cfg(feature = "audio")]
    vision_weights: BindingSource,
    #[cfg(feature = "audio")]
    gguf: bool,
    #[cfg(feature = "audio")]
    processor: QwenProcessorPlan,
    tokens: MediaTokens,
    placeholders: [String; 3],
}

impl PreparedOmni {
    /// Validates the released SafeTensors checkpoint and bundled LiquidCodec.
    pub fn open(root: &Path, max_cached_shards: usize) -> Result<Self, ArtifactError> {
        Self::open_source(root, max_cached_shards, None)
    }

    /// Validates the released Omni GGUF pair and retains its exact weight sources.
    ///
    /// The asset directory supplies the matching Omni configuration, tokenizer,
    /// media processor, generation defaults and LiquidCodec configuration.
    /// A projector with decoded outputs requires a prepared cache policy.
    pub fn open_gguf(
        backbone: &Path,
        projector: &Path,
        assets: &Path,
        max_cached_readers: usize,
        prepared_cache: Option<
            &oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy,
        >,
    ) -> Result<Self, ArtifactError> {
        Self::open_source(
            assets,
            max_cached_readers,
            Some((backbone, projector, prepared_cache)),
        )
    }

    fn open_source(
        root: &Path,
        max_cached_readers: usize,
        gguf: Option<(
            &Path,
            &Path,
            Option<&oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
        )>,
    ) -> Result<Self, ArtifactError> {
        fn read(root: &Path, name: &str) -> Result<Vec<u8>, ArtifactError> {
            let path = root.join(name);
            std::fs::read(&path).map_err(|source| ArtifactError::Read { path, source })
        }

        let config: Value = serde_json::from_slice(&read(root, "config.json")?)?;
        let mut vision = vision_declaration(&config)?;
        let processor_bytes = read(root, "processor_config.json")?;
        let source: Value = serde_json::from_slice(&processor_bytes)?;
        if source["vision_markers"] != true || source["audio_markers"] != true {
            return Err(checkpoint(
                "expected framed Omni image, video and audio inputs",
            ));
        }
        let audio_processor = ProcessorConfig::from_feature_extractor_class(
            &source["feature_extractor"],
            "Lfm3OmniFeatureExtractor",
        )?;
        let (speech, _vision_weights) = match gguf {
            Some((backbone, projector, prepared_cache)) => {
                let admitted =
                    AdmittedAudioGguf::open_multimodal(backbone, projector, Some(&vision))?;
                super::vision::gguf::select_projector_formats(admitted.projector(), &mut vision)?;
                PreparedAudio::prepare_gguf(
                    admitted,
                    root,
                    &config,
                    max_cached_readers,
                    prepared_cache,
                    Some((&vision, audio_processor)),
                )?
            }
            None => PreparedAudio::open_safetensors(
                root,
                root,
                &config,
                max_cached_readers,
                Some((&vision.safetensors_plan()?, audio_processor)),
            )?,
        };
        let tokenizer =
            oi_kit_inference_text::tokenizer::Tokenizer::from_bytes(&speech.text_assets.tokenizer)
                .map_err(checkpoint)?;
        let tokens = vision_tokens(&config, &source, &tokenizer)?;
        let mut ids = [
            tokens.image_token_id,
            tokens.video_token_id,
            tokens.vision_start_token_id,
            tokens.vision_end_token_id,
            speech.tokens.input,
            speech.tokens.output,
            speech.tokens.audio_start,
            speech.tokens.text_end,
            speech.tokens.mixed_start,
        ];
        ids.sort_unstable();
        if marker_id(&source, &tokenizer, "audio_token")? != speech.tokens.input
            || marker_id(&source, &tokenizer, "audio_out_token")? != speech.tokens.output
            || ids.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(checkpoint(
                "Omni model and processor media markers disagree",
            ));
        }
        let processor = QwenProcessorPlan::from_lfm3_vl(
            MediaFraming {
                start_token_id: tokens.vision_start_token_id as u32,
                end_token_id: tokens.vision_end_token_id as u32,
            },
            &processor_bytes,
        )
        .map_err(checkpoint)?;
        let geometry = vision.config();
        processor
            .validate_patches(QwenPatchPlan {
                patch_size: geometry.patch_size as usize,
                temporal_patch_size: geometry.temporal_patch_size as usize,
                merge_size: geometry.spatial_merge_size as usize,
            })
            .map_err(checkpoint)?;
        let framed = |key: &str| -> Result<String, ArtifactError> {
            let token = |key: &str| {
                source[key]
                    .as_str()
                    .ok_or_else(|| checkpoint(format!("missing Omni marker {key}")))
            };
            Ok(format!(
                "{}{}{}",
                token("vision_start_token")?,
                token(key)?,
                token("vision_end_token")?
            ))
        };
        let placeholders = [
            framed("image_token")?,
            framed("video_token")?,
            framed("audio_token")?,
        ];
        Ok(Self {
            speech,
            #[cfg(feature = "audio")]
            vision,
            #[cfg(feature = "audio")]
            vision_weights: _vision_weights.expect("vision plan was supplied"),
            #[cfg(feature = "audio")]
            gguf: gguf.is_some(),
            #[cfg(feature = "audio")]
            processor,
            tokens,
            placeholders,
        })
    }

    /// Retained language, audio and codec declarations and their source views.
    pub fn speech(&self) -> &PreparedAudio {
        &self.speech
    }

    /// Image and video token identities from the admitted tokenizer.
    #[cfg(feature = "audio")]
    pub(in crate::lfm3) fn media_tokens(&self) -> MediaTokens {
        self.tokens
    }

    /// Image and video processor policy retained from the publisher.
    #[cfg(feature = "audio")]
    fn vision_processor(&self) -> PreparedProcessor {
        PreparedProcessor::from_qwen(self.processor.clone())
    }

    /// Exact framed placeholder for one item in the checkpoint chat template.
    pub fn placeholder(&self, media: &oi_kit_inference_core::Media) -> &str {
        &self.placeholders[match media {
            oi_kit_inference_core::Media::Image(_) => 0,
            oi_kit_inference_core::Media::Video(_) => 1,
            oi_kit_inference_core::Media::Audio(_) => 2,
        }]
    }

    /// Retains vision request geometry from the shared Omni declaration.
    #[cfg(feature = "audio")]
    fn vision_admission(&self) -> Result<VisionPromptAdmission, Error> {
        VisionPromptAdmission::from_declarations(
            self.tokens,
            &self.vision,
            self.speech.language.args(),
        )
    }

    /// Retains the checkpoint's video and soundtrack prompt policy.
    #[cfg(feature = "audio")]
    fn video_prompt(&self) -> OmniVideoPrompt {
        OmniVideoPrompt {
            processor: self.processor.clone(),
            tokens: self.tokens,
            audio_token: self.speech.tokens.input,
            seconds_per_audio_position: 160.0 * 8.0
                / f64::from(self.speech.processor.sample_rate()),
        }
    }

    /// Prepares the same independent vision units as VL from the retained Omni source.
    #[cfg(feature = "audio")]
    fn prepare_vision(&self, dtype: RecipeDtype) -> Result<PreparedVisionExecution, ArtifactError> {
        if self.gguf {
            return Ok(PreparedVisionExecution::from_canonical_recipes(
                self.vision.clone(),
                self.vision_weights.source().clone(),
                self.vision_weights.recipes(),
                dtype,
            )?);
        }
        Ok(PreparedVisionExecution::new(
            self.vision.clone(),
            self.vision_weights.source(),
            dtype,
        )?)
    }
}

/// Portable Omni video framing and soundtrack alignment.
#[cfg(feature = "audio")]
struct OmniVideoPrompt {
    #[cfg(feature = "audio")]
    processor: QwenProcessorPlan,
    tokens: MediaTokens,
    audio_token: i32,
    seconds_per_audio_position: f64,
}

#[cfg(feature = "audio")]
impl OmniVideoPrompt {
    /// Wraps shared visual groups and inserts soundtrack positions after each group.
    ///
    /// Soundtrack positions address the projection of the entire clip, in order.
    fn expand(
        &self,
        video: &oi_kit_inference_core::Video,
        visual_ids: &[i32],
        audio_positions: usize,
    ) -> Result<Vec<i32>, Error> {
        let fps = video
            .source_fps()
            .ok_or_else(|| Error::backend("Omni video requires source FPS"))?;
        let frame = &video.frames()[0];
        let plan = self
            .processor
            .video(
                video.frames().len(),
                frame.height() as usize,
                frame.width() as usize,
                Some(fps),
                video.sampling(),
            )
            .map_err(Error::backend_source)?;
        let fps = (fps * 1_000_000.0).round_ties_even() / 1_000_000.0;
        let capacity = visual_ids
            .len()
            .checked_add(audio_positions)
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| Error::backend("Omni video prompt length overflow"))?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(capacity)
            .map_err(Error::backend_source)?;
        ids.push(self.tokens.vision_start_token_id);
        let mut visual = visual_ids;
        let mut audio_offset = 0;
        for index in 0..plan.groups.len() {
            let close = visual
                .iter()
                .position(|&id| id == self.tokens.vision_end_token_id)
                .ok_or_else(|| Error::backend("Omni video is missing a projected frame group"))?;
            let (group, tail) = visual.split_at(close + 1);
            let open = group
                .iter()
                .position(|&id| id == self.tokens.vision_start_token_id)
                .ok_or_else(|| Error::backend("Omni video group is missing its opening marker"))?;
            let positions = &group[open + 1..close];
            if positions.is_empty() || positions.iter().any(|&id| id != self.tokens.video_token_id)
            {
                return Err(Error::backend(
                    "Omni video group has invalid projected positions",
                ));
            }
            ids.extend_from_slice(group);
            visual = tail;
            let boundary = plan
                .groups
                .get(index + 1)
                .map_or(audio_positions, |next| {
                    let seconds = next.source_indices[0] as f64 / fps;
                    ((seconds / self.seconds_per_audio_position).round_ties_even() as usize)
                        .min(audio_positions)
                })
                .max(audio_offset);
            ids.extend(std::iter::repeat_n(
                self.audio_token,
                boundary - audio_offset,
            ));
            audio_offset = boundary;
        }
        if !visual.is_empty() {
            return Err(Error::backend(
                "Omni video has excess projected frame groups",
            ));
        }
        ids.push(self.tokens.vision_end_token_id);
        Ok(ids)
    }
}

/// Projected language-width rows in expanded prompt order within each modality.
pub struct OmniProjectedRows<'a, T> {
    /// Image projections.
    pub image: Option<&'a T>,
    /// Video projections.
    pub video: Option<&'a T>,
    /// Input audio encoder projections.
    pub audio: Option<&'a T>,
    /// Speech frame feedback embeddings.
    pub feedback: Option<&'a T>,
}

/// Output required from a shared Omni decoder invocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OmniReadout {
    /// Token vocabulary scores.
    Vocabulary,
    /// Normalized hidden state for speech prediction and vocabulary projection.
    NormalizedHidden,
}

/// Validated, sliceable input for joint vision and speech conditioning.
pub struct OmniPrompt<'a, T> {
    prompt: ProjectedPrompt<'a, T, 4>,
    readout: OmniReadout,
}

impl<'a, T: Tensor> OmniPrompt<'a, T> {
    /// Admits expanded token IDs and exact projected rows using this artifact's markers.
    pub fn new(
        artifact: &PreparedOmni,
        ids: &[i32],
        rows: OmniProjectedRows<'a, T>,
        readout: OmniReadout,
        context: &T::Context,
    ) -> Result<Self, Error> {
        Self::from_declarations(
            &artifact.speech,
            artifact.tokens,
            ids,
            rows,
            readout,
            context,
        )
    }

    pub(super) fn from_declarations(
        speech: &PreparedAudio,
        vision: MediaTokens,
        ids: &[i32],
        rows: OmniProjectedRows<'a, T>,
        readout: OmniReadout,
        context: &T::Context,
    ) -> Result<Self, Error> {
        let args = speech.language.args();
        if ids.iter().any(|&id| !(0..args.vocab_size).contains(&id)) {
            return Err(Error::backend(
                "Omni prompt contains an out-of-vocabulary token",
            ));
        }
        let audio = speech.tokens;
        let prompt = ProjectedPrompt::new(
            ids,
            [
                vision.image_token_id,
                vision.video_token_id,
                audio.input,
                audio.output,
            ],
            args.hidden_size,
            [rows.image, rows.video, rows.audio, rows.feedback],
            context,
        )?;
        Ok(Self { prompt, readout })
    }

    /// Slices decoder positions without renumbering projected media rows.
    pub fn slice(&self, range: std::ops::Range<i32>, context: &T::Context) -> Result<Self, Error> {
        Ok(Self {
            prompt: self.prompt.slice(range, context)?,
            readout: self.readout,
        })
    }

    /// Readout selected for this invocation and all of its slices.
    pub fn readout(&self) -> OmniReadout {
        self.readout
    }

    /// Native tensor roots retained through completion of this invocation.
    pub fn retained_tensors(&self) -> impl Iterator<Item = &T> {
        std::iter::once(self.tokens()).chain(self.prompt.projected_roots())
    }

    /// Describes the tokens, projected rows, and output required on every rank.
    pub fn collective_descriptor(&self, context: &T::Context) -> Result<[u64; 8], Error> {
        use sha2::{Digest, Sha256};

        let mut digest = Sha256::new();
        digest.update([match self.readout {
            OmniReadout::Vocabulary => 0,
            OmniReadout::NormalizedHidden => 1,
        }]);
        for dimension in self.tokens().shape() {
            digest.update(dimension.to_le_bytes());
        }
        for id in self.tokens().to_i32_vec(context)? {
            digest.update(id.to_le_bytes());
        }
        self.prompt.update_pipeline_digest(&mut digest, context)?;
        let mut descriptor = [0x4c464d334f4d4e49, 0, 0, 0, 0, 0, 0, 0];
        for (word, bytes) in descriptor[1..]
            .iter_mut()
            .zip(digest.finalize().chunks_exact(8))
        {
            *word = u64::from_le_bytes(bytes.try_into().expect("eight digest bytes"));
        }
        Ok(descriptor)
    }

    pub(super) fn tokens(&self) -> &T {
        self.prompt.tokens()
    }

    pub(super) fn replace(&self, text: &T, context: &T::Context) -> Result<T, Error> {
        self.prompt.replace(text, context)
    }
}
