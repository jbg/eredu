//! Backend-neutral multimodal preprocessing policy.
//!
//! Family configuration, defaults, framing, sampling, resize geometry, and
//! patch/audio feature policy live here. A concrete backend executes the
//! declared pixel or signal transforms and constructs its native tensors.

pub(crate) mod muse_media_sources;

use std::collections::{BTreeMap, HashMap};

use oi_kit_inference_core::VideoSampling;
use oi_kit_inference_gguf::{MetadataArray, MetadataValue};
use oi_kit_inference_media::image::{Rgb8Rescale, RgbResample, RgbTransformPlan};
use serde::Deserialize;

use crate::{configuration::SafetensorsArchitecturePlan, GgufArchitecture, ModelKind};

/// Conventional Hugging Face still-image processor configuration filename.
pub const PROCESSOR_CONFIG_FILENAME: &str = "preprocessor_config.json";
/// Conventional Hugging Face video processor configuration filename.
pub const VIDEO_PROCESSOR_CONFIG_FILENAME: &str = "video_preprocessor_config.json";
/// Muse-Glimmer's nested Hugging Face processor configuration filename.
pub const MUSE_PROCESSOR_CONFIG_FILENAME: &str = COMBINED_PROCESSOR_CONFIG_FILENAME;
pub(crate) const COMBINED_PROCESSOR_CONFIG_FILENAME: &str = "processor_config.json";

/// Invalid family processor configuration or input geometry.
#[derive(Debug, thiserror::Error)]
pub enum ProcessorPlanError {
    /// Processor JSON could not be decoded.
    #[error("invalid processor JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Family preprocessing policy could not be satisfied.
    #[error("{0}")]
    Invalid(String),
}

fn invalid(message: impl Into<String>) -> ProcessorPlanError {
    ProcessorPlanError::Invalid(message.into())
}

/// Token IDs placed immediately around one prepared media tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaFraming {
    /// Opening family protocol token.
    pub start_token_id: u32,
    /// Closing family protocol token.
    pub end_token_id: u32,
}

/// Facade-owned tokenizer identities required to finish one GGUF media plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufSpecialTokenKind {
    /// Qwen image/video placeholders and media framing tokens.
    Qwen,
    /// Inkling image/audio content framing tokens.
    Inkling,
}

/// Complete Qwen protocol identities resolved by the facade tokenizer policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenMediaTokenIds {
    /// Image tensor placeholder.
    pub image_token_id: u32,
    /// Video tensor placeholder.
    pub video_token_id: u32,
    /// Opening vision framing token.
    pub vision_start_token_id: u32,
    /// Closing vision framing token.
    pub vision_end_token_id: u32,
}

/// Typed token IDs resolved from strings only after tokenizer reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufSpecialTokenIds {
    /// Complete Qwen tokenizer protocol IDs.
    Qwen(QwenMediaTokenIds),
    /// Inkling tokenizer protocol IDs.
    Inkling {
        /// Opening image-content token.
        image_bos_token_id: u32,
        /// Opening audio-content token.
        audio_bos_token_id: u32,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct QwenProcessorSize {
    shortest_edge: u64,
    longest_edge: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct QwenVisualSource {
    #[serde(skip)]
    exact_byte_division: bool,
    size: QwenProcessorSize,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    #[serde(default = "default_true")]
    do_resize: bool,
    #[serde(default = "default_true")]
    do_rescale: bool,
    #[serde(default = "default_rescale_factor")]
    rescale_factor: f64,
    #[serde(default = "default_true")]
    do_normalize: bool,
    #[serde(default = "default_bicubic_resample")]
    resample: u8,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    #[serde(default = "default_qwen_video_fps")]
    fps: f64,
    #[serde(default = "default_qwen_min_frames")]
    min_frames: usize,
    #[serde(default = "default_qwen_max_frames")]
    max_frames: usize,
    #[serde(default = "default_true")]
    do_sample_frames: bool,
}

#[derive(Debug, Deserialize)]
struct QwenModelSource {
    vision_start_token_id: Option<u32>,
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    text_config: Option<QwenTextSource>,
}

#[derive(Debug, Deserialize)]
struct QwenTextSource {
    vision_start_token_id: Option<u32>,
    vision_end_token_id: Option<u32>,
}

const fn default_true() -> bool {
    true
}

fn default_rescale_factor() -> f64 {
    1.0 / 255.0
}

const fn default_bicubic_resample() -> u8 {
    3
}

fn default_qwen_video_fps() -> f64 {
    2.0
}

const fn default_qwen_min_frames() -> usize {
    4
}

const fn default_qwen_max_frames() -> usize {
    768
}

/// Qwen patch packing geometry consumed by a concrete backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenPatchPlan {
    /// Spatial patch side length.
    pub patch_size: usize,
    /// Frames folded into each patch row.
    pub temporal_patch_size: usize,
    /// Spatial merge side length used for patch ordering.
    pub merge_size: usize,
}

/// Complete Qwen still-image preprocessing plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenImagePlan {
    /// Family framing token IDs.
    pub framing: MediaFraming,
    /// RGB resize and normalization.
    pub transform: RgbTransformPlan,
    /// Patch packing geometry.
    pub patches: QwenPatchPlan,
}

/// One framed temporal group in a Qwen video plan.
#[derive(Debug, Clone, PartialEq)]
pub struct QwenVideoGroupPlan {
    /// Source frame indices, padded to the temporal patch size.
    pub source_indices: Vec<usize>,
    /// Family timestamp text to tokenize before the opening token.
    pub timestamp_text: String,
}

/// Complete Qwen video preprocessing plan.
#[derive(Debug, Clone, PartialEq)]
pub struct QwenVideoPlan {
    /// Family framing token IDs used for every temporal group.
    pub framing: MediaFraming,
    /// RGB resize and normalization shared by all selected frames.
    pub transform: RgbTransformPlan,
    /// Patch packing geometry.
    pub patches: QwenPatchPlan,
    /// Ordered framed temporal groups.
    pub groups: Vec<QwenVideoGroupPlan>,
}

/// Normalized Qwen image/video processor policy.
#[derive(Debug, Clone)]
pub struct QwenProcessorPlan {
    image: Option<QwenVisualSource>,
    video: Option<QwenVisualSource>,
    framing: Option<MediaFraming>,
    resize_policy: PatchResizePolicy,
}

#[derive(Debug, Clone, Copy)]
enum PatchResizePolicy {
    Qwen,
    Lfm3 { video_token_cap: Option<usize> },
}

impl QwenProcessorPlan {
    /// Token-only preparation when no visual processor artifact was supplied.
    pub fn tokens_only() -> Self {
        Self {
            image: None,
            video: None,
            framing: None,
            resize_policy: PatchResizePolicy::Qwen,
        }
    }

    /// Parses Hugging Face model and optional visual processor JSON.
    pub fn from_hf_json(
        model: &[u8],
        image: Option<&[u8]>,
        video: Option<&[u8]>,
    ) -> Result<Option<Self>, ProcessorPlanError> {
        if image.is_none() && video.is_none() {
            return Ok(None);
        }
        let model: QwenModelSource = serde_json::from_slice(model)?;
        let text = model.text_config.as_ref();
        let start_token_id = model
            .vision_start_token_id
            .or_else(|| text.and_then(|config| config.vision_start_token_id))
            .ok_or_else(|| {
                invalid("Qwen processor requires vision_start_token_id in config.json")
            })?;
        let end_token_id = model
            .vision_end_token_id
            .or_else(|| text.and_then(|config| config.vision_end_token_id))
            .ok_or_else(|| invalid("Qwen processor requires vision_end_token_id in config.json"))?;
        Self::from_visual_json(
            MediaFraming {
                start_token_id,
                end_token_id,
            },
            image,
            video,
        )
    }

    /// Retains visual processor JSON with already resolved model framing identities.
    pub fn from_visual_json(
        framing: MediaFraming,
        image: Option<&[u8]>,
        video: Option<&[u8]>,
    ) -> Result<Option<Self>, ProcessorPlanError> {
        let image = image.map(parse_qwen_visual).transpose()?;
        let video = video.map(parse_qwen_visual).transpose()?;
        Ok((image.is_some() || video.is_some()).then_some(Self {
            image,
            video,
            framing: Some(framing),
            resize_policy: PatchResizePolicy::Qwen,
        }))
    }

    /// Retains the LFM3-VL checkpoint's nested image and video processor policy.
    pub(crate) fn from_lfm3_vl(
        framing: MediaFraming,
        processor: &[u8],
    ) -> Result<Self, ProcessorPlanError> {
        #[derive(Deserialize)]
        struct Source {
            image_processor: QwenVisualSource,
            video_processor: VideoSource,
        }
        #[derive(Deserialize)]
        struct VideoSource {
            #[serde(flatten)]
            visual: QwenVisualSource,
            cap_pixels_per_frame: bool,
            max_video_tokens: usize,
        }
        let source: Source = serde_json::from_slice(processor)?;
        parse_qwen_visual_source(&source.image_processor)?;
        parse_qwen_visual_source(&source.video_processor.visual)?;
        let video_token_cap = source
            .video_processor
            .cap_pixels_per_frame
            .then_some(source.video_processor.max_video_tokens);
        if video_token_cap == Some(0) {
            return Err(invalid("LFM3 VL per-frame token cap must be positive"));
        }
        Ok(Self {
            image: Some(source.image_processor),
            video: Some(source.video_processor.visual),
            framing: Some(framing),
            resize_policy: PatchResizePolicy::Lfm3 { video_token_cap },
        })
    }

    /// Checks every retained processor against the tower's declared packing geometry.
    pub fn validate_patches(&self, expected: QwenPatchPlan) -> Result<(), ProcessorPlanError> {
        for source in self.image.iter().chain(self.video.iter()) {
            if source.patch_size != expected.patch_size
                || source.temporal_patch_size != expected.temporal_patch_size
                || source.merge_size != expected.merge_size
            {
                return Err(invalid(
                    "Qwen processor patch geometry differs from vision tower",
                ));
            }
        }
        Ok(())
    }

    /// Raw modalities for which this retained artifact contains preprocessing policy.
    pub fn raw_modalities(
        &self,
    ) -> impl Iterator<Item = oi_kit_inference_core::InputModality> + '_ {
        self.image
            .iter()
            .map(|_| oi_kit_inference_core::InputModality::Image)
            .chain(
                self.video
                    .iter()
                    .map(|_| oi_kit_inference_core::InputModality::Video),
            )
    }

    /// Derives Qwen preprocessing geometry from the admitted GGUF projector.
    pub(crate) fn from_gguf_metadata(
        projector: &BTreeMap<String, MetadataValue>,
    ) -> Result<Self, ProcessorPlanError> {
        let patch_size = required_btree_usize(projector, "clip.vision.patch_size")?;
        let merge_size =
            optional_btree_usize(projector, "clip.vision.spatial_merge_size")?.unwrap_or(2);
        let factor = patch_size
            .checked_mul(merge_size)
            .ok_or_else(|| invalid("Qwen GGUF resize factor overflow"))?;
        let pixels_per_token = factor
            .checked_mul(factor)
            .ok_or_else(|| invalid("Qwen GGUF pixel geometry overflow"))?;
        let min_pixels = optional_btree_usize(projector, "clip.vision.image_min_pixels")?
            .unwrap_or(
                8usize
                    .checked_mul(pixels_per_token)
                    .ok_or_else(|| invalid("Qwen GGUF minimum pixel geometry overflow"))?,
            );
        let max_pixels = optional_btree_usize(projector, "clip.vision.image_max_pixels")?
            .unwrap_or(
                4096usize
                    .checked_mul(pixels_per_token)
                    .ok_or_else(|| invalid("Qwen GGUF maximum pixel geometry overflow"))?,
            );
        let visual = QwenVisualSource {
            exact_byte_division: true,
            size: QwenProcessorSize {
                shortest_edge: min_pixels as u64,
                longest_edge: max_pixels as u64,
            },
            patch_size,
            temporal_patch_size: 2,
            merge_size,
            do_resize: true,
            do_rescale: true,
            rescale_factor: default_rescale_factor(),
            do_normalize: true,
            resample: default_bicubic_resample(),
            image_mean: required_btree_rgb(projector, "clip.vision.image_mean")?,
            image_std: required_btree_rgb(projector, "clip.vision.image_std")?,
            fps: default_qwen_video_fps(),
            min_frames: default_qwen_min_frames(),
            max_frames: default_qwen_max_frames(),
            do_sample_frames: true,
        };
        parse_qwen_visual_source(&visual)?;
        Ok(Self {
            image: Some(visual.clone()),
            video: Some(visual),
            framing: None,
            resize_policy: PatchResizePolicy::Qwen,
        })
    }

    pub(crate) fn bind_framing(&mut self, framing: MediaFraming) {
        self.framing = Some(framing);
    }

    /// Exact tokenizer framing retained by the admitted media policy.
    pub const fn framing(&self) -> Option<MediaFraming> {
        self.framing
    }

    const fn has_framing(&self) -> bool {
        self.framing.is_some()
    }

    /// Derives one still-image transform and patch plan.
    pub fn image(&self, height: usize, width: usize) -> Result<QwenImagePlan, ProcessorPlanError> {
        let source = self
            .image
            .as_ref()
            .ok_or_else(|| invalid("Qwen model directory has no image processor config"))?;
        let factor = source
            .patch_size
            .checked_mul(source.merge_size)
            .ok_or_else(|| invalid("Qwen image resize factor overflow"))?;
        let (height, width) = if source.do_resize {
            qwen_smart_resize(
                height,
                width,
                factor,
                source.size.shortest_edge as usize,
                source.size.longest_edge as usize,
                self.resize_policy,
            )?
        } else {
            (height, width)
        };
        Ok(QwenImagePlan {
            framing: self
                .framing
                .ok_or_else(|| invalid("Qwen GGUF media framing token IDs are unresolved"))?,
            transform: qwen_transform(source, height, width, self.resize_policy),
            patches: qwen_patches(source),
        })
    }

    /// Bounds temporary sampling indices before building a video plan.
    pub fn video_frame_capacity_bound(
        &self,
        total_frames: usize,
    ) -> Result<usize, ProcessorPlanError> {
        let source = self
            .video
            .as_ref()
            .ok_or_else(|| invalid("no video processor config"))?;
        total_frames
            .checked_add(source.temporal_patch_size)
            .ok_or_else(|| invalid("video planning extent overflow"))
    }

    /// Derives sampling, framing, RGB transform, and patch geometry for a video.
    pub fn video(
        &self,
        total_frames: usize,
        height: usize,
        width: usize,
        source_fps: Option<f64>,
        sampling: VideoSampling,
    ) -> Result<QwenVideoPlan, ProcessorPlanError> {
        let source = self
            .video
            .as_ref()
            .ok_or_else(|| invalid("Qwen model directory has no video processor config"))?;
        let source_fps = source_fps.unwrap_or(24.0);
        validate_fps(source_fps, "video source FPS")?;
        let sample_count = match sampling {
            VideoSampling::ProcessorDefault if source.do_sample_frames => sampled_frame_count(
                total_frames,
                source_fps,
                source.fps,
                source.min_frames,
                source.max_frames,
            )?,
            VideoSampling::ProcessorDefault | VideoSampling::All => total_frames,
            VideoSampling::Fps(target_fps) => sampled_frame_count(
                total_frames,
                source_fps,
                target_fps,
                source.min_frames,
                source.max_frames,
            )?,
            VideoSampling::FrameCount(count) => count.clamp(1, total_frames),
        };
        let mut indices = uniform_sample_indices(total_frames, sample_count)?;
        let factor = source
            .patch_size
            .checked_mul(source.merge_size)
            .ok_or_else(|| invalid("Qwen video resize factor overflow"))?;
        let (height, width) = if source.do_resize {
            let mut max_pixels = source.size.longest_edge as usize;
            if let PatchResizePolicy::Lfm3 {
                video_token_cap: Some(cap),
            } = self.resize_policy
            {
                let frame_cap = cap
                    .checked_mul(factor)
                    .and_then(|n| n.checked_mul(factor))
                    .ok_or_else(|| invalid("LFM3 VL per-frame pixel cap overflow"))?;
                let floor = (source.size.shortest_edge as f64 * 1.05) as usize;
                max_pixels = frame_cap
                    .min(max_pixels / indices.len())
                    .max(floor)
                    .checked_mul(indices.len())
                    .ok_or_else(|| invalid("LFM3 VL video pixel budget overflow"))?;
            }
            qwen_smart_resize_video(
                indices.len(),
                height,
                width,
                source.temporal_patch_size,
                factor,
                source.size.shortest_edge as usize,
                max_pixels,
                self.resize_policy,
            )?
        } else {
            (height, width)
        };
        let timestamp_fps = if matches!(self.resize_policy, PatchResizePolicy::Lfm3 { .. }) {
            let rounded = (source_fps * 1_000_000.0).round_ties_even() / 1_000_000.0;
            validate_fps(rounded, "LFM3 VL timestamp FPS")?;
            rounded
        } else {
            source_fps
        };
        pad_frame_indices(&mut indices, source.temporal_patch_size)?;
        let groups = indices
            .chunks_exact(source.temporal_patch_size)
            .map(|chunk| {
                let first = chunk[0] as f64 / timestamp_fps;
                let last = chunk[chunk.len() - 1] as f64 / timestamp_fps;
                QwenVideoGroupPlan {
                    source_indices: chunk.to_vec(),
                    timestamp_text: format!("<{:.1} seconds>", (first + last) / 2.0),
                }
            })
            .collect();
        Ok(QwenVideoPlan {
            framing: self
                .framing
                .ok_or_else(|| invalid("Qwen GGUF media framing token IDs are unresolved"))?,
            transform: qwen_transform(source, height, width, self.resize_policy),
            patches: qwen_patches(source),
            groups,
        })
    }
}

fn parse_qwen_visual(bytes: &[u8]) -> Result<QwenVisualSource, ProcessorPlanError> {
    let source: QwenVisualSource = serde_json::from_slice(bytes)?;
    parse_qwen_visual_source(&source)?;
    Ok(source)
}

fn parse_qwen_visual_source(source: &QwenVisualSource) -> Result<(), ProcessorPlanError> {
    if source.patch_size == 0 || source.temporal_patch_size == 0 || source.merge_size == 0 {
        return Err(invalid(
            "Qwen patch_size, temporal_patch_size, and merge_size must be positive",
        ));
    }
    if source.size.shortest_edge == 0
        || source.size.longest_edge == 0
        || source.size.shortest_edge > source.size.longest_edge
    {
        return Err(invalid(format!(
            "invalid Qwen image size constraints: {}..{} pixels",
            source.size.shortest_edge, source.size.longest_edge
        )));
    }
    if source.resample != default_bicubic_resample() {
        return Err(invalid(format!(
            "Qwen visual resample mode {} is unsupported; expected bicubic mode 3",
            source.resample
        )));
    }
    if !source.fps.is_finite()
        || source.fps <= 0.0
        || source.min_frames == 0
        || source.max_frames < source.min_frames
    {
        return Err(invalid(format!(
            "invalid Qwen video sampling defaults: fps {}, frames {}..{}",
            source.fps, source.min_frames, source.max_frames
        )));
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum ArtifactFamilyPlan {
    Safetensors(SafetensorsArchitecturePlan),
    Gguf(crate::configuration::GgufArchitecturePlan),
}

#[derive(Debug, Clone)]
enum NormalizedProcessorPlan {
    NemotronLabsDiffusion(crate::nemotron_labs_diffusion::processing::ImageProcessor),
    Gemma4(Gemma4ProcessorPlan),
    Inkling(InklingProcessorPlan),
    Inkling2(crate::inkling2_loop::Inkling2ProcessorPlan),
    Muse(MuseProcessorPlan),
    Qwen(QwenProcessorPlan),
}

/// Authoritative normalized family and processor state retained by inspection.
///
/// Every artifact admitted by the architecture registry contains a concrete
/// typed family plan before processor enrichment or materialization.
#[derive(Debug, Clone)]
pub struct ArtifactArchitecturePlan {
    validation: std::sync::Arc<crate::inspection_validation::InspectionValidation>,
    family: ArtifactFamilyPlan,
    media_projector: Option<crate::gguf_companion::GgufMediaProjectorPlan>,
    processor: Option<NormalizedProcessorPlan>,
    gguf_special_token_ids: Option<GgufSpecialTokenIds>,
    prediction_extension: Option<crate::configuration::PredictionExtensionPlan>,
    draft_adapter:
        Option<std::sync::Arc<crate::nemotron_labs_diffusion::adapter::AdmittedDraftAdapter>>,
    media_companions: Vec<std::sync::Arc<crate::muse::media_companion::Bf16MediaCompanion>>,
}

impl ArtifactArchitecturePlan {
    pub(crate) fn prediction_source(
        extension: &crate::configuration::PredictionExtensionPlan,
    ) -> Self {
        Self::from_safetensors_architecture(extension.complete_architecture().clone())
    }

    pub(crate) fn kimi_declaration(
        &self,
        args: &crate::kimi_linear::ModelArgs,
    ) -> Result<std::sync::Arc<crate::kimi_linear::Declaration>, String> {
        let retained = match (self.safetensors_architecture(), self.gguf_plan()) {
            (Some(p), None) => p.kimi.as_ref(),
            (None, Some(p)) => p.kimi.as_ref(),
            _ => None,
        }
        .ok_or("architecture has no admitted Kimi declaration")?;
        if retained.args() == args {
            return Ok(std::sync::Arc::clone(retained));
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn lfm2_declaration(
        &self,
        args: &crate::lfm2::ModelArgs,
    ) -> Result<std::sync::Arc<crate::lfm2::Declaration>, String> {
        let retained = match (self.safetensors_architecture(), self.gguf_plan()) {
            (Some(plan), None) => plan.lfm2.as_ref(),
            (None, Some(plan)) => plan.lfm2.as_ref(),
            _ => None,
        }
        .ok_or("architecture has no admitted LFM2 declaration")?;
        if retained.args() == args {
            return Ok(std::sync::Arc::clone(retained));
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }
    pub(crate) fn lfm3_declaration(
        &self,
        args: &crate::lfm3::ModelArgs,
    ) -> Result<std::sync::Arc<crate::lfm3::Declaration>, String> {
        let retained = match (self.safetensors_architecture(), self.gguf_plan()) {
            (Some(plan), None) => plan.lfm3.as_ref(),
            (None, Some(plan)) => plan.lfm3.as_ref(),
            _ => None,
        }
        .ok_or("architecture has no admitted LFM3 declaration")?;
        if retained.args() == args {
            return Ok(std::sync::Arc::clone(retained));
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    /// Retains immutable family scopes without artifact payloads or backend resources.
    /// Exact ordinary dense scopes retained by source admission.
    pub(crate) fn dense_declaration(
        &self,
    ) -> Option<&std::sync::Arc<crate::decoder::DecoderDeclaration>> {
        self.safetensors_architecture()
            .and_then(|plan| plan.dense.as_ref())
            .or_else(|| self.gguf_plan().and_then(|plan| plan.dense.as_ref()))
    }

    pub(crate) fn k2_declaration(
        &self,
        args: &crate::k2_horizon::ModelArgs,
    ) -> Result<std::sync::Arc<crate::k2_horizon::Declaration>, String> {
        let retained = self
            .safetensors_architecture()
            .and_then(|p| p.k2.as_ref())
            .or_else(|| self.gguf_plan().and_then(|p| p.k2.as_ref()))
            .ok_or("architecture has no admitted K2 declaration")?;
        if crate::decoder::Config::architecture_fingerprint(retained.args())
            == crate::decoder::Config::architecture_fingerprint(args)
        {
            return Ok(retained.clone());
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn vl_declaration(
        &self,
        args: &crate::qwen::vl::ModelArgs,
    ) -> Result<std::sync::Arc<crate::qwen::vl::Declaration>, String> {
        let retained =
            if let Some(source) = self.safetensors_architecture().and_then(|p| p.vl.as_ref()) {
                source.clone()
            } else {
                let projector = self
                    .gguf_media_projector()
                    .ok_or("architecture has no admitted VL text scopes")?;
                let crate::gguf_companion::GgufMediaProjectorConfig::Qwen3Vl(source) =
                    projector.model()
                else {
                    return Err("VL protocol identities are not bound".into());
                };
                std::sync::Arc::new(
                    crate::qwen::vl::Declaration::from_components(
                        source.clone(),
                        projector
                            .qwen_text_declaration()
                            .ok_or("missing VL text declaration")?
                            .clone(),
                        projector
                            .qwen_vision_declaration()
                            .ok_or("missing VL vision declaration")?
                            .clone(),
                    )
                    .map_err(|e| e.to_string())?,
                )
            };
        if crate::qwen::vl::prompt_cache_architecture_fingerprint(retained.args())
            == crate::qwen::vl::prompt_cache_architecture_fingerprint(args)
        {
            return Ok(retained);
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn qwen_declaration(
        &self,
        args: &crate::qwen::ModelArgs,
    ) -> Result<std::sync::Arc<crate::qwen::Declaration>, String> {
        let retained = self
            .safetensors_architecture()
            .and_then(|p| p.qwen.as_ref())
            .or_else(|| self.gguf_plan().and_then(|p| p.qwen.as_ref()))
            .ok_or("architecture has no admitted Qwen declaration")?;
        if crate::decoder::Config::architecture_fingerprint(retained.args())
            == crate::decoder::Config::architecture_fingerprint(args)
        {
            return Ok(retained.clone());
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn gpt_oss_declaration(
        &self,
        args: &crate::gpt_oss::ModelArgs,
    ) -> Result<std::sync::Arc<crate::gpt_oss::Declaration>, String> {
        let retained = self
            .safetensors_architecture()
            .and_then(|p| p.gpt_oss.as_ref())
            .or_else(|| self.gguf_plan().and_then(|p| p.gpt_oss.as_ref()))
            .ok_or("architecture has no admitted GPT-OSS declaration")?;
        if crate::decoder::Config::architecture_fingerprint(retained.args())
            == crate::decoder::Config::architecture_fingerprint(args)
        {
            return Ok(std::sync::Arc::clone(retained));
        }
        retained
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn nemotron_declaration(
        &self,
        args: &crate::nemotron_h::ModelArgs,
    ) -> Result<std::sync::Arc<crate::nemotron_h::Declaration>, String> {
        let retained = match (self.safetensors_architecture(), self.gguf_plan()) {
            (Some(p), None) => p.nemotron.as_ref(),
            (None, Some(p)) => p.nemotron.as_ref(),
            _ => None,
        }
        .ok_or("architecture has no admitted Nemotron declaration")?;
        if retained.args() == args {
            return Ok(std::sync::Arc::clone(retained));
        }
        let target;
        let source =
            if retained.args().num_nextn_predict_layers > 0 && args.num_nextn_predict_layers == 0 {
                target = retained.prediction_target().map_err(|e| e.to_string())?;
                &target
            } else {
                retained.as_ref()
            };
        source
            .with_formats(args.clone())
            .map(std::sync::Arc::new)
            .map_err(|error| error.to_string())
    }

    pub(crate) fn draft_adapter(
        &self,
    ) -> Option<&crate::nemotron_labs_diffusion::adapter::AdmittedDraftAdapter> {
        self.draft_adapter.as_deref()
    }

    pub(crate) fn with_draft_adapter(
        mut self,
        source: &oi_kit_inference_core::DraftAdapterSource,
    ) -> Result<Self, String> {
        use crate::configuration::{GgufModelConfig, SafetensorsModelConfig};
        let config = match &self.family {
            ArtifactFamilyPlan::Safetensors(plan) => match plan.model() {
                SafetensorsModelConfig::NemotronLabsDiffusion(config) => config,
                _ => return Err("draft adapter requires shared-backbone low-rank support".into()),
            },
            ArtifactFamilyPlan::Gguf(plan) => match plan.model() {
                GgufModelConfig::NemotronLabsDiffusion(plan) => plan.text_config(),
                _ => return Err("draft adapter requires shared-backbone low-rank support".into()),
            },
        };
        let adapter =
            crate::nemotron_labs_diffusion::adapter::AdmittedDraftAdapter::admit(config, source)?;
        self.family = match self.family {
            ArtifactFamilyPlan::Safetensors(plan) => ArtifactFamilyPlan::Safetensors(
                plan.with_draft_adapter(std::sync::Arc::clone(&adapter.declaration))?,
            ),
            ArtifactFamilyPlan::Gguf(plan) => ArtifactFamilyPlan::Gguf(
                plan.with_draft_adapter(std::sync::Arc::clone(&adapter.declaration))?,
            ),
        };
        if let Some(projector) = &mut self.media_projector {
            projector.attach_draft_adapter(std::sync::Arc::clone(&adapter.declaration))?;
        }
        self.draft_adapter = Some(std::sync::Arc::new(adapter));
        self.validation = Default::default();
        Ok(self)
    }

    pub(crate) fn for_recurrent_output_shard(
        &self,
        checkpoint: &oi_kit_inference_gguf::Checkpoint,
        rank: Option<oi_kit_inference_core::ParallelRankTopology>,
    ) -> Result<Option<Self>, String> {
        let Some(primary) = self.gguf_plan() else {
            return Ok(None);
        };
        let Some(primary) = primary.for_recurrent_output_shard(checkpoint, rank)? else {
            return Ok(None);
        };
        let mut plan = self.clone();
        if let Some(projector) = &mut plan.media_projector {
            projector.set_primary_tensor_mapping(primary.tensor_mapping().to_vec());
        }
        plan.family = ArtifactFamilyPlan::Gguf(primary);
        plan.validation = Default::default();
        Ok(Some(plan))
    }

    pub(crate) fn select_expert_representation(
        &mut self,
        support: Option<&dyn oi_kit_inference_runtime::ReplicatedTextMechanismSupport>,
    ) {
        if let ArtifactFamilyPlan::Safetensors(plan) = &mut self.family {
            if plan.select_expert_representation(support) {
                self.validation = Default::default();
            }
        }
    }

    pub(crate) fn validation(
        &self,
        token: oi_kit_inference_core::artifact::ArtifactAdmissionToken,
    ) -> std::sync::Arc<crate::inspection_validation::AdmittedValidation> {
        self.validation.for_admission(token)
    }

    // Requirements retain their immutable source snapshot, but must not retain
    // the cache that owns those same requirements (an Arc ownership cycle).
    pub(crate) fn without_validation(mut self) -> Self {
        self.validation = self.validation.declarations_only();
        self
    }

    /// Retains the typed SafeTensors architecture and checkpoint plan from resolution.
    pub(crate) fn from_safetensors_architecture(architecture: SafetensorsArchitecturePlan) -> Self {
        Self {
            validation: Default::default(),
            family: ArtifactFamilyPlan::Safetensors(architecture),
            media_projector: None,
            processor: None,
            gguf_special_token_ids: None,
            prediction_extension: None,
            draft_adapter: None,
            media_companions: Vec::new(),
        }
    }

    /// Retains the exact GGUF architecture from resolution.
    pub(crate) fn from_gguf_architecture(
        architecture: crate::configuration::GgufArchitecturePlan,
    ) -> Self {
        Self {
            validation: Default::default(),
            family: ArtifactFamilyPlan::Gguf(architecture),
            media_projector: None,
            processor: None,
            gguf_special_token_ids: None,
            prediction_extension: None,
            draft_adapter: None,
            media_companions: Vec::new(),
        }
    }

    pub(crate) fn lfm3_vl_declaration(
        &self,
    ) -> Option<&crate::lfm3::vision::VisionLanguageDeclaration> {
        use crate::{
            configuration::SafetensorsModelConfig, gguf_companion::GgufMediaProjectorConfig,
        };
        if let Some(SafetensorsModelConfig::Lfm3Vl(declaration)) =
            self.safetensors_architecture().map(|plan| plan.model())
        {
            return Some(declaration);
        }
        match self.gguf_media_projector().map(|plan| plan.model()) {
            Some(GgufMediaProjectorConfig::Lfm3Vl { declaration, .. }) => Some(declaration),
            _ => None,
        }
    }

    pub(crate) fn lfm3_vl_execution_identity(&self) -> Option<String> {
        let identity = self.lfm3_vl_declaration()?.architecture_fingerprint();
        Some(if self.gguf_plan().is_some() {
            format!("{identity}:gguf")
        } else {
            identity.to_owned()
        })
    }

    pub(crate) fn with_lfm3_vl_gguf_processor(mut self, processor: QwenProcessorPlan) -> Self {
        self.processor = Some(NormalizedProcessorPlan::Qwen(processor));
        self
    }

    pub(crate) fn with_gguf_media_projector(
        mut self,
        media_projector: Option<crate::gguf_companion::GgufMediaProjectorPlan>,
    ) -> Self {
        self.validation = Default::default();
        self.media_projector = media_projector;
        self
    }

    /// Separates an admitted embedded-prediction artifact from its ordinary target plan.
    pub fn prediction_target_projection(
        &self,
    ) -> Result<
        Option<(Self, crate::configuration::PredictionExtensionPlan)>,
        oi_kit_inference_core::artifact::ArtifactError,
    > {
        self.prediction_target_projection_ref()
            .map(|projection| projection.cloned())
    }

    pub(crate) fn prediction_target_projection_ref(
        &self,
    ) -> Result<
        Option<&(Self, crate::configuration::PredictionExtensionPlan)>,
        oi_kit_inference_core::artifact::ArtifactError,
    > {
        self.validation
            .projection
            .get_or_init(|| {
                self.derive_prediction_target_projection()
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map(Option::as_ref)
            .map_err(|error| {
                oi_kit_inference_core::artifact::ArtifactError::InvalidArchitecturePlan(
                    error.clone(),
                )
            })
    }

    fn derive_prediction_target_projection(
        &self,
    ) -> Result<
        Option<(Self, crate::configuration::PredictionExtensionPlan)>,
        oi_kit_inference_core::artifact::ArtifactError,
    > {
        let ArtifactFamilyPlan::Safetensors(family) = &self.family else {
            return Ok(None);
        };
        let Some((family, extension)) = family.prediction_target_projection()? else {
            return Ok(None);
        };
        Ok(Some((
            Self {
                validation: Default::default(),
                family: ArtifactFamilyPlan::Safetensors(family),
                media_projector: self.media_projector.clone(),
                processor: self.processor.clone(),
                gguf_special_token_ids: self.gguf_special_token_ids,
                prediction_extension: Some(extension.clone()),
                draft_adapter: self.draft_adapter.clone(),
                media_companions: self.media_companions.clone(),
            },
            extension,
        )))
    }

    /// Typed additive prediction extension retained by a target projection.
    pub const fn prediction_extension(
        &self,
    ) -> Option<&crate::configuration::PredictionExtensionPlan> {
        self.prediction_extension.as_ref()
    }

    /// Removes the additive extension after it has been selected and split
    /// into its own exact materialization contract.
    pub fn without_prediction_extension(mut self) -> Self {
        self.validation = Default::default();
        self.prediction_extension = None;
        self
    }

    /// Finalizes catalog-dependent SafeTensors admission before processor enrichment.
    pub(crate) fn admit_safetensors_catalog(
        mut self,
        tensors: &oi_kit_inference_core::checkpoint::TensorCatalog,
        source: &serde_json::Value,
        quantization_manifest: Option<&[u8]>,
    ) -> Result<Self, oi_kit_inference_core::artifact::ArtifactError> {
        self.validation = Default::default();
        match &mut self.family {
            ArtifactFamilyPlan::Safetensors(plan) => {
                plan.resolve_muse_catalog(tensors, source)?;
                plan.resolve_packed_expert_catalog(quantization_manifest)?;
                plan.admit_catalog(tensors)?;
            }
            ArtifactFamilyPlan::Gguf(_) => {
                return Err(
                    oi_kit_inference_core::artifact::ArtifactError::InvalidArchitecturePlan(
                        "SafeTensors catalog admission requires a SafeTensors architecture plan"
                            .into(),
                    ),
                );
            }
        }
        Ok(self)
    }

    /// Normalizes one SafeTensors family and its processor sidecars.
    pub(crate) fn with_safetensors_processors(
        mut self,
        model: &[u8],
        image: Option<&[u8]>,
        video: Option<&[u8]>,
        combined: Option<&[u8]>,
    ) -> Result<Self, ProcessorPlanError> {
        let architecture = self.safetensors_architecture().ok_or_else(|| {
            invalid("SafeTensors processor planning requires a validated architecture plan")
        })?;
        let kind = architecture.model_kind();
        let processor = match kind {
            ModelKind::Lfm3Vl => {
                let crate::configuration::SafetensorsModelConfig::Lfm3Vl(declaration) =
                    architecture.model()
                else {
                    return Err(invalid(
                        "LFM3 VL processor requires its admitted declaration",
                    ));
                };
                let bytes =
                    combined.ok_or_else(|| invalid("LFM3 VL requires processor_config.json"))?;
                Some(NormalizedProcessorPlan::Qwen(declaration.processor(bytes)?))
            }
            ModelKind::NemotronLabsDiffusion => {
                let crate::configuration::SafetensorsModelConfig::NemotronLabsDiffusion(config) =
                    architecture.model()
                else {
                    return Err(invalid(
                        "masked model processor requires its admitted configuration",
                    ));
                };
                config
                    .vision
                    .as_ref()
                    .map(|vision| {
                        crate::nemotron_labs_diffusion::processing::ImageProcessor::new(
                            config,
                            1400.min(vision.image_size as u32),
                        )
                        .map(NormalizedProcessorPlan::NemotronLabsDiffusion)
                        .map_err(|error| invalid(error.to_string()))
                    })
                    .transpose()?
            }

            ModelKind::DiffusionGemma | ModelKind::Gemma4 => {
                Gemma4ProcessorPlan::from_hf_json(model, image, video)?
                    .map(NormalizedProcessorPlan::Gemma4)
            }
            ModelKind::Inkling2Loop => {
                let crate::configuration::SafetensorsModelConfig::Inkling2Loop(config) =
                    architecture.model()
                else {
                    return Err(invalid("missing Inkling 2 media geometry"));
                };
                combined
                    .map(|bytes| {
                        crate::inkling2_loop::Inkling2ProcessorPlan::safetensors(config, bytes)
                            .map(NormalizedProcessorPlan::Inkling2)
                            .map_err(invalid)
                    })
                    .transpose()?
            }
            ModelKind::Inkling => {
                InklingProcessorPlan::from_hf_json(model)?.map(NormalizedProcessorPlan::Inkling)
            }
            ModelKind::MuseGlimmer | ModelKind::MuseSpark => combined
                .map(MuseProcessorPlan::from_hf_json)
                .transpose()?
                .map(NormalizedProcessorPlan::Muse),
            ModelKind::Qwen3Vl
            | ModelKind::Qwen3VlMoe
            | ModelKind::Qwen35
            | ModelKind::Qwen4Exp => QwenProcessorPlan::from_hf_json(model, image, video)?
                .map(NormalizedProcessorPlan::Qwen),
            _ => None,
        };
        if let (
            Some(NormalizedProcessorPlan::Muse(processor)),
            crate::configuration::SafetensorsModelConfig::Muse(config),
        ) = (&processor, architecture.model())
        {
            processor.validate_components(config)?;
        }
        self.validation = Default::default();
        self.processor = processor;
        Ok(self)
    }

    /// Normalizes one GGUF architecture and its admitted media projector.
    pub(crate) fn with_gguf_processors(
        mut self,
        model: &BTreeMap<String, MetadataValue>,
        projector: Option<&BTreeMap<String, MetadataValue>>,
    ) -> Result<Self, ProcessorPlanError> {
        let architecture = self
            .gguf_architecture()
            .ok_or_else(|| invalid("GGUF processor planning requires a resolved architecture"))?;
        let as_hash_map = |metadata: &BTreeMap<String, MetadataValue>| {
            metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<HashMap<_, _>>()
        };
        let processor = match architecture {
            GgufArchitecture::NemotronLabsDiffusion => self
                .media_projector
                .as_ref()
                .map(|projector| {
                    let crate::gguf_companion::GgufMediaProjectorConfig::NemotronLabsDiffusion {
                        config,
                        ..
                    } = projector.model()
                    else {
                        return Err(invalid(
                            "masked image processor requires its admitted companion",
                        ));
                    };
                    crate::nemotron_labs_diffusion::processing::ImageProcessor::new(config, 1400)
                        .map(NormalizedProcessorPlan::NemotronLabsDiffusion)
                        .map_err(|error| invalid(error.to_string()))
                })
                .transpose()?,

            GgufArchitecture::Gemma4 => projector
                .map(|projector| {
                    Gemma4ProcessorPlan::from_gguf_metadata(
                        &as_hash_map(model),
                        &as_hash_map(projector),
                    )
                })
                .transpose()?
                .map(NormalizedProcessorPlan::Gemma4),
            GgufArchitecture::Inkling2Loop => projector
                .map(|metadata| {
                    crate::inkling2_loop::Inkling2ProcessorPlan::gguf(metadata)
                        .map(NormalizedProcessorPlan::Inkling2)
                        .map_err(invalid)
                })
                .transpose()?,
            GgufArchitecture::Inkling if projector.is_some() => Some(
                NormalizedProcessorPlan::Inkling(InklingProcessorPlan::from_gguf_metadata()?),
            ),
            GgufArchitecture::MuseGlimmer | GgufArchitecture::MuseSpark => projector
                .map(|projector| MuseProcessorPlan::from_gguf_metadata(&as_hash_map(projector)))
                .transpose()?
                .map(NormalizedProcessorPlan::Muse),
            GgufArchitecture::Qwen3Vl
            | GgufArchitecture::Qwen3VlMoe
            | GgufArchitecture::Qwen35
            | GgufArchitecture::Qwen35Moe
            | GgufArchitecture::Qwen4Exp => projector
                .map(QwenProcessorPlan::from_gguf_metadata)
                .transpose()?
                .map(NormalizedProcessorPlan::Qwen),
            _ => None,
        };
        self.validation = Default::default();
        self.processor = processor;
        Ok(self)
    }

    /// Returns the normalized model family retained during inspection.
    pub const fn model_kind(&self) -> ModelKind {
        match &self.family {
            ArtifactFamilyPlan::Safetensors(plan) => plan.model_kind(),
            ArtifactFamilyPlan::Gguf(plan) => plan.model_kind(),
        }
    }

    /// Returns the exact normalized target facts needed to admit an external assistant.
    ///
    /// This is derived from the retained architecture plan before backend resources
    /// or target payloads exist. Architectures without an external-assistant
    /// contract return `None` and fail cold drafting selection.
    pub fn external_assistant_target_profile(
        &self,
    ) -> Option<crate::external_assistant::ExternalAssistantTargetProfile> {
        use crate::configuration::{GgufModelConfig, SafetensorsModelConfig};

        match &self.family {
            ArtifactFamilyPlan::Safetensors(plan) => match plan.model() {
                SafetensorsModelConfig::Gemma4(config) => Some(
                    crate::external_assistant::ExternalAssistantTargetProfile::Gemma4(
                        config.clone(),
                    ),
                ),
                SafetensorsModelConfig::Muse(config) => Some(
                    crate::external_assistant::ExternalAssistantTargetProfile::Muse(config.clone()),
                ),
                SafetensorsModelConfig::Inkling2Loop(config) => {
                    crate::inkling2_loop::DsparkTargetProfile::publisher(config)
                        .map(crate::external_assistant::ExternalAssistantTargetProfile::Inkling2)
                }
                _ => None,
            },
            ArtifactFamilyPlan::Gguf(plan) => match plan.model() {
                GgufModelConfig::Gemma4(config) => Some(
                    crate::external_assistant::ExternalAssistantTargetProfile::Gemma4(
                        config.clone(),
                    ),
                ),
                GgufModelConfig::Muse(config) => Some(
                    crate::external_assistant::ExternalAssistantTargetProfile::Muse(config.clone()),
                ),
                GgufModelConfig::Inkling2Loop(config) => Some(
                    crate::external_assistant::ExternalAssistantTargetProfile::Inkling2(
                        crate::inkling2_loop::DsparkTargetProfile::converted(config.text()),
                    ),
                ),
                _ => None,
            },
        }
    }

    /// Exact grouped mechanisms required by this architecture under `topology`.
    pub fn grouped_operation_requirements(
        &self,
        topology: Option<oi_kit_inference_core::ParallelTopology>,
    ) -> Vec<oi_kit_inference_runtime::GroupedOperationRequirement> {
        let routed = match &self.family {
            ArtifactFamilyPlan::Safetensors(plan) => plan.model().uses_grouped_routed_experts(),
            ArtifactFamilyPlan::Gguf(plan) => plan.model().uses_grouped_routed_experts(),
        };
        if !routed {
            return Vec::new();
        }
        let mut required =
            vec![oi_kit_inference_runtime::GroupedOperationRequirement::GatedProduct];
        if topology.is_some_and(|topology| topology.tensor() > 1) {
            required.push(
                oi_kit_inference_runtime::GroupedOperationRequirement::GatedProductTensorParallelPartial,
            );
        }
        required
    }

    /// Returns the exact normalized GGUF architecture, when applicable.
    pub const fn gguf_architecture(&self) -> Option<GgufArchitecture> {
        match &self.family {
            ArtifactFamilyPlan::Gguf(plan) => Some(plan.architecture()),
            ArtifactFamilyPlan::Safetensors(_) => None,
        }
    }

    /// Returns the validated SafeTensors architecture and checkpoint plan.
    pub const fn safetensors_architecture(&self) -> Option<&SafetensorsArchitecturePlan> {
        match &self.family {
            ArtifactFamilyPlan::Safetensors(plan) => Some(plan),
            ArtifactFamilyPlan::Gguf(_) => None,
        }
    }

    /// Returns the validated GGUF architecture geometry and checkpoint plan.
    pub const fn gguf_plan(&self) -> Option<&crate::configuration::GgufArchitecturePlan> {
        match &self.family {
            ArtifactFamilyPlan::Gguf(plan) => Some(plan),
            ArtifactFamilyPlan::Safetensors(_) => None,
        }
    }

    /// Returns the typed, structurally validated GGUF media-projector plan.
    pub const fn gguf_media_projector(
        &self,
    ) -> Option<&crate::gguf_companion::GgufMediaProjectorPlan> {
        self.media_projector.as_ref()
    }

    pub(crate) fn qwen_patch_processor(&self) -> Option<&QwenProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Qwen(processor)) => Some(processor),
            _ => None,
        }
    }

    /// Whether authoritative artifact inspection admitted a media processor.
    pub const fn has_processor(&self) -> bool {
        self.processor.is_some()
    }

    /// Tokenizer protocol required to make an admitted GGUF media plan executable.
    pub const fn required_gguf_special_tokens(&self) -> Option<GgufSpecialTokenKind> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Qwen(plan)) if !plan.has_framing() => {
                Some(GgufSpecialTokenKind::Qwen)
            }
            Some(NormalizedProcessorPlan::Inkling(plan)) if !plan.has_token_ids() => {
                Some(GgufSpecialTokenKind::Inkling)
            }
            _ => None,
        }
    }

    pub(crate) const fn gguf_special_token_ids(&self) -> Option<GgufSpecialTokenIds> {
        self.gguf_special_token_ids
    }

    /// Binds facade-resolved GGUF tokenizer IDs after structural admission.
    pub fn bind_gguf_special_token_ids(
        &mut self,
        ids: GgufSpecialTokenIds,
    ) -> Result<(), ProcessorPlanError> {
        match ids {
            GgufSpecialTokenIds::Qwen(tokens) => {
                if !matches!(&self.processor, Some(NormalizedProcessorPlan::Qwen(_))) {
                    return Err(invalid("Qwen GGUF special tokens require a processor plan"));
                }
                let projector = self.media_projector.as_mut().ok_or_else(|| {
                    invalid("Qwen GGUF special tokens require an admitted media projector")
                })?;
                projector.bind_qwen_media_tokens(tokens).map_err(invalid)?;
                let Some(NormalizedProcessorPlan::Qwen(plan)) = self.processor.as_mut() else {
                    unreachable!("Qwen processor presence checked before projector mutation")
                };
                plan.bind_framing(MediaFraming {
                    start_token_id: tokens.vision_start_token_id,
                    end_token_id: tokens.vision_end_token_id,
                });
            }
            GgufSpecialTokenIds::Inkling {
                image_bos_token_id,
                audio_bos_token_id,
            } => {
                let Some(NormalizedProcessorPlan::Inkling(plan)) = self.processor.as_mut() else {
                    return Err(invalid(
                        "Inkling GGUF special tokens require a processor plan",
                    ));
                };
                plan.bind_token_ids(image_bos_token_id, audio_bos_token_id);
            }
        }
        self.gguf_special_token_ids = Some(ids);
        self.validation = Default::default();
        Ok(())
    }

    /// Returns the admitted Pixtral pixel, patch and marker policy.
    pub const fn nemotron_labs_diffusion(
        &self,
    ) -> Option<&crate::nemotron_labs_diffusion::processing::ImageProcessor> {
        match &self.processor {
            Some(NormalizedProcessorPlan::NemotronLabsDiffusion(plan)) => Some(plan),
            _ => None,
        }
    }

    /// Returns the retained Gemma 4 processor plan, when admitted.
    pub const fn gemma4(&self) -> Option<&Gemma4ProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Gemma4(plan)) => Some(plan),
            _ => None,
        }
    }

    pub(crate) const fn inkling2(&self) -> Option<&crate::inkling2_loop::Inkling2ProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Inkling2(plan)) => Some(plan),
            _ => None,
        }
    }

    /// Returns the retained Inkling processor plan, when admitted.
    pub const fn inkling(&self) -> Option<&InklingProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Inkling(plan)) if plan.has_token_ids() => Some(plan),
            _ => None,
        }
    }

    /// Returns the retained Muse-Glimmer processor plan, when admitted.
    pub const fn muse(&self) -> Option<&MuseProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Muse(plan)) => Some(plan),
            _ => None,
        }
    }

    /// Returns the retained Qwen processor plan, when admitted.
    pub const fn qwen(&self) -> Option<&QwenProcessorPlan> {
        match &self.processor {
            Some(NormalizedProcessorPlan::Qwen(plan)) if plan.has_framing() => Some(plan),
            _ => None,
        }
    }
}

fn qwen_patches(source: &QwenVisualSource) -> QwenPatchPlan {
    QwenPatchPlan {
        patch_size: source.patch_size,
        temporal_patch_size: source.temporal_patch_size,
        merge_size: source.merge_size,
    }
}

fn qwen_transform(
    source: &QwenVisualSource,
    height: usize,
    width: usize,
    policy: PatchResizePolicy,
) -> RgbTransformPlan {
    let mut transform = RgbTransformPlan {
        height,
        width,
        resample: match policy {
            PatchResizePolicy::Qwen => RgbResample::Bicubic,
            PatchResizePolicy::Lfm3 { .. } => RgbResample::AntialiasedBicubic,
        },
        rescale: match (source.do_rescale, source.exact_byte_division) {
            (true, true) => Rgb8Rescale::Divide(255.0),
            (true, false) => Rgb8Rescale::Multiply(source.rescale_factor as f32),
            (false, _) => Rgb8Rescale::Multiply(1.0),
        },
        mean: if source.do_normalize {
            source.image_mean
        } else {
            [0.0; 3]
        },
        std: if source.do_normalize {
            source.image_std
        } else {
            [1.0; 3]
        },
    };
    if matches!(policy, PatchResizePolicy::Lfm3 { .. }) && source.do_rescale && source.do_normalize
    {
        // The released processor normalizes in byte units when both steps apply.
        let input_scale = source.rescale_factor.recip() as f32;
        transform.mean = transform.mean.map(|value| value * input_scale);
        transform.std = transform.std.map(|value| value * input_scale);
        transform.rescale = Rgb8Rescale::Multiply(1.0);
    }
    transform
}

fn qwen_smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
    policy: PatchResizePolicy,
) -> Result<(usize, usize), ProcessorPlanError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(invalid(format!(
            "smart resize requires positive dimensions and factor, got {width}x{height}, factor {factor}"
        )));
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > 200.0 {
        return Err(invalid(format!(
            "absolute image aspect ratio must be at most 200, got {ratio}"
        )));
    }
    let round_to_factor =
        |value: usize| ((value as f64 / factor as f64).round_ties_even() as usize) * factor;
    let (mut resized_height, mut resized_width) = (round_to_factor(height), round_to_factor(width));
    if matches!(policy, PatchResizePolicy::Qwen) {
        resized_height = resized_height.max(factor);
        resized_width = resized_width.max(factor);
    }
    let area = resized_height.saturating_mul(resized_width);
    if area > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        resized_height =
            ((height as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
        resized_width =
            ((width as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
    } else if area < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        resized_height = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        resized_width = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    Ok((resized_height, resized_width))
}

fn qwen_smart_resize_video(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
    policy: PatchResizePolicy,
) -> Result<(usize, usize), ProcessorPlanError> {
    if num_frames == 0 || temporal_factor == 0 || factor == 0 {
        return Err(invalid(
            "video smart resize requires frames and positive factors",
        ));
    }
    if height == 0 || width == 0 {
        return Err(invalid("video dimensions must be positive"));
    }
    let (height, width) = match policy {
        PatchResizePolicy::Lfm3 { .. } if num_frames < temporal_factor => {
            return Err(invalid(
                "LFM3 VL resizing requires at least one complete temporal patch",
            ));
        }
        PatchResizePolicy::Lfm3 { .. } if height < factor || width < factor => {
            let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
            (
                (height as f64 * scale) as usize,
                (width as f64 * scale) as usize,
            )
        }
        PatchResizePolicy::Qwen if height < factor || width < factor => {
            return Err(invalid(format!(
                "video dimensions {width}x{height} must be at least resize factor {factor}"
            )));
        }
        _ => (height, width),
    };
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > 200.0 {
        return Err(invalid(format!(
            "absolute video aspect ratio must be at most 200, got {ratio}"
        )));
    }
    let round_to_factor =
        |value: usize| ((value as f64 / factor as f64).round_ties_even() as usize) * factor;
    let mut resized_height = round_to_factor(height).max(factor);
    let mut resized_width = round_to_factor(width).max(factor);
    let padded_frames = match policy {
        PatchResizePolicy::Qwen => num_frames.div_ceil(temporal_factor) * temporal_factor,
        PatchResizePolicy::Lfm3 { .. } => {
            (num_frames as f64 / temporal_factor as f64).round_ties_even() as usize
                * temporal_factor
        }
    };
    let volume = padded_frames
        .saturating_mul(resized_height)
        .saturating_mul(resized_width);
    if volume > max_pixels {
        let beta = ((num_frames as f64 * height as f64 * width as f64) / max_pixels as f64).sqrt();
        resized_height =
            ((height as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
        resized_width =
            ((width as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
    } else if volume < min_pixels {
        let beta = (min_pixels as f64 / (num_frames as f64 * height as f64 * width as f64)).sqrt();
        resized_height = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        resized_width = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    Ok((resized_height, resized_width))
}

#[derive(Debug, Clone, Deserialize)]
struct Gemma4ModelSource {
    boi_token_id: Option<u32>,
    eoi_token_id: Option<u32>,
    boa_token_id: Option<u32>,
    eoa_token_id: Option<u32>,
    // Some released and converted configurations spell the closing audio
    // placeholder `eoa_token_index`, with or without the `_id` spelling
    // beside it; a `serde` alias cannot be used because both may be present.
    #[serde(default)]
    boa_token_index: Option<u32>,
    #[serde(default)]
    eoa_token_index: Option<u32>,
    #[serde(default = "default_gemma_soft_tokens")]
    vision_soft_tokens_per_image: usize,
    vision_config: Option<serde_json::Value>,
    audio_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
struct Gemma4VisionSource {
    #[serde(default = "default_gemma_patch_size")]
    patch_size: usize,
    #[serde(default = "default_gemma_pooling_kernel_size")]
    pooling_kernel_size: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct Gemma4ImageProcessorSource {
    patch_size: Option<usize>,
    pooling_kernel_size: Option<usize>,
    max_soft_tokens: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct Gemma4VideoProcessorSource {
    #[serde(default = "default_gemma_patch_size")]
    patch_size: usize,
    #[serde(default = "default_gemma_pooling_kernel_size")]
    pooling_kernel_size: usize,
    #[serde(default = "default_gemma_video_soft_tokens")]
    max_soft_tokens: usize,
    #[serde(default = "default_gemma_video_frames")]
    num_frames: usize,
}

impl Default for Gemma4VideoProcessorSource {
    fn default() -> Self {
        Self {
            patch_size: default_gemma_patch_size(),
            pooling_kernel_size: default_gemma_pooling_kernel_size(),
            max_soft_tokens: default_gemma_video_soft_tokens(),
            num_frames: default_gemma_video_frames(),
        }
    }
}

const fn default_gemma_patch_size() -> usize {
    16
}

const fn default_gemma_pooling_kernel_size() -> usize {
    3
}

const fn default_gemma_soft_tokens() -> usize {
    280
}

const fn default_gemma_video_soft_tokens() -> usize {
    70
}

const fn default_gemma_video_frames() -> usize {
    32
}

#[derive(Debug, Clone)]
struct Gemma4VisualPolicy {
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
    min_soft_tokens: Option<usize>,
}

/// Complete Gemma 4 image preprocessing plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemma4ImagePlan {
    /// Family framing token IDs.
    pub framing: MediaFraming,
    /// RGB resize and normalization.
    pub transform: RgbTransformPlan,
    /// Spatial patch side length.
    pub patch_size: usize,
    /// Padded patch count emitted by the backend.
    pub max_patches: usize,
}

/// One selected and framed Gemma 4 video frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4VideoFramePlan {
    /// Source frame index.
    pub source_index: usize,
    /// Family timestamp text to tokenize before the opening token.
    pub timestamp_text: String,
}

/// Complete Gemma 4 video preprocessing plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4VideoPlan {
    /// Family framing token IDs used for every selected frame.
    pub framing: MediaFraming,
    /// RGB resize and normalization shared by all selected frames.
    pub transform: RgbTransformPlan,
    /// Spatial patch side length.
    pub patch_size: usize,
    /// Padded patch count emitted for every frame.
    pub max_patches: usize,
    /// Ordered selected source frames and timestamp text.
    pub frames: Vec<Gemma4VideoFramePlan>,
}

/// Backend-executed Gemma 4 log-mel feature policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemma4AudioPlan {
    /// Family framing token IDs.
    pub framing: MediaFraming,
    /// Expected waveform sample rate.
    pub sample_rate: u32,
    /// Analysis frame length in samples.
    pub frame_length: usize,
    /// Analysis hop length in samples.
    pub hop_length: usize,
    /// FFT length.
    pub fft_length: usize,
    /// Number of mel bands.
    pub mel_bins: usize,
    /// Lower mel filter frequency.
    pub min_frequency: f32,
    /// Upper mel filter frequency.
    pub max_frequency: f32,
    /// Feature floor before logarithm.
    pub mel_floor: f32,
    /// Floor arithmetic selected by the checkpoint processor protocol.
    pub arithmetic: oi_kit_inference_media::audio::LogMelArithmetic,
    /// Maximum waveform sample count.
    pub max_samples: usize,
    /// Feature frames are padded to this multiple.
    pub pad_to_multiple: usize,
}

/// Normalized Gemma 4 image, video, and audio processor policy.
#[derive(Debug, Clone)]
pub struct Gemma4ProcessorPlan {
    image: Option<Gemma4VisualPolicy>,
    video: Option<(Gemma4VisualPolicy, usize)>,
    image_framing: Option<MediaFraming>,
    audio_framing: Option<MediaFraming>,
    has_audio: bool,
    unpadded_audio: bool,
}

impl Gemma4ProcessorPlan {
    /// Parses Hugging Face model and optional visual processor JSON.
    pub fn from_hf_json(
        model: &[u8],
        image: Option<&[u8]>,
        video: Option<&[u8]>,
    ) -> Result<Option<Self>, ProcessorPlanError> {
        let model: Gemma4ModelSource = serde_json::from_slice(model)?;
        let vision_source = model
            .vision_config
            .as_ref()
            .filter(|value| !crate::gemma4::family::is_media_config_stub(value))
            .map(|value| serde_json::from_value::<Gemma4VisionSource>(value.clone()))
            .transpose()?;
        let image_source: Gemma4ImageProcessorSource = image
            .map(serde_json::from_slice)
            .transpose()?
            .unwrap_or_default();
        let video_source: Gemma4VideoProcessorSource = video
            .map(serde_json::from_slice)
            .transpose()?
            .unwrap_or_default();
        let image_policy = vision_source.as_ref().map(|vision| Gemma4VisualPolicy {
            patch_size: image_source.patch_size.unwrap_or(vision.patch_size),
            pooling_kernel_size: image_source
                .pooling_kernel_size
                .unwrap_or(vision.pooling_kernel_size),
            max_soft_tokens: image_source
                .max_soft_tokens
                .unwrap_or(model.vision_soft_tokens_per_image),
            min_soft_tokens: None,
        });
        let video_policy = vision_source.as_ref().map(|_| {
            (
                Gemma4VisualPolicy {
                    patch_size: video_source.patch_size,
                    pooling_kernel_size: video_source.pooling_kernel_size,
                    max_soft_tokens: video_source.max_soft_tokens,
                    min_soft_tokens: None,
                },
                video_source.num_frames,
            )
        });
        let plan = Self {
            unpadded_audio: false,
            image: image_policy,
            video: video_policy,
            image_framing: optional_framing(
                model.boi_token_id,
                model.eoi_token_id,
                "Gemma 4 visual",
            )?,
            audio_framing: optional_framing(
                model.boa_token_id.or(model.boa_token_index),
                model.eoa_token_id.or(model.eoa_token_index),
                "Gemma 4 audio",
            )?,
            has_audio: model
                .audio_config
                .as_ref()
                .is_some_and(|value| !crate::gemma4::family::is_media_config_stub(value)),
        };
        plan.validate()?;
        if plan.image.is_none() && !plan.has_audio {
            Ok(None)
        } else {
            Ok(Some(plan))
        }
    }

    /// Parses processor policy from portable GGUF metadata.
    pub fn from_gguf_metadata(
        model: &HashMap<String, MetadataValue>,
        projector: &HashMap<String, MetadataValue>,
    ) -> Result<Self, ProcessorPlanError> {
        let has_vision = projector
            .get("clip.has_vision_encoder")
            .and_then(MetadataValue::as_bool)
            .unwrap_or_else(|| projector.keys().any(|key| key.starts_with("clip.vision.")));
        let patch_size = optional_metadata_usize(projector, "clip.vision.patch_size")?
            .unwrap_or(default_gemma_patch_size());
        let pooling_kernel_size =
            optional_metadata_usize(projector, "clip.vision.pooling_kernel_size")?
                .unwrap_or(default_gemma_pooling_kernel_size());
        let max_soft_tokens = optional_metadata_usize(projector, "clip.vision.max_soft_tokens")?
            .unwrap_or(default_gemma_soft_tokens());
        let video_max_soft_tokens =
            optional_metadata_usize(projector, "clip.vision.video.max_soft_tokens")?
                .unwrap_or(default_gemma_video_soft_tokens());
        let video_num_frames = optional_metadata_usize(projector, "clip.vision.video.frame_count")?
            .unwrap_or(default_gemma_video_frames());
        let plan = Self {
            unpadded_audio: crate::gemma4::projector::published_audio(projector),
            image: has_vision.then_some(Gemma4VisualPolicy {
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
                min_soft_tokens: crate::gemma4::projector::published_vision(projector)
                    .then_some(40),
            }),
            video: has_vision.then_some((
                Gemma4VisualPolicy {
                    patch_size: optional_metadata_usize(projector, "clip.vision.video.patch_size")?
                        .unwrap_or(patch_size),
                    pooling_kernel_size: optional_metadata_usize(
                        projector,
                        "clip.vision.video.pooling_kernel_size",
                    )?
                    .unwrap_or(pooling_kernel_size),
                    max_soft_tokens: video_max_soft_tokens,
                    min_soft_tokens: None,
                },
                video_num_frames,
            )),
            image_framing: optional_framing(
                gemma_gguf_media_token(model, "boi", "<|image>")?,
                gemma_gguf_media_token(model, "eoi", "<image|>")?,
                "Gemma 4 visual",
            )?,
            audio_framing: optional_framing(
                gemma_gguf_media_token(model, "boa", "<|audio>")?,
                gemma_gguf_media_token(model, "eoa", "<audio|>")?,
                "Gemma 4 audio",
            )?,
            has_audio: projector
                .get("clip.has_audio_encoder")
                .and_then(MetadataValue::as_bool)
                .unwrap_or(false),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Whether the model declares a visual processor.
    pub const fn has_image(&self) -> bool {
        self.image.is_some()
    }

    /// Whether the model declares an audio processor.
    pub const fn has_audio(&self) -> bool {
        self.has_audio
    }

    /// Derives one still-image transform and padded patch plan.
    pub fn image(
        &self,
        height: usize,
        width: usize,
    ) -> Result<Gemma4ImagePlan, ProcessorPlanError> {
        let policy = self
            .image
            .as_ref()
            .ok_or_else(|| invalid("Gemma 4 model has no image processor"))?;
        let framing = self.image_framing.ok_or_else(|| {
            invalid("Gemma 4 image processor requires boi_token_id and eoi_token_id")
        })?;
        let (transform, max_patches) = gemma_visual_plan(policy, height, width)?;
        Ok(Gemma4ImagePlan {
            framing,
            transform,
            patch_size: policy.patch_size,
            max_patches,
        })
    }

    /// Derives sampling, framing, RGB transform, and patches for a video.
    pub fn video(
        &self,
        total_frames: usize,
        height: usize,
        width: usize,
        source_fps: Option<f64>,
        sampling: VideoSampling,
    ) -> Result<Gemma4VideoPlan, ProcessorPlanError> {
        let (policy, default_frames) = self
            .video
            .as_ref()
            .ok_or_else(|| invalid("Gemma 4 model has no video processor"))?;
        let framing = self.image_framing.ok_or_else(|| {
            invalid("Gemma 4 video processor requires boi_token_id and eoi_token_id")
        })?;
        let source_fps = source_fps.unwrap_or(24.0);
        validate_fps(source_fps, "video source FPS")?;
        let sample_count = match sampling {
            VideoSampling::ProcessorDefault => (*default_frames).min(total_frames),
            VideoSampling::All => total_frames,
            VideoSampling::FrameCount(count) => count.clamp(1, total_frames),
            VideoSampling::Fps(target_fps) => {
                sampled_frame_count(total_frames, source_fps, target_fps, 1, *default_frames)?
            }
        };
        let indices = uniform_sample_indices(total_frames, sample_count)?;
        let frames = indices
            .into_iter()
            .enumerate()
            .map(|(index, source_index)| Gemma4VideoFramePlan {
                source_index,
                timestamp_text: gemma_timestamp(source_index, source_fps, index == 0),
            })
            .collect();
        let (transform, max_patches) = gemma_visual_plan(policy, height, width)?;
        Ok(Gemma4VideoPlan {
            framing,
            transform,
            patch_size: policy.patch_size,
            max_patches,
            frames,
        })
    }

    /// Returns the architecture-declared audio framing and feature policy.
    pub fn audio(&self) -> Result<Gemma4AudioPlan, ProcessorPlanError> {
        if !self.has_audio {
            return Err(invalid("Gemma 4 model has no audio processor"));
        }
        let framing = self.audio_framing.ok_or_else(|| {
            invalid("Gemma 4 audio processor requires boa_token_id and eoa_token_id")
        })?;
        Ok(Gemma4AudioPlan {
            framing,
            sample_rate: 16_000,
            frame_length: 320,
            hop_length: 160,
            fft_length: 512,
            mel_bins: 128,
            min_frequency: 0.0,
            max_frequency: 8_000.0,
            mel_floor: 1e-3,
            arithmetic: if self.unpadded_audio {
                oi_kit_inference_media::audio::LogMelArithmetic::ClampedFloor
            } else {
                oi_kit_inference_media::audio::LogMelArithmetic::AdditiveFloor
            },
            max_samples: 480_000,
            pad_to_multiple: if self.unpadded_audio { 1 } else { 128 },
        })
    }

    fn validate(&self) -> Result<(), ProcessorPlanError> {
        for (kind, policy) in self
            .image
            .iter()
            .map(|policy| ("image", policy))
            .chain(self.video.iter().map(|(policy, _)| ("video", policy)))
        {
            if policy.patch_size == 0 || policy.pooling_kernel_size == 0 {
                return Err(invalid(format!(
                    "Gemma 4 {kind} patch and pooling sizes must be positive"
                )));
            }
            if !matches!(policy.max_soft_tokens, 70 | 140 | 280 | 560 | 1120) {
                return Err(invalid(format!(
                    "Gemma 4 {kind} max_soft_tokens must be one of 70, 140, 280, 560, or 1120, got {}",
                    policy.max_soft_tokens
                )));
            }
        }
        if self.video.as_ref().is_some_and(|(_, frames)| *frames == 0) {
            return Err(invalid(
                "Gemma 4 video processor requires a positive frame count",
            ));
        }
        Ok(())
    }
}

fn optional_framing(
    start: Option<u32>,
    end: Option<u32>,
    family: &str,
) -> Result<Option<MediaFraming>, ProcessorPlanError> {
    match (start, end) {
        (Some(start_token_id), Some(end_token_id)) => Ok(Some(MediaFraming {
            start_token_id,
            end_token_id,
        })),
        (None, None) => Ok(None),
        _ => Err(invalid(format!(
            "{family} framing must declare both opening and closing token IDs"
        ))),
    }
}

fn gemma_visual_plan(
    policy: &Gemma4VisualPolicy,
    height: usize,
    width: usize,
) -> Result<(RgbTransformPlan, usize), ProcessorPlanError> {
    let pool_area = policy
        .pooling_kernel_size
        .checked_mul(policy.pooling_kernel_size)
        .ok_or_else(|| invalid("Gemma 4 pooling area overflow"))?;
    let max_patches = policy
        .max_soft_tokens
        .checked_mul(pool_area)
        .ok_or_else(|| invalid("Gemma 4 patch budget overflow"))?;
    if let Some(min_soft_tokens) = policy.min_soft_tokens {
        let multiple = policy
            .patch_size
            .checked_mul(policy.pooling_kernel_size)
            .ok_or_else(|| invalid("Gemma 4 resize multiple overflow"))?;
        let token_area = multiple
            .checked_mul(multiple)
            .ok_or_else(|| invalid("Gemma 4 image token area overflow"))?;
        let min_pixels = min_soft_tokens
            .checked_mul(token_area)
            .ok_or_else(|| invalid("Gemma 4 minimum image area overflow"))?;
        let max_pixels = policy
            .max_soft_tokens
            .checked_mul(token_area)
            .ok_or_else(|| invalid("Gemma 4 maximum image area overflow"))?;
        let (height, width) = aligned_image_size(height, width, multiple, min_pixels, max_pixels)?;
        let patches = (height / policy.patch_size)
            .checked_mul(width / policy.patch_size)
            .ok_or_else(|| invalid("Gemma 4 image patch count overflow"))?;
        return Ok((
            RgbTransformPlan {
                height,
                width,
                resample: RgbResample::BilinearAlignCorners,
                rescale: Rgb8Rescale::Divide(255.0),
                mean: [0.0; 3],
                std: [1.0; 3],
            },
            patches,
        ));
    }
    let (height, width) = gemma_aspect_ratio_preserving_size(
        height,
        width,
        policy.patch_size,
        max_patches,
        policy.pooling_kernel_size,
    )?;
    Ok((
        RgbTransformPlan {
            height,
            width,
            resample: RgbResample::Bicubic,
            rescale: Rgb8Rescale::Multiply(1.0 / 255.0),
            mean: [0.0; 3],
            std: [1.0; 3],
        },
        max_patches,
    ))
}

fn aligned_image_size(
    height: usize,
    width: usize,
    multiple: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ProcessorPlanError> {
    if height == 0 || width == 0 {
        return Err(invalid("image dimensions must be positive"));
    }
    let factor = multiple as f32;
    let h = height as f32;
    let w = width as f32;
    let align = |units: f32| {
        (units as usize)
            .max(1)
            .checked_mul(multiple)
            .ok_or_else(|| invalid("aligned image dimension overflow"))
    };
    let mut target_h = align((h / factor).round())?;
    let mut target_w = align((w / factor).round())?;
    let target_area = target_h.saturating_mul(target_w);
    if target_area > max_pixels {
        let scale = (h * w / max_pixels as f32).sqrt();
        target_h = align((h / scale / factor).floor())?;
        target_w = align((w / scale / factor).floor())?;
    } else if target_area < min_pixels {
        let scale = (min_pixels as f32 / (h * w)).sqrt();
        target_h = align((h * scale / factor).ceil())?;
        target_w = align((w * scale / factor).ceil())?;
    }
    Ok((target_h, target_w))
}

fn gemma_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize), ProcessorPlanError> {
    if height == 0 || width == 0 || patch_size == 0 || pooling_kernel_size == 0 || max_patches == 0
    {
        return Err(invalid(
            "Gemma 4 image processor dimensions must be positive",
        ));
    }
    let target_pixels = max_patches as f64 * (patch_size * patch_size) as f64;
    let factor = (target_pixels / (height * width) as f64).sqrt();
    let side_multiple = patch_size
        .checked_mul(pooling_kernel_size)
        .ok_or_else(|| invalid("Gemma 4 resize multiple overflow"))?;
    let mut target_height =
        ((factor * height as f64).floor() as usize / side_multiple) * side_multiple;
    let mut target_width =
        ((factor * width as f64).floor() as usize / side_multiple) * side_multiple;
    let max_side = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_multiple;
    if target_height == 0 && target_width == 0 {
        return Err(invalid(format!(
            "Gemma 4 image is too small for resize multiple {side_multiple}"
        )));
    }
    if target_height == 0 {
        target_height = side_multiple;
        target_width = (width / height).saturating_mul(side_multiple).min(max_side);
    } else if target_width == 0 {
        target_width = side_multiple;
        target_height = (height / width).saturating_mul(side_multiple).min(max_side);
    }
    if target_height * target_width > max_patches * patch_size * patch_size {
        return Err(invalid(format!(
            "Gemma 4 resize {target_height}x{target_width} exceeds the {max_patches}-patch budget"
        )));
    }
    Ok((target_height, target_width))
}

fn gemma_timestamp(source_index: usize, source_fps: f64, first: bool) -> String {
    let seconds = (source_index as f64 / source_fps).floor() as u64;
    let timestamp = format!("{:02}:{:02}", seconds / 60, seconds % 60);
    if first {
        format!("{timestamp} ")
    } else {
        format!(" {timestamp} ")
    }
}

fn optional_metadata_usize(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<usize>, ProcessorPlanError> {
    optional_metadata_u64(metadata, key)?
        .map(|value| {
            usize::try_from(value)
                .map_err(|_| invalid(format!("processor GGUF metadata key {key:?} exceeds usize")))
        })
        .transpose()
}

fn gemma_gguf_media_token(
    model: &HashMap<String, MetadataValue>,
    kind: &str,
    spelling: &str,
) -> Result<Option<u32>, ProcessorPlanError> {
    crate::gemma4::projector::media_token(model, kind, spelling)
        .map_err(|error| invalid(error.to_string()))?
        .map(|id| {
            u32::try_from(id).map_err(|_| invalid(format!("invalid Gemma 4 {kind} token ID")))
        })
        .transpose()
}

fn optional_metadata_u64(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<u64>, ProcessorPlanError> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let value = match value {
        MetadataValue::Uint8(value) => u64::from(*value),
        MetadataValue::Uint16(value) => u64::from(*value),
        MetadataValue::Uint32(value) => u64::from(*value),
        MetadataValue::Uint64(value) => *value,
        MetadataValue::Int8(value) => u64::try_from(*value).map_err(|_| invalid_metadata(key))?,
        MetadataValue::Int16(value) => u64::try_from(*value).map_err(|_| invalid_metadata(key))?,
        MetadataValue::Int32(value) => u64::try_from(*value).map_err(|_| invalid_metadata(key))?,
        MetadataValue::Int64(value) => u64::try_from(*value).map_err(|_| invalid_metadata(key))?,
        _ => return Err(invalid_metadata(key)),
    };
    Ok(Some(value))
}

fn optional_btree_usize(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<usize>, ProcessorPlanError> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let value = value
        .to_u32_vec()
        .and_then(|values| {
            values
                .as_slice()
                .first()
                .copied()
                .filter(|_| values.len() == 1)
        })
        .ok_or_else(|| invalid_metadata(key))?;
    usize::try_from(value)
        .map(Some)
        .map_err(|_| invalid(format!("processor GGUF metadata key {key:?} exceeds usize")))
}

fn required_btree_usize(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<usize, ProcessorPlanError> {
    optional_btree_usize(metadata, key)?.ok_or_else(|| {
        invalid(format!(
            "Qwen projector is missing GGUF metadata key {key:?}"
        ))
    })
}

fn required_btree_rgb(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<[f32; 3], ProcessorPlanError> {
    let values = metadata
        .get(key)
        .and_then(MetadataValue::as_array)
        .and_then(MetadataArray::to_f32_vec)
        .ok_or_else(|| {
            invalid(format!(
                "Qwen projector is missing float RGB metadata {key:?}"
            ))
        })?;
    values.try_into().map_err(|values: Vec<f32>| {
        invalid(format!(
            "Qwen projector metadata {key:?} must contain 3 floats, got {}",
            values.len()
        ))
    })
}

fn invalid_metadata(key: &str) -> ProcessorPlanError {
    invalid(format!(
        "processor GGUF metadata key {key:?} must be a non-negative integer"
    ))
}

fn validate_fps(value: f64, field: &str) -> Result<(), ProcessorPlanError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid(format!(
            "{field} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

fn uniform_sample_indices(
    total_frames: usize,
    sample_count: usize,
) -> Result<Vec<usize>, ProcessorPlanError> {
    if total_frames == 0 || sample_count == 0 {
        return Err(invalid(format!(
            "video sampling requires positive frame counts, got {total_frames} source and {sample_count} requested"
        )));
    }
    let sample_count = sample_count.min(total_frames);
    if sample_count == 1 {
        return Ok(vec![0]);
    }
    let last = (total_frames - 1) as f64;
    let denominator = (sample_count - 1) as f64;
    Ok((0..sample_count)
        .map(|index| (index as f64 * last / denominator).round_ties_even() as usize)
        .collect())
}

fn sampled_frame_count(
    total_frames: usize,
    source_fps: f64,
    target_fps: f64,
    min_frames: usize,
    max_frames: usize,
) -> Result<usize, ProcessorPlanError> {
    validate_fps(source_fps, "video source FPS")?;
    validate_fps(target_fps, "video target FPS")?;
    if min_frames == 0 || max_frames < min_frames {
        return Err(invalid(format!(
            "video frame limits must be positive and ordered, got {min_frames}..{max_frames}"
        )));
    }
    let requested = (total_frames as f64 / source_fps * target_fps) as usize;
    Ok(requested
        .max(min_frames)
        .min(max_frames)
        .min(total_frames)
        .max(1))
}

fn pad_frame_indices(
    indices: &mut Vec<usize>,
    temporal_factor: usize,
) -> Result<(), ProcessorPlanError> {
    if indices.is_empty() || temporal_factor == 0 {
        return Err(invalid(
            "temporal frame padding requires frames and a positive factor",
        ));
    }
    let remainder = indices.len() % temporal_factor;
    if remainder != 0 {
        let last = *indices.last().expect("indices are non-empty");
        indices.resize(indices.len() + temporal_factor - remainder, last);
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct InklingSource {
    model_type: String,
    #[serde(default = "default_inkling_image_bos")]
    image_bos_token_id: u32,
    #[serde(default = "default_inkling_audio_bos")]
    audio_bos_token_id: u32,
    #[serde(default)]
    audio_config: Option<InklingAudioSource>,
}

#[derive(Debug, Deserialize)]
struct InklingAudioSource {
    #[serde(default = "default_inkling_dmel_bins")]
    mel_vocab_size: usize,
    #[serde(default = "default_inkling_dmel_min")]
    dmel_min_value: f32,
    #[serde(default = "default_inkling_dmel_max")]
    dmel_max_value: f32,
}

const fn default_inkling_image_bos() -> u32 {
    200_005
}

const fn default_inkling_audio_bos() -> u32 {
    200_020
}

const fn default_inkling_dmel_bins() -> usize {
    16
}

fn default_inkling_dmel_min() -> f32 {
    -7.0
}

fn default_inkling_dmel_max() -> f32 {
    2.0
}

/// Inkling image patch and normalization policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InklingImagePlan {
    /// Token placed before the image tensor.
    pub start_token_id: u32,
    /// Spatial patch side length.
    pub patch_size: usize,
    /// Duplicated temporal extent.
    pub temporal_patch_size: usize,
    /// Patch rows, including a final partial row.
    pub patch_rows: usize,
    /// Patch columns, including the released extra-column behavior.
    pub patch_columns: usize,
    /// Pixel rescaling factor.
    pub rescale_factor: f32,
    /// Channel normalization mean.
    pub mean: [f32; 3],
    /// Channel normalization standard deviation.
    pub std: [f32; 3],
    /// Raw byte-domain value used outside the source image.
    pub padding_value: f32,
}

/// Inkling audio feature extraction and dMel quantization policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InklingAudioPlan {
    /// Token placed before the audio tensor.
    pub start_token_id: u32,
    /// Required waveform sample rate.
    pub sample_rate: u32,
    /// FFT and analysis-window length.
    pub fft_length: usize,
    /// Analysis hop length.
    pub hop_length: usize,
    /// Analysis-window function.
    pub window: AudioWindow,
    /// Waveform padding and output-frame-count convention.
    pub framing: AudioFramingPlan,
    /// Number of continuous mel bands.
    pub mel_bins: usize,
    /// Lower mel filter frequency.
    pub min_frequency: f32,
    /// Upper mel filter frequency.
    pub max_frequency: f32,
    /// Frequency-to-mel conversion convention.
    pub mel_scale: MelScale,
    /// Mel filter-bank normalization convention.
    pub mel_normalization: MelNormalization,
    /// Spectrum value accumulated through the mel filters.
    pub spectrum: SpectrumValue,
    /// Logarithm applied after flooring the filtered spectrum.
    pub logarithm: Logarithm,
    /// Number of discrete mel vocabulary bins.
    pub dmel_bins: usize,
    /// Minimum quantized log-mel value.
    pub dmel_min: f32,
    /// Maximum quantized log-mel value.
    pub dmel_max: f32,
    /// Energy floor before base-ten logarithm.
    pub energy_floor: f32,
}

/// Backend-neutral analysis-window function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioWindow {
    /// Periodic Hann: `0.5 - 0.5*cos(2*pi*n/N)` for `0 <= n < N`.
    PeriodicHann,
}

/// Backend-neutral waveform framing and padding convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioFramingPlan {
    /// Zero-valued samples prepended before the first analysis frame.
    pub leading_zeros: usize,
    /// Rule used to derive the number of emitted frames.
    pub frame_count: AudioFrameCount,
    /// Samples beyond the waveform are filled with this value.
    pub trailing_padding_value: f32,
}

/// Backend-neutral output-frame-count convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFrameCount {
    /// Emit `ceil(input_samples / hop_length)` frames.
    InputDivHopCeil,
}

/// Backend-neutral frequency-to-mel conversion convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelScale {
    /// Slaney's piecewise linear/logarithmic mel scale.
    Slaney,
}

/// Backend-neutral mel filter-bank normalization convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelNormalization {
    /// Slaney area normalization, scaling each triangle by `2 / (right - left)`.
    SlaneyArea,
}

/// Backend-neutral spectrum value accumulated through a filter bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectrumValue {
    /// Complex magnitude, equivalent to a spectrum power of one.
    Magnitude,
}

/// Backend-neutral logarithm convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logarithm {
    /// Base-ten logarithm.
    Base10,
}

/// Normalized Inkling multimodal processor policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InklingProcessorPlan {
    image_bos_token_id: Option<u32>,
    audio_bos_token_id: Option<u32>,
    dmel_bins: usize,
    dmel_min: f32,
    dmel_max: f32,
}

impl InklingProcessorPlan {
    /// Parses the Inkling family model configuration.
    pub fn from_hf_json(model: &[u8]) -> Result<Option<Self>, ProcessorPlanError> {
        let source: InklingSource = serde_json::from_slice(model)?;
        if source.model_type != "inkling_mm_model" {
            return Ok(None);
        }
        let audio = source.audio_config.unwrap_or(InklingAudioSource {
            mel_vocab_size: default_inkling_dmel_bins(),
            dmel_min_value: default_inkling_dmel_min(),
            dmel_max_value: default_inkling_dmel_max(),
        });
        Self::new(
            source.image_bos_token_id,
            source.audio_bos_token_id,
            audio.mel_vocab_size,
            audio.dmel_min_value,
            audio.dmel_max_value,
        )
        .map(Some)
    }

    /// Builds structurally admitted Inkling GGUF processing awaiting token IDs.
    fn from_gguf_metadata() -> Result<Self, ProcessorPlanError> {
        Self::new_unresolved(
            default_inkling_dmel_bins(),
            default_inkling_dmel_min(),
            default_inkling_dmel_max(),
        )
    }

    /// Builds Inkling GGUF processing from facade-resolved tokenizer IDs.
    pub fn from_gguf_token_ids(
        image_bos_token_id: u32,
        audio_bos_token_id: u32,
    ) -> Result<Self, ProcessorPlanError> {
        Self::new(
            image_bos_token_id,
            audio_bos_token_id,
            default_inkling_dmel_bins(),
            default_inkling_dmel_min(),
            default_inkling_dmel_max(),
        )
    }

    fn new(
        image_bos_token_id: u32,
        audio_bos_token_id: u32,
        dmel_bins: usize,
        dmel_min: f32,
        dmel_max: f32,
    ) -> Result<Self, ProcessorPlanError> {
        if dmel_bins < 2 || !dmel_min.is_finite() || !dmel_max.is_finite() || dmel_max <= dmel_min {
            return Err(invalid("invalid Inkling dMel bin configuration"));
        }
        Ok(Self {
            image_bos_token_id: Some(image_bos_token_id),
            audio_bos_token_id: Some(audio_bos_token_id),
            dmel_bins,
            dmel_min,
            dmel_max,
        })
    }

    fn new_unresolved(
        dmel_bins: usize,
        dmel_min: f32,
        dmel_max: f32,
    ) -> Result<Self, ProcessorPlanError> {
        let mut plan = Self::new(0, 1, dmel_bins, dmel_min, dmel_max)?;
        plan.image_bos_token_id = None;
        plan.audio_bos_token_id = None;
        Ok(plan)
    }

    fn bind_token_ids(&mut self, image_bos_token_id: u32, audio_bos_token_id: u32) {
        self.image_bos_token_id = Some(image_bos_token_id);
        self.audio_bos_token_id = Some(audio_bos_token_id);
    }

    const fn has_token_ids(&self) -> bool {
        self.image_bos_token_id.is_some() && self.audio_bos_token_id.is_some()
    }

    /// Derives the released image grid and normalization policy.
    pub fn image(
        &self,
        height: usize,
        width: usize,
    ) -> Result<InklingImagePlan, ProcessorPlanError> {
        if height == 0 || width == 0 {
            return Err(invalid("Inkling image dimensions must be positive"));
        }
        Ok(InklingImagePlan {
            start_token_id: self
                .image_bos_token_id
                .ok_or_else(|| invalid("Inkling GGUF image framing token ID is unresolved"))?,
            patch_size: 40,
            temporal_patch_size: 2,
            patch_rows: height.div_ceil(40),
            patch_columns: width / 40 + 1,
            rescale_factor: 1.0 / 255.0,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            padding_value: -1.0,
        })
    }

    /// Returns the released audio framing, analysis, and quantization policy.
    pub fn audio(&self) -> Result<InklingAudioPlan, ProcessorPlanError> {
        Ok(InklingAudioPlan {
            start_token_id: self
                .audio_bos_token_id
                .ok_or_else(|| invalid("Inkling GGUF audio framing token ID is unresolved"))?,
            sample_rate: 16_000,
            fft_length: 1_600,
            hop_length: 800,
            window: AudioWindow::PeriodicHann,
            framing: AudioFramingPlan {
                leading_zeros: 800,
                frame_count: AudioFrameCount::InputDivHopCeil,
                trailing_padding_value: 0.0,
            },
            mel_bins: 80,
            min_frequency: 0.0,
            max_frequency: 8_000.0,
            mel_scale: MelScale::Slaney,
            mel_normalization: MelNormalization::SlaneyArea,
            spectrum: SpectrumValue::Magnitude,
            logarithm: Logarithm::Base10,
            dmel_bins: self.dmel_bins,
            dmel_min: self.dmel_min,
            dmel_max: self.dmel_max,
            energy_floor: 1e-10,
        })
    }
}

fn default_muse_true() -> bool {
    true
}

fn default_muse_rescale() -> f32 {
    1.0 / 255.0
}

fn default_muse_mean_std() -> [f32; 3] {
    [0.5; 3]
}

const fn default_muse_patch() -> usize {
    14
}

const fn default_muse_temporal() -> usize {
    2
}

const fn default_muse_merge() -> usize {
    2
}

const fn default_muse_image_tokens() -> usize {
    4096
}

const fn default_muse_video_tokens() -> usize {
    144
}

const fn default_muse_video_frames() -> usize {
    96
}

fn default_muse_video_fps() -> f64 {
    2.0
}

const fn default_muse_lanczos() -> u8 {
    1
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
enum MuseTimestampPolicy {
    #[default]
    #[serde(rename = "Time: {timestamp:.1f}s")]
    Tenths,
    #[serde(rename = "Time: {timestamp:.2f}s")]
    Hundredths,
}

impl MuseTimestampPolicy {
    fn render(self, seconds: f64) -> String {
        match self {
            Self::Tenths => format!("Time: {seconds:.1}s"),
            Self::Hundredths => format!("Time: {seconds:.2}s"),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct MuseVisualSource {
    #[serde(default)]
    frame_timestamp_format: MuseTimestampPolicy,
    #[serde(default = "default_muse_true")]
    do_resize: bool,
    #[serde(default = "default_muse_true")]
    do_rescale: bool,
    #[serde(default = "default_muse_rescale")]
    rescale_factor: f32,
    #[serde(default = "default_muse_true")]
    do_normalize: bool,
    #[serde(default = "default_muse_mean_std")]
    image_mean: [f32; 3],
    #[serde(default = "default_muse_mean_std")]
    image_std: [f32; 3],
    #[serde(default = "default_muse_patch")]
    patch_size: usize,
    #[serde(default = "default_muse_temporal")]
    temporal_patch_size: usize,
    #[serde(default = "default_muse_merge")]
    merge_size: usize,
    #[serde(default = "default_muse_image_tokens")]
    max_image_tokens: usize,
    #[serde(default = "default_muse_video_tokens")]
    max_video_frame_tokens: usize,
    #[serde(default = "default_muse_video_frames")]
    num_frames: usize,
    #[serde(default = "default_muse_video_fps")]
    fps: f64,
    #[serde(default = "default_muse_true")]
    do_sample_frames: bool,
    #[serde(default = "default_muse_lanczos")]
    resample: u8,
}

#[derive(Debug, Deserialize)]
struct MuseProcessorSource {
    image_processor: MuseVisualSource,
    video_processor: MuseVisualSource,
    feature_extractor: Option<MuseWaveformSource>,
}

#[derive(Debug, Clone, Deserialize)]
struct MuseWaveformSource {
    feature_extractor_type: String,
    feature_size: usize,
    sampling_rate: u32,
    samples_per_token: usize,
    padding_side: String,
    padding_value: f32,
    return_attention_mask: bool,
}

/// Raw mono waveform preparation declared by a selected Muse processor asset.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct MuseWaveformPlan {
    /// Audio input sampling rate, before neural patch reduction.
    pub sample_rate: u32,
    /// Complete waveform samples represented by one decoder audio position.
    pub samples_per_token: usize,
    /// Opening framing text to tokenize.
    pub start_text: &'static str,
    /// Closing framing text to tokenize.
    pub end_text: &'static str,
}

/// Muse-Glimmer patch packing geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusePatchPlan {
    /// Spatial patch side length.
    pub patch_size: usize,
    /// Frames folded into every patch row.
    pub temporal_patch_size: usize,
    /// Spatial merge side length used by the family.
    pub merge_size: usize,
}

/// Complete Muse-Glimmer image processor plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseImagePlan {
    /// Opening framing text to tokenize.
    pub start_text: &'static str,
    /// Closing framing text to tokenize.
    pub end_text: &'static str,
    /// Backend-executed RGB transform.
    pub transform: RgbTransformPlan,
    /// Patch packing geometry.
    pub patches: MusePatchPlan,
}

/// One timestamped Muse-Glimmer video patch group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseVideoGroupPlan {
    /// Source frame indices, padded to the temporal patch extent.
    pub source_indices: Vec<usize>,
    /// Timestamp framing text to tokenize before the tensor.
    pub timestamp_text: String,
    /// Separator or final framing text to tokenize after the tensor.
    pub boundary_text: &'static str,
}

/// Complete Muse-Glimmer video processor plan.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVideoPlan {
    /// Opening framing text to tokenize once.
    pub start_text: &'static str,
    /// Backend-executed RGB transform.
    pub transform: RgbTransformPlan,
    /// Patch packing geometry.
    pub patches: MusePatchPlan,
    /// Ordered timestamped temporal groups.
    pub groups: Vec<MuseVideoGroupPlan>,
}

/// Normalized Muse-Glimmer image and video processor policy.
#[derive(Debug, Clone)]
pub struct MuseProcessorPlan {
    image: MuseVisualSource,
    video: MuseVisualSource,
    image_only: bool,
    waveform: Option<MuseWaveformPlan>,
}

impl MuseProcessorPlan {
    pub(crate) fn validate_components(
        &self,
        config: &crate::muse::DecoderConfig,
    ) -> Result<(), ProcessorPlanError> {
        if let Some(vision) = &config.vision_config {
            for source in [&self.image, &self.video] {
                if source.patch_size != vision.patch_size as usize
                    || source.temporal_patch_size != vision.temporal_patch_size as usize
                    || source.merge_size != vision.merge_size as usize
                {
                    return Err(invalid(
                        "Muse processor patch geometry differs from its selected vision tower",
                    ));
                }
            }
        }
        if let Some(audio) = &config.audio_config {
            let waveform = self
                .waveform
                .ok_or_else(|| invalid("selected audio companion omits its waveform processor"))?;
            if waveform.samples_per_token
                != audio
                    .samples_per_token()
                    .map_err(|e| invalid(e.to_string()))? as usize
            {
                return Err(invalid(
                    "Muse waveform processor cadence differs from its selected audio tower",
                ));
            }
        }
        Ok(())
    }

    /// Parses the release's nested Hugging Face processor configuration.
    pub fn from_hf_json(bytes: &[u8]) -> Result<Self, ProcessorPlanError> {
        let source: MuseProcessorSource = serde_json::from_slice(bytes)?;
        validate_muse(&source.image_processor, "image")?;
        validate_muse(&source.video_processor, "video")?;
        let waveform = source.feature_extractor.map(|source| {
            if source.feature_extractor_type != "MuseSparkFeatureExtractor" || source.feature_size != 1
                || source.sampling_rate != 24000 || source.samples_per_token != 1920
                || source.padding_side != "right" || source.padding_value != 0.0
                || !source.return_attention_mask {
                return Err(invalid("Muse waveform processor must declare mono 24 kHz, right zero padding and 1,920-sample cadence"));
            }
            Ok(MuseWaveformPlan {sample_rate:source.sampling_rate,samples_per_token:source.samples_per_token,
                start_text:"<|soft_audio_start|>",end_text:"<|soft_audio_end|>"})
        }).transpose()?;
        Ok(Self {
            image: source.image_processor,
            video: source.video_processor,
            image_only: false,
            waveform,
        })
    }

    /// Parses still-image and optional waveform policy from portable GGUF metadata.
    pub fn from_gguf_metadata(
        metadata: &HashMap<String, MetadataValue>,
    ) -> Result<Self, ProcessorPlanError> {
        let image = MuseVisualSource {
            frame_timestamp_format: MuseTimestampPolicy::Tenths,
            do_resize: true,
            do_rescale: true,
            rescale_factor: default_muse_rescale(),
            do_normalize: true,
            image_mean: metadata_rgb(metadata, "clip.vision.image_mean")?,
            image_std: metadata_rgb(metadata, "clip.vision.image_std")?,
            patch_size: required_metadata_usize(
                metadata,
                "clip.vision.patch_size",
                "Muse-Glimmer",
            )?,
            temporal_patch_size: 1,
            merge_size: required_metadata_usize(
                metadata,
                "clip.vision.spatial_merge_size",
                "Muse-Glimmer",
            )?,
            max_image_tokens: default_muse_image_tokens(),
            max_video_frame_tokens: default_muse_video_tokens(),
            num_frames: default_muse_video_frames(),
            fps: default_muse_video_fps(),
            do_sample_frames: true,
            resample: default_muse_lanczos(),
        };
        validate_muse(&image, "image")?;
        let waveform = match metadata.get("clip.has_audio_encoder") {
            Some(MetadataValue::Bool(true)) => {
                let width = required_metadata_usize(metadata, "clip.audio.projection_dim", "Muse")?;
                let audio = crate::muse::AudioConfig::from_gguf_metadata(
                    metadata,
                    i32::try_from(width)
                        .map_err(|_| invalid("Muse audio projection exceeds i32"))?,
                )
                .map_err(|error| invalid(error.to_string()))?;
                let cadence = audio
                    .samples_per_token()
                    .map_err(|error| invalid(error.to_string()))?;
                if cadence != 1920 {
                    return Err(invalid(
                        "Muse waveform projector requires 1,920 samples per token",
                    ));
                }
                Some(MuseWaveformPlan {
                    sample_rate: 24000,
                    samples_per_token: 1920,
                    start_text: "<|soft_audio_start|>",
                    end_text: "<|soft_audio_end|>",
                })
            }
            Some(MetadataValue::Bool(false)) | None => None,
            _ => return Err(invalid("clip.has_audio_encoder must be a boolean")),
        };

        Ok(Self {
            video: image.clone(),
            image,
            image_only: true,
            waveform,
        })
    }

    /// Returns the exact waveform policy when the selected asset includes it.
    /// Weight-source coverage is checked separately during artifact preparation.
    pub const fn waveform(&self) -> Option<MuseWaveformPlan> {
        self.waveform
    }

    /// Derives image framing, transform, and patch policy.
    pub fn image(&self, height: usize, width: usize) -> Result<MuseImagePlan, ProcessorPlanError> {
        let transform = muse_transform(&self.image, height, width, self.image.max_image_tokens)?;
        Ok(MuseImagePlan {
            start_text: "<|image_start|>",
            end_text: "<|image_end|>",
            transform,
            patches: muse_patches(&self.image),
        })
    }

    /// Derives video sampling, framing, transform, and patch policy.
    pub fn video(
        &self,
        total_frames: usize,
        height: usize,
        width: usize,
        source_fps: Option<f64>,
        sampling: VideoSampling,
    ) -> Result<MuseVideoPlan, ProcessorPlanError> {
        if self.image_only {
            return Err(invalid(
                "the official Muse-Glimmer GGUF projector is image-only because its temporal patch weights are collapsed",
            ));
        }
        let source_fps = source_fps.unwrap_or(24.0);
        validate_fps(source_fps, "Muse-Glimmer video source FPS")?;
        let requested = match sampling {
            VideoSampling::ProcessorDefault if self.video.do_sample_frames => {
                ((total_frames as f64 * self.video.fps / source_fps) as usize)
                    .min(self.video.num_frames)
                    .min(total_frames)
            }
            VideoSampling::ProcessorDefault | VideoSampling::All => total_frames,
            VideoSampling::Fps(fps) => {
                validate_fps(fps, "Muse-Glimmer target FPS")?;
                ((total_frames as f64 * fps / source_fps) as usize)
                    .min(self.video.num_frames)
                    .min(total_frames)
            }
            VideoSampling::FrameCount(count) => count.min(total_frames),
        };
        let requested = requested.max(self.video.temporal_patch_size)
            / self.video.temporal_patch_size
            * self.video.temporal_patch_size;
        let mut indices = uniform_sample_indices(total_frames, requested.min(total_frames).max(1))?;
        let unpadded = indices.clone();
        pad_frame_indices(&mut indices, self.video.temporal_patch_size)?;
        let group_count = indices.len() / self.video.temporal_patch_size;
        let groups = indices
            .chunks_exact(self.video.temporal_patch_size)
            .enumerate()
            .map(|(group, chunk)| {
                let source_index = unpadded
                    .get(group * self.video.temporal_patch_size)
                    .copied()
                    .or_else(|| unpadded.last().copied())
                    .unwrap_or(0);
                MuseVideoGroupPlan {
                    source_indices: chunk.to_vec(),
                    timestamp_text: self
                        .video
                        .frame_timestamp_format
                        .render(source_index as f64 / source_fps),
                    boundary_text: if group + 1 == group_count {
                        "<|vid_end|>"
                    } else {
                        "<|vid_frame_separator|>"
                    },
                }
            })
            .collect();
        Ok(MuseVideoPlan {
            start_text: "<|vid_start|>",
            transform: muse_transform(
                &self.video,
                height,
                width,
                self.video.max_video_frame_tokens,
            )?,
            patches: muse_patches(&self.video),
            groups,
        })
    }
}

fn validate_muse(source: &MuseVisualSource, kind: &str) -> Result<(), ProcessorPlanError> {
    if source.patch_size == 0
        || source.temporal_patch_size == 0
        || source.merge_size == 0
        || source.max_image_tokens == 0
        || source.max_video_frame_tokens == 0
        || source.num_frames == 0
        || !source.fps.is_finite()
        || source.fps <= 0.0
    {
        return Err(invalid(format!(
            "Muse-Glimmer {kind} processor dimensions, rates, and token limits must be positive"
        )));
    }
    if source.resample != default_muse_lanczos() {
        return Err(invalid(format!(
            "Muse-Glimmer {kind} processor requires Lanczos resample mode 1, got {}",
            source.resample
        )));
    }
    Ok(())
}

fn muse_patches(source: &MuseVisualSource) -> MusePatchPlan {
    MusePatchPlan {
        patch_size: source.patch_size,
        temporal_patch_size: source.temporal_patch_size,
        merge_size: source.merge_size,
    }
}

fn muse_transform(
    source: &MuseVisualSource,
    height: usize,
    width: usize,
    max_tokens: usize,
) -> Result<RgbTransformPlan, ProcessorPlanError> {
    let patch_multiple = source
        .patch_size
        .checked_mul(source.merge_size)
        .ok_or_else(|| invalid("Muse-Glimmer resize multiple overflow"))?;
    let (target_height, target_width) =
        muse_smart_resize(height, width, patch_multiple, max_tokens)?;
    Ok(RgbTransformPlan {
        height: if source.do_resize {
            target_height
        } else {
            height
        },
        width: if source.do_resize {
            target_width
        } else {
            width
        },
        resample: RgbResample::Lanczos3,
        rescale: Rgb8Rescale::Multiply(if source.do_rescale {
            source.rescale_factor
        } else {
            1.0
        }),
        mean: if source.do_normalize {
            source.image_mean
        } else {
            [0.0; 3]
        },
        std: if source.do_normalize {
            source.image_std
        } else {
            [1.0; 3]
        },
    })
}

fn muse_smart_resize(
    height: usize,
    width: usize,
    patch_size: usize,
    max_tokens: usize,
) -> Result<(usize, usize), ProcessorPlanError> {
    if height == 0 || width == 0 || patch_size == 0 || max_tokens == 0 {
        return Err(invalid(
            "Muse-Glimmer smart resize requires positive dimensions",
        ));
    }
    let mut ideal_h = height as f64 / patch_size as f64;
    let mut ideal_w = width as f64 / patch_size as f64;
    let ratio = ideal_w / ideal_h;
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let mut candidates = Vec::new();
    for h in [ideal_h.floor() as usize, ideal_h.ceil() as usize] {
        for w in [ideal_w.floor() as usize, ideal_w.ceil() as usize] {
            if h > 0 && w > 0 && h.saturating_mul(w) <= max_tokens && !candidates.contains(&(h, w))
            {
                candidates.push((h, w));
            }
        }
    }
    if candidates.is_empty() {
        candidates.push((
            ideal_h.round().max(1.0) as usize,
            ideal_w.round().max(1.0) as usize,
        ));
    }
    let source_ratio = height as f64 / width as f64;
    let (grid_h, grid_w) = candidates
        .into_iter()
        .min_by(|left, right| {
            let left_error = (left.0 as f64 / left.1 as f64 - source_ratio).abs();
            let right_error = (right.0 as f64 / right.1 as f64 - source_ratio).abs();
            left_error.total_cmp(&right_error)
        })
        .expect("candidate list is non-empty");
    Ok((grid_h * patch_size, grid_w * patch_size))
}

fn required_metadata_usize(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
    family: &str,
) -> Result<usize, ProcessorPlanError> {
    optional_metadata_usize(metadata, key)?
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            invalid(format!(
                "{family} projector GGUF requires positive integer metadata {key:?}"
            ))
        })
}

fn metadata_rgb(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<[f32; 3], ProcessorPlanError> {
    let values = match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::Float32(values))) => values,
        _ => {
            return Err(invalid(format!(
                "Muse-Glimmer projector GGUF requires three Float32 values in {key:?}"
            )));
        }
    };
    values.as_slice().try_into().map_err(|_| {
        invalid(format!(
            "Muse-Glimmer projector GGUF requires three Float32 values in {key:?}"
        ))
    })
}
