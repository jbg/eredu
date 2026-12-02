//! Portable declarations for the packed Inkling 2 looped checkpoint.

mod artifact;
pub(crate) use artifact::{safetensors_source_keys, DECODER_SOURCE_ROLE, EXPERT_SOURCE_ROLE};
pub(crate) use dspark::TARGET_HEAD;
mod assistant;
pub use artifact::{AdmittedSafetensors, PreparedDecoder, PreparedSafetensors, SafetensorsError};
pub(crate) use assistant::{decoder_input_capture, FINAL_NORMALIZED_CAPTURE};
pub use assistant::{
    DsparkAssistantGeometry, DsparkAssistantModule, DsparkDraftState, DsparkTargetProfile,
    DsparkTargetState, Inkling2DsparkAssistant,
};
mod attention;
mod dspark;
pub use dspark::{Dspark, DsparkCommitted, DsparkProposal};
mod component;
pub use attention::DecoderAttention;
mod expert;
pub use expert::PreparedExpertBank;
mod forward;
mod kernel;
mod routed;
pub(crate) use component::routed_requirements;
pub use routed::BoundInkling2RoutedText;
mod vision;
pub use forward::{
    DecoderBranch, DecoderChunk, DecoderReadout, DecoderStep, Inkling2PipelineBoundary,
    Inkling2PipelineBoundarySchema, MessageController, ResidualBlockWeights,
};
pub(crate) use kernel::{
    composite_requirements, prepare_composite, prepare_routed_text, prepare_selected_partition,
};
pub use kernel::{PreparedInkling2PipelineStage, TextComponent, TextKernel};
mod gguf;
mod image_processor;
pub(crate) use gguf::prepare_projector as prepare_gguf_projector;
pub use gguf::{
    gguf_projector_plan, gguf_target_plan, AdmittedGguf, GgufArtifactError, GgufDecoderConfig,
    PreparedGguf,
};
pub(crate) use image_processor::Inkling2ProcessorPlan;

use std::collections::{BTreeMap, BTreeSet};

use oi_kit_inference_checkpoint::{
    mxfp8::MxFp8MatrixFormat,
    nvfp4::NvFp4MatrixFormat,
    schema::{
        AlternativeLayoutGroup, CatalogPolicy, CheckpointPlanError, LayoutVariant,
        SafetensorsCheckpointPlan, SafetensorsTensorConstraint, StoredDtypeConstraint,
    },
    StoredDtype,
};
use serde::Deserialize;
use serde_json::Value;

use crate::decoder::repeated::RepeatedDecoderSchedule;

/// An invalid or incompatible Inkling 2 looped source declaration.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    /// An official configuration field has a missing or invalid value type.
    #[error("invalid Inkling 2 checkpoint configuration: {0}")]
    Json(#[from] serde_json::Error),
    /// Configuration geometry or grouped expert metadata disagrees.
    #[error("invalid Inkling 2 checkpoint layout: {0}")]
    Layout(String),
    /// The tensor constraints are not a valid exact checkpoint plan.
    #[error(transparent)]
    Plan(#[from] CheckpointPlanError),
}

/// Typed geometry of an Inkling 2 looped multimodal checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    model_type: String,
    text_config: Text,
    vision_config: Vision,
    mtp_config: Option<Draft>,
    #[serde(default = "default_image_token_id")]
    image_token_id: u32,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub(crate) struct Text {
    #[serde(skip)]
    arithmetic: DecoderArithmetic,
    model_type: String,
    pub(crate) hidden_size: usize,
    pub(crate) model_max_length: Option<u64>,
    pub(crate) vocab_size: usize,
    pub(crate) unpadded_vocab_size: usize,
    final_logit_softcapping: f32,
    num_hidden_layers: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) swa_num_attention_heads: usize,
    pub(crate) swa_num_key_value_heads: usize,
    pub(crate) swa_head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: i32,
    use_value_norm_no_gamma: bool,
    q_bias: bool,
    o_bias: bool,
    pub(crate) local_layer_ids: Vec<usize>,
    pub(crate) sliding_window_size: usize,
    sconv_kernel_size: usize,
    rms_norm_eps: f32,
    n_layers_per_attn_res_block: usize,
    attn_res_normalize_values: Option<bool>,
    pub(crate) n_routed_experts: usize,
    pub(crate) num_experts_per_tok: usize,
    n_shared_experts: usize,
    intermediate_size: usize,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    route_scale: f32,
    scoring_func: Option<String>,
    use_gate_bias: bool,
    loop_config: Loop,
    #[serde(
        skip_deserializing,
        skip_serializing_if = "std::collections::BTreeSet::is_empty"
    )]
    q8_input_projections: std::collections::BTreeSet<String>,
    #[serde(skip)]
    packed_projections: std::collections::BTreeMap<String, oi_kit_inference_gguf::Endian>,
    #[serde(skip)]
    packed_expert_projections:
        std::collections::BTreeMap<String, oi_kit_inference_checkpoint::LinearFormat>,
    #[serde(skip)]
    direct_nvfp4_experts: bool,
}

/// Decoder activation and reduction policy selected from the admitted
/// embedding normalization gain encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DecoderArithmetic {
    #[default]
    Bfloat16,
    OrderedFloat32,
}

impl DecoderArithmetic {
    pub(crate) fn from_gain(
        dtype: &oi_kit_inference_checkpoint::StoredDtype,
    ) -> Result<Self, CheckpointError> {
        use oi_kit_inference_checkpoint::StoredDtype;
        match dtype {
            StoredDtype::BF16 => Ok(Self::Bfloat16),
            StoredDtype::F16 | StoredDtype::F32 => Ok(Self::OrderedFloat32),
            dtype => Err(layout(format!(
                "invalid Inkling 2 normalization gain dtype {dtype:?}"
            ))),
        }
    }

    pub(crate) const fn activation(self) -> oi_kit_inference_nn::TensorElementType {
        match self {
            Self::Bfloat16 => oi_kit_inference_nn::TensorElementType::Bf16,
            Self::OrderedFloat32 => oi_kit_inference_nn::TensorElementType::F32,
        }
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
struct Loop {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    #[serde(default)]
    is_varloop: bool,
}

pub(crate) fn prompt_cache_fingerprint(text: &Text) -> String {
    oi_kit_inference_core::cache::derive_prompt_cache_architecture_fingerprint(
        "inkling2_loop",
        [
            (
                "text",
                serde_json::to_string(text).expect("serializable text configuration"),
            ),
            (
                "arithmetic_revision",
                match text.arithmetic {
                    DecoderArithmetic::Bfloat16 => "bf16-2",
                    DecoderArithmetic::OrderedFloat32 => "ordered-f32-8",
                }
                .to_owned(),
            ),
        ],
    )
}

#[derive(Debug, Clone, Deserialize)]
struct Vision {
    #[serde(skip)]
    q8_input_projections: BTreeSet<String>,
    #[serde(skip)]
    packed_projections: gguf::PackedProjectorProjections,
    model_type: String,
    text_hidden_size: usize,
    native_patch_size: usize,
    adapter_merge_size: usize,
    projection_hidden_dim: usize,
    projector_bias: bool,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    mlp_ratio: f64,
    posemb_grid_size: usize,
    layer_norm_eps: f32,
    #[serde(default)]
    rope_parameters: Option<VisionRope>,
    #[serde(default)]
    hidden_act: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct VisionRope {
    rope_type: String,
    rope_theta: f32,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
struct Draft {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    q_bias: bool,
    o_bias: bool,
    block_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: usize,
    local_layer_ids: Vec<usize>,
    sliding_window_size: usize,
    markov_rank: usize,
    markov_head_type: String,
    target_layer_ids: Vec<usize>,
}

#[derive(Deserialize)]
struct Quantization {
    quant_method: String,
    model: ParameterGroups,
}

#[derive(Deserialize)]
struct ParameterGroups {
    parameter_groups: Vec<ParameterGroup>,
}

#[derive(Deserialize)]
struct ParameterGroup {
    weight_transform: String,
    weight_scale_format: Option<String>,
    tensors: Vec<String>,
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertEncoding {
    NvFp4WithAmax,
    MxFp8,
}

/// Declares the exact packed target SafeTensors layout, including image weights.
///
/// The publisher's quantization manifest selects each physical expert encoding. The
/// tensor catalog contains physical blocks once even when execution revisits them.
pub fn safetensors_plan(
    config: Value,
    quantization: Value,
) -> Result<SafetensorsCheckpointPlan, CheckpointError> {
    let config: Config = serde_json::from_value(config)?;
    target_plan(&config, quantization)
}

pub(crate) fn target_plan(
    config: &Config,
    quantization: Value,
) -> Result<SafetensorsCheckpointPlan, CheckpointError> {
    let quantization: Quantization = serde_json::from_value(quantization)?;
    if quantization.quant_method != "inkling2" {
        return Err(layout(
            "expected Inkling 2 looped configuration and quantization metadata",
        ));
    }
    let mut experts = BTreeMap::new();
    for group in quantization.model.parameter_groups {
        let encoding = match group.weight_transform.as_str() {
            "cast" => continue,
            "nvfp4_nearest" if group.weight_scale_format.as_deref() == Some("amax_denominator") => {
                ExpertEncoding::NvFp4WithAmax
            }
            "mxfp8_nearest" => ExpertEncoding::MxFp8,
            other => return Err(layout(format!("unsupported weight transform {other:?}"))),
        };
        for tensor in group.tensors {
            if experts.insert(tensor.clone(), encoding).is_some() {
                return Err(layout(format!("duplicate expert encoding for {tensor}")));
            }
        }
    }
    let plan = config.checkpoint(Some(&mut experts))?;
    if let Some((extra, _)) = experts.first_key_value() {
        return Err(layout(format!("unexpected packed tensor {extra}")));
    }
    Ok(plan)
}

impl Config {
    pub(crate) fn resolve_decoder_arithmetic(
        &mut self,
        catalog: &impl oi_kit_inference_checkpoint::validation::SafetensorsCatalog,
    ) -> Result<(), CheckpointError> {
        let gain = catalog
            .metadata("model.llm.embed_norm.weight")
            .map_err(layout)?;
        let text = &mut self.text_config;
        text.arithmetic = DecoderArithmetic::from_gain(&gain.stored_dtype)?;
        for physical in 0..text.num_hidden_layers {
            for projection in ["w13", "w2"] {
                let weight = text.expert_projection_name(physical, projection);
                if text.arithmetic == DecoderArithmetic::Bfloat16
                    && catalog.metadata(&weight).map_err(layout)?.stored_dtype
                        == oi_kit_inference_checkpoint::StoredDtype::U8
                {
                    text.packed_expert_projections
                        .insert(weight, oi_kit_inference_checkpoint::LinearFormat::NvFp4);
                }
            }
        }
        Ok(())
    }
    pub(crate) fn select_expert_representation(
        &mut self,
        support: Option<&dyn oi_kit_inference_runtime::ReplicatedTextMechanismSupport>,
    ) -> bool {
        use oi_kit_inference_checkpoint::{
            lowering::WeightLoweringDescriptor, LinearFormat, SourceTensorEncoding, StoredDtype,
        };
        let text = &mut self.text_config;
        let direct = text
            .packed_expert_projections
            .values()
            .any(|format| *format == LinearFormat::NvFp4)
            && support.is_some_and(|support| {
                let prefers = |rows, columns: usize| {
                    WeightLoweringDescriptor::new(
                        SourceTensorEncoding::RecipeOutput(StoredDtype::U32),
                        LinearFormat::NvFp4,
                        vec![text.n_routed_experts, rows, columns / 8],
                        vec![text.n_routed_experts, rows, columns],
                        Some(2),
                    )
                    .is_ok_and(|bank| support.prefers_original_encoding(&bank))
                };
                text.intermediate_size
                    .checked_mul(2)
                    .is_some_and(|rows| prefers(rows, text.hidden_size))
                    && prefers(text.hidden_size, text.intermediate_size)
            });
        let changed = direct != text.direct_nvfp4_experts;
        text.direct_nvfp4_experts = direct;
        changed
    }

    pub(crate) fn text(&self) -> &Text {
        &self.text_config
    }

    pub(crate) fn from_value(value: &Value) -> Result<Self, CheckpointError> {
        Ok(serde_json::from_value(value.clone())?)
    }

    pub(crate) fn checkpoint(
        &self,
        experts: Option<&mut BTreeMap<String, ExpertEncoding>>,
    ) -> Result<SafetensorsCheckpointPlan, CheckpointError> {
        let text = &self.text_config;
        if self.model_type != "inkling2_loop" || text.model_type != "inkling2_loop_text" {
            return Err(layout(
                "expected Inkling 2 looped model and text configuration",
            ));
        }
        if self.image_token_id as usize >= self.text_config.unpadded_vocab_size {
            return Err(layout("image token is outside the target vocabulary"));
        }
        let mut tensors = Vec::new();
        let mut layouts = Vec::new();
        declare_text(text, experts, &mut tensors, &mut layouts)?;
        declare_vision(&self.vision_config, text.hidden_size, &mut tensors)?;
        Ok(SafetensorsCheckpointPlan::new(
            "inkling2_loop.safetensors.target",
            tensors,
            layouts,
            CatalogPolicy::strict(),
        )?)
    }
}

/// Declares the separate DSpark SafeTensors file when the target config names it.
pub fn safetensors_draft_plan(
    config: Value,
) -> Result<Option<SafetensorsCheckpointPlan>, CheckpointError> {
    let config: Config = serde_json::from_value(config)?;
    draft_plan(&config)
}

pub(crate) fn draft_plan(
    config: &Config,
) -> Result<Option<SafetensorsCheckpointPlan>, CheckpointError> {
    let text = &config.text_config;
    if config.model_type != "inkling2_loop" || text.model_type != "inkling2_loop_text" {
        return Err(layout("expected an Inkling 2 looped draft configuration"));
    }
    let Some(draft) = &config.mtp_config else {
        return Ok(None);
    };
    let visits = text.schedule()?.logical_count();
    let taps = &draft.target_layer_ids;
    if draft.hidden_size != text.hidden_size
        || draft.num_hidden_layers == 0
        || draft.num_key_value_heads == 0
        || draft.num_attention_heads == 0
        || draft.head_dim == 0
        || draft.head_dim % 2 != 0
        || draft.block_size < 2
        || draft.block_size > draft.max_position_embeddings
        || draft.markov_rank == 0
        || !draft.rms_norm_eps.is_finite()
        || draft.rms_norm_eps <= 0.0
        || !draft.rope_theta.is_finite()
        || draft.rope_theta <= 0.0
        || draft.sliding_window_size == 0
        || draft
            .local_layer_ids
            .iter()
            .any(|&layer| layer >= draft.num_hidden_layers)
        || draft
            .local_layer_ids
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            != draft.local_layer_ids.len()
        || draft.num_attention_heads % draft.num_key_value_heads != 0
        || draft.q_bias
        || draft.o_bias
        || draft.markov_head_type != "rnn_hidden"
        || taps.is_empty()
        || taps.windows(2).any(|pair| pair[0] >= pair[1])
        || taps.last().is_some_and(|&last| last > visits)
    {
        return Err(layout("incompatible DSpark geometry or target taps"));
    }
    let width = draft.hidden_size;
    let rank = draft.markov_rank;
    let q = product(draft.num_attention_heads, draft.head_dim)?;
    let kv = product(draft.num_key_value_heads, draft.head_dim)?;
    let gates = product(3, rank)?;
    let recurrent_input = product(
        2,
        width
            .checked_add(rank)
            .ok_or_else(|| layout("DSpark recurrent input width overflow"))?,
    )?;
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize]| {
        tensor(&mut tensors, name, shape, StoredDtype::BF16);
    };
    let fusion_rows = draft
        .num_hidden_layers
        .checked_add(1)
        .ok_or_else(|| layout("DSpark fusion row count overflow"))?;
    add("fuse_weight", &[fusion_rows, taps.len()]);
    add("mask_embed", &[width]);
    add("norm.weight", &[width]);
    add("markov_head.dflare_norm.weight", &[width]);
    add("markov_head.hidden_out.bias", &[width]);
    add("markov_head.hidden_out.weight", &[width, rank]);
    add("markov_head.markov_w1.weight", &[text.vocab_size, rank]);
    add("markov_head.rnn_proj.bias", &[gates]);
    add("markov_head.rnn_proj.weight", &[gates, recurrent_input]);
    for index in 0..draft.num_hidden_layers {
        let root = format!("layers.{index}");
        for norm in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
            add(&format!("{root}.{norm}.weight"), &[width]);
        }
        for norm in ["q_norm", "k_norm", "k_norm_ctx"] {
            add(
                &format!("{root}.self_attn.{norm}.weight"),
                &[draft.head_dim],
            );
        }
        add(&format!("{root}.self_attn.q_proj.weight"), &[q, width]);
        add(&format!("{root}.self_attn.o_proj.weight"), &[width, q]);
        for proj in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
            add(&format!("{root}.self_attn.{proj}.weight"), &[kv, width]);
        }
        for proj in ["gate_proj", "up_proj"] {
            add(
                &format!("{root}.mlp.{proj}.weight"),
                &[draft.intermediate_size, width],
            );
        }
        add(
            &format!("{root}.mlp.down_proj.weight"),
            &[width, draft.intermediate_size],
        );
    }
    Ok(Some(SafetensorsCheckpointPlan::new(
        "inkling2_loop.safetensors.dspark",
        tensors,
        vec![],
        CatalogPolicy::strict(),
    )?))
}

impl Text {
    pub(crate) fn workspace_geometry(
        &self,
    ) -> Result<
        oi_kit_inference_runtime::memory_estimation::WorkspaceGeometry,
        oi_kit_inference_core::CapabilityError,
    > {
        use oi_kit_inference_runtime::memory_estimation::{
            RelativeRoutingWorkspace, WorkspaceGeometry,
        };
        let visits = self
            .schedule()
            .map_err(|error| {
                oi_kit_inference_core::CapabilityError::Observation(error.to_string())
            })?
            .logical_count();
        let width = |heads: usize, dim: usize| {
            (heads as u64).checked_mul(dim as u64).ok_or(
                oi_kit_inference_core::CapabilityError::ArithmeticOverflow {
                    operation: "relative attention feature width",
                },
            )
        };
        Ok(WorkspaceGeometry {
            hidden_size: self.hidden_size as u64,
            intermediate_size: self.intermediate_size as u64,
            query_width: width(self.num_attention_heads, self.head_dim)?
                .max(width(self.swa_num_attention_heads, self.swa_head_dim)?),
            key_value_width: width(self.num_key_value_heads, self.head_dim)?
                .max(width(self.swa_num_key_value_heads, self.swa_head_dim)?),
            query_heads: self.num_attention_heads.max(self.swa_num_attention_heads) as u64,
            vocabulary_size: self.vocab_size as u64,
            relative_routing: Some(RelativeRoutingWorkspace {
                profile_extent: self.rel_extent as u64,
                relative_width: self.d_rel as u64,
                expert_count: self.n_routed_experts as u64,
                routes: self.num_experts_per_tok as u64,
                kernel_size: self.sconv_kernel_size as u64,
                residual_rows: visits.div_ceil(self.n_layers_per_attn_res_block) as u64 + 1,
            }),
            input_score_attention: None,
            mixed_precision_parameter_bytes: None,
            gated_convolution: None,
        })
    }

    /// The full-width dot order is required by BF16 and by the ordered packed
    /// expert kernels. Cutting their reduction dimension changes rounding
    /// before subsequent routing and activation quantization.
    pub(crate) fn partitions_expert_intermediate(&self) -> bool {
        self.arithmetic == DecoderArithmetic::OrderedFloat32
            && !self.packed_expert_projections.values().any(|format| {
                matches!(
                    format,
                    oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                        ggml_type: oi_kit_inference_gguf::GgmlType::IQ4NL
                            | oi_kit_inference_gguf::GgmlType::Q8_0,
                        ..
                    }
                )
            })
    }

    pub(crate) fn expert_tensor_partitions(&self, tensor_ranks: usize) -> usize {
        if self.partitions_expert_intermediate() {
            tensor_ranks
        } else {
            1
        }
    }

    pub(crate) const fn arithmetic(&self) -> DecoderArithmetic {
        self.arithmetic
    }
    pub(crate) fn schedule(&self) -> Result<RepeatedDecoderSchedule, CheckpointError> {
        let repeat = &self.loop_config;
        if repeat.is_varloop {
            return Err(layout(
                "expected a fixed repeat count for Inkling 2 looped execution",
            ));
        }
        let block = self.n_layers_per_attn_res_block;
        if block == 0
            || repeat.core_start == 0
            || !repeat.core_start.is_multiple_of(block)
            || !repeat.core_end.is_multiple_of(block)
            || repeat.num_passes < 2
            || repeat.gate_rank == 0
        {
            return Err(layout(
                "Inkling 2 repeated layers must align to residual blocks",
            ));
        }
        RepeatedDecoderSchedule::new(
            self.num_hidden_layers,
            repeat.core_start..repeat.core_end,
            repeat.num_passes,
        )
        .map_err(layout)
    }
}

fn declare_text(
    text: &Text,
    mut experts: Option<&mut BTreeMap<String, ExpertEncoding>>,
    tensors: &mut Vec<SafetensorsTensorConstraint>,
    layouts: &mut Vec<AlternativeLayoutGroup<SafetensorsTensorConstraint>>,
) -> Result<(), CheckpointError> {
    let repeat = &text.loop_config;
    let schedule = text.schedule()?;
    let layers = schedule.physical_count();
    let local: BTreeSet<_> = text.local_layer_ids.iter().copied().collect();
    if text.q_bias
        || text.o_bias
        || text.n_shared_experts != 0
        || text.unpadded_vocab_size == 0
        || text.unpadded_vocab_size > text.vocab_size
        || !text.final_logit_softcapping.is_finite()
        || text.final_logit_softcapping <= 0.0
        || text.num_experts_per_tok == 0
        || text.num_experts_per_tok > text.n_routed_experts
        || text.n_layers_per_attn_res_block == 0
        || text.attn_res_normalize_values == Some(false)
        || text.sconv_kernel_size < 2
        || !text.rms_norm_eps.is_finite()
        || text.rms_norm_eps <= 0.0
        || !text.qk_l2_clip_threshold.is_finite()
        || text.qk_l2_clip_threshold <= 0.0
        || !text.rel_l2_clip_threshold.is_finite()
        || text.rel_l2_clip_threshold <= 0.0
        || !text.log_scaling_alpha.is_finite()
        || text.log_scaling_n_floor <= 0
        || !text.use_value_norm_no_gamma
        || !text.mlp_gate_softcap.is_finite()
        || text.mlp_gate_softcap <= 0.0
        || !text.mlp_up_softcap.is_finite()
        || text.mlp_up_softcap <= 0.0
        || !text.route_scale.is_finite()
        || text.route_scale <= 0.0
        || !matches!(text.scoring_func.as_deref(), None | Some("sigmoid"))
        || (!local.is_empty() && text.sliding_window_size == 0)
        || local.len() != text.local_layer_ids.len()
        || local.last().is_some_and(|&last| last >= layers)
    {
        return Err(layout("incompatible text geometry"));
    }
    let width = text.hidden_size;
    let conv = text.sconv_kernel_size;
    let mut text_tensor = |name: &str, shape: &[usize], dtype: StoredDtype| {
        tensor(tensors, format!("model.llm.{name}"), shape, dtype);
    };
    use StoredDtype::{BF16, F32};
    text_tensor("embed.weight", &[text.vocab_size, width], BF16);
    text_tensor("unembed.weight", &[text.vocab_size, width], BF16);
    text_tensor("embed_norm.weight", &[width], BF16);
    text_tensor("norm.weight", &[width], BF16);
    text_tensor("attn_res.output_query", &[width], F32);
    let messages = product(2, schedule.repeated_range().len())?;
    for query in ["queries", "kv_queries"] {
        text_tensor(
            &format!("middle_cycle_cross_pass_{query}"),
            &[messages, width],
            F32,
        );
    }
    for physical in 0..layers {
        let sliding = local.contains(&physical);
        let (heads, kv_heads, head_dim) = if sliding {
            (
                text.swa_num_attention_heads,
                text.swa_num_key_value_heads,
                text.swa_head_dim,
            )
        } else {
            (
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim,
            )
        };
        if kv_heads == 0 || heads == 0 || heads % kv_heads != 0 {
            return Err(layout("incompatible grouped attention heads"));
        }
        let q = product(heads, head_dim)?;
        let kv = product(kv_heads, head_dim)?;
        let relative = product(heads, text.d_rel)?;
        let root = format!("model.llm.layers.{physical}");
        for (name, shape) in [
            ("attn.wq_du.weight", vec![q, width]),
            ("attn.wk_dv.weight", vec![kv, width]),
            ("attn.wv_dv.weight", vec![kv, width]),
            ("attn.wo_ud.weight", vec![width, q]),
            ("attn.wr_du.weight", vec![relative, width]),
            ("attn.q_l2_clip.scale", vec![heads, head_dim]),
            ("attn.rel_l2_clip.scale", vec![heads, text.d_rel]),
            (
                "attn.rel_logits_proj.proj",
                vec![
                    text.d_rel,
                    if sliding {
                        text.sliding_window_size
                    } else {
                        text.rel_extent
                    },
                ],
            ),
            ("attn.attn_sink_proj.weight", vec![heads, width]),
            ("attn.gate_attn.weight", vec![q, width]),
            ("attn_sconv.weight", vec![width, 1, conv]),
            ("mlp_sconv.weight", vec![width, 1, conv]),
            ("mlp_norm.weight", vec![width]),
            ("mlp.gate.weight", vec![text.n_routed_experts, width]),
        ] {
            tensor(tensors, format!("{root}.{name}"), &shape, BF16);
        }
        for projection in ["k", "v"] {
            let key = format!("{root}.attn.{projection}_sconv");
            if sliding {
                tensor(tensors, format!("{key}.weight"), &[kv, 1, conv], BF16);
            } else {
                tensor(tensors, format!("{key}.static_w"), &[conv, kv], BF16);
                tensor(
                    tensors,
                    format!("{key}.weight_proj"),
                    &[product(kv_heads, conv)?, width],
                    BF16,
                );
            }
        }
        if sliding {
            tensor(tensors, format!("{root}.attn_norm.weight"), &[width], BF16);
        } else {
            for projection in ["q", "k", "v"] {
                tensor(
                    tensors,
                    format!("{root}.{projection}_input_norm.weight"),
                    &[width],
                    BF16,
                );
            }
        }
        if text.use_gate_bias {
            tensor(
                tensors,
                format!("{root}.mlp.gate.bias"),
                &[text.n_routed_experts],
                F32,
            );
        }
        if schedule.repeated_range().contains(&physical) {
            for gate in ["attn", "k", "v", "mlp"] {
                let path = format!("{root}.controllers.{gate}");
                tensor(
                    tensors,
                    format!("{path}.down_weight"),
                    &[repeat.gate_rank, product(2, width)?],
                    BF16,
                );
                for direction in ["forget", "gain"] {
                    tensor(
                        tensors,
                        format!("{path}.{direction}_weight"),
                        &[width, repeat.gate_rank],
                        BF16,
                    );
                }
            }
        }
        if physical > 0 {
            let shape = if sliding { vec![width] } else { vec![3, width] };
            tensor(
                tensors,
                format!("model.llm.attn_res.attn_queries.{}", physical - 1),
                &shape,
                F32,
            );
        }
        tensor(
            tensors,
            format!("model.llm.attn_res.mlp_queries.{physical}"),
            &[width],
            F32,
        );
        for (projection, rows, columns) in [
            ("w13", product(2, text.intermediate_size)?, width),
            ("w2", width, text.intermediate_size),
        ] {
            let name = format!("{root}.mlp.experts.{projection}_weight");
            if let Some(experts) = experts.as_deref_mut() {
                let encoding = experts
                    .remove(&name)
                    .ok_or_else(|| layout(format!("missing encoding for {name}")))?;
                declare_expert(
                    tensors,
                    &name,
                    text.n_routed_experts,
                    rows,
                    columns,
                    encoding,
                )?;
            } else {
                let mut variants = Vec::new();
                for (id, encoding) in [
                    ("mxfp8", ExpertEncoding::MxFp8),
                    ("nvfp4", ExpertEncoding::NvFp4WithAmax),
                ] {
                    let mut constraints = Vec::new();
                    declare_expert(
                        &mut constraints,
                        &name,
                        text.n_routed_experts,
                        rows,
                        columns,
                        encoding,
                    )?;
                    if matches!(encoding, ExpertEncoding::NvFp4WithAmax) {
                        tensors.extend(
                            constraints
                                .drain(..2)
                                .map(|constraint| constraint.optional()),
                        );
                    }
                    variants.push(LayoutVariant {
                        id: id.into(),
                        tensors: constraints,
                        discriminator_keys: vec![name.clone()],
                    });
                }
                layouts.push(AlternativeLayoutGroup {
                    id: name,
                    required: true,
                    variants,
                });
            }
        }
    }
    Ok(())
}

fn declare_expert(
    tensors: &mut Vec<SafetensorsTensorConstraint>,
    name: &str,
    count: usize,
    rows: usize,
    columns: usize,
    encoding: ExpertEncoding,
) -> Result<(), CheckpointError> {
    use StoredDtype::{F32, F8E4M3, U8};
    let (weight, weight_dtype, scale, scale_dtype) = match encoding {
        ExpertEncoding::NvFp4WithAmax => {
            let format =
                NvFp4MatrixFormat::new(rows, columns, 1).map_err(|e| layout(e.to_string()))?;
            tensor(tensors, format!("{name}_amax"), &[count], F32);
            tensor(
                tensors,
                format!("{name}_outer_scale_denominator"),
                &[1],
                F32,
            );
            (
                format.packed_shape(),
                U8,
                format.block_scale_shape(),
                F8E4M3,
            )
        }
        ExpertEncoding::MxFp8 => {
            let format =
                MxFp8MatrixFormat::new(rows, columns).map_err(|e| layout(e.to_string()))?;
            (format.weight_shape(), F8E4M3, format.scale_shape(), U8)
        }
    };
    tensor(tensors, name, &[count, weight[0], weight[1]], weight_dtype);
    tensor(
        tensors,
        format!("{name}_scale"),
        &[count, scale[0], scale[1]],
        scale_dtype,
    );
    Ok(())
}

fn declare_vision(
    vision: &Vision,
    text_width: usize,
    tensors: &mut Vec<SafetensorsTensorConstraint>,
) -> Result<(), CheckpointError> {
    let width = vision.hidden_size;
    let mlp = vision.mlp_ratio * width as f64;
    if vision.model_type != "inkling2_vision"
        || vision.text_hidden_size != text_width
        || vision.num_attention_heads == 0
        || !width.is_multiple_of(vision.num_attention_heads)
        || !(width / vision.num_attention_heads).is_multiple_of(4)
        || !vision.layer_norm_eps.is_finite()
        || vision.layer_norm_eps <= 0.0
        || !matches!(vision.hidden_act.as_deref(), None | Some("gelu"))
        || vision.rope_parameters.as_ref().is_some_and(|config| {
            config.rope_type != "axial"
                || !config.rope_theta.is_finite()
                || config.rope_theta <= 0.0
        })
        || vision.num_hidden_layers == 0
        || mlp <= 0.0
        || mlp > f64::from(i32::MAX)
        || mlp.fract() != 0.0
    {
        return Err(layout("incompatible vision geometry"));
    }
    let mut add = |name: &str, shape: &[usize]| {
        tensor(
            tensors,
            format!("model.visual.{name}"),
            shape,
            StoredDtype::BF16,
        );
    };
    let patch = product(vision.native_patch_size, vision.native_patch_size)?;
    let grid = product(vision.posemb_grid_size, vision.posemb_grid_size)?;
    add("backbone.embeddings.class_embedding", &[width]);
    add("backbone.embeddings.cls_position_embedding", &[width]);
    add(
        "backbone.embeddings.patch_embedding.weight",
        &[width, product(3, patch)?],
    );
    add("backbone.embeddings.position_embedding", &[grid, width]);
    add("backbone.ln_pre.bias", &[width]);
    add("backbone.ln_pre.weight", &[width]);
    for index in 0..vision.num_hidden_layers {
        let root = format!("backbone.layers.{index}");
        for norm in ["ln_1", "ln_2"] {
            add(&format!("{root}.{norm}.bias"), &[width]);
            add(&format!("{root}.{norm}.weight"), &[width]);
        }
        for scale in ["ls_1", "ls_2"] {
            add(&format!("{root}.{scale}.gamma"), &[width]);
        }
        for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(
                &format!("{root}.self_attn.{projection}.weight"),
                &[width, width],
            );
            add(&format!("{root}.self_attn.{projection}.bias"), &[width]);
        }
        add(&format!("{root}.mlp.c_fc.weight"), &[mlp as usize, width]);
        add(&format!("{root}.mlp.c_fc.bias"), &[mlp as usize]);
        add(&format!("{root}.mlp.c_proj.weight"), &[width, mlp as usize]);
        add(&format!("{root}.mlp.c_proj.bias"), &[width]);
    }
    let merge = product(vision.adapter_merge_size, vision.adapter_merge_size)?;
    let projector = vision.projection_hidden_dim;
    add("proj_in.weight", &[projector, product(width, merge)?]);
    add("proj_out.weight", &[text_width, projector]);
    if vision.projector_bias {
        add("proj_in.bias", &[projector]);
        add("proj_out.bias", &[text_width]);
    }
    Ok(())
}

fn tensor(
    plan: &mut Vec<SafetensorsTensorConstraint>,
    name: impl Into<String>,
    shape: &[usize],
    dtype: StoredDtype,
) {
    plan.push(SafetensorsTensorConstraint::required(
        name,
        shape.to_vec(),
        StoredDtypeConstraint::Exact(dtype),
    ));
}

fn product(lhs: usize, rhs: usize) -> Result<usize, CheckpointError> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| layout("tensor dimension overflow"))
}

fn default_image_token_id() -> u32 {
    200_054
}

fn layout(message: impl Into<String>) -> CheckpointError {
    CheckpointError::Layout(message.into())
}
