//! Physical target and vision companion layouts for the published GGUF format.

use std::{collections::BTreeMap, sync::Arc};

use oi_kit_inference_checkpoint::{
    gguf_store::GgufWeightStore,
    schema::{CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint},
    store::{PreparedCheckpointSource, SharedCheckpointSource, StoreError},
    validation::{resolve_gguf_plan, CheckpointValidation, ResolvedCheckpointPlan},
};
use oi_kit_inference_gguf::{
    Checkpoint, Endian, GgmlType, MetadataArray, MetadataValue, QuantizedTensorRepresentation,
};

use super::{
    artifact::DecoderLayout, layout, product, CheckpointError, DecoderArithmetic, Loop,
    PreparedDecoder, Text, Vision,
};

type Metadata = BTreeMap<String, MetadataValue>;

/// Normalized GGUF text geometry for the fixed-loop decoder.
#[derive(Debug, Clone)]
pub struct GgufDecoderConfig {
    text: Text,
    prepared: Arc<Checkpoint>,
}

impl GgufDecoderConfig {
    pub(crate) fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self, GgufArtifactError> {
        let mut text = admitted_decoder_config(checkpoint.metadata())?;
        let gain = checkpoint
            .tensors()
            .map(|tensor| tensor.descriptor())
            .find(|tensor| tensor.name == "token_embd_norm.weight")
            .ok_or_else(|| layout("missing Inkling 2 embedding normalization gain"))?;
        use oi_kit_inference_checkpoint::StoredDtype;
        let dtype = match gain.ggml_type {
            GgmlType::F16 => StoredDtype::F16,
            GgmlType::Bf16 => StoredDtype::BF16,
            GgmlType::F32 => StoredDtype::F32,
            encoding => {
                return Err(layout(format!(
                    "invalid Inkling 2 normalization gain encoding {encoding:?}"
                ))
                .into())
            }
        };
        text.arithmetic = DecoderArithmetic::from_gain(&dtype)?;
        text.q8_input_projections = checkpoint
            .tensors()
            .map(|tensor| tensor.descriptor())
            .filter(|tensor| matches!(tensor.ggml_type, GgmlType::Q8_0 | GgmlType::IQ4NL))
            .map(|tensor| tensor.name.clone())
            .collect();
        text.packed_projections = checkpoint
            .shards()
            .iter()
            .flat_map(|shard| {
                shard.tensors().iter().filter_map(|tensor| {
                    let tensor = tensor.descriptor();
                    (tensor.ggml_type == GgmlType::Q8_0
                        && (is_attention_projection(&tensor.name)
                            || (tensor.name == "output.weight"
                                && shard.endian() == Endian::Little)))
                        .then(|| (tensor.name.clone(), shard.endian()))
                })
            })
            .collect();
        text.packed_expert_projections = checkpoint
            .shards()
            .iter()
            .flat_map(|shard| {
                shard.tensors().iter().filter_map(|tensor| {
                    let tensor = tensor.descriptor();
                    (shard.endian() == Endian::Little
                        && matches!(tensor.ggml_type, GgmlType::IQ4NL | GgmlType::Q8_0)
                        && (tensor.name.ends_with(".ffn_gate_up_exps.weight")
                            || tensor.name.ends_with(".ffn_down_exps.weight")))
                    .then(|| {
                        (
                            tensor.name.clone(),
                            oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                                ggml_type: tensor.ggml_type,
                                endian: shard.endian(),
                            },
                        )
                    })
                })
            })
            .collect();
        let packed = text
            .packed_projections
            .keys()
            .chain(text.packed_expert_projections.keys());
        let prepared = checkpoint
            .clone()
            .into_tensor_representation(packed.cloned(), QuantizedTensorRepresentation::Encoded)?;
        let prepared = Arc::new(decode_checkpoint_where(prepared, |tensor| {
            !text.packed_projections.contains_key(&tensor.name)
                && !text.packed_expert_projections.contains_key(&tensor.name)
        })?);
        Ok(Self { text, prepared })
    }

    pub(crate) fn prepared_checkpoint(&self) -> &Checkpoint {
        &self.prepared
    }

    pub(crate) fn checkpoint(
        &self,
        metadata: &Metadata,
    ) -> Result<GgufCheckpointPlan, CheckpointError> {
        target_plan(metadata, &self.text)
    }

    pub(crate) fn text(&self) -> &Text {
        &self.text
    }
}

impl Text {
    pub(super) fn packed_projection_spec(
        &self,
        name: &str,
        input: i32,
        output: i32,
    ) -> Result<Option<oi_kit_inference_nn::LinearSpec>, oi_kit_inference_nn::Error> {
        let Some(&endian) = self.packed_projections.get(name) else {
            return Ok(None);
        };
        let mut format = oi_kit_inference_nn::LinearFormatSpec::unscaled(
            oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                ggml_type: GgmlType::Q8_0,
                endian,
            },
        )?;
        if endian == Endian::Little
            && (name == "output.weight" || self.arithmetic == DecoderArithmetic::OrderedFloat32)
        {
            let reduction = if name == "output.weight" {
                oi_kit_inference_nn::Q8BlockReduction::Pairs
            } else {
                oi_kit_inference_nn::Q8BlockReduction::Serial
            };
            format = format
                .with_arithmetic(oi_kit_inference_nn::LinearArithmetic::Q8Blocks(reduction))?;
        }
        Ok(Some(oi_kit_inference_nn::LinearSpec {
            input,
            output,
            weight: oi_kit_inference_nn::ParameterSpec::trainable(name)
                .map_err(oi_kit_inference_nn::Error::backend_source)?,
            bias: None,
            format,
        }))
    }

    pub(super) fn uses_q8_input(
        &self,
        layout: DecoderLayout,
        name: &str,
    ) -> Result<bool, oi_kit_inference_nn::Error> {
        if self.q8_input_projections.is_empty() {
            return Ok(false);
        }
        Ok(self
            .q8_input_projections
            .contains(layout.parameter_key(name)?.as_ref()))
    }
}

fn is_attention_projection(name: &str) -> bool {
    let Some((_, suffix)) = name
        .strip_prefix("blk.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    matches!(
        suffix,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "attn_gate.weight"
            | "attn_sink_proj.weight"
            | "attn_rel.weight"
            | "attn_k_conv_proj.weight"
            | "attn_v_conv_proj.weight"
    )
}

fn admitted_decoder_config(metadata: &Metadata) -> Result<Text, CheckpointError> {
    if string(metadata, "general.architecture") != Some("inkling2_loop") {
        return Err(layout("expected the Inkling 2 looped GGUF architecture"));
    }
    decoder_config(metadata)
}

pub(crate) fn prepare_projector(
    checkpoint: Checkpoint,
) -> Result<Checkpoint, oi_kit_inference_gguf::Error> {
    let packed = packed_projector_projections(&checkpoint);
    let checkpoint = checkpoint.into_tensor_representation(
        packed.keys().cloned(),
        QuantizedTensorRepresentation::Encoded,
    )?;
    decode_checkpoint_where(checkpoint, |tensor| !packed.contains_key(&tensor.name))
}

fn decode_checkpoint_where(
    checkpoint: Checkpoint,
    should_decode: impl Fn(&oi_kit_inference_gguf::TensorDescriptor) -> bool,
) -> Result<Checkpoint, oi_kit_inference_gguf::Error> {
    let encoded = checkpoint
        .tensors()
        .map(|tensor| tensor.descriptor())
        .filter(|tensor| matches!(tensor.ggml_type, GgmlType::Q8_0 | GgmlType::IQ4NL))
        .filter(|tensor| should_decode(tensor))
        .map(|tensor| tensor.name.clone())
        .collect::<Vec<_>>();
    checkpoint.into_tensor_representation(encoded, QuantizedTensorRepresentation::DecodedF32)
}

/// Failure to admit or retain an Inkling 2 GGUF source.
#[derive(Debug, thiserror::Error)]
pub enum GgufArtifactError {
    /// Metadata or schema construction failed.
    #[error(transparent)]
    Plan(#[from] CheckpointError),
    /// The exact target or projector header disagreed with its schema.
    #[error("Inkling 2 GGUF {role} layout differs: {validation:?}")]
    Schema {
        /// Artifact role.
        role: &'static str,
        /// Tensor diagnostics.
        validation: CheckpointValidation,
    },
    /// GGUF provenance or tensor mapping failed.
    #[error(transparent)]
    Gguf(#[from] oi_kit_inference_gguf::Error),
    /// The decoder component definition disagreed with the resolved layout.
    #[error(transparent)]
    Definition(#[from] oi_kit_inference_nn::Error),
    /// The retained store could not be constructed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Target and optional projector with retained exact GGUF header resolutions.
pub struct AdmittedGguf {
    text: Text,
    definition: oi_kit_inference_runtime::ComponentDefinition,
    target: (Checkpoint, ResolvedCheckpointPlan),
    projector: Option<((Checkpoint, ResolvedCheckpointPlan), Vision)>,
}

/// Prepared GGUF stores in the checkpoint's physical tensor namespace.
pub struct PreparedGguf {
    decoder: PreparedDecoder,
    pub(super) projector: Option<SharedCheckpointSource>,
    pub(super) vision: Option<Vision>,
}

impl PreparedGguf {
    /// Prepared text decoder in the GGUF physical tensor layout.
    pub const fn decoder(&self) -> &PreparedDecoder {
        &self.decoder
    }

    /// Separate vision source with the selected encoded and decoded projections.
    pub fn projector(&self) -> Option<&SharedCheckpointSource> {
        self.projector.as_ref()
    }
}

impl AdmittedGguf {
    /// Admits explicitly selected checkpoint roles without opening tensor payloads.
    pub fn inspect(
        target: Checkpoint,
        projector: Option<Checkpoint>,
    ) -> Result<Self, GgufArtifactError> {
        let config = GgufDecoderConfig::from_checkpoint(&target)?;
        let plan = config.checkpoint(target.metadata())?;
        let target = config.prepared_checkpoint().clone();
        let text = config.text;
        let definition = super::component::gguf_definition(&text, &plan)?;
        let width = text.hidden_size;
        let resolution =
            resolve_gguf_plan(&target, &plan).map_err(|validation| GgufArtifactError::Schema {
                role: "target",
                validation,
            })?;
        let projector = projector
            .map(|checkpoint| {
                let (plan, geometry) = projector_declaration(checkpoint.metadata(), width)?;
                let geometry = geometry.with_gguf_projection_encodings(&checkpoint);
                let checkpoint = prepare_projector(checkpoint)?;
                let resolution = resolve_gguf_plan(&checkpoint, &plan).map_err(|validation| {
                    GgufArtifactError::Schema {
                        role: "projector",
                        validation,
                    }
                })?;
                Ok::<_, GgufArtifactError>(((checkpoint, resolution), geometry))
            })
            .transpose()?;
        Ok(Self {
            text,
            definition,
            target: (target, resolution),
            projector,
        })
    }

    /// Opens exact prepared sources with bounded reader retention.
    pub fn prepare(self, max_cached_readers: usize) -> Result<PreparedGguf, GgufArtifactError> {
        fn open(
            (checkpoint, resolution): (Checkpoint, ResolvedCheckpointPlan),
            max_cached_readers: usize,
        ) -> Result<SharedCheckpointSource, GgufArtifactError> {
            let mapping = checkpoint.translated_outputs(str::to_owned)?;
            let store: SharedCheckpointSource = Arc::new(
                GgufWeightStore::builder()
                    .max_cached_readers(max_cached_readers)?
                    .add_resolved_checkpoint(checkpoint, &resolution, &mapping)?
                    .build()?,
            );
            let keys = store.source_keys().into_iter().collect();
            Ok(Arc::new(PreparedCheckpointSource::retain(
                store,
                resolution.identity(),
                keys,
            )?))
        }
        let (projector, vision) = if let Some((source, geometry)) = self.projector {
            let decoded = open(source, max_cached_readers)?;
            (Some(decoded), Some(geometry))
        } else {
            (None, None)
        };
        let source = open(self.target, max_cached_readers)?;
        let experts = self
            .text
            .declare_expert_source(source.as_ref(), DecoderLayout::Gguf)?;
        Ok(PreparedGguf {
            decoder: PreparedDecoder {
                text: self.text,
                source,
                layout: DecoderLayout::Gguf,
                definition: self.definition,
                experts,
            },
            projector,
            vision,
        })
    }
}

fn target_width(metadata: &Metadata) -> Result<usize, CheckpointError> {
    integer(metadata, "inkling2_loop.embedding_length")
}

fn decoder_config(metadata: &Metadata) -> Result<Text, CheckpointError> {
    let read = |key| integer(metadata, &format!("inkling2_loop.{key}"));
    let positive = |key| {
        metadata
            .get(&format!("inkling2_loop.{key}"))
            .and_then(MetadataValue::as_f32)
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| layout(format!("invalid Inkling 2 GGUF {key}")))
    };
    let count = read("block_count")?;
    let sliding = sliding_pattern(metadata, count)?;
    let heads = integers(metadata, "inkling2_loop.attention.head_count", count)?;
    let kv_heads = integers(metadata, "inkling2_loop.attention.head_count_kv", count)?;
    let mut local_layer_ids = Vec::new();
    let mut geometry = [None, None];
    for (layer, &local) in sliding.iter().enumerate() {
        let group = &mut geometry[usize::from(local)];
        let pair = (heads[layer], kv_heads[layer]);
        if group.replace(pair).is_some_and(|other| other != pair) {
            return Err(layout(
                "inconsistent GGUF head counts within one attention policy",
            ));
        }
        if local {
            local_layer_ids.push(layer);
        }
    }
    let (full_heads, full_kv) = geometry[0]
        .or(geometry[1])
        .ok_or_else(|| layout("GGUF decoder has no attention blocks"))?;
    let (local_heads, local_kv) = geometry[1].unwrap_or((full_heads, full_kv));
    let varying = metadata
        .get("inkling2_loop.loop.varying")
        .and_then(MetadataValue::as_bool)
        .ok_or_else(|| layout("missing GGUF repeat-count policy"))?;
    let text = Text {
        arithmetic: DecoderArithmetic::default(),
        q8_input_projections: Default::default(),
        packed_projections: Default::default(),
        packed_expert_projections: Default::default(),
        direct_nvfp4_experts: false,
        model_type: "inkling2_loop_text".into(),
        model_max_length: metadata
            .get("inkling2_loop.context_length")
            .map(|_| read("context_length").map(|length| length as u64))
            .transpose()?,
        hidden_size: target_width(metadata)?,
        vocab_size: read("vocab_size")?,
        unpadded_vocab_size: read("vocab_size_unpadded")?,
        final_logit_softcapping: positive("final_logit_softcapping")?,
        num_hidden_layers: count,
        num_attention_heads: full_heads,
        num_key_value_heads: full_kv,
        head_dim: read("attention.key_length")?,
        swa_num_attention_heads: local_heads,
        swa_num_key_value_heads: local_kv,
        swa_head_dim: read("attention.key_length_swa")?,
        d_rel: read("attention.relative_length")?,
        rel_extent: read("attention.relative_extent")?,
        qk_l2_clip_threshold: positive("attention.qk_clip")?,
        rel_l2_clip_threshold: positive("attention.relative_clip")?,
        log_scaling_alpha: positive("attention.log_scale_alpha")?,
        log_scaling_n_floor: i32::try_from(read("attention.log_scale_floor")?)
            .map_err(|e| layout(e.to_string()))?,
        use_value_norm_no_gamma: true,
        q_bias: false,
        o_bias: false,
        local_layer_ids,
        sliding_window_size: read("attention.sliding_window")?,
        sconv_kernel_size: read("shortconv.l_cache")?,
        rms_norm_eps: positive("attention.layer_norm_rms_epsilon")?,
        n_layers_per_attn_res_block: read("attn_res.block_size")?,
        attn_res_normalize_values: Some(true),
        n_routed_experts: read("expert_count")?,
        num_experts_per_tok: read("expert_used_count")?,
        n_shared_experts: 0,
        intermediate_size: read("expert_feed_forward_length")?,
        mlp_gate_softcap: positive("activation.situ_beta")?,
        mlp_up_softcap: positive("activation.situ_linear_beta")?,
        route_scale: positive("expert_weights_scale")?,
        scoring_func: None,
        use_gate_bias: true,
        loop_config: Loop {
            core_start: read("loop.start")?,
            core_end: read("loop.end")?,
            num_passes: read("loop.count")?,
            gate_rank: read("loop.gate_rank")?,
            is_varloop: varying,
        },
    };
    text.schedule()?;
    Ok(text)
}

fn sliding_pattern(metadata: &Metadata, count: usize) -> Result<&[bool], CheckpointError> {
    match metadata
        .get("inkling2_loop.attention.sliding_window_pattern")
        .and_then(MetadataValue::as_array)
    {
        Some(MetadataArray::Bool(values)) if values.len() == count => Ok(values),
        _ => Err(layout(
            "GGUF sliding-window pattern differs from the physical depth",
        )),
    }
}

pub(super) fn decoder_key(name: &str) -> Result<String, oi_kit_inference_nn::Error> {
    let missing =
        || oi_kit_inference_nn::Error::backend(format!("no Inkling 2 GGUF tensor for {name}"));
    let name = name.strip_prefix("model.llm.").ok_or_else(missing)?;
    let pinned = match name {
        "embed.weight" => "token_embd.weight",
        "embed_norm.weight" => "token_embd_norm.weight",
        "unembed.weight" => "output.weight",
        "norm.weight" => "output_norm.weight",
        "attn_res.output_query" => "output_res_query.weight",
        _ => "",
    };
    if !pinned.is_empty() {
        return Ok(pinned.into());
    }
    if let Some(index) = name.strip_prefix("attn_res.attn_queries.") {
        let layer = index
            .parse::<usize>()
            .ok()
            .and_then(|index| index.checked_add(1))
            .ok_or_else(missing)?;
        return Ok(format!("blk.{layer}.attn_res_query.weight"));
    }
    if let Some(layer) = name.strip_prefix("attn_res.mlp_queries.") {
        return Ok(format!("blk.{layer}.ffn_res_query.weight"));
    }
    let (layer, parameter) = name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .ok_or_else(missing)?;
    let key = match parameter {
        "attn.wq_du.weight" => "attn_q.weight",
        "attn.wk_dv.weight" => "attn_k.weight",
        "attn.wv_dv.weight" => "attn_v.weight",
        "attn.wo_ud.weight" => "attn_output.weight",
        "attn.gate_attn.weight" => "attn_gate.weight",
        "attn.attn_sink_proj.weight" => "attn_sink_proj.weight",
        "attn.wr_du.weight" => "attn_rel.weight",
        "attn.rel_logits_proj.proj" => "attn_rel_bias.weight",
        "attn.q_l2_clip.scale" => "attn_q_clip.weight",
        "attn.rel_l2_clip.scale" => "attn_rel_clip.weight",
        "attn.k_sconv.weight" | "attn.k_sconv.static_w" => "attn_k_conv.weight",
        "attn.v_sconv.weight" | "attn.v_sconv.static_w" => "attn_v_conv.weight",
        "attn.k_sconv.weight_proj" => "attn_k_conv_proj.weight",
        "attn.v_sconv.weight_proj" => "attn_v_conv_proj.weight",
        "attn_sconv.weight" => "attn_post_conv.weight",
        "mlp_sconv.weight" => "ffn_post_conv.weight",
        "mlp_norm.weight" => "ffn_norm.weight",
        "attn_norm.weight" => "attn_norm.weight",
        "q_input_norm.weight" => "attn_q_inp_norm.weight",
        "k_input_norm.weight" => "attn_k_inp_norm.weight",
        "v_input_norm.weight" => "attn_v_inp_norm.weight",
        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.gate.bias" => "exp_probs_b.bias",
        "mlp.experts.w13_weight" => "ffn_gate_up_exps.weight",
        "mlp.experts.w2_weight" => "ffn_down_exps.weight",
        "cross_pass_queries" => "loop_msg_query.weight",
        _ => {
            let (role, projection) = parameter
                .strip_prefix("controllers.")
                .and_then(|name| name.split_once('.'))
                .ok_or_else(missing)?;
            let role = match role {
                "attn" => "q",
                "k" => "k",
                "v" => "v",
                "mlp" => "ffn",
                _ => return Err(missing()),
            };
            let projection = projection.strip_suffix("_weight").ok_or_else(missing)?;
            return Ok(format!("blk.{layer}.loop_{role}_ctrl_{projection}.weight"));
        }
    };
    Ok(format!("blk.{layer}.{key}"))
}

/// Builds the published target's tensor constraints from its physical geometry.
pub fn gguf_target_plan(metadata: &Metadata) -> Result<GgufCheckpointPlan, CheckpointError> {
    target_plan(metadata, &admitted_decoder_config(metadata)?)
}

fn target_plan(metadata: &Metadata, text: &Text) -> Result<GgufCheckpointPlan, CheckpointError> {
    let read = |key| integer(metadata, &format!("inkling2_loop.{key}"));
    let count = text.num_hidden_layers;
    let schedule = text.schedule()?;
    let full_dim = text.head_dim;
    let local_dim = text.swa_head_dim;
    let relative = text.d_rel;
    let extent = text.rel_extent;
    let window = text.sliding_window_size;
    let width = text.hidden_size;
    let vocab = text.vocab_size;
    let kernel = text.sconv_kernel_size;
    let experts = text.n_routed_experts;
    let intermediate = text.intermediate_size;
    let rank = text.loop_config.gate_rank;
    let unpadded = text.unpadded_vocab_size;
    let routes = text.num_experts_per_tok;
    if unpadded == 0
        || unpadded > vocab
        || routes == 0
        || routes > experts
        || window == 0
        || kernel < 2
        || text.log_scaling_n_floor <= 0
        || full_dim != read("attention.value_length")?
        || local_dim != read("attention.value_length_swa")?
    {
        return Err(layout(
            "incompatible GGUF vocabulary, routing, or K/V geometry",
        ));
    }

    let mut tensors = Vec::new();
    for name in ["token_embd.weight", "output.weight"] {
        tensor(&mut tensors, name, &[vocab, width], Encoding::Matrix);
    }
    for name in ["output_norm", "output_res_query", "token_embd_norm"] {
        tensor(
            &mut tensors,
            format!("{name}.weight"),
            &[width],
            Encoding::Dense,
        );
    }
    for layer in 0..count {
        let mut add = |name: &str, shape: &[usize], encoding| {
            tensor(&mut tensors, format!("blk.{layer}.{name}"), shape, encoding);
        };
        let sliding = text.local_layer_ids.contains(&layer);
        let (dimension, heads, kv_heads) = if sliding {
            (
                local_dim,
                text.swa_num_attention_heads,
                text.swa_num_key_value_heads,
            )
        } else {
            (full_dim, text.num_attention_heads, text.num_key_value_heads)
        };
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Err(layout("incompatible GGUF grouped-query head geometry"));
        }
        let q = product(heads, dimension)?;
        let kv = product(kv_heads, dimension)?;
        for (name, shape) in [
            ("attn_q", [q, width]),
            ("attn_k", [kv, width]),
            ("attn_v", [kv, width]),
            ("attn_output", [width, q]),
            ("attn_gate", [q, width]),
            ("attn_sink_proj", [heads, width]),
            ("attn_rel", [product(heads, relative)?, width]),
        ] {
            add(&format!("{name}.weight"), &shape, Encoding::Matrix);
        }
        add("attn_q_clip.weight", &[heads, dimension], Encoding::Dense);
        add("attn_rel_clip.weight", &[heads, relative], Encoding::Dense);
        add(
            "attn_rel_bias.weight",
            &[if sliding { window } else { extent }, relative],
            Encoding::Dense,
        );
        for name in ["attn_k_conv", "attn_v_conv"] {
            add(&format!("{name}.weight"), &[kv, kernel], Encoding::Dense);
            if !sliding {
                add(
                    &format!("{name}_proj.weight"),
                    &[product(kv_heads, kernel)?, width],
                    Encoding::Matrix,
                );
            }
        }
        for name in ["attn_post_conv", "ffn_post_conv"] {
            add(&format!("{name}.weight"), &[width, kernel], Encoding::Dense);
        }
        for name in ["ffn_norm", "ffn_res_query"] {
            add(&format!("{name}.weight"), &[width], Encoding::Dense);
        }
        let norms: &[&str] = if sliding {
            &["attn_norm"]
        } else {
            &["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]
        };
        for name in norms {
            add(&format!("{name}.weight"), &[width], Encoding::Dense);
        }
        if layer > 0 {
            let full = [3, width];
            let shape: &[usize] = if sliding { &[width] } else { &full };
            add("attn_res_query.weight", shape, Encoding::Dense);
        }
        add("exp_probs_b.bias", &[experts], Encoding::Dense);
        add("ffn_gate_inp.weight", &[experts, width], Encoding::Dense);
        add(
            "ffn_gate_up_exps.weight",
            &[experts, product(2, intermediate)?, width],
            Encoding::Expert,
        );
        add(
            "ffn_down_exps.weight",
            &[experts, width, intermediate],
            Encoding::Expert,
        );
        if schedule.repeated_range().contains(&layer) {
            add("loop_msg_query.weight", &[4, width], Encoding::Dense);
            let input = product(2, width)?;
            for branch in ["q", "k", "v", "ffn"] {
                add(
                    &format!("loop_{branch}_ctrl_down.weight"),
                    &[rank, input],
                    Encoding::Dense,
                );
                for gate in ["forget", "gain"] {
                    add(
                        &format!("loop_{branch}_ctrl_{gate}.weight"),
                        &[width, rank],
                        Encoding::Dense,
                    );
                }
            }
        }
    }
    finish("inkling2_loop.gguf.target", tensors)
}

/// Builds the published vision sidecar's constraints and checks its paired output width.
pub fn gguf_projector_plan(
    metadata: &Metadata,
    target_width: usize,
) -> Result<GgufCheckpointPlan, CheckpointError> {
    projector_declaration(metadata, target_width).map(|(plan, _)| plan)
}

pub(super) fn projector_declaration(
    metadata: &Metadata,
    target_width: usize,
) -> Result<(GgufCheckpointPlan, Vision), CheckpointError> {
    if string(metadata, "general.architecture") != Some("clip")
        || string(metadata, "clip.vision.projector_type") != Some("inkling2v")
        || metadata
            .get("clip.has_vision_encoder")
            .and_then(MetadataValue::as_bool)
            != Some(true)
    {
        return Err(layout("expected the Inkling 2 GGUF vision projector"));
    }
    let read = |key| integer(metadata, &format!("clip.vision.{key}"));
    let width = read("embedding_length")?;
    let hidden = read("feed_forward_length")?;
    let count = read("block_count")?;
    let heads = read("attention.head_count")?;
    let patch = read("patch_size")?;
    let image = read("image_size")?;
    let merge = read("spatial_merge_size")?;
    let output = read("projection_dim")?;
    let epsilon = metadata
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(MetadataValue::as_f32)
        .filter(|epsilon| epsilon.is_finite() && *epsilon > 0.0)
        .ok_or_else(|| layout("invalid GGUF vision layer normalization epsilon"))?;
    if count == 0
        || heads == 0
        || width % heads != 0
        || !(width / heads).is_multiple_of(4)
        || patch == 0
        || merge == 0
        || image % patch != 0
        || output != target_width
    {
        return Err(layout(
            "GGUF vision geometry differs from the paired target",
        ));
    }
    let grid = image / patch;
    let mut tensors = Vec::new();
    let mut add =
        |name: &str, shape: &[usize], encoding| tensor(&mut tensors, name, shape, encoding);
    for name in [
        "class_embd",
        "class_position_embd.weight",
        "pre_ln.weight",
        "pre_ln.bias",
    ] {
        add(&format!("v.{name}"), &[width], Encoding::Dense);
    }
    add(
        "v.patch_embd.weight",
        &[width, 3, patch, patch],
        Encoding::Dense,
    );
    add(
        "v.position_embd.weight",
        &[product(grid, grid)?, width],
        Encoding::Dense,
    );
    for layer in 0..count {
        let root = format!("v.blk.{layer}");
        for name in [
            "ln1.weight",
            "ln1.bias",
            "ln2.weight",
            "ln2.bias",
            "ls1.weight",
            "ls2.weight",
        ] {
            add(&format!("{root}.{name}"), &[width], Encoding::Dense);
        }
        for (name, rows, columns) in [
            ("attn_q", width, width),
            ("attn_k", width, width),
            ("attn_v", width, width),
            ("attn_out", width, width),
            ("ffn_up", hidden, width),
            ("ffn_down", width, hidden),
        ] {
            add(
                &format!("{root}.{name}.weight"),
                &[rows, columns],
                Encoding::Matrix,
            );
            add(&format!("{root}.{name}.bias"), &[rows], Encoding::Dense);
        }
    }
    let projector = product(product(merge, merge)?, width)?;
    add("mm.1.weight", &[projector, projector], Encoding::Matrix);
    add("mm.2.weight", &[output, projector], Encoding::Matrix);
    let config = Vision {
        q8_input_projections: Default::default(),
        packed_projections: Default::default(),
        model_type: "inkling2_vision".into(),
        text_hidden_size: output,
        native_patch_size: patch,
        adapter_merge_size: merge,
        projection_hidden_dim: projector,
        projector_bias: false,
        hidden_size: width,
        num_hidden_layers: count,
        num_attention_heads: heads,
        mlp_ratio: hidden as f64 / width as f64,
        posemb_grid_size: grid,
        layer_norm_eps: epsilon,
        rope_parameters: None,
        hidden_act: None,
    };
    Ok((finish("inkling2_loop.gguf.vision", tensors)?, config))
}

pub(super) type PackedProjectorProjections = BTreeMap<String, [u64; 2]>;

pub(super) fn packed_projector_projections(checkpoint: &Checkpoint) -> PackedProjectorProjections {
    checkpoint
        .shards()
        .iter()
        .filter(|shard| shard.endian() == Endian::Little)
        .flat_map(|shard| shard.tensors())
        .filter_map(|tensor| {
            let tensor = tensor.descriptor();
            let &[input, output] = tensor.dimensions.as_slice() else {
                return None;
            };
            (tensor.ggml_type == GgmlType::Q8_0
                && (tensor.name.starts_with("v.blk.")
                    || matches!(tensor.name.as_str(), "mm.1.weight" | "mm.2.weight")))
            .then(|| (tensor.name.clone(), [input, output]))
        })
        .collect()
}

pub(super) fn packed_projector_spec(
    projections: &PackedProjectorProjections,
    name: &str,
    bias: Option<&str>,
    rows: Option<i32>,
) -> Result<Option<oi_kit_inference_nn::LinearSpec>, oi_kit_inference_nn::Error> {
    use oi_kit_inference_nn::{
        Error, LinearArithmetic, LinearFormatSpec, LinearSpec, ParameterSpec,
    };
    let Some(&[input, output]) = projections.get(name) else {
        return Ok(None);
    };
    // The transformer always processes CLS plus whole patch groups. After
    // merging, the projection span depends on the admitted image grid.
    let arithmetic = if name.starts_with("v.blk.") || rows.is_some_and(|rows| rows % 2 != 0) {
        LinearArithmetic::Q8Blocks(oi_kit_inference_nn::Q8BlockReduction::Pairs)
    } else {
        LinearArithmetic::Q8Blocks(oi_kit_inference_nn::Q8BlockReduction::Serial)
    };
    Ok(Some(LinearSpec {
        input: i32::try_from(input).map_err(Error::backend_source)?,
        output: i32::try_from(output).map_err(Error::backend_source)?,
        weight: ParameterSpec::trainable(name).map_err(Error::backend_source)?,
        bias: bias
            .map(ParameterSpec::trainable)
            .transpose()
            .map_err(Error::backend_source)?,
        format: LinearFormatSpec::unscaled(
            oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                ggml_type: GgmlType::Q8_0,
                endian: Endian::Little,
            },
        )?
        .with_arithmetic(arithmetic)?,
    }))
}

impl Vision {
    pub(super) fn with_gguf_projection_encodings(mut self, checkpoint: &Checkpoint) -> Self {
        self.packed_projections = packed_projector_projections(checkpoint);
        self.q8_input_projections = checkpoint
            .tensors()
            .map(|tensor| tensor.descriptor())
            .filter(|tensor| matches!(tensor.ggml_type, GgmlType::Q8_0 | GgmlType::IQ4NL))
            .filter(|tensor| !self.packed_projections.contains_key(&tensor.name))
            .map(|tensor| tensor.name.clone())
            .collect();
        self
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    Dense,
    Matrix,
    Expert,
}

fn tensor(
    tensors: &mut Vec<GgufTensorConstraint>,
    name: impl Into<String>,
    shape: &[usize],
    encoding: Encoding,
) {
    use GgmlType::{Bf16, F16, F32, IQ4NL, Q8_0};
    let allowed = match encoding {
        Encoding::Dense => vec![F32, F16, Bf16],
        Encoding::Matrix => vec![F32, F16, Bf16, Q8_0],
        Encoding::Expert => vec![F32, F16, Bf16, Q8_0, IQ4NL],
    };
    tensors.push(GgufTensorConstraint::required(
        name,
        shape,
        GgufTypeConstraint::OneOf(allowed),
    ));
}

fn finish(
    identity: &str,
    tensors: Vec<GgufTensorConstraint>,
) -> Result<GgufCheckpointPlan, CheckpointError> {
    Ok(GgufCheckpointPlan::new(
        identity,
        tensors,
        vec![],
        CatalogPolicy::strict(),
    )?)
}

fn string<'a>(metadata: &'a Metadata, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(MetadataValue::as_str)
}

fn integer(metadata: &Metadata, key: &str) -> Result<usize, CheckpointError> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_i64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| layout(format!("invalid GGUF metadata {key}")))
}

fn integers(metadata: &Metadata, key: &str, count: usize) -> Result<Vec<usize>, CheckpointError> {
    let mut values = metadata
        .get(key)
        .and_then(MetadataValue::to_i64_vec)
        .ok_or_else(|| layout(format!("invalid GGUF metadata {key}")))?;
    if values.len() == 1 {
        values.resize(count, values[0]);
    }
    if values.len() != count {
        return Err(layout(format!(
            "GGUF metadata {key} differs from the physical depth"
        )));
    }
    values
        .into_iter()
        .map(|value| {
            usize::try_from(value).map_err(|_| layout(format!("invalid GGUF metadata {key}")))
        })
        .collect()
}
