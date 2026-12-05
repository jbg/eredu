use std::collections::{HashMap, HashSet};
use std::io::Read;

use oi_kit_inference_checkpoint::WeightQuantization;
use oi_kit_inference_core::cache::derive_prompt_cache_architecture_fingerprint;
use oi_kit_inference_core::{AttentionPolicy, LayerSchedule};
use oi_kit_inference_gguf::MetadataValue;
use oi_kit_inference_nn::RotarySpec;
use serde::Deserialize;
use serde_json::Value;

use crate::GgufTensorCatalog;

use super::Config;
use crate::rotary::RopeValue;

/// Invalid Llama/Mistral/Phi-4 model configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Configuration JSON could not be read or decoded.
    #[error("invalid Llama-compatible configuration: {0}")]
    Json(#[from] serde_json::Error),
    /// Configuration describes unsupported or inconsistent geometry.
    #[error("{0}")]
    Invalid(String),
}

/// Normalized Llama/Mistral/Phi-4 decoder configuration used by every backend.
#[derive(Debug, Clone)]
pub struct ModelArgs {
    /// Model family identifier.
    pub model_type: String,
    /// Transformer hidden size.
    pub hidden_size: i32,
    /// Number of decoder layers.
    pub num_hidden_layers: i32,
    /// SwiGLU intermediate width.
    pub intermediate_size: i32,
    /// Number of query attention heads.
    pub num_attention_heads: i32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Token vocabulary size.
    pub vocab_size: i32,
    /// Number of key/value attention heads.
    pub num_key_value_heads: i32,
    /// Maximum configured position count.
    pub max_position_embeddings: i32,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// Whether RoPE rotates adjacent pairs.
    pub rope_traditional: bool,
    /// Use the mixed K-quant GGUF activation arithmetic for native block matrices.
    pub packed_activation_dots: bool,
    /// Arithmetic used for the rotary angles and products.
    pub rotary_arithmetic: oi_kit_inference_nn::RotaryArithmetic,
    /// Precision at the attention score and probability boundaries.
    pub attention_arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    /// Per-head attention width.
    pub head_dim: i32,
    /// Whether output projection shares the embedding table.
    pub tie_word_embeddings: bool,
    /// Whether attention projections own biases.
    pub attention_bias: bool,
    /// Whether MLP projections own biases.
    pub mlp_bias: bool,
    /// External RoPE scaling metadata retained for identity and plan emission.
    pub rope_scaling: Option<HashMap<String, RopeValue>>,
    /// Exact ordered attention policy for every decoder layer.
    pub attention_schedule: LayerSchedule<AttentionPolicy>,
    /// Canonical model-wide stored weight encoding.
    pub quantization: Option<WeightQuantization>,
    /// Exact canonical names using the model-wide encoding.
    pub quantized_weights: Option<HashSet<String>>,
    /// Exact per-parameter encodings for mixed checkpoints.
    pub quantized_weight_configs: Option<HashMap<String, WeightQuantization>>,
}

#[derive(Debug, Clone, Deserialize)]
struct ModelArgsSource {
    model_type: String,
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    torch_dtype: Option<String>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    hidden_size: i32,
    num_hidden_layers: i32,
    intermediate_size: i32,
    num_attention_heads: i32,
    rms_norm_eps: f32,
    vocab_size: i32,
    #[serde(default)]
    num_key_value_heads: i32,
    #[serde(default)]
    max_position_embeddings: i32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    rope_traditional: bool,
    #[serde(default)]
    head_dim: i32,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    rope_scaling: Option<HashMap<String, RopeValue>>,
    #[serde(default)]
    sliding_window: Option<Value>,
    #[serde(default)]
    quantization: Option<WeightQuantization>,
    #[serde(default)]
    quantization_config: Option<WeightQuantization>,
}

impl ModelArgs {
    /// Validates normalized geometry and supported RoPE configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_model_args(self)
    }

    pub(crate) fn validate_declaration_formats(
        &self,
        declaration: &crate::decoder::DecoderDeclaration,
    ) -> Result<(), oi_kit_inference_nn::Error> {
        let formats = self
            .quantized_weight_configs
            .iter()
            .flat_map(|formats| formats.iter())
            .map(|(name, format)| (name.as_str(), Some((*format).into())));
        let selected = self
            .quantized_weights
            .iter()
            .flat_map(|names| names.iter())
            .map(|name| {
                (
                    name.as_str(),
                    self.weight_quantization_for(name).map(Into::into),
                )
            });
        crate::format_references::validate_logical(declaration, formats.chain(selected))
    }

    /// Returns the model-wide checkpoint encoding, if packed.
    pub fn weight_quantization(&self) -> Option<WeightQuantization> {
        self.quantization
    }

    /// Returns the physical encoding for one canonical parameter name.
    pub fn weight_quantization_for(&self, weight_name: &str) -> Option<WeightQuantization> {
        if let Some(config) = self
            .quantized_weight_configs
            .as_ref()
            .and_then(|configs| configs.get(weight_name))
        {
            return Some(*config);
        }
        let encoding = self.weight_quantization()?;
        match &self.quantized_weights {
            Some(names) if !names.contains(weight_name) => None,
            _ => Some(encoding),
        }
    }
}

impl Config for ModelArgs {
    fn model_family(&self) -> &'static str {
        "llama"
    }
    fn model_identity(&self) -> &str {
        &self.model_type
    }
    fn architecture_fingerprint(&self) -> String {
        prompt_cache_architecture_fingerprint(self)
    }
    fn validate_config(&self) -> Result<(), oi_kit_inference_nn::Error> {
        self.validate().map_err(oi_kit_inference_nn::Error::backend)
    }
    fn validate_parameter_formats(
        &self,
        declaration: &crate::decoder::DecoderDeclaration,
    ) -> Result<(), oi_kit_inference_nn::Error> {
        self.validate_declaration_formats(declaration)
    }
    fn hidden_size(&self) -> i32 {
        self.hidden_size
    }
    fn num_hidden_layers(&self) -> i32 {
        self.num_hidden_layers
    }
    fn intermediate_size(&self) -> i32 {
        self.intermediate_size
    }
    fn num_attention_heads(&self) -> i32 {
        self.num_attention_heads
    }
    fn num_key_value_heads(&self) -> i32 {
        self.num_key_value_heads
    }
    fn head_dim(&self) -> i32 {
        self.head_dim
    }
    fn rms_norm_epsilon(&self) -> f32 {
        self.rms_norm_eps
    }
    fn normalization_reduction(&self) -> oi_kit_inference_nn::NormalizationReduction {
        if self.attention_arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores {
            oi_kit_inference_nn::NormalizationReduction::EightLaneInputPrecision
        } else {
            oi_kit_inference_nn::NormalizationReduction::Native
        }
    }
    fn vocabulary_size(&self) -> i32 {
        self.vocab_size
    }
    fn attention_bias(&self, _projection: super::AttentionProjection) -> bool {
        self.attention_bias
    }
    fn attention_projection_layout(&self) -> crate::decoder::AttentionProjectionLayout<'_> {
        if self.model_type == "phi3" {
            crate::decoder::AttentionProjectionLayout::Fused { field: "qkv_proj" }
        } else {
            crate::decoder::AttentionProjectionLayout::Split
        }
    }
    fn gated_projection_layout(&self) -> crate::decoder::GatedProjectionLayout<'_> {
        if self.model_type == "phi3" {
            crate::decoder::GatedProjectionLayout::Fused {
                field: "gate_up_proj",
            }
        } else {
            crate::decoder::GatedProjectionLayout::Split
        }
    }
    fn mlp_bias(&self) -> bool {
        self.mlp_bias
    }
    fn tie_word_embeddings(&self) -> bool {
        self.tie_word_embeddings
    }
    fn attention_schedule(&self) -> &LayerSchedule<AttentionPolicy> {
        &self.attention_schedule
    }
    fn packed_activation_dots(&self) -> bool {
        self.packed_activation_dots
    }
    fn weight_quantization(&self, name: &str) -> Option<WeightQuantization> {
        self.weight_quantization_for(name)
    }
    fn attention_arithmetic(&self) -> oi_kit_inference_nn::AttentionArithmetic {
        self.attention_arithmetic
    }
    fn rotary_spec(&self, dimensions: i32) -> RotarySpec {
        RotarySpec {
            arithmetic: if self.packed_activation_dots
                && self.rotary_arithmetic.is_recurrent()
                && self.rope_traditional
                && self.rope_scaling.is_none()
            {
                oi_kit_inference_nn::RotaryArithmetic::RecurrentFloat32Paired
            } else {
                self.rotary_arithmetic
            },
            dimensions,
            base: self.rope_theta,
            traditional: self.rope_traditional,
            algorithm: crate::rotary::normalize_algorithm(self.rope_scaling.as_ref())
                .expect("validated Llama RoPE algorithm"),
        }
    }
}

/// Reads and normalizes a Hugging Face configuration document.
pub fn model_args_from_config_reader(reader: impl Read) -> Result<ModelArgs, ConfigError> {
    normalize_model_args(serde_json::from_reader(reader)?)
}

/// Parses and normalizes a Hugging Face configuration value.
pub fn model_args_from_config_value(config: &Value) -> Result<ModelArgs, ConfigError> {
    normalize_model_args(serde_json::from_value(config.clone())?)
}

/// Parses normalized Llama/Mistral/Phi-4 arguments from a neutral GGUF catalog.
pub fn model_args_from_gguf_catalog(
    arrays: &impl GgufTensorCatalog,
    metadata: &HashMap<String, MetadataValue>,
) -> Result<ModelArgs, ConfigError> {
    let architecture = gguf_string(metadata, "general.architecture")?;
    if !matches!(architecture.as_str(), "llama" | "mistral" | "phi3") {
        return Err(invalid(format!(
            "GGUF architecture {architecture:?}; expected llama, mistral or phi3"
        )));
    }
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let hidden_size = gguf_i32(metadata, &key("embedding_length"))?;
    let num_attention_heads = gguf_i32(metadata, &key("attention.head_count"))?;
    if num_attention_heads <= 0 {
        return Err(invalid(format!(
            "GGUF attention head count must be positive, got {num_attention_heads}"
        )));
    }
    let num_key_value_heads = gguf_optional_i64(metadata, &key("attention.head_count_kv"))?
        .map(i32::try_from)
        .transpose()
        .map_err(|_| invalid("GGUF KV-head count exceeds i32"))?
        .unwrap_or(num_attention_heads);
    let head_dim = gguf_optional_i64(metadata, &key("attention.key_length"))?
        .map(i32::try_from)
        .transpose()
        .map_err(|_| invalid("GGUF attention key length exceeds i32"))?
        .unwrap_or(hidden_size / num_attention_heads);
    if architecture == "phi3"
        && gguf_optional_i64(metadata, &key("rope.dimension_count"))?
            .is_some_and(|dimensions| dimensions != i64::from(head_dim))
    {
        return Err(invalid("Phi-4 requires full-head rotary encoding"));
    }
    let rope_theta = gguf_optional_f32(metadata, &key("rope.freq_base"))?.unwrap_or(10_000.0);
    let rope_scaling = gguf_rope_scaling(metadata, &architecture)?;
    let sliding_window = gguf_optional_i64(metadata, &key("attention.sliding_window"))?;
    let vocab_size = gguf_i32(metadata, &key("vocab_size"))?;
    let num_hidden_layers = gguf_i32(metadata, &key("block_count"))?;
    let layer_count = usize::try_from(num_hidden_layers).map_err(|_| {
        invalid(format!(
            "GGUF block count must be positive, got {num_hidden_layers}"
        ))
    })?;
    let attention_schedule = match sliding_window {
        None | Some(0) => LayerSchedule::all_full(layer_count),
        Some(window) => LayerSchedule::all_sliding(
            layer_count,
            u32::try_from(window).map_err(|_| {
                invalid(format!(
                    "GGUF sliding-window size must be positive and fit u32, got {window}"
                ))
            })?,
        ),
    }
    .map_err(|error| invalid(error.to_string()))?;
    let mut attention_bias = |name: &str| {
        name.starts_with("blk.")
            && matches!(
                name.rsplit_once('.'),
                Some((prefix, "bias")) if prefix.ends_with("attn_q")
                    || prefix.ends_with("attn_k")
                    || prefix.ends_with("attn_v")
                    || prefix.ends_with("attn_output")
            )
    };
    let mut mlp_bias = |name: &str| {
        name.starts_with("blk.")
            && matches!(
                name.rsplit_once('.'),
                Some((prefix, "bias")) if prefix.ends_with("ffn_gate")
                    || prefix.ends_with("ffn_down")
                    || prefix.ends_with("ffn_up")
            )
    };
    let args = ModelArgs {
        model_type: architecture.clone(),
        hidden_size,
        num_hidden_layers,
        intermediate_size: gguf_i32(metadata, &key("feed_forward_length"))?,
        num_attention_heads,
        rms_norm_eps: gguf_f32(metadata, &key("attention.layer_norm_rms_epsilon"))?,
        vocab_size,
        num_key_value_heads,
        max_position_embeddings: gguf_i32(metadata, &key("context_length"))?,
        rope_theta,
        // llama_ftype MOSTLY_Q4_K_M. Individual matrix encodings are checked at binding.
        packed_activation_dots: architecture == "llama"
            && matches!(
                metadata.get("general.file_type"),
                Some(MetadataValue::Uint32(15))
            ),
        rotary_arithmetic: if matches!(
            crate::rotary::normalize_algorithm(rope_scaling.as_ref()),
            Ok(oi_kit_inference_nn::RotaryAlgorithm::Default
                | oi_kit_inference_nn::RotaryAlgorithm::Linear { .. })
        ) {
            oi_kit_inference_nn::RotaryArithmetic::RecurrentFloat32
        } else {
            oi_kit_inference_nn::RotaryArithmetic::Native
        },
        attention_arithmetic: oi_kit_inference_nn::AttentionArithmetic::Float32,
        // Phi GGUF retains the HF half-head rotary layout in its fused QKV.
        rope_traditional: architecture != "phi3",
        head_dim,
        tie_word_embeddings: !arrays.contains("output.weight"),
        attention_bias: arrays.any(&mut attention_bias),
        mlp_bias: arrays.any(&mut mlp_bias),
        rope_scaling,
        attention_schedule,
        quantization: None,
        quantized_weights: None,
        quantized_weight_configs: None,
    };
    args.validate()?;
    Ok(args)
}

fn gguf_rope_scaling(
    metadata: &HashMap<String, MetadataValue>,
    architecture: &str,
) -> Result<Option<HashMap<String, RopeValue>>, ConfigError> {
    let scaling_type_key = format!("{architecture}.rope.scaling.type");
    let Some(scaling_type) = gguf_optional_string(metadata, &scaling_type_key)? else {
        return Ok(None);
    };
    match scaling_type.as_str() {
        "none" | "default" => Ok(None),
        "linear" => {
            let factor_key = format!("{architecture}.rope.scaling.factor");
            let factor = gguf_optional_f32(metadata, &factor_key)?.ok_or_else(|| {
                invalid(format!("linear GGUF RoPE scaling is missing {factor_key}"))
            })?;
            Ok(Some(HashMap::from([
                ("rope_type".into(), RopeValue::String("linear".into())),
                ("factor".into(), RopeValue::Float(factor)),
            ])))
        }
        other => Err(invalid(format!(
            "GGUF RoPE scaling type {other:?} is unsupported"
        ))),
    }
}

fn gguf_string(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<String, ConfigError> {
    gguf_optional_string(metadata, key)?
        .ok_or_else(|| invalid(format!("GGUF metadata is missing required key {key:?}")))
}

fn gguf_optional_string(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<String>, ConfigError> {
    match metadata.get(key) {
        Some(MetadataValue::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(invalid(format!(
            "GGUF metadata key {key:?} has the wrong type"
        ))),
        None => Ok(None),
    }
}

fn gguf_i32(metadata: &HashMap<String, MetadataValue>, key: &str) -> Result<i32, ConfigError> {
    i32::try_from(gguf_i64(metadata, key)?)
        .map_err(|_| invalid(format!("GGUF metadata value {key:?} exceeds i32")))
}

fn gguf_i64(metadata: &HashMap<String, MetadataValue>, key: &str) -> Result<i64, ConfigError> {
    gguf_optional_i64(metadata, key)?
        .ok_or_else(|| invalid(format!("GGUF metadata is missing required key {key:?}")))
}

fn gguf_optional_i64(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<i64>, ConfigError> {
    match metadata.get(key) {
        Some(value) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| invalid(format!("GGUF metadata key {key:?} has the wrong type"))),
        None => Ok(None),
    }
}

fn gguf_f32(metadata: &HashMap<String, MetadataValue>, key: &str) -> Result<f32, ConfigError> {
    gguf_optional_f32(metadata, key)?
        .ok_or_else(|| invalid(format!("GGUF metadata is missing required key {key:?}")))
}

fn gguf_optional_f32(
    metadata: &HashMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<f32>, ConfigError> {
    match metadata.get(key) {
        Some(value) => value
            .as_f32()
            .map(Some)
            .ok_or_else(|| invalid(format!("GGUF metadata key {key:?} has the wrong type"))),
        None => Ok(None),
    }
}

fn normalize_model_args(mut source: ModelArgsSource) -> Result<ModelArgs, ConfigError> {
    if source.model_type == "phi3" {
        if source
            .hidden_act
            .as_deref()
            .is_some_and(|activation| activation != "silu")
        {
            return Err(invalid("Phi-4 requires the SiLU gated activation"));
        }
        if source
            .partial_rotary_factor
            .is_some_and(|factor| factor != 1.0)
        {
            return Err(invalid("Phi-4 requires full-head rotary encoding"));
        }
    }
    if source.num_key_value_heads == 0 {
        source.num_key_value_heads = source.num_attention_heads;
    }
    if source.head_dim == 0 {
        if source.num_attention_heads <= 0 {
            return Err(invalid(format!(
                "num_attention_heads must be positive, got {}",
                source.num_attention_heads
            )));
        }
        source.head_dim = source.hidden_size / source.num_attention_heads;
    }
    if source.max_position_embeddings == 0 {
        source.max_position_embeddings = 2048;
    }
    let layer_count = usize::try_from(source.num_hidden_layers).map_err(|_| {
        invalid(format!(
            "num_hidden_layers must be positive, got {}",
            source.num_hidden_layers
        ))
    })?;
    let attention_schedule = match normalize_hf_sliding_window(source.sliding_window)? {
        None => LayerSchedule::all_full(layer_count),
        Some(window) => LayerSchedule::all_sliding(layer_count, window),
    }
    .map_err(|error| invalid(error.to_string()))?;
    let quantization = match (source.quantization, source.quantization_config) {
        (Some(first), Some(second)) if first != second => {
            return Err(invalid(
                "Llama quantization and quantization_config disagree",
            ));
        }
        (Some(value), _) | (_, Some(value)) => Some(value),
        (None, None) => None,
    };
    let bf16 = matches!(
        source.dtype.as_deref().or(source.torch_dtype.as_deref()),
        Some("bfloat16")
    );
    let args = ModelArgs {
        model_type: source.model_type,
        hidden_size: source.hidden_size,
        num_hidden_layers: source.num_hidden_layers,
        intermediate_size: source.intermediate_size,
        num_attention_heads: source.num_attention_heads,
        rms_norm_eps: source.rms_norm_eps,
        vocab_size: source.vocab_size,
        num_key_value_heads: source.num_key_value_heads,
        max_position_embeddings: source.max_position_embeddings,
        rope_theta: source.rope_theta,
        packed_activation_dots: false,
        rotary_arithmetic: if bf16 {
            oi_kit_inference_nn::RotaryArithmetic::InputProducts
        } else {
            oi_kit_inference_nn::RotaryArithmetic::Native
        },
        attention_arithmetic: if bf16 {
            oi_kit_inference_nn::AttentionArithmetic::InputScores
        } else {
            oi_kit_inference_nn::AttentionArithmetic::Fused
        },
        rope_traditional: source.rope_traditional,
        head_dim: source.head_dim,
        tie_word_embeddings: source.tie_word_embeddings,
        attention_bias: source.attention_bias,
        mlp_bias: source.mlp_bias,
        rope_scaling: source.rope_scaling,
        attention_schedule,
        quantization,
        quantized_weights: None,
        quantized_weight_configs: None,
    };
    validate_model_args(&args)?;
    Ok(args)
}

fn normalize_hf_sliding_window(value: Option<Value>) -> Result<Option<u32>, ConfigError> {
    let Some(value) = value else { return Ok(None) };
    let Value::Number(number) = value else {
        return Err(invalid(format!(
            "sliding_window must be a positive integer or null, got {value}"
        )));
    };
    if let Some(window) = number.as_u64() {
        let window = u32::try_from(window)
            .map_err(|_| invalid(format!("sliding_window exceeds u32: {window}")))?;
        if window == 0 {
            return Err(invalid("sliding_window must be positive, got 0"));
        }
        return Ok(Some(window));
    }
    Err(invalid(format!(
        "sliding_window must be positive and use an integer encoding, got {number}"
    )))
}

fn validate_model_args(args: &ModelArgs) -> Result<(), ConfigError> {
    if !matches!(args.model_type.as_str(), "llama" | "mistral" | "phi3") {
        return Err(invalid(format!(
            "unsupported model type {:?}",
            args.model_type
        )));
    }
    if args.model_type == "phi3" && (args.attention_bias || args.mlp_bias) {
        return Err(invalid("Phi-4 projections do not have biases"));
    }
    for (name, value) in [
        ("hidden_size", args.hidden_size),
        ("num_hidden_layers", args.num_hidden_layers),
        ("intermediate_size", args.intermediate_size),
        ("num_attention_heads", args.num_attention_heads),
        ("num_key_value_heads", args.num_key_value_heads),
        ("vocab_size", args.vocab_size),
        ("max_position_embeddings", args.max_position_embeddings),
        ("head_dim", args.head_dim),
    ] {
        if value <= 0 {
            return Err(invalid(format!("{name} must be positive, got {value}")));
        }
    }
    if args.num_attention_heads % args.num_key_value_heads != 0 {
        return Err(invalid(format!(
            "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
            args.num_attention_heads, args.num_key_value_heads
        )));
    }
    for (name, heads) in [
        ("query projection", args.num_attention_heads),
        ("key/value projection", args.num_key_value_heads),
    ] {
        heads.checked_mul(args.head_dim).ok_or_else(|| {
            invalid(format!(
                "{name} width overflows i32: {heads} heads x head_dim {}",
                args.head_dim
            ))
        })?;
    }
    if args.attention_schedule.len() != args.num_hidden_layers as usize {
        return Err(invalid(format!(
            "Llama attention schedule has {} layers, expected {}",
            args.attention_schedule.len(),
            args.num_hidden_layers
        )));
    }
    if let Some(config) = &args.rope_scaling {
        validate_rope_scaling(config)?;
    }
    Ok(())
}

fn validate_rope_scaling(config: &HashMap<String, RopeValue>) -> Result<(), ConfigError> {
    crate::rotary::normalize_algorithm(Some(config))
        .map(|_| ())
        .map_err(invalid)
}

/// Returns the stable cache-compatibility fingerprint for this configuration.
pub fn prompt_cache_architecture_fingerprint(args: &ModelArgs) -> String {
    let rope_scaling = args.rope_scaling.as_ref().map_or_else(
        || "none".to_string(),
        |config| {
            let mut entries = config.iter().collect::<Vec<_>>();
            entries.sort_unstable_by_key(|(key, _)| key.as_str());
            entries
                .into_iter()
                .map(|(key, value)| {
                    let value = match value {
                        RopeValue::Float(value) => format!("f32:{:08x}", value.to_bits()),
                        RopeValue::String(value) => format!("string:{value}"),
                        RopeValue::Bool(value) => format!("bool:{value}"),
                    };
                    format!("{key}={value}")
                })
                .collect::<Vec<_>>()
                .join(";")
        },
    );
    let mut quantized_weights = args
        .quantized_weights
        .as_ref()
        .map(|weights| weights.iter().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    quantized_weights.sort_unstable();
    let mut quantized_weight_configs = args
        .quantized_weight_configs
        .as_ref()
        .map(|configs| {
            configs
                .iter()
                .map(|(name, config)| format!("{name}={config:?}"))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    quantized_weight_configs.sort_unstable();
    let reduction = args.normalization_reduction();
    derive_prompt_cache_architecture_fingerprint(
        "llama",
        [
            ("model_type", args.model_type.clone()),
            ("rotary_arithmetic", format!("{:?}", args.rotary_arithmetic)),
            (
                "attention_arithmetic",
                format!("{:?}", args.attention_arithmetic),
            ),
            ("hidden_size", args.hidden_size.to_string()),
            ("num_hidden_layers", args.num_hidden_layers.to_string()),
            ("intermediate_size", args.intermediate_size.to_string()),
            ("num_attention_heads", args.num_attention_heads.to_string()),
            ("num_key_value_heads", args.num_key_value_heads.to_string()),
            ("head_dim", args.head_dim.to_string()),
            (
                "rms_norm_eps",
                format!("{:08x}", args.rms_norm_eps.to_bits()),
            ),
            ("vocab_size", args.vocab_size.to_string()),
            (
                "max_position_embeddings",
                args.max_position_embeddings.to_string(),
            ),
            ("rope_theta", format!("{:08x}", args.rope_theta.to_bits())),
            ("rope_traditional", args.rope_traditional.to_string()),
            ("rope_scaling", rope_scaling),
            (
                "attention_schedule",
                args.attention_schedule.fingerprint_component(),
            ),
            ("tie_word_embeddings", args.tie_word_embeddings.to_string()),
            ("attention_bias", args.attention_bias.to_string()),
            ("mlp_bias", args.mlp_bias.to_string()),
            ("quantization", format!("{:?}", args.weight_quantization())),
            ("quantized_weights", quantized_weights.join(";")),
            (
                "quantized_weight_configs",
                quantized_weight_configs.join(";"),
            ),
        ]
        .into_iter()
        .chain(
            args.packed_activation_dots
                .then(|| ("packed_activation_dots", "true".into())),
        )
        .chain(
            (reduction != oi_kit_inference_nn::NormalizationReduction::Native)
                .then(|| ("normalization_reduction", format!("{reduction:?}"))),
        ),
    )
}

fn invalid(message: impl Into<String>) -> ConfigError {
    ConfigError::Invalid(message.into())
}

const fn default_true() -> bool {
    true
}
const fn default_rope_theta() -> f32 {
    10_000.0
}
