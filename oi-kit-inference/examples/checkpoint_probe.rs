//! Emit reproducible MLX checkpoint correctness and performance evidence.
//!
//! The JSON sidecar contains provenance, token IDs, timings, and memory. The
//! SafeTensors sidecar contains the prefill logits and one row of logits for
//! every token fed through the decode cache.

use oi_kit_inference_runtime::text_session_driver::{PreparedTextPrompt, TextPromptView};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, ValueEnum};
use oi_kit_inference_backend_mlx::backend::MlxBackend;
use oi_kit_inference_backend_mlx::native::ExecutionContext;
use oi_kit_inference_core::{
    artifact::{inspect_artifact_source, ArtifactSource, CompanionSelection},
    backend::TextSessionNative,
    prepare_inspected_model, BackendSession as _, Completion as _, InputModality, ObservationValue,
    PreparedInputPart, PreparedInputPayload, TensorObservationData,
};
use oi_kit_inference_runtime::text_session_driver::TextDecodeInput;
use oi_kit_inference_text::tokenizer::Tokenizer;
use safemlx::{
    memory,
    ops::indexing::{NewAxis, TryIndexOp},
    Array, Device, DeviceType, Stream,
};
use safetensors::tensor::{serialize_to_file, Dtype as SafeDtype, TensorView};
use serde::{Deserialize, Serialize};

type LoadedSession = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
    MlxBackend<'static>,
    oi_kit_inference_backend_mlx::native::MlxSessionMechanisms,
>;

const SCHEMA_VERSION: u32 = 4;
const DEFAULT_PROMPT: &str = "The capital of France is";

#[derive(Debug, Parser)]
#[command(
    about = "Probe a local model checkpoint and emit JSON plus SafeTensors evidence",
    after_help = "Example:\n  cargo run -p oi-kit-inference --no-default-features --features mlx,cuda --example checkpoint_probe -- --model snapshots/model --device gpu --output validation/results/model"
)]
struct Args {
    /// Local Hugging Face directory or GGUF file.
    #[arg(long)]
    model: PathBuf,

    /// Explicit GGUF vision projector companion.
    #[arg(long)]
    projector: Option<PathBuf>,

    /// Reference JSON with ordered text spans and projected image embeddings.
    #[arg(long, conflicts_with_all = ["prompt", "input_ids", "teacher_forced_ids"])]
    image_reference: Option<PathBuf>,

    /// Optional JSON ResidencyPlan for host-windowed or disk-streamed validation.
    #[arg(long)]
    residency_plan: Option<PathBuf>,

    /// Optional JSON ExpertCachePlan for independently cached routed parameters.
    #[arg(long)]
    expert_cache_plan: Option<PathBuf>,

    /// Prepare reusable projection layouts at load with this shared conversion budget in bytes.
    #[arg(long)]
    prepare_projection_layouts_bytes: Option<u64>,

    /// Optional affine load-time quantization (bits per weight).
    #[arg(long)]
    quantization_bits: Option<i32>,

    /// Directory for file-backed prepared weights.
    #[arg(long, requires = "prepared_cache_bytes")]
    prepared_cache_dir: Option<PathBuf>,

    /// Maximum bytes for file-backed prepared weights.
    #[arg(long, requires = "prepared_cache_dir")]
    prepared_cache_bytes: Option<u64>,

    /// Group size for affine load-time quantization.
    #[arg(long, default_value_t = 64)]
    quantization_group_size: i32,

    /// Execution device.
    #[arg(long, value_enum, default_value_t = DeviceKind::Gpu)]
    device: DeviceKind,

    /// Device index (normally zero for a single-GPU job).
    #[arg(long, default_value_t = 0)]
    device_index: i32,

    /// Text to tokenize. Ignored only when --input-ids is supplied.
    #[arg(long)]
    prompt: Option<String>,

    /// Exact comma-delimited prompt token IDs; bypasses tokenization.
    #[arg(long, value_delimiter = ',', num_args = 1.., conflicts_with = "prompt")]
    input_ids: Option<Vec<u32>>,

    /// Ask the tokenizer to add its configured special tokens.
    #[arg(long, default_value_t = false)]
    add_special_tokens: bool,

    /// Number of greedy tokens to feed through the cache when no teacher-forced IDs are given.
    #[arg(long, default_value_t = 16)]
    decode_steps: usize,

    /// Exact comma-delimited decode tokens to feed; overrides --decode-steps.
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    teacher_forced_ids: Option<Vec<u32>>,

    /// Limit each shared plain-text prefill invocation to this many tokens.
    #[arg(long, conflicts_with_all = ["image_reference", "activation_prefix"])]
    prefill_chunk_tokens: Option<std::num::NonZeroUsize>,

    /// Untimed full runs before the measured run.
    #[arg(long, default_value_t = 1)]
    warmup_runs: usize,

    /// Collect decoder visit outputs whose path is this prefix plus a numeric visit and ".output".
    #[arg(long, value_name = "UNIT_PREFIX")]
    activation_prefix: Option<String>,

    /// Output prefix; `.json` and `.safetensors` are appended/replaced.
    #[arg(long)]
    output: PathBuf,

    /// Replace existing probe artifacts.
    #[arg(long, default_value_t = false)]
    overwrite: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DeviceKind {
    Cpu,
    Gpu,
}

impl DeviceKind {
    fn mlx(self) -> DeviceType {
        match self {
            Self::Cpu => DeviceType::Cpu,
            Self::Gpu => DeviceType::Gpu,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Debug, Serialize)]
struct ReplayActivityReport {
    recordings: u64,
    hits: u64,
    misses: u64,
    replayed_operations: u64,
    encoded_regions: u64,
    scratch_allocated_bytes: u64,
    join_commit_deferrals: u64,
}

impl From<safemlx::transforms::graph_replay::ReplayActivity> for ReplayActivityReport {
    fn from(value: safemlx::transforms::graph_replay::ReplayActivity) -> Self {
        Self {
            recordings: value.recordings,
            hits: value.hits,
            misses: value.misses,
            replayed_operations: value.replayed_operations,
            encoded_regions: value.encoded_regions,
            scratch_allocated_bytes: value.scratch_allocated_bytes,
            join_commit_deferrals: value.join_commit_deferrals,
        }
    }
}

#[derive(Debug, Serialize)]
struct ReplayReport {
    prefill: ReplayActivityReport,
    decode: ReplayActivityReport,
}

#[derive(Debug, Serialize)]
struct ProbeReport {
    schema_version: u32,
    model: ModelReport,
    runtime: RuntimeReport,
    input: InputReport,
    output: OutputReport,
    timings: TimingReport,
    memory: MemoryReport,
    fixed_shape_replay: ReplayReport,
}

#[derive(Debug, Serialize)]
struct ModelReport {
    checkpoint_path: String,
    model_family: String,
    effective_model_type: String,
}

#[derive(Debug, Serialize)]
struct RuntimeReport {
    crate_name: &'static str,
    crate_version: &'static str,
    os: &'static str,
    arch: &'static str,
    cuda_feature: bool,
    device_type: &'static str,
    device_index: i32,
    device_description: String,
    execution_plan: oi_kit_inference_core::ExecutionPlan,
}

#[derive(Debug, Serialize)]
struct InputReport {
    prompt: Option<String>,
    add_special_tokens: bool,
    token_ids: Vec<u32>,
    token_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_reference: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct OutputReport {
    tensor_file: String,
    tensors: BTreeMap<&'static str, TensorReport>,
    fed_token_ids: Vec<u32>,
    greedy_token_ids: Vec<u32>,
    decoded_greedy_tokens: Option<String>,
}

#[derive(Debug, Serialize)]
struct TensorReport {
    dtype: &'static str,
    shape: Vec<usize>,
    semantics: &'static str,
}

#[derive(Debug, Serialize)]
struct TimingReport {
    scope: &'static str,
    load_wall_seconds: f64,
    warmup_runs: usize,
    warmup_wall_seconds: f64,
    prefill_wall_seconds: f64,
    prefill_invocations: usize,
    prefill_tokens_per_wall_second: Option<f64>,
    decode_wall_seconds: Vec<f64>,
    decode_total_wall_seconds: f64,
    decode_tokens_per_wall_second: Option<f64>,
}

#[derive(Debug, Serialize)]
struct MemoryReport {
    units: &'static str,
    scope: &'static str,
    after_load: MemorySnapshot,
    retained_conversion_bytes_after_load: Option<u64>,
    before_measured_run: MemorySnapshot,
    after_measured_run: MemorySnapshot,
    measured_run_peak_active_bytes: usize,
    process_peak_rss_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
struct MemorySnapshot {
    active_bytes: usize,
    cache_bytes: usize,
    peak_active_bytes: usize,
}

struct RunOutput {
    prefill_logits: Vec<f32>,
    decode_logits: Vec<f32>,
    vocab_size: usize,
    fed_token_ids: Vec<u32>,
    greedy_token_ids: Vec<u32>,
    prefill_wall: Duration,
    prefill_invocations: usize,
    decode_wall: Vec<Duration>,
    activations: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
    fixed_shape_replay: ReplayReport,
}

struct VisitObserver<'a> {
    prefix: &'a str,
    stream: &'a Stream,
    invocation: usize,
    split_prefill: bool,
    remaining_bytes: usize,
    activations: BTreeMap<String, (Vec<usize>, Vec<u8>)>,
}

impl
    oi_kit_inference_runtime::ActivationObserver<
        oi_kit_inference_backend_mlx::MlxTensor,
        oi_kit_inference_backend_mlx::backend::error::Error,
    > for VisitObserver<'_>
{
    fn observe(
        &mut self,
        path: &str,
        value: &oi_kit_inference_backend_mlx::MlxTensor,
    ) -> Result<(), oi_kit_inference_backend_mlx::backend::error::Error> {
        use oi_kit_inference_backend_mlx::backend::error::Error;
        let Some(visit) = path
            .strip_prefix(self.prefix)
            .and_then(|path| path.strip_suffix(".output"))
            .and_then(|visit| visit.parse::<usize>().ok())
        else {
            return Ok(());
        };
        let name = oi_kit_inference_evaluation::checkpoint_activation_key(self.invocation, visit);
        let array = value.as_array();
        self.remaining_bytes = array
            .size()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| self.remaining_bytes.checked_sub(bytes))
            .ok_or_else(|| Error::ArchitectureModel("activation trace exceeds 64 MiB".into()))?;
        let shape: Vec<usize> = array
            .shape()
            .iter()
            .map(|&extent| extent as usize)
            .collect();
        let data = array
            .as_dtype(safemlx::Dtype::Float32, self.stream)?
            .contiguous(false, self.stream)?
            .into_evaluated()?;
        let bytes = f32_bytes(data.as_slice());
        if let Some((existing, values)) = self.activations.get_mut(&name) {
            let (total, positions) = match (existing.as_mut_slice(), shape.as_slice()) {
                ([1, total, existing_width], [1, positions, width])
                    if self.split_prefill && self.invocation == 0 && *existing_width == *width =>
                {
                    (total, positions)
                }
                _ => {
                    return Err(Error::ArchitectureModel(format!(
                        "duplicate or incompatible activation {name}"
                    )));
                }
            };
            *total += positions;
            values.extend(bytes);
        } else {
            self.activations.insert(name, (shape, bytes));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct ImageReference {
    input: ImageReferenceInput,
    output: ImageReferenceOutput,
}

#[derive(Deserialize)]
struct ImageReferenceInput {
    text_segments: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct ImageReferenceOutput {
    tensor_file: PathBuf,
    fed_token_ids: Vec<u32>,
}

struct ReplayedImagePrompt {
    tokens: Vec<u32>,
    forced: Vec<u32>,
    parts: Vec<PreparedInputPart<Array>>,
}

fn replay_image_prompt(
    path: &Path,
    stream: &Stream,
    weights_stream: &Stream,
) -> Result<ReplayedImagePrompt> {
    let reference: ImageReference = serde_json::from_slice(&fs::read(path)?)?;
    let mut segments = reference.input.text_segments.into_iter();
    let initial = segments.next().context("reference is missing text spans")?;
    ensure!(segments.len() > 0, "reference is missing image spans");
    let tensor_file = path.with_file_name(reference.output.tensor_file);
    let tensors = Array::load_safetensors(tensor_file, weights_stream)?;
    let mut token_ids = Vec::new();
    let mut parts = Vec::new();
    let mut add_text = |ids: Vec<u32>, parts: &mut Vec<_>| -> Result<()> {
        if !ids.is_empty() {
            parts.push(
                oi_kit_inference_backend_mlx::backend::runtime::media::input::token_ids_part(
                    &Array::from(ids.as_slice()).try_index_device(NewAxis, stream)?,
                )?,
            );
            token_ids.extend(ids);
        }
        Ok(())
    };
    add_text(initial, &mut parts)?;
    for (index, ids) in segments.enumerate() {
        let key = format!("input.image_embeddings.{index}");
        let embedding = tensors
            .get(&key)
            .with_context(|| format!("missing {key}"))?;
        parts.push(PreparedInputPart::new(
            InputModality::Image,
            PreparedInputPayload::Embeddings(embedding.try_index_device(NewAxis, stream)?),
            [],
        )?);
        add_text(ids, &mut parts)?;
    }
    Ok(ReplayedImagePrompt {
        tokens: token_ids,
        forced: reference.output.fed_token_ids,
        parts,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.device_index >= 0,
        "--device-index must be non-negative"
    );
    ensure!(
        args.model.is_dir() || args.model.is_file(),
        "checkpoint path does not exist: {}",
        args.model.display()
    );

    let json_path = args.output.with_extension("json");
    let tensor_path = args.output.with_extension("safetensors");
    ensure_distinct_outputs(&json_path, &tensor_path)?;
    ensure_output_policy(&json_path, &tensor_path, args.overwrite)?;
    create_parent(&json_path)?;
    create_parent(&tensor_path)?;

    let device = Device::new(args.device.mlx(), args.device_index);
    let device_description = device.to_string();
    let context = ExecutionContext::new(device);
    let stream = context.stream();
    let weights_context = ExecutionContext::new(Device::new(DeviceType::Cpu, 0));
    let weights_stream = weights_context.stream();
    let backend = oi_kit_inference_backend_mlx::native::backend(stream, weights_stream);

    memory::reset_peak_memory()?;
    let load_started = Instant::now();
    let residency = args
        .residency_plan
        .as_ref()
        .map(|path| -> Result<oi_kit_inference_core::ResidencyPlan> {
            Ok(serde_json::from_slice(&fs::read(path)?)?)
        })
        .transpose()?
        .unwrap_or(oi_kit_inference_core::ResidencyPlan::FullyResident);
    let transformation = args.quantization_bits.map_or(
        oi_kit_inference_core::WeightTransformationPlan::PreserveCheckpoint,
        |bits| oi_kit_inference_core::WeightTransformationPlan::Affine {
            bits,
            group_size: args.quantization_group_size,
        },
    );
    let mut execution_plan = oi_kit_inference_core::ExecutionPlan::fully_resident(
        oi_kit_inference_core::DevicePlan::new(
            "mlx",
            format!("{}:{}", args.device.label(), args.device_index),
        )?,
    )
    .with_residency(residency)
    .with_weight_transformation(transformation);
    if let Some(max_bytes) = args.prepare_projection_layouts_bytes {
        execution_plan = execution_plan.with_parameter_conversion_retention(Some(
            oi_kit_inference_core::residency::ParameterConversionRetentionPolicy::PrecomputeLayouts {
                max_bytes,
            },
        ));
    }
    if let Some(path) = &args.expert_cache_plan {
        execution_plan =
            execution_plan.with_expert_cache(Some(serde_json::from_slice(&fs::read(path)?)?));
    }
    if let Some((directory, max_bytes)) = args
        .prepared_cache_dir
        .clone()
        .zip(args.prepared_cache_bytes)
    {
        execution_plan = execution_plan.with_prepared_checkpoint_cache(
            oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy {
                directory,
                max_bytes,
            },
        );
    }
    let normalized = oi_kit_inference_runtime::NormalizedLoadRequest::from_execution_plan(
        &execution_plan,
        oi_kit_inference_runtime::ResidencyDiagnostics::default(),
        None,
    )?;
    let normalized = if args.image_reference.is_some() {
        let processor =
            oi_kit_inference_runtime::ProcessorSelectionRequest::new([InputModality::Image])
                .with_projected_embeddings(true);
        normalized.with_media_execution(oi_kit_inference_runtime::MediaLoadRequest::Required(
            oi_kit_inference_runtime::MediaExecutionPolicy::new(processor)?,
        ))
    } else {
        normalized
    };
    let source = ArtifactSource::new(&args.model);
    let source = if let Some(projector) = args.projector.clone() {
        source.with_projector(CompanionSelection::Explicit(projector))
    } else {
        source
    };
    let inspection = inspect_artifact_source(
        &source,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
    )?;
    let model = prepare_inspected_model::<_, _, oi_kit_inference_runtime::ModelLoadFacts<_>>(
        &backend,
        inspection,
        oi_kit_inference_core::ModelLoadOptions::new(normalized),
    )
    .with_context(|| format!("failed to load checkpoint {}", args.model.display()))?;
    let model_family = "selected-by-architecture-plan".to_owned();
    let effective_model_type = "selected-by-architecture-plan".to_owned();
    let mut runtime =
        oi_kit_inference_core::ModelRuntime::install::<LoadedSession>(backend, model)?;
    runtime.backend().synchronize()?;
    weights_stream.synchronize()?;
    let load_wall = load_started.elapsed();
    let after_load = memory_snapshot()?;
    let retained_conversion_bytes_after_load = runtime
        .session()
        .residency_report()?
        .filter(|report| report.device_parameter_conversions().is_some())
        .map(|report| report.device_parameter_conversion_bytes());

    let prompt = args.prompt.as_deref().unwrap_or(DEFAULT_PROMPT);
    let replay = args
        .image_reference
        .as_deref()
        .map(|path| replay_image_prompt(path, stream, weights_stream))
        .transpose()?;
    let (prompt_text, input_ids) = match (&replay, args.input_ids) {
        (Some(replay), _) => (None, replay.tokens.clone()),
        (_, Some(ids)) => (None, ids),
        (_, None) => {
            let tokenizer = Tokenizer::from_file(args.model.join("tokenizer.json"))
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            let ids = tokenizer
                .encode(prompt, args.add_special_tokens)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?
                .get_ids()
                .to_vec();
            (Some(prompt.to_owned()), ids)
        }
    };
    ensure!(
        !input_ids.is_empty() || replay.is_some(),
        "the prompt encoded to zero tokens"
    );
    let text_part;
    let (parts, forced_ids) = if let Some(replay) = &replay {
        (replay.parts.as_slice(), Some(replay.forced.as_slice()))
    } else {
        let tokens = Array::from(input_ids.as_slice()).try_index_device(NewAxis, stream)?;
        text_part = [
            oi_kit_inference_backend_mlx::backend::runtime::media::input::token_ids_part(&tokens)?,
        ];
        (text_part.as_slice(), args.teacher_forced_ids.as_deref())
    };
    let prompt = PreparedTextPrompt::from(TextPromptView::new(parts));
    let decode_steps = forced_ids.map_or(args.decode_steps, <[u32]>::len);
    let warmup_started = Instant::now();
    for _ in 0..args.warmup_runs {
        run_probe(
            &mut runtime,
            args.prefill_chunk_tokens,
            prompt.clone(),
            forced_ids,
            decode_steps,
            stream,
            None,
            false,
        )?;
    }
    let warmup_wall = warmup_started.elapsed();

    memory::reset_peak_memory()?;
    let before_measured_run = memory_snapshot()?;
    let run = run_probe(
        &mut runtime,
        args.prefill_chunk_tokens,
        prompt,
        forced_ids,
        decode_steps,
        stream,
        args.activation_prefix.as_deref(),
        replay.is_some(),
    )?;
    let after_measured_run = memory_snapshot()?;
    let measured_run_peak_active_bytes = memory::peak_memory()?;

    write_tensors(&tensor_path, &input_ids, &run)?;

    let decode_total_wall: Duration = run.decode_wall.iter().copied().sum();
    let prefill_tokens_per_wall_second = (!run.prefill_wall.is_zero())
        .then(|| input_ids.len() as f64 / run.prefill_wall.as_secs_f64());
    let decode_tokens_per_wall_second = (!run.fed_token_ids.is_empty()
        && !decode_total_wall.is_zero())
    .then(|| run.fed_token_ids.len() as f64 / decode_total_wall.as_secs_f64());

    let tensors = tensor_report(&input_ids, &run);
    // Under teacher forcing these are independent predictions conditioned on
    // the supplied path, not one contiguous generated sequence.
    let decoded_greedy_tokens = if forced_ids.is_none() {
        Tokenizer::from_file(args.model.join("tokenizer.json"))
            .ok()
            .and_then(|tokenizer| tokenizer.decode(&run.greedy_token_ids, false).ok())
    } else {
        None
    };
    let report = ProbeReport {
        schema_version: SCHEMA_VERSION,
        model: ModelReport {
            checkpoint_path: args.model.display().to_string(),
            model_family,
            effective_model_type,
        },
        runtime: RuntimeReport {
            crate_name: env!("CARGO_PKG_NAME"),
            crate_version: env!("CARGO_PKG_VERSION"),
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            cuda_feature: cfg!(feature = "cuda"),
            device_type: args.device.label(),
            device_index: args.device_index,
            device_description,
            execution_plan,
        },
        input: InputReport {
            prompt: prompt_text,
            add_special_tokens: args.add_special_tokens,
            token_count: input_ids.len(),
            token_ids: input_ids,
            image_reference: args.image_reference,
        },
        output: OutputReport {
            tensor_file: tensor_path.display().to_string(),
            tensors,
            fed_token_ids: run.fed_token_ids,
            greedy_token_ids: run.greedy_token_ids,
            decoded_greedy_tokens,
        },
        timings: TimingReport {
            scope: "wall timings cover graph construction and exact model-submission completion; logit readback and serialization are excluded",
            load_wall_seconds: load_wall.as_secs_f64(),
            warmup_runs: args.warmup_runs,
            warmup_wall_seconds: warmup_wall.as_secs_f64(),
            prefill_wall_seconds: run.prefill_wall.as_secs_f64(),
            prefill_invocations: run.prefill_invocations,
            prefill_tokens_per_wall_second,
            decode_wall_seconds: durations_as_seconds(&run.decode_wall),
            decode_total_wall_seconds: decode_total_wall.as_secs_f64(),
            decode_tokens_per_wall_second,
        },
        fixed_shape_replay: run.fixed_shape_replay,
        memory: MemoryReport {
            units: "bytes",
            scope: "MLX allocator counters; process_peak_rss_bytes is OS-wide process peak RSS",
            after_load,
            retained_conversion_bytes_after_load,
            before_measured_run,
            after_measured_run,
            measured_run_peak_active_bytes,
            process_peak_rss_bytes: process_peak_rss_bytes(),
        },
    };

    let json = serde_json::to_vec_pretty(&report)?;
    fs::write(&json_path, json)
        .with_context(|| format!("failed to write {}", json_path.display()))?;
    println!("json={}", json_path.display());
    println!("safetensors={}", tensor_path.display());
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "The probe accepts independent sampling and instrumentation controls"
)]
fn run_probe(
    runtime: &mut oi_kit_inference_core::ModelRuntime<MlxBackend<'static>, LoadedSession>,
    chunk_limit: Option<std::num::NonZeroUsize>,
    mut prompt: PreparedTextPrompt<Array>,
    teacher_forced_ids: Option<&[u32]>,
    decode_steps: usize,
    stream: &Stream,
    activation_prefix: Option<&str>,
    split_prefill: bool,
) -> Result<RunOutput> {
    use oi_kit_inference_core::backend::TextOperationDriver;
    let (backend, session) = runtime.parts_mut();
    session.reset(backend)?;
    let mut chunk_state = chunk_limit
        .map(|limit| -> Result<_> {
            <LoadedSession as TextOperationDriver<MlxBackend<'static>>>::text_prefill_chunking_support(
                session,
            )
                .map_err(anyhow::Error::msg)?;
            let config = oi_kit_inference_core::TextGenerationConfig::new(
                oi_kit_inference_core::resolve_generation_config(None, Default::default())?,
            )
            .with_prefill_chunk_policy(oi_kit_inference_core::PrefillChunkPolicy::Bounded(limit));
            Ok((limit, session.start_text_generation(backend, config)?))
        })
        .transpose()?;
    use safemlx::transforms::graph_replay::replay_activity;
    let before_prefill = replay_activity();
    let prefill_started = Instant::now();
    let mut prefill_invocations = 1;
    if let Some((limit, state)) = &mut chunk_state {
        while LoadedSession::prefill_text_prefix(runtime, &mut prompt, *limit, state)? {
            prefill_invocations += 1;
        }
    }
    let (backend, session) = runtime.parts_mut();
    let mut observer = activation_prefix.map(|prefix| VisitObserver {
        prefix,
        stream,
        invocation: 0,
        split_prefill,
        remaining_bytes: 64 * 1024 * 1024,
        activations: BTreeMap::new(),
    });
    type Native = oi_kit_inference_backend_mlx::native::MlxSessionMechanisms;
    let publish = <Native as TextSessionNative<MlxBackend<'static>>>::publish_scores;
    let prefill = if let Some(observer) = &mut observer {
        let submission = session.advance_observed_prefill(backend, Ok(prompt), None, observer)?;
        submission.completion.wait()?;
        ensure!(
            !observer.activations.is_empty(),
            "no decoder visits match the activation prefix"
        );
        publish(submission.output, true)
    } else {
        session.prefill(backend, prompt)?.wait()?
    };
    let prefill_wall = prefill_started.elapsed();
    let before_decode = replay_activity();
    let (prefill_logits, vocab_size) = copy_logits(session, backend, &prefill)?;
    let mut greedy_token_ids = vec![argmax(&prefill_logits)?];
    let mut fed_token_ids = Vec::with_capacity(decode_steps);
    let mut decode_logits = Vec::with_capacity(decode_steps.saturating_mul(vocab_size));
    let mut decode_wall = Vec::with_capacity(decode_steps);

    for step in 0..decode_steps {
        let token_id = teacher_forced_ids
            .map(|ids| ids[step])
            .unwrap_or_else(|| *greedy_token_ids.last().expect("prefill prediction exists"));
        fed_token_ids.push(token_id);
        let token = Array::from(&[token_id][..]).try_index_device(NewAxis, stream)?;

        let wall_started = Instant::now();
        let logits = if let Some(observer) = &mut observer {
            observer.invocation = step + 1;
            let before = observer.activations.len();
            let submission = session.advance_observed_decode(
                backend,
                TextDecodeInput::TokenId(token_id),
                observer,
            )?;
            submission.completion.wait()?;
            ensure!(
                observer.activations.len() > before,
                "cached decode produced no visit activations"
            );
            publish(submission.output, true)
        } else {
            session.decode(backend, token)?.wait()?
        };
        let wall_elapsed = wall_started.elapsed();
        let (values, step_vocab_size) = copy_logits(session, backend, &logits)?;
        ensure!(
            step_vocab_size == vocab_size,
            "vocabulary changed from {vocab_size} to {step_vocab_size} at decode step {step}"
        );
        greedy_token_ids.push(argmax(&values)?);
        decode_logits.extend(values);
        decode_wall.push(wall_elapsed);
    }

    Ok(RunOutput {
        fixed_shape_replay: ReplayReport {
            prefill: before_decode.since(before_prefill).into(),
            decode: replay_activity().since(before_decode).into(),
        },
        prefill_logits,
        decode_logits,
        vocab_size,
        fed_token_ids,
        greedy_token_ids,
        prefill_wall,
        prefill_invocations,
        decode_wall,
        activations: observer
            .map(|observer| observer.activations)
            .unwrap_or_default(),
    })
}

fn copy_logits(
    session: &LoadedSession,
    backend: &MlxBackend<'static>,
    output: &oi_kit_inference_backend_mlx::native::MlxModelOutput,
) -> Result<(Vec<f32>, usize)> {
    let observations = session.observe_output(backend, output)?;
    let tensor = match observations.get(oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH) {
        Some(ObservationValue::Tensor(tensor)) => tensor,
        Some(_) => anyhow::bail!(
            "{} observation is not a tensor",
            oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH
        ),
        None => anyhow::bail!(
            "selected backend rank did not observe {}",
            oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH
        ),
    };
    let shape = tensor.shape();
    ensure!(
        shape.len() == 2 && shape[0] == 1 && shape[1] > 0,
        "expected logits shaped [1, vocab], got {shape:?}"
    );
    let values = match tensor.data() {
        TensorObservationData::F32(values) => values.clone(),
        _ => anyhow::bail!(
            "{} observation is not F32",
            oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH
        ),
    };
    Ok((values, shape[1]))
}

fn argmax(values: &[f32]) -> Result<u32> {
    let (index, _) = values
        .iter()
        .enumerate()
        .filter(|(_, value)| !value.is_nan())
        .reduce(|best, candidate| {
            if candidate.1 > best.1 {
                candidate
            } else {
                best
            }
        })
        .context("cannot choose argmax from empty or all-NaN logits")?;
    u32::try_from(index).context("vocabulary index does not fit in u32")
}

fn write_tensors(path: &Path, input_ids: &[u32], run: &RunOutput) -> Result<()> {
    let input_bytes = u32_bytes(input_ids);
    let fed_bytes = u32_bytes(&run.fed_token_ids);
    let greedy_bytes = u32_bytes(&run.greedy_token_ids);
    let prefill_bytes = f32_bytes(&run.prefill_logits);
    let decode_bytes = f32_bytes(&run.decode_logits);
    let mut views = Vec::from([
        (
            "input.token_ids",
            TensorView::new(SafeDtype::U32, vec![input_ids.len()], &input_bytes)?,
        ),
        (
            "output.fed_token_ids",
            TensorView::new(SafeDtype::U32, vec![run.fed_token_ids.len()], &fed_bytes)?,
        ),
        (
            "output.greedy_token_ids",
            TensorView::new(
                SafeDtype::U32,
                vec![run.greedy_token_ids.len()],
                &greedy_bytes,
            )?,
        ),
        (
            "prefill.logits",
            TensorView::new(SafeDtype::F32, vec![1, run.vocab_size], &prefill_bytes)?,
        ),
        (
            "decode.logits",
            TensorView::new(
                SafeDtype::F32,
                vec![run.fed_token_ids.len(), run.vocab_size],
                &decode_bytes,
            )?,
        ),
    ]);
    for (name, (shape, data)) in &run.activations {
        views.push((
            name.as_str(),
            TensorView::new(SafeDtype::F32, shape.clone(), data)?,
        ));
    }
    let metadata = HashMap::from([
        ("schema_version".to_owned(), SCHEMA_VERSION.to_string()),
        (
            "decode_semantics".to_owned(),
            "row i is the next-token logits after feeding output.fed_token_ids[i]".to_owned(),
        ),
    ]);
    serialize_to_file(views, Some(metadata), path)
        .with_context(|| format!("failed to write {}", path.display()))
}

fn tensor_report(input_ids: &[u32], run: &RunOutput) -> BTreeMap<&'static str, TensorReport> {
    BTreeMap::from([
        (
            "decode.logits",
            TensorReport {
                dtype: "F32",
                shape: vec![run.fed_token_ids.len(), run.vocab_size],
                semantics: "row i predicts the token after fed_token_ids[i]",
            },
        ),
        (
            "input.token_ids",
            TensorReport {
                dtype: "U32",
                shape: vec![input_ids.len()],
                semantics: "exact prompt IDs supplied to the model",
            },
        ),
        (
            "output.fed_token_ids",
            TensorReport {
                dtype: "U32",
                shape: vec![run.fed_token_ids.len()],
                semantics: "tokens appended to the KV cache",
            },
        ),
        (
            "output.greedy_token_ids",
            TensorReport {
                dtype: "U32",
                shape: vec![run.greedy_token_ids.len()],
                semantics: "argmax of prefill logits followed by every decode row",
            },
        ),
        (
            "prefill.logits",
            TensorReport {
                dtype: "F32",
                shape: vec![1, run.vocab_size],
                semantics: "next-token logits after the full prompt",
            },
        ),
    ])
}

fn memory_snapshot() -> Result<MemorySnapshot> {
    Ok(MemorySnapshot {
        active_bytes: memory::active_memory()?,
        cache_bytes: memory::cache_memory()?,
        peak_active_bytes: memory::peak_memory()?,
    })
}

fn durations_as_seconds(values: &[Duration]) -> Vec<f64> {
    values.iter().map(Duration::as_secs_f64).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn ensure_distinct_outputs(json: &Path, tensors: &Path) -> Result<()> {
    if json == tensors {
        bail!("JSON and SafeTensors output paths must differ");
    }
    Ok(())
}

fn ensure_output_policy(json: &Path, tensors: &Path, overwrite: bool) -> Result<()> {
    if !overwrite {
        ensure!(
            !json.exists(),
            "refusing to replace {}; pass --overwrite to replace probe artifacts",
            json.display()
        );
        ensure!(
            !tensors.exists(),
            "refusing to replace {}; pass --overwrite to replace probe artifacts",
            tensors.display()
        );
    }
    Ok(())
}

fn create_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    Ok(())
}

fn process_peak_rss_bytes() -> Option<u64> {
    safemlx::system::process_usage().map(|usage| usage.peak_rss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_ignores_nan_and_uses_first_for_ties() {
        assert_eq!(argmax(&[f32::NAN, 4.0, 4.0, 3.0]).unwrap(), 1);
    }
}
