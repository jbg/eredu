//! Benchmark MLX PersonaPlex step execution.

use std::{path::PathBuf, time::Instant};

#[path = "support/realtime.rs"]
mod realtime_support;

use oi_kit_inference_architectures::moshi::personaplex_prompt::{
    AUDIO_TOKENS_PER_STREAM, SINE_TOKENS,
};
use oi_kit_inference_backend_mlx::native::{ExecutionContext, MlxRealtimeExecutionContext};
use oi_kit_inference_core::scheduler::RequestId;
use oi_kit_inference_core::QuantizationRequest;
use oi_kit_inference_core::RealtimeSampling;
use safemlx::{Array, Device, DeviceType, Stream};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let quantize_on_load = args.iter().any(|value| value == "--quantize-on-load");
    let positional = args
        .split(|value| value == "--quantize-on-load")
        .next()
        .unwrap_or_default();
    let model_dir = positional
        .first()
        .map(|value| PathBuf::from(value.as_str()))
        .or_else(|| std::env::var_os("OI_KIT_INFERENCE_PERSONAPLEX_DIR").map(PathBuf::from))
        .expect("usage: personaplex_step_bench <model-dir> [frames] [--quantize-on-load <cache-dir> <cache-bytes>]");
    let frames = positional
        .get(1)
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(64);

    println!("model_dir={}", model_dir.display());
    println!("frames={frames}");
    println!("quantize_on_load={quantize_on_load}");

    let ctx = ExecutionContext::new(Device::new(DeviceType::Gpu, 0));
    let stream = ctx.stream();
    let weights_ctx = ExecutionContext::new(Device::new(DeviceType::Cpu, 0));
    let weights_stream = weights_ctx.stream();

    if quantize_on_load {
        let index = args
            .iter()
            .position(|value| value == "--quantize-on-load")
            .unwrap();
        let directory = args
            .get(index + 1)
            .ok_or("quantization requires a prepared cache directory")?
            .into();
        let max_bytes = args
            .get(index + 2)
            .ok_or("quantization requires a prepared cache byte budget")?
            .parse()?;
        let cache = oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy {
            directory,
            max_bytes,
        };
        safemlx::memory::reset_peak_memory()?;
        let load_start = Instant::now();
        let backend = MlxRealtimeExecutionContext::new(stream, weights_stream);
        let mut model = realtime_support::load(
            &backend,
            match oi_kit_inference_architectures::realtime::prepare_realtime_model(
                &oi_kit_inference_architectures::realtime::RealtimeArtifactRequest::safetensors(
                    &model_dir,
                ),
            )? {
                oi_kit_inference_architectures::realtime::PreparedRealtimeArtifact::Moshi(
                    preparation,
                ) => preparation,
                _ => return Err("expected a Moshi-family realtime artifact".into()),
            },
            oi_kit_inference_runtime::NormalizedLoadRequest::with_quantization(
                QuantizationRequest::Affine {
                    group_size: 64,
                    bits: 4,
                },
            )
            .with_prepared_checkpoint_cache(cache),
        )?;
        stream.synchronize()?;
        println!("load_s={:.3}", load_start.elapsed().as_secs_f64());
        report_memory()?;
        benchmark_model(&backend, &mut model, frames, stream)?;
    } else {
        safemlx::memory::reset_peak_memory()?;
        let load_start = Instant::now();
        let preparation = match oi_kit_inference_architectures::realtime::prepare_realtime_model(
            &oi_kit_inference_architectures::realtime::RealtimeArtifactRequest::safetensors(
                &model_dir,
            ),
        )? {
            oi_kit_inference_architectures::realtime::PreparedRealtimeArtifact::Moshi(
                preparation,
            ) => preparation,
            _ => return Err("expected a Moshi-family realtime artifact".into()),
        };
        let backend = MlxRealtimeExecutionContext::new(stream, weights_stream);
        let mut model = realtime_support::load(
            &backend,
            preparation,
            oi_kit_inference_runtime::NormalizedLoadRequest::default(),
        )?;
        stream.synchronize()?;
        println!("load_s={:.3}", load_start.elapsed().as_secs_f64());
        report_memory()?;
        benchmark_model(&backend, &mut model, frames, stream)?;
    }
    Ok(())
}

fn report_memory() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "mlx_active_memory_bytes={}",
        safemlx::memory::active_memory()?
    );
    println!("mlx_peak_memory_bytes={}", safemlx::memory::peak_memory()?);
    println!(
        "mlx_cache_memory_bytes={}",
        safemlx::memory::cache_memory()?
    );
    Ok(())
}

fn benchmark_model(
    backend: &MlxRealtimeExecutionContext,
    model: &mut realtime_support::PreparedRealtime,
    frames: i32,
    stream: &Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    let input =
        Array::from_slice(&SINE_TOKENS, &[1, AUDIO_TOKENS_PER_STREAM as i32]).copy(stream)?;
    let _ = run_steps(backend, model, &input, 4, stream)?;
    let result = run_steps(backend, model, &input, frames, stream)?;
    report(
        "personaplex_step",
        &result.latencies_ms,
        result.emitted_frames,
        result.token_hash,
    );
    Ok(())
}

struct StepBenchResult {
    latencies_ms: Vec<f64>,
    emitted_frames: i32,
    token_hash: u64,
}

fn run_steps(
    backend: &MlxRealtimeExecutionContext,
    model: &mut realtime_support::PreparedRealtime,
    input: &Array,
    frames: i32,
    stream: &Stream,
) -> Result<StepBenchResult, Box<dyn std::error::Error>> {
    let request = RequestId::new(1);
    let mut scheduler =
        realtime_support::scheduler(backend, model, request, RealtimeSampling::greedy())?;
    let mut latencies_ms = Vec::with_capacity(frames as usize);
    let mut emitted_frames = 0;
    let mut token_hash = 0xcbf29ce484222325u64;

    for _ in 0..frames {
        let start = Instant::now();
        let output = realtime_support::run_frame(
            &mut scheduler,
            backend,
            model,
            request,
            realtime_support::frame(input)?,
        )?;
        if output.output_audio_tokens().is_some() {
            emitted_frames += 1;
        }
        stream.synchronize()?;
        latencies_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
        hash_token_slice(&mut token_hash, output.text_tokens());
        hash_token_slice(&mut token_hash, output.sampled_audio_tokens());
        if let Some(tokens) = output.output_audio_tokens() {
            hash_token_slice(&mut token_hash, tokens);
        } else {
            hash_value(&mut token_hash, u64::MAX);
        }
    }

    Ok(StepBenchResult {
        latencies_ms,
        emitted_frames,
        token_hash,
    })
}

fn hash_value(hash: &mut u64, value: u64) {
    for byte in value.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

fn hash_token_slice(hash: &mut u64, tokens: &[i32]) {
    for &value in tokens {
        hash_value(hash, value as i64 as u64);
    }
}

fn report(name: &str, latencies_ms: &[f64], emitted_frames: i32, token_hash: u64) {
    let mut sorted = latencies_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let total_ms = latencies_ms.iter().sum::<f64>();
    let mean_ms = total_ms / latencies_ms.len() as f64;
    println!("emitted_frames={emitted_frames}");
    println!("token_hash={token_hash:016x}");
    println!(
        "{name}_mean_ms={mean_ms:.3} {name}_p50_ms={:.3} {name}_p95_ms={:.3} {name}_p99_ms={:.3}",
        percentile(&sorted, 0.50),
        percentile(&sorted, 0.95),
        percentile(&sorted, 0.99)
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[index]
}
