//! Minimal MLX sparse-cache Ring expert-parallel generation probe.

use oi_kit_inference_backend_mlx::native::DeviceAssignment;
use oi_kit_inference_core::{
    load_model, GenerationConfigOverrides, ModelRuntime, TextGeneration, TextGenerationConfig,
    TokenOutput,
};
use oi_kit_inference_runtime::{
    OrdinaryWeightResidency, ParameterBankLoadOptions, WeightResidency,
};
use safemlx::{
    distributed::{self, Backend},
    DeviceType, Stream,
};

type LoadedSession<'a> = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
    oi_kit_inference_backend_mlx::backend::MlxBackend<'a>,
    oi_kit_inference_backend_mlx::native::MlxSessionMechanisms,
>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = std::env::args()
        .nth(1)
        .ok_or("usage: expert_parallel_generate MODEL_DIR")?;
    let group = distributed::init(true, Backend::Ring)?;
    let local_index = std::env::var("LOCAL_RANK")
        .ok()
        .and_then(|rank| rank.parse().ok())
        .unwrap_or(0);
    let topology = oi_kit_inference_core::ParallelRankTopology::new(
        oi_kit_inference_core::ParallelTopology::new(1, 1, group.size(), 1)?,
        group.rank(),
    )?;
    let device = DeviceAssignment::new(DeviceType::Gpu, local_index);
    let stream = Stream::new_with_device(&device.device()?);
    let weights_stream = Stream::new_with_device(&device.device()?);
    let normalized = oi_kit_inference_runtime::NormalizedLoadRequest::default()
        .with_weight_residency(WeightResidency::with_independent_parameter_banks(
            OrdinaryWeightResidency::LayerwiseHost(Default::default()),
            ParameterBankLoadOptions::default(),
        ));
    let parallel = oi_kit_inference_runtime::ParallelLoadRequest::new(
        topology,
        oi_kit_inference_runtime::PipelineWireContract::new(
            oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
        ),
        1,
        4096,
        oi_kit_inference_core::communication::CommunicationCompletionPolicy::new(
            std::time::Duration::from_secs(30),
            oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
        )?,
    )?;
    let options =
        oi_kit_inference_core::ModelLoadOptions::new(normalized.with_parallel_execution(parallel)?)
            .with_placement(device);
    let backend =
        oi_kit_inference_backend_mlx::native::distributed_backend(&stream, &weights_stream, &group);
    let model = load_model::<
        oi_kit_inference_backend_mlx::backend::MlxBackend<'_>,
        _,
        oi_kit_inference_runtime::ModelLoadFacts<_>,
    >(
        &backend,
        &model_dir,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
        options,
    )?;
    if group.rank() == 0 {
        eprintln!("loaded selected model with EP={}", group.size());
    }

    let mut runtime = ModelRuntime::install::<LoadedSession<'_>>(backend, model)?;
    let sampling = oi_kit_inference_core::resolve_generation_config(
        None,
        GenerationConfigOverrides {
            temperature: Some(0.0),
            max_new_tokens: Some(8),
            ..Default::default()
        },
    )?;
    let generation = TextGeneration::new(
        &mut runtime,
        vec![1, 2, 3],
        TextGenerationConfig::new(sampling),
    )?;
    for token in generation {
        let token = token?;
        if group.rank() == 0 {
            eprintln!("sampled token {}", token.token_id()?);
        }
    }
    Ok(())
}
