//! Complete selected-execution discovery and capture using explicit native resources.
use oi_kit_inference_backend_mlx::native;
use oi_kit_inference_core::{
    capture::*, ControlledTextGeneration, GenerationConfigOverrides, ModelRuntime,
    ObservationSupportStatus, TextGenerationConfig, TokenFilter, TokenFilterController,
};
use safemlx::{Device, DeviceType};

struct Unconstrained;

impl TokenFilterController for Unconstrained {
    type Error = std::convert::Infallible;

    fn current_filter(&mut self) -> Result<TokenFilter, Self::Error> {
        Ok(TokenFilter::All)
    }

    fn commit_token(&mut self, _: u32) -> Result<(), Self::Error> {
        Ok(())
    }

    fn is_complete(&mut self) -> Result<bool, Self::Error> {
        Ok(false)
    }
}

type LoadedSession = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
    oi_kit_inference_backend_mlx::backend::MlxBackend<'static>,
    oi_kit_inference_backend_mlx::native::MlxSessionMechanisms,
>;

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("usage: capture_discovery <artifact> [token-id ...]"))?;
    let tokens = std::env::args()
        .skip(2)
        .map(|v| v.parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    anyhow::ensure!(
        !tokens.is_empty(),
        "provide one or more valid token IDs for this artifact"
    );
    let options = oi_kit_inference_core::ModelLoadOptions::default();
    // This step only reads headers/configuration. It creates no device or tensors.
    let report = oi_kit_inference_architectures::inspect_model(
        &path,
        options.request(),
        &oi_kit_inference_backend_mlx::inspection_mechanisms(),
        native::inspection_media_features(),
    )
    .into_report();
    let architecture = report.architecture_descriptor.as_ref().ok_or_else(|| {
        anyhow::anyhow!("artifact has no admitted architecture: {:?}", report.issues)
    })?;
    for node in &architecture.nodes {
        println!("{}: {:?}", node.id, node.kind);
    }
    for edge in &architecture.edges {
        println!("{} -> {} ({:?})", edge.from, edge.to, edge.kind);
    }
    let support = report
        .observation_support
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no selected execution support report"))?;
    for point in &support.points {
        println!(
            "{}: prefill {:?}; decode {:?}",
            point.path, point.prefill, point.decode
        );
    }
    let point = support
        .points
        .iter()
        .find(|p| {
            p.prefill == ObservationSupportStatus::Supported
                && p.decode == ObservationSupportStatus::Supported
        })
        .ok_or_else(|| anyhow::anyhow!("no observation supported in both phases"))?;

    let execution = native::ExecutionContext::new(Device::new(DeviceType::Cpu, 0));
    let stream = execution.stream();
    let backend = native::backend(stream, stream);
    let prepared = oi_kit_inference_core::load_model::<
        oi_kit_inference_backend_mlx::backend::MlxBackend<'_>,
        _,
        oi_kit_inference_runtime::ModelLoadFacts<_>,
    >(
        &backend,
        &path,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
        options,
    )?;
    let mut runtime = ModelRuntime::<_, _>::install::<LoadedSession>(backend, prepared)?;
    let declarations = runtime.session().text_capture_declarations()?;
    let limits = CaptureUsage {
        captures: 1,
        retained_bytes: 64 << 20,
        host_bytes: 16 << 20,
        encoded_bytes: 64 << 20,
    };
    let plan = CapturePlan {
        schema_version: CAPTURE_SCHEMA_VERSION,
        provenance: CaptureProvenance::Session,
        selections: vec![CaptureSelection {
            id: "activation".into(),
            path: point.path.clone(),
            schedule: CaptureSchedule {
                prefill: true,
                decode: true,
                end_prediction: Some(2),
                ..Default::default()
            },
            slices: vec![],
            transform: CaptureTransform::FullTensor,
        }],
        limits: CaptureLimits {
            per_step: limits,
            cumulative: limits.checked_mul(2)?,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
    }
    .admit(
        &declarations.catalog,
        &declarations.support,
        &declarations.support.capture,
        CaptureRequestShape {
            batch: 1,
            prompt_tokens: tokens.len() as u64,
            max_predictions: 2,
        },
    )?;
    let config = oi_kit_inference_core::resolve_generation_config(
        None,
        GenerationConfigOverrides {
            max_new_tokens: Some(2),
            ..Default::default()
        },
    )?;
    let mut generation = ControlledTextGeneration::new(
        &mut runtime,
        tokens,
        TextGenerationConfig::new(config),
        Unconstrained,
    )?;
    generation.enable_capture(plan)?;
    for phase in [CapturePhase::Prefill, CapturePhase::Decode] {
        generation
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing {phase:?} prediction"))??;
        let step = generation
            .take_captured_step()?
            .ok_or_else(|| anyhow::anyhow!("missing {phase:?} capture"))?;
        anyhow::ensure!(step.phase == phase, "capture has the wrong phase");
        for record in step.records {
            println!("{phase:?} {}: {:?}", record.path, record.payload);
        }
    }
    Ok(())
}
