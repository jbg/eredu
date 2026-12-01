use std::path::PathBuf;

use oi_kit_inference_core::{
    artifact::{inspect_artifact_source, ArtifactSource, CompanionSelection},
    backend::MultimodalPreparationSession,
    Media, MultimodalRequest, MultimodalSegment, RgbImage,
};
use oi_kit_inference_evaluation::{compare_checkpoint_logit_rows, ParityMetrics};
use safemlx::{Array, Dtype};

pub fn load_request(streamed: bool) -> oi_kit_inference_runtime::NormalizedLoadRequest {
    use oi_kit_inference_runtime::{
        DenseDiskStreamLoadOptions, OrdinaryWeightResidency, ParameterBankLoadOptions,
    };
    let (ordinary, banks) = if streamed {
        let options = DenseDiskStreamLoadOptions::new(8 << 30, 0, 0, 0).unwrap();
        let bank =
            oi_kit_inference_core::residency::OffloadConfig::new(Some(2 << 30), None, 1).unwrap();
        (
            OrdinaryWeightResidency::DenseDiskStream(options),
            ParameterBankLoadOptions::new(bank, 512 << 20, 256 << 20).unwrap(),
        )
    } else {
        (
            OrdinaryWeightResidency::FullyResident,
            ParameterBankLoadOptions::default(),
        )
    };
    oi_kit_inference_runtime::NormalizedLoadRequest::default().with_weight_residency(
        oi_kit_inference_runtime::WeightResidency::with_independent_parameter_banks(
            ordinary, banks,
        ),
    )
}

pub fn acceptance(
    backend: oi_kit_inference_backend_mlx::backend::MlxBackend<'_>,
    stream: &safemlx::Stream,
    options: oi_kit_inference_core::ModelLoadOptions<
        oi_kit_inference_runtime::NormalizedLoadRequest,
        oi_kit_inference_backend_mlx::backend::DeviceAssignment,
    >,
    publishes_scores: bool,
    layout: &str,
    rgb_key: &str,
    reference_key: &str,
    [width, height]: [u32; 2],
    gguf_image_tiles: Option<i32>,
) -> Option<Vec<f64>> {
    let path = |name| {
        PathBuf::from(
            std::env::var_os(format!("OI_KIT_INFERENCE_MINI_VISION_{name}"))
                .expect("Mini vision fixture path"),
        )
    };
    let source = ArtifactSource::new(path(layout));
    let source = if gguf_image_tiles.is_some() {
        source.with_projector(CompanionSelection::Explicit(path("PROJECTOR")))
    } else {
        source
    };
    let reference = path(reference_key);
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(reference.with_extension("json")).unwrap()).unwrap();
    if gguf_image_tiles.is_some() {
        assert_eq!(report["reference"]["implementation"], "llama.cpp");
        assert_eq!(report["reference"]["device"], "cpu");
        assert_eq!(report["reference"]["kv_dtype"], "float32");
        assert_eq!(report["reference"]["flash_attention"], false);
        assert_eq!(report["reference"]["cpu_weight_repack"], true);
    } else {
        assert_eq!(
            report["reference"]["revision"],
            "046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3"
        );
        assert_eq!(
            report["model"]["revision"],
            "ed40e7da625f594fc9c4990f5f66be24873c22d7"
        );
    }
    let [prefix, suffix]: [Vec<u32>; 2] =
        serde_json::from_value(report["input"]["text_segments"].clone()).unwrap();
    let decode: Vec<u32> =
        serde_json::from_value(report["output"]["fed_token_ids"].clone()).unwrap();
    assert_eq!(decode.len(), 4);

    let image = RgbImage::new(std::fs::read(path(rgb_key)).unwrap(), width, height).unwrap();
    let request = MultimodalRequest::new(vec![
        MultimodalSegment::TokenIds(prefix),
        MultimodalSegment::Media(Media::Image(image)),
        MultimodalSegment::TokenIds(suffix),
    ])
    .unwrap()
    .tokenize(|_| unreachable!("the reference supplies exact text token spans"))
    .unwrap_or_else(|_: std::convert::Infallible| unreachable!());

    let inspection = inspect_artifact_source(
        &source,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
    )
    .unwrap();
    let prepared = oi_kit_inference_core::prepare_inspected_model::<
        _,
        _,
        oi_kit_inference_runtime::ModelLoadFacts<_>,
    >(&backend, inspection, options)
    .unwrap();
    type Session<'a> = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
        oi_kit_inference_backend_mlx::backend::MlxBackend<'a>,
        oi_kit_inference_backend_mlx::native::MlxSessionMechanisms,
    >;
    let mut runtime =
        oi_kit_inference_core::ModelRuntime::install::<Session<'_>>(backend, prepared).unwrap();
    let prompt = <Session<'_> as MultimodalPreparationSession<
        oi_kit_inference_backend_mlx::backend::MlxBackend<'_>,
    >>::prepare_multimodal_input(runtime.session(), &request, &mut |_| -> Result<
        Vec<u32>,
        std::io::Error,
    > {
        unreachable!("no additional framing")
    })
    .unwrap();

    let vocab = 200_058;
    let row = |logits: &Array| {
        let logits = logits
            .as_dtype(Dtype::Float32, stream)
            .unwrap()
            .into_evaluated()
            .unwrap();
        let values = logits.try_to_vec::<f32>().unwrap();
        values[values.len() - vocab..].to_vec()
    };
    let mut output = runtime.prefill(prompt).unwrap().wait().unwrap();
    let mut actual = Vec::with_capacity((1 + decode.len()) * vocab);
    for token in decode.iter().copied().map(Some).chain([None]) {
        let logits = output.into_logits();
        if publishes_scores {
            actual.extend(row(logits.unwrap().as_array()));
        } else {
            assert!(logits.is_none(), "a non-publishing rank returned scores");
        }
        let Some(token) = token else { break };
        output = runtime
            .decode(Array::from_slice(&[token], &[1, 1]))
            .unwrap()
            .wait()
            .unwrap();
    }
    if !publishes_scores {
        return None;
    }
    let reference_stream =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    let reference = Array::load_safetensors(reference, &reference_stream).unwrap();
    if let Some(tiles) = gguf_image_tiles {
        assert_eq!(reference["input.image_embeddings.0"].shape(), [tiles, 2304]);
    }
    let mut expected = row(&reference["prefill.logits"]);
    expected.extend(
        reference["decode.logits"]
            .evaluated()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap(),
    );
    let parity = compare_checkpoint_logit_rows(actual, expected, 1 + decode.len(), vocab).unwrap();
    let Some(ParityMetrics::Logits { rows, .. }) = &parity.observations[0].metrics else {
        panic!("missing image-conditioned score comparison");
    };
    println!("{layout} {width}x{height} image-conditioned rows {rows:?}");
    assert!(parity.passed, "{parity:?}");
    assert!(rows.iter().all(|row| row.argmax_match));
    Some(
        rows.iter()
            .map(|row| row.numeric.relative_l2.unwrap())
            .collect(),
    )
}

#[cfg(any(feature = "distributed", feature = "tensor-capture"))]
pub fn dspark_residency() -> oi_kit_inference_core::ResidencyPlan {
    use oi_kit_inference_core::ResidencyPlan;
    const DEVICE_BYTES: u64 = 1152 << 20;
    match std::env::var("OI_KIT_INFERENCE_MINI_DSPARK_RESIDENCY").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("resident") => ResidencyPlan::FullyResident,
        Ok("host") => ResidencyPlan::LayerwiseHost {
            device_layer_window: 1,
            device_budget_bytes: Some(DEVICE_BYTES),
            host_budget_bytes: Some(2 << 30),
        },
        Ok("disk") => ResidencyPlan::DenseDiskStream {
            device_budget_bytes: DEVICE_BYTES,
            host_budget_bytes: 0,
            host_lookahead: 0,
            background_queue: 0,
        },
        other => panic!("unknown DSpark fixture residency {other:?}"),
    }
}

#[cfg(any(feature = "distributed", feature = "tensor-capture"))]
pub fn dspark_image_prompt(gguf: bool) -> oi_kit_inference_core::MultimodalRequest {
    use oi_kit_inference_core::{Media, MultimodalRequest, MultimodalSegment, RgbImage};
    let rgb = std::fs::read(std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_RGB").unwrap()).unwrap();
    let (prefix, suffix) = if gguf {
        (
            vec![27, 91, 1424, 277, 911, 91, 29, 200005],
            vec![187039, 149876, 160200, 13],
        )
    } else {
        (vec![1, 200005], vec![3, 2])
    };
    MultimodalRequest::new(vec![
        MultimodalSegment::TokenIds(prefix),
        MultimodalSegment::Media(Media::Image(RgbImage::new(rgb, 73, 38).unwrap())),
        MultimodalSegment::TokenIds(suffix),
    ])
    .unwrap()
}
