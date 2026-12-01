//! Released Mini score acceptance through the shared native text loader.

use std::{path::Path, time::Duration};

use oi_kit_inference_backend_mlx::{backend::MlxBackend, native::MlxSessionMechanisms};
use oi_kit_inference_core::{
    communication::{CommunicationCompletionPolicy, PipelineActivationDtype},
    CompletionCancellationMode, ModelLoadOptions, ModelRuntime, ParallelRankTopology,
    ParallelTopology,
};
use oi_kit_inference_runtime::{ParallelLoadRequest, PipelineWireContract};
use safemlx::{
    distributed::{self, Backend},
    Array, Device, DeviceType, Dtype, Stream,
};

const CHECKPOINT: &str = "OI_KIT_INFERENCE_INKLING2_MINI_CHECKPOINT";
const REFERENCE: &str = "OI_KIT_INFERENCE_INKLING2_MINI_REFERENCE";
const GGUF_CHECKPOINT: &str = "OI_KIT_INFERENCE_INKLING2_MINI_GGUF_CHECKPOINT";
const GGUF_REFERENCE: &str = "OI_KIT_INFERENCE_INKLING2_MINI_GGUF_REFERENCE";
const RANK: &str = "OI_KIT_INFERENCE_INKLING2_MINI_RING_RANK";
const SERIAL: &str = "OI_KIT_INFERENCE_INKLING2_MINI_SERIAL_SCORES";
const REPORT: &str = "OI_KIT_INFERENCE_INKLING2_MINI_RANK_REPORT";
const FIXTURE_FORMAT: &str = "OI_KIT_INFERENCE_INKLING2_MINI_FIXTURE_FORMAT";
const TENSOR_RANKS: &str = "OI_KIT_INFERENCE_INKLING2_MINI_TENSOR_RANKS";
const PIPELINE_RANKS: &str = "OI_KIT_INFERENCE_INKLING2_MINI_PIPELINE_RANKS";
const EXPERT_RANKS: &str = "OI_KIT_INFERENCE_INKLING2_MINI_EXPERT_RANKS";
const EXPERT_ACCEPTANCE: &str = "OI_KIT_INFERENCE_MINI_EXPERT_PARALLEL";
const METAL_ACCEPTANCE: &str = "OI_KIT_INFERENCE_MINI_METAL";
const VOCABULARY: usize = 200_058;

struct Fixture {
    prompt: &'static [u32],
    decode: &'static [i32],
    wire: PipelineActivationDtype,
}

const SAFETENSORS: Fixture = Fixture {
    prompt: &[1, 3, 2],
    decode: &[1, 68014, 220, 150644],
    wire: PipelineActivationDtype::Bfloat16,
};
const GGUF: Fixture = Fixture {
    prompt: &[1],
    decode: &[12813, 21588, 1, 25],
    wire: PipelineActivationDtype::Float32,
};

fn scores(checkpoint: &Path, fixture: &Fixture, rank: Option<ParallelRankTopology>) -> Vec<f32> {
    let world = rank.map(|_| distributed::init(true, Backend::Ring).unwrap());
    let device = if std::env::var_os(METAL_ACCEPTANCE).is_some() {
        assert!(rank.is_none() && cfg!(feature = "metal"));
        assert!(safemlx::metal::is_available().unwrap());
        Device::new(DeviceType::Gpu, 0)
    } else {
        Device::new(DeviceType::Cpu, 0)
    };
    let stream = Stream::new_with_device(&device);
    let weights = Stream::new_with_device(&Device::new(DeviceType::Cpu, 0));
    let backend = match &world {
        Some(world) => {
            oi_kit_inference_backend_mlx::native::distributed_backend(&stream, &weights, world)
        }
        None => oi_kit_inference_backend_mlx::native::backend(&stream, &weights),
    };
    // Eight native ranks use bounded decoder and expert residency on the same host.
    let request =
        super::inkling2_vision_case::load_request(std::env::var_os(EXPERT_ACCEPTANCE).is_some());
    let options = match rank {
        Some(rank) => {
            let parallel = ParallelLoadRequest::new(
                rank,
                PipelineWireContract::new(fixture.wire),
                1,
                16,
                CommunicationCompletionPolicy::new(
                    Duration::from_secs(300),
                    CompletionCancellationMode::QuarantineUntilComplete,
                )
                .unwrap(),
            )
            .unwrap();
            ModelLoadOptions::new(request.with_parallel_execution(parallel).unwrap())
                .with_placement(
                    oi_kit_inference_backend_mlx::backend::DeviceAssignment::new(
                        DeviceType::Cpu,
                        0,
                    ),
                )
        }
        None => ModelLoadOptions::new(request),
    };
    let loaded = oi_kit_inference_core::load_model::<
        MlxBackend<'_>,
        _,
        oi_kit_inference_runtime::ModelLoadFacts<_>,
    >(
        &backend,
        checkpoint,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
        options,
    )
    .unwrap();
    type Session<'a> = oi_kit_inference_runtime::text_session_driver::PreparedTextDriver<
        MlxBackend<'a>,
        MlxSessionMechanisms,
    >;
    let mut runtime = ModelRuntime::<_, _>::install::<Session<'_>>(backend, loaded).unwrap();
    let prompt = oi_kit_inference_runtime::text_session_driver::prepare_plain_text_prompt(
        runtime.backend(),
        fixture.prompt.to_vec(),
    )
    .unwrap();
    let mut output = runtime.prefill(prompt).unwrap().wait().unwrap();
    let mut scores = Vec::with_capacity((1 + fixture.decode.len()) * VOCABULARY);
    for token in fixture.decode.iter().copied().map(Some).chain([None]) {
        let logits = output.into_logits();
        if rank.is_some_and(|rank| rank.global_rank() != publishing_rank(rank.topology())) {
            assert!(logits.is_none(), "a non-publishing rank returned scores");
        } else {
            let logits = logits
                .unwrap()
                .as_array()
                .as_dtype(Dtype::Float32, &stream)
                .unwrap()
                .into_evaluated()
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(logits.len(), VOCABULARY);
            scores.extend(logits);
        }
        let Some(token) = token else { break };
        output = runtime
            .decode(Array::from_slice(&[token], &[1, 1]))
            .unwrap()
            .wait()
            .unwrap();
    }
    scores
}

fn publishing_rank(topology: ParallelTopology) -> usize {
    topology
        .rank_for(oi_kit_inference_core::ParallelCoordinates::new(
            0,
            topology.pipeline() - 1,
            0,
            0,
        ))
        .unwrap()
}

fn check_scores(label: &str, actual: &[f32], expected: Vec<f32>, fixture: &Fixture) -> Vec<f64> {
    let parity = oi_kit_inference_evaluation::compare_checkpoint_logit_rows(
        actual.to_vec(),
        expected,
        1 + fixture.decode.len(),
        VOCABULARY,
    )
    .unwrap();
    assert!(parity.passed, "{label} {parity:?}");
    let Some(oi_kit_inference_evaluation::ParityMetrics::Logits { rows, .. }) =
        &parity.observations[0].metrics
    else {
        panic!("{label} did not produce logit metrics");
    };
    assert!(
        rows.iter()
            .all(|row| row.actual_argmax == row.reference_argmax),
        "{label} greedy token IDs differ: {rows:?}"
    );
    rows.iter()
        .map(|row| row.numeric.relative_l2.unwrap())
        .collect()
}

fn reference_scores(reference: &Path) -> Vec<f32> {
    let stream = Stream::new_with_device(&Device::new(DeviceType::Cpu, 0));
    let expected = Array::load_safetensors(reference, &stream).unwrap();
    let read = |name| {
        expected[name]
            .evaluated()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap()
    };
    let prefill = read("prefill.logits");
    let mut rows = prefill[prefill.len() - VOCABULARY..].to_vec();
    rows.extend(read("decode.logits"));
    rows
}

#[test]
fn released_mini_ring_worker() {
    let Some(rank) = std::env::var_os(RANK) else {
        return;
    };
    let rank = rank.to_string_lossy().parse().unwrap();
    let size = |key| std::env::var(key).unwrap().parse::<usize>().unwrap();
    let topology = ParallelTopology::new(
        size(TENSOR_RANKS),
        size(PIPELINE_RANKS),
        size(EXPERT_RANKS),
        1,
    )
    .unwrap();
    let coordinates = ParallelRankTopology::new(topology, rank).unwrap();
    let fixture = match std::env::var(FIXTURE_FORMAT).unwrap().as_str() {
        "safetensors" => &SAFETENSORS,
        "gguf" => &GGUF,
        _ => panic!("unknown Mini acceptance fixture"),
    };
    let checkpoint = std::env::var_os(CHECKPOINT).unwrap();
    let actual = scores(Path::new(&checkpoint), fixture, Some(coordinates));
    if rank == publishing_rank(topology) {
        let serial = std::fs::read(std::env::var_os(SERIAL).unwrap()).unwrap();
        let serial = serial
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let serial_errors = check_scores("partition against serial", &actual, serial, fixture);
        let reference = std::env::var_os(REFERENCE).unwrap();
        let reference_errors = check_scores(
            "partition against independent reference",
            &actual,
            reference_scores(Path::new(&reference)),
            fixture,
        );
        std::fs::write(
            std::env::var_os(REPORT).unwrap(),
            format!("against serial {serial_errors:?}, against reference {reference_errors:?}"),
        )
        .unwrap();
    }
}

fn acceptance(
    checkpoint_var: &str,
    reference_var: &str,
    format: &str,
    fixture: &Fixture,
    validate_provenance: impl FnOnce(&serde_json::Value),
) {
    let checkpoint = std::env::var_os(checkpoint_var).expect("pinned Mini checkpoint");
    let reference = std::env::var_os(reference_var).expect("pinned reference SafeTensors scores");
    let reference_path = Path::new(&reference);
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(reference_path.with_extension("json")).unwrap())
            .unwrap();
    validate_provenance(&report);
    assert_eq!(
        report["input"]["token_ids"],
        serde_json::json!(fixture.prompt)
    );
    assert_eq!(
        report["output"]["fed_token_ids"],
        serde_json::json!(fixture.decode)
    );
    let serial = scores(Path::new(&checkpoint), fixture, None);
    if std::env::var_os(METAL_ACCEPTANCE).is_some() {
        let errors = check_scores(
            "Metal against independent reference",
            &serial,
            reference_scores(reference_path),
            fixture,
        );
        println!("{format} Metal against reference {errors:?}");
        return;
    }

    let directory = tempfile::tempdir().unwrap();
    let serial_file = directory.path().join("scores.bin");
    let rank_report = directory.path().join("rank-report.txt");
    let bytes: Vec<_> = serial
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(&serial_file, bytes).unwrap();
    let layouts = if std::env::var_os(EXPERT_ACCEPTANCE).is_some() {
        [(1, 1, 2), (2, 2, 2)]
    } else {
        [(2, 1, 1), (2, 2, 1)]
    };
    for (tensor_ranks, pipeline_ranks, expert_ranks) in layouts {
        super::workers::run_ranks(
            tensor_ranks * pipeline_ranks * expert_ranks,
            "inkling2_mini::released_mini_ring_worker",
            Duration::from_secs(600),
            |command, rank| {
                command
                    .env(CHECKPOINT, &checkpoint)
                    .env(REFERENCE, &reference)
                    .env(SERIAL, &serial_file)
                    .env(REPORT, &rank_report)
                    .env(FIXTURE_FORMAT, format)
                    .env(TENSOR_RANKS, tensor_ranks.to_string())
                    .env(PIPELINE_RANKS, pipeline_ranks.to_string())
                    .env(EXPERT_RANKS, expert_ranks.to_string())
                    .env(RANK, rank.to_string());
            },
        );
        println!(
            "{format} TP={tensor_ranks} PP={pipeline_ranks} EP={expert_ranks} {}",
            std::fs::read_to_string(&rank_report).unwrap()
        );
    }
    check_scores(
        "serial against independent reference",
        &serial,
        reference_scores(reference_path),
        fixture,
    );
}

#[test]
#[ignore = "requires the pinned released Mini SafeTensors, Transformers reference, and two native Ring ranks"]
fn released_mini_prefill_and_cached_decode() {
    acceptance(
        CHECKPOINT,
        REFERENCE,
        "safetensors",
        &SAFETENSORS,
        |report| {
            assert_eq!(
                report["model"]["revision"],
                "ed40e7da625f594fc9c4990f5f66be24873c22d7"
            );
            assert_eq!(
                report["reference"]["revision"],
                "046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3"
            );
            assert_eq!(report["reference"]["experts"], "grouped_mm");
        },
    );
}

#[test]
#[ignore = "requires the pinned released Mini IQ4_NL GGUF, llama.cpp reference, and two native Ring ranks"]
fn released_mini_gguf_prefill_and_cached_decode() {
    acceptance(GGUF_CHECKPOINT, GGUF_REFERENCE, "gguf", &GGUF, |report| {
        assert_eq!(report["reference"]["implementation"], "llama.cpp");
        assert_eq!(report["reference"]["device"], "cpu");
        assert_eq!(report["reference"]["kv_dtype"], "float32");
        assert_eq!(report["reference"]["flash_attention"], false);
    });
}

const DSPARK: &str = "OI_KIT_INFERENCE_INKLING2_MINI_DSPARK";
const DSPARK_IMAGE: &str = "OI_KIT_INFERENCE_INKLING2_MINI_DSPARK_IMAGE";
const DSPARK_PROJECTOR: &str = "OI_KIT_INFERENCE_MINI_VISION_PROJECTOR";
const DSPARK_TARGET: &str = "OI_KIT_INFERENCE_INKLING2_MINI_DSPARK_TARGET";

const DSPARK_PROMPT: &[u32] = &[
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004,
    107750, 149928, 156021, 149881, 157728, 25, 150169, 158851, 149898, 220, 102115, 149930,
    200010,
];

fn dspark_generation(
    target: &Path,
    assistant: &Path,
    rank: Option<ParallelRankTopology>,
    format: &str,
    image: bool,
) -> serde_json::Value {
    use oi_kit_inference::{
        api::{
            GenerationControlOptions, GenerationRequest, LoadedModel, OutputMode,
            PreparedChatGenerationSettings, PreparedChatInput, SpeculativeProposalDisposition,
        },
        runtime::chat::ChatTemplateRequest,
    };
    use oi_kit_inference_backend_mlx::MlxBackendFactory;
    use oi_kit_inference_core::{
        artifact::{inspect_artifact_source, ArtifactSource, CompanionSelection},
        execution_control::SnapshotLimits,
        DevicePlan, DraftPlacementPlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
    };
    use serde_json::json;

    let fixture = match format {
        "gguf" => &GGUF,
        "safetensors" => &SAFETENSORS,
        _ => panic!("unknown Mini DSpark fixture"),
    };
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", "cpu:0").unwrap())
        .with_topology(rank.map_or_else(
            || ParallelTopology::new(1, 1, 1, 1).unwrap(),
            |rank| rank.topology(),
        ))
        .with_drafting(DraftingPlan::External {
            model: assistant.display().to_string(),
            placement: DraftPlacementPlan::Target,
            residency: super::inkling2_dspark_case::dspark_residency(),
            max_draft_tokens: 3,
            lookahead: false,
            adaptive_lookahead: false,
        });
    let factory = MlxBackendFactory::default();
    let factory = if rank.is_some() {
        factory.with_world_backend("ring".parse().unwrap())
    } else {
        factory
    };
    let parallel = rank.map(|rank| {
        ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(fixture.wire),
            1,
            32,
            CommunicationCompletionPolicy::new(
                Duration::from_secs(300),
                CompletionCancellationMode::QuarantineUntilComplete,
            )
            .unwrap(),
        )
        .unwrap()
    });
    let gguf = format == "gguf";
    let source = if image && gguf {
        ArtifactSource::new(target).with_projector(CompanionSelection::Explicit(
            std::env::var_os(DSPARK_PROJECTOR).unwrap().into(),
        ))
    } else {
        ArtifactSource::new(target)
    };
    let inspection = inspect_artifact_source(
        &source,
        &oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS,
    )
    .unwrap();
    let mut loaded =
        LoadedModel::load_inspected_execution_plan(&factory, inspection, &plan, parallel).unwrap();
    #[cfg(feature = "image")]
    let media = image.then(|| super::inkling2_dspark_case::dspark_image_prompt(gguf));
    let chat = loaded.model_mut().prepare_chat(ChatTemplateRequest {
        messages: vec![json!({"role": "user", "content": "Continue this sentence in French: Le soleil se lève à"})],
        add_generation_prompt: true,
        ..Default::default()
    }).unwrap();
    let request = |prompt| GenerationRequest {
        output_mode: OutputMode::Text,
        input: match prompt {
            Some(prompt) => PreparedChatInput::prepared_input(&chat, prompt),
            None => PreparedChatInput::token_ids(&chat, DSPARK_PROMPT.to_vec()),
        },
        settings: PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                max_new_tokens: Some(12),
                temperature: Some(0.0),
                ..Default::default()
            },
            ..Default::default()
        },
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    };
    #[cfg(feature = "image")]
    let prepare_prompt = |model: &LoadedModel<_, _>| {
        media
            .as_ref()
            .map(|media| model.prepare_multimodal_input(media).unwrap())
    };
    #[cfg(not(feature = "image"))]
    let prepare_prompt = |_: &LoadedModel<_, _>| {
        assert!(!image, "image DSpark acceptance requires the image feature");
        None
    };
    let baseline = {
        let prompt = prepare_prompt(loaded.model());
        let output = loaded
            .model_mut()
            .session()
            .generate(request(prompt))
            .unwrap();
        loaded.model_mut().reset().unwrap();
        output
    };
    let prompt = prepare_prompt(loaded.model());
    let mut blocks = Vec::new();
    let assisted = loaded
        .with_controlled(
            request(prompt),
            GenerationControlOptions {
                speculative_snapshots: image.then_some(SnapshotLimits {
                    max_snapshots: 1,
                    max_branches: 0,
                    retained_bytes: 512 << 20,
                    cumulative_copy_bytes: 2 << 30,
                }),
                ..Default::default()
            },
            |control| {
                let session = control.speculative().expect("installed DSpark assistant");
                let saved = if image {
                    let first = session
                        .step()?
                        .expect("image prefill emits the first token");
                    assert_eq!(first.committed_token_ids.len(), 1);
                    assert_eq!(first.committed_token_ids, baseline.token_ids()[..1]);
                    assert!(session.can_snapshot(), "{:?}", session.snapshot_support());
                    Some(session.snapshot()?)
                } else {
                    None
                };
                let collect =
                    |session: &mut dyn oi_kit_inference::api::ControlledSpeculativeSession| {
                        let mut blocks = Vec::new();
                        let mut rejected = false;
                        while let Some(step) = session.step()? {
                            if let Some(verification) = step.verification {
                                rejected |= verification
                                    .dispositions
                                    .contains(&SpeculativeProposalDisposition::Rejected);
                                blocks.push(json!({
                                    "proposed": verification.proposals.token_ids,
                                    "dispositions": verification.dispositions,
                                    "committed": verification.committed_token_ids,
                                }));
                            }
                        }
                        Ok::<_, oi_kit_inference::api::SpeculativeControlError>((blocks, rejected))
                    };
                let (first, rejected) = collect(session)?;
                if let Some(saved) = saved {
                    assert!(rejected, "image fixture must exercise rejection");
                    session.restore(&saved)?;
                    assert_eq!(collect(session)?.0, first);
                    session.release_snapshot(&saved)?;
                }
                blocks = first;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(assisted.token_ids(), baseline.token_ids());
    assert!(!blocks.is_empty());
    json!({"tokens": assisted.token_ids(), "blocks": blocks})
}

#[test]
fn released_mini_dspark_ring_worker() {
    let Some(rank) = std::env::var_os(RANK) else {
        return;
    };
    let size = |key| std::env::var(key).unwrap().parse::<usize>().unwrap();
    let rank = rank.to_string_lossy().parse().unwrap();
    let topology = ParallelTopology::new(size(TENSOR_RANKS), size(PIPELINE_RANKS), 1, 1).unwrap();
    let target = std::env::var_os(DSPARK_TARGET).unwrap();
    let assistant = std::env::var_os(DSPARK).unwrap();
    let format = std::env::var(FIXTURE_FORMAT).unwrap();
    let result = dspark_generation(
        Path::new(&target),
        Path::new(&assistant),
        Some(ParallelRankTopology::new(topology, rank).unwrap()),
        &format,
        std::env::var_os(DSPARK_IMAGE).is_some(),
    );
    let serial: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var_os(SERIAL).unwrap()).unwrap()).unwrap();
    assert_eq!(result, serial, "rank {rank}");
}

#[test]
#[ignore = "requires a released Mini target, publisher DSpark sidecar, and native Ring"]
fn released_mini_dspark_matches_local_and_ordinary_generation() {
    dspark_acceptance(false);
}

#[cfg(feature = "image")]
#[test]
#[ignore = "requires a released Mini target, publisher DSpark sidecar, and RGB fixture"]
fn released_mini_image_dspark_matches_local_generation() {
    dspark_acceptance(true);
}

fn dspark_acceptance(image: bool) {
    let assistant = std::env::var_os(DSPARK).expect("publisher mtp.safetensors path");
    let (target, format) = match std::env::var_os(GGUF_CHECKPOINT) {
        Some(path) => (path, "gguf"),
        None => (
            std::env::var_os(CHECKPOINT).expect("released Mini target"),
            "safetensors",
        ),
    };
    let serial = dspark_generation(
        Path::new(&target),
        Path::new(&assistant),
        None,
        format,
        image,
    );
    if image && format == "safetensors" {
        let reference = std::env::var_os("OI_KIT_INFERENCE_MINI_DSPARK_IMAGE_REFERENCE")
            .expect("pinned MLX-VLM image reference path");
        let manifest = Path::new(&reference).with_extension("json");
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
        assert_eq!(serial["tokens"], reference["generated"]);
    }
    println!("{format} serial DSpark {serial}");
    let directory = tempfile::tempdir().unwrap();
    let serial_file = directory.path().join("dspark.json");
    std::fs::write(&serial_file, serde_json::to_vec(&serial).unwrap()).unwrap();
    let pipeline_layouts: &[usize] = if image { &[2] } else { &[1, 2] };
    for &pipeline_ranks in pipeline_layouts {
        super::workers::run_ranks(
            2 * pipeline_ranks,
            "inkling2_mini::released_mini_dspark_ring_worker",
            Duration::from_secs(600),
            |command, rank| {
                command
                    .env(DSPARK_TARGET, &target)
                    .env(DSPARK, &assistant)
                    .env(SERIAL, &serial_file)
                    .env(FIXTURE_FORMAT, format)
                    .env(TENSOR_RANKS, "2")
                    .env(PIPELINE_RANKS, pipeline_ranks.to_string())
                    .env(RANK, rank.to_string());
                if image {
                    command.env(DSPARK_IMAGE, "1");
                }
            },
        );
        println!("{format} DSpark TP=2 PP={pipeline_ranks} matches local generation");
    }
}

#[cfg(feature = "image")]
#[test]
fn released_mini_vision_ring_worker() {
    let Some(rank) = std::env::var_os(RANK) else {
        return;
    };
    let size = |key| std::env::var(key).unwrap().parse::<usize>().unwrap();
    let rank = rank.to_string_lossy().parse().unwrap();
    let topology = ParallelTopology::new(size(TENSOR_RANKS), size(PIPELINE_RANKS), 1, 1).unwrap();
    let coordinates = ParallelRankTopology::new(topology, rank).unwrap();
    let (layout, reference, tiles, wire) = match std::env::var(FIXTURE_FORMAT).unwrap().as_str() {
        "gguf" => ("GGUF", "GGUF_REFERENCE", Some(2), GGUF.wire),
        "safetensors" => ("SAFETENSORS", "SAFE_REFERENCE", None, SAFETENSORS.wire),
        _ => panic!("unknown Mini vision fixture"),
    };
    let world = distributed::init(true, Backend::Ring).unwrap();
    let device = Device::new(DeviceType::Cpu, 0);
    let stream = Stream::new_with_device(&device);
    let weights = Stream::new_with_device(&device);
    let backend =
        oi_kit_inference_backend_mlx::native::distributed_backend(&stream, &weights, &world);
    let parallel = ParallelLoadRequest::new(
        coordinates,
        PipelineWireContract::new(wire),
        1,
        32,
        CommunicationCompletionPolicy::new(
            Duration::from_secs(300),
            CompletionCancellationMode::QuarantineUntilComplete,
        )
        .unwrap(),
    )
    .unwrap();
    let request = super::inkling2_vision_case::load_request(
        std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_STREAMED").is_some(),
    )
    .with_parallel_execution(parallel)
    .unwrap();
    let options = ModelLoadOptions::new(request).with_placement(
        oi_kit_inference_backend_mlx::backend::DeviceAssignment::new(DeviceType::Cpu, 0),
    );
    let errors = super::inkling2_vision_case::acceptance(
        backend,
        &stream,
        options,
        rank == publishing_rank(topology),
        layout,
        "RGB",
        reference,
        [73, 38],
        tiles,
    );
    if let Some(errors) = errors {
        std::fs::write(std::env::var_os(REPORT).unwrap(), format!("{errors:?}")).unwrap();
    }
}

#[cfg(feature = "image")]
fn vision_acceptance(format: &str) {
    if std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_STREAMED").is_some() {
        let (layout, reference, tiles) = match format {
            "gguf" => ("GGUF", "GGUF_REFERENCE", Some(2)),
            "safetensors" => ("SAFETENSORS", "SAFE_REFERENCE", None),
            _ => panic!("unknown Mini vision fixture"),
        };
        let device = Device::new(DeviceType::Cpu, 0);
        let stream = Stream::new_with_device(&device);
        let weights = Stream::new_with_device(&device);
        let backend = oi_kit_inference_backend_mlx::native::backend(&stream, &weights);
        let local = super::inkling2_vision_case::acceptance(
            backend,
            &stream,
            ModelLoadOptions::new(super::inkling2_vision_case::load_request(
                std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_STREAMED").is_some(),
            )),
            true,
            layout,
            "RGB",
            reference,
            [73, 38],
            tiles,
        );
        println!(
            "{format} streamed vision local relative L2 {:?}",
            local.unwrap()
        );
    }
    let directory = tempfile::tempdir().unwrap();
    let report = directory.path().join("vision-errors.txt");
    for pipeline_ranks in [1, 2] {
        super::workers::run_ranks(
            2 * pipeline_ranks,
            "inkling2_mini::released_mini_vision_ring_worker",
            Duration::from_secs(600),
            |command, rank| {
                command
                    .env(REPORT, &report)
                    .env(FIXTURE_FORMAT, format)
                    .env(TENSOR_RANKS, "2")
                    .env(PIPELINE_RANKS, pipeline_ranks.to_string())
                    .env(RANK, rank.to_string());
            },
        );
        println!(
            "{format} vision TP=2 PP={pipeline_ranks} relative L2 {}",
            std::fs::read_to_string(&report).unwrap()
        );
    }
}

#[cfg(feature = "image")]
#[test]
#[ignore = "requires the released Mini SafeTensors, independent image scores, and native Ring"]
fn released_mini_safetensors_vision_native_ranks() {
    vision_acceptance("safetensors");
}

#[cfg(feature = "image")]
#[test]
#[ignore = "requires the released Mini GGUF, projector, independent image scores, and native Ring"]
fn released_mini_gguf_vision_native_ranks() {
    vision_acceptance("gguf");
}
