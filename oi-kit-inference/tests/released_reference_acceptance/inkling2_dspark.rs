use std::path::{Path, PathBuf};

use oi_kit_inference::{
    api::{
        GenerationControlOptions, GenerationRequest, LoadedModel, OutputMode,
        PreparedChatGenerationSettings, PreparedChatInput, SpeculativeProposalDisposition,
        TraceLimits,
    },
    runtime::chat::ChatTemplateRequest,
};
use oi_kit_inference_backend_mlx::MlxBackendFactory;
use oi_kit_inference_core::{
    capture::{
        CaptureLimitPolicy, CaptureLimits, CapturePayload, CapturePlan, CaptureSelection,
        CaptureTransform, CaptureUsage, CAPTURE_SCHEMA_VERSION,
    },
    speculative::SpeculativeCaptureRole,
    DevicePlan, DraftPlacementPlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
    TensorObservationData, MODEL_LOGITS_OBSERVATION_PATH,
};
use oi_kit_inference_evaluation::{compare_checkpoint_logit_rows, ParityMetrics};
use safemlx::Array;

#[derive(serde::Deserialize)]
struct Reference {
    model_revision: String,
    reference_revision: String,
    prompt: Vec<u32>,
    image_size: Option<[u32; 2]>,
    publisher_decoder: Option<PublisherDecoder>,
    draft_device: Option<String>,
    gguf_target_revision: Option<String>,
    generated: Vec<u32>,
    proposals: Vec<Vec<u32>>,
    accepted: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct PublisherDecoder {
    revision: String,
    torch_version: String,
    verification_chunk_tokens: usize,
}

#[test]
#[ignore = "requires the released Mini SafeTensors target, DSpark sidecar and MLX-VLM fixture"]
fn released_inkling2_dspark_proposals() {
    acceptance(false, None);
}

#[cfg(feature = "image")]
#[test]
#[ignore = "requires the released Mini SafeTensors target, DSpark sidecar, and image MLX-VLM fixture"]
fn released_inkling2_image_dspark_proposals() {
    acceptance(true, None);
}

#[test]
#[ignore = "requires the released Mini target and publisher DSpark sidecar on native MLX CPU"]
fn released_inkling2_dspark_longer_request_memory() {
    use oi_kit_inference_backend_mlx::{allocator_memory, reset_allocator_peak};

    const POSITIONS: usize = 256;
    const OUTPUT: usize = 12;
    let checkpoint =
        PathBuf::from(std::env::var_os("OI_KIT_INFERENCE_MINI_DSPARK_CHECKPOINT").unwrap());
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", "cpu:0").unwrap())
        .with_drafting(DraftingPlan::External {
            residency: super::inkling2_dspark_case::dspark_residency(),
            model: checkpoint.join("mtp.safetensors").display().to_string(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 3,
            lookahead: false,
            adaptive_lookahead: false,
        });
    let mut loaded =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), checkpoint, &plan, None)
            .unwrap();
    let chat = loaded.model_mut().prepare_chat(ChatTemplateRequest {
        messages: vec![serde_json::json!({"role": "user", "content": "Continue this sentence in French: Le soleil se lève à"})],
        add_generation_prompt: true,
        ..Default::default()
    }).unwrap();
    let tokens = loaded
        .model()
        .encode(chat.rendered_prompt(), false)
        .unwrap();
    let request = GenerationRequest {
        output_mode: OutputMode::Text,
        input: PreparedChatInput::token_ids(
            &chat,
            tokens.into_iter().cycle().take(POSITIONS).collect(),
        ),
        settings: PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                max_new_tokens: Some(OUTPUT),
                temperature: Some(0.),
                ..Default::default()
            },
            ..Default::default()
        },
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    };
    loaded.model().synchronize().unwrap();
    let forecast = loaded
        .forecast_generation(&request, &Default::default())
        .unwrap();
    let modeled = forecast.speculative.unwrap();
    let assistant = modeled.conditioned.as_ref().expect("conditioned forecast");
    let native_workspace_unknown = assistant.native_workspace.upper_bytes.is_none();
    let body = assistant.topology.body.clone();
    let (context, workspace, _) = assistant.logical_costs(POSITIONS as u64, 3, None).unwrap();
    let logical = context.upper_bytes.unwrap();
    let workspace = workspace.upper_bytes.unwrap();
    let baseline = allocator_memory().unwrap().active_bytes();
    reset_allocator_peak().unwrap();

    let mut frontiers = Vec::new();
    let mut proposals = 0;
    let mut observed_peak = baseline;
    let mut decode_peak_increment = 0;
    let mut proposal_peak_increment = 0;
    let output = loaded
        .with_controlled(request, Default::default(), |control| {
            let session = control.speculative().unwrap();
            loop {
                let step_start = allocator_memory().unwrap().active_bytes();
                reset_allocator_peak().unwrap();
                let Some(step) = session.step()? else { break };
                let peak = allocator_memory().unwrap().peak_bytes();
                observed_peak = observed_peak.max(peak);
                let increment = peak.saturating_sub(step_start);
                if !frontiers.is_empty() {
                    decode_peak_increment = decode_peak_increment.max(increment);
                }
                if step.drafted.is_some() {
                    proposal_peak_increment = proposal_peak_increment.max(increment);
                }
                proposals += step
                    .verification
                    .as_ref()
                    .map_or(0, |step| step.proposals.token_ids.len());
                if step.status != oi_kit_inference_core::generation::SpeculativeRequestStatus::ReadyToDraft {
                    continue;
                }
                let outlook = session
                    .forecast_remaining_generation(0, &Default::default())
                    .unwrap();
                let draft = outlook
                    .continuation
                    .draft
                    .expect("installed assistant context report");
                let predicted = body.committed_bytes(draft.current_positions).unwrap();
                let measured = draft
                    .current_state
                    .upper_bytes
                    .expect("native context backing");
                assert!(
                    measured >= predicted,
                    "installed context backing is smaller than its payload"
                );
                if frontiers.is_empty() {
                    println!("DSpark prefill context logical bytes {predicted}, native backing including metadata {measured}");
                }
                frontiers.push((draft.current_positions, predicted, measured));
            }
            Ok(())
        })
        .unwrap();
    loaded.model().synchronize().unwrap();
    println!(
        "DSpark forecast positions {POSITIONS}, output {}, proposals {proposals}, context payload at prefill {logical}, native workspace unknown {native_workspace_unknown}, assistant logical workspace upper {workspace}, baseline {baseline}, peak {observed_peak}, peak after baseline {}, largest whole decode action increment {decode_peak_increment}, largest proposal action increment {proposal_peak_increment}, context (positions, logical bytes, measured backing including metadata) {frontiers:?}",
        output.token_ids().len(),
        observed_peak.saturating_sub(baseline),
    );
    assert!(proposals > 0 && output.token_ids().len() > 1);
    assert!(frontiers.windows(2).any(|pair| pair[1].0 > pair[0].0));
}

fn acceptance(image: bool, gguf: Option<PathBuf>) {
    let path = |key| PathBuf::from(std::env::var_os(key).expect("Mini DSpark fixture path"));
    let checkpoint = path("OI_KIT_INFERENCE_MINI_DSPARK_CHECKPOINT");
    let fixture = path(if image {
        "OI_KIT_INFERENCE_MINI_DSPARK_IMAGE_REFERENCE"
    } else if gguf.is_some() {
        "OI_KIT_INFERENCE_MINI_DSPARK_GGUF_REFERENCE"
    } else {
        "OI_KIT_INFERENCE_MINI_DSPARK_REFERENCE"
    });
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(fixture.with_extension("json")).unwrap()).unwrap();
    assert_eq!(
        reference.model_revision,
        "ed40e7da625f594fc9c4990f5f66be24873c22d7"
    );
    assert_eq!(
        reference.reference_revision,
        "111ac668078e017c9db1eb3936f4d7a6e0a88f89"
    );
    assert!(reference.accepted.contains(&0));
    assert_eq!(reference.image_size, image.then_some([73, 38]));
    assert_eq!(
        reference.gguf_target_revision.as_deref(),
        gguf.as_ref()
            .map(|_| "e8a2cecf0e78914f07cc27b9be711a9b2c7561d9"),
    );

    if image {
        let target = reference
            .publisher_decoder
            .as_ref()
            .expect("pinned publisher decoder for the image reference");
        assert_eq!(target.revision, "046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3");
        assert_eq!(target.torch_version, "2.13.0");
        assert_eq!(target.verification_chunk_tokens, 1);
        assert_eq!(reference.draft_device.as_deref(), Some("cpu"));
    }
    let stream =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    let expected = Array::load_safetensors(fixture, &stream).unwrap();

    let actual = capture_draft(
        gguf.as_deref().unwrap_or(&checkpoint),
        &checkpoint,
        execution_device(),
        image,
        reference.prompt,
        reference.generated.len(),
    );
    let expected = reference
        .proposals
        .into_iter()
        .zip(reference.accepted)
        .enumerate()
        .map(|(index, (tokens, accepted))| {
            let row = &expected[&format!("draft.{index}")];
            let scores = row.evaluated().unwrap().try_to_vec::<f32>().unwrap();
            ExpectedBlock {
                tokens,
                accepted,
                scores,
            }
        })
        .collect();
    compare_draft(actual, reference.generated, expected);
}

fn execution_device() -> &'static str {
    if cfg!(feature = "metal") {
        "metal:0"
    } else {
        "cpu:0"
    }
}

#[test]
#[ignore = "requires the released Mini IQ4_NL target, publisher DSpark sidecar, and independent proposal scores"]
fn released_inkling2_gguf_dspark_proposals() {
    acceptance(
        false,
        Some(PathBuf::from(
            std::env::var_os("OI_KIT_INFERENCE_MINI_DSPARK_GGUF").unwrap(),
        )),
    );
}

struct CaptureRun {
    generated: Vec<u32>,
    blocks: Vec<CapturedBlock>,
}
struct CapturedBlock {
    tokens: Vec<u32>,
    scores: Vec<f32>,
    dispositions: Vec<SpeculativeProposalDisposition>,
}
struct ExpectedBlock {
    tokens: Vec<u32>,
    scores: Vec<f32>,
    accepted: usize,
}

fn accepted_count(dispositions: &[SpeculativeProposalDisposition]) -> usize {
    dispositions
        .iter()
        .filter(|&&v| v == SpeculativeProposalDisposition::Accepted)
        .count()
}

fn capture_draft(
    checkpoint: &Path,
    publisher: &Path,
    execution_device: &str,
    image: bool,
    prompt_ids: Vec<u32>,
    output_tokens: usize,
) -> CaptureRun {
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", execution_device).unwrap())
        .with_drafting(DraftingPlan::External {
            residency: super::inkling2_dspark_case::dspark_residency(),
            model: publisher.join("mtp.safetensors").display().to_string(),
            placement: DraftPlacementPlan::Target,
            max_draft_tokens: 3,
            lookahead: false,
            adaptive_lookahead: false,
        });
    let mut loaded =
        LoadedModel::load_execution_plan(&MlxBackendFactory::default(), checkpoint, &plan, None)
            .unwrap();
    let chat = loaded
        .model_mut()
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({
                "role": "user",
                "content": [{"type": "text", "text": "Continue this sentence in French: Le soleil se lève à"}]
            })],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(output_tokens),
            temperature: Some(0.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let limits = CaptureUsage {
        captures: 128,
        retained_bytes: 4 << 30,
        host_bytes: 256 << 20,
        encoded_bytes: 256 << 20,
    };
    let capture = loaded
        .model()
        .prepare_speculative_capture(
            settings,
            CapturePlan {
                schema_version: CAPTURE_SCHEMA_VERSION,
                provenance: Default::default(),
                selections: vec![CaptureSelection {
                    id: "logits".into(),
                    path: MODEL_LOGITS_OBSERVATION_PATH.into(),
                    schedule: Default::default(),
                    slices: Vec::new(),
                    transform: CaptureTransform::FullTensor,
                }],
                limits: CaptureLimits {
                    per_step: limits,
                    cumulative: limits,
                    physical_native_bytes: None,
                    on_limit: CaptureLimitPolicy::Fail,
                },
            },
        )
        .unwrap();
    let input = if image {
        #[cfg(not(feature = "image"))]
        panic!("image DSpark acceptance requires the image feature");
        #[cfg(feature = "image")]
        {
            let prompt = loaded
                .model()
                .prepare_multimodal_input(&super::inkling2_dspark_case::dspark_image_prompt(false))
                .unwrap();
            PreparedChatInput::prepared_input(&chat, prompt)
        }
    } else {
        PreparedChatInput::token_ids(&chat, prompt_ids)
    };
    let mut blocks = Vec::new();
    let mut observed = Vec::new();
    let output = loaded
        .with_controlled(
            GenerationRequest {
                output_mode: OutputMode::Text,
                control_handle: None,
                input,
                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            GenerationControlOptions {
                speculative_capture: Some(capture),
                trace_limits: TraceLimits {
                    per_record_bytes: 32 << 20,
                    total_bytes: 128 << 20,
                },
                ..Default::default()
            },
            |control| {
                let session = control.speculative().expect("conditioned assistant");
                while let Some(step) = session.step()? {
                    for prediction in step.captures {
                        if prediction.role == SpeculativeCaptureRole::Draft {
                            let mut records = prediction.capture.records;
                            assert_eq!(records.len(), 1);
                            let Some(CapturePayload::Tensor(row)) = records.remove(0).payload
                            else {
                                panic!("missing draft logit row");
                            };
                            let TensorObservationData::F32(values) = row.data() else {
                                panic!("draft logit observations must be F32");
                            };
                            observed.extend_from_slice(values);
                        }
                    }
                    if let Some(verification) = step.verification {
                        blocks.push(CapturedBlock {
                            tokens: verification.proposals.token_ids,
                            scores: std::mem::take(&mut observed),
                            dispositions: verification.dispositions,
                        });
                    }
                }
                Ok(())
            },
        )
        .unwrap();
    CaptureRun {
        generated: output.token_ids().to_vec(),
        blocks,
    }
}

fn compare_draft(actual: CaptureRun, generated: Vec<u32>, expected: Vec<ExpectedBlock>) {
    assert!(expected.iter().any(|block| block.accepted == 0));
    let mut worst_error = 0.0f64;
    let mut failed_blocks = Vec::new();
    for (block, (actual, expected)) in actual.blocks.iter().zip(&expected).enumerate() {
        let count = expected.tokens.len();
        let width = expected.scores.len() / count;
        if actual.scores.len() == expected.scores.len() {
            let parity = compare_checkpoint_logit_rows(
                actual.scores.clone(),
                expected.scores.clone(),
                count,
                width,
            )
            .unwrap();
            let Some(ParityMetrics::Logits { rows, .. }) = &parity.observations[0].metrics else {
                panic!("missing proposal score results");
            };
            for row in rows {
                worst_error = worst_error.max(row.numeric.relative_l2.unwrap());
            }
            if !parity.passed {
                failed_blocks.push(block);
            }
            println!("DSpark block {block} score comparison {rows:?}");
        }
    }
    println!("DSpark maximum relative L2: {worst_error}");
    assert_eq!(actual.generated, generated);
    assert_eq!(actual.blocks.len(), expected.len());
    for (block, (actual, expected)) in actual.blocks.into_iter().zip(expected).enumerate() {
        let count = expected.tokens.len();
        let width = expected.scores.len() / count;
        assert_eq!(actual.tokens.len(), count);
        assert_eq!(actual.scores.len(), expected.scores.len());
        assert_eq!(
            accepted_count(&actual.dispositions),
            expected.accepted,
            "DSpark block {block}"
        );
        for (index, (&actual_token, &expected_token)) in
            actual.tokens.iter().zip(&expected.tokens).enumerate()
        {
            if actual_token != expected_token {
                let row = &expected.scores[index * width..(index + 1) * width];
                assert!(
                    actual.dispositions[index] == SpeculativeProposalDisposition::Discarded
                        && row[actual_token as usize] == row[expected_token as usize],
                    "DSpark block {block} proposal {index} chose {actual_token}, expected {expected_token}",
                );
            }
        }
    }
    assert!(
        failed_blocks.is_empty(),
        "DSpark proposal score parity failed in blocks {failed_blocks:?}"
    );
}
