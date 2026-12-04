//! Released Candle acceptance for one tokenizer-compatible target and draft.
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, GenerationControlOptions, GenerationRequest, GenerationStep,
    ObservedGenerationEvent, OutputMode, PreparedChatGenerationSettings, PreparedChatInput,
    PreparedTextModel, TextModelOptions,
};
use oi_kit_inference::runtime::chat::ChatTemplateRequest;
use oi_kit_inference_backend_candle::CandleBackendFactory;
use oi_kit_inference_core::{
    capture::{
        CaptureLimitPolicy, CaptureLimits, CaptureOutcome, CapturePayload, CapturePlan,
        CaptureProvenance, CaptureSelection, CaptureTransform, CaptureUsage, CapturedStep,
        CAPTURE_SCHEMA_VERSION,
    },
    decoding::{DecodingMode, SpeculationOptions, SpeculationOptionsRequest},
    execution_control::SnapshotLimits,
    speculative::SpeculativeCaptureRole,
    DevicePlan, DraftPlacementPlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
    ResidencyPlan, SpeculativeDraft,
};
use std::num::NonZeroUsize;

fn capture_plan(token_ids: &[u32]) -> CapturePlan {
    let per_step = CaptureUsage {
        captures: 16,
        retained_bytes: 16 << 20,
        host_bytes: 16 << 20,
        encoded_bytes: 1 << 20,
    };
    CapturePlan {
        schema_version: CAPTURE_SCHEMA_VERSION,
        provenance: CaptureProvenance::Session,
        selections: vec![
            CaptureSelection {
                id: "logits".into(),
                path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                schedule: Default::default(),
                slices: vec![],
                transform: CaptureTransform::TopCandidates { count: 8 },
            },
            CaptureSelection {
                id: "token".into(),
                path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                schedule: Default::default(),
                slices: vec![],
                transform: CaptureTransform::TokenScores {
                    position: None,
                    token_ids: token_ids.to_vec(),
                },
            },
        ],
        limits: CaptureLimits {
            per_step,
            cumulative: CaptureUsage {
                captures: 1024,
                retained_bytes: 2 << 30,
                host_bytes: 1 << 30,
                encoded_bytes: 64 << 20,
            },
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
    }
}

fn scores(step: &CapturedStep) -> Vec<CapturePayload> {
    assert_eq!(step.records.len(), 2);
    step.records
        .iter()
        .map(|record| {
            record
                .payload
                .clone()
                .expect("expected captured target scores")
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut paths = std::env::args_os().skip(1).peekable();
    let qwen_self = paths.next_if(|arg| arg == "--qwen-self").is_some();
    let target_path = paths.next().expect("target artifact path");
    let target = inspect_artifact(&ArtifactSource::new(&target_path))?;
    let draft_path = if qwen_self {
        target_path
    } else {
        paths.next().expect("draft artifact path")
    }
    .into_string()
    .expect("draft path is UTF-8");
    let target_device = paths
        .next()
        .map(|device| device.into_string().expect("UTF-8 device"));
    let device = DevicePlan::new("candle", target_device.as_deref().unwrap_or("cpu:0"))?;
    let placement = match paths.next() {
        Some(draft_device) => DraftPlacementPlan::Device {
            device: DevicePlan::new("candle", draft_device.into_string().expect("UTF-8 device"))?,
        },
        None => DraftPlacementPlan::Target,
    };
    let topology = placement.execution_topology(&device);
    let factory = CandleBackendFactory::for_device(&device)?;
    let plan = ExecutionPlan::fully_resident(device).with_drafting(DraftingPlan::External {
        model: draft_path,
        residency: ResidencyPlan::FullyResident,
        placement,
        max_draft_tokens: 3,
        lookahead: false,
        adaptive_lookahead: false,
    });
    let mut model = PreparedTextModel::from_artifact(target, TextModelOptions::default())?
        .select_execution_plan(&factory, &plan, None)?
        .load()?;
    let (target, drafting) = model.parts_mut();
    let oi_kit_inference_core::RealizedDrafting::External(draft) = drafting else {
        return Err("planned draft was not installed".into());
    };
    let chat = target.prepare_chat(ChatTemplateRequest {
        messages: vec![serde_json::json!({"role":"user","content":"Write a short story about a cat who finds a key."})],
        add_generation_prompt: true,
        ..Default::default()
    })?;
    let spec: SpeculationOptions = SpeculationOptionsRequest {
        max_draft_tokens: NonZeroUsize::new(3).unwrap(),
        ..Default::default()
    }
    .try_into()?;
    let (max_tokens, selected_ids, runs): (_, &[u32], &[_]) = if qwen_self {
        (40, &[279, 358], &[(false, 12)])
    } else {
        (10, &[6403], &[(false, 12), (true, 12), (true, 949)])
    };
    let retained_bytes = if qwen_self { 1 << 30 } else { 128 << 20 };
    for &(do_sample, seed) in runs {
        let settings = PreparedChatGenerationSettings {
            seed,
            overrides: GenerationConfigOverrides {
                do_sample: Some(do_sample),
                temperature: Some(0.85),
                top_k: Some(32),
                top_p: Some(0.91),
                min_p: Some(0.05),
                max_new_tokens: Some(max_tokens),
                ..Default::default()
            },
            ..Default::default()
        };
        let request = |settings| GenerationRequest {
            input: PreparedChatInput::RenderedPrompt(&chat),
            output_mode: OutputMode::Text,
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            control_handle: None,
            on_event: |_: oi_kit_inference_core::SemanticEvent| {},
        };
        target.reset()?;
        let baseline = target.session().generate(request(settings))?;
        let mut baseline_scores = Vec::new();
        if qwen_self {
            target.reset()?;
            let observed = target.session().generate_observed(
                request(settings),
                GenerationControlOptions {
                    capture: capture_plan(selected_ids),
                    ..Default::default()
                },
                |step| {
                    let GenerationStep::Ordinary(records) = step else {
                        panic!("expected target-only decode")
                    };
                    for record in records {
                        match record.generation.event {
                            ObservedGenerationEvent::Token {
                                captures: Some(c), ..
                            }
                            | ObservedGenerationEvent::Progress {
                                captures: Some(c), ..
                            } => {
                                assert_eq!(c.prediction_index as usize, baseline_scores.len());
                                baseline_scores.push(scores(&c));
                            }
                            _ => {}
                        }
                    }
                    std::ops::ControlFlow::Continue(())
                },
            )?;
            assert_eq!(observed.token_ids, baseline.token_ids);
            assert_eq!(baseline_scores.len(), max_tokens);
        }
        let settings = PreparedChatGenerationSettings {
            decoding_mode: Some(DecodingMode::SelfSpeculation(spec)),
            ..settings
        };
        target.reset()?;
        let ordinary = target
            .drafting_session(SpeculativeDraft::External(draft), Some(spec))
            .generate(request(settings))?;
        let mut captures = 0;
        let charge = std::cell::Cell::new(0);
        let mut score_rows = 0;
        let mut record = |step: oi_kit_inference::api::ControlledSpeculativeStep,
                          first_pass: bool| {
            for capture in step.captures {
                if qwen_self && first_pass && capture.role == SpeculativeCaptureRole::Target {
                    assert_eq!(capture.position as usize, score_rows);
                    assert_eq!(
                        scores(&capture.capture),
                        baseline_scores[score_rows],
                        "target prediction {score_rows}"
                    );
                    score_rows += 1;
                }
                assert!(capture.capture.cumulative_usage.captures >= charge.get());
                charge.set(capture.capture.cumulative_usage.captures);
                assert!(capture.capture.records.iter().all(|record| {
                    matches!(
                        record.outcome,
                        CaptureOutcome::Captured { .. } | CaptureOutcome::Skipped { .. }
                    )
                }));
            }
            charge.get()
        };
        target.reset()?;
        let controlled = target
            .drafting_session(SpeculativeDraft::External(draft), Some(spec))
            .with_controlled(
                request(settings),
                GenerationControlOptions {
                    capture: capture_plan(selected_ids),
                    speculative_snapshots: Some(SnapshotLimits {
                        max_snapshots: 2,
                        max_branches: 1,
                        retained_bytes,
                        cumulative_copy_bytes: 4 * retained_bytes,
                    }),
                    ..Default::default()
                },
                |control| {
                    let session = control.speculative().unwrap();
                    let step = session.step()?.unwrap();
                    assert!(!step.committed_token_ids.is_empty());
                    assert!(!step.captures.is_empty());
                    captures = record(step, true);
                    assert!(session.can_snapshot(), "{:?}", session.snapshot_support());
                    let saved = session.snapshot()?;
                    while let Some(step) = session.step()? {
                        captures = record(step, true);
                    }
                    let tokens = session.token_ids().to_vec();
                    let charge = session.snapshot_usage().cumulative_copy_bytes;
                    session.restore(&saved)?;
                    while let Some(step) = session.step()? {
                        captures = record(step, false);
                    }
                    assert_eq!(session.token_ids(), tokens);
                    assert!(session.snapshot_usage().cumulative_copy_bytes > charge);
                    let branch = session.fork(&saved)?;
                    session.exchange(&branch)?;
                    // The branch changes one decision while the parent retains
                    // its independently completed state and sampling history.
                    let next = session.token_ids().len();
                    let token = if tokens[next] == 504 { 2644 } else { 504 };
                    session.force_next_token(token)?;
                    while let Some(step) = session.step()? {
                        captures = record(step, false);
                    }
                    assert_eq!(session.token_ids()[next], token);
                    session.exchange(&branch)?;
                    assert_eq!(session.token_ids(), tokens);
                    Ok(())
                },
            )?;
        assert_eq!(ordinary.token_ids, controlled.token_ids);
        assert_eq!(ordinary.token_ids.len(), max_tokens);
        if !do_sample {
            assert_eq!(ordinary.token_ids, baseline.token_ids);
        }
        assert!(captures > 0);
        let stats = ordinary
            .stats()
            .drafting
            .as_ref()
            .expect("drafting metrics");
        assert_eq!(stats.execution_topology(), topology);
        assert_eq!(
            controlled
                .stats()
                .drafting
                .as_ref()
                .unwrap()
                .execution_topology(),
            topology,
        );
        if qwen_self {
            assert_eq!(score_rows, max_tokens);
            assert!(stats.accept_lens().contains(&3));
            assert_eq!(stats.accepted_tokens(), stats.draft_tokens());
        } else if !do_sample {
            assert!(stats.accepted_tokens() > 0 && stats.accepted_tokens() < stats.draft_tokens());
        }
        if !do_sample {
            let mut committed = Vec::new();
            target.reset()?;
            let cancelled = target
                .drafting_session(SpeculativeDraft::External(draft), Some(spec))
                .with_controlled(
                    request(settings),
                    GenerationControlOptions::default(),
                    |control| {
                        let session = control.speculative().expect("controlled speculative route");
                        session.step()?.expect("first committed step");
                        committed = session.token_ids().to_vec();
                        session.cancel()?;
                        Ok(())
                    },
                )?;
            assert_eq!(
                cancelled.finish_reason(),
                oi_kit_inference_core::FinishReason::Cancelled
            );
            assert_eq!(cancelled.token_ids, committed);
        }
        println!(
            "seed={seed} stochastic={do_sample} accepted={}/{} capture_charges={captures} tokens={:?}",
            stats.accepted_tokens(), stats.draft_tokens(), ordinary.token_ids,
        );
    }
    Ok(())
}
