use super::*;
use oi_kit_inference::api::{
    GenerationControlOptions, SpeculativeControlError,
    SpeculativeProposalDisposition as Disposition,
};
use oi_kit_inference_core::{
    execution_control::SnapshotLimits, generation::SpeculativeRequestStatus as Status,
};
use std::time::{Duration, Instant};

fn setup() -> (
    LoadedModel<MockBackend, MockSession>,
    PreparedChat,
    PreparedChatGenerationSettings,
) {
    let mut model = unicode_model(None);
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(6),
            ..Default::default()
        },
        ..Default::default()
    };
    (model, chat, settings)
}
fn options() -> GenerationControlOptions {
    GenerationControlOptions {
        speculative_snapshots: Some(SnapshotLimits {
            max_snapshots: 2,
            max_branches: 0,
            retained_bytes: 16 << 20,
            cumulative_copy_bytes: 64 << 20,
        }),
        ..Default::default()
    }
}

#[test]
fn speculative_mode_commands_share_uninterrupted_delivery_and_controlled_handoffs() {
    use oi_kit_inference_core::decoding::{DecodingMode, DecodingModeError, SpeculationOptions};
    use oi_kit_inference_core::execution_control::GenerationControlHandle;
    let speculation = SpeculationOptions::default()
        .with_proposal_capacity(std::num::NonZeroUsize::new(1).unwrap());
    let mut results = Vec::new();
    for controlled in [false, true] {
        let (mut model, chat, settings) = setup();
        let handle = GenerationControlHandle::default();
        let mut events = Vec::new();
        let mut delivered = 0;
        let request = (
            SpeculativeDraft::Embedded,
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: Some(&handle),
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(speculation),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |event| {
                    if matches!(event, SemanticEvent::TextDelta(_)) {
                        delivered += 1;
                        match delivered {
                            1 => handle
                                .request_decoding_mode(DecodingMode::Autoregressive)
                                .unwrap(),
                            2 => handle
                                .request_decoding_mode(DecodingMode::SelfSpeculation(speculation))
                                .unwrap(),
                            _ => {}
                        }
                    }
                    events.push(event);
                },
            },
        );
        let output = if controlled {
            {
                let (drafting, mut request) = request;
                request.output_mode = oi_kit_inference::api::OutputMode::Text;
                model.drafting_session(drafting, None).with_controlled(
                    request,
                    options(),
                    |session| {
                        let session = session.speculative().expect("speculative executor");
                        session.step()?;
                        assert_eq!(
                            session.decoding_state().unwrap().pending,
                            Some(DecodingMode::Autoregressive)
                        );
                        assert!(matches!(
                            session
                                .request_decoding_mode(DecodingMode::SelfSpeculation(speculation)),
                            Err(SpeculativeControlError::DecodingMode(
                                DecodingModeError::ModeChangePending
                            ))
                        ));
                        let mut acknowledgements = Vec::new();
                        let mut saved = None;
                        while let Some(step) = session.step()? {
                            if let Some(ack) = step.decoding.unwrap().acknowledgement {
                                if acknowledgements.last() != Some(&ack.committed_position) {
                                    acknowledgements.push(ack.committed_position);
                                    assert!(
                                        step.drafted.is_none()
                                            && step.committed_token_ids.is_empty()
                                    );
                                }
                                if ack.committed_position == 1 && saved.is_none() {
                                    saved = Some(session.snapshot()?);
                                }
                            }
                        }
                        assert_eq!(acknowledgements, [1, 2]);
                        // Restoring the first settled row preserves its scores and the
                        // next pending command without replaying a committed suffix.
                        let prefix = session.token_ids().to_vec();
                        let spent = session.snapshot_usage().cumulative_copy_bytes;
                        session.restore(saved.as_ref().unwrap())?;
                        assert_eq!(session.token_ids(), [7]);
                        assert_eq!(
                            session.decoding_state().unwrap().active,
                            DecodingMode::Autoregressive
                        );
                        assert!(session.snapshot_usage().cumulative_copy_bytes > spent);
                        while session.step()?.is_some() {
                            if session.token_ids().len() == 2 {
                                session.request_decoding_mode(DecodingMode::SelfSpeculation(
                                    speculation,
                                ))?;
                            }
                        }
                        assert_eq!(session.token_ids(), prefix);
                        Ok(())
                    },
                )
            }
            .unwrap()
        } else {
            {
                let (drafting, mut request) = request;
                request.output_mode = oi_kit_inference::api::OutputMode::Text;
                model.drafting_session(drafting, None).generate(request)
            }
            .unwrap()
        };
        assert!(handle.decoding_state().unwrap().terminal);
        assert_eq!(
            handle.request_decoding_mode(DecodingMode::Autoregressive),
            Err(DecodingModeError::Terminal)
        );
        results.push((output.token_ids().to_vec(), events));
    }
    assert_eq!(results[0].0, [7, 11, 11, 11, 17, 11]);
    assert_eq!(results[0].0, results[1].0);
    // Restore delivers a second continuation under the same cumulative budgets.
    assert_eq!(results[0].1, results[1].1[..results[0].1.len()]);
}

#[test]
fn retained_draft_source_admits_initial_ar_and_forecasts_only_causal_work() {
    use oi_kit_inference_core::decoding::{DecodingMode, SpeculationOptions};
    use oi_kit_inference_core::execution_control::GenerationControlHandle;
    let speculation = SpeculationOptions::default()
        .with_proposal_capacity(std::num::NonZeroUsize::new(1).unwrap());
    let mut results = Vec::new();
    for controlled in [false, true] {
        let (mut model, chat, mut settings) = setup();
        settings.decoding_mode = None;
        let handle = GenerationControlHandle::default();
        let mut delivered = 0;
        let mut request = (
            SpeculativeDraft::Embedded,
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: Some(&handle),
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |event| {
                    if matches!(event, SemanticEvent::TextDelta(_)) {
                        delivered += 1;
                        if delivered == 2 {
                            handle
                                .request_decoding_mode(DecodingMode::SelfSpeculation(speculation))
                                .unwrap();
                        }
                    }
                },
            },
        );
        let forecast = model
            .drafting_session(request.0.reborrow(), None)
            .forecast_generation(&request.1, &Default::default())
            .unwrap();
        assert_eq!(forecast.speculative.as_ref().unwrap().max_draft_tokens, 0);
        assert_eq!(
            forecast
                .speculative
                .as_ref()
                .unwrap()
                .scheduler
                .lookahead_blocks,
            0
        );
        for pool in &forecast.estimate.domains {
            assert!(pool.phases.iter().all(|phase| phase.phase
                != oi_kit_inference_runtime::memory_estimation::MemoryPhase::SpeculativeDraft));
        }
        let output = if controlled {
            {
                let (drafting, mut request) = request;
                request.output_mode = oi_kit_inference::api::OutputMode::Text;
                model.drafting_session(drafting, None).with_controlled(
                    request,
                    options(),
                    |session| {
                        let session = session.speculative().expect("speculative executor");
                        session.step()?;
                        assert_eq!(
                            session.decoding_state().unwrap().active,
                            DecodingMode::Autoregressive
                        );
                        while session.step()?.is_some() {}
                        assert_eq!(
                            session
                                .decoding_state()
                                .unwrap()
                                .acknowledgement
                                .unwrap()
                                .committed_position,
                            2
                        );
                        Ok(())
                    },
                )
            }
            .unwrap()
        } else {
            {
                let (drafting, mut request) = request;
                request.output_mode = oi_kit_inference::api::OutputMode::Text;
                model.drafting_session(drafting, None).generate(request)
            }
            .unwrap()
        };
        results.push(output.token_ids().to_vec());
    }
    assert_eq!(results[0], [7, 11, 11, 11, 17, 11]);
    assert_eq!(results[0], results[1]);
}

#[test]
fn speculative_branch_mailboxes_preserve_inactive_commands_and_close_on_release() {
    use oi_kit_inference_core::decoding::{DecodingMode, DecodingModeError, SpeculationOptions};
    use oi_kit_inference_core::execution_control::GenerationControlHandle;
    let (mut model, chat, settings) = setup();
    let parent = GenerationControlHandle::default();
    let child_commands = GenerationControlHandle::default();
    let mut limits = options();
    limits.speculative_snapshots.as_mut().unwrap().max_branches = 1;
    let speculation = SpeculationOptions::default()
        .with_proposal_capacity(std::num::NonZeroUsize::new(1).unwrap());
    model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Text,
                control_handle: Some(&parent),
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(speculation),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            limits,
            |session| {
                let session = session.speculative().expect("speculative executor");
                session.step()?;
                let saved = session.snapshot()?;
                let spent = session.snapshot_usage().cumulative_copy_bytes;
                let child = session.fork(&saved)?;
                assert!(session.snapshot_usage().cumulative_copy_bytes > spent);
                parent.request_decoding_mode(DecodingMode::Autoregressive)?;
                session.exchange(&child)?;
                session.bind_control_handle(&child_commands)?;
                assert_eq!(session.decoding_state().unwrap().pending, None);
                assert_eq!(
                    parent.decoding_state().unwrap().pending,
                    Some(DecodingMode::Autoregressive)
                );
                let changed = DecodingMode::SelfSpeculation(
                    speculation.with_proposal_capacity(std::num::NonZeroUsize::new(2).unwrap()),
                );
                child_commands.request_decoding_mode(changed)?;
                session.exchange(&child)?;
                assert_eq!(
                    session.decoding_state().unwrap().pending,
                    Some(DecodingMode::Autoregressive)
                );
                assert_eq!(
                    child_commands.decoding_state().unwrap().pending,
                    Some(changed)
                );
                session.exchange(&child)?;
                assert_eq!(session.decoding_state().unwrap().pending, Some(changed));
                session.release_branch(&child)?;
                assert_eq!(
                    parent.request_decoding_mode(DecodingMode::Autoregressive),
                    Err(DecodingModeError::Terminal)
                );
                assert!(!child_commands.decoding_state().unwrap().terminal);
                Ok(())
            },
        )
        .unwrap();
    assert!(child_commands.decoding_state().unwrap().terminal);
}

#[test]
fn speculative_forecast_covers_a_pending_return_from_ar_without_advancing() {
    use oi_kit_inference_core::decoding::{DecodingMode, SpeculationOptions};
    let (mut model, chat, settings) = setup();
    let speculation = SpeculationOptions::default()
        .with_proposal_capacity(std::num::NonZeroUsize::new(1).unwrap());
    model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Text,
                control_handle: None,
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                        speculation,
                    )),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            options(),
            |session| {
                let session = session.speculative().expect("speculative executor");
                session.step()?;
                let settled = session
                    .forecast_remaining_generation(0, &Default::default())
                    .unwrap();
                assert_eq!(settled.continuation.target.additional_input_tokens, 0);
                session.request_decoding_mode(DecodingMode::Autoregressive)?;
                let prefix = session.token_ids().to_vec();
                let usage = session.snapshot_usage();
                let handoff = session
                    .forecast_remaining_generation(0, &Default::default())
                    .unwrap();
                assert_eq!(handoff.continuation.target.additional_input_tokens, 1);
                assert_eq!(handoff.continuation.settlement_input_tokens, 1);
                for pool in &handoff.estimate.domains {
                    assert_eq!(
                        pool.phases
                            .iter()
                            .map(|phase| phase.phase)
                            .collect::<Vec<_>>(),
                        vec![
                            oi_kit_inference_runtime::memory_estimation::MemoryPhase::ContinuationStart,
                            oi_kit_inference_runtime::memory_estimation::MemoryPhase::SpeculativeVerification,
                            oi_kit_inference_runtime::memory_estimation::MemoryPhase::SpeculativeCommit,
                        ]
                    );
                    assert!(pool.phases[1].workspace.upper_bytes.unwrap() > 0);
                }
                assert_eq!(session.token_ids(), prefix);
                assert_eq!(session.snapshot_usage(), usage);
                session.step()?;
                let ar = session
                    .forecast_remaining_generation(3, &Default::default())
                    .unwrap();
                assert_eq!(ar.speculative.max_draft_tokens, 0);
                let prefix = session.token_ids().to_vec();
                let usage = session.snapshot_usage();
                let next = DecodingMode::SelfSpeculation(
                    speculation.with_proposal_capacity(std::num::NonZeroUsize::new(3).unwrap()),
                );
                session.request_decoding_mode(next)?;
                let pending = session
                    .forecast_remaining_generation(3, &Default::default())
                    .unwrap();
                assert_eq!(pending.decoding.unwrap().pending, Some(next));
                assert_eq!(pending.speculative.max_draft_tokens, 3);
                assert!(
                    pending.continuation.target.additional_input_tokens
                        > ar.continuation.target.additional_input_tokens
                );
                assert_eq!(session.token_ids(), prefix);
                assert_eq!(session.snapshot_usage(), usage);
                assert_eq!(session.decoding_state().unwrap().pending, Some(next));
                Ok(())
            },
        )
        .unwrap();
}

#[cfg(feature = "tensor-capture")]
#[test]
fn public_internal_activation_authority_preserves_parity_and_applies_edits() {
    use oi_kit_inference::api::SpeculativeActivationPlan;
    use oi_kit_inference_core::{capture::*, intervention::*};
    for factor in [1.0, 2.0] {
        let (mut model, chat, settings) = setup();
        let request = || {
            (
                SpeculativeDraft::Embedded,
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![3, 4]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
            )
        };
        let baseline = {
            let (drafting, mut request) = request();
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model.drafting_session(drafting, None).generate(request)
        }
        .unwrap();
        let plan = model
            .prepare_speculative_activations(SpeculativeActivationPlan {
                schema_version:
                    oi_kit_inference_core::speculative::SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
                captures: observed_mock::plan(),
                interventions: observed_mock::intervention_plan(factor),
                bounds: CaptureInvocationBounds {
                    batch: 1,
                    max_sequence: 4,
                    max_context: None,
                    max_predictions: 6,
                },
            })
            .unwrap();
        let identity = plan.identity().to_owned();
        let mut records = Vec::new();
        let output = {
            let (drafting, mut request) = request();
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model.drafting_session(drafting, None).with_controlled(
                request,
                GenerationControlOptions {
                    speculative_activations: Some(plan.clone()),
                    ..options()
                },
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    while let Some(step) = session.step()? {
                        assert!(step.captures.is_empty());
                        records.extend(step.activations);
                    }
                    assert!(session.take_activation_evidence()?.is_none());
                    Ok(())
                },
            )
        }
        .unwrap();
        assert_eq!(output.token_ids()[0], (7.0 * factor) as u32);
        if factor == 1.0 {
            assert_eq!(output.token_ids(), baseline.token_ids());
        }
        assert_eq!(records[0].captures.invocation.unwrap().sequence, 2);
        assert!(records
            .iter()
            .all(|r| r.completed && r.admission_identity.as_deref() == Some(identity.as_str())));
        assert!(records
            .iter()
            .flat_map(|r| &r.captures.interventions)
            .any(|edit| edit.outcome == InterventionOutcome::Applied));
        let mut continuous = Vec::new();
        let streamed = {
            let (drafting, mut request) = request();
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model.drafting_session(drafting, None).generate_observed(
                request,
                GenerationControlOptions {
                    speculative_activations: Some(plan.clone()),
                    ..Default::default()
                },
                |step| {
                    let oi_kit_inference::api::GenerationStep::Speculative(step) = step else {
                        panic!("expected speculative action")
                    };
                    continuous.extend(step.activations);
                    std::ops::ControlFlow::Continue(())
                },
            )
        }
        .unwrap();
        assert_eq!(streamed.token_ids(), output.token_ids());
        assert_eq!(continuous.len(), records.len());
        for (a, b) in continuous.iter().zip(&records) {
            assert_eq!(
                (a.origin, a.phase, a.captures.invocation),
                (b.origin, b.phase, b.captures.invocation)
            );
            assert_eq!(a.captures.records, b.captures.records);
            assert_eq!(a.captures.interventions, b.captures.interventions);
        }
        let fresh = {
            let (drafting, mut request) = request();
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model.drafting_session(drafting, None).generate(request)
        }
        .unwrap();
        assert_eq!(fresh.token_ids(), baseline.token_ids());
        let (mut other, _, _) = setup();
        let mut entered = false;
        let result = {
            let (drafting, mut request) = request();
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            other.drafting_session(drafting, None).with_controlled(
                request,
                GenerationControlOptions {
                    speculative_activations: Some(plan),
                    ..Default::default()
                },
                |_| {
                    entered = true;
                    Ok(())
                },
            )
        };
        assert!(result.is_err());
        assert!(!entered);
    }
}

#[cfg(feature = "tensor-capture")]
#[test]
fn failed_internal_actions_deliver_bounded_original_evidence_without_recovery() {
    use oi_kit_inference::api::SpeculativeActivationPlan;
    use oi_kit_inference_core::{capture::*, intervention::InterventionPlan};
    for transport_bytes in [1, 1 << 20] {
        let (mut model, chat, settings) = setup();
        let mut captures = observed_mock::plan();
        captures.selections[0].id = "injected-native-failure".into();
        let plan = model
            .prepare_speculative_activations(SpeculativeActivationPlan {
                schema_version:
                    oi_kit_inference_core::speculative::SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
                captures,
                interventions: InterventionPlan::none(),
                bounds: CaptureInvocationBounds {
                    batch: 1,
                    max_sequence: 4,
                    max_context: None,
                    max_predictions: 6,
                },
            })
            .unwrap();
        let result = model
            .drafting_session(SpeculativeDraft::Embedded, None)
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![3, 4]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| panic!("failed prefill published"),
                },
                GenerationControlOptions {
                    speculative_activations: Some(plan),
                    trace_limits: oi_kit_inference::api::TraceLimits {
                        per_record_bytes: transport_bytes,
                        total_bytes: transport_bytes,
                    },
                    ..Default::default()
                },
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    let error = session.step().unwrap_err();
                    let SpeculativeControlError::Backend(source) = &error else {
                        panic!("lost original backend error: {error}");
                    };
                    assert!(std::error::Error::source(source).is_some());
                    let evidence = session.take_activation_evidence();
                    if transport_bytes == 1 {
                        assert!(matches!(
                            evidence,
                            Err(SpeculativeControlError::Capture(CaptureError::Limit {
                                budget: CaptureBudget::Encoded,
                                ..
                            }))
                        ));
                    } else {
                        let evidence = evidence?.unwrap();
                        assert_eq!(evidence.sequence, 0);
                        assert!(!evidence.activation.completed);
                        assert_eq!(evidence.activation.origin.committed_tokens, 0);
                    }
                    assert!(session.take_activation_evidence()?.is_none());
                    assert!(matches!(
                        session.step(),
                        Err(SpeculativeControlError::Failed)
                    ));
                    Err(error.into())
                },
            );
        assert!(result.is_err());
    }
}

#[test]
fn controlled_speculation_uses_identical_semantics_and_reports_accepted_and_failed_proposals() {
    let (mut model, chat, settings) = setup();
    let mut expected_events = Vec::new();
    let expected = model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::prepared_input(&chat, vec![CONTROL_REJECTION_PROMPT_TOKEN]),

            settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                decoding_mode: Some(
                    oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                        Default::default(),
                    ),
                ),
                ..settings
            },
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |e| expected_events.push(e),
        })
        .unwrap();
    let mut events = Vec::new();
    let mut steps = Vec::new();
    let output = model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::prepared_input(
                    &chat,
                    vec![CONTROL_REJECTION_PROMPT_TOKEN],
                ),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            Default::default(),
                        ),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |e| events.push(e),
            },
            options(),
            |session| {
                let session = session.speculative().expect("speculative executor");
                assert_eq!(session.status(), Status::Prefill);
                assert!(session.token_ids().is_empty());
                assert_eq!(session.timing().time_to_first_token(), None);
                while let Some(step) = session.step()? {
                    steps.push(step);
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(output.token_ids(), expected.token_ids());
    assert_eq!(output.finish_reason(), expected.finish_reason());
    assert_eq!(events, expected_events);
    assert!(steps.iter().any(|s| s
        .drafted
        .as_ref()
        .is_some_and(|d| d.token_ids == [11, 11, 11])));
    let verified = steps.iter().find_map(|s| s.verification.as_ref()).unwrap();
    assert_eq!(
        verified.dispositions,
        [
            Disposition::Accepted,
            Disposition::Rejected,
            Disposition::Discarded
        ]
    );
    assert_eq!(verified.committed_token_ids, [11, 12]);
    assert_eq!(
        steps
            .iter()
            .flat_map(|s| &s.committed_token_ids)
            .copied()
            .collect::<Vec<_>>(),
        output.token_ids()
    );
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.sequence, index as u64);
        let json = serde_json::to_value(step).unwrap();
        assert_eq!(json["epoch"], 0);
        assert_eq!(
            serde_json::from_value::<oi_kit_inference::api::ControlledSpeculativeStep>(json)
                .unwrap(),
            *step
        );
    }
}

#[test]
fn forced_token_ends_a_conflicting_masked_draft_and_preserves_causal_output() {
    use oi_kit_inference_core::decoding::DecodingMode;

    let (mut model, chat, mut settings) = setup();
    settings.overrides.temperature = Some(0.0);
    let mut run = |mode| {
        settings.decoding_mode = Some(mode);
        let mut steps = Vec::new();
        let output = model
            .drafting_session(SpeculativeDraft::SharedBackbone, None)
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Text,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![1]),
                    settings,
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
                Default::default(),
                |control| {
                    let session = control.speculative().unwrap();
                    session.step()?;
                    session.force_next_token(12)?;
                    while let Some(step) = session.step()? {
                        steps.push(step);
                    }
                    Ok(())
                },
            )
            .unwrap();
        (output, steps)
    };
    let (expected, _) = run(DecodingMode::Autoregressive);
    let (actual, steps) = run(DecodingMode::SelfSpeculation(Default::default()));
    assert_eq!(actual.token_ids(), expected.token_ids());
    assert_eq!(actual.finish_reason(), expected.finish_reason());
    assert_eq!(&actual.token_ids()[1..3], &[12, 17]);
    let forced: Vec<_> = steps
        .iter()
        .filter(|step| step.forced_token.is_some())
        .collect();
    assert_eq!(forced.len(), 1);
    assert_eq!(forced[0].forced_token, Some(12));
    let verification = forced[0].verification.as_ref().unwrap();
    assert_eq!(verification.proposals.token_ids, [11]);
    assert_eq!(verification.dispositions, [Disposition::Rejected]);
    assert_eq!(verification.committed_token_ids, [12]);
    assert!(steps
        .iter()
        .filter_map(|step| step.drafted.as_ref())
        .any(|draft| draft.token_ids.len() > 1));
}

#[cfg(feature = "tensor-capture")]
#[test]
fn controlled_speculative_snapshots_replay_semantics_without_rewinding_delivery_or_budgets() {
    let (mut model, chat, settings) = setup();
    let activations = model
        .prepare_speculative_activations(oi_kit_inference::api::SpeculativeActivationPlan {
            schema_version:
                oi_kit_inference_core::speculative::SPECULATIVE_ACTIVATION_SCHEMA_VERSION,
            captures: observed_mock::plan(),
            interventions: oi_kit_inference_core::intervention::InterventionPlan::none(),
            bounds: oi_kit_inference_core::capture::CaptureInvocationBounds {
                batch: 1,
                max_sequence: 4,
                max_context: None,
                max_predictions: 6,
            },
        })
        .unwrap();
    let mut events = Vec::new();
    let mut replayed = Vec::new();
    model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            Default::default(),
                        ),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |e| events.push(e),
            },
            GenerationControlOptions {
                speculative_activations: Some(activations),
                ..options()
            },
            |session| {
                let session = session.speculative().expect("speculative executor");
                assert!(matches!(
                    session.snapshot(),
                    Err(SpeculativeControlError::NotQuiescent)
                ));
                let first = session.step()?.unwrap();
                let last = first.activations.last().unwrap();
                let mut last_invocation = last.invocation;
                let mut last_usage = last.captures.cumulative_usage;
                let timing = session.timing();
                assert!(session.can_snapshot());
                let snapshot = session.snapshot()?;
                let usage = session.snapshot_usage();
                let mut sequences = Vec::new();
                for epoch in 0..2 {
                    let mut tokens = Vec::new();
                    while let Some(step) = session.step()? {
                        assert_eq!(step.epoch, epoch);
                        for activation in &step.activations {
                            assert!(activation.invocation > last_invocation);
                            assert!(
                                activation.captures.cumulative_usage.encoded_bytes
                                    > last_usage.encoded_bytes
                            );
                            last_invocation = activation.invocation;
                            last_usage = activation.captures.cumulative_usage;
                        }
                        sequences.push(step.sequence);
                        tokens.extend(step.committed_token_ids);
                        if step.status == Status::ReadyToSubmitVerification {
                            assert!(matches!(
                                session.snapshot(),
                                Err(SpeculativeControlError::NotQuiescent)
                            ));
                        }
                    }
                    replayed.push(tokens);
                    if epoch == 0 {
                        session.restore(&snapshot)?;
                        assert_eq!(session.token_ids(), [7]);
                        assert_eq!(session.epoch(), 1);
                        assert_eq!(session.timing(), timing);
                        assert_eq!(
                            session.snapshot_usage().retained_bytes,
                            usage.retained_bytes
                        );
                        assert!(
                            session.snapshot_usage().cumulative_copy_bytes
                                > usage.cumulative_copy_bytes
                        );
                    }
                }
                assert!(sequences.windows(2).all(|v| v[0] < v[1]));
                session.release_snapshot(&snapshot)?;
                assert_eq!(session.snapshot_usage().snapshots, 0);
                assert!(matches!(
                    session.restore(&snapshot),
                    Err(SpeculativeControlError::IncompatibleSnapshot)
                ));
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(replayed[0], replayed[1]);
    let terminal_indices = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| matches!(e, SemanticEvent::Finished { .. }).then_some(i))
        .collect::<Vec<_>>();
    assert_eq!(terminal_indices.len(), 2);
    // The decoder snapshot includes the buffered prefix, so both suffixes flush identically.
    let first = &events[..=terminal_indices[0]];
    let second = &events[terminal_indices[0] + 1..];
    assert!(first.ends_with(second));
}

#[test]
fn speculative_ttft_excludes_pause_and_delivery_and_counts_invisible_first_commit() {
    let (mut model, chat, mut settings) = setup();
    settings.overrides.max_new_tokens = Some(1);
    let wall = Instant::now();
    let mut delivered_timing = None;
    let output = model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Text,
                control_handle: None,
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            Default::default(),
                        ),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| std::thread::sleep(Duration::from_millis(40)),
            },
            options(),
            |session| {
                let session = session.speculative().expect("speculative executor");
                std::thread::sleep(Duration::from_millis(60));
                let step = session.step()?.unwrap();
                assert_eq!(step.committed_token_ids, [7]);
                delivered_timing = Some(step.timing);
                Ok(())
            },
        )
        .unwrap();
    let ttft = output.timing().time_to_first_token().unwrap();
    assert_eq!(delivered_timing.unwrap(), *output.timing());
    assert!(wall.elapsed().saturating_sub(ttft) >= Duration::from_millis(100));
}

#[test]
fn cancellation_before_prefill_and_during_verification_never_commits_drafts() {
    for before in [true, false] {
        let (mut model, chat, settings) = setup();
        let output = model
            .drafting_session(SpeculativeDraft::Embedded, None)
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![0]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
                options(),
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    if !before {
                        session.step()?;
                        session.step()?;
                        session.step()?;
                        assert_eq!(session.status(), Status::TargetVerificationInFlight);
                    }
                    session.cancel()?;
                    assert_eq!(session.status(), Status::Cancelled);
                    assert!(session.step()?.is_none());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(output.token_ids(), if before { vec![] } else { vec![7] });
        assert_eq!(output.timing().time_to_first_token().is_none(), before);
        assert_eq!(output.finish_reason(), FinishReason::Cancelled);
    }
}

#[test]
fn trace_limit_failure_is_terminal_even_if_the_controller_ignores_it() {
    let (mut model, chat, settings) = setup();
    let error = model
        .drafting_session(SpeculativeDraft::Embedded, None)
        .with_controlled(
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::prepared_input(&chat, vec![0]),

                settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            Default::default(),
                        ),
                    ),
                    ..settings
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            GenerationControlOptions {
                trace_limits: oi_kit_inference::api::TraceLimits {
                    per_record_bytes: 1,
                    total_bytes: 1,
                },
                ..options()
            },
            |session| {
                let session = session.speculative().expect("speculative executor");
                assert!(session.step().is_err());
                assert!(matches!(
                    session.step(),
                    Err(SpeculativeControlError::Failed)
                ));
                Ok(())
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("failed"));
}

#[test]
fn snapshot_handles_are_run_scoped_and_failed_admission_does_not_advance() {
    let mut foreign = None;
    for pass in 0..2 {
        let (mut model, chat, settings) = setup();
        model
            .drafting_session(SpeculativeDraft::Embedded, None)
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Text,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![0]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
                GenerationControlOptions {
                    speculative_snapshots: Some(SnapshotLimits {
                        max_snapshots: 1,
                        max_branches: 0,
                        retained_bytes: 16 << 20,
                        cumulative_copy_bytes: 64 << 20,
                    }),
                    ..Default::default()
                },
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    session.step()?;
                    if pass == 0 {
                        foreign = Some(session.snapshot()?);
                        let before = session.snapshot_usage();
                        assert!(session.snapshot().is_err());
                        assert_eq!(session.snapshot_usage(), before);
                    } else {
                        assert!(matches!(
                            session.restore(foreign.as_ref().unwrap()),
                            Err(SpeculativeControlError::IncompatibleSnapshot)
                        ));
                    }
                    assert_eq!(session.token_ids(), [7]);
                    assert_eq!(session.epoch(), 0);
                    assert!(session.step()?.unwrap().drafted.is_some());
                    Ok(())
                },
            )
            .unwrap();
    }
}

#[test]
fn speculative_forks_isolate_choices_sampling_and_semantics_and_reject_foreign_handles() {
    let (mut model, chat, settings) = setup();
    let mut opts = options();
    opts.speculative_snapshots.as_mut().unwrap().max_branches = 1;
    let mut foreign = None;
    let events = std::cell::RefCell::new(Vec::new());
    for pass in 0..2 {
        model
            .drafting_session(SpeculativeDraft::Embedded, None)
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Text,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![0]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |event| events.borrow_mut().push(event),
                },
                opts.clone(),
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    session.step()?;
                    if pass == 1 {
                        assert!(matches!(
                            session.exchange(foreign.as_ref().unwrap()),
                            Err(SpeculativeControlError::IncompatibleBranch)
                        ));
                        return Ok(());
                    }
                    let root = session.snapshot()?;
                    let child = session.fork(&root)?;
                    foreign = Some(child.clone());
                    assert_eq!(session.run_id(), 0);
                    assert_eq!(session.snapshot_usage().branches, 1);
                    let before = session.snapshot_usage();
                    assert!(session.fork(&root).is_err());
                    assert_eq!(session.snapshot_usage(), before);
                    while session.step()?.is_some() {}
                    let original = session.token_ids().to_vec();
                    let facts = session.sampling_state().unwrap();
                    session.exchange(&child)?;
                    assert_ne!(session.run_id(), 0);
                    assert!(matches!(
                        session.restore(&root),
                        Err(SpeculativeControlError::IncompatibleSnapshot)
                    ));
                    assert_eq!(session.token_ids(), [7]);
                    let unchanged = session.sampling_state();
                    assert!(session
                        .override_sampling(oi_kit_inference::api::SamplingOverride {
                            temperature: Some(-1.0),
                            reseed: None
                        })
                        .is_err());
                    assert_eq!(session.sampling_state(), unchanged);
                    session.override_sampling(oi_kit_inference::api::SamplingOverride {
                        temperature: Some(0.7),
                        reseed: Some(42),
                    })?;
                    assert!(session.force_next_token(u32::MAX).is_err());
                    session.force_next_token(12)?;
                    assert!(session.force_next_token(11).is_err());
                    let forced = session.snapshot()?;
                    let baseline_usage = session.snapshot_usage();
                    let mut replay = Vec::new();
                    let mut semantic_replays = Vec::new();
                    for pass in 0..2 {
                        let first_event = events.borrow().len();
                        let mut committed = Vec::new();
                        let mut forced_count = 0;
                        while let Some(step) = session.step()? {
                            assert_eq!(step.run_id, session.run_id());
                            forced_count += usize::from(step.forced_token == Some(12));
                            committed.extend(step.committed_token_ids);
                            if step.status == Status::ReadyToSubmitVerification {
                                assert!(matches!(
                                    session.force_next_token(11),
                                    Err(SpeculativeControlError::NotQuiescent)
                                ));
                                assert!(matches!(
                                    session.exchange(&child),
                                    Err(SpeculativeControlError::NotQuiescent)
                                ));
                            }
                        }
                        assert_eq!(forced_count, 1);
                        assert_eq!(committed[0], 12);
                        replay.push(committed);
                        semantic_replays.push(events.borrow()[first_event..].to_vec());
                        if pass == 0 {
                            session.restore(&forced)?;
                        }
                    }
                    assert_eq!(replay[0], replay[1]);
                    assert_eq!(semantic_replays[0], semantic_replays[1]);
                    assert!(
                        session.snapshot_usage().cumulative_copy_bytes
                            > baseline_usage.cumulative_copy_bytes
                    );
                    session.exchange(&child)?;
                    assert_eq!(session.run_id(), 0);
                    assert_eq!(session.token_ids(), original);
                    assert_eq!(session.sampling_state(), Some(facts));
                    assert_eq!(session.branch_info(&child)?.token_ids[1], 12);
                    session.release_snapshot(&forced)?;
                    session.release_snapshot(&root)?;
                    session.release_branch(&child)?;
                    assert_eq!(session.snapshot_usage().branches, 0);
                    assert_eq!(session.snapshot_usage().retained_bytes, 0);
                    Ok(())
                },
            )
            .unwrap();
    }
}

#[test]
fn conversion_retention_queries_preserve_speculative_proposals_and_budgets() {
    for embedded in [true, false] {
        let (mut model, chat, settings) = setup();
        let target = model.parameter_conversion_retention().unwrap();
        let mut draft = MockDrafter {
            retention: Some(conversion_retention::budget(&Default::default())),
        };
        let expected = oi_kit_inference_core::residency::ExecutionConversionRetentionReport {
            target,
            external_drafter: (!embedded).then(|| oi_kit_inference_core::residency::ParameterConversionRetentionObserver::parameter_conversion_retention(&draft).unwrap()),
        };
        let mut observed_pending = false;
        let mut committed = Vec::new();
        let output = model
            .drafting_session(
                if embedded {
                    SpeculativeDraft::Embedded
                } else {
                    SpeculativeDraft::External(&mut draft)
                },
                None,
            )
            .with_controlled(
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![0]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
                options(),
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    loop {
                        let status = session.status();
                        let tokens = session.token_ids().to_vec();
                        let epoch = session.epoch();
                        let usage = session.snapshot_usage();
                        for _ in 0..3 {
                            assert_eq!(session.parameter_conversion_retention()?, expected);
                            assert_eq!(session.status(), status);
                            assert_eq!(session.token_ids(), tokens);
                            assert_eq!(session.epoch(), epoch);
                            assert_eq!(session.snapshot_usage(), usage);
                        }
                        if status == Status::ReadyToSubmitVerification {
                            observed_pending = true;
                            assert!(matches!(
                                session.snapshot(),
                                Err(SpeculativeControlError::NotQuiescent)
                            ));
                        }
                        let Some(step) = session.step()? else {
                            break;
                        };
                        committed.extend(step.committed_token_ids);
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert!(observed_pending);
        assert_eq!(committed, output.token_ids());
    }
}

#[test]
fn controlled_speculative_trim_preserves_canonical_state_and_rejects_transactions() {
    use oi_kit_inference_core::residency::ParameterConversionTrimError;
    for external in [false, true] {
        let (_, chat, settings) = setup();
        let runtime = ModelRuntime::install::<MockSession>(
            MockBackend,
            fixture_prepared_model(Default::default()),
        )
        .unwrap();
        conversion_retention::retain_fixture(&runtime);
        let mut model = unicode_model_with_runtime(None, 64, QWEN_TEMPLATE, runtime);
        let mut drafter = MockDrafter {
            retention: Some(conversion_retention::budget(&Default::default())),
        };
        let make_request = |drafting| {
            (
                drafting,
                GenerationRequest {
                    output_mode: oi_kit_inference::api::OutputMode::Semantic,
                    control_handle: None,
                    input: PreparedChatInput::prepared_input(&chat, vec![0]),

                    settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                        decoding_mode: Some(
                            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                Default::default(),
                            ),
                        ),
                        ..settings
                    },
                    caller_stop_sequences: &[],
                    cancellation: Default::default(),
                    on_event: |_| {},
                },
            )
        };
        let mut baseline_drafter = MockDrafter::default();
        let baseline = {
            let (drafting, mut request) = make_request(if external {
                SpeculativeDraft::External(&mut baseline_drafter)
            } else {
                SpeculativeDraft::Embedded
            });
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model.drafting_session(drafting, None).generate(request)
        }
        .unwrap();
        let mut rejected = false;
        let mut trimmed = false;
        let output = {
            let (drafting, mut request) = make_request(if external {
                SpeculativeDraft::External(&mut drafter)
            } else {
                SpeculativeDraft::Embedded
            });
            request.output_mode = oi_kit_inference::api::OutputMode::Semantic;
            model
                .drafting_session(drafting, None)
                .with_controlled(request, options(), |session| {
                    let session = session.speculative().expect("speculative executor");
                    assert!(matches!(
                        session.trim_parameter_conversions(),
                        Err(ParameterConversionTrimError::NotQuiescent)
                    ));
                    let mut sequence = 0;
                    while let Some(step) = session.step()? {
                        assert_eq!(step.sequence, sequence);
                        sequence += 1;
                        assert_eq!(step.epoch, 0);
                        let tokens = session.token_ids().to_vec();
                        let snapshots = session.snapshot_usage();
                        let timing = session.timing();
                        if session.can_snapshot() {
                            let snapshot = session.snapshot()?;
                            let saved_usage = session.snapshot_usage();
                            let first = session.trim_parameter_conversions().unwrap();
                            let second = session.trim_parameter_conversions().unwrap();
                            assert_eq!(
                                first.target[0].released_payload_bytes,
                                if trimmed { 0 } else { 16 }
                            );
                            assert_eq!(second.target[0].released_payload_bytes, 0);
                            assert_eq!(first.target[0].remaining.retained_payload_bytes, 0);
                            assert_eq!(second.target[0].remaining, first.target[0].remaining);
                            assert_eq!(first.external_drafter.is_some(), external);
                            assert_eq!(session.snapshot_usage(), saved_usage);
                            assert_eq!(session.token_ids(), tokens);
                            assert_eq!(session.timing(), timing);
                            session.release_snapshot(&snapshot)?;
                            trimmed = true;
                        } else if matches!(
                            step.status,
                            Status::ReadyToSubmitVerification | Status::TargetVerificationInFlight
                        ) {
                            assert!(matches!(
                                session.trim_parameter_conversions(),
                                Err(ParameterConversionTrimError::NotQuiescent)
                            ));
                            assert_eq!(session.snapshot_usage(), snapshots);
                            assert_eq!(session.token_ids(), tokens);
                            rejected = true;
                        }
                    }
                    Ok(())
                })
        }
        .unwrap();
        assert_eq!(output.token_ids(), baseline.token_ids());
        assert!(trimmed);
        assert!(rejected);
    }
}
