#[path = "forecast/conditioned.rs"]
mod conditioned;
#[path = "forecast/embedded.rs"]
mod embedded;
#[path = "forecast/retention.rs"]
mod retention;
use super::*;
use oi_kit_inference::api::{
    ForecastExecutionContract, GenerationForecastOptions, LogitsWorkspace, MemoryBytes, MemoryFit,
};
use oi_kit_inference_core::{generation::SpeculativeSchedulerOptions, AvailableMemory};
use oi_kit_inference_runtime::memory_estimation::WorkspaceGeometry;
use oi_kit_inference_runtime::memory_forecast::GenerationForecastError;
use oi_kit_inference_runtime::memory_forecast::{
    GenerationForecastSession, LoadedMemoryGeometry, LoadedMemoryProfile,
};

impl GenerationForecastSession<MockBackend> for MockSession {
    fn refinement_memory_plan(
        runtime: &ModelRuntime<MockBackend, Self>,
        policy: Option<oi_kit_inference_core::refinement::RefinementPolicy>,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::RefinementMemoryPlan>,
        GenerationForecastError,
    > {
        Ok(runtime.session().switchable.then(|| {
            oi_kit_inference_runtime::memory_forecast::RefinementMemoryPlan {
                canvas_positions: std::num::NonZeroU32::new(3).unwrap(),
                vocabulary_size: std::num::NonZeroU32::new(32).unwrap(),
                stability_history: policy.unwrap_or_default().stability_history_length(),
                bytes_per_vocabulary_entry: MemoryBytes::estimated(
                    0,
                    64,
                    "fixture refinement storage",
                ),
            }
        }))
    }
    fn shared_backbone_memory_profile(
        runtime: &ModelRuntime<MockBackend, Self>,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile>,
        GenerationForecastError,
    > {
        if !runtime.session().switchable {
            return Ok(None);
        }
        Ok(Some(
            oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile {
                conditioned: None,
                refinement: Self::refinement_memory_plan(runtime, None)?,
                shared_backbone: Some(
                    oi_kit_inference_runtime::memory_forecast::SharedBackboneMemoryPlan {
                        canvas_positions: 3,
                        adapter: None,
                    },
                ),
                embedded: None,
                parameter_conversions: None,
                draft: None,
                auxiliary_bytes_per_position: MemoryBytes::exact(0),
                sampling_bytes_per_vocabulary_entry: MemoryBytes::estimated(
                    0,
                    128,
                    "fixture sampling scratch",
                ),
                proposal_capacity: 2,
                shared_allocator: true,
            },
        ))
    }

    #[cfg(feature = "tensor-capture")]
    fn capture_memory_projection(
        _: &ModelRuntime<MockBackend, Self>,
        capture: &oi_kit_inference_core::capture::AdmittedCapturePlan,
        intervention: Option<&oi_kit_inference_core::intervention::AdmittedInterventionPlan>,
        first_prediction: u64,
    ) -> Result<
        Option<oi_kit_inference_runtime::capture::CaptureUsageProjection>,
        GenerationForecastError,
    > {
        if intervention.is_some_and(|p| !p.plan().operations.is_empty()) {
            return Ok(None);
        }
        oi_kit_inference_runtime::capture::project_capture_usage(
            capture,
            first_prediction,
            |shape, _, _| observed_mock::cost(shape).map(Some),
        )
        .map_err(|e| CapabilityError::Observation(e.to_string()).into())
    }

    fn loaded_memory_profile(
        runtime: &ModelRuntime<MockBackend, Self>,
    ) -> Result<LoadedMemoryProfile, GenerationForecastError> {
        Ok(if runtime.session().retention_forecast {
            retention::profile(runtime)
        } else {
            fixture_profile()
        })
    }

    fn forecast_execution_contract(
        _: &ModelRuntime<MockBackend, Self>,
        prompt: Option<&Vec<u32>>,
        instrumented: bool,
    ) -> ForecastExecutionContract {
        ForecastExecutionContract {
            input_retention:
                oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::TokenIds,
            full_pass_reason: if instrumented {
                Some("capture full pass".into())
            } else if prompt.is_some() {
                Some("structured prompt full pass".into())
            } else {
                None
            },
            logits: if instrumented {
                LogitsWorkspace::EveryPosition
            } else {
                LogitsWorkspace::FinalPosition
            },
        }
    }
}

impl oi_kit_inference_runtime::memory_forecast::SpeculativeForecastSession<MockBackend, MockDrafter>
    for MockSession
{
    fn speculative_memory_profile(
        runtime: &ModelRuntime<MockBackend, Self>,
        drafting: &oi_kit_inference_core::SpeculativeDraft<'_, MockDrafter>,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile>,
        GenerationForecastError,
    > {
        if matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target) {
            return Ok(Some(
                oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile {
                    conditioned: None,
                    refinement: Self::refinement_memory_plan(runtime, None)?,
                    shared_backbone: None,
                    embedded: None,
                    parameter_conversions: None,
                    draft: None,
                    auxiliary_bytes_per_position: MemoryBytes::exact(0),
                    sampling_bytes_per_vocabulary_entry: MemoryBytes::estimated(
                        0,
                        128,
                        "fixture target sampling",
                    ),
                    proposal_capacity: 0,
                    shared_allocator: true,
                },
            ));
        }
        if matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Embedded) {
            return <MockSession as oi_kit_inference_runtime::memory_forecast::SpeculativeForecastSession<
                MockBackend,
                embedded::EmbeddedFixture,
            >>::speculative_memory_profile(
                runtime, &oi_kit_inference_core::SpeculativeDraft::Embedded
            );
        }
        Ok(Some(
            oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile {
                conditioned: None,
                refinement: None,
                shared_backbone: None,
                embedded: None,
                parameter_conversions: None,
                draft: Some(Self::loaded_memory_profile(runtime)?),
                auxiliary_bytes_per_position: MemoryBytes::exact(0),
                sampling_bytes_per_vocabulary_entry: MemoryBytes::estimated(
                    0,
                    128,
                    "fixture sampling",
                ),
                proposal_capacity: 4,
                shared_allocator: true,
            },
        ))
    }
}

#[test]
fn speculative_forecast_borrows_the_prepared_request_and_preserves_facts_on_recompute() {
    let (mut model, chat, settings) = setup();
    let mut drafter = MockDrafter::default();
    let mut request = (
        oi_kit_inference_core::SpeculativeDraft::External(&mut drafter),
        GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::token_ids(&chat, vec![1; 17]),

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
            on_event: |_: SemanticEvent| panic!("forecast must not invoke callbacks"),
        },
    );
    let forecast = model
        .drafting_session(request.0.reborrow(), None)
        .forecast_generation(&request.1, &Default::default())
        .unwrap();
    assert_eq!(forecast.estimate.fit, MemoryFit::LikelyFit);
    assert_eq!(forecast.execution.logits, LogitsWorkspace::EveryPosition);
    assert_eq!(forecast.request.prefill_chunk_tokens, 17);
    assert_eq!(
        forecast
            .speculative
            .as_ref()
            .unwrap()
            .draft
            .as_ref()
            .unwrap()
            .domains[0]
            .already_resident_bytes,
        4096
    );
    let raw = model
        .forecast_speculative_token_ids(
            &[1; 17],
            request.1.settings,
            &request.0,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(forecast.estimate, raw.estimate);
    assert_eq!(forecast.speculative, raw.speculative);
    assert_eq!(
        forecast.with_prefill_chunk(1).unwrap().estimate,
        forecast.estimate
    );
    let shorter = forecast.with_max_output_tokens(2).unwrap();
    assert_eq!(shorter.request.max_output_tokens, Some(2));
    assert_eq!(
        shorter
            .speculative
            .as_ref()
            .unwrap()
            .draft
            .as_ref()
            .unwrap()
            .max_output_tokens,
        Some(2)
    );
    assert!(
        shorter.estimate.domains[0].generation_peak.upper_bytes
            <= forecast.estimate.domains[0].generation_peak.upper_bytes
    );
    assert_eq!(
        shorter.estimate.domains[0].phases[0].parameters.lower_bytes,
        8192
    );
    let json = serde_json::to_value(&forecast).unwrap();
    assert_eq!(
        json["estimate"]["domains"][0]["phases"][2]["phase"],
        "speculative_verification"
    );
    let decoded: oi_kit_inference::api::GenerationForecast = serde_json::from_value(json).unwrap();
    assert_eq!(
        decoded.with_max_output_tokens(2).unwrap().estimate,
        shorter.estimate
    );
}

struct UnsupportedForecastFixture;
impl
    oi_kit_inference_runtime::memory_forecast::SpeculativeForecastSession<
        MockBackend,
        UnsupportedForecastFixture,
    > for MockSession
{
}

#[test]
fn unsupported_speculative_mechanisms_stay_unknown_and_capacity_is_enforced() {
    let (model, _, settings) = setup();
    let embedded = oi_kit_inference_core::SpeculativeDraft::<UnsupportedForecastFixture>::Embedded;
    let forecast = model
        .forecast_speculative_token_ids(
            &[1; 17],
            {
                let settings: oi_kit_inference::api::PreparedChatGenerationSettings = settings;
                oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: settings.decoding_mode.or(Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                            Default::default(),
                        ),
                    )),
                    ..settings
                }
            },
            &embedded,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(forecast.estimate.fit, MemoryFit::InsufficientInformation);
    assert!(forecast.speculative.is_none());
    assert_eq!(
        forecast.with_max_output_tokens(2).unwrap().estimate.fit,
        MemoryFit::InsufficientInformation
    );
    let mut drafter = MockDrafter::default();
    let external = oi_kit_inference_core::SpeculativeDraft::External(&mut drafter);
    let options = oi_kit_inference_core::decoding::SpeculationOptionsRequest {
        max_draft_tokens: NonZeroUsize::new(5).unwrap(),
        ..Default::default()
    }
    .try_into()
    .expect("validated speculation options");
    assert!(model
        .forecast_speculative_token_ids(
            &[1; 17],
            {
                let settings: oi_kit_inference::api::PreparedChatGenerationSettings = settings;
                oi_kit_inference::api::PreparedChatGenerationSettings {
                    decoding_mode: settings.decoding_mode.or(Some(
                        oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(options),
                    )),
                    ..settings
                }
            },
            &external,
            &Default::default(),
        )
        .is_err());
}

#[test]
fn forecasting_preserves_controlled_and_uninterrupted_speculative_parity() {
    for reject in [false, true] {
        for lookahead in [false, true] {
            let mut outcomes = Vec::new();
            let mut forecasts = Vec::new();
            for controlled in [false, true] {
                let (mut model, chat, mut settings) = setup();
                settings.overrides.max_new_tokens = Some(6);
                let mut drafter = MockDrafter::default();
                let mut request = (
                    oi_kit_inference_core::SpeculativeDraft::External(&mut drafter),
                    GenerationRequest {
                        output_mode: oi_kit_inference::api::OutputMode::Semantic,
                        control_handle: None,
                        input: PreparedChatInput::token_ids(
                            &chat,
                            if reject {
                                vec![CONTROL_REJECTION_PROMPT_TOKEN]
                            } else {
                                vec![3, 4]
                            },
                        ),

                        settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                            decoding_mode: Some(
                                oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                    oi_kit_inference_core::decoding::SpeculationOptionsRequest {
                                        scheduler: SpeculativeSchedulerOptions::default()
                                            .with_lookahead(lookahead),
                                        ..Default::default()
                                    }
                                    .try_into()
                                    .expect("validated speculation options"),
                                ),
                            ),
                            ..settings
                        },
                        caller_stop_sequences: &[],
                        cancellation: Default::default(),
                        on_event: |_: SemanticEvent| {},
                    },
                );
                let forecast = model
                    .drafting_session(request.0.reborrow(), None)
                    .forecast_generation(&request.1, &Default::default())
                    .unwrap();
                assert_eq!(forecast.estimate.fit, MemoryFit::LikelyFit);
                forecasts.push(forecast.estimate);
                // Execute the very request just borrowed by forecasting.
                let output = if controlled {
                    {
                        let (drafting, mut request) = request;
                        request.output_mode = oi_kit_inference::api::OutputMode::Text;
                        model.drafting_session(drafting, None).with_controlled(
                            request,
                            Default::default(),
                            |session| {
                                let session = session.speculative().expect("speculative executor");
                                while session.step()?.is_some() {}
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
                outcomes.push(output.token_ids().to_vec());
            }
            assert_eq!(outcomes[0], outcomes[1]);
            assert_eq!(forecasts[0], forecasts[1]);
        }
    }
}

fn setup() -> (
    LoadedModel<MockBackend, MockSession>,
    PreparedChat,
    PreparedChatGenerationSettings,
) {
    let mut model = unicode_model(None);
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user", "content":"hello"})],
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(4),
            ..Default::default()
        },
        prefill: oi_kit_inference_core::PrefillChunkPolicy::Bounded(NonZeroUsize::new(3).unwrap()),
        ..Default::default()
    };
    (model, chat, settings)
}

#[test]
fn prepared_forecast_derives_contract_and_residency_without_execution() {
    let (mut model, chat, settings) = setup();
    let request = GenerationRequest {
        output_mode: oi_kit_inference::api::OutputMode::Semantic,
        control_handle: None,
        input: PreparedChatInput::token_ids(&chat, vec![1; 17]),
        settings,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        on_event: |_: SemanticEvent| panic!("forecast must not execute callbacks"),
    };
    let forecast = model
        .session()
        .forecast_generation(&request, &Default::default())
        .unwrap();
    assert_eq!(forecast.request.input.model_positions, 17);
    assert_eq!(forecast.request.max_output_tokens, Some(4));
    assert_eq!(forecast.request.prefill_chunk_tokens, 3);
    assert_eq!(forecast.execution.logits, LogitsWorkspace::FinalPosition);
    let domain = &forecast.request.domains[0];
    assert_eq!(domain.already_resident_bytes, 4096);
    assert_eq!(domain.loading_peak, MemoryBytes::exact(0));
    assert_eq!(
        domain.executions[0].workspace_overlap.upper_live_copies,
        Some(3)
    );
    assert_eq!(forecast.estimate.fit, MemoryFit::LikelyFit);
    let json = serde_json::to_value(&forecast).unwrap();
    assert_eq!(json["execution"]["logits"], "final_position");
    assert_eq!(json["estimate"]["fit"], "likely_fit");
    assert_eq!(json["estimate"]["domains"][0]["domain"]["kind"], "unified");
    let decoded: oi_kit_inference::api::GenerationForecast = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.request, forecast.request);
    assert_eq!(decoded.estimate, forecast.estimate);
    assert_eq!(decoded.execution, forecast.execution);
    assert!(forecast.with_prefill_chunk(0).is_err());
    assert!(
        forecast.with_prefill_chunk(1).unwrap().estimate.domains[0]
            .generation_peak
            .upper_bytes
            .unwrap()
            < forecast.estimate.domains[0]
                .generation_peak
                .upper_bytes
                .unwrap()
    );
    let again = model
        .session()
        .forecast_generation(&request, &Default::default())
        .unwrap();
    assert_eq!(forecast.request, again.request);
}

#[test]
fn budgets_and_specialized_requests_do_not_hide_uncertainty() {
    let (model, _, mut settings) = setup();
    let mut options = GenerationForecastOptions::default();
    options.budget.application_limit_bytes = Some(1);
    let forecast = model
        .forecast_token_ids(&[1; 17], settings, &options)
        .unwrap();
    assert_eq!(forecast.estimate.fit, MemoryFit::LikelyShortfall);
    options.budget.application_limit_bytes = None;
    settings.prefill = oi_kit_inference_core::PrefillChunkPolicy::Unchunked;
    let mut forecast = model
        .forecast_token_ids(&[1; 17], settings, &options)
        .unwrap();
    assert_eq!(forecast.execution.logits, LogitsWorkspace::FinalPosition);
    assert_eq!(forecast.request.prefill_chunk_tokens, 17);
    assert_eq!(
        forecast
            .with_prefill_chunk(1)
            .unwrap()
            .request
            .prefill_chunk_tokens,
        1
    );
    oi_kit_inference::api::mark_speculative_forecast(&mut forecast).unwrap();
    assert_eq!(forecast.execution.logits, LogitsWorkspace::EveryPosition);
    assert_eq!(forecast.estimate.fit, MemoryFit::InsufficientInformation);
    assert!(forecast.request.domains[0].staging.upper_bytes.is_none());
}

#[test]
fn loaded_forecast_keeps_host_and_accelerator_headroom_separate() {
    let mut profile = fixture_profile();
    let pinned = 8192;
    profile.parameters.backend_pinned_host_bytes = Observed::exact(pinned, "mock transfer pool");
    profile.geometry.fully_resident = false;
    profile.geometry.generation_staging =
        Some(MemoryBytes::estimated(0, 4096, "execution pool staging"));
    profile.parameters.physical_semantics = PhysicalMemorySemantics::SeparateTiers;
    profile.available.physical_semantics = PhysicalMemorySemantics::SeparateTiers;
    profile.available.device = Some(oi_kit_inference_core::capability::DeviceMemoryCapacity {
        total_bytes: Observed::exact(1 << 29, "accelerator capacity"),
        available_bytes: Observed::exact(0, "accelerator is full"),
    });
    let (request, _) = oi_kit_inference_runtime::memory_forecast::loaded_generation_request(
        profile,
        InputTokenCount::text(17),
        4,
        oi_kit_inference_core::PrefillChunkPolicy::Unchunked,
        ForecastExecutionContract {
            input_retention:
                oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::TokenIds,
            full_pass_reason: None,
            logits: LogitsWorkspace::FinalPosition,
        },
        &GenerationForecastOptions {
            host_budget: oi_kit_inference_runtime::memory_estimation::MemoryBudget {
                application_limit_bytes: Some(pinned),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let [host, accelerator] = request.domains.as_slice() else {
        panic!("expected separate host and accelerator budgets");
    };
    let estimate =
        oi_kit_inference_runtime::memory_estimation::estimate_generation_memory(&request).unwrap();
    let host_peak = &estimate.domains[0];
    assert_eq!(host_peak.generation_fit, MemoryFit::LikelyShortfall);
    assert_eq!(
        host_peak.generation_peak.lower_bytes - host_peak.additional_generation_peak.lower_bytes,
        pinned
    );
    assert_eq!(host_peak.phases[0].backend_overhead.lower_bytes, pinned);
    assert_eq!(
        estimate.domains[1].phases[0].backend_overhead.lower_bytes,
        0
    );
    assert_eq!(host.staging.upper_bytes, None);
    assert_eq!(accelerator.staging.upper_bytes, Some(4096));
    assert_eq!(host.budget.available_bytes, Some(1 << 29));
    assert_eq!(accelerator.budget.available_bytes, Some(0));
}

#[cfg(feature = "tensor-capture")]
#[test]
fn controlled_preparation_forecast_matches_ordinary_and_capture_uses_every_row() {
    use oi_kit_inference::api::TraceLimits;
    let (model, chat, settings) = setup();
    let limits = TraceLimits {
        per_record_bytes: 65536,
        total_bytes: 1024 * 1024,
    };
    let prepared = model.prepare_controlled_chat(&chat, settings).unwrap();
    let forecast = model
        .forecast_observed_generation(&prepared, &Default::default())
        .unwrap();
    let ordinary = model
        .forecast_token_ids(prepared.prompt_token_ids(), settings, &Default::default())
        .unwrap();
    assert_eq!(forecast.request, ordinary.request);
    assert_eq!(forecast.execution, ordinary.execution);
    let captured = model
        .prepare_observed_chat(&chat, settings, observed_mock::plan(), limits)
        .unwrap();
    let capture_forecast = model
        .forecast_observed_generation(&captured, &Default::default())
        .unwrap();
    assert_eq!(
        capture_forecast.execution.logits,
        LogitsWorkspace::EveryPosition
    );
    assert!(capture_forecast.execution.full_pass_reason.is_some());
    assert_eq!(
        capture_forecast.request.prefill_chunk_tokens,
        capture_forecast.request.input.model_positions
    );
    assert_eq!(
        capture_forecast
            .with_prefill_chunk(1)
            .unwrap()
            .request
            .prefill_chunk_tokens,
        capture_forecast.request.prefill_chunk_tokens
    );
    assert_eq!(capture_forecast.estimate.fit, MemoryFit::LikelyFit);
    assert_eq!(
        capture_forecast.request.domains[0]
            .retained_input
            .lower_bytes,
        ordinary.request.domains[0].retained_input.lower_bytes
    );
    let (other, _, _) = setup();
    assert!(other
        .forecast_observed_generation(&prepared, &Default::default())
        .is_err());
}

#[cfg(feature = "tensor-capture")]
#[test]
fn captures_use_geometry_and_interventions_keep_limits_without_consuming_them() {
    use oi_kit_inference::api::TraceLimits;
    use oi_kit_inference_core::capture::CaptureTransform;
    let (model, chat, settings) = setup();
    let limits = TraceLimits {
        per_record_bytes: 65536,
        total_bytes: 1024 * 1024,
    };
    let mut plan = observed_mock::plan();
    plan.selections[0].transform = CaptureTransform::TopCandidates { count: 1 };
    plan.limits.per_step.retained_bytes = 500_000;
    let captured = model
        .prepare_observed_chat(&chat, settings, plan.clone(), limits)
        .unwrap();
    let forecast = model
        .forecast_observed_generation(&captured, &Default::default())
        .unwrap();
    assert_eq!(forecast.estimate.fit, MemoryFit::LikelyFit);
    assert_eq!(forecast.execution.logits, LogitsWorkspace::EveryPosition);
    let peak = forecast.estimate.domains[0]
        .generation_peak
        .upper_bytes
        .unwrap();
    // Raising already sufficient quotas cannot inflate a geometry projection.
    plan.limits.cumulative.retained_bytes += 1234;
    plan.limits.cumulative.host_bytes += 5678;
    let larger = model
        .prepare_observed_chat(&chat, settings, plan.clone(), limits)
        .unwrap();
    let larger = model
        .forecast_observed_generation(&larger, &Default::default())
        .unwrap();
    assert_eq!(
        larger.estimate.domains[0]
            .generation_peak
            .upper_bytes
            .unwrap(),
        peak
    );
    let short = forecast.with_max_output_tokens(1).unwrap();
    assert!(
        short.request.domains[0].retained_input.upper_bytes
            < forecast.request.domains[0].retained_input.upper_bytes
    );
    let restored = short
        .with_max_output_tokens(forecast.request.max_output_tokens.unwrap())
        .unwrap();
    assert_eq!(restored.request, forecast.request);
    let wire = serde_json::to_string(&forecast).unwrap();
    let decoded: oi_kit_inference::api::GenerationForecast = serde_json::from_str(&wire).unwrap();
    assert_eq!(
        decoded.with_max_output_tokens(1).unwrap().request,
        short.request
    );
    assert!(forecast
        .with_max_output_tokens(100)
        .unwrap()
        .request
        .domains[0]
        .retained_input
        .detail
        .contains("admitted-limit fallback"));
    let intervened = model
        .prepare_intervened_chat(
            &chat,
            settings,
            plan,
            observed_mock::intervention_plan(1.0),
            limits,
        )
        .unwrap();
    let intervened = model
        .forecast_observed_generation(&intervened, &Default::default())
        .unwrap();
    assert_eq!(intervened.estimate.fit, MemoryFit::LikelyFit);
    assert!(
        intervened.estimate.domains[0]
            .generation_peak
            .upper_bytes
            .unwrap()
            > larger.estimate.domains[0]
                .generation_peak
                .upper_bytes
                .unwrap()
    );
    let repeated = model
        .forecast_observed_generation(&captured, &Default::default())
        .unwrap();
    assert_eq!(repeated.request, forecast.request);
    assert_eq!(repeated.estimate, forecast.estimate);
    let options = GenerationForecastOptions {
        backend_overhead: Some(MemoryBytes::unknown("unprojected backend")),
        ..Default::default()
    };
    let unknown = model
        .forecast_observed_generation(&captured, &options)
        .unwrap();
    assert_eq!(unknown.estimate.fit, MemoryFit::InsufficientInformation);
    assert!(unknown.estimate.domains[0]
        .generation_peak
        .upper_bytes
        .is_none());
}

#[test]
fn prepared_backend_contract_and_calibration_overrides_are_retained() {
    let (mut model, chat, settings) = setup();
    let request = GenerationRequest {
        output_mode: oi_kit_inference::api::OutputMode::Semantic,
        control_handle: None,
        input: PreparedChatInput::prepared_input(&chat, vec![1; 17]),
        settings,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        on_event: |_: SemanticEvent| {},
    };
    let mut options = GenerationForecastOptions {
        backend_overhead: Some(MemoryBytes::exact(7)),
        ..Default::default()
    };
    options.calibration.workspace_overlap =
        Some(oi_kit_inference::api::WorkspaceOverlap::single_layer());
    let forecast = model
        .session()
        .forecast_generation(&request, &options)
        .unwrap();
    assert_eq!(forecast.request.prefill_chunk_tokens, 17);
    assert_eq!(
        forecast.execution.full_pass_reason.as_deref(),
        Some("structured prompt full pass")
    );
    assert_eq!(
        forecast.request.domains[0].backend_overhead,
        MemoryBytes::exact(7)
    );
    assert_eq!(
        forecast.request.domains[0].executions[0]
            .workspace_overlap
            .upper_live_copies,
        Some(1)
    );
}

impl oi_kit_inference::api::ContinuationForecastSession<MockBackend> for MockSession {
    fn continuation_memory_profile(
        runtime: &ModelRuntime<MockBackend, Self>,
        additional_input_tokens: u64,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::ContinuationMemoryProfile>,
        GenerationForecastError,
    > {
        runtime
            .session()
            .authority
            .require_idle()
            .map_err(oi_kit_inference_core::BackendFailure::from_error)?;
        let position = runtime.session().cache_positions;
        Ok(Some(
            oi_kit_inference_runtime::memory_forecast::ContinuationMemoryProfile {
                loaded: Self::loaded_memory_profile(runtime)?,
                plan: oi_kit_inference::api::ContinuationMemoryPlan {
                    current_positions: position,
                    additional_input_tokens,
                    query_tokens: 1,
                    current_state: MemoryBytes::estimated(
                        0,
                        4096 + 32 * position,
                        "fixture backing",
                    ),
                    peak_state: MemoryBytes::estimated(
                        0,
                        4096 + 32 * (position + additional_input_tokens),
                        "fixture capacity envelope",
                    ),
                },
            },
        ))
    }
}

#[test]
fn ordinary_continuation_observes_pending_decode_once_without_advancing_or_extending_limit() {
    let (mut model, _, _) = setup();
    let config = oi_kit_inference_core::TextGenerationConfig::new(
        model
            .resolve_generation_config(GenerationConfigOverrides {
                max_new_tokens: Some(4),
                ..Default::default()
            })
            .unwrap(),
    );
    let mut run = model.generate_tokens(vec![1; 17], config).unwrap();
    assert!(run
        .forecast_remaining_generation(3, &Default::default())
        .is_err());
    assert_eq!(run.next().unwrap().unwrap().token_id().unwrap(), 17);
    // A published token has exact completion. Forecasting observes that settled
    // boundary without submitting the pending token or extending the limit.
    assert_eq!(
        run.forecast_remaining_generation(3, &Default::default())
            .unwrap()
            .continuation
            .current_positions,
        17
    );
    run.synchronize().unwrap();
    let forecast = run
        .forecast_remaining_generation(100, &Default::default())
        .unwrap();
    assert_eq!(forecast.continuation.current_positions, 17);
    assert_eq!(forecast.estimate.requested_positions, 117);
    assert_eq!(forecast.estimate.fit, MemoryFit::LikelyFit);
    assert_eq!(forecast.estimate.domains[0].phases.len(), 2);
    assert_eq!(forecast.estimate.domains[0].phases[1].query_positions, 1);
    assert_eq!(forecast.request.domains[0].already_resident_bytes, 4096);
    assert_eq!(
        forecast.estimate.domains[0]
            .additional_generation_peak
            .upper_bytes,
        forecast.estimate.domains[0]
            .overall_peak
            .upper_bytes
            .map(|n| n - 4096)
    );
    let zero = run
        .forecast_remaining_generation(0, &Default::default())
        .unwrap();
    assert_eq!(zero.estimate.requested_positions, 17);
    assert_eq!(zero.continuation.current_state.lower_bytes, 17 * 32);
    assert_eq!(zero.continuation.peak_state.lower_bytes, 17 * 32);
    assert_eq!(
        zero.estimate.domains[0].phases[0].persistent_state,
        zero.continuation.current_state
    );
    assert_eq!(zero.estimate.domains[0].phases.len(), 1);
    assert_eq!(
        zero.estimate.domains[0].phases[0].workspace.upper_bytes,
        Some(0)
    );
    let remaining: Vec<_> = run
        .by_ref()
        .take(3)
        .map(|t| t.unwrap().token_id().unwrap())
        .collect();
    assert_eq!(remaining, [18, 19, 20]);
    assert!(run
        .forecast_remaining_generation(1, &Default::default())
        .is_err());
}

#[test]
fn continuation_estimator_keeps_unknown_growth_and_checks_overflow() {
    use oi_kit_inference::api::{estimate_continuation_memory, ContinuationMemoryPlan};
    let (model, _, settings) = setup();
    let mut request = model
        .forecast_token_ids(&[1; 17], settings, &Default::default())
        .unwrap()
        .request;
    request.max_output_tokens = Some(3);
    let mut plan = ContinuationMemoryPlan {
        current_positions: 17,
        additional_input_tokens: 3,
        query_tokens: 1,
        current_state: MemoryBytes::estimated(0, 65536, "retained backing after a longer prefix"),
        peak_state: MemoryBytes::unknown("unsupported native growth"),
    };
    let unknown = estimate_continuation_memory(&request, &plan).unwrap();
    assert_eq!(unknown.fit, MemoryFit::InsufficientInformation);
    assert_eq!(
        unknown.domains[0].phases[0].persistent_state.upper_bytes,
        Some(65536)
    );
    assert!(unknown.domains[0].generation_peak.upper_bytes.is_none());
    plan.peak_state = MemoryBytes::estimated(0, 131072, "interior cache/capacity envelope");
    let bounded = estimate_continuation_memory(&request, &plan).unwrap();
    assert_eq!(bounded.fit, MemoryFit::LikelyFit);
    assert_eq!(
        bounded.domains[0].phases[1].persistent_state.upper_bytes,
        Some(131072)
    );
    assert!(bounded.domains[0].phases[1].workspace.upper_bytes.unwrap() >= 131072);
    request.domains[0].budget.application_limit_bytes = Some(4096);
    assert_eq!(
        estimate_continuation_memory(&request, &plan).unwrap().fit,
        MemoryFit::LikelyShortfall
    );
    plan.current_positions = u64::MAX;
    request.input = oi_kit_inference_core::InputTokenCount::text(u64::MAX);
    assert!(matches!(
        estimate_continuation_memory(&request, &plan),
        Err(oi_kit_inference_core::CapabilityError::ArithmeticOverflow { .. })
    ));
}

#[test]
fn continuation_native_envelope_bounds_interior_remainder_state() {
    use oi_kit_inference::api::{estimate_continuation_memory, ContinuationMemoryPlan};
    use oi_kit_inference_core::cache::{
        LayerCachePolicy, MutableStateResidency, StateTensorDimension, StateTensorDtype,
        StateTensorPolicy, StateTensorRole,
    };
    let (model, _, settings) = setup();
    let mut request = model
        .forecast_token_ids(&[1; 17], settings, &Default::default())
        .unwrap()
        .request;
    request.max_output_tokens = Some(7); // Endpoint is divisible by eight: remainder payload is zero.
    let remainder = StateTensorPolicy::new(
        StateTensorRole::Recurrent,
        vec![
            StateTensorDimension::Batch,
            StateTensorDimension::PrefixTokensRem(std::num::NonZeroU32::new(8).unwrap()),
        ],
        StateTensorDtype::Float32,
        MutableStateResidency::LayerScopedOffloadable,
    )
    .unwrap();
    request.domains[0].executions[0].state_layout = StateMemoryLayout::new(
        oi_kit_inference_core::LayerSchedule::new(
            1,
            vec![LayerCachePolicy::fixed_only(vec![remainder]).unwrap()],
        )
        .unwrap(),
        vec![0],
        32,
        8,
        EstimationCompleteness::Complete,
    )
    .unwrap();
    let plan = ContinuationMemoryPlan {
        current_positions: 17,
        additional_input_tokens: 7,
        query_tokens: 1,
        current_state: MemoryBytes::estimated(0, 64, "allocated capacity"),
        peak_state: MemoryBytes::estimated(0, 128, "interior peak including retained capacity"),
    };
    let result = estimate_continuation_memory(&request, &plan).unwrap();
    assert_eq!(result.fit, MemoryFit::LikelyFit);
    assert_eq!(
        result.domains[0].phases[1].persistent_state.upper_bytes,
        Some(128)
    );
    assert_eq!(result.domains[0].phases[0].persistent_state.lower_bytes, 4);
    // Endpoint remainder is zero, but the horizon includes the installed tensor.
    assert_eq!(result.domains[0].phases[1].persistent_state.lower_bytes, 4);
    assert_eq!(result.requested_positions, 24);
    assert!(!result
        .uncertainties
        .iter()
        .any(|s| s.contains("interior peaks of remainder-shaped state unavailable")));
}

#[test]
fn continuation_payload_floors_cover_installed_state_without_capacity_or_optional_tensors() {
    use oi_kit_inference::api::{estimate_continuation_memory, ContinuationMemoryPlan};
    use oi_kit_inference_core::cache::{
        LayerCachePolicy, MutableStateResidency, StateTensorDimension as Dim, StateTensorDtype,
        StateTensorPolicy, StateTensorRole,
    };
    use std::num::NonZeroU32;
    let (model, _, settings) = setup();
    let mut request = model
        .forecast_token_ids(&[1; 39], settings, &Default::default())
        .unwrap()
        .request;
    request.max_output_tokens = Some(2);
    let native = ContinuationMemoryPlan {
        current_positions: 39,
        additional_input_tokens: 2,
        query_tokens: 1,
        current_state: MemoryBytes::estimated(0, 65536, "native installed capacity"),
        peak_state: MemoryBytes::estimated(0, 131072, "native growth envelope"),
    };
    let fixed = StateTensorPolicy::new(
        StateTensorRole::Recurrent,
        vec![Dim::Batch, Dim::Fixed(NonZeroU32::new(16).unwrap())],
        StateTensorDtype::Float32,
        MutableStateResidency::LayerScopedOffloadable,
    )
    .unwrap();
    let dense = request.domains[0].executions[0].state_layout.clone();
    let sliding = StateMemoryLayout::new(
        oi_kit_inference_core::LayerSchedule::new(
            1,
            vec![LayerCachePolicy::key_only(
                oi_kit_inference_core::AttentionPolicy::Sliding {
                    window: NonZeroU32::new(8).unwrap(),
                },
                1,
                8,
            )
            .unwrap()],
        )
        .unwrap(),
        vec![0],
        32,
        256,
        EstimationCompleteness::Complete,
    )
    .unwrap();
    let mixed = StateMemoryLayout::new(
        oi_kit_inference_core::LayerSchedule::new(
            3,
            vec![
                LayerCachePolicy::key_only(oi_kit_inference_core::AttentionPolicy::Full, 1, 8)
                    .unwrap(),
                LayerCachePolicy::fixed_only(vec![fixed.clone()]).unwrap(),
                LayerCachePolicy::fixed_only(vec![fixed.optional()]).unwrap(),
            ],
        )
        .unwrap(),
        vec![-3, 0, 0],
        32,
        256,
        EstimationCompleteness::PersistentStateOnly,
    )
    .unwrap();
    for (layout, current, peak) in [
        (dense, 39 * 32, 41 * 32),
        (sliding, 8 * 16, 8 * 16),
        (mixed, 36 * 16 + 64, 38 * 16 + 64),
    ] {
        request.domains[0].executions[0].state_layout = layout;
        let bounded = native.with_logical_state_bounds(&request).unwrap();
        assert_eq!(bounded.current_state.lower_bytes, current);
        assert_eq!(bounded.peak_state.lower_bytes, peak);
        assert_eq!(
            bounded.current_state.upper_bytes,
            native.current_state.upper_bytes
        );
        assert_eq!(
            bounded.peak_state.upper_bytes,
            native.peak_state.upper_bytes
        );
        assert_eq!(
            bounded.with_logical_state_bounds(&request).unwrap(),
            bounded
        );
        let forecast = estimate_continuation_memory(&request, &native).unwrap();
        assert_eq!(
            forecast.domains[0].phases[0].persistent_state,
            bounded.current_state
        );
        assert_eq!(
            forecast.domains[0].phases[1].persistent_state,
            bounded.peak_state
        );
        let mut zero = native.clone();
        zero.additional_input_tokens = 0;
        let mut zero_request = request.clone();
        zero_request.max_output_tokens = Some(0);
        zero_request.forecast_output_tokens = 0;
        let forecast = estimate_continuation_memory(&zero_request, &zero).unwrap();
        assert_eq!(forecast.domains[0].phases.len(), 1);
        assert_eq!(
            forecast.domains[0].phases[0].persistent_state.lower_bytes,
            current
        );
        assert_eq!(
            forecast.domains[0].phases[0].persistent_state.upper_bytes,
            Some(65536)
        );
        let mut unknown = native.clone();
        unknown.current_state = MemoryBytes::unknown("capacity unavailable");
        unknown.peak_state = MemoryBytes::unknown("growth unavailable");
        let unknown = unknown.with_logical_state_bounds(&request).unwrap();
        assert_eq!(unknown.current_state.lower_bytes, current);
        assert_eq!(
            unknown.current_state.kind,
            oi_kit_inference_core::ObservationKind::Estimated
        );
        assert_eq!(unknown.peak_state.lower_bytes, peak);
        assert!(unknown.current_state.upper_bytes.is_none());
        assert!(unknown.peak_state.upper_bytes.is_none());
        let mut invalid = native.clone();
        invalid.current_state.upper_bytes = Some(current - 1);
        assert!(invalid.with_logical_state_bounds(&request).is_err());
    }
    // An upper-only architecture declaration cannot establish a floor, but
    // neither does it erase an independent backend lower bound.
    request.domains[0].executions[0].state_layout.completeness =
        EstimationCompleteness::Conservative;
    assert_eq!(native.with_logical_state_bounds(&request).unwrap(), native);
    let mut backend_floor = native;
    backend_floor.current_state.lower_bytes = 7;
    backend_floor.peak_state.lower_bytes = 9;
    assert_eq!(
        backend_floor.with_logical_state_bounds(&request).unwrap(),
        backend_floor
    );
}

pub(super) fn fixture_profile() -> LoadedMemoryProfile {
    LoadedMemoryProfile {
        parameter_conversions: None,
        geometry: LoadedMemoryGeometry {
            execution_topology: None,
            input_score_attention_mechanism: None,
            state_layout: StateMemoryLayout::new(
                oi_kit_inference_core::LayerSchedule::new(
                    2,
                    vec![
                        oi_kit_inference_core::cache::LayerCachePolicy::key_only(
                            oi_kit_inference_core::AttentionPolicy::Full,
                            1,
                            8
                        )
                        .unwrap();
                        2
                    ],
                )
                .unwrap(),
                vec![0; 2],
                32,
                8,
                EstimationCompleteness::Complete,
            )
            .unwrap(),
            workspace: Some(WorkspaceGeometry {
                hidden_size: 32,
                intermediate_size: 64,
                query_width: 32,
                key_value_width: 8,
                query_heads: 4,
                vocabulary_size: 128,
                relative_routing: None,
                gated_convolution: None,
                input_score_attention: None,
                mixed_precision_parameter_bytes: None,
            }),
            scalar_bytes: NonZeroU8::new(2).unwrap(),
            generation_staging: None,
            fully_resident: true,
            assumptions: vec![],
        },
        parameters: StaticMemoryReport {
            parameter_conversion_retention:
                oi_kit_inference_core::residency::unreported_parameter_conversion_retention(),
            logical_parameter_bytes: Observed::exact(4096, "fixture"),
            current_host_resident_bytes: Observed::exact(0, "fixture"),
            current_device_resident_bytes: Observed::exact(4096, "fixture"),
            current_device_parameter_conversion_bytes: Observed::exact(
                0,
                "no retained conversions",
            ),
            planned_disk_backed_bytes: Observed::exact(0, "fixture"),
            backend_active_allocation_bytes: Observed::exact(
                999999,
                "unrelated process allocations",
            ),
            backend_allocator_cache_bytes: Observed::exact(0, "fixture"),
            backend_pinned_host_bytes: oi_kit_inference_core::Observed::unavailable(
                "no pinned host counter",
            ),
            backend_device_allocated_bytes: oi_kit_inference_core::Observed::unavailable(
                "device total was not measured",
            ),
            physical_semantics: PhysicalMemorySemantics::Unified,
            currently_cached_shards: Observed::exact(0, "fixture"),
        },
        available: AvailableMemory {
            physical_memory_bytes: Observed::exact(1 << 30, "fixture"),
            available_memory_bytes: Observed::exact(1 << 29, "fixture"),
            device: None,
            physical_semantics: PhysicalMemorySemantics::Unified,
        },
        allocator_cache_limit: Observed::exact(0, "fixture"),
        placement: oi_kit_inference_core::capability::ExecutionMemoryPlacement {
            device: oi_kit_inference_core::DevicePlan::new("mock", "gpu:0").unwrap(),
            host_execution: false,
            allocator: None,
        },
    }
}

#[test]
fn settled_speculative_outlooks_are_read_only_and_follow_restore_and_branch_retention() {
    use oi_kit_inference::api::GenerationControlOptions;
    use oi_kit_inference_core::{
        execution_control::SnapshotLimits, generation::SpeculativeRequestStatus as Status,
    };
    for is_embedded in [false, true] {
        for reject in [false, true] {
            for lookahead in [false, true] {
                let (mut model, chat, mut settings) = setup();
                settings.overrides.max_new_tokens = Some(10);
                let mut drafter = MockDrafter::default();
                let input = if reject {
                    vec![CONTROL_REJECTION_PROMPT_TOKEN]
                } else {
                    vec![3, 4]
                };
                let options = oi_kit_inference_core::decoding::SpeculationOptionsRequest {
                    scheduler: SpeculativeSchedulerOptions::default().with_lookahead(lookahead),
                    ..Default::default()
                }
                .try_into()
                .expect("validated speculation options");
                let request = (
                    if is_embedded {
                        SpeculativeDraft::Embedded
                    } else {
                        SpeculativeDraft::External(&mut drafter)
                    },
                    GenerationRequest {
                        output_mode: oi_kit_inference::api::OutputMode::Semantic,
                        control_handle: None,
                        input: PreparedChatInput::token_ids(&chat, input.clone()),

                        settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                            decoding_mode: Some(
                                oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                    options,
                                ),
                            ),
                            ..settings
                        },
                        caller_stop_sequences: &[],
                        cancellation: Default::default(),
                        on_event: |_: SemanticEvent| {},
                    },
                );
                let controlled = {
                    let (drafting, mut request) = request;
                    request.output_mode = oi_kit_inference::api::OutputMode::Text;
                    model.drafting_session(drafting, None).with_controlled(
                        request,
                        GenerationControlOptions {
                            speculative_snapshots: Some(SnapshotLimits {
                                max_snapshots: 2,
                                max_branches: 1,
                                retained_bytes: 32 << 20,
                                cumulative_copy_bytes: 128 << 20,
                            }),
                            ..Default::default()
                        },
                        |session| {
                            let session = session.speculative().expect("speculative executor");
                            let budget = GenerationForecastOptions::default();
                            assert!(session.forecast_remaining_generation(4, &budget).is_err());
                            session.step()?;
                            let prefix = session.token_ids().to_vec();
                            let usage = session.snapshot_usage();
                            let timing = session.timing();
                            let before = session.forecast_remaining_generation(4, &budget).unwrap();
                            assert_eq!(before.estimate.fit, MemoryFit::LikelyFit);
                            assert_eq!(before.continuation.embedded.is_some(), is_embedded);
                            assert_eq!(before.continuation.draft.is_some(), !is_embedded);
                            if let Some(embedded) = &before.continuation.embedded {
                                assert_eq!(
                                    embedded.layer_positions,
                                    [input.len().saturating_sub(1) as u64]
                                );
                                assert!(
                                    embedded.retained_features.upper_bytes.unwrap()
                                        >= input.len() as u64 * 64
                                );
                            }
                            assert_eq!(
                                before.continuation.target.current_positions,
                                input.len() as u64
                            );
                            let repeated =
                                session.forecast_remaining_generation(4, &budget).unwrap();
                            assert_eq!(before.estimate, repeated.estimate);
                            assert_eq!(session.token_ids(), prefix);
                            assert_eq!(session.snapshot_usage(), usage);
                            assert_eq!(session.timing(), timing);
                            let saved = session.snapshot()?;
                            let child = session.fork(&saved)?;
                            let with_saved =
                                session.forecast_remaining_generation(4, &budget).unwrap();
                            assert!(
                                with_saved
                                    .continuation
                                    .retained_snapshots
                                    .upper_bytes
                                    .unwrap()
                                    > 0
                            );
                            assert!(
                                with_saved.estimate.domains[0].generation_peak.upper_bytes
                                    > before.estimate.domains[0].generation_peak.upper_bytes
                            );
                            session.step()?;
                            assert!(session.forecast_remaining_generation(4, &budget).is_err());
                            while session.status() != Status::ReadyToDraft
                                && !matches!(
                                    session.status(),
                                    Status::Completed | Status::Cancelled
                                )
                            {
                                session.step()?;
                            }
                            if session.status() == Status::ReadyToDraft {
                                assert!(session.forecast_remaining_generation(2, &budget).is_ok());
                                session.restore(&saved)?;
                                assert_eq!(
                                    session
                                        .forecast_remaining_generation(4, &budget)
                                        .unwrap()
                                        .continuation
                                        .target,
                                    before.continuation.target
                                );
                            }
                            session.release_branch(&child)?;
                            session.release_snapshot(&saved)?;
                            while session.step()?.is_some() {}
                            assert!(session.forecast_remaining_generation(0, &budget).is_err());
                            Ok(())
                        },
                    )
                }
                .unwrap();
                let request = (
                    if is_embedded {
                        SpeculativeDraft::Embedded
                    } else {
                        SpeculativeDraft::External(&mut drafter)
                    },
                    GenerationRequest {
                        output_mode: oi_kit_inference::api::OutputMode::Semantic,
                        control_handle: None,
                        input: PreparedChatInput::token_ids(&chat, input),

                        settings: oi_kit_inference::api::PreparedChatGenerationSettings {
                            decoding_mode: Some(
                                oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(
                                    options,
                                ),
                            ),
                            ..settings
                        },
                        caller_stop_sequences: &[],
                        cancellation: Default::default(),
                        on_event: |_: SemanticEvent| {},
                    },
                );
                let ordinary = {
                    let (drafting, mut request) = request;
                    request.output_mode = oi_kit_inference::api::OutputMode::Text;
                    model.drafting_session(drafting, None).generate(request)
                }
                .unwrap();
                assert_eq!(controlled.token_ids(), ordinary.token_ids());
            }
        }
    }
}

#[test]
fn initial_self_mode_forecasts_shared_parameters_and_complete_masked_invocations() {
    use oi_kit_inference_core::decoding::{DecodingMode, SpeculationOptionsRequest};
    let mut runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    runtime.session_mut().switchable = true;
    let model = unicode_model_with_runtime(None, 64, QWEN_TEMPLATE, runtime);
    let options = SpeculationOptionsRequest {
        max_draft_tokens: NonZeroUsize::new(2).unwrap(),
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let settings = PreparedChatGenerationSettings {
        decoding_mode: Some(DecodingMode::SelfSpeculation(options)),
        ..Default::default()
    };
    let forecast = model
        .forecast_token_ids(&[1; 17], settings, &Default::default())
        .unwrap();
    let plan = forecast.speculative.as_ref().unwrap();
    assert!(plan.draft.is_none() && plan.embedded.is_none());
    let draft = forecast.estimate.domains[0]
        .phases
        .iter()
        .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::SpeculativeDraft)
        .unwrap();
    assert_eq!(draft.query_positions, 3);
    assert_eq!(draft.parameters.lower_bytes, 4096);
    let shortened = forecast.with_max_output_tokens(1).unwrap();
    let draft = shortened.estimate.domains[0]
        .phases
        .iter()
        .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::SpeculativeDraft)
        .unwrap();
    assert_eq!(draft.query_positions, 3);
    assert_eq!(draft.parameters.lower_bytes, 4096);
    assert!(
        shortened.estimate.domains[0]
            .generation_peak
            .upper_bytes
            .unwrap()
            <= forecast.estimate.domains[0]
                .generation_peak
                .upper_bytes
                .unwrap()
    );
}

#[test]
fn initial_diffusion_forecast_recomputes_short_output_without_shortening_canvas() {
    let mut runtime = ModelRuntime::<_, _>::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    runtime.session_mut().switchable = true;
    let model = unicode_model_with_runtime(None, 64, QWEN_TEMPLATE, runtime);
    let settings = PreparedChatGenerationSettings {
        decoding_mode: Some(oi_kit_inference_core::decoding::DecodingMode::Diffusion {
            policy: None,
        }),
        ..Default::default()
    };
    let forecast = model
        .forecast_token_ids(&[1; 17], settings, &Default::default())
        .unwrap();
    assert!(forecast.refinement.is_some() && forecast.speculative.is_none());
    let shortened = forecast.with_max_output_tokens(1).unwrap();
    let refinement = shortened.estimate.domains[0]
        .phases
        .iter()
        .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::Refinement)
        .unwrap();
    let commit = shortened.estimate.domains[0]
        .phases
        .iter()
        .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::RefinementCommit)
        .unwrap();
    assert_eq!(refinement.query_positions, 3);
    assert_eq!(commit.query_positions, 1);
    assert_eq!(refinement.parameters.lower_bytes, 4096);
    assert!(
        shortened.estimate.domains[0]
            .generation_peak
            .upper_bytes
            .unwrap()
            <= forecast.estimate.domains[0]
                .generation_peak
                .upper_bytes
                .unwrap()
    );
    let source = model
        .forecast_speculative_token_ids(
            &[1; 17],
            settings,
            &oi_kit_inference_core::SpeculativeDraft::<MockDrafter>::Target,
            &Default::default(),
        )
        .unwrap();
    assert_eq!(source.speculative.as_ref().unwrap().max_draft_tokens, 0);
    assert!(source.speculative.as_ref().unwrap().draft.is_none());
    let source = source.with_max_output_tokens(1).unwrap();
    let phases = &source.estimate.domains[0].phases;
    assert!(phases
        .iter()
        .all(|phase| phase.phase != oi_kit_inference::api::MemoryPhase::SpeculativeDraft));
    assert_eq!(
        phases
            .iter()
            .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::Refinement)
            .unwrap()
            .query_positions,
        3
    );
    assert_eq!(
        phases
            .iter()
            .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::RefinementCommit)
            .unwrap()
            .query_positions,
        1
    );
    assert!(phases
        .iter()
        .filter(|phase| phase.phase != oi_kit_inference::api::MemoryPhase::Loading)
        .all(|phase| phase.parameters.lower_bytes == 4096));
    let mut assistant = MockDrafter::default();
    let paired = model
        .forecast_speculative_token_ids(
            &[1; 17],
            settings,
            &oi_kit_inference_core::SpeculativeDraft::External(&mut assistant),
            &Default::default(),
        )
        .unwrap()
        .with_max_output_tokens(1)
        .unwrap();
    let refinement = paired.estimate.domains[0]
        .phases
        .iter()
        .find(|phase| phase.phase == oi_kit_inference::api::MemoryPhase::Refinement)
        .unwrap();
    assert_eq!(refinement.parameters.lower_bytes, 8192);
    assert_eq!(refinement.query_positions, 3);
    assert!(
        refinement.persistent_state.upper_bytes.unwrap() >= refinement.persistent_state.lower_bytes
    );
    assert!(paired
        .estimate
        .assumptions
        .iter()
        .any(|assumption| assumption.contains("retains the selected source's parameters once")));
}
