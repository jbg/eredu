use super::*;
use oi_kit_inference_core::capture::*;
#[cfg(feature = "tensor-capture")]
use oi_kit_inference_core::intervention::*;

#[cfg(feature = "tensor-capture")]
thread_local! { static CONTENT_DISCOVERY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(feature = "tensor-capture")]
pub(super) fn content_discovery() -> CaptureDiscovery {
    CONTENT_DISCOVERY_CALLS.with(|calls| calls.set(calls.get() + 1));
    discovery()
}
#[cfg(feature = "tensor-capture")]
pub(super) fn reset_content_discovery_calls() {
    CONTENT_DISCOVERY_CALLS.with(|calls| calls.set(0));
}
#[cfg(feature = "tensor-capture")]
pub(super) fn content_discovery_calls() -> usize {
    CONTENT_DISCOVERY_CALLS.with(std::cell::Cell::get)
}

#[derive(Default)]
pub(super) struct State {
    pub sampling: Sampling,
    #[cfg(feature = "tensor-capture")]
    pub capture: Option<oi_kit_inference_runtime::capture::CaptureSession>,
}

#[derive(Clone, Default)]
pub(super) struct Sampling {
    pub mode: oi_kit_inference_core::decoding::DecodingMode,
    pub mode_context_ready: bool,
    pub mode_candidates: std::collections::VecDeque<u32>,
    pub mode_suffix: Vec<u32>,
    pub physical: u64,
    pub iterative_first: u32,
    pub draft_events: bool,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub prediction: u64,
}

#[cfg(feature = "tensor-capture")]
pub(super) fn discovery() -> CaptureDiscovery {
    let path = oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.to_owned();
    let capabilities = CaptureCapabilities {
        transformations: vec![
            CaptureTransformKind::Summary,
            CaptureTransformKind::TopCandidates,
        ],
        max_histogram_bins: 0,
        physical_native_limit: false,
        conditions: vec![],
    };
    CaptureDiscovery {
        artifact_identity: "conformance-mock-artifact".into(),
        catalog: oi_kit_inference_core::ObservationCatalog {
            schema_version: 1,
            completeness: oi_kit_inference_core::DescriptionCompleteness::Complete,
            points: vec![oi_kit_inference_core::ObservationPoint {
                path: path.clone(),
                node_id: "output".into(),
                meaning: "mock logits".into(),
                value_type: oi_kit_inference_core::ObservationValueType::Tensor,
                dtype: oi_kit_inference_core::ObservationDtype::Floating,
                axes: Some(vec![
                    oi_kit_inference_core::TensorAxis {
                        name: "batch".into(),
                        dimension: oi_kit_inference_core::SymbolicDimension::Batch,
                    },
                    oi_kit_inference_core::TensorAxis {
                        name: "sequence".into(),
                        dimension: oi_kit_inference_core::SymbolicDimension::Sequence,
                    },
                    oi_kit_inference_core::TensorAxis {
                        name: "vocabulary".into(),
                        dimension: oi_kit_inference_core::SymbolicDimension::Known(1),
                    },
                ]),
                prefill: true,
                decode: true,
                requirements: vec![oi_kit_inference_core::ObservationRequirement::ActivationHooks],
                position: oi_kit_inference_core::ObservationPosition::BeforeIntervention,
                retained_bytes: None,
                host_bytes: None,
            }],
        },
        support: oi_kit_inference_core::ObservationSupportReport {
            schema_version: 1,
            capture: capabilities,
            points: vec![oi_kit_inference_core::ObservationSupport {
                path,
                prefill: oi_kit_inference_core::ObservationSupportStatus::Supported,
                decode: oi_kit_inference_core::ObservationSupportStatus::Supported,
                floating_to_f32: true,
            }],
        },
    }
}

#[cfg(feature = "tensor-capture")]
pub(super) fn cost(shape: &[u64]) -> Result<CaptureUsage, CaptureError> {
    Ok(CaptureUsage {
        captures: 1,
        retained_bytes: mul(elements(shape)?, 4)?,
        host_bytes: 128,
        encoded_bytes: 512,
    })
}

#[cfg(feature = "tensor-capture")]
pub(super) fn validate(plan: &AdmittedCapturePlan) -> Result<(), CaptureError> {
    oi_kit_inference_runtime::capture::validate_session(
        plan,
        &discovery().declarations(),
        |shape, _, _| cost(shape),
    )
}

#[cfg(feature = "tensor-capture")]
struct Mechanism;

#[cfg(feature = "tensor-capture")]
struct SpeculativeProvider;
#[cfg(feature = "tensor-capture")]
impl oi_kit_inference_runtime::capture::CaptureBackendProvider for SpeculativeProvider {
    type Tensor = Value;
    type Error = MockError;
    type Backend<'a> = Mechanism;
    fn backend(&mut self) -> Mechanism {
        Mechanism
    }
}

#[cfg(feature = "tensor-capture")]
type InternalObserver = oi_kit_inference_runtime::capture::SpeculativeCaptureObserver<
    SpeculativeProvider,
    fn(&oi_kit_inference_runtime::capture::CaptureExecutionError<MockError>) -> MockError,
>;

#[cfg(feature = "tensor-capture")]
pub(super) struct InternalCapture(InternalObserver);
#[cfg(feature = "tensor-capture")]
impl InternalCapture {
    pub fn new(
        plan: &oi_kit_inference_core::speculative::AdmittedSpeculativeActivations,
        request: oi_kit_inference_core::SpeculativeRequestId,
    ) -> Result<Option<Self>, CaptureError> {
        fn error(
            error: &oi_kit_inference_runtime::capture::CaptureExecutionError<MockError>,
        ) -> MockError {
            MockError::Capture(error.to_string())
        }
        Ok(
            oi_kit_inference_runtime::capture::SpeculativeCaptureObserver::from_admitted(
                plan,
                SpeculativeProvider,
                error
                    as fn(
                        &oi_kit_inference_runtime::capture::CaptureExecutionError<MockError>,
                    ) -> MockError,
                request,
                std::sync::Arc::new(Estimates),
            )?
            .map(Self),
        )
    }
    pub fn origin(
        &mut self,
        origin: Option<oi_kit_inference_core::speculative::SpeculativeActivationOrigin>,
    ) {
        use oi_kit_inference_runtime::inspection::SpeculativeActivationObserver;
        self.0.set_activation_origin(origin);
    }
    pub fn take(
        &mut self,
    ) -> Option<oi_kit_inference_core::speculative::SpeculativeActivationCapture> {
        use oi_kit_inference_runtime::inspection::SpeculativeActivationObserver;
        self.0.take_activation_capture()
    }
    pub fn error(&mut self) -> Option<oi_kit_inference_core::speculative::SpeculativeControlError> {
        use oi_kit_inference_runtime::inspection::SpeculativeActivationObserver;
        self.0.take_activation_error()
    }
    pub fn run(
        &mut self,
        phase: oi_kit_inference_core::speculative::SpeculativeActivationPhase,
        sequence: usize,
    ) -> Result<f32, MockError> {
        oi_kit_inference_runtime::inspection::with_speculative_activation(
            Some(&mut self.0),
            phase,
            sequence,
            |observer| {
                let value = Value {
                    shape: vec![1, sequence as u64, 1],
                    scale: 1.0,
                };
                oi_kit_inference_runtime::observe_and_intervene(
                    observer.unwrap(),
                    oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH,
                    &value,
                )
                .map(|value| value.scale)
            },
        )
    }
}
#[derive(Clone)]
#[cfg(feature = "tensor-capture")]
struct Value {
    shape: Vec<u64>,
    scale: f32,
}
#[cfg(feature = "tensor-capture")]
impl CaptureBackend for Mechanism {
    type Tensor = Value;
    type Error = MockError;
    fn shape(&self, tensor: &Self::Tensor) -> Result<Vec<u64>, Self::Error> {
        Ok(tensor.shape.clone())
    }
    fn estimate(
        &self,
        tensor: &Self::Tensor,
        _: &CaptureSelection,
        _: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        cost(&tensor.shape)
    }
    fn transform(
        &mut self,
        tensor: &Self::Tensor,
        selection: &CaptureSelection,
        _: &ResolvedCaptureSlice,
        _score_row: Option<u64>,
    ) -> Result<CapturePayload, Self::Error> {
        if selection.id == "injected-native-failure" {
            return Err(MockError::Capture("injected capture fault".into()));
        }
        if matches!(selection.transform, CaptureTransform::TopCandidates { .. }) {
            return Ok(CapturePayload::Candidates(CaptureCandidates {
                stage: CandidateScoreStage::RawLogitsBeforeSampling,
                source: CandidateLogitsSource::default(),
                candidates: vec![CaptureCandidate {
                    token_id: 0,
                    score: tensor.scale,
                    allowed: true,
                }],
                domain: None,
            }));
        }
        let count = elements(&tensor.shape).unwrap();
        Ok(CapturePayload::Summary(CaptureSummary {
            elements: count,
            finite: count,
            non_finite: 0,
            nan: 0,
            positive_infinity: 0,
            negative_infinity: 0,
            min: Some(f64::from(tensor.scale)),
            max: Some(f64::from(tensor.scale)),
            mean: Some(f64::from(tensor.scale)),
            rms: Some(f64::from(tensor.scale.abs())),
        }))
    }
}

impl State {
    pub fn observe(
        &mut self,
        phase: CapturePhase,
        sequence: usize,
        token: u32,
    ) -> Result<u32, MockError> {
        #[cfg(feature = "tensor-capture")]
        let mut value = Value {
            shape: vec![1, sequence as u64, 1],
            scale: 1.0,
        };
        #[cfg(feature = "tensor-capture")]
        if let Some(capture) = &mut self.capture {
            capture
                .begin_step(phase, self.sampling.prediction)
                .map_err(|e| MockError::Capture(e.to_string()))?;
            use oi_kit_inference_runtime::ActivationObserver;
            let mut observer = oi_kit_inference_runtime::intervention::CaptureObserver::new(
                capture,
                Mechanism,
                |error: oi_kit_inference_runtime::capture::CaptureExecutionError<MockError>| {
                    MockError::Capture(error.to_string())
                },
            );
            observer.observe(oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH, &value)?;
            if let Some(effective) =
                observer.intervene(oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH, &value)?
            {
                value = effective;
            }
            observer.finish()?;
        }
        self.sampling.prediction += 1;
        #[cfg(feature = "tensor-capture")]
        return Ok((token as f32 * value.scale) as u32);
        #[cfg(not(feature = "tensor-capture"))]
        {
            let _ = (phase, sequence);
            Ok(token)
        }
    }
}

#[cfg(feature = "tensor-capture")]
impl InterventionBackend for Mechanism {
    fn mask_components(&mut self, _: &Value, _: &[u32], _: bool) -> Result<Value, MockError> {
        Err(MockError::Capture(
            "mock does not advertise component masks".into(),
        ))
    }

    fn intervention_dtype(&self, _: &Value) -> Result<InterventionDtype, MockError> {
        Ok(InterventionDtype::Float32)
    }
    fn validate_intervention_geometry(
        &self,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
    ) -> Result<(), CaptureError> {
        Estimates.validate_geometry(source, slice)
    }
    fn select_region(
        &mut self,
        value: &Value,
        slice: &ResolvedCaptureSlice,
    ) -> Result<Value, MockError> {
        Ok(Value {
            shape: slice.shape.clone(),
            scale: value.scale,
        })
    }
    fn update_region(
        &mut self,
        value: &Value,
        _: &ResolvedCaptureSlice,
        replacement: &Value,
    ) -> Result<Value, MockError> {
        Ok(Value {
            shape: value.shape.clone(),
            scale: replacement.scale,
        })
    }
    fn zeros(&mut self, shape: &[u64], _: InterventionDtype) -> Result<Value, MockError> {
        Ok(Value {
            shape: shape.to_vec(),
            scale: 0.0,
        })
    }
    fn scale(&mut self, value: &Value, factor: f32) -> Result<Value, MockError> {
        if factor == 13.0 {
            return Err(MockError::Capture("injected intervention fault".into()));
        }
        Ok(Value {
            shape: value.shape.clone(),
            scale: value.scale * factor,
        })
    }
    fn fill_masked(&mut self, _: &Value, _: &[bool], _: f32) -> Result<Value, MockError> {
        Err(MockError::Capture("unsupported mask".into()))
    }
    fn realize_tensor(&mut self, _: &InterventionTensor) -> Result<Value, MockError> {
        Err(MockError::Capture("unsupported payload".into()))
    }
    fn add(&mut self, _: &Value, _: &Value) -> Result<Value, MockError> {
        Err(MockError::Capture("unsupported addition".into()))
    }
    fn fill_columns(&mut self, _: &Value, _: &[u32], _: f32) -> Result<Value, MockError> {
        Err(MockError::Capture("unsupported column fill".into()))
    }
}

#[cfg(feature = "tensor-capture")]
pub(super) struct Estimates;
#[cfg(feature = "tensor-capture")]
impl InterventionEstimator for Estimates {
    fn activation_usage(
        &self,
        source: &[u64],
        slice: &ResolvedCaptureSlice,
        _: &InterventionAction,
    ) -> Result<CaptureUsage, CaptureError> {
        let elements = |shape: &[u64]| {
            shape
                .iter()
                .try_fold(1u64, |n, d| n.checked_mul(*d).ok_or(CaptureError::Overflow))
        };
        let bytes = elements(source)?
            .checked_add(
                elements(&slice.shape)?
                    .checked_mul(3)
                    .ok_or(CaptureError::Overflow)?,
            )
            .and_then(|n| n.checked_mul(8))
            .ok_or(CaptureError::Overflow)?;
        Ok(CaptureUsage {
            captures: 0,
            retained_bytes: bytes,
            host_bytes: bytes,
            encoded_bytes: 0,
        })
    }

    fn validate_geometry(&self, _: &[u64], _: &ResolvedCaptureSlice) -> Result<(), CaptureError> {
        Ok(())
    }
    fn capture_usage(
        &self,
        source: &[u64],
        _: &CaptureSelection,
        _: &ResolvedCaptureSlice,
    ) -> Result<CaptureUsage, CaptureError> {
        cost(source)
    }
    fn original_route_usage(
        &self,
        _: &InterventionRoutingPolicy,
        _: u64,
    ) -> Result<CaptureUsage, CaptureError> {
        Err(CaptureError::Unsupported(
            "mock has no routing mechanism".into(),
        ))
    }
}

#[cfg(feature = "tensor-capture")]
pub(super) fn intervention_discovery(session: &str) -> InterventionDiscovery {
    let capture = discovery();
    InterventionDiscovery {
        schema_version: oi_kit_inference_core::intervention::INTERVENTION_SCHEMA_VERSION,
        artifact_identity: capture.artifact_identity,
        session_identity: Some(session.into()),
        points: vec![InterventionPoint {
            path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
            node_id: "output".into(),
            stage: InterventionStage::LogitsBeforeSampling,
            axes: capture.catalog.points[0].axes.clone().unwrap(),
            dtypes: vec![InterventionDtype::Float32],
            operations: vec![InterventionKind::Zero, InterventionKind::Scale],
            score_stages: vec![],
            prefill: oi_kit_inference_core::ObservationSupportStatus::Supported,
            decode: oi_kit_inference_core::ObservationSupportStatus::Supported,
            conditions: vec![],
            routed_units: None,
            routing: None,
        }],
    }
}

#[cfg(feature = "tensor-capture")]
pub(super) fn plan() -> CapturePlan {
    let usage = CaptureUsage {
        captures: 100,
        retained_bytes: 1_000_000,
        host_bytes: 1_000_000,
        encoded_bytes: 1_000_000,
    };
    CapturePlan {
        schema_version: oi_kit_inference_core::capture::CAPTURE_SCHEMA_VERSION,
        provenance: oi_kit_inference_core::capture::CaptureProvenance::ContentExact,
        selections: vec![CaptureSelection {
            id: "summary".into(),
            path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
            schedule: CaptureSchedule::default(),
            slices: vec![],
            transform: CaptureTransform::Summary,
        }],
        limits: CaptureLimits {
            per_step: usage,
            cumulative: usage,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
    }
}

#[cfg(feature = "tensor-capture")]
pub(super) fn intervention_plan(factor: f32) -> InterventionPlan {
    InterventionPlan {
        schema_version: oi_kit_inference_core::intervention::INTERVENTION_SCHEMA_VERSION,
        operations: vec![InterventionOperation {
            id: "scale-logits".into(),
            target: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
            schedule: CaptureSchedule::default(),
            slices: vec![],
            action: InterventionAction::Scale {
                dtype: InterventionDtype::Float32,
                factor,
            },
            evidence: InterventionEvidence::Summary,
        }],
    }
}

#[cfg(feature = "tensor-capture")]
#[test]
fn intervened_facade_keeps_outcomes_cancellation_failure_and_consumer_lifetimes() {
    use oi_kit_inference::api::{ObservedGenerationEvent as Event, TraceLimits};
    use std::ops::ControlFlow;
    let words = WordLevel::builder()
        .vocab(
            std::iter::once(("[UNK]".into(), 0))
                .chain((1..64).map(|id| (format!("token{id}"), id)))
                .collect(),
        )
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let mut model = LoadedModel::from_runtime(
        ModelRuntime::install::<MockSession>(
            MockBackend,
            fixture_prepared_model(Default::default()),
        )
        .unwrap(),
        ChatTokenizer::from_tokenizer(tokenizer),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "intervention-mock".into(),
            chat_template: Some(ModelChatTemplate::Single(QWEN_TEMPLATE.into())),
            eos_token_ids: vec![eos],
            checkpoint_generation_config: None,
        },
    );
    let chat = model
        .prepare_chat(ChatTemplateRequest {
            messages: vec![serde_json::json!({"role":"user","content":"token1"})],
            add_generation_prompt: true,
            ..Default::default()
        })
        .unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(3),
            ..Default::default()
        },
        seed: 19,
        ..Default::default()
    };
    let limits = TraceLimits {
        per_record_bytes: 65536,
        total_bytes: 1024 * 1024,
    };
    let baseline = model
        .session()
        .generate(GenerationRequest {
            output_mode: oi_kit_inference::api::OutputMode::Semantic,
            control_handle: None,
            input: PreparedChatInput::rendered_prompt(&chat),
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            on_event: |_| {},
        })
        .unwrap();
    let prepared = model
        .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(1.0), limits)
        .unwrap();
    let identity = prepared.intervention_plan().unwrap().identity().to_owned();
    let mut predictions = Vec::new();
    let output = model
        .generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                assert_eq!(
                    record.intervention_plan_id.as_deref(),
                    Some(identity.as_str())
                );
                if let Event::Token {
                    captures: Some(step),
                    ..
                } = record.event
                {
                    assert_eq!(step.interventions[0].outcome, InterventionOutcome::Applied);
                    assert_eq!(step.interventions[0].evidence.len(), 2);
                    assert_eq!(step.step_usage.captures, 3);
                    assert_eq!(
                        step.records[0].payload,
                        step.interventions[0].evidence[0].payload
                    );
                    assert_eq!(
                        step.interventions[0].evidence[0].payload,
                        step.interventions[0].evidence[1].payload
                    );
                    predictions.push(step.prediction_index);
                }
                ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(output.token_ids, baseline.token_ids);
    assert_eq!(output.finish_reason, baseline.finish_reason);
    assert!(output.timing().time_to_first_token().is_some());
    assert!(baseline.timing().time_to_first_token().is_some());
    assert_eq!(predictions, [0, 1, 2]);
    let empty = model
        .prepare_intervened_chat(&chat, settings, plan(), InterventionPlan::none(), limits)
        .unwrap();
    assert!(empty.intervention_plan().is_none());
    let unchanged = model
        .generate_observed(
            empty,
            &[],
            Default::default(),
            |record| {
                assert!(record.intervention_plan_id.is_none());
                if let Event::Token {
                    captures: Some(step),
                    ..
                } = record.event
                {
                    assert!(step.interventions.is_empty());
                    assert_eq!(step.records.len(), 1);
                }
                ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(unchanged.token_ids, baseline.token_ids);
    assert_eq!(unchanged.finish_reason, baseline.finish_reason);
    assert!(unchanged.timing().time_to_first_token().is_some());
    assert!(baseline.timing().time_to_first_token().is_some());
    let mut invalid = intervention_plan(1.0);
    invalid.operations[0].target = "nonexistent".into();
    assert!(model
        .prepare_intervened_chat(&chat, settings, plan(), invalid, limits)
        .is_err());
    let prepared = model
        .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(13.0), limits)
        .unwrap();
    let mut records = Vec::new();
    assert!(model
        .generate_observed(
            prepared,
            &[],
            Default::default(),
            |r| {
                records.push(r);
                ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic
        )
        .is_err());
    assert!(records.iter().any(
        |r| matches!(&r.event, Event::CaptureFailure { captures, .. }
        if matches!(captures.interventions[0].outcome, InterventionOutcome::Failed { .. }))
    ));
    assert!(matches!(
        records.last().unwrap().event,
        Event::Failed { .. }
    ));
    for pre_cancel in [false, true] {
        let prepared = model
            .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(1.0), limits)
            .unwrap();
        let cancellation = oi_kit_inference_core::GenerationCancellationToken::new();
        if pre_cancel {
            cancellation.cancel();
        }
        let mut closed = false;
        let output = model
            .generate_observed(
                prepared,
                &[],
                cancellation,
                |record| {
                    assert!(!closed, "delivery after consumer Break");
                    if matches!(record.event, Event::Token { .. }) {
                        closed = true;
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
                oi_kit_inference::api::OutputMode::Semantic,
            )
            .unwrap();
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
        assert_eq!(output.token_ids.len(), usize::from(!pre_cancel));
        assert_eq!(output.timing().time_to_first_token().is_some(), !pre_cancel);
    }
    let prepared = model
        .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(1.0), limits)
        .unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                if matches!(record.event, Event::Token { .. }) {
                    panic!("consumer unwinds");
                }
                ControlFlow::Continue(())
            },
            oi_kit_inference::api::OutputMode::Semantic,
        );
    }))
    .is_err());
    // Successful reuse proves no move-only submission lease escaped cancellation,
    // failure, or consumer unwinding in this synchronous conformance backend.
    let prepared = model
        .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(1.0), limits)
        .unwrap();
    let reused = model
        .generate_observed(
            prepared,
            &[],
            Default::default(),
            |_| ControlFlow::Continue(()),
            oi_kit_inference::api::OutputMode::Semantic,
        )
        .unwrap();
    assert_eq!(reused.token_ids, baseline.token_ids);
    assert_eq!(reused.finish_reason, baseline.finish_reason);
    assert!(reused.timing().time_to_first_token().is_some());
    let prepared = model
        .prepare_intervened_chat(&chat, settings, plan(), intervention_plan(0.0), limits)
        .unwrap();
    assert_eq!(
        model
            .generate_observed(
                prepared,
                &[],
                Default::default(),
                |_| ControlFlow::Continue(()),
                oi_kit_inference::api::OutputMode::Semantic
            )
            .unwrap()
            .token_ids,
        [0, 0, 0]
    );
}

#[test]
#[cfg(feature = "tensor-capture")]
fn intervention_admission_cannot_transfer_between_identical_artifact_sessions() {
    let runtime = ModelRuntime::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let other = ModelRuntime::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    let request = CaptureRequestShape {
        batch: 1,
        prompt_tokens: 2,
        max_predictions: 3,
    };
    let discovery = runtime.session().capture_discovery().unwrap();
    let capture = plan()
        .admit(
            &discovery.catalog,
            &discovery.support,
            &discovery.support.capture,
            request,
        )
        .unwrap();
    let admitted = intervention_plan(1.0)
        .admit(
            &runtime.session().intervention_discovery().unwrap(),
            request,
            "facade",
        )
        .unwrap();
    runtime
        .session()
        .validate_text_interventions(&capture, &admitted)
        .unwrap();
    assert!(other
        .session()
        .validate_text_interventions(&capture, &admitted)
        .is_err());
}
