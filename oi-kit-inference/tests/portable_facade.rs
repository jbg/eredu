use oi_kit_inference::api::{
    load_tokenizer, LoadedModel, LoadedTextModelConfig, TextInspectionOptions,
};
use oi_kit_inference_architectures::ModelKind;
use oi_kit_inference_core::{
    BackendDescriptor, BackendProvider, BackendSession, BoundedCompletion,
    BoundedCompletionOutcome, BoundedCompletionWait, Completion, DeviceCapabilities,
    DeviceDescriptor, GenerationConfigOverrides, InspectionReadiness, ModelRuntime, ObservationSet,
    ObservationValue, PreparedModel, SessionCapabilities, Submission, TextGenerationBackend,
    TextGenerationConfig, TokenFilter, TokenOutput,
};
use oi_kit_inference_text::tokenizer::Tokenizer as ChatTokenizer;
use tokenizers::{models::wordlevel::WordLevel, AddedToken, Tokenizer};

#[path = "portable_facade/sampling.rs"]
mod sampling;

#[path = "portable_facade/lifecycle.rs"]
mod lifecycle;

#[path = "portable_facade/nanbeige.rs"]
mod nanbeige;

#[path = "portable_facade/memory_hardware.rs"]
mod memory_hardware;

#[derive(Default)]
struct BackendCalls {
    configs: Vec<TextGenerationConfig>,
    filters: Vec<TokenFilter>,
    scripted_tokens: std::collections::VecDeque<u32>,
    prompts: usize,
    speculative: usize,
}

#[derive(Default)]
struct MockBackend {
    logits: Vec<f32>,
    calls: std::rc::Rc<std::cell::RefCell<BackendCalls>>,
}

impl MockBackend {
    fn sample(&self, filter: &TokenFilter) -> Result<MockToken, MockError> {
        self.calls.borrow_mut().filters.push(filter.clone());
        if let Some(token) = self.calls.borrow_mut().scripted_tokens.pop_front() {
            assert!(filter.allows(token), "scripted token {token} was masked");
            return Ok(MockToken(token));
        }
        let allowed = filter
            .allowed_mask_for(self.logits.len())
            .map_err(|_| MockError)?;
        self.logits
            .iter()
            .enumerate()
            .filter(|(id, _)| allowed.as_ref().is_none_or(|mask| mask[*id]))
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(id, _)| MockToken(id as u32))
            .ok_or(MockError)
    }
}
struct MockSession;

#[derive(Clone)]
struct MockToken(u32);

#[derive(Debug, thiserror::Error)]
#[error("mock backend failed")]
struct MockError;

impl oi_kit_inference_nn::ClassifiedError for MockError {
    fn failure_kind(&self) -> oi_kit_inference_core::BackendFailureKind {
        oi_kit_inference_core::BackendFailureKind::Other
    }
}

struct Complete;

impl Completion for Complete {
    type Error = MockError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        Ok(true)
    }

    fn wait(&self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl BoundedCompletion for Complete {
    fn wait_bounded(
        self,
        _policy: BoundedCompletionWait,
    ) -> Result<BoundedCompletionOutcome, Self::Error> {
        Ok(BoundedCompletionOutcome::Completed)
    }
}

impl TokenOutput for MockToken {
    type Error = MockError;

    fn token_id(&self) -> Result<u32, Self::Error> {
        Ok(self.0)
    }
}

impl BackendProvider for MockBackend {
    type Error = MockError;

    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor::new("portable-mock", "1")
    }

    fn devices(&self) -> Result<Vec<(DeviceDescriptor, DeviceCapabilities)>, Self::Error> {
        Ok(Vec::new())
    }
}

impl oi_kit_inference::api::TextSessionComposition for MockBackend {
    type Model = ();
    type Installed = MockSession;
    type Installer = MockSession;
}

impl oi_kit_inference_core::backend::ModelSessionInstaller<MockBackend> for MockSession {
    type Model = ();
    type Session = Self;

    fn install_session(_: &MockBackend, _: PreparedModel<()>) -> Result<Self, MockError> {
        Ok(MockSession)
    }
}

impl BackendSession<MockBackend> for MockSession {
    type PrefillInput = Vec<u32>;
    type DecodeInput = u32;
    type Output = u32;
    type Completion = Complete;

    fn capabilities(&self) -> SessionCapabilities {
        SessionCapabilities::default()
    }

    fn prefill(
        &mut self,
        _: &MockBackend,
        input: Self::PrefillInput,
    ) -> Result<Submission<Self::Output, Self::Completion>, MockError> {
        Ok(Submission {
            output: input.len() as u32,
            completion: Complete,
        })
    }

    fn decode(
        &mut self,
        _: &MockBackend,
        input: Self::DecodeInput,
    ) -> Result<Submission<Self::Output, Self::Completion>, MockError> {
        Ok(Submission {
            output: input + 1,
            completion: Complete,
        })
    }

    fn observe_output(
        &self,
        _: &MockBackend,
        output: &Self::Output,
    ) -> Result<ObservationSet, MockError> {
        let mut observations = ObservationSet::new();
        observations
            .insert(
                "mock.output",
                ObservationValue::Unsigned(u64::from(*output)),
            )
            .unwrap();
        Ok(observations)
    }
}

impl oi_kit_inference_core::TextSessionLifecycle<MockBackend> for MockSession {
    fn reset_session(
        &mut self,
        _: &MockBackend,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        Ok(())
    }

    fn synchronize_session(
        &self,
        _: &MockBackend,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        Ok(())
    }
}

impl oi_kit_inference_core::backend::CausalTextSession<MockBackend, Vec<u32>, MockToken, ()>
    for MockSession
{
}

impl oi_kit_inference_core::backend::TextOperationDriver<MockBackend> for MockSession {
    type Prompt = Vec<u32>;
    fn prepare_text_prompt(
        backend: &MockBackend,
        ids: Vec<u32>,
    ) -> Result<
        <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
        <MockBackend as BackendProvider>::Error,
    > {
        backend.calls.borrow_mut().prompts += 1;
        Ok(ids)
    }

    type TextGenerationState = ();

    fn start_text_generation(
        &self,
        backend: &MockBackend,
        config: TextGenerationConfig,
    ) -> Result<
        <Self as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::TextGenerationState,
        <MockBackend as BackendProvider>::Error,
    >{
        backend.calls.borrow_mut().configs.push(config);
        Ok(())
    }

    fn submit_specialized_text_operation(
        runtime: &mut ModelRuntime<MockBackend, MockSession>,
        input: oi_kit_inference_core::PendingTextInput<
            <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
            <MockBackend as TextGenerationBackend>::Token,
        >,
        decision: Option<&oi_kit_inference_core::TokenSamplingDecision<'_>>,
        _state: &mut <Self as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::TextGenerationState,
        _remaining_tokens: Option<usize>,
    ) -> Result<
        Submission<
            oi_kit_inference_core::TextOperationOutput<
                <MockSession as oi_kit_inference_core::backend::TextOperationDriver<MockBackend>>::Prompt,
                <MockBackend as TextGenerationBackend>::Token,
            >,
            <MockBackend as TextGenerationBackend>::TextCompletion,
        >,
        oi_kit_inference_core::TextOperationError<<MockBackend as oi_kit_inference_core::BackendProvider>::Error>,
    >{
        let decision =
            decision.ok_or(oi_kit_inference_core::TextOperationPolicyError::MissingDecision)?;
        let filter = decision.filter();
        if matches!(&input, oi_kit_inference_core::PendingTextInput::Continue) {
            return Err(
                oi_kit_inference_core::TextOperationPolicyError::UnsupportedContinuation.into(),
            );
        }
        let submission =
            || -> Result<Submission<<MockBackend as TextGenerationBackend>::Token, <MockBackend as TextGenerationBackend>::TextCompletion>, <MockBackend as oi_kit_inference_core::BackendProvider>::Error> {
                match input {
                    oi_kit_inference_core::PendingTextInput::Prefill(prompt) => {
                        let submission = runtime.prefill(prompt)?;
                        Ok(Submission {
                            output: runtime.backend().sample(filter)?,
                            completion: submission.completion,
                        })
                    }
                    oi_kit_inference_core::PendingTextInput::Decode(token) => {
                        let submission = runtime.decode(token.0)?;
                        Ok(Submission {
                            output: runtime.backend().sample(filter)?,
                            completion: submission.completion,
                        })
                    }
                    oi_kit_inference_core::PendingTextInput::Continue => {
                        unreachable!("continuation is rejected before causal submission")
                    }
                }
            };
        let submission =
            submission().map_err(oi_kit_inference_core::TextOperationError::Backend)?;
        Ok(Submission {
            output: oi_kit_inference_core::TextOperationOutput::Token(submission.output),
            completion: submission.completion,
        })
    }
}

impl oi_kit_inference_core::AutomaticPromptCacheSession<MockBackend> for MockSession {}

impl TextGenerationBackend for MockBackend {
    type InputTensor = u32;

    type Token = MockToken;

    type TextCompletion = Complete;
}

#[test]
#[ignore = "requires OI_KIT_INFERENCE_TOOL_CHECKPOINT; tokenizer/template only, no native backend"]
fn lfm_checkpoint_native_tool_activation_with_portable_backend() {
    use oi_kit_inference::api::{
        GenerationRequest, PreparedChatGenerationSettings, PreparedChatInput,
    };
    use oi_kit_inference::runtime::chat::{
        ChatTemplateRequest, ParallelToolCallPolicy, ToolChoice,
    };
    use oi_kit_inference_core::{FinishReason, SemanticEvent};
    use serde_json::json;

    let path = std::path::PathBuf::from(
        std::env::var("OI_KIT_INFERENCE_TOOL_CHECKPOINT")
            .or_else(|_| std::env::var("OI_KIT_INFERENCE_LFM2_TOOL_CHECKPOINT"))
            .unwrap(),
    );
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    let family = ModelKind::resolve_model_type(config["model_type"].as_str().unwrap()).unwrap();
    let start_text = match family {
        ModelKind::Lfm2 => "<|tool_call_start|>",
        ModelKind::Lfm3 => "<tool_call>",
        _ => panic!("the fixture requires an LFM text checkpoint"),
    };
    let mut tokenizer = ChatTokenizer::from_tokenizer(load_tokenizer(&path).unwrap());
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("tokenizer_config.json")).unwrap())
            .unwrap();
    tokenizer.set_template_kwargs(serde_json::Map::from_iter([(
        "bos_token".into(),
        metadata["bos_token"].clone(),
    )]));
    let start = tokenizer.token_to_id(start_text).unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let extent = oi_kit_inference_text::tokenizer::token_id_vocabulary(&tokenizer)
        .last_key_value()
        .map(|(&id, _)| id as usize + 1)
        .unwrap();
    let mut logits = vec![0.0; extent];
    // Make the decision to call a tool deterministic while exercising the
    // facade's real activation filter and all subsequent grammar masks.
    logits[start as usize] = 1.0;
    let backend = MockBackend {
        logits,
        ..Default::default()
    };
    let calls = backend.calls.clone();
    let runtime = ModelRuntime::install::<MockSession>(
        backend,
        PreparedModel::new((), SessionCapabilities::default()),
    )
    .unwrap();
    let mut model = LoadedModel::from_runtime(
        runtime,
        tokenizer,
        LoadedTextModelConfig {
            model_family: family,
            effective_model_type: family.canonical_name().into(),
            model_id: path.display().to_string(),
            chat_template: Some(
                std::fs::read_to_string(path.join("chat_template.jinja"))
                    .unwrap()
                    .into(),
            ),
            eos_token_ids: vec![eos],
            checkpoint_generation_config: None,
        },
    );
    let request = ChatTemplateRequest {
        messages: vec![json!({"role": "user", "content": "Look up value 7."})],
        tools: vec![json!({"type": "function", "function": {
            "name": "lookup",
            "parameters": {
                "type": "object", "properties": {"value": {"type": "integer", "enum": [7]}},
                "required": ["value"], "additionalProperties": false
            }
        }})],
        parallel_tool_calls: ParallelToolCallPolicy::Disabled,
        add_generation_prompt: true,
        ..Default::default()
    };
    let call = "<tool_call>\n<function=lookup>\n<parameter=value>\n7\n</parameter>\n</function>\n</tool_call>";
    let cases = if family == ModelKind::Lfm3 {
        vec![
            (Some(false), ToolChoice::Auto, call.to_owned(), "", "", true),
            (
                None,
                ToolChoice::Auto,
                "Check</think>Answer".to_owned(),
                "Check",
                "Answer",
                false,
            ),
            (
                None,
                ToolChoice::Auto,
                format!("Check</think>{call}"),
                "Check",
                "",
                true,
            ),
            (
                None,
                ToolChoice::Required,
                format!("Check</think>{call}"),
                "Check",
                "",
                true,
            ),
        ]
    } else {
        vec![(None, ToolChoice::Auto, String::new(), "", "", true)]
    };
    for (thinking, choice, script, reasoning, visible, expect_call) in cases {
        let prepared = model
            .prepare_chat(ChatTemplateRequest {
                enable_thinking: thinking,
                tool_choice: choice,
                ..request.clone()
            })
            .unwrap();
        if !script.is_empty() {
            calls.borrow_mut().scripted_tokens = model
                .tokenizer()
                .encode(format!("{script}<|im_end|>"), false)
                .unwrap()
                .get_ids()
                .iter()
                .copied()
                .collect();
        }
        let mut events = Vec::new();
        let output = model
            .session()
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::rendered_prompt(&prepared),
                settings: PreparedChatGenerationSettings {
                    overrides: GenerationConfigOverrides {
                        max_new_tokens: Some(64),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |event| events.push(event),
            })
            .unwrap();
        if expect_call && reasoning.is_empty() {
            assert_eq!(output.token_ids.first(), Some(&start));
        }
        assert!(matches!(
            output.finish_reason,
            FinishReason::GrammarComplete | FinishReason::StopSequence
        ));
        let mut actual_reasoning = String::new();
        let mut actual_visible = String::new();
        for event in &events {
            match event {
                SemanticEvent::ReasoningDelta(text) => actual_reasoning.push_str(text),
                SemanticEvent::TextDelta(text) => actual_visible.push_str(text),
                _ => {}
            }
        }
        assert_eq!(actual_reasoning, reasoning);
        assert_eq!(actual_visible, visible);
        let arguments = events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::ToolArgumentsDelta {
                    index: 0,
                    json_fragment,
                } => Some(json_fragment.as_str()),
                _ => None,
            })
            .collect::<String>();
        if expect_call {
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                json!({"value": 7})
            );
        } else {
            assert!(arguments.is_empty());
        }
        assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, SemanticEvent::ToolCallCompleted { name, .. } if name == "lookup"))
            .count(),
        usize::from(expect_call)
    );
        assert_eq!(
            events.last(),
            Some(&SemanticEvent::Finished {
                reason: output.finish_reason
            })
        );
    }
}

#[test]
fn qwen_tool_generation_stops_at_eos_or_the_requested_call_limit() {
    use oi_kit_inference::api::{
        GenerationRequest, PreparedChatGenerationSettings, PreparedChatInput,
    };
    use oi_kit_inference::runtime::chat::{
        ChatTemplateRequest, ParallelToolCallPolicy, ToolChoice,
    };
    use oi_kit_inference_core::{FinishReason, SemanticEvent};
    use serde_json::json;
    use std::num::NonZeroUsize;
    use tokenizers::{decoders::byte_level::ByteLevel, models::bpe::BPE};

    let vocabulary: tokenizers::models::bpe::Vocab = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, character)| (character.to_string(), id as u32))
        .collect();
    let mut tokenizer = Tokenizer::new(
        BPE::builder()
            .vocab_and_merges(vocabulary, Vec::new())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let call = |value| {
        format!(
            "<tool_call>\n{{\"name\":\"ping\",\"arguments\":{{\"value\":{value}}}}}\n</tool_call>"
        )
    };
    let first = call(1);
    let both = format!("{first}\n{}", call(2));
    let parallel = |limit: Option<usize>| ParallelToolCallPolicy::Enabled {
        max_calls: limit.and_then(NonZeroUsize::new),
    };
    for template in [
        include_str!("fixtures/chat_templates/qwen2.5-7b-instruct-acbd9653.jinja"),
        include_str!("fixtures/chat_templates/qwen3-0.6b-7e4ae267.jinja"),
    ] {
        for tool_choice in [ToolChoice::Auto, ToolChoice::Required] {
            for (policy, scripted, expected, count, reason) in [
                (
                    ParallelToolCallPolicy::Disabled,
                    &both,
                    &first,
                    1,
                    FinishReason::GrammarComplete,
                ),
                (
                    parallel(Some(1)),
                    &both,
                    &first,
                    1,
                    FinishReason::GrammarComplete,
                ),
                (
                    parallel(Some(2)),
                    &both,
                    &both,
                    2,
                    FinishReason::GrammarComplete,
                ),
                (
                    parallel(Some(3)),
                    &both,
                    &both,
                    2,
                    FinishReason::StopSequence,
                ),
                (parallel(None), &both, &both, 2, FinishReason::StopSequence),
                (
                    parallel(Some(2)),
                    &first,
                    &first,
                    1,
                    FinishReason::StopSequence,
                ),
            ] {
                let backend = MockBackend::default();
                let calls = backend.calls.clone();
                calls.borrow_mut().scripted_tokens = tokenizer
                    .encode(format!("{scripted}<|im_end|>"), false)
                    .unwrap()
                    .get_ids()
                    .iter()
                    .copied()
                    .collect();
                let mut model = LoadedModel::from_runtime(
                    ModelRuntime::install::<MockSession>(
                        backend,
                        PreparedModel::new((), SessionCapabilities::default()),
                    )
                    .unwrap(),
                    ChatTokenizer::from_tokenizer(tokenizer.clone()),
                    LoadedTextModelConfig {
                        model_family: ModelKind::Qwen2,
                        effective_model_type: "qwen2".into(),
                        model_id: "scripted-qwen-tools".into(),
                        chat_template: Some(template.into()),
                        eos_token_ids: vec![eos],
                        checkpoint_generation_config: None,
                    },
                );
                let prepared = model
                    .prepare_chat(ChatTemplateRequest {
                        messages: vec![json!({"role": "user", "content": "Ping twice."})],
                        tools: vec![json!({"type": "function", "function": {
                            "name": "ping",
                            "parameters": {"type": "object", "properties": {
                                "value": {"type": "integer"}
                            }, "required": ["value"], "additionalProperties": false}
                        }})],
                        tool_choice,
                        parallel_tool_calls: policy,
                        add_generation_prompt: true,
                        ..Default::default()
                    })
                    .unwrap();
                let mut events = Vec::new();
                let output = model
                    .session()
                    .generate(GenerationRequest {
                        output_mode: oi_kit_inference::api::OutputMode::Semantic,
                        control_handle: None,
                        input: PreparedChatInput::rendered_prompt(&prepared),
                        settings: PreparedChatGenerationSettings {
                            overrides: GenerationConfigOverrides {
                                max_new_tokens: Some(256),
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        caller_stop_sequences: &[],
                        cancellation: Default::default(),
                        on_event: |event| events.push(event),
                    })
                    .unwrap();
                let mut expected_tokens = tokenizer
                    .encode(expected.as_str(), false)
                    .unwrap()
                    .get_ids()
                    .to_vec();
                if reason == FinishReason::StopSequence {
                    expected_tokens.push(eos);
                }
                assert_eq!(output.token_ids, expected_tokens);
                assert_eq!(output.finish_reason, reason);
                assert_eq!(calls.borrow().filters.len(), expected_tokens.len());
                let starts: Vec<_> = events
                    .iter()
                    .filter_map(|event| match event {
                        SemanticEvent::ToolCallStart { index, name, .. } => {
                            Some((*index, name.as_str()))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    starts,
                    (0..count).map(|index| (index, "ping")).collect::<Vec<_>>()
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. }))
                        .count(),
                    count
                );
                assert!(!events
                    .iter()
                    .any(|event| matches!(event, SemanticEvent::TextDelta(_))));
                assert_eq!(events.last(), Some(&SemanticEvent::Finished { reason }));
            }
        }
    }
}

#[test]
fn tokenizer_and_text_inspection_are_available_without_mlx() {
    let directory = std::env::temp_dir().join(format!(
        "oi-kit-inference-portable-inspection-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("tokenizer.json"),
        br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1},"unk_token":"<unk>"}}"#,
    )
    .unwrap();
    std::fs::write(directory.join("config.json"), r#"{"model_type":"llama","hidden_size":2,"num_hidden_layers":1,"intermediate_size":2,"num_attention_heads":1,"rms_norm_eps":0.00001,"vocab_size":2}"#).unwrap();
    let tensors: &[(&str, &[usize])] = &[
        ("model.embed_tokens.weight", &[2, 2]),
        ("model.norm.weight", &[2]),
        ("model.layers.0.input_layernorm.weight", &[2]),
        ("model.layers.0.post_attention_layernorm.weight", &[2]),
        ("model.layers.0.self_attn.q_proj.weight", &[2, 2]),
        ("model.layers.0.self_attn.k_proj.weight", &[2, 2]),
        ("model.layers.0.self_attn.v_proj.weight", &[2, 2]),
        ("model.layers.0.self_attn.o_proj.weight", &[2, 2]),
        ("model.layers.0.mlp.gate_proj.weight", &[2, 2]),
        ("model.layers.0.mlp.up_proj.weight", &[2, 2]),
        ("model.layers.0.mlp.down_proj.weight", &[2, 2]),
    ];
    let mut offset = 0;
    let header = tensors.iter().map(|(name, shape)| {
        let length = shape.iter().product::<usize>() * 4;
        let value = serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset,offset+length]});
        offset += length;
        (name.to_string(), value)
    }).collect::<serde_json::Map<_,_>>();
    let header = serde_json::to_vec(&header).unwrap();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend_from_slice(&header);
    for _ in 0..offset / 4 {
        weights.extend_from_slice(&0.25f32.to_le_bytes());
    }
    std::fs::write(directory.join("model.safetensors"), weights).unwrap();
    assert_eq!(load_tokenizer(&directory).unwrap().get_vocab_size(false), 2);
    let artifact = oi_kit_inference::api::inspect_artifact(
        &oi_kit_inference::api::ArtifactSource::new(&directory),
    )
    .unwrap();
    let mut prepared =
        oi_kit_inference::api::PreparedTextModel::from_artifact(artifact, Default::default())
            .unwrap();
    let report = prepared.inspect(TextInspectionOptions::default());
    assert_eq!(report.tokenizer, InspectionReadiness::Ready);
    assert_eq!(report.chat_template, InspectionReadiness::Missing);
    assert_eq!(report.requested_load, InspectionReadiness::Unverified);
    assert!(!report.is_loadable());

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn portable_snapshot_checks_exact_membership_and_truncated_payloads() {
    let directory = tempfile::tempdir().unwrap();
    let write_shard = |member: &str, tensor: &str| {
        let header = serde_json::to_vec(&serde_json::json!({tensor: {
            "dtype":"F32", "shape":[1], "data_offsets":[0,4]
        }}))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        std::fs::write(directory.path().join(member), bytes).unwrap();
    };
    let first = "model-00001-of-00002.safetensors";
    let second = "model-00002-of-00002.safetensors";
    let index = directory.path().join("model.safetensors.index.json");
    std::fs::write(
        &index,
        serde_json::json!({"weight_map":{"a":first,"b":second}}).to_string(),
    )
    .unwrap();
    write_shard(first, "a");
    assert!(oi_kit_inference::api::inspect_safetensors_snapshot(directory.path()).is_err());
    write_shard(second, "b");
    let snapshot = oi_kit_inference::api::inspect_safetensors_snapshot(directory.path()).unwrap();
    assert!(snapshot.tensor("a").is_some());
    assert!(snapshot.tensor("b").is_some());
    std::fs::write(
        &index,
        serde_json::json!({"weight_map":{"a":second,"b":first}}).to_string(),
    )
    .unwrap();
    assert!(oi_kit_inference::api::inspect_safetensors_snapshot(directory.path()).is_err());
    std::fs::write(
        &index,
        serde_json::json!({"weight_map":{"a":first,"b":second}}).to_string(),
    )
    .unwrap();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(directory.path().join(second))
        .unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    assert!(oi_kit_inference::api::inspect_safetensors_snapshot(directory.path()).is_err());
}

fn sparse_vocabulary_model(logits: Vec<f32>) -> LoadedModel<MockBackend, MockSession> {
    sparse_vocabulary_model_with_backend(
        MockBackend {
            logits,
            ..Default::default()
        },
        None,
    )
}

fn sparse_vocabulary_model_with_backend(
    backend: MockBackend,
    checkpoint_generation_config: Option<
        oi_kit_inference_core::generation::CheckpointGenerationConfig,
    >,
) -> LoadedModel<MockBackend, MockSession> {
    let words = WordLevel::builder()
        .vocab(
            [
                ("[UNK]".to_owned(), 0),
                ("a".into(), 2),
                ("<|im_end|>".into(), 5),
            ]
            .into_iter()
            .collect(),
        )
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    LoadedModel::from_runtime(
        ModelRuntime::install::<MockSession>(
            backend,
            PreparedModel::new((), SessionCapabilities::default()),
        )
        .unwrap(),
        ChatTokenizer::from_tokenizer(tokenizer),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "sparse-vocabulary".into(),
            chat_template: Some(
                include_str!("fixtures/chat_templates/qwen2.5-7b-instruct-acbd9653.jinja").into(),
            ),
            eos_token_ids: vec![5],
            checkpoint_generation_config,
        },
    )
}

#[test]
fn ordinary_and_semantic_generation_exclude_holes_and_padded_logits() {
    use oi_kit_inference::api::{
        GenerationRequest, PreparedChatGenerationSettings, PreparedChatInput,
    };
    use oi_kit_inference::runtime::chat::ChatTemplateRequest;
    for (logits, expected) in [
        (vec![0.0, 100.0, 10.0, 200.0, 300.0, 1.0, 400.0, 500.0], 2),
        // A shorter output prefix still intersects the sparse tokenizer domain.
        (vec![0.0, 100.0, 10.0], 2),
        // A mapped EOS remains eligible despite larger invalid logits.
        (vec![0.0, 100.0, 1.0, 200.0, 300.0, 10.0, 400.0], 5),
    ] {
        let mut model = sparse_vocabulary_model(logits);
        let overrides = GenerationConfigOverrides {
            max_new_tokens: Some(2),
            ..Default::default()
        };
        let config = TextGenerationConfig::new(model.resolve_generation_config(overrides).unwrap());
        let ordinary: Vec<_> = model
            .generate_tokens(vec![2], config)
            .unwrap()
            .map(|token| token.unwrap().token_id().unwrap())
            .collect();
        assert_eq!(ordinary, [expected, expected]);
        let chat = model
            .prepare_chat(ChatTemplateRequest {
                messages: vec![serde_json::json!({"role": "user", "content": "a"})],
                add_generation_prompt: true,
                ..Default::default()
            })
            .unwrap();
        let semantic = model
            .session()
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::rendered_prompt(&chat),
                settings: PreparedChatGenerationSettings {
                    overrides,
                    seed: 0,
                    ..Default::default()
                },
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            })
            .unwrap();
        if expected == 5 {
            assert_eq!(semantic.token_ids, [5]);
            // The Qwen parser also recognizes this EOS spelling as a profile stop.
            assert_eq!(
                semantic.finish_reason,
                oi_kit_inference_core::FinishReason::StopSequence
            );
        } else {
            assert_eq!(semantic.token_ids, [expected, expected]);
        }
    }
}

#[test]
fn ordinary_generation_fails_if_no_mapped_id_is_executable() {
    let words = WordLevel::builder()
        .vocab([("a".to_owned(), 4)].into_iter().collect())
        .build()
        .unwrap();
    let mut model = LoadedModel::from_runtime(
        ModelRuntime::install::<MockSession>(
            MockBackend {
                logits: vec![100.0, 200.0],
                ..Default::default()
            },
            PreparedModel::new((), SessionCapabilities::default()),
        )
        .unwrap(),
        ChatTokenizer::from_tokenizer(Tokenizer::new(words)),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "empty-intersection".into(),
            chat_template: None,
            eos_token_ids: vec![],
            checkpoint_generation_config: None,
        },
    );
    let config =
        TextGenerationConfig::new(model.resolve_generation_config(Default::default()).unwrap());
    assert!(model
        .generate_tokens(vec![0], config)
        .unwrap()
        .next()
        .unwrap()
        .is_err());
}
