use super::*;
use oi_kit_inference_core::{BackendFailure, BackendFailureKind};
use std::error::Error as _;
use std::{cell::Cell, cell::RefCell, io, rc::Rc};

/// Deliberately retains request history and pending work across facade calls.
#[derive(Default)]
struct State {
    pending: RefCell<Option<oi_kit_inference_core::SubmissionLease>>,
    poison: Cell<bool>,
    fail_wait: Cell<bool>,
    fail_reset: Cell<bool>,
    waits: Cell<usize>,
    resets: Cell<usize>,
    loads: Cell<usize>,
    drops: Cell<usize>,
}

impl State {
    fn settle(&self) -> io::Result<()> {
        if self.fail_wait.get() || self.poison.get() {
            self.poison.set(true);
            return Err(io::Error::other("unresolved work"));
        }
        self.pending.borrow_mut().take();
        Ok(())
    }
}

struct StatefulBackend(Rc<State>);
struct Session {
    state: Rc<State>,
    authority: oi_kit_inference_core::SessionAuthority,
    history: Vec<u32>,
}

impl Drop for Session {
    fn drop(&mut self) {
        // The host fixture can tear down its synthetic work synchronously.
        self.state.pending.borrow_mut().take();
        self.state.drops.set(self.state.drops.get() + 1);
    }
}

struct Pending(Rc<State>);
#[derive(Clone)]
struct Token(u32);
impl TokenOutput for Token {
    type Error = io::Error;
    fn token_id(&self) -> io::Result<u32> {
        Ok(self.0)
    }
}

impl Completion for Pending {
    type Error = io::Error;
    fn is_complete(&self) -> io::Result<bool> {
        Ok(self.0.pending.borrow().is_none())
    }
    fn wait(&self) -> io::Result<()> {
        self.0.waits.set(self.0.waits.get() + 1);
        self.0.settle()
    }
}

impl BackendProvider for StatefulBackend {
    type Error = io::Error;
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor::new("stateful-host", "1")
    }
    fn devices(&self) -> io::Result<Vec<(DeviceDescriptor, DeviceCapabilities)>> {
        Ok(vec![])
    }
}

impl oi_kit_inference_core::backend::ModelSessionInstaller<StatefulBackend> for Session {
    type Model = ();
    type Session = Self;

    fn install_session(backend: &StatefulBackend, _: PreparedModel<()>) -> Result<Self, io::Error> {
        backend.0.loads.set(backend.0.loads.get() + 1);
        Ok(Session {
            state: backend.0.clone(),
            authority: Default::default(),
            history: vec![],
        })
    }
}

impl BackendSession<StatefulBackend> for Session {
    type PrefillInput = Vec<u32>;
    type DecodeInput = u32;
    type Output = Token;
    type Completion = Pending;
    fn capabilities(&self) -> SessionCapabilities {
        SessionCapabilities::default()
    }
    fn prefill(
        &mut self,
        _: &StatefulBackend,
        input: Vec<u32>,
    ) -> io::Result<Submission<Token, Pending>> {
        if self.state.poison.get() {
            return Err(io::Error::other("poisoned session"));
        }
        let lease = self
            .authority
            .begin_submission()
            .map_err(io::Error::other)?;
        self.state.pending.replace(Some(lease));
        self.history.extend(input);
        Ok(Submission {
            output: Token(self.history.len() as u32 % 4),
            completion: Pending(self.state.clone()),
        })
    }
    fn decode(
        &mut self,
        backend: &StatefulBackend,
        input: u32,
    ) -> io::Result<Submission<Token, Pending>> {
        self.prefill(backend, vec![input])
    }
    fn observe_output(&self, _: &StatefulBackend, _: &Token) -> io::Result<ObservationSet> {
        Ok(ObservationSet::new())
    }
}

impl oi_kit_inference_core::TextSessionLifecycle<StatefulBackend> for Session {
    fn reset_session(&mut self, _: &StatefulBackend) -> Result<(), BackendFailure> {
        self.authority.require_idle()?;
        if self.state.fail_reset.get() {
            return Err(BackendFailure::new(
                BackendFailureKind::Other,
                io::Error::other("reset failed"),
            ));
        }
        self.history.clear();
        self.state.resets.set(self.state.resets.get() + 1);
        Ok(())
    }
    fn synchronize_session(&self, _: &StatefulBackend) -> Result<(), BackendFailure> {
        self.state
            .settle()
            .map_err(|error| BackendFailure::new(BackendFailureKind::InvalidSession, error))?;
        self.authority.require_idle().map_err(Into::into)
    }
}

impl oi_kit_inference_core::backend::CausalTextSession<StatefulBackend, Vec<u32>, Token, ()>
    for Session
{
    fn submit_causal_prefill(
        &mut self,
        backend: &StatefulBackend,
        prompt: Vec<u32>,
        _: Option<oi_kit_inference_core::capture::CaptureTokenDomain<'_>>,
        _: &mut (),
    ) -> Result<
        oi_kit_inference_core::backend::SessionSubmission<StatefulBackend, Self>,
        oi_kit_inference_core::TextOperationError<io::Error>,
    > {
        self.prefill(backend, prompt)
            .map_err(oi_kit_inference_core::TextOperationError::Backend)
    }

    fn submit_causal_decode(
        &mut self,
        backend: &StatefulBackend,
        token: Token,
        _: Option<oi_kit_inference_core::capture::CaptureTokenDomain<'_>>,
        _: &mut (),
    ) -> Result<
        oi_kit_inference_core::backend::SessionSubmission<StatefulBackend, Self>,
        oi_kit_inference_core::TextOperationError<io::Error>,
    > {
        self.decode(backend, token.0)
            .map_err(oi_kit_inference_core::TextOperationError::Backend)
    }
}

impl oi_kit_inference_core::backend::TextOperationDriver<StatefulBackend> for Session {
    type Prompt = Vec<u32>;
    fn prepare_text_prompt(_: &StatefulBackend, prompt: Vec<u32>) -> io::Result<Vec<u32>> {
        Ok(prompt)
    }

    type TextGenerationState = ();

    fn start_text_generation(
        &self,
        _: &StatefulBackend,
        _: TextGenerationConfig,
    ) -> io::Result<()> {
        Ok(())
    }

    fn sample_causal_submission(
        &self,
        _: &StatefulBackend,
        submission: oi_kit_inference_core::backend::SessionSubmission<StatefulBackend, Self>,
        _: &oi_kit_inference_core::TokenFilter,
        _: &mut (),
    ) -> Result<Submission<Token, Pending>, oi_kit_inference_core::TextOperationError<io::Error>>
    {
        Ok(submission)
    }

    fn text_operation_kind(
        _: &ModelRuntime<StatefulBackend, Session>,
        _: &oi_kit_inference_core::PendingTextInput<
            <Session as oi_kit_inference_core::backend::TextOperationDriver<StatefulBackend>>::Prompt,
            <StatefulBackend as TextGenerationBackend>::Token,
        >,
        _: &<Self as oi_kit_inference_core::backend::TextOperationDriver<StatefulBackend>>::TextGenerationState,
    ) -> oi_kit_inference_core::TextOperationKind {
        oi_kit_inference_core::TextOperationKind::CausalDecision
    }
}

impl oi_kit_inference_core::AutomaticPromptCacheSession<StatefulBackend> for Session {}

impl TextGenerationBackend for StatefulBackend {
    type InputTensor = u32;

    type Token = Token;

    type TextCompletion = Pending;
}

fn model() -> (LoadedModel<StatefulBackend, Session>, Rc<State>) {
    let state = Rc::new(State::default());
    let vocabulary = ["[UNK]", "a", "b", "c"]
        .into_iter()
        .enumerate()
        .map(|(id, word)| (word.to_owned(), id as u32))
        .collect();
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocabulary)
            .unk_token("[UNK]".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    let model = LoadedModel::from_runtime(
        ModelRuntime::install::<Session>(
            StatefulBackend(state.clone()),
            PreparedModel::new((), SessionCapabilities::default()),
        )
        .unwrap(),
        ChatTokenizer::from_tokenizer(tokenizer),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen2,
            effective_model_type: "qwen2".into(),
            model_id: "lifecycle-host".into(),
            chat_template: Some(
                include_str!("../fixtures/chat_templates/qwen2.5-7b-instruct-acbd9653.jinja")
                    .into(),
            ),
            eos_token_ids: vec![4],
            checkpoint_generation_config: None,
        },
    );
    (model, state)
}

// These helpers have exactly the bound generic application code already uses.
fn fresh_request<
    B: TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
>(
    model: &mut LoadedModel<B, S>,
) -> Vec<u32> {
    model.reset().unwrap();
    let config = model
        .resolve_generation_config(GenerationConfigOverrides {
            max_new_tokens: Some(2),
            ..Default::default()
        })
        .unwrap();
    model
        .generate_tokens(vec![0], TextGenerationConfig::new(config))
        .unwrap()
        .map(|token| token.unwrap().token_id().unwrap())
        .collect()
}

fn evict<
    B: TextGenerationBackend,
    S: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>,
>(
    model: LoadedModel<B, S>,
) -> Result<(), BackendFailure> {
    model.synchronize()?;
    drop(model);
    Ok(())
}

#[test]
fn reset_restores_fresh_requests_without_reloading_and_synchronize_preserves_state() {
    let (mut model, state) = model();
    let original = fresh_request(&mut model);
    assert_eq!(original, vec![1, 2]);
    model.synchronize().unwrap();
    let config = model
        .resolve_generation_config(GenerationConfigOverrides {
            max_new_tokens: Some(1),
            ..Default::default()
        })
        .unwrap();
    let continued = model
        .generate_tokens(vec![0], TextGenerationConfig::new(config))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(continued.token_id().unwrap(), 3);
    assert_eq!(fresh_request(&mut model), original);
    model.reset().unwrap();
    model.reset().unwrap();
    assert_eq!(model.model_id(), "lifecycle-host");
    assert_eq!(state.loads.get(), 1);
    evict(model).unwrap();
    assert_eq!(state.drops.get(), 1);
}

#[test]
fn yielded_token_is_settled_before_abandonment_reuse_or_eviction() {
    let (mut model, state) = model();
    let config = model.resolve_generation_config(Default::default()).unwrap();
    let mut generation = model
        .generate_tokens(vec![0], TextGenerationConfig::new(config))
        .unwrap();
    assert_eq!(generation.next().unwrap().unwrap().token_id().unwrap(), 1);
    assert!(state.pending.borrow().is_none());
    assert_eq!(state.waits.get(), 1);
    drop(generation);
    assert!(state.pending.borrow().is_none());
    assert_eq!(state.waits.get(), 1);
    model.synchronize().unwrap();
    assert_eq!(fresh_request(&mut model), vec![1, 2]);
    evict(model).unwrap();
    assert_eq!(state.drops.get(), 1);
}

#[test]
fn cancellation_settles_and_allows_a_fresh_generic_request() {
    use oi_kit_inference::api::{
        GenerationRequest, PreparedChatGenerationSettings, PreparedChatInput,
    };
    use oi_kit_inference::runtime::chat::ChatTemplateRequest;
    use oi_kit_inference_core::{FinishReason, GenerationCancellationToken};

    for pre_cancel in [false, true] {
        let (mut model, state) = model();
        let chat = model
            .prepare_chat(ChatTemplateRequest {
                messages: vec![serde_json::json!({"role": "user", "content": "a"})],
                add_generation_prompt: true,
                ..Default::default()
            })
            .unwrap();
        let cancellation = GenerationCancellationToken::new();
        if pre_cancel {
            cancellation.cancel();
        }
        let cancel_on_event = cancellation.clone();
        let output = model
            .session()
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::RenderedPrompt(&chat),
                settings: PreparedChatGenerationSettings::default(),
                caller_stop_sequences: &[],
                cancellation,
                on_event: move |_| cancel_on_event.cancel(),
            })
            .unwrap();
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
        assert_eq!(output.token_ids.len(), usize::from(!pre_cancel));
        model.synchronize().unwrap();
        assert!(state.pending.borrow().is_none());
        assert_eq!(fresh_request(&mut model), vec![1, 2]);
    }
}

#[test]
fn failed_generation_wait_retains_authority_until_safe_teardown() {
    let (mut model, state) = model();
    let config = model.resolve_generation_config(Default::default()).unwrap();
    let mut generation = model
        .generate_tokens(vec![0], TextGenerationConfig::new(config))
        .unwrap();
    state.fail_wait.set(true);
    let error = generation
        .next()
        .unwrap()
        .err()
        .expect("completion failure must prevent token delivery");
    assert_eq!(error.source().unwrap().to_string(), "unresolved work");
    assert!(state.pending.borrow().is_some());
    assert_eq!(state.waits.get(), 1);
    assert!(generation.synchronize().is_err());
    assert!(generation.next().is_none());
    drop(generation);
    assert!(state.pending.borrow().is_some());
    for error in [model.synchronize().unwrap_err(), model.reset().unwrap_err()] {
        assert_eq!(error.kind(), BackendFailureKind::InvalidSession);
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.to_string(), "unresolved work");
    }
    assert_eq!(state.resets.get(), 0);
    // Clearing the synthetic observation fault does not clear a poisoned session.
    state.fail_wait.set(false);
    assert!(model.synchronize().is_err());
    assert!(state.pending.borrow().is_some());
    drop(model);
    assert_eq!(state.drops.get(), 1);
    assert!(state.pending.borrow().is_none());
}

#[test]
fn reset_failure_reaches_the_generic_caller() {
    let (mut model, state) = model();
    state.fail_reset.set(true);
    let error = model.reset().unwrap_err();
    assert_eq!(error.kind(), BackendFailureKind::Other);
    assert_eq!(error.source().unwrap().to_string(), "reset failed");
    assert_eq!(state.resets.get(), 0);
}

#[test]
fn iterator_synchronize_failure_closes_generation_and_fences_poisoned_session() {
    let (mut model, state) = model();
    let config = model.resolve_generation_config(Default::default()).unwrap();
    let mut generation = model
        .generate_tokens(vec![0], TextGenerationConfig::new(config))
        .unwrap();
    generation.next().unwrap().unwrap();
    assert!(state.pending.borrow().is_none());
    state.fail_wait.set(true);
    let error = generation.synchronize().unwrap_err();
    assert_eq!(error.source().unwrap().to_string(), "unresolved work");
    assert!(generation.next().is_none());
    assert!(state.pending.borrow().is_none());
    assert_eq!(state.waits.get(), 1);
    drop(generation);
    assert!(model.synchronize().is_err());
    assert!(model.reset().is_err());
    assert_eq!(state.resets.get(), 0);
    drop(model);
    assert!(state.pending.borrow().is_none());
}
