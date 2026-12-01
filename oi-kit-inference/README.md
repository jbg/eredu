# oi-kit-inference

oi-kit-inference loads and runs supported text, multimodal, and realtime speech models.
The `oi-kit-inference` crate is its main application API, covering model inspection,
loading, planning, chat preparation, generation, and telemetry. The default
features include the MLX execution implementation.

Use the [model support guide](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/model-support.md) to check supported model
families, checkpoint formats, modalities, and execution capabilities.

## Features

- SafeTensors model directories and sharded GGUF checkpoints.
- Tokenization, chat templates, reasoning events, and constrained native tool
  calls.
- Text, image, video, audio, and realtime codec-token inputs for supported
  architectures.
- Greedy and stochastic generation plus embedded or external speculative
  decoding.
- Load-time quantization and bounded weight, cache, and prompt-cache residency.
- Tensor, pipeline, and expert parallel execution where supported.
- Portable inspection, automatic execution planning, admission, and telemetry
  schemas.

The portable build includes tokenizer and chat metadata plus facade-owned
generation orchestration. Portable architecture, artifact, planning,
generation, media, and scheduling contracts are imported from their owning
crates; the facade does not duplicate those types at its root or under `api`.

## Loading a model

`LoadedModel<B, S>` is the canonical model API. It owns one backend session with
tokenizer, EOS, generation-default, and chat-template metadata. Pass a concrete
backend factory to infer the backend and installed session types. The same API works with mock backends:

```rust,no_run
# #[cfg(feature = "mlx")]
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use oi_kit_inference::api::LoadedModel;
use oi_kit_inference_core::{DevicePlan, ExecutionPlan};
use oi_kit_inference::backends::MlxBackendFactory;

let device = DevicePlan::new("mlx", "cpu:0")?;
let plan = ExecutionPlan::fully_resident(device);
let factory = MlxBackendFactory::default();
let planned = LoadedModel::load_execution_plan(&factory, "/path/to/model", &plan, None)?;
let (mut model, drafting) = planned.into_parts();
# Ok::<(), Box<dyn std::error::Error>>(())
# }
# #[cfg(not(feature = "mlx"))]
# fn main() {}
```

For Candle, enable the `candle` Cargo feature and pass
`oi_kit_inference::backends::CandleBackendFactory::for_device(&device)?`, where
`device` is a `DevicePlan::new("candle", "cpu:0")?`. Use the same device in
`ExecutionPlan::fully_resident(device)`. On supported hosts,
`candle-metal` and `candle-cuda` enable indexed `metal:N` and `cuda:N` plans.

Model-family architecture modules are owned by `oi-kit-inference-architectures`.
Reusable MLX tensors, operators, cache storage, and streams live in
`oi-kit-inference-backend-mlx`. The portable facade composes model families with the
chosen backend. The `oi_kit_inference::backends` module exposes the enabled factories,
and `oi_kit_inference::api` supplies the generic model and session types.

Use `LoadedModel::load_execution_plan` or `LoadedModel::plan_and_load` for
portable plan-to-backend realization. These entry points return
`PlannedModel<B, S, RealizedDrafting<D>>`, which owns the target and its
realized drafting source. Automatic
planning retains an artifact inspection for
`PreparedTextModel::from_artifact`; its `select_execution_plan` result supports
inspection and consuming `load()` without rediscovery. Prepared-chat requests, controlled
generation sessions, snapshots, and branches keep their backend parameter too.
Low-level token generation returns `B::Token`; use `oi_kit_inference_core::TokenOutput` to
obtain its vocabulary ID.

Applications can supply their own builtin or custom Jinja chat template through
`TextModelOptions`:

```rust,ignore
use oi_kit_inference::api::TextModelOptions;

let text_options = TextModelOptions {
    chat_template: Some(application_template.into()),
};
let planned = LoadedModel::load_execution_plan_with_text_options(
    &factory, "/path/to/model", &plan, text_options,
)?;
```

The same options are accepted by `plan_and_load_with_text_options`,
`load_with_text_options`, and `PreparedTextModel::from_artifact`. For preflight,
use `api::inspect_artifact(&ArtifactSource::new(path))`, prepare text once, then
select the execution plan, inspect the retained selection, and consume it with
`load()`. `ArtifactSource::with_projector(CompanionSelection::Explicit(path))`
selects a projector directly without sibling discovery. Portable
`api::inspect_safetensors_snapshot` validates complete shard headers and exact
index membership without MLX.
Templates may be a single Jinja string or an `oi_kit_inference_text::tokenizer::ModelChatTemplate::Named`
collection. The override takes precedence over checkpoint templates and retains
the checkpoint's tokenizer variables, EOS ids, and generation defaults.
`model.set_chat_template(Some(template))` replaces the template for subsequent
preparation; already prepared chats keep their prompt and protocol metadata.

With default text options, loading uses checkpoint templates. When the
checkpoint provides no template, loading still succeeds, raw
token generation remains available, and `prepare_chat` returns
`TextModelError::MissingChatTemplate`. This applies to every model family,
including Gemma 4; oi-kit-inference does not supply implicit templates.
Supply an explicit template before preparing chat. Calling
`set_chat_template(None)` disables chat preparation without selecting a fallback.
Custom templates use the same rendering and protocol checks as checkpoint
templates; supplying one does not by itself enable native tools or reasoning.

`prepare_chat_input` accepts typed conversation content and historical tool calls,
prepares the backend input, and returns separate text-token, media-position and
total model-position counts. Images use decoded `oi_kit_inference_core::RgbImage` buffers:

```rust,ignore
use oi_kit_inference::api::{ChatInputRequest, ChatMessage, ChatPart, ChatPreparationOptions};

let prepared = model.prepare_chat_input(ChatInputRequest {
    messages: vec![ChatMessage::User(vec![
        ChatPart::Text("Describe this image: ".into()),
        ChatPart::Image(rgb_image),
    ])],
    options: ChatPreparationOptions {
        add_generation_prompt: true,
        ..Default::default()
    },
    ..Default::default()
})?;
let input_positions = prepared.count().model_positions;
let (chat, payload) = prepared.into_parts();
let input = payload.into_input(&model, &chat)?;
// Supply `input` to an ordinary or speculative prepared-generation request.
```

`prepare_typed_chat` exposes rendered semantic/tool support before
`materialize_chat_input` allocates the media prompt. Text-only backends use
`prepare_chat_text_input`. Content concatenates without a separator by default;
set `ChatContentFormat::String { separator: "\n".into() }` when adapting histories
that join parts with newlines. `ChatToolCall::from_json_arguments` parses
serialized historical function arguments into an object, and selected format
profiles choose their supported template representation. For controlled or
observed execution, pass the owned request to `prepare_observed_chat_input` or
`prepare_intervened_chat_input` instead of splitting it. Image decoding remains
caller policy.

Both typed preparation and `prepare_chat` automatically normalize tool names.
Pass original application names in declarations, historical calls and named tool
results, including names such as `extension.search`. oi-kit-inference preserves names the
selected protocol accepts and assigns deterministic, collision-free aliases to
the others. LFM2 also normalizes non-identifier names and Python keywords.
Public semantic `ToolCallStart` events restore the exact original names for
application dispatch. Arguments, schemas, descriptions, call IDs and ordinary
text are not rewritten. Rendered prompts and literal token/text output contain
the actual wire names. Duplicate declarations and missing, empty or non-string
names are rejected. When an unrecognized tool protocol requires name rewriting,
preparation returns `TextModelError::ToolNames` with an unsupported-dialect error
rather than guessing its restrictions.

For templates without recognized semantic support, use `session.generate(request)`
with a `GenerationRequest` selecting `OutputMode::Text`. The session retains its
drafting resources and defaults, so ordinary, embedded and external drafting use
one call and result. Events are literal `TextDelta` and `Finished`; timing is
available through `output.timing().time_to_first_token()`.
Inspect `prepared.text_generation_support()` for admission: native tool
declarations and required calls are rejected, and explicit thinking requires
`allow_unparsed_reasoning`. Emulated tools can use ordinary prompt text.

Realtime models use `oi_kit_inference::api::realtime::prepare_realtime_model` for shared
Moshi/PersonaPlex and VoiceChat artifact discovery and retained preparation.
`prepare_realtime` checks the requested categorical or PCM protocol and selects
resources before native allocation; `bind_realtime` binds that exact
selection. Categorical execution uses `RealtimeSessionScheduler`; PCM speech
returns a host-only session with controlled advancement and an iterator over the
same scheduler. Completed transitions commit before host output is delivered.

## Cargo features

The portable facade and MLX support Rust 1.89 or newer. The `candle`,
`candle-metal` and `candle-cuda` features require Rust 1.94 or newer.

- `mlx`: the MLX execution backend; enabled by default.
- `candle`: the unoptimised CPU backend for validating the shared backend contract.
- `candle-metal` and `candle-cuda`: Metal or CUDA execution for Candle.
- `metal`: Metal execution with Accelerate on Apple platforms; enabled by
  default and effective only with `mlx`.
- `cuda`: CUDA execution on supported Linux and Windows hosts; effective only
  with `mlx` and mutually exclusive with `metal`.
- `image`: image and video preprocessing and conversion in an enabled backend.
- `audio`: audio preprocessing and conversion in an enabled backend.
- `nccl`: NCCL distributed support; effective only with `mlx` and CUDA.
- `onig`: Oniguruma tokenizer regular expressions; enabled by default.
- `esaxx_fast`: fast SentencePiece-compatible tokenization; enabled by
  default.

Portable tokenization always includes the pure-Rust `fancy-regex` engine.

## Execution model

A backend is selected for an entire model session. The session owns its
executable, cache, processor state, queues, and optional distributed context.
Prefill, decode, multimodal preparation, speculative generation, realtime
execution, capability reporting, and admission are exposed through explicit
backend traits.

Submitted work carries an exact completion object. Generation and scheduler
APIs retain in-flight resources until completion, including after cancellation.
This preserves cache transactions and prevents early release of backend-owned
values.

## Documentation

- [Model loading, quantization, and memory](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/model-loading.md)
- [Backend architecture](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/backend-architecture.md)
- [Speculative decoding and MTP](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/speculative-decoding.md)
- [Native tool calling](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/tool-calling.md)
- [Parallel execution](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/parallel-execution.md)
- [MLX backend and platform setup](https://github.com/aaif-goose/oi-kit-inference/blob/main/oi-kit-inference-backend-mlx/doc/README.md)
- [oi-kit-inference CLI](https://github.com/aaif-goose/oi-kit-inference/blob/main/oi-kit-inference-cli/README.md)

## License

Licensed under either Apache-2.0 or MIT.
