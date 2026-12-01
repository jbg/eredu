# oi-kit-inference

oi-kit-inference is a Rust runtime for local language models. It loads supported
Hugging Face-style SafeTensors repositories and GGUF checkpoints, prepares
tokenizers and chat templates, and provides one API for text, multimodal, and
realtime speech models.

The `oi-kit-inference` crate provides the application-facing operations. Its default
backend is built on [MLX](https://github.com/ml-explore/mlx), with Metal support on Apple silicon
and CPU or CUDA support on x86-64 Linux and Windows. The optional Candle backend
runs on CPU and supports Metal on macOS through the same application API.
It is unoptimised and serves primarily to validate the shared backend contract.
Artifact inspection, planning, scheduling, and generation remain backend-neutral.

oi-kit-inference is independent of Apple and is not an official MLX project.

## What it provides

- Local model loading from SafeTensors directories and sharded GGUF files.
- Text, image, video, audio, and realtime codec-token inputs for supported
  architectures.
- Tokenization, chat templates, reasoning events, constrained native tool
  calls, and streaming generation.
- Greedy and stochastic sampling plus embedded or external speculative
  decoding.
- Load-time quantization and bounded weight, cache, and prompt-cache residency.
- Automatic execution planning, admission, telemetry, and supported tensor,
  pipeline, and expert parallel execution.

See [model and checkpoint support](doc/model-support.md) for the current family,
format, modality, and execution matrix.

## Quick start

The portable facade and its default MLX backend require Rust 1.89 or newer.
Enabling Candle requires Rust 1.94 or newer, including for CPU-only builds.

The registry dependency for the initial release is:

```toml
[dependencies]
oi-kit-inference = "0.1"
```

For CLI installation, select the [registry instructions for your platform and backend](oi-kit-inference-cli/README.md#install-from-cratesio).
To run a supported model from this workspace:

```sh
cargo run --release -p oi-kit-inference-cli -- \
  --model /path/to/model \
  "Write a Rust function that adds two integers."
```

The CLI defaults to `gpu:0` when the build includes CUDA or Apple MLX, and to
`cpu` for CPU-only MLX builds on Linux and Windows. Pass `--device cpu` or
`--device gpu:N` to override that selection.

The CLI accepts local model directories, GGUF files, and model identifiers
already present in the local Hugging Face cache. It does not download models.
See the [CLI guide](oi-kit-inference-cli/README.md) for automatic
planning, quantization, residency, speculative generation, and tool calling.

## Workspace crates

Applications combine facade-owned operations from `oi-kit-inference` with portable values
from their owning crates, usually `oi-kit-inference-core` and `oi-kit-inference-architectures`.
Implementation crates remain specialized dependencies.

| Crate | Role |
| --- | --- |
| [`oi-kit-inference`](oi-kit-inference/) | Main model loading, generation, chat, multimodal, realtime, and planning API |
| [`oi-kit-inference-recommendation`](oi-kit-inference-recommendation/) | Revision-pinned discovery, benchmark attribution, catalogue tooling, and memory-aware recommendation policy |
| [`oi-kit-inference-cli`](oi-kit-inference-cli/) | Command-line model runner built on oi-kit-inference |
| [`oi-kit-inference-core`](oi-kit-inference-core/) | Backend-neutral contracts, artifact inspection, planning, validation, and portable schemas |
| [`oi-kit-inference-media`](oi-kit-inference-media/) | Optional backend-neutral host audio, image, and video processing |
| [`oi-kit-inference-runtime`](oi-kit-inference-runtime/) | Backend-neutral execution, scheduling, cache I/O, and weight and cache residency orchestration |
| [`oi-kit-inference-architectures`](oi-kit-inference-architectures/) | Model-family configuration, checkpoint schemas, parameter topology, and backend-neutral execution |
| [`oi-kit-inference-text`](oi-kit-inference-text/) | Backend-neutral tokenization and chat-template utilities |
| [`oi-kit-inference-gguf`](oi-kit-inference-gguf/) | Bounded, framework-independent GGUF reading, writing, and tensor conversion |
| [`oi-kit-inference-backend-mlx`](oi-kit-inference-backend-mlx/) | Concrete MLX tensor, execution, checkpoint, composition, and processed-buffer lowering mechanisms |
| [`safemlx`](safemlx/) | Low-level MLX implementation used by oi-kit-inference's default backend |
| [`safemlx-sys`](safemlx-sys/) | MLX C bindings and native build integration |
| [`oi-kit-inference-nn`](oi-kit-inference-nn/) | Backend-neutral tensor and neural-operation contracts for shared architectures |
| [`oi-kit-inference-codec`](oi-kit-inference-codec/) | Backend-neutral neural audio codec architectures used by realtime speech models |
| [`oi-kit-inference-evaluation`](oi-kit-inference-evaluation/) | Backend-neutral evidence, parity, quality metrics, performance summaries, and evaluation drivers |

The workspace also contains procedural macros, integration tests, and an iOS
example application.

## Documentation

- [Changelog and Git lineage notices](CHANGELOG.md), including the September 22
  memory-accounting API archive and exact revisions for existing pins.
- [Migrating from Eredu](doc/migration.md)
- [Documentation index](doc/README.md)
- [Model and checkpoint support](doc/model-support.md)
- [Model loading, quantization, and memory](doc/model-loading.md)
- [Backend architecture](doc/backend-architecture.md)
- [Parallel execution](doc/parallel-execution.md)
- [Native tool calling](doc/tool-calling.md)
- [Speculative decoding and MTP](doc/speculative-decoding.md)
- [MLX backend and platform setup](oi-kit-inference-backend-mlx/doc/README.md)
- [CLI guide](oi-kit-inference-cli/README.md)

All published crates are pre-1.0, so applications should expect API changes
between minor releases.

## License

The workspace crates are available under MIT or Apache-2.0 unless a crate or
vendored component states otherwise. See [`LICENSE-MIT`](LICENSE-MIT),
[`LICENSE-APACHE`](LICENSE-APACHE), and the notices inside vendored source
trees.
