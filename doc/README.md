# oi-kit-inference documentation

This directory contains oi-kit-inference's user-facing technical documentation. Most
applications should start with the [`oi-kit-inference` crate](../oi-kit-inference/) and follow the
relevant model, execution, or platform guide here.

See the [changelog and Git lineage notices](../CHANGELOG.md) for compatibility
changes, archived APIs and exact revisions for applications pinned to old `main`.

## Models and applications

- [Model recommendations](../oi-kit-inference-recommendation/README.md): portable discovery,
  benchmark evidence, offline catalogue assessment and bounded builder workers.

- [Model and checkpoint support](model-support.md): supported families,
  modalities, artifact formats, and inspection.
- [DiffusionGemma validation](diffusion-gemma-validation.md): shared-stack block
  refinement, released SafeTensors/GGUF evidence, and reproduction commands.
- [Seeded and pinned refinement canvases](refinement-canvases.md): generic
  canvas controls, position score captures and controlled reads.
- [Model loading, quantization, and memory](model-loading.md): weight residency,
  cache residency, prompt caches, and memory accounting.
- [Parallel execution](parallel-execution.md): tensor, pipeline, and expert
  parallel support.
- [Native tool calling](tool-calling.md): structured chat preparation,
  constraints, semantic events, and cancellation.
- [Speculative decoding and MTP](speculative-decoding.md): external and embedded
  assistants, stream placement, and lookahead behavior.
- [Cancellation and bounded execution](cancellation.md): scheduler lifecycle and
  the boundary between cooperative cancellation and submitted backend work.
- [PersonaPlex quantization
  evaluation](../oi-kit-inference-evaluation/doc/personaplex-quantization.md): the audio
  comparison and blinded-listening tools in `oi-kit-inference-evaluation`.
- [Evaluation and observation architecture](evaluation.md): portable evidence,
  backend parity, activation inspection, distribution metrics, and performance
  reporting.

## Runtime and backends

- [Language-model backend architecture](backend-architecture.md): neutral
  contracts, ownership boundaries, and the path for another backend.
- [MLX backend documentation](../oi-kit-inference-backend-mlx/doc/README.md): concrete
  adapter architecture, native platform setup, and low-level implementation
  references.

## Maintainer references

- [Development iteration](development.md): fast preflight, focused tests, and
  native build caching.

- [Adding a native tool protocol](tool-protocol-development.md): evidence,
  fixtures, recognizers, constraints, and validation for a new wire format.
- [Releasing workspace crates](releasing.md): package validation and the
  dependency-ordered publication sequence.

API-level documentation is provided by each crate's Rustdoc. The guides here
focus on contracts and choices that span multiple APIs or crates.
