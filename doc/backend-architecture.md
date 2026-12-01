# Where backend work belongs

Eredu has one portable model driver. A model family supplies the equations and parameter layout. A backend implements the operations on native tensors. This lets the same model use resident or streamed weights, run on one or several ranks, and advance through an ordinary or controlled session.

## Dependency direction

Arrows point from the consumer to its dependency. The driver accesses native mechanisms through the contracts implemented by the backend selected at the facade.

```text
application → eredu facade and feature-gated wiring → concrete backend → native runtime
                       ↓                                     ↓
              portable model driver                     core / nn contracts
                       ↓
              architectures / codec → portable runtime → core / nn contracts
                       ↓
              checkpoint / text / media
```

| If your change concerns… | Its owner |
| --- | --- |
| GGUF bytes and encodings, checkpoint views, recipes and leases | `eredu-gguf` defines the encoding. `eredu-checkpoint` supplies prepared sources. |
| Tokenization, templates, host image/audio preparation | `eredu-text` and `eredu-media`. Application generation policy belongs in the facade. |
| Tensor operations and shared neural components | `eredu-nn` defines operands, arithmetic, shapes and results. |
| Execution capabilities, submission authority, completion and transport contracts | `eredu-core`. Keep errors crossing the public API backend-neutral. |
| Planning, scheduling, cache transactions, residency, budgets and controlled advancement | `eredu-runtime`. Selection can inspect native capability facts before allocating a device or tensor. |
| Model equations, logical layer visits, parameter ownership, processor and partition semantics | `eredu-architectures` for language and multimodal families, `eredu-codec` for audio codecs. |
| Materialization, kernels, native cache buffers, transfers, collectives and resource lifetime | `eredu-backend-*`. Select kernels from operand encodings, arithmetic, layout and device capabilities. |
| Artifact-to-session orchestration, then public entry points and feature selection | `eredu/src/runtime`, then `eredu/src/api` and the facade's backend wiring. |
| Reference comparisons and application decisions | `eredu-evaluation` owns metrics. `eredu-recommendation`, CLI clients and downstream applications own application policy. |

Portable crates build independently of native runtimes. Native implementations depend on neutral contracts and supply mechanisms to the portable driver. The default workspace lint forbids unsafe Rust. The exceptions cover the `safemlx` native wrapper, raw `safemlx-sys` bindings and the `eredu-ios` example's C ABI. [Repository boundary rules](../AGENTS.md#dependency-direction)

## Follow one operator from a loaded model to Metal

1. **Load the selected session.** The facade's selected plan calls `realize_text`. The portable model loader installs the prepared text driver and returns a model with its tokenizer and generation configuration. [Selected plan](../eredu/src/api/prepared.rs) · [Session installation](../eredu/src/runtime/model_loading.rs)
2. **Advance a request.** `LoadedModel::generate_tokens` starts generation through the installed session. The driver advances the decoder and manages cache state. At a Mini attention visit, the family supplies the input, gain, clipping threshold, reduction order and output dtype. [Public model](../eredu/src/api/portable.rs) · [Prepared text driver](../eredu-runtime/src/text_session_driver.rs) · [Family call site](../eredu-architectures/src/inkling2_loop/attention.rs)
3. **Implement or specialize the operation.** `Tensor::ordered_f32_l2_clip` declares the shared behavior and has a portable implementation. The MLX tensor implementation checks whether its native kernel can execute those operands, and otherwise delegates to the shared arithmetic. A backend can specialize this operation without changing Mini's forward pass. [Tensor contract](../eredu-nn/src/lib.rs) · [Portable arithmetic](../eredu-nn/src/arithmetic/ordered_f32.rs) · [MLX binding](../eredu-backend-mlx/src/tensor.rs) · [Kernel selection](../eredu-backend-mlx/src/backend/nn/ordered_f32.rs)

For a new operator, define its semantics at step 3 and verify it through an actual family call at step 2. A new scheduling or residency decision belongs with the driver. Its native implementation receives the selected buffers and work to submit. [Model loading](model-loading.md) · [Execution control](execution-control.md) · [Parallel execution](parallel-execution.md) · [MLX implementation guide](../eredu-backend-mlx/doc/architecture.md)
