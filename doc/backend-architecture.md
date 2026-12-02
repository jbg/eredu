# Where backend work belongs

oi-kit-inference has one portable model driver. A model family supplies the equations and parameter layout. A backend implements the operations on native tensors. This lets the same model use resident or streamed weights, run on one or several ranks, and advance through an ordinary or controlled session.

## Dependency direction

Arrows point from the consumer to its dependency. The driver accesses native mechanisms through the contracts implemented by the backend selected at the facade.

```text
application → oi-kit-inference facade and feature-gated wiring → concrete backend → native runtime
                       ↓                                     ↓
              portable model driver                     core / nn contracts
                       ↓
              architectures / codec → portable runtime → core / nn contracts
                       ↓
              checkpoint / text / media
```

| If your change concerns… | Its owner |
| --- | --- |
| GGUF bytes and encodings, checkpoint views, recipes and leases | `oi-kit-inference-gguf` defines the encoding. `oi-kit-inference-checkpoint` supplies prepared sources. |
| Tokenization, templates, host image/audio preparation | `oi-kit-inference-text` and `oi-kit-inference-media`. Application generation policy belongs in the facade. |
| Tensor operations and shared neural components | `oi-kit-inference-nn` defines operands, arithmetic, shapes and results. Its error carries the portable failure kind explicitly. Core re-exports the kind and retains the neural error as the source when converting it to an application failure. Its optional `host-fft` feature supplies a host F32 real FFT to backends without a native transform. |
| Execution capabilities, submission authority, completion and transport contracts | `oi-kit-inference-core`. Keep errors crossing the public API backend-neutral. |
| Planning, scheduling, cache transactions, residency, budgets and controlled advancement | `oi-kit-inference-runtime`. Selection can inspect native capability facts before allocating a device or tensor. |
| Model equations, logical layer visits, parameter ownership, processor and partition semantics | `oi-kit-inference-architectures` for language and multimodal families, `oi-kit-inference-codec` for audio codecs. |
| Materialization, kernels, native cache buffers, transfers, collectives and resource lifetime | `oi-kit-inference-backend-*`. Select kernels from operand encodings, arithmetic, layout and device capabilities. |
| Artifact-to-session orchestration, then public entry points and feature selection | `oi-kit-inference/src/runtime`, then `oi-kit-inference/src/api` and the facade's backend wiring. |
| Reference comparisons and application decisions | `oi-kit-inference-evaluation` owns metrics. `oi-kit-inference-recommendation`, CLI clients and downstream applications own application policy. |

The dependency-free `oi-kit-inference-failure` crate owns the shared failure kind and classification trait used by neural contracts, checkpoint storage and safemlx. MLX sampling preserves typed Rust causes and classifies native C++ exceptions at the C error callback. A native failure with no recognized category carries `Other`.

Mechanisms that pass errors into neural execution supply the kind through `ClassifiedError` or a typed conversion to `nn::Error`. A wrapper forwards the kind of its underlying failure and keeps the source available for diagnostics.

Portable crates build independently of native runtimes. Native implementations depend on neutral contracts and supply mechanisms to the portable driver. `oi-kit-inference-core` (`backend::local`) and `oi-kit-inference-nn` supply the local single-device realizations of the collective, pipeline and distributed-vocabulary traits for a backend whose communication group, route and parallel context are `Infallible`. The default workspace lint forbids unsafe Rust. The exceptions cover the `safemlx` native wrapper, raw `safemlx-sys` bindings and the `oi-kit-inference-ios` example's C ABI. [Repository boundary rules](../AGENTS.md#dependency-direction)

## Paged-cache teardown

The portable execution owner closes admission and joins its disk and host-demotion workers before releasing execution resources. Each manager, fork and restored cache carries the execution owner's registration. Dropping the last manager handle signals its workers and returns while an active transfer can still finish. Standalone callers with their own execution lifetime open catalogs through `CacheExecutionContext::open` and drop the context outside native locks.

Worker inputs and completed host buffers retain their pool charges through physical release, including read results shared by completion tickets. The pool releases unrelated catalog occupancy on retirement. During host-to-device promotion, the transfer reservation covers an exclusively held rollback source until commit or restoration. [Live cache](../oi-kit-inference-runtime/src/cache/live.rs) · [Worker teardown](../oi-kit-inference-runtime/src/cache/live/execution_context.rs)

The device pool accounts for the logical extent of cache pages and mutable tails. When a prefill spans multiple pages, the cache compacts slices that would otherwise keep the entire input tensor alive after sibling pages spill. On Metal, appending or truncating a mutable tail retains a row-contiguous buffer whose Metal length equals the charged tensor payload. An oversized or externally owned buffer is copied into exact-sized storage. [Page construction](../oi-kit-inference-runtime/src/cache/live/stream.rs) · [MLX cache storage](../oi-kit-inference-backend-mlx/src/backend/runtime/cache/native.rs)

MLX settles the device-to-host copies and reclaims their terminal submission records on the submitting thread. Those records retain the native transfer allocation even after the copy event completes. In the reverse direction, Metal copies into an independent device array sized for the tensor payload. This lets the page-rounded host transfer buffer be released when its transfer and host owners finish. [MLX cache transfers](../oi-kit-inference-backend-mlx/src/backend/runtime/cache/native.rs) · [Native host transfer implementation](../safemlx-sys/src/mlx-c/patches/mlx-host-transfer-buffer.patch)

## Follow one operator from a loaded model to Metal

1. **Load the selected session.** The facade's selected plan calls `realize_text`. The portable model loader installs the prepared text driver and returns a model with its tokenizer and generation configuration. [Selected plan](../oi-kit-inference/src/api/prepared.rs) · [Session installation](../oi-kit-inference/src/runtime/model_loading.rs)
2. **Advance a request.** `LoadedModel::generate_tokens` starts generation through the installed session. The driver advances the decoder and manages cache state. At a Mini attention visit, the family supplies the input, gain, clipping threshold, reduction order and output dtype. [Public model](../oi-kit-inference/src/api/portable.rs) · [Prepared text driver](../oi-kit-inference-runtime/src/text_session_driver.rs) · [Family call site](../oi-kit-inference-architectures/src/inkling2_loop/attention.rs)
3. **Implement or specialize the operation.** `Tensor::ordered_f32_l2_clip` declares the shared behavior and has a portable implementation. The MLX tensor implementation checks whether its native kernel can execute those operands, and otherwise delegates to the shared arithmetic. A backend can specialize this operation without changing Mini's forward pass. [Tensor contract](../oi-kit-inference-nn/src/lib.rs) · [Portable arithmetic](../oi-kit-inference-nn/src/arithmetic/ordered_f32.rs) · [MLX binding](../oi-kit-inference-backend-mlx/src/tensor.rs) · [Kernel selection](../oi-kit-inference-backend-mlx/src/backend/nn/ordered_f32.rs)

For a new operator, define its semantics at step 3 and verify it through an actual family call at step 2. A new scheduling or residency decision belongs with the driver. Its native implementation receives the selected buffers and work to submit. [Model loading](model-loading.md) · [Execution control](execution-control.md) · [Parallel execution](parallel-execution.md) · [MLX implementation guide](../oi-kit-inference-backend-mlx/doc/architecture.md)
