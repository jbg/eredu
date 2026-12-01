# safemlx-sys

`safemlx-sys` provides low-level Rust bindings and native build integration for
the MLX C API used by oi-kit-inference's `safemlx` implementation layer. Applications
should use [`oi-kit-inference`](https://github.com/aaif-goose/oi-kit-inference/tree/main/oi-kit-inference) rather than depending on this crate directly.

The crate vendors MLX C, the compatible MLX source archive, and its common CPU
and Metal build dependencies, and exposes checked-in bindings. CMake verifies
each vendored archive's SHA-256 before extracting and patching it in the build
directory. Source provenance is recorded in
[`vendor/SOURCES.md`](vendor/SOURCES.md). The native surface includes the
completion events, typed host-transfer storage, variable-count all-to-all, and
packed-quantization support required by oi-kit-inference's MLX backend.
Event, timed-evaluation, and host-transfer C producers allocate output wrappers
before native submission. Successful publication uses nonthrowing moves;
producer errors restore initially empty or previously populated output handles.
Submission scopes and exact CPU/GPU progress records retain native resources
when scheduling fails before an event can be published. Cleanup uses terminal
evidence rather than retrying evaluation; unresolved work remains owned without
process termination or a blocking destructor.
Scope progress publishes terminal evidence separately from primitive-owner
destruction. Ordinary native calls reclaim terminal records on their original
owner thread; unresolved records and records whose owner has exited remain
retained. Patch-content identities select fresh extracted source trees, so
changing a native patch cannot silently reuse an older successful patch stamp.
The cache-limit query patch provides a locked, non-mutating policy getter for
CPU, Metal and CUDA allocators, exposed as `mlx_get_cache_limit` in the C API.
It also stores native cache-policy provenance. `mlx_get_cache_policy` returns
the limit and origin atomically; `mlx_configure_default_cache_policy` changes
only untouched defaults under the same allocator lock used by explicit setters.
Direct MLX setters mark explicit ownership even when the value is unchanged.
Conditional configuration does not raise smaller native limits or evict cache.

The prefix-append exports patch exposes the strided CPU copy operation and
tracing-state accessor across the Windows MLX/MLX-C DLL boundary. Linux static
CUDA consumers link cuSOLVER alongside the other native CUDA dependencies.
CUDA JIT disk caches are partitioned by GPU compute capability, NVRTC version,
CUDA driver API version and MLX version, including beneath `MLX_PTX_CACHE_DIR`.
Kernel-load failures report the CUDA error name, numeric code and description
alongside the driver JIT log, which can be empty for cubin load failures.

## Backends

| Target | Backend selection |
| --- | --- |
| macOS and supported Apple device targets | Accelerate and Metal through the default features |
| x86-64 Linux | CPU by default; optional CUDA and NCCL |
| x86-64 Windows MSVC | CPU by default; optional CUDA |

Native compilers, CMake, platform libraries, CUDA/cuDNN setup, Apple deployment
targets, and the embedded Metal library are covered in [Platform
setup](https://github.com/aaif-goose/oi-kit-inference/blob/main/oi-kit-inference-backend-mlx/doc/platforms.md).

## Features

- `accelerate`: build the Accelerate backend on Apple platforms.
- `metal`: build the Metal backend on Apple platforms.
- `cuda`: build MLX with CUDA support on x86-64 Linux or Windows.
- `nccl`: enable MLX's optional NCCL distributed backend on Linux.

Applications normally select these features through `oi-kit-inference` rather than
depending on `safemlx-sys` directly.

## License

The Rust crate is MIT licensed. Vendored components retain their stated
licenses and attribution files.
