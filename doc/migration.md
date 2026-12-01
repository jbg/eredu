# Migrating from Eredu

The initial oi-kit-inference line starts at 0.1.0. After the crates.io release,
replace the Git URL and revision in each workspace or application manifest with
a version requirement. Preserve your explicit feature choices.

Portable and MLX builds require Rust 1.89 or newer. The optional Candle
backend requires Rust 1.94 or newer for CPU, Metal and CUDA.

```toml
[dependencies]
oi-kit-inference = "0.1"
```

| Surface | Change in consuming code or configuration |
| --- | --- |
| Cargo packages | Replace `eredu` with `oi-kit-inference`, and `eredu-<suffix>` with `oi-kit-inference-<suffix>`. Set each initial requirement to `0.1`. |
| Rust paths | Use `oi_kit_inference::api` and `oi_kit_inference_<suffix>` in imports, macro attributes and qualified paths. |
| Cargo features | Keep backend, media and tokenizer selections. Update dependency-qualified features such as `eredu/mlx` to `oi-kit-inference/mlx` and `dep:eredu-backend-mlx` to `dep:oi-kit-inference-backend-mlx`. Keep `default-features = false` where already selected. |
| CLI | Install `oi-kit-inference-cli` from crates.io using the [platform installation instructions](../oi-kit-inference-cli/README.md#install-from-cratesio). Run `oi-kit-inference --help` and update scripts that invoke `eredu`. |
| Environment and logs | Replace the `EREDU_` prefix with `OI_KIT_INFERENCE_` in shell profiles, CI variables and validation jobs. Update Rust log filters such as `eredu_runtime` to `oi_kit_inference_runtime`. |
| iOS example | Regenerate the Xcode project in `examples/oi-kit-inference-ios`. Update C calls to the `oi_kit_inference_` symbols and link `liboi_kit_inference_ios.a`. |
| Repository | Update remotes, CI checkout references and documentation to [aaif-goose/oi-kit-inference](https://github.com/aaif-goose/oi-kit-inference) after transfer. |

The CLI stores prepared checkpoints under
`oi-kit-inference/prepared-checkpoints-v1` in the platform cache root. It uses
`LOCALAPPDATA` on Windows and honors an absolute `XDG_CACHE_HOME` on Unix.
The usual Unix defaults are `~/Library/Caches` on macOS and `~/.cache` on
Linux. Update explicit cache locations and rebuild prepared data from the
original model files. Branded artifact, vocabulary and prompt-cache hashes
use new domains. Recreate derived identities and coordinate upgrades across
distributed ranks. Original GGUF, SafeTensors and Hugging Face model downloads
can be reused.

On CUDA, the patched MLX JIT also uses a new `oi-kit-inference-jit-v1`
subdirectory. Allow the first run to compile kernels for the new cache.

Regenerate the consuming application's lockfile and check its actual target
and feature selections. SafeMLX continues to use the `safemlx` package names
and its own versions. Each oi-kit-inference package can release independently.
Project release notes use tags such as `oi-kit-inference-v0.1.0`.
[Release procedure](releasing.md)

## Known integrations

- **LM Inspector** pins the facade, core, architectures, runtime, MLX backend,
  text and evaluation crates to the same Git commit. Update its workspace
  dependencies and engine feature forwarding together, preserving disabled
  defaults and explicit tokenizer and media features. Exercise the inspector
  with its minimal and MLX feature selections. [Workspace manifest](https://github.com/jbg/lm-inspector/blob/HEAD/Cargo.toml)
- **Mesh LLM's inference plugin** pins the facade, core and MLX backend. Keep
  the dependencies optional and update the `mlx` feature's `dep:`, Metal and
  Accelerate entries along with the Rust imports. [Plugin manifest](https://github.com/Mesh-LLM/eredu-plugin/blob/HEAD/Cargo.toml)
- **Goose's oi-kit-local-inference** selects `safemlx`, `safemlx-lm` and
  `safemlx-lm-utils` for MLX. Those registry dependencies use a different
  API. Adopting the new facade there requires an inference adapter and its
  own backend validation. [Goose manifest](https://github.com/aaif-goose/goose/blob/main/crates/oi-kit-local-inference/Cargo.toml)
- **Pico's native bridge** appears in the Qwen3.5 validation evidence. Update
  its runtime dependency and Rust imports, then replay its frozen tool prompt,
  comparing token output and tracking the application's memory budget. [Pico
  replay and reproduction](qwen35-prefill-validation.md)
