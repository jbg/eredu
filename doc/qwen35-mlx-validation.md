# Qwen3.5 converted MLX checkpoint validation

Qwen hybrid admission supports the MLX-VLM SafeTensors layout used by
`mlx-community/Qwen3.5-0.8B-8bit`, alongside the existing official Hugging Face
and GGUF layouts. The converted layout is selected from the tensor catalog,
not the repository name or quantization bit width.

Text-prefill memory, chunking, cancellation and the pinned 2B four-bit measurements
are documented in [Qwen3.5 prefill validation](qwen35-prefill-validation.md).

## Compatibility behavior

- `language_model.model.*` and `vision_tower.*` bind to canonical text and
  vision parameters, including quantization scales and biases.
- Converted recurrent convolution and vision patch kernels transpose back to
  canonical axes. Text normalization scales are converted back to offsets
  from one. Native subtraction preserves the stored dtype and the inferred
  materialization byte count.
- Embeddings retain their selected per-parameter quantization, including when
  the composite model has no global quantization default.
- A converted artifact that omits every MTP tensor has no embedded draft,
  even when its copied upstream configuration declares one. A partial draft
  remains invalid. CLI drafting selection uses the admitted architecture.

Official SafeTensors retain their original aliases, shapes, normalization
conventions, and declared-MTP requirements. Mixed official and converted
namespaces are rejected. Missing quantization companions still fail admission.
GGUF keeps its existing format-specific recipes; the MLX-VLM recipe path
explicitly excludes GGUF sources.

## Released checkpoint

The validation artifact resides in the Hugging Face cache outside the source
tree, pinned to revision `87e768fbfa03994095f3d14527c80c5ae70c5758` of
[mlx-community/Qwen3.5-0.8B-8bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-8bit/tree/87e768fbfa03994095f3d14527c80c5ae70c5758).
The `model.safetensors` SHA-256 matches the publisher's LFS metadata:
`9a887c5731520e33bbd324378ecb7b560c1f750af16a6dc28229d500304e656c`.
The offline fixture in `oi-kit-inference-architectures/tests/fixtures/configs/` records the
published configuration and all 847 tensor names, shapes and dtypes; it contains
no weight payloads.

Native Metal ordinary and semantic generation produces the same 32 greedy
tokens. Independently loading the same checkpoint with MLX-LM and replaying the
exact 39-token prompt matches all 32 generated tokens, including cached decode.
The reference uses `mlx-lm==0.31.3`, `mlx==0.32.2`, and
`transformers==5.17.0`. The comparison requires exact token equality, without a
numeric tolerance. It does not assert full-logit equality for this released
BF16/8-bit model.

The recorded native CLI result contains 16 greedy tokens for `What is 2 + 2?` with
thinking disabled in resident, host-layerwise (one device layer), and
disk-streamed (1 GiB device budget, zero host cache/lookahead) modes. All three
outputs match exactly, beginning `The answer is **4**.`. These runs use
the CLI's default draft-token setting. MTP admission depends on the artifact
tensor catalog rather than configuration alone.

Reproduce on macOS with Metal access:

```sh
export CARGO_BUILD_BUILD_DIR="$HOME/Library/Caches/cargo-build/oi-kit-inference"
export QWEN35_CHECKPOINT="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-0.8B-8bit/snapshots/87e768fbfa03994095f3d14527c80c5ae70c5758"
shasum -a 256 "$QWEN35_CHECKPOINT/model.safetensors"
cargo run -p oi-kit-inference --example chat_probe --features metal,tensor-capture -- \
  "$QWEN35_CHECKPOINT" /private/tmp/oi-kit-inference-qwen35 32 0 metal
python3 -m venv /private/tmp/oi-kit-inference-qwen35-reference
/private/tmp/oi-kit-inference-qwen35-reference/bin/pip install \
  mlx-lm==0.31.3 mlx==0.32.2 transformers==5.17.0
/private/tmp/oi-kit-inference-qwen35-reference/bin/python \
  oi-kit-inference-backend-mlx/validation/qwen35_mlx_reference.py \
  /private/tmp/oi-kit-inference-qwen35-ordinary.json \
  --output /private/tmp/oi-kit-inference-qwen35-reference.json
cargo run -p oi-kit-inference-cli --features metal -- \
  --model mlx-community/Qwen3.5-0.8B-8bit \
  --revision 87e768fbfa03994095f3d14527c80c5ae70c5758 \
  --no-auto --temperature 0 --max-tokens 16 --thinking off 'What is 2 + 2?'
```

Add `--layerwise-host` for the host-windowed run, or
`--dense-disk-stream --device-budget-bytes 1073741824 --host-budget-bytes 0
--dense-host-lookahead 0 --dense-background-queue 0` for the disk-streamed run.

The released measurements cover ordinary text generation and exact-token
comparison. They contain no controlled snapshot/fork, image/video or native
distributed measurements for this artifact. Loaded capability discovery reports
the executable's available state-copy and control mechanisms.

## Regression coverage

Nonzero official-layout and converted-layout fixtures produce matching
prefill logits and two cached decode steps through production inspection,
preparation and parameter binding. Resident, host-layerwise and disk-streamed
execution use an absolute logit/parameter tolerance of `2e-4`; retained state
matches exactly. A conditional-model fixture verifies text and vision
transformations against the original payloads, including the patch kernel.
Admission tests check the full released catalog, reject partial MTP and missing
companions, and preserve the official schema. Native recipe tests verify
F16/BF16/F32 dtype, values and materialized byte counts.

Official upstream and GGUF compatibility have format-selection and numerical
fixture coverage; this report contains no separate released-checkpoint comparison
for those formats.

```sh
export CARGO_BUILD_BUILD_DIR="$HOME/Library/Caches/cargo-build/oi-kit-inference"
cargo test -p oi-kit-inference --no-default-features \
  --test portable_facade --test backend_conformance
cargo test -p oi-kit-inference-cli --features metal
```

## Official header-only inspection

Header-only source catalogs retain the complete admitted checkpoint resolution,
including declared MTP tensors. Ordinary target parameters exclude MTP; auxiliary
prediction parameters retain their exact tensor identities and backing shards.
Missing declared MTP weights fail admission even when the supplied shard index is
internally consistent. Physical role views remain restricted to admitted sources.

Portable execution-class selection and exact fusion-tensor provenance checks
cover these official SafeTensors checkpoints using immutable configs, indexes and
shard headers. Weight payloads and numerical generation are outside these checks.

| Checkpoint | Revision |
| --- | --- |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | `2fc06364715b967f1860aea9cf38778875588b17` |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654) | `fc05daec18b0a78c049392ed2e771dde82bdf654` |
| [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/59d61f3ce65a6d9863b86d2e96597125219dc754) | `59d61f3ce65a6d9863b86d2e96597125219dc754` |

The facade's MLX cold inspection reports compatible metadata and produces a
generation forecast for the pinned 0.8B dense and 35B-A3B routed checkpoints.
The same source path also passes an ordinary non-MTP control,
`HuggingFaceTB/SmolLM2-135M-Instruct` at
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. These checks create no native tensors
and do not establish numerical generation parity or complete memory upper bounds.
