# K2 Horizon implementation and validation

The dense, MoE and MoVA implementations are integrated with SafeTensors/GGUF
loading, bounded expert residency, partitioned execution, tokenization and shared
generation/control drivers. Portable and native conformance passes as described
below. The released dense and MoVA SafeTensors BF16 comparisons match the
pinned publisher implementation exactly for prefill and four cached decode steps.
Their official BF16 GGUFs, short natural-text prompts, and complete tool-call
prompts also pass the unchanged numerical criteria, with bit-exact CPU and Metal logits.
Extended speculative checks are recorded below.

## Sources and artifacts

| Artifact | Immutable revision |
| --- | --- |
| IFM/K2-Horizon-0.9B | `02d0da0fefe5a2f8dc3db091cad29b15c9d8e4fa` |
| IFM/K2-Horizon-MoVA-36B-A4B | `5d624db156710b3dc30fcca0a5cc25cb2898e110` |
| IFM/K2-Horizon-0.9B-GGUF | `8496259ac62d33192d0fffe708303ed2ca29a384` |
| IFM/K2-Horizon-MoVA-36B-A4B-GGUF | `c8dde8bc6afe5b28e75c7d78db4fbd65d5fcf679` |

Reference files and checkpoint payloads reside outside the tracked tree at
`/private/tmp/oi-kit-inference-k2-horizon`. Downloads compare payload sizes and SHA-256
against the immutable Hugging Face manifest before renaming partial files.
The publisher GGUF converter is pinned to llama.cpp revision
`35999d101cf2233fc54f09c3c8d599da7303ce02`.
Sibling configuration fixtures retain their own revision and source hashes in
`oi-kit-inference-architectures/tests/fixtures/k2_horizon/siblings`.

Validation host: Apple M3 Ultra, 256 GiB RAM, macOS 26.6.2, arm64.
The isolated reference environment uses Python 3.14.7, PyTorch 2.14.0,
Transformers 5.16.1 and NumPy 2.5.3. Publisher models run with eager attention,
CPU execution, eight PyTorch threads and local-only artifact resolution.
The dense publisher modeling source SHA-256 is
`fb09e010956bd51cfa7d4055b4381cff34c9e06164066b49e3546f38b2e6242f`.

## Execution verification

Execution state, controlled advancement, cancellation, speculation, snapshot
isolation and consumed budgets use the shared conformance drivers described in
[shared execution conformance](../validation/VALIDATION.md#shared-execution-conformance). Numerical acceptance uses a complete
model and an independent pinned reference. Native distributed released-checkpoint
parity is unvalidated unless explicitly recorded below.

## Released dense numerical results

The input IDs are `[1, 3, 2]` for prefill, followed by teacher-forced IDs
`[4]`, `[5]`, `[6]`, `[7]`. Full-checkpoint FP32 comparison passes all five steps;
the decoded-step relative L2 error is below 0.0002%, cosine similarity exceeds
0.99999999999 and all ten leading tokens overlap.

The complete official dense BF16 GGUF also passes the FP32 comparison after
strict admission and canonical tensor mapping: maximum relative L2 is
`0.0000030729697779130448`, minimum cosine `0.9999999999971694`, and all ten leading
tokens overlap at every step. This tests the released BF16 payload widened to
FP32 for execution. The complete official MoVA GGUF also passes all five steps:
maximum relative L2 `0.000011440136332692942`, minimum cosine
`0.9999999999386868`, with ten overlapping leading tokens in every row.

The CPU and Metal BF16 comparisons pass without changing the required tolerances.
Dense and MoVA SafeTensors and their official BF16 GGUFs produce bit-exact logits
for prefill and all four cached decode steps: relative L2 zero, cosine one,
top-ten overlap ten and matching argmax. The full MoVA capture also matches every
layer output and routing record.

CPU matrix products accumulate complete FP32 dots and preserve row-projection strides
when selecting a bank member. Dropping the selected bank axis uses a squeeze;
reshaping a transposed view can copy it and change the reduction order. Grouped
normalization uses a cascade sum, division by the group width and the reference
reciprocal-square-root rounding. Bounded resident attention tiles query rows
while preserving complete key rows. Explicit rotary products retain the inverse
frequencies instead of reconstructing their denominators.

FP32 softmax and sigmoid retain the pinned exponential polynomial and arithmetic
order. Exact router cutoff ties use a value-only descending partition.
Narrow rounding, routing and operator comparisons are temporary investigations
outside the tracked tree. Durable numerical acceptance uses the complete-model
comparisons and pinned result manifests below.

The released matrix passes all sixteen runs: eight each on CPU and Metal.
Each device covers both SafeTensors checkpoints, both official BF16 GGUFs, both
natural-text prompts and both complete tool prompts. Every compared logit is
bit-exact. Metal uses generic BF16 row projections and batched products with
complete FP32 accumulation, cascade normalization and the same FP32
softmax/sigmoid arithmetic. Exact ties spanning a router cutoff use the
value-only CPU partition of routing scores; expert parameters remain on device.


The host has one physical GPU. The validation matrix contains no native multi-GPU, CUDA or NCCL distributed
measurements. Shared portable execution conformance and native rank-agreement
drivers cover partition contracts without establishing released-model distributed
numerical parity.

The acceptance policy remains relative L2 ≤ 2%, cosine ≥ 0.999, top-ten overlap
≥ 8, and matching argmax when the reference margin exceeds 0.5. Short natural-text
and tool prompts use the same policy and also require every greedy choice to
match the publisher.

Reproducible commands, with `$K2` pointing to the external artifact directory:

```sh
HF_MODULES_CACHE="$K2/modules" /private/tmp/oi-kit-inference-qwen-reference-env/bin/python \
  oi-kit-inference-backend-mlx/validation/k2_horizon_reference.py \
  "$K2/artifacts/dense" "$K2/dense-reference.safetensors"
cargo run --release -p oi-kit-inference --no-default-features --features mlx,metal \
  --example k2_checkpoint_parity --offline -- \
  "$K2/artifacts/dense" "$K2/dense-reference.safetensors"
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/dense-gguf/K2-Horizon-1B-BF16.gguf" \
  "$K2/dense-reference-fp32.safetensors" float32
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/mova-gguf/K2-Horizon-36B-BF16.gguf" \
  "$K2/mova-reference-fp32.safetensors" float32
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/dense" "$K2/dense-reference.safetensors"
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/mova" "$K2/mova-reference.safetensors"
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/dense-gguf/K2-Horizon-1B-BF16.gguf" \
  "$K2/dense-reference.safetensors"
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/mova-gguf/K2-Horizon-36B-BF16.gguf" \
  "$K2/mova-reference.safetensors"
```

For CPU, omit `OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu`. Reference generation uses the
same script for dense and MoVA. Natural-text and tool cases retain exact prompt
bytes, token IDs, reference settings and per-step metrics in the released-results
manifest; its commands identify the retained validation binaries and their hashes.

## Paged-cache transfer acceptance

The dense SafeTensors release at revision
`c4f92a0d66e2ec6685ed9fff4f6c33e2a217f23b` passes the existing full-model
acceptance criteria on Metal with one-token cache blocks, a 512 KiB device-cache
budget and a 64 MiB host-cache budget. FP32 prefill `[1, 3, 2]` and four cached
teacher-forced steps `[4]`, `[5]`, `[6]`, `[7]` have maximum relative L2
`0.00213944286827178`, minimum cosine `0.9999988542368837`, top-ten overlap ten
and matching final-row argmax at every step. These FP32 measurements are separate
from the BF16 results above.

The checkpoint payload SHA-256 matches the pinned publisher manifest. The CPU
eager reference uses Python 3.12.13, PyTorch 2.15.0 and Transformers 5.22.2 on
macOS 27.0.1 arm64. The pinned publisher modeling source SHA-256 is
`5bb3ae46a8a64387f34042b63027a2fc9fffc6912178f29d7952ea1cdb1c65fb`.
The reference tensor SHA-256 is
`0abd1e93422b60c1fd8d8f1c87c5b904b9342991c894c79a9c83c25fca6848ef`.
Payloads, reference tensors and detailed output remain outside the repository.

With `$K2` pointing to an external directory containing that pinned release:

```sh
python oi-kit-inference-backend-mlx/validation/k2_horizon_reference.py \
  "$K2/artifact" "$K2/transfer-reference.safetensors" --dtype float32
OI_KIT_INFERENCE_VALIDATION_DEVICE=gpu OI_KIT_INFERENCE_VALIDATION_PAGED_CACHE=1 \
  cargo run -p oi-kit-inference --no-default-features --features mlx,metal --example k2_checkpoint_parity -- \
  "$K2/artifact" "$K2/transfer-reference.safetensors" float32
```

The shared native cache lifecycle case separately covers repeated scans, resets,
manager reloads, dropped prefetch windows, event ordering and aggregate budget
release. This acceptance does not establish paired-request phone replay or native
multi-GPU/CUDA behavior.

## Tokenizer, templates and IFM protocol

All 64 exact rendered-prompt and token-ID cases pass for the four released
artifacts. SafeTensors token IDs come from each artifact's own Transformers
tokenizer; GGUF token IDs come from the pinned publisher `llama-tokenize`, built
with CPU operators and vocabulary-only loading. SafeTensors retains NFC
normalization. Published GGUF preserves decomposed combining marks. Dense and
MoVA use different vocabularies and BOS/EOS spellings. These are format-specific
behaviors, not interchangeable tokenizer configurations.

The Python/Jinja fixtures cover high/medium/low effort, assistant reasoning
history, tool results, JSON/XML/typed-XML calls and all three tool-presentation
formats. Shared rendering matches Transformers' whitespace settings and
Python dictionary construction from iterable pairs. IFM parsing and constraints
use declarative envelopes, recognize rendered behavior without architecture
names, preserve literal argument newlines, validate type annotations, and pass
every byte split and parser fork across parallel calls. Incomplete calls never
produce completion events. The published GGUF template supports disabling
reasoning; the two SafeTensors templates do not expose that control and return
a typed preparation error for that request.

Fixtures and reference versions/hashes are in
`oi-kit-inference-text/tests/fixtures/k2_horizon`. The pinned llama.cpp archive SHA-256 is
`7420149d96e3aeeb3be0ee050d9b9d0371fedce7fef002caf999247c6a41cf61`.
The parser's partial type annotations participate in snapshot storage accounting.

Both pinned publisher checkpoints produce a complete XML call to
`get_weather` with `{"city":"Paris"}` from the same tool request. Exact rendered
prompts, generated token IDs and reference hashes are recorded in
`oi-kit-inference-text/tests/fixtures/k2_horizon/tool-generation.json`. On both CPU and Metal, the dense
run matches all 22 greedy choices and the MoVA run matches all 21. Both models
produce bit-exact logits for the complete tool prefill and every cached step.
The short natural-text runs likewise match all five choices and all logits.
Per-step metrics, commands, reference hashes and log hashes are retained in
[`k2_horizon_tool_results.json`](../oi-kit-inference-backend-mlx/validation/k2_horizon_tool_results.json)
and [`k2_horizon_released_results.json`](../oi-kit-inference-backend-mlx/validation/k2_horizon_released_results.json).
Every byte split of both publisher-generated calls passes the shared IFM parser.
The generated-call check does not replace numerical conformance.

```sh
HF_MODULES_CACHE="$K2/modules" /private/tmp/oi-kit-inference-qwen-reference-env/bin/python \
  oi-kit-inference-backend-mlx/validation/k2_horizon_reference.py \
  "$K2/artifacts/mova" "$K2/mova-tool-reference.safetensors" \
  --chat-request "$K2/tool-request.json" --greedy --decode-steps 64 --stop-at-eos
OI_KIT_INFERENCE_VALIDATION_PREFILL_TOKENS=181 OI_KIT_INFERENCE_VALIDATION_GREEDY=1 \
  target/release/examples/k2_checkpoint_parity \
  "$K2/artifacts/mova" "$K2/mova-tool-reference.safetensors"
```


```sh
cmake -S "$K2/llama.cpp-35999d101cf2233fc54f09c3c8d599da7303ce02" \
  -B "$K2/llama-build" -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
cmake --build "$K2/llama-build" --target llama-tokenize -j 12
/private/tmp/oi-kit-inference-qwen-reference-env/bin/python \
  oi-kit-inference-text/tests/fixtures/k2_horizon/generate_reference.py "$K2"
OI_KIT_INFERENCE_K2_ARTIFACT_ROOT="$K2/artifacts" cargo test -p oi-kit-inference-text \
  --test k2_horizon --offline -- --include-ignored
cargo test -p oi-kit-inference --no-default-features --lib ifm_ --offline
```

## Controlled execution

Execution state, controlled advancement, cancellation, speculation, snapshot
isolation and consumed budgets use the shared conformance drivers described in
[shared execution conformance](../validation/VALIDATION.md#shared-execution-conformance). Numerical acceptance uses a complete
model and an independent pinned reference. Native distributed released-checkpoint
parity is unvalidated unless explicitly recorded below.

## Cold resources and speculative execution

The automatic planning report retains the unsharded artifact profile and a separate
selected-rank profile. Cold tests cover TP/PP/EP combinations, repeated/static
parameter owners, replicated routers, shared experts, each bank's unequal expert
cardinality, physical quantization companions and rank-local KV heads/layers.
The tensor-free parameter description used for these reports is compared with
the module's actual parameter description.

Materialization workspace reports distinguish ordinary recipes, individual
expert recipes, compact-bank assembly, native source/index/copy buffers and
load-time conversion. Ordinary queue concurrency includes foreground work;
converted outputs and independently prepared expert buffers remain explicit.
The report conservatively counts tensor buffers even if a native allocator can
reuse them. It does not claim to bound opaque driver bookkeeping, allocator
caches or request-sized attention activations. Missing native estimates remain
unknown instead of being reported as zero.

K2 checkpoints publish no embedded prediction head. They can pair with an
ordinary tokenizer-compatible decoder through the existing external drafting
plan. Architecture preparation retains the exact ordinary sources, lowering,
placement and tokenizer proof. The runtime's independent-draft transaction uses
private draft branches, complete target verification logits, accepted-prefix
replay and joint target/draft rollback. Native binding supplies ordinary decoder
and isolated-state operations. Feature-conditioned Gemma4 and Muse-Glimmer
assistants retain their own architecture compatibility requirements.

The scalar dense/MoVA test verifies every accepted prefix of a four-token target
block against an independent oracle, private branch isolation and restoration of
both caches. The public native facade matrix passes fourteen cases: dense and
MoVA with resident, host-layerwise and disk-streamed weights under greedy and
seeded sampling, plus edited branches for both families. MoVA uses independently
addressable banks in a shared 1,152-byte cache. Resident cases use separate CPU
streams and adaptive lookahead. Controlled output matches uninterrupted output;
target/draft logit captures survive snapshot/replay, and restoring state continues
to charge cumulative copy budgets. Edited branches force a token, modify target
and draft logits independently, reject proposals, exchange a fork and restore the
parent's sampling state. The greedy MoVA fixture terminates at its first EOS;
seeded cases exercise complete speculative rounds and replay.
