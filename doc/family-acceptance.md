# Model-family acceptance

All families use the verification policy in [AGENTS.md](../AGENTS.md).
Durable numerical evidence comes from complete-model execution against an
independent pinned reference. A scalar backend that repeats family equations,
a component fixture, agreement between Eredu execution modes, or successful
checkpoint admission is not released-checkpoint numerical acceptance.

## Reference routes and evidence

The table indexes the retained routes. A route is not a passing result. The
linked manifests and family documents specify artifact revisions, reference
versions, inputs, tolerances and measured results where available. Unlisted
formats, encodings and modalities have no established numerical acceptance.

| Family | Retained reference route | Evidence and limits |
| --- | --- | --- |
| Llama, Mistral | `checkpoint_probe`, `reference_runner.py`, `eredu-parity`; cases in `validation/models.yaml` | Pinned SafeTensors inputs and tolerance profiles. The manifest schedules validation; it does not record a pass. Published GGUF needs an independent same-artifact reference. |
| SmolLM2 | Resident causal facade, Transformers SafeTensors reference, and llama.cpp GGUF reference | See [SafeTensors and GGUF results](candle-cpu-validation.md), including [Metal placement](candle-cpu-validation.md#metal-placement). |
| Phi-4 | Same shared text route; independent Transformers checkpoint generator | [Phi-4](phi4-validation.md) records released BF16 prefill/eight decode rows and synthetic F32/Q8 GGUF results. Released GGUF and native distributed numerical acceptance are unvalidated. |
| Gemma 2 | Shared text route; independent Transformers checkpoint generator | [Gemma 2](gemma2-validation.md) records released BF16 and independent synthetic execution. Released quantized GGUF acceptance is unvalidated. |
| Nanbeige | Shared text route; independent GGUF-to-Transformers export | [Nanbeige](nanbeige-validation.md) records released SafeTensors and synthetic GGUF results. The chat comparison also covers the official assistant prompt. |
| Qwen 2/2.5, Qwen 3 dense/MoE | Shared text route, pinned manifest cases, and llama.cpp GGUF reference | See [Qwen3 dense](candle-cpu-validation.md#qwen3-06b-q4_k_m-gguf) and [Qwen3 MoE](candle-cpu-validation.md#qwen3-30b-a3b-q4_k_m-gguf) GGUF results. The manifest pins the SafeTensors reference. |
| Qwen 3 Next, Qwen 3.5 dense/MoE | Shared text route, llama.cpp GGUF reference, and `qwen35_mlx_reference.py` for the pinned MLX artifact | See [Qwen3.5 GGUF](candle-cpu-validation.md#qwen35-08b-q4_k_m-gguf) and [Qwen3.5 MLX](qwen35-mlx-validation.md) results. |
| Qwen 3 VL dense/MoE | Shared text probe and llama.cpp image-conditioned GGUF reference | See [Qwen3-VL image](candle-cpu-validation.md#qwen3-vl-2b-instruct-q4_k_m-gguf) and [video](candle-cpu-validation.md#qwen3-vl-2b-instruct-q4_k_m-video) GGUF results. MoE visual acceptance remains unvalidated. |
| Qwen3.8-Flash-Next (`Qwen4Exp`) | Shared text probe/comparator; independent source pins in [Flash-Next](qwen4-exp-validation.md) | Released text, image/video, encoded GGUF and embedded-prediction numerical acceptance are unvalidated. A compatible pinned independent runner is required for each path. |
| DeepSeek V3/R1 | Shared text route; pinned publisher remote-code manifest case | Same encoded FP8 artifact is required. Manifest input/threshold declarations do not establish a passing result. |
| DeepSeek V4 | Shared text probe/comparator | A pinned complete-model independent runner/result is not recorded. Text, encoded GGUF and embedded prediction remain numerical acceptance gaps. |
| GPT-OSS | Shared text route; native MXFP4 manifest profile | Compare the same MXFP4 artifact; a BF16 comparison is a separate measurement. Manifest is a route, not a passing result. |
| Gemma 4 and assistant | Shared text route; `gemma4_audio_reference.py`; `gguf_image_reference.cpp` with RGB8 and PCM input; `speculative_reference` and pinned assistant manifest | See Gemma 4 E2B [SafeTensors audio](candle-cpu-validation.md#gemma-4-e2b-audio-safetensors), [GGUF audio](candle-cpu-validation.md#gemma-4-e2b-audio-gguf), [GGUF vision](candle-cpu-validation.md#gemma-4-e2b-vision-gguf), and [assistant control](candle-cpu-validation.md#embedded-prediction-and-conditioned-assistants). Released video and independent assistant score parity remain unvalidated. |
| K2 Horizon dense/MoE/MoVA | `k2_checkpoint_parity`, publisher `k2_horizon_reference.py` | [K2 Horizon](k2-horizon-validation.md) and compact released-result manifests record exact SafeTensors/GGUF evidence and remaining variants. Reduced synthetic FP8 matrices are not released parity. |
| Kimi Linear | Shared text route; pinned publisher remote-code manifest case | Manifest records the source and workload. Released encoded GGUF numerical acceptance is unvalidated. |
| LFM2/LFM2.5 dense/MoE | Shared text route; released `chunked_prefill` acceptance and `prefill_reference.py` | [LFM2](lfm2-prefill-validation.md) records a released 350M checkpoint widened exactly to F32, full prefill scores and three cached steps. This does not validate released BF16 or quantized execution. |
| LFM3 text/base | Shared `checkpoint_probe`, `reference_runner.py`, `prefill_reference.py`; `gguf_reference.cpp` for same-artifact GGUF comparisons | [LFM3](lfm3-validation.md) records released instruction weights widened exactly to F32, full vocabulary prefill and eight cached steps on CPU and precise Metal, plus same-artifact Q4_K_M Metal comparison. Other family tasks require separate evidence. |
| LFM3 VL | `lfm3_vision_reference.py --conditional` and native `lfm3_vision_reference --released-checkpoint` | [Mixed image and video conditioning](lfm3-validation.md#mixed-image-and-video-conditioning) records released SafeTensors widened to F32, full CPU prefill and eight cached rows, and matching greedy IDs. The case uses already sized frames and expanded tokens. |
| LFM3 Audio | `lfm3_audio_reference.py`, native `lfm3_audio_reference` and the same-artifact llama.cpp score and PCM runners | [Floating Audio](lfm3-validation.md#mixed-speech-input-and-feedback) covers resident mixed prefill, eight cached steps, deterministic depth sampling, PCM and speech feedback. [Q4_K_M Audio](lfm3-validation.md#q4_k_m-mixed-audio-scores) matches mixed prefill and eight cached score rows. [Q4_K_M depth](lfm3-validation.md#q4_k_m-depth-decoder) matches all greedy reveals, with one llama.cpp row outside tolerance and decoded F32 passing against the publisher model. [Q4_K_M replay](lfm3-validation.md#resident-q4_k_m-audio-replay) matches speech output after restore and fork with resident, host-layerwise and disk-streamed language blocks and, in separate runs, bounded speech input, depth/feedback and codec weights. [Other published Audio GGUF layouts](lfm3-validation.md#bf16-f16-q4_0-and-q8_0-audio-parity) pass mixed scores, depth and streaming PCM. [Q4_K_M distributed replay](lfm3-validation.md#q4_k_m-tensor-cohort-replay) matches serial speech frames and PCM for TP=2, PP=2 and combined TP=2/PP=2, with replicated speech components. Combined placement matches serial output with all components host-layerwise or disk-streamed. It also matches text token IDs and rejects divergent active depth decisions on every rank. [Native BF16](lfm3-validation.md#native-bf16-conditional-comparison) passes all conditional score rows on CPU and precise Metal and matches every greedy code ID. The runner uses F32 LiquidCodec arithmetic. |
| Nemotron H | Shared text route; pinned dense/MoE manifest cases | Independent reference follows the exact decode path. A manifest case does not establish a result for every H variant or GGUF encoding. |
| Nemotron Labs Diffusion | `nemotron_diffusion_reference.py`, `nemotron_diffusion_reference`, `nemotron_generation_modes`; Pixtral reference runner | [Nemotron Diffusion](nemotron-labs-diffusion-validation.md) records released causal/diffusion, adapter and image-context results, including independently decoded GGUF artifacts. Native distributed released parity remains unvalidated. |
| DiffusionGemma | `diffusion_gemma_reference.py`, native reference example and `released_reference_acceptance` tests | [DiffusionGemma](diffusion-gemma-validation.md) pins official/GGUF artifacts and independent implementation. Context, refinement feedback and output scores are the applicable complete-model contract. Native distributed released parity is unvalidated. |
| Inkling | Shared text probe/comparator; pinned publisher manifest case | Publisher custom architecture/reference compatibility is required. Complete media and encoded GGUF numerical acceptance are unvalidated. |
| Inkling 2 Mini | [Pinned Transformers reference](../validation/inkling2_mini_reference.py), [same-artifact llama.cpp reference](../validation/gguf_reference.cpp), [MLX-VLM DSpark reference](../validation/inkling2_mini_dspark_reference.py) | Released text acceptance covers MLX CPU. [Image-conditioned acceptance](#inkling-2-mini-image-conditioned-inputs) exercises both released layouts on local MLX CPU, TP=2 and TP=2/PP=2. [DSpark acceptance](#inkling-2-mini-dspark) covers the publisher sidecar and compares local and native rank execution. [Metal acceptance](#inkling-2-mini-metal) records the single-device results. |
| Muse Glimmer | Shared text probe/comparator; pinned manifest | Complete image/video and encoded GGUF numerical acceptance are unvalidated. Text-only execution is insufficient media evidence. |
| Muse Spark Open and assistants | `validation/muse_spark_*reference*.py`, native target/assistant reference examples | [Compact acceptance results](../validation/fixtures/muse-spark/acceptance-results.json) retain the measured scopes and source pins. Those scopes do not establish every artifact/layout. |
| Moshi, PersonaPlex | `moshi_mlx_token_fixture.py`, `personaplex_torch_fixture.py`, released realtime acceptance; `personaplex_pytorch_backend_reference.py` | Compare frame score rows and cached text/audio decisions, with exact prompt conditioning. MLX-token agreement alone is not an independent numerical reference. PersonaPlex quantization quality is separate from same-artifact execution acceptance. |
| LiquidCodec | `lfm3_liquid_reference.py` and native `lfm3_liquid_reference --neural` | [LiquidCodec](liquid-codec-validation.md) records complete resident F32 encoding, finite/cached decoding, exact codes and flush counts on CPU and precise Metal. The [Audio replay](lfm3-validation.md#q4_k_m-tensor-cohort-replay) covers the integrated GGUF synthesis decoder. Native BF16 and bounded standalone encoding remain unvalidated. |
| Mimi | Complete codec path in the PersonaPlex PyTorch/native reference and evaluation tools | Codec acceptance compares the same released weights, code IDs and decoded PCM over streaming frames. Synthetic codec unit equations do not establish released codec parity. |
| EAR encoder/decoder and PRVQ; VoiceChat | Released VoiceChat CLI route and pinned NVIDIA [source identities](../eredu-evaluation/fixtures/voicechat/sources.json) | [VoiceChat](voicechat-validation.md) records execution evidence. Independent complete-model speech/codec numerical parity remains unvalidated for official, packed SafeTensors and GGUF artifacts. No extracted-component fixture substitutes for this gap. |

## Reproduce one acceptance case

For manifest-backed text cases, use the existing one-case driver in
[validation/VALIDATION.md](../validation/VALIDATION.md). Select one layout and
workload that resolves the uncertainty under investigation. Keep its checkpoint,
derived weights, full score tensors and detailed traces outside the repository.

For an already pinned local text checkpoint, the common route is:

```sh
export ACCEPTANCE_ROOT=/private/tmp/eredu-family-acceptance
mkdir -p "$ACCEPTANCE_ROOT"
cargo run --release -p eredu --no-default-features --features mlx,accelerate --example checkpoint_probe -- \
  --model "$PINNED_CHECKPOINT" --device cpu --input-ids 1,3,2 \
  --decode-steps 8 --warmup-runs 0 --output "$ACCEPTANCE_ROOT/native"
python validation/reference_runner.py --probe "$ACCEPTANCE_ROOT/native.json" \
  --device cpu --dtype bfloat16 --attn-implementation eager --local-files-only \
  --warmup-runs 0 --output "$ACCEPTANCE_ROOT/reference"
cargo run -p eredu-evaluation --bin eredu-parity -- \
  --actual "$ACCEPTANCE_ROOT/native.json" --reference "$ACCEPTANCE_ROOT/reference.json" \
  --relative-l2-max 0.02 --cosine-similarity-min 0.999 \
  --top-k 5 --top-k-overlap-min 4 --output "$ACCEPTANCE_ROOT/comparison.json"
```

Use the family's pinned reference environment and tolerance profile. The common
BF16 thresholds above are not a quantized acceptance profile. For GGUF or packed
SafeTensors, the reference executes the same encoded artifact or independently
decodes those exact bytes. Comparing with a different BF16 checkpoint measures
quantization loss instead. Media and assistants use the family-specific route
and preserve exact prepared inputs and proposal/verification histories.

Retain only compact provenance and result summaries: source hashes/revisions,
reference implementation/version, reproducible invocation, workload identity,
unchanged thresholds, per-phase maxima and token agreement, and the precise
validation scope. A missing checkpoint, reference runtime or native device is a
validation gap, not a passing synthetic substitute.

### Inkling 2 Mini reference inputs

To diagnose a failed score comparison, pass `--activation-prefix decoder.` to
the shared `checkpoint_probe` example and `--activations` to the corresponding
reference exporter. Use the same prompt and teacher-forced decode IDs for both
runs. Both exporters record F32 activations in the logits SafeTensors file as
`activations.<invocation>.<logical_visit>`. Invocation zero is prefill and
invocation one is the first cached decode. Each loop visit has its own number.
The probe caps activation bytes at 64 MiB and includes capture work in its
timings. Use short prompts for this diagnostic.

Run `eredu-parity --actual ACTUAL.json --reference REFERENCE.json --output REPORT.json`
to report the first unequal activation in each invocation. The report includes
its absolute and relative error when the tensors can be compared. Traces must
cover the same visits. The activation diagnostic leaves the score acceptance
result and the shared 2% tolerance unchanged.

For the SafeTensors fixture below, add `--activations` to the reference command
and record the matching Eredu trace with the shared probe.

```sh
cargo run --profile conformance -p eredu --no-default-features --features mlx \
  --example checkpoint_probe -- \
  --model "$ACCEPTANCE_ROOT/inkling2-mini" --device cpu --warmup-runs 0 \
  --input-ids 1,3,2 --teacher-forced-ids 1,68014,220,150644 \
  --activation-prefix decoder. --output "$ACCEPTANCE_ROOT/inkling2-actual.json"
```

The probe also accepts a JSON `ExpertCachePlan` via `--expert-cache-plan` to
pin bounded expert residency for a trace.

The SafeTensors score runner uses Transformers commit
`046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3` with eager attention and grouped
expert matmul. With that checkout on
`PYTHONPATH` and a reference environment containing PyTorch and SafeTensors,
download the pinned Mini release and emit all prefill rows and four cached
score rows to the acceptance directory.

```sh
hf download thinkingmachines/Inkling-2-Mini \
  config.json hf_quant_config.json model.safetensors.index.json model-00001-of-00001.safetensors \
  tokenizer.json tokenizer_config.json \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-mini"
python validation/inkling2_mini_reference.py "$ACCEPTANCE_ROOT/inkling2-mini" \
  "$ACCEPTANCE_ROOT/inkling2-reference" --decode-steps 4 --threads 12 \
  --prompt 1,3,2 --fed-token-ids 1,68014,220,150644
```

The reference records the model's greedy IDs alongside the supplied inputs at
each cached step. The measurements use PyTorch `2.13.0`, SafeTensors `0.8.0`,
and 12 reference CPU threads.

Use the fixed-prefix reference to check the last prefill score row and four
cached rows across the full vocabulary. The native Ring fixture replays the
same prompt with two tensor ranks and with two tensor ranks per pipeline
stage across four ranks. The publishing rank must match the independent
reference and the single-process run under the shared 2% relative L2
tolerance, with the same greedy token IDs on every row.

```sh
EREDU_INKLING2_MINI_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_INKLING2_MINI_REFERENCE="$ACCEPTANCE_ROOT/inkling2-reference.safetensors" \
cargo test --profile conformance -p eredu --no-default-features --features mlx,distributed \
  --test native_ring inkling2_mini::released_mini_prefill_and_cached_decode -- --exact --ignored
```

Against the pinned Transformers reference, the single-process MLX CPU session
has relative L2 errors of `0.009607`, `0.016451`, `0.006597`, `0.011950`,
and `0.015030` across the final prefill row and four cached decode rows. All
five top-five token sets and greedy IDs agree
(`[1, 68014, 220, 150644, 196979]`). Native TP=2 and TP=2/PP=2 each report
relative L2 errors of `0.009759`, `0.016517`, `0.006807`, `0.012079`, and
`0.015068` against Transformers and at most `0.001663` against the serial
session. Both preserve all five greedy IDs.

The independent GGUF reference uses the IQ4_NL target from
`ggml-org/Inkling-2-Mini-GGUF` revision
`e8a2cecf0e78914f07cc27b9be711a9b2c7561d9` and llama.cpp release `b12606`.
The target SHA-256 is
`cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`.
Build the shared reference exporter against that release's headers and library
and run the prompt `[1]` followed by four cached decode steps with F32 KV and
flash attention disabled. The exported JSON records the supplied tokens and the
greedy result at each step.

```sh
hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf \
  --revision e8a2cecf0e78914f07cc27b9be711a9b2c7561d9 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-gguf"
c++ -std=c++17 validation/gguf_reference.cpp \
  -I "$LLAMA_SOURCE/include" -I "$LLAMA_SOURCE/ggml/include" \
  -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml-base \
  -o "$ACCEPTANCE_ROOT/gguf-reference"
"$ACCEPTANCE_ROOT/gguf-reference" \
  "$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
  "$ACCEPTANCE_ROOT/inkling2-gguf-reference.safetensors" 1 12813,21588,1,25 cpu
EREDU_INKLING2_MINI_GGUF_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
EREDU_INKLING2_MINI_GGUF_REFERENCE="$ACCEPTANCE_ROOT/inkling2-gguf-reference.safetensors" \
cargo test --profile conformance -p eredu --no-default-features --features mlx,distributed \
  --test native_ring inkling2_mini::released_mini_gguf_prefill_and_cached_decode -- --exact --ignored
```

The single-process MLX CPU session has relative L2 errors of `0.002811`,
`0.006820`, `0.008295`, `0.014115`, and `0.009322` against llama.cpp across
the final prefill row and four cached decode rows. Each row shares at least
four of its top-five token IDs, and the greedy IDs agree
(`[12813, 21588, 1, 25, 196980]`). The text runner also exercises native
TP=2 and TP=2/PP=2. [Distributed image execution](#distributed-image-execution)
records results for native ranks retaining full-width packed expert dots.

#### Expert-parallel text execution

Set `EREDU_MINI_EXPERT_PARALLEL=1` on either native text command above to
test EP=2 and TP=2/PP=2/EP=2 on MLX CPU. Each rank uses direct disk streaming
with an 8 GiB ordinary weight budget and a 2 GiB device expert cache.
The publishing rank compares the final prefill score row and four cached
decode rows with single-rank Eredu and the pinned independent reference.
The checks require the shared 2% relative L2 tolerance and identical greedy
token IDs.

| Released checkpoint | Independent reference | Maximum relative L2 at EP=2 | Maximum relative L2 at TP=2/PP=2/EP=2 |
| --- | --- | ---: | ---: |
| Publisher SafeTensors | Pinned Transformers | 0.000001373% | 0.000001373% |
| IQ4_NL GGUF | llama.cpp `b12606` | 0.000016025% | 0.000016025% |

Both layouts match all five single-rank score rows exactly for each checkpoint.
They also preserve all five greedy IDs against the independent reference.

### Inkling 2 Mini structured chat

The published chat template leaves the first assistant header to the model.
Eredu recognizes the rendered framing and uses the shared Inkling parser
for reasoning, visible text, and tool calls in ordinary and controlled generation.
The released-metadata check replays token IDs with the publisher tokenizer
through semantic output and validates a required tool call against the compiled grammar.

```sh
hf download thinkingmachines/Inkling-2-Mini \
  config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-chat"
EREDU_INKLING_MODEL_DIR="$ACCEPTANCE_ROOT/inkling2-chat" \
cargo test -p eredu --no-default-features --lib \
  inkling_real_checkpoint_template_is_recognized -- --ignored
```

### Inkling 2 Mini image-conditioned inputs

The local MLX CPU acceptance cases submit RGB8 through the routed multimodal
session. The 73 × 38 image yields two padded 40 × 40 tiles. The 347 × 247 GGUF
fixture yields 63 tiles in a 9 × 7 grid and exercises the odd-row packed
reduction after patch merging. Each run compares scores over the full
200,058-token vocabulary at the last prefill position and at four cached
decode steps, with strict greedy token agreement. The same score thresholds
apply as for text, including the 2% relative L2 limit.

The raw RGB processor accepts a `ProcessorRequestBudget` through the media
load request. It checks decoded input bytes, host buffers, tensor payload
bytes, planning items, and decoder positions before allocating normalized
tiles. Vision weights follow the model load policy. The decoder's input stage
owns the vision stem, blocks, and projector as separate weight units.

Use Thinking Machines' SafeTensors release as the reference for the model
equations and image handling. The pinned Transformers checkout loads the
release's processor configuration and runs its image processor with Pillow
and Torchvision. The GGUF comparison uses llama.cpp to measure the same
encoded artifact, including the IQ4_NL checkpoint and
`mmproj-Inkling-2-Mini-Q8_0.gguf` from the same GGUF repository revision.
The projector SHA-256 is
`233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb`.
Build the multimodal exporter against llama.cpp `b12606`, including its
`mtmd` library.

Both Eredu cases use MLX CPU. The admitted embedding-normalization gain
selects decoder activation arithmetic. The publisher checkpoint's BF16 gain
selects BF16 rounding, and the tested IQ4_NL release's FP32 gain selects FP32
activations with ordered reductions. Q8_0 attention weights bind to the packed
linear operator by their block encoding. The IQ4_NL and Q8_0 expert banks bind
to a grouped projection that quantizes its activation rows to Q8. The projector
uses FP32 arithmetic with binary16 patch samples based on its FP32 patch
weights and planar convolution geometry. The 140 little-endian Q8_0
projector matrices keep their packed blocks through load planning. The
transformer uses the shared paired-block arithmetic, and the post-merge
matrices use the serial packed reduction for two tile rows and the
paired-block reduction for 63 tile rows.
Their weight storage is 0.31 GiB compared with 1.18 GiB for FP32 expansion.

```sh
hf download thinkingmachines/Inkling-2-Mini processor_config.json \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-mini"
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf \
  --revision e8a2cecf0e78914f07cc27b9be711a9b2c7561d9 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-gguf"
python - "$ACCEPTANCE_ROOT/inkling2.rgb" "$ACCEPTANCE_ROOT/inkling2-odd.rgb" <<'PYTHON'
from pathlib import Path
import sys

for path, width, height in ((sys.argv[1], 73, 38), (sys.argv[2], 347, 247)):
    Path(path).write_bytes(bytes(
        (x * 17 + y * 23 + channel * 41) % 256
        for y in range(height) for x in range(width) for channel in range(3)
    ))
PYTHON
python validation/inkling2_mini_reference.py "$ACCEPTANCE_ROOT/inkling2-mini" \
  "$ACCEPTANCE_ROOT/inkling2-safe-image" --decode-steps 4 --threads 12 \
  --prompt 1,200005,3,2 --image-after 2 \
  --image-rgb "$ACCEPTANCE_ROOT/inkling2.rgb" --image-size 73,38
c++ -std=c++17 -DEREDU_MTMD_VIDEO_API validation/gguf_image_reference.cpp \
  -I "$LLAMA_SOURCE/include" -I "$LLAMA_SOURCE/ggml/include" \
  -I "$LLAMA_SOURCE/tools/mtmd" \
  -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lmtmd -lllama -lggml-base \
  -o "$ACCEPTANCE_ROOT/gguf-image-reference"
printf '%s' '<|startoftext|><__media__> Describe the colors.' \
  > "$ACCEPTANCE_ROOT/inkling2-image-prompt.txt"
"$ACCEPTANCE_ROOT/gguf-image-reference" \
  "$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
  "$ACCEPTANCE_ROOT/inkling2-gguf/mmproj-Inkling-2-Mini-Q8_0.gguf" \
  "$ACCEPTANCE_ROOT/inkling2.rgb" 73 38 "$ACCEPTANCE_ROOT/inkling2-image-prompt.txt" \
  "$ACCEPTANCE_ROOT/inkling2-gguf-image.safetensors" 5 --image-embeddings --decode-tokens=68014,27,91,2689
"$ACCEPTANCE_ROOT/gguf-image-reference" \
  "$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
  "$ACCEPTANCE_ROOT/inkling2-gguf/mmproj-Inkling-2-Mini-Q8_0.gguf" \
  "$ACCEPTANCE_ROOT/inkling2-odd.rgb" 347 247 "$ACCEPTANCE_ROOT/inkling2-image-prompt.txt" \
  "$ACCEPTANCE_ROOT/inkling2-gguf-image-odd.safetensors" 5 --image-embeddings \
  --decode-tokens=68014,371,150641,151600

EREDU_MINI_VISION_RGB="$ACCEPTANCE_ROOT/inkling2.rgb" \
EREDU_MINI_VISION_SAFETENSORS="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_MINI_VISION_SAFE_REFERENCE="$ACCEPTANCE_ROOT/inkling2-safe-image.safetensors" \
EREDU_MINI_VISION_GGUF="$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
EREDU_MINI_VISION_PROJECTOR="$ACCEPTANCE_ROOT/inkling2-gguf/mmproj-Inkling-2-Mini-Q8_0.gguf" \
EREDU_MINI_VISION_GGUF_REFERENCE="$ACCEPTANCE_ROOT/inkling2-gguf-image.safetensors" \
EREDU_MINI_VISION_ODD_RGB="$ACCEPTANCE_ROOT/inkling2-odd.rgb" \
EREDU_MINI_VISION_GGUF_ODD_REFERENCE="$ACCEPTANCE_ROOT/inkling2-gguf-image-odd.safetensors" \
cargo test -p eredu --no-default-features --features mlx,image \
  --test released_reference_acceptance inkling2_vision -- --ignored --nocapture --test-threads=1
```

For the CPU repacking comparison, keep the same decode IDs and add
`--no-repack` to the exporter invocation with a separate output stem.
The JSON records the repacking setting, the IDs fed back during decode,
and the greedy IDs computed from each score row. Compare the two exports
with `eredu-parity`. The release acceptance test requires the CPU reference
with repacking enabled, F32 K/V storage, and flash attention disabled.

For the pinned llama.cpp CPU build with Apple Accelerate and Metal disabled,
repacking selects CPU_REPACK and
`iq4_nl_4x4` for the IQ4_NL expert banks. With repacking disabled, the same
weights are mapped into CPU buffers. The two modes produce bit-identical
projected image embeddings and the same five greedy IDs. Their full scores
differ by 5.914% on prefill and by 15.855%, 3.596%, 2.448%, and 3.418%
on the four cached rows, relative to the repacked scores. At cached step 1,
the two references are far enough apart that any score row must differ from
at least one of them by 7.711% or more. The 2% numerical acceptance criterion
therefore identifies an exact CPU execution setting in addition to the
artifact and llama.cpp revision.

An isolated reference run disables automatic repacking and uses a
`tensor_buft_overrides` rule with the CPU_REPACK buffer type for
`^blk\.([0-9]|1[0-9])\.ffn_(gate_up|down)_exps\.weight$`. The log confirms
exactly 40 IQ4_NL matrices in the repacked buffer and all other weights
outside it. During step 1, this run differs from all-repacking-disabled
scores by 11.180% and from the default repacked scores by 6.878%.

To measure cross-format drift, use the GGUF exporter's exact text spans and
teacher-forced decode IDs with the publisher checkpoint. This compares
different encodings and execution arithmetic, so the same-artifact acceptance
case remains the GGUF correctness check.

```sh
python validation/inkling2_mini_reference.py "$ACCEPTANCE_ROOT/inkling2-mini" \
  "$ACCEPTANCE_ROOT/inkling2-image-publisher" --decode-steps 4 --threads 12 \
  --prompt 27,91,1424,277,911,91,29,200005,187039,149876,160200,13 \
  --image-after 8 --fed-token-ids 68014,27,91,2689 \
  --image-rgb "$ACCEPTANCE_ROOT/inkling2.rgb" --image-size 73,38
eredu-parity --actual "$ACCEPTANCE_ROOT/inkling2-gguf-image.json" \
  --reference "$ACCEPTANCE_ROOT/inkling2-image-publisher.json" \
  --output "$ACCEPTANCE_ROOT/inkling2-image-cross-format.json"
```

With those matched inputs, the released GGUF and publisher checkpoints'
projected image rows differ by 1.973% relative L2. The GGUF reference's score
errors against the publisher checkpoint are 16.841% for prefill and 22.241%,
20.166%, 5.591%, and 6.066% for cached decode. The greedy prefill IDs differ
(68014 for GGUF and 198 for SafeTensors), and all four cached greedy IDs agree
under teacher forcing. These cross-format values include both conversion and
implementation effects.

To isolate decoder differences, add `--activations` to both image reference
commands. The exporters save the reference's projected image rows as
`input.image_embeddings.0` and the decoder outputs by logical visit. Replay
the image rows at the original position among the text spans.

```sh
cargo run --profile conformance -p eredu --no-default-features --features mlx,image \
  --example checkpoint_probe -- \
  --model "$ACCEPTANCE_ROOT/inkling2-mini" --device cpu --warmup-runs 0 \
  --image-reference "$ACCEPTANCE_ROOT/inkling2-safe-image.json" \
  --activation-prefix decoder. --output "$ACCEPTANCE_ROOT/inkling2-safe-image-replay"
cargo run --profile conformance -p eredu --no-default-features --features mlx,image \
  --example checkpoint_probe -- \
  --model "$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
  --projector "$ACCEPTANCE_ROOT/inkling2-gguf/mmproj-Inkling-2-Mini-Q8_0.gguf" \
  --device cpu --warmup-runs 0 --activation-prefix decoder. \
  --image-reference "$ACCEPTANCE_ROOT/inkling2-gguf-image.json" \
  --output "$ACCEPTANCE_ROOT/inkling2-gguf-image-replay"
eredu-parity --actual "$ACCEPTANCE_ROOT/inkling2-safe-image-replay.json" \
  --reference "$ACCEPTANCE_ROOT/inkling2-safe-image.json" \
  --output "$ACCEPTANCE_ROOT/inkling2-safe-image-parity.json"
eredu-parity --actual "$ACCEPTANCE_ROOT/inkling2-gguf-image-replay.json" \
  --reference "$ACCEPTANCE_ROOT/inkling2-gguf-image.json" \
  --output "$ACCEPTANCE_ROOT/inkling2-gguf-image-parity.json"
```

The projected-image replay covers 48 logical visits in each of the five
invocations. The SafeTensors decoder's two-component FP32 tanh reproduces
all 110,592 captured controller gate values. A replay with scalar tanh
changes two normalized BF16 query values at visit 27. The resulting
prefill K/V and convolution differences reach the cached output at visit
28.

In the scalar-tanh replay at cached step 3, the visit 28 decoder input,
Q/K/V projection inputs, and query, relative, and sink projections match the
publisher reference bit for bit. The six prefill rows differ in 1,707 of
6,144 key elements and 1,859 of 6,144 value elements. The prefill K/V
substitution reduces the relative L2
error of the attention value product from 0.454% to 0.032%. The two earlier
decode rows and the visit's convolution histories still differ. With all K/V
rows and the consumed convolution histories matched, the entire visit,
including its routed feed-forward output, matches bit for bit. Matching
the incoming visit 27 prefill output reproduces the visit 28 cache
writes, including its convolution history.

At visit 29, matched residual states and scores isolate the first
feed-forward input difference to the sum of the softmax exponentials.
The SafeTensors decoder accumulates four FP32 lanes and merges the even
and odd lanes. This reproduces the publisher's residual mixture bit
for bit on the captured rows while preserving the BF16 inputs to the
feed-forward branch.

All 9,600 binary16 patch inputs match the pinned llama.cpp image replay.
The projector selects a planar reduction from the FP32 patch weight's
shape and dtype. Its 64-value FP32 dot blocks and FP64 accumulation
reproduce all 8,192 patch outputs and all 9,216 values after positional
addition bit for bit. An ordinary dense product on the same samples
differs in 7,445 patch values. The shared blocked FP32 layer normalization
reproduces all 9,216 values bit for bit before the transformer and before
attention in the first block. The first block's pre-feed-forward norm also
matches all 9,216 values when given the reference residual. On nine matched rows,
all 9,216 activation codes and 288 binary16 scales agree with the pinned
CPU quantizer. The serial packed reduction differs in 20,986 of 27,648
dot outputs before bias. The reference uses a single-row packed dot for
the odd row count, with four FP32 fused accumulators for even blocks and
four for odd blocks. Summing each group before combining them and adding
the bias reproduces all 27,648 values bit for bit. With the reference
query and key inputs, an FP32 angle recurrence and a fused first product
in the rotation reproduce all 18,432 rotary outputs bit for bit.

With identical rotated queries, keys, and values, the ordered path
matches all 1,296 query-key products and probabilities and all 9,216
attended values. The score product uses sixteen fused lanes, the softmax
uses four-value exponential groups with a scalar tail and FP64 mass,
and the value product reduces in raster key order. Attention retains one
probability row at a time. The projector restores tile order before
merging patches. Matched post-merge inputs reproduce all 8,192 first
projection outputs and all 4,608 final outputs with the serial packed
dot. The shared erf GELU reproduces every Q8_0 code and scale in the first
block and post-merge activation replays.

The full ordered projector replay reproduces all 4,608 projected
feature values bit for bit.

On the eight-token opening span at logical visit 0, the normalized attention
input and the packed Q, K, V and relative projections match llama.cpp
bit for bit. With identical projection rows, the ordered FP32 static short
convolution rounds each tap product, accumulates taps from oldest to newest,
then scales the residual by the rounded FP32 reciprocal. This reproduces
all 8,192 key and all 8,192 value convolution outputs. The attention residual
entering the feed-forward depth mix also matches all 18,432 values.
With matched inputs, wide accumulation of the FP32 squares reproduces all
8,192 value RMS outputs and the ordered sum of squares reproduces all 3,072
clipped relative-vector values. The feed-forward depth replay reproduces all
36,864 normalized state values, 16 scores, 16 probabilities, and 18,432
mixed values bit for bit. Replaying 120 depth reads on the opening span
also reproduces the scores, probabilities, and mixtures exactly across
the captured two- through five-state banks.

With reference image embeddings, the opening text span writes bit-identical
K/V at logical visit 0, and all 18,432 normalized router inputs agree.
The combined expert output differs by 0.013108% relative L2. Matching the
input, expert IDs, and routing coefficients gives 0.013109%. The reference
repacked IQ4_NL 4×4 grouped matrix product reproduces all captured gate/up
and down projections in the first four visits on each of the three spans.
Eredu's grouped FP32 product with decoded IQ4_NL weights differs by
1.85e-7 relative L2 on the last four opening tokens at visit 0. Two 32-value
blocks in the downstream Q8 activation change their binary16 scales on
these rows while retaining the same integer codes. Giving Eredu's SiTU
operator the exact reference gate/up projections reproduces all 73,728
Q8-rounded activation values at visit 0.

On the opening span, K/V error reaches 0.031% and 0.039% at visit 1, and its
feed-forward output error reaches 0.543%. Matching that visit's normalized
router input, expert IDs, and coefficients reduces the feed-forward error
to 0.00171%. Supplying the reference combined expert outputs before
convolution at visits 0 and 1 reproduces both visit outputs bit for bit.
The new keys at visits 1 and 2 are within 0.000004% and their values match
exactly. Errors recur at visit 2. With these two substitutions across all
three spans, the final prefill score error is 4.437%, compared with 3.694%
with reference image embeddings alone.

At cached decode step 1, the visit 0 replay uses the normalized reference
inputs and all 14 reference prefill K/V rows. Eredu's new key and value agree
bit for bit, as do its query and clipped relative vector. The ordered FP32
relative projection reproduces all 360 visible relative biases after
subtracting the learned sink. The shared ordered score and value products
and the softmax with a zero-logit sink reproduce all 3,072 attention output
values bit for bit.

In the full step 1 replay, Eredu and llama.cpp consume token 68014 and the
same checkpoint and projector bytes. The dense-expert diagnostic uses ordered
FP32 activations and packed Q8_0 attention, with IQ4_NL experts expanded to
FP32. Substituting the prefill state read during decode, including the 14 K/V
rows and short-convolution history at each logical visit, reduces its score
error from 11.616% to 1.418%.
The replay aligns llama.cpp cache slots to Eredu logical visits. Replacing
only the projected image embeddings gives 11.886%. Replacing only the expert
IDs and coefficients during decode gives 10.132%.

The first changed expert is at logical visit 2. The reference ranks expert 76
ahead of expert 70 for the eighth slot by 0.000140. Applying the same router
equation to Eredu's incoming row reverses that ordering. The feed-forward
branch differs by 3.906% with Eredu's routing and 1.478% with the reference
routing. The native run changes expert sets at eight visits. With the
reference prefill state, all 48 expert sets agree.

For the eight-token opening span at logical visit 1, replaying identical
residual states isolates the first mismatch to the attention depth mix's
unweighted RMS reduction (2.03e-8 relative L2). Widening the sum of FP32
squares and using the reference dot and softmax order reproduces all 18,432
normalized attention input values. The packed Q, K, V, and relative
projections already match with identical inputs. Separately accumulating the
four convolution taps in causal order and multiplying by the rounded inverse
scale reproduces all 8,192 values of each key and value convolution. When
the attention output is held fixed, the same ordered residual mix reproduces
all 18,432 router input values.

The reference centers the relative bias on the sink logit before adding it
to the scaled query-key score. With reference clipped Q, K, V, and relative
vectors, that score order and the reference softmax and value reductions
reproduce all 24,576 attended values. In the current decoder, one 32-value
block in the last row of the gated attention output crosses a binary16
rounding boundary for the packed output projection's Q8 activation scale.
All 32 integer codes agree. The resulting projection error is 1.35e-5
relative L2 on these matched inputs. The matched replay with reference
clipping and gate arithmetic reproduces the complete path from the incoming
residual states through the attention output and every router input value
bit for bit.

At logical visit 1, replaying the same eight normalized FP32 rows into both
routers gives a logit difference of 7.09e-7 relative L2 with identical selected
expert IDs. A sixteen-lane fused dot reproduces all 1,024 reference router
logits exactly. The decoded gate/up projection differs by 1.82e-7 relative L2.
That difference moves one 32-value activation block across a binary16 scale
rounding boundary, even with the reference activation formula. The packed
integer dot reproduces all 147,456 reference gate/up values on these rows.
With both dot products matched, the Q8 input to the down projection is
bit-identical and the combined routed output differs by 1.56e-7 relative L2.

The tested decoder uses the shared packed-linear operator for 176 Q8_0
attention matrices, including the dynamic key and value convolution
projections. Their checkpoint payload totals 0.64 GiB. The equivalent F32
matrices occupy 2.41 GiB. Its shared expert-bank projection retains
little-endian IQ4_NL and Q8_0 blocks. On MLX CPU and Metal, the packed
grouped operator quantizes activation rows once and accumulates each
block's integer products before applying the two scales. Ordered FP32
query, key, and relative clipping uses the same blocked reduction. The
dense router uses the shared sixteen-lane fused FP32 projection, direct
scalar sigmoid, and blocked normalization of selected scores. The FP32
attention gate uses the same scalar sigmoid. Ordered SiTU uses scalar
sigmoid and tanh with rounded reciprocal scales. The dynamic K/V
convolution accumulates static and input-dependent products separately.

In a diagnostic run with native router score normalization, the image
span at visit 1 has bit-identical router inputs, selected scores, expert
IDs, and down projections. Six of sixteen routing coefficients differ.
The reference's blocked FP32 reduction reproduces both selected-score sums
bit for bit. The resulting mixture drift changes one FP16 Q8 activation scale
at visit 2, with identical integer codes. Supplying the reference normalized
inputs and opening-span K/V for visit 2 produces bit-identical attention
values and output projections on both image rows.

The opening text span at visit 8 has a bit-identical router input.
The ordered SiTU equation reproduces all 73,728 reference activation
values for matched gate and up projections. Dividing by the caps
changes 15,833 values in that comparison. At the first dynamic
convolution, visit 5, separate accumulation and reciprocal residual
scaling reproduce all 30,720 captured pre-clip key and pre-normalization
value outputs over the three prefill spans and first cached step. With
matched K/V, the sixteen-lane relative-attention reduction reproduces all
46,080 output values from the reference probabilities.

At the start of the second loop pass, visit 18, matched controller
inputs reproduce the reference RMS normalization, sixteen-lane
projections, and scalar tanh bit for bit. Subtracting the forget product
from the input before adding the gain product reproduces all 138,240
captured outputs across the four controllers. Multiplying the input
by the rounded complement of the forget gate changes 40,925 values.

With matched projected image rows, all 240 decoder activations agree bit
for bit across 48 logical visits in prefill and four cached decode steps.
Prefill score error is 0.0000738% and all four cached score errors are
below 0.000018%. All five greedy IDs agree.

On an Apple M3 Ultra using the MLX CPU backend and fully resident weights,
two warmed `checkpoint_probe` runs per variant give median prefill times of
8.06 s with decoded attention and 7.51 s with packed attention over 55 tokens.
Cached decode over the same 12 teacher-forced tokens takes 4.63 s and 5.18 s,
respectively. MLX active memory after load is 98.31 GiB and 96.54 GiB.

All three runs meet the 2% tolerance on prefill and all four cached decode
steps and agree with their reference greedy IDs. The ordered FP32 projector
uses a shared host attention implementation with a single score row of
workspace per invocation in addition to its linear-size tensor buffers.

With identical inputs for the 63-tile fixture, the paired-block arithmetic
reproduces all 258,048 first and 145,152 final post-merge projection values.
The complete 63-tile image features match all 145,152 reference values bit
for bit. The two-tile features also agree bit for bit.

All 258,048 patch projection values agree on the 63-tile fixture. The
two coordinate formulas give the same coordinates on this grid. With
those coordinates held fixed, rounding every bilinear product and sum
separately changes 63,817 of 258,048 position values. The ordered FP32
interpolation divides by the rounded destination-to-source scale and
fuses the three accumulation steps in reference order. This reproduces
the reference position table and position-added patch values bit for bit.

The 63-tile trace also isolates two downstream rounding differences.
Separate platform trigonometric calls in a development build change
952 query and 1,017 key rotation outputs in the first block. The shared
paired sine/cosine table reproduces the reference rotation. The attention
output projection agrees after Q8_0 activation quantization. At the first
feed-forward GELU, the portable error function changes 7,533 of 1,036,288
activation values, including one Q8_0 code from −9 to −8. That code changes
1,016 outputs of the first down projection. The ordered MLX path uses
the platform scalar binary32 error function for the shared GELU and
reproduces the first two blocks' GELU outputs bit for bit.

The routed FFN and loop controllers share the ordered FP32 projection.
On Apple CPUs it uses an aligned Accelerate matrix product for a single
matrix with at least 32 input rows, input features, and output features.
Matched-input replay on the 63 image rows reproduces all 8,064 first-visit
router logits and all 294,336 query-controller projection values at logical
visit 18. On the eight opening text rows, the sixteen-lane fused dot
reproduces these projections bit for bit.

The shared activation runner replays the 63 projected image rows and
matches all 240 decoder activation captures bit for bit across prefill
and four cached steps.

Single instrumented MLX CPU development-build runs measure projector
execution separately from model loading and the text decoder.

| RGB input | Merged tiles | Vision encoder rows | Host attention | Full projector |
|---|---:|---:|---:|---:|
| 73 × 38 | 2 | 9 | 0.123 s | 0.706 s |
| 347 × 247 | 63 | 253 | 43.528 s | 55.276 s |

| Checkpoint and RGB input | Prefill relative L2 | Cached relative L2, steps 1–4 | Greedy IDs |
|---|---:|---|---|
| SafeTensors, 73 × 38 | <0.000002% | <0.000002%, <0.000002%, <0.000002%, 0.852% | `[3, 1, 198, 149860, 149862]` |
| IQ4_NL GGUF with Q8_0 projector, 73 × 38 | 0.0000738% | 0.0000179%, 0.0000151%, 0.0000124%, 0.0000135% | `[68014, 27, 91, 2689, 91]` |
| IQ4_NL GGUF with Q8_0 projector, 347 × 247 | 0.0000780% | 0.0000170%, 0.0000173%, 0.0000172%, 0.0000169% | `[68014, 371, 150641, 151600, 149878]` |

#### Distributed image execution

The native Ring acceptance reuses the 73 × 38 RGB8 fixture and the independent
score rows above. It runs TP=2 and TP=2/PP=2 on MLX CPU. The publishing rank
compares the final prefill score row and four cached decode rows with the
shared 2% threshold and requires exact greedy IDs. The other ranks participate
in every step and return no application scores.

The GGUF reference uses llama.cpp `b12606`, CPU repacking, F32 K/V storage,
and disabled flash attention. On Apple ARM, configure the reference build
with `GGML_NATIVE=ON`, `GGML_ACCELERATE=ON`, `GGML_LLAMAFILE=OFF`, and
`GGML_METAL=OFF` to reproduce the score rows used here.

The publisher SafeTensors fixture uses the pinned Transformers checkout
with PyTorch 2.13.0 and Torchvision 0.28.0 on Apple ARM CPU.

With the corresponding fixture variables from the local run:

```sh
RUST_MIN_STACK=33554432 cargo test --profile conformance -p eredu \
  --no-default-features --features mlx,image,distributed --test native_ring \
  vision_native_ranks -- --ignored --nocapture --test-threads=1
```

| Checkpoint | Native layouts | Prefill relative L2 | Cached relative L2, steps 1–4 | Greedy IDs |
| --- | --- | ---: | --- | --- |
| Publisher SafeTensors | TP=2 and TP=2/PP=2 | <0.000002% | <0.000002%, <0.000002%, <0.000002%, 0.852% | `[3, 1, 198, 149860, 149862]` |
| IQ4_NL GGUF with Q8_0 projector | TP=2 and TP=2/PP=2 | 0.0000738% | 0.0000179%, 0.0000151%, 0.0000124%, 0.0000135% | `[68014, 27, 91, 2689, 91]` |

Set `EREDU_MINI_VISION_STREAMED=1` for the native vision acceptance command
to exercise direct disk streaming with an 8 GiB ordinary weight budget and
a 2 GiB independent expert cache per rank. This case also checks the local
streamed session. Under pipeline parallelism the first stage retains vision
ownership and each tensor rank in that stage streams its own vision units.
The local, TP=2, and TP=2/PP=2 MLX CPU runs report the same five score errors
for each artifact. All five greedy IDs match at the shared 2% tolerance.

| Streamed checkpoint | Prefill relative L2 | Maximum cached relative L2, steps 1–4 |
| --- | ---: | ---: |
| Publisher SafeTensors | 0.00000108% | 0.00000140% |
| IQ4_NL GGUF with Q8_0 projector | 0.0000738% | 0.0000179% |

With the SafeTensors image prompt, a public `LoadedModel` smoke check on
TP=2/PP=2 produces `[3, 1]` in both ordinary and controlled greedy generation
on all four ranks.

### Inkling 2 Mini DSpark

The publisher's Mini SafeTensors release at
`ed40e7da625f594fc9c4990f5f66be24873c22d7` includes `mtp.safetensors` with
SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`.
The same-artifact reference uses MLX-VLM at
`111ac668078e017c9db1eb3936f4d7a6e0a88f89` with MLX 0.32.4 on Metal. It
exports full, pre-sampling proposal scores and verifier decisions for a
greedy continuation with up to three proposals per block.

```sh
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir "$ACCEPTANCE_ROOT/inkling2-mini"
python -m pip install 'mlx==0.32.4' \
  'https://github.com/Neywa-Labs/mlx-vlm/archive/111ac668078e017c9db1eb3936f4d7a6e0a88f89.tar.gz'
python validation/inkling2_mini_dspark_reference.py \
  "$ACCEPTANCE_ROOT/inkling2-mini" "$ACCEPTANCE_ROOT/inkling2-dspark"
EREDU_MINI_DSPARK_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_MINI_DSPARK_REFERENCE="$ACCEPTANCE_ROOT/inkling2-dspark.safetensors" \
RUST_MIN_STACK=16777216 \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,image,tensor-capture --test released_reference_acceptance \
  released_inkling2_dspark_proposals -- --ignored --nocapture
```

The acceptance run uses the local resident target with the sidecar selected
by `DraftingPlan::External`. It compares proposal logits with the shared
checkpoint tolerance and compares the proposed and committed IDs and per-block
acceptance counts. The text-output case exercises a rejected proposal and
continuation after rollback.

MLX CPU matches all 11 proposed IDs and all 12 committed IDs from the
reference. The four blocks accept 3, 0, 3, and 2 proposals. In the rejected
block, the first proposal is rejected and the remaining two are discarded.
The worst full-vocabulary relative L2 error is 1.659%, with a 2% tolerance.
The minimum cosine similarity is 0.999929, and every row shares at least
four of its top five tokens with the reference.

In a public controlled run with the same settings, taking a snapshot after
the first committed token and restoring it reproduces the same remaining 11
tokens. Both continuations accept eight proposals and reject one, and the
complete controlled token sequence matches uninterrupted generation.

The native Ring acceptance binds the same publisher sidecar through
`LoadedModel::load_execution_plan`. The GGUF target uses the released
`Inkling-2-Mini-IQ4_NL.gguf` at
`e8a2cecf0e78914f07cc27b9be711a9b2c7561d9` and the BF16 vocabulary matrix
from the publisher checkpoint. The SafeTensors target takes both the sidecar
and vocabulary matrix from its own checkpoint directory.

```sh
export EREDU_INKLING2_MINI_DSPARK="$ACCEPTANCE_ROOT/inkling2-mini/mtp.safetensors"
RUST_MIN_STACK=33554432 \
EREDU_INKLING2_MINI_GGUF_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,image,tensor-capture,distributed --test native_ring \
  released_mini_dspark_matches_local_and_ordinary_generation -- --ignored --nocapture
```

To select the publisher target, supply
`EREDU_INKLING2_MINI_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini"` as the
target selector. The acceptance checks ordinary greedy generation against
controlled speculation on each rank. It also checks the complete proposal
IDs, verifier dispositions and committed IDs against the same artifact
running on one rank.

Both released targets match all 12 ordinary greedy tokens and all 11 proposed
IDs on MLX CPU at TP=2 and at TP=2/PP=2. Each layout accepts 3, 0, 3 and 2
proposals across the four blocks. The second block rejects its first proposed
token, discards the other two and commits the target's replacement token.
The Ring case measures text generation and verifier decisions. The pinned
MLX-VLM comparison above measures full-vocabulary proposal scores locally on
the SafeTensors target.

#### Image-conditioned DSpark

The image case uses the 73 × 38 RGB8 fixture. The native acceptance compares
proposals, verifier dispositions, and committed IDs against single-rank DSpark.
It snapshots after the first committed token, verifies a continuation that
includes rejection, and restores the snapshot to replay the same proposal
blocks. Both targets compare their 12 committed tokens with ordinary greedy
generation. The BF16 target also compares them with the pinned publisher
decoder and MLX-VLM draft head.

```sh
RUST_MIN_STACK=33554432 \
EREDU_MINI_VISION_RGB="$ACCEPTANCE_ROOT/inkling2.rgb" \
EREDU_MINI_VISION_PROJECTOR="$ACCEPTANCE_ROOT/inkling2-gguf/mmproj-Inkling-2-Mini-Q8_0.gguf" \
EREDU_INKLING2_MINI_GGUF_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf" \
EREDU_INKLING2_MINI_DSPARK="$ACCEPTANCE_ROOT/inkling2-mini/mtp.safetensors" \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,image,tensor-capture,distributed --test native_ring \
  released_mini_image_dspark_matches_local_generation -- --ignored --nocapture
```

To select the publisher SafeTensors release, supply
`EREDU_INKLING2_MINI_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini"` and
`EREDU_MINI_DSPARK_IMAGE_REFERENCE="$ACCEPTANCE_ROOT/dspark-image.safetensors"`
in place of the GGUF target and projector variables. The image export uses
the pinned MLX-VLM head from the text case for proposal scores. The pinned
Transformers decoder supplies the RGB encoding, normalized token anchors,
committed decoder features, and verifier decisions. It verifies one position
per target invocation so the reference follows ordinary autoregressive
generation. Use Transformers
`046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3` on `PYTHONPATH` with PyTorch
`2.13.0` and Torchvision `0.28.0`. The draft runs on CPU with FP32
accumulation for BF16 linear projections and FP32 arithmetic for RMS
normalization and rotary embedding before the BF16 output casts. These
operator boundaries follow the pinned upstream implementation.
[BF16 projection](https://github.com/WoosukKwon/vllm/blob/d664cd1e96052857aea2aa844eeba571c24758b4/vllm/models/inkling2/ops/linear.py#L3-L30)
· [Q/K normalization and rotary embedding](https://github.com/WoosukKwon/vllm/blob/d664cd1e96052857aea2aa844eeba571c24758b4/vllm/models/inkling2/ops/dspark.py#L65-L109)

```sh
python validation/inkling2_mini_dspark_reference.py \
  "$ACCEPTANCE_ROOT/inkling2-mini" "$ACCEPTANCE_ROOT/dspark-image" \
  --image-rgb "$ACCEPTANCE_ROOT/inkling2.rgb"

RUST_MIN_STACK=33554432 \
EREDU_MINI_VISION_RGB="$ACCEPTANCE_ROOT/inkling2.rgb" \
EREDU_MINI_DSPARK_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_MINI_DSPARK_IMAGE_REFERENCE="$ACCEPTANCE_ROOT/dspark-image.safetensors" \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,image,tensor-capture --test released_reference_acceptance \
  released_inkling2_image_dspark_proposals -- --ignored --nocapture
```

Set `EREDU_MINI_DSPARK_RESIDENCY=host` or
`EREDU_MINI_DSPARK_RESIDENCY=disk` on the same commands to select the
assistant's bounded loader independently of target residency. Both fixtures
use a 1,152 MiB assistant device budget. The host case retains a one-unit
device window. The disk case uses direct demand with the intermediate host
cache disabled. The 2% score tolerance and exact rollback comparisons are
the same for each policy.

The released IQ4_NL checkpoint matches all 12 ordinary tokens and all 24
local proposals on MLX CPU at TP=2/PP=2. The verifier accepts three proposals
and rejects eight across nine blocks. Restoring the snapshot reproduces every
block on all four ranks with either resident or direct-disk assistant weights.

With the publisher checkpoint, local MLX CPU DSpark matches all 12 committed
IDs from ordinary Eredu generation and the pinned one-token reference. The
BF16 decoder uses the same per-row FP32 router and loop-gate projections for
ordinary decode and multi-position verification. On MLX CPU the loop gates
reuse the aligned FP32 projection. The verifier accepts five proposals and
rejects five across seven blocks. At TP=2/PP=2, all four MLX CPU ranks match
the local proposals, verifier decisions, and committed tokens. Restoring the
snapshot reproduces all seven proposal blocks with either resident or
host-layerwise assistant weights. One discarded proposal takes
a different token from an exact reference argmax tie. The other 17 proposal
IDs match.
All 18 draft score rows pass against the pinned CPU reference at the shared
2% tolerance. The maximum relative L2 error is 1.969% with resident,
host-layerwise, and direct-disk assistant residency.

The standalone RGB target prefill and four cached score rows have a maximum
relative L2 error of 0.852% against the pinned PyTorch 2.13.0 target, and
all five greedy token IDs match.

#### DSpark memory forecast

The MLX CPU fixture uses 256 rendered token positions and a 12-token
output limit with the publisher SafeTensors target and host-layerwise DSpark.
It compares the forecasted committed context payload with native backing
at settled control boundaries. The probe records the highest per-action
allocator peak and the incremental peak of each proposal action.

```sh
RUST_MIN_STACK=33554432 \
EREDU_MINI_DSPARK_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_MINI_DSPARK_RESIDENCY=host \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,image,tensor-capture --test released_reference_acceptance \
  inkling2_dspark::released_inkling2_dspark_longer_request_memory \
  -- --exact --ignored --nocapture
```

The fixture emits 12 tokens and verifies 15 proposals. Across five observed
frontiers from 256 through 264 positions, native context backing exceeds
the forecasted tensor payload by exactly 40 bytes of metadata. At prefill
the payload is 3,150,336 bytes and the native observation is 3,150,376 bytes.

The largest proposal action adds 4.786 GiB of process-wide MLX allocations
over its starting active bytes. The forecast allows 4.049 GiB of logical
assistant workspace including first-use head folding, plus a 1.125 GiB
assistant device parameter budget. The combined 5.174 GiB allowance covers
the observed increment in this fixture. The highest per-action allocator
peak is 55.553 GiB, including the target and resident parameters. Native
scratch remains an explicit uncertainty in the public forecast.

### Inkling 2 Mini Metal

Single-device MLX Metal uses the released [text](#inkling-2-mini-reference-inputs)
and [RGB image](#inkling-2-mini-image-conditioned-inputs) fixtures. Add the
`metal` feature to their existing commands and set `EREDU_MINI_METAL=1` for
the text runner. The image and DSpark runners select Metal from the feature.
Keep the same 2% full-vocabulary relative L2 threshold and greedy ID checks.
The Transformers exports for these runs use PyTorch 2.13.0 and eight CPU
threads. The RGB fixture is 73 × 38 in both layouts.

Run the [publisher SafeTensors DSpark fixture](#inkling-2-mini-dspark) with the
same `metal` feature. For the IQ4_NL target, export the same-artifact decoder
activations from llama.cpp `b12606` on its greedy continuation. The pinned
MLX-VLM draft consumes those target features and the publisher sidecar, with
the normalized anchor embedding read from the released GGUF.

```sh
GGUF_TARGET="$ACCEPTANCE_ROOT/inkling2-gguf/Inkling-2-Mini-IQ4_NL.gguf"
MINI_PROMPT=$(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["prompt"], sep=",")' \
  "$ACCEPTANCE_ROOT/inkling2-dspark.json")
"$ACCEPTANCE_ROOT/gguf-reference" "$GGUF_TARGET" \
  "$ACCEPTANCE_ROOT/inkling2-gguf-dspark-trace.safetensors" \
  "$MINI_PROMPT" 12 cpu --greedy-activations
PYTHONPATH="$LLAMA_SOURCE/gguf-py${PYTHONPATH:+:$PYTHONPATH}" \
python validation/inkling2_mini_dspark_reference.py \
  "$ACCEPTANCE_ROOT/inkling2-mini" "$ACCEPTANCE_ROOT/inkling2-gguf-dspark" \
  --gguf-checkpoint "$GGUF_TARGET" \
  --gguf-trace "$ACCEPTANCE_ROOT/inkling2-gguf-dspark-trace.safetensors"
EREDU_MINI_DSPARK_CHECKPOINT="$ACCEPTANCE_ROOT/inkling2-mini" \
EREDU_MINI_DSPARK_GGUF="$GGUF_TARGET" \
EREDU_MINI_DSPARK_GGUF_REFERENCE="$ACCEPTANCE_ROOT/inkling2-gguf-dspark.safetensors" \
RUST_MIN_STACK=33554432 \
cargo test --profile conformance -p eredu --no-default-features \
  --features mlx,metal,image,tensor-capture --test released_reference_acceptance \
  inkling2_dspark::released_inkling2_gguf_dspark_proposals -- --exact --ignored --nocapture
```

| Released checkpoint | Case | Final prefill relative L2 | Cached relative L2 in order | Worst proposal relative L2 | 2% result |
| --- | --- | ---: | --- | ---: | --- |
| Publisher SafeTensors | Text | 0.00000420% | 0.00000430%, 0.00000403%, 0.00000415%, 0.00000393% | — | Passed |
| Publisher SafeTensors | RGB | 0.00000370% | 0.00000420%, 0.00000421%, 0.00000354%, 0.00000413% | — | Passed |
| Publisher SafeTensors | Text DSpark | — | — | 1.670% | Passed |
| IQ4_NL GGUF | Text | 0.0000154% | 0.0000169%, 0.0000155%, 0.0000146%, 0.0000158% | — | Passed |
| IQ4_NL GGUF + Q8_0 projector | RGB | 0.0000739% | 0.0000195%, 0.0000164%, 0.0000140%, 0.0000150% | — | Passed |
| IQ4_NL GGUF | Text DSpark | — | — | 0.462% | Passed |

All five greedy IDs match on each ordinary text and RGB fixture. Both DSpark
runs match 11 proposal IDs, 12 committed IDs, and the block acceptance counts
of 3, 0, 3, and 2, including rejection and continuation. MLX Metal uses
the shared packed integer dot for IQ4_NL and Q8_0 expert weights. The BF16
decoder profile uses the cascaded FP32 reduction for attention-vector clipping.
MLX CPU supplies the stable FP32 products for the BF16 router, loop residual
reads, and cached loop gates. DSpark also delegates its one-time FP64
vocabulary fold to MLX CPU and returns BF16 weights to Metal for proposals.

## Shared execution conformance

`eredu-runtime/tests/backend_independence.rs` exercises portable execution,
bounded residency and partition/collective contracts with neutral mechanisms.
`eredu-evaluation/src/execution_control` provides shared execution-control
comparison drivers. The facade's `backend_conformance` and
`portable_realtime_facade` targets exercise common generation, controlled
advancement, speculative commit/rollback, snapshots, cancellation and budget
preservation. `native_execution_control` supplies a representative native
integration of the shared public lifecycle, without repeating it for each family.
Native rank agreement uses the shared partition, expert-exchange, Cartesian and
realtime Ring drivers.

Run the smallest relevant shared case. These contracts establish state and
execution behavior; independent family acceptance establishes numerical fidelity.
Compiler checks, visibility, manifests and feature selections establish ownership
and API boundaries. Narrow numerical localization runs in temporary files outside
the tracked tree and is removed when the discrepancy is understood.
