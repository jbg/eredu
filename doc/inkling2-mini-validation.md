# Inkling 2 Mini checkpoint validation

The fixtures compare the last prefill row and four teacher-forced cached rows across the full 200,058-token vocabulary. Ordinary generation checks greedy IDs and a 2% relative L2 limit on each row. DSpark checks proposal scores, verifier decisions and committed tokens. Run from the workspace root. Keep the checkpoints in the Hugging Face cache and set `SCORES` to an external directory for generated files.

## Reproduce the publisher text comparison

Use Python 3.12 with PyTorch 2.13.0, SafeTensors 0.8.0 and Transformers at commit `046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3`. The Mini exporter preserves the checkpoint's expert scale companions and selects eager attention and grouped expert matmul. [Publisher reference exporter](../validation/inkling2_mini_reference.py)

```sh
# In an active reference environment
python -m pip install 'torch==2.13.0' 'safetensors==0.8.0' \
  'transformers @ git+https://github.com/huggingface/transformers.git@046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3'
export SCORES="$HOME/oi-kit-inference-validation/inkling2-mini"
mkdir -p "$SCORES"
MINI=$(hf download --quiet thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7)
python validation/inkling2_mini_reference.py "$MINI" "$SCORES/reference" \
  --prompt 1,3,2 --fed-token-ids 1,68014,220,150644 --threads 8 --last-prefill-row
cargo run --locked --release -p oi-kit-inference --no-default-features --features mlx,metal,accelerate \
  --example checkpoint_probe -- --model "$MINI" --device gpu --input-ids 1,3,2 \
  --teacher-forced-ids 1,68014,220,150644 --warmup-runs 0 --output "$SCORES/native"
```

[Run the shared score comparison](../validation/VALIDATION.md#compare-checkpoint-scores). The expected greedy IDs are `1,68014,220,150644,196979`. For matched-input diagnostics add `--activations` to the exporter and `--activation-prefix decoder.` to the probe. The comparator identifies the first differing logical visit for each invocation.

## Reproduce the IQ4_NL comparison

Use the ggml-org conversion at revision `e8a2cecf0e78914f07cc27b9be711a9b2c7561d9`. The target SHA-256 is `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. Set `LLAMA_SOURCE` to a llama.cpp `b12606` checkout and `LLAMA_LIB` to its built shared-library directory. The CPU reference uses F32 K/V with flash attention disabled. On Apple ARM use native CPU repacking with `GGML_NATIVE=ON`, `GGML_ACCELERATE=ON`, `GGML_LLAMAFILE=OFF` and `GGML_METAL=OFF`. [Same-artifact exporter](../validation/gguf_reference.cpp)

```sh
GGUF_DIR=$(hf download --quiet ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf \
  mmproj-Inkling-2-Mini-Q8_0.gguf --revision e8a2cecf0e78914f07cc27b9be711a9b2c7561d9)
GGUF="$GGUF_DIR/Inkling-2-Mini-IQ4_NL.gguf"
mkdir -p "$SCORES/iq4"
c++ -std=c++17 validation/gguf_reference.cpp -I "$LLAMA_SOURCE/include" \
  -I "$LLAMA_SOURCE/ggml/include" -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" \
  -lllama -lggml-base -o "$SCORES/gguf-reference"
"$SCORES/gguf-reference" "$GGUF" "$SCORES/iq4/reference.safetensors" 1 12813,21588,1,25 cpu
target/release/examples/checkpoint_probe --model "$GGUF" --device gpu --input-ids 1 \
  --teacher-forced-ids 12813,21588,1,25 --warmup-runs 0 --output "$SCORES/iq4/native"
```

Use the shared comparison with the two JSON files in `$SCORES/iq4`. Expected greedy IDs are `12813,21588,1,25,196980`.

## RGB and DSpark fixtures

The RGB8 fixture has width 73 and height 38. Byte `(x,y,c)` is `(17*x + 23*y + 41*c) % 256` in row-major RGB order. The larger GGUF case uses the same formula at 347 × 247. The Q8_0 projector SHA-256 is `233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb`. The publisher image reference also uses Torchvision 0.28.0 and Pillow.

```sh
python -c 'import sys; open(sys.argv[1],"wb").write(bytes((17*x+23*y+41*c)%256 for y in range(38) for x in range(73) for c in range(3)))' "$SCORES/image.rgb"
python validation/inkling2_mini_reference.py "$MINI" "$SCORES/image" --prompt 1,200005,3,2 \
  --image-rgb "$SCORES/image.rgb" --image-size 73,38 --image-after 2
```

To check the publisher RGB result on Metal, run the raw-image acceptance case:

```sh
OI_KIT_INFERENCE_MINI_VISION_RGB="$SCORES/image.rgb" OI_KIT_INFERENCE_MINI_VISION_SAFETENSORS="$MINI" \
  OI_KIT_INFERENCE_MINI_VISION_SAFE_REFERENCE="$SCORES/image.safetensors" RUST_MIN_STACK=33554432 \
  cargo test --profile conformance -p oi-kit-inference --no-default-features --features mlx,metal,image \
  --test released_reference_acceptance inkling2_vision::released_inkling2_safetensors_vision -- --exact --ignored
```

For GGUF, build `validation/gguf_image_reference.cpp` with `-DOI_KIT_INFERENCE_MTMD_VIDEO_API`, the same llama.cpp include and library paths, `-I "$LLAMA_SOURCE/tools/mtmd"` and `-lmtmd -lllama -lggml-base`. Supply the text `<|startoftext|><__media__> Describe the colors.` as a prompt file. The exporter arguments are `MODEL PROJECTOR RGB WIDTH HEIGHT PROMPT_FILE OUTPUT.safetensors 5 --image-embeddings --decode-tokens=IDS`. Use `68014,27,91,2689` for the smaller image and `68014,371,150641,151600` for the larger one. The [native RGB fixture](../oi-kit-inference/tests/support/inkling2_vision.rs) consumes the same pixels and both score exports.

Both targets use the publisher's `mtp.safetensors` (SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`). The independent draft implementation is Neywa-Labs/mlx-vlm at `111ac668078e017c9db1eb3936f4d7a6e0a88f89` with MLX 0.32.4. [DSpark exporter](../validation/inkling2_mini_dspark_reference.py) · [Proposal and restore fixtures](../oi-kit-inference/tests/released_reference_acceptance/inkling2_dspark.rs)

```sh
python validation/inkling2_mini_dspark_reference.py "$MINI" "$SCORES/dspark"
OI_KIT_INFERENCE_MINI_DSPARK_CHECKPOINT="$MINI" OI_KIT_INFERENCE_MINI_DSPARK_REFERENCE="$SCORES/dspark.safetensors" \
  RUST_MIN_STACK=33554432 cargo test --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,metal,image,tensor-capture --test released_reference_acceptance \
  inkling2_dspark::released_inkling2_dspark_proposals -- --exact --ignored
```

Use the MLX CPU test build (omit the `metal` feature) to reproduce the recorded image proposal scores. For publisher image proposals add `--image-rgb "$SCORES/image.rgb"` to the export, supply `OI_KIT_INFERENCE_MINI_DSPARK_IMAGE_REFERENCE` and `OI_KIT_INFERENCE_MINI_VISION_RGB`, and select `inkling2_dspark::released_inkling2_image_dspark_proposals`. For GGUF text proposals, export the DSpark prompt's greedy continuation with `gguf-reference MODEL TRACE.safetensors PROMPT_IDS 12 cpu --greedy-activations`. Put `$LLAMA_SOURCE/gguf-py` on `PYTHONPATH` and pass `--gguf-checkpoint "$GGUF" --gguf-trace TRACE.safetensors` to the DSpark exporter. The native case `inkling2_dspark::released_inkling2_gguf_dspark_proposals` takes `OI_KIT_INFERENCE_MINI_DSPARK_GGUF` and `OI_KIT_INFERENCE_MINI_DSPARK_GGUF_REFERENCE` alongside the publisher checkpoint.

## Measured scope

| Single-device MLX Metal | Publisher checkpoint | IQ4_NL and Q8_0 projector |
| --- | ---: | ---: |
| Text, worst of five score rows | 0.00000430% | 0.0000163% |
| RGB 73 × 38, worst of five score rows | 0.00000421% | 0.0000179% |
| RGB 347 × 247, worst of five score rows | — | 0.0000181% |
| Text DSpark, worst proposal row | 1.670% | 0.462% |

All ordinary fixture greedy IDs match. Both text DSpark targets match all 11 proposal IDs, 12 committed IDs and accepted counts of 3, 0, 3 and 2. On the six publisher text prompts and a 480-token document prefix, all 35 full-vocabulary rows pass, including the cached steps using split BF16 attention. The maximum relative L2 error is 0.00000537%.

### Native ranks and bounded residency

Native multi-rank measurements use MLX CPU. The Ring text fixtures run TP=2 and combined TP=2/PP=2. Set `OI_KIT_INFERENCE_MINI_EXPERT_PARALLEL=1` to exercise EP=2 and TP=2/PP=2/EP=2 with disk-streamed weights. Both releases match single-rank scores exactly on all five expert-parallel rows. Maximum relative L2 against the independent references is 0.000001373% for the publisher checkpoint and 0.000016025% for IQ4_NL. [Native text and assistant cases](../oi-kit-inference/tests/native_ring/inkling2_mini.rs)

```sh
OI_KIT_INFERENCE_INKLING2_MINI_CHECKPOINT="$MINI" OI_KIT_INFERENCE_INKLING2_MINI_REFERENCE="$SCORES/reference.safetensors" \
  OI_KIT_INFERENCE_MINI_EXPERT_PARALLEL=1 RUST_MIN_STACK=33554432 cargo test --profile conformance -p oi-kit-inference \
  --no-default-features --features mlx,image,distributed --test native_ring \
  inkling2_mini::released_mini_prefill_and_cached_decode -- --exact --ignored
```

For IQ4_NL use the `OI_KIT_INFERENCE_INKLING2_MINI_GGUF_CHECKPOINT` and `OI_KIT_INFERENCE_INKLING2_MINI_GGUF_REFERENCE` variables and select `inkling2_mini::released_mini_gguf_prefill_and_cached_decode`. The RGB fixtures cover resident and disk-streamed vision at TP=2 and TP=2/PP=2. Maximum streamed cached error is 0.00000140% for publisher weights and 0.0000179% for IQ4_NL.

Image-conditioned DSpark matches all 12 ordinary greedy tokens on both targets at TP=2/PP=2 and reproduces the proposal blocks after snapshot restore. The publisher case passes all 18 proposal score rows at 1.969% or better across resident, host-layerwise and direct-disk assistant weights. One discarded proposal chooses the other token in an exact reference tie. The IQ4_NL multi-rank image case checks proposals against local execution.

### IQ4_NL reference capacity

At 4,096 and 8,192 prompt tokens, the last prefill row and 16 cached rows pass at 2% against the default-capacity CPU export. Two nearby lengths are sensitive to llama.cpp's physical K/V capacity. Use prompt IDs `1000 + (319*i) % 16000` and decode IDs `1000 + (173*i) % 16000`, starting at zero, for the long-context comparison.

- At 1,538 tokens, cached step 6 differs by 2.700% with 512-token prefill chunks and 2.439% with full prefill. With `--context-capacity=1818`, the worst errors are 1.190% and 0.000015% respectively.
- At 4,097 tokens, three cached rows exceed 2%, with a maximum of 2.3256%. Requesting `--context-capacity=4377` keeps llama.cpp on its native CPU attention value reduction instead of Apple BLAS. The same oi-kit-inference rows then agree within 0.000015%. All 17 greedy IDs match under both capacities.
