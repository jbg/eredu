# Checkpoint validation tools

Choose a checkpoint, modality and placement from the [model support matrix](../doc/model-support.md#family-matrix). Each linked family validation record identifies the reference revision and the cases actually measured. Use the local Hugging Face cache or a mounted volume for checkpoints and a separate output directory outside the repository for score tensors.

The text-checkpoint path uses three artifacts:

1. `checkpoint_probe` runs oi-kit-inference and writes JSON metadata plus F32 logits in
   SafeTensors. Its timing report records end-to-end wall time through exact
   backend completion; tensor readback and artifact serialization are excluded.
2. `reference_runner.py` runs Transformers with the probe's exact prompt and
   cache-feed token IDs.
3. `oi-kit-inference-parity`, built from `oi-kit-inference-evaluation`, checks input identity,
   finiteness, relative L2, cosine similarity, top-k overlap, and unambiguous
   argmax agreement through the same general parity engine used by other
   backends and modalities.

Install the reference dependencies in a CUDA-enabled Python environment:

```bash
python -m pip install -r validation/requirements.txt
```

## Compare checkpoint scores

Use the same checkpoint, prompt IDs and cache-feed IDs for both runs. For quantized weights, use a reference that reads the same encoded artifact or decodes its exact bytes. The family record supplies the device, reference exporter and tolerance. Given two exports called `native.json` and `reference.json` in `$SCORES`, run the shared comparator from the workspace root. This example uses a 2% relative L2 limit and a minimum top-five overlap of four.

```sh
cargo run --locked -p oi-kit-inference-evaluation --bin oi-kit-inference-parity -- \
  --actual "$SCORES/native.json" --reference "$SCORES/reference.json" \
  --relative-l2-max 0.02 --cosine-similarity-min 0.999 \
  --top-k 5 --top-k-overlap-min 4 --output "$SCORES/comparison.json"
```

The report covers the final prefill score row and cached decode rows. Check the family record for any additional greedy-ID, media or speculative acceptance criteria. The comparator exits 0 on success, 1 for a comparison failure, and 2 for an invalid invocation or artifact.

## Shared execution conformance

Use the [portable facade conformance suite](../oi-kit-inference/tests/backend_conformance.rs) for controlled advancement, snapshots, rollback and resource budgets. Use the [native Ring suite](../oi-kit-inference/tests/native_ring.rs) for rank placement and collective agreement. Select a case for the changed contract. Use an independent checkpoint reference for numerical claims.

## Pinned CUDA image

The `linux/amd64` image built by the validation workflow contains the CUDA-enabled
`checkpoint_probe`, the backend-neutral `oi-kit-inference-parity` comparator, an MXFP4 JIT
smoke binary, PyTorch, Transformers, and the validation scripts. Its build
compiles the installed CUDA, CuTe, and CUTLASS headers with NVRTC. At runtime,
`MLX_CUDA_JIT_INCLUDE_DIRS` gives MLX explicit header roots instead of relying
on the executable's installed location.

```text
ghcr.io/aaif-goose/oi-kit-inference-validation:cuda12.9.1-rust1.89.0-torch2.8.0-v1
```

After publication, run it on a host with the NVIDIA Container Toolkit, mounting checkpoints and
results separately so downloaded weights do not become container layers:

```bash
docker run --rm --gpus all \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/validation/results:/data/results" \
  ghcr.io/aaif-goose/oi-kit-inference-validation:cuda12.9.1-rust1.89.0-torch2.8.0-v1 \
  checkpoint_probe --help
```

Use the `-git-<12-character commit>` tag emitted by the publish workflow, or
the registry digest reported by it, when a run must remain tied to one source
revision. The version tag is intentionally not named `latest`.

Qualify each newly published image once on an NVIDIA host by running its real
MXFP4 JIT path:

```bash
docker run --rm --gpus all \
  ghcr.io/aaif-goose/oi-kit-inference-validation:<immutable-tag-or-digest> \
  cuda_mxfp4_smoke
```

This is an image/runtime qualification check, so individual checkpoint pilots
do not repeat it.

To run a local CUDA text comparison, set `SCORES` to an external output directory and use a locally available model directory. From the workspace root:

```sh
mkdir -p "$SCORES"
cargo run -p oi-kit-inference --no-default-features --features mlx,cuda --example checkpoint_probe -- \
  --model /models/tinyllama --input-ids 1,2,3,4 --teacher-forced-ids 5,6,7,8 \
  --output "$SCORES/native"
python validation/reference_runner.py --probe "$SCORES/native.json" \
  --output "$SCORES/reference" --device cuda:0 --dtype bfloat16
```

[Compare the score exports](#compare-checkpoint-scores) using the case's tolerance profile in the manifest. The reference runner selects
`AutoModelForImageTextToText` for Qwen3-VL and `AutoModelForCausalLM` for
text-only families. A Qwen3-VL run through this interface validates only the
text decoder; image and video inputs still need a modality-specific probe and
reference path. Other multimodal and realtime families likewise need their
modality-specific reference runners.

## Hugging Face CUDA pilot

`run_pilot_case.py` executes one enabled manifest case end to end:

1. download the checkpoint at its immutable revision;
2. run oi-kit-inference and Transformers correctness on the same 16-token decode path;
3. compare the logits with the manifest tolerance profile; and
4. run a oi-kit-inference 128-token prefill plus 128-token decode performance smoke.

After publishing the oi-kit-inference validation image, pin the reported digest in the
pilot environment using this form:

```text
ghcr.io/aaif-goose/oi-kit-inference-validation@sha256:<published-digest>
```

Mount this directory at `/opt/pilot` and a persistent artifact destination at
`/artifacts`, then invoke a case such as:

```bash
python /opt/pilot/run_pilot_case.py \
  --case qwen3_dense \
  --manifest /opt/pilot/models.yaml \
  --output-root /artifacts/oi-kit-inference-cuda-pilot/<pilot-id>
```

The case directory always receives `pilot-summary.json`, including partial
phase evidence if a download, load, correctness, or performance phase fails.
Use `--prompt-id <id>` to select any deterministic correctness prompt from the
manifest, `--skip-performance` for correctness-only diagnostics, and
`--refresh-model` only when the pinned checkpoint cache must be downloaded
again. `--overwrite` replaces result artifacts without discarding that cache.

For numerical localization, `run_prompt_matrix.py` runs one case across every
manifest prompt in a single GPU allocation while reusing the checkpoint:

```bash
python /opt/oi-kit-inference/validation/run_prompt_matrix.py \
  --case nemotron_h_dense \
  --manifest /opt/oi-kit-inference/validation/models.yaml \
  --output-root /artifacts/oi-kit-inference-cuda-pilot/<matrix-id>
```

Pass `--prompt-id <id>` repeatedly to select a subset. The matrix writes an
incremental `prompt-matrix-summary.json` and exits `0` when every comparison
passes, `1` for threshold failures, or `2` for execution errors.
