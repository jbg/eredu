"""Export released Mini DSpark acceptance data with pinned MLX-VLM."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

MODEL_REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
REFERENCE_REVISION = "111ac668078e017c9db1eb3936f4d7a6e0a88f89"
PROMPT = (
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    "<|message_user|><|content_text|>Continue this sentence in French: "
    "Le soleil se lève à<|end_message|>"
)
MAX_TOKENS = 12
DRAFT_TOKENS = 3


@contextmanager
def publisher_draft_arithmetic():
    """Apply the upstream draft's FP32 math at the BF16 operator boundaries."""
    import mlx.nn as nn

    linear, rms_norm, rotary = nn.Linear.__call__, nn.RMSNorm.__call__, nn.RoPE.__call__

    def project(self, value):
        if value.dtype != mx.bfloat16 or self.weight.dtype != mx.bfloat16:
            return linear(self, value)
        result = value.astype(mx.float32) @ self.weight.astype(mx.float32).T
        if "bias" in self:
            result = result + self.bias.astype(mx.float32)
        return result.astype(value.dtype)

    def normalize(self, value):
        wide = value.astype(mx.float32)
        variance = mx.mean(mx.square(wide), axis=-1, keepdims=True)
        normalized = wide * mx.rsqrt(variance + self.eps)
        return (normalized * self.weight.astype(mx.float32)).astype(value.dtype)

    def rotate(self, value, *args, **kwargs):
        return rotary(self, value.astype(mx.float32), *args, **kwargs).astype(value.dtype)

    nn.Linear.__call__, nn.RMSNorm.__call__, nn.RoPE.__call__ = project, normalize, rotate
    try:
        yield
    finally:
        nn.Linear.__call__, nn.RMSNorm.__call__, nn.RoPE.__call__ = linear, rms_norm, rotary


def verify_greedy_continuation(initial, advance, draft, cache):
    next_token, hidden = initial
    generated = [next_token]
    accepted_history = []
    while len(generated) < MAX_TOKENS:
        remaining = MAX_TOKENS - len(generated)
        anchor = generated[-1]
        proposals = draft.draft_block(
            anchor, hidden, cache, min(DRAFT_TOKENS, remaining) + 1,
            lambda logits: mx.argmax(logits, axis=-1),
        ).reshape(-1).tolist()
        retained = []
        for accepted, token in enumerate([anchor, *proposals]):
            chosen, taps = advance(token)
            retained.append(taps)
            if accepted == len(proposals) or proposals[accepted] != chosen:
                break
        accepted_history.append(accepted)
        generated.extend((proposals[:accepted] + [chosen])[:remaining])
        hidden = mx.concatenate(retained, axis=1)
    return generated, accepted_history


def gguf_generation(checkpoint, trace, mlx_target, draft):
    """Use same-artifact llama.cpp target rows and the publisher's draft head."""
    from gguf import GGUFReader, dequantize

    manifest = json.loads(trace.with_suffix(".json").read_text())
    prompt = manifest["input"]["token_ids"]
    oracle = manifest["output"]["greedy_token_ids"]
    fed = manifest["output"]["fed_token_ids"]
    if oracle[:len(fed)] != fed or len(oracle) < MAX_TOKENS:
        raise ValueError("the trace must follow the target's greedy continuation")
    arrays = load_file(trace)
    layers = draft.config.target_layer_ids
    if list(layers) != [5, 23, 41, 48]:
        raise ValueError("the released Mini GGUF trace requires taps 5, 23, 41, and 48")

    def taps(invocation):
        # The first three requested inputs follow an ordinary decoder visit.
        # The last capture is result_norm, recorded after all decoder visits.
        indices = [visit - 1 for visit in layers[:-1]] + [layers[-1]]
        return mx.array(np.concatenate([
            arrays[f"activations.{invocation}.{index}"] for index in indices
        ], axis=-1)).astype(mx.bfloat16)

    tensors = {t.name: t for t in GGUFReader(checkpoint).tensors}
    embedding = tensors["token_embd.weight"]
    gain = tensors["token_embd_norm.weight"].data.astype(np.float32)

    def embed_anchor(ids):
        raw = embedding.data[np.asarray(ids, dtype=np.int32)]
        values = dequantize(raw, embedding.tensor_type)
        rms = np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + 1e-6)
        return mx.array((values / rms) * gain).astype(mx.bfloat16)

    position = 0

    def advance(token):
        nonlocal position
        if token != oracle[position]:
            raise ValueError("verification left the independent greedy trajectory")
        position += 1
        return oracle[position], taps(position)

    cache = draft.reset(mlx_target)
    draft_target = mlx_target.language_model.model
    original = draft_target.embed
    draft_target.embed = embed_anchor
    try:
        generated, accepted = verify_greedy_continuation(
            (oracle[0], taps(0)), advance, draft, cache,
        )
    finally:
        draft_target.embed = original
    return prompt, generated, accepted


def publisher_image_generation(checkpoint, pixels, image_size, mlx_target, draft):
    """Verify image-conditioned proposals with the pinned Transformers target."""
    import torch
    from inkling2_mini_reference import (
        REFERENCE_REVISION as TARGET_REVISION,
        load_publisher_target,
        prepare_publisher_rgb,
    )

    if torch.__version__ != "2.13.0":
        raise ValueError("the image target reference requires PyTorch 2.13.0")
    torch.set_num_threads(8)
    target = load_publisher_target(checkpoint)
    image = prepare_publisher_rgb(checkpoint, pixels, tuple(image_size))
    image_tokens = [target.config.image_token_id] * image["pixel_values"].shape[0]
    prompt = [1, 200005, *image_tokens, 3, 2]
    target_layers = draft.config.target_layer_ids
    language = target.model.language_model
    features = {}
    visit = 0

    def capture_input(_module, inputs):
        nonlocal visit
        if visit in target_layers:
            features[visit] = inputs[0]
        visit += 1

    def capture_final(_module, _inputs, output):
        if visit in target_layers:
            features[visit] = output

    def forward(tokens, cache=None, **inputs):
        nonlocal visit
        visit = 0
        features.clear()
        result = target(input_ids=torch.tensor([tokens]), cache=cache, use_cache=True, **inputs)
        hidden = torch.cat(
            [features[index].to(torch.bfloat16) for index in target_layers], dim=-1,
        )
        taps = mx.array(hidden.float().numpy()).astype(mx.bfloat16)
        return result.logits.argmax(dim=-1)[0].tolist(), result.cache, taps

    def embed_anchor(tokens):
        token_ids = torch.tensor(tokens.tolist())
        embedding = language.embed_tokens(token_ids)
        return mx.array(embedding.float().numpy()).astype(mx.bfloat16)

    # The draft uses the publisher's normalized anchors and the released vocabulary weights.
    draft_cache = draft.reset(mlx_target)
    handles = [layer.register_forward_pre_hook(capture_input) for layer in language.layers]
    handles.append(language.norm.register_forward_hook(capture_final))
    draft_target = mlx_target.language_model.model
    original_embed = draft_target.embed
    draft_target.embed = embed_anchor
    try:
        with torch.inference_mode():
            initial, cache, hidden = forward(prompt, **image)

            def advance(token):
                nonlocal cache
                preferred, cache, hidden = forward([token], cache)
                return preferred[-1], hidden

            generated, accepted_history = verify_greedy_continuation(
                (initial[-1], hidden), advance, draft, draft_cache,
            )
    finally:
        draft_target.embed = original_embed
        for handle in handles:
            handle.remove()
    return prompt, generated, accepted_history, {
        "revision": TARGET_REVISION,
        "torch_version": str(torch.__version__),
        "verification_chunk_tokens": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image-rgb", type=Path)
    parser.add_argument("--gguf-checkpoint", type=Path)
    parser.add_argument("--gguf-trace", type=Path)
    args = parser.parse_args()
    if bool(args.gguf_checkpoint) != bool(args.gguf_trace) or (args.image_rgb and args.gguf_trace):
        parser.error("GGUF text requires both its checkpoint and greedy activation trace")
    if args.image_rgb is not None or args.gguf_trace is not None:
        mx.set_default_device(mx.cpu)

    from mlx_vlm.generate.ar import generate_step
    from mlx_vlm.speculative.drafters import load_drafter
    from mlx_vlm.utils import load_model

    image_size = None
    if args.image_rgb is not None:
        image_size = [73, 38]
        pixels = args.image_rgb.read_bytes()
        if len(pixels) != math.prod(image_size) * 3:
            parser.error("expected the 73 × 38 RGB8 fixture")
    target = load_model(args.checkpoint, lazy=True)
    draft, kind = load_drafter(str(args.checkpoint))
    draft_block = draft.draft_block
    proposals = []
    scores = {}

    def capture(anchor, hidden, cache, block_size, sampler, token_dtype=mx.int32):
        block = len(proposals)
        rows = []

        def sample(logits):
            rows.append(np.asarray(logits.astype(mx.float32)).reshape(-1))
            return sampler(logits)

        tokens = draft_block(anchor, hidden, cache, block_size, sample, token_dtype)
        proposals.append(tokens.reshape(-1).tolist())
        scores[f"draft.{block}"] = np.stack(rows)
        return tokens

    draft.draft_block = capture
    publisher_decoder = None
    if image_size is not None:
        with publisher_draft_arithmetic():
            prompt, tokens, accepted, publisher_decoder = publisher_image_generation(
                args.checkpoint, pixels, image_size, target, draft,
            )
    elif args.gguf_trace is not None:
        with publisher_draft_arithmetic():
            prompt, tokens, accepted = gguf_generation(
                args.gguf_checkpoint, args.gguf_trace, target, draft,
            )
    else:
        tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
        prompt = tokenizer.encode(PROMPT, add_special_tokens=False).ids
        tokens = [
            int(token)
            for token, *_ in generate_step(
                mx.array([prompt]), target, None, None,
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                prefill_step_size=None,
                draft_model=draft,
                draft_kind=kind,
                draft_block_size=DRAFT_TOKENS + 1,
            )
        ]
        accepted = draft.accept_lens
    save_file(scores, str(args.output.with_suffix(".safetensors")))
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "model_revision": MODEL_REVISION,
                "reference_revision": REFERENCE_REVISION,
                "prompt": prompt,
                "image_size": image_size,
                "publisher_decoder": publisher_decoder,
                "draft_device": "cpu" if image_size is not None or args.gguf_trace else str(mx.default_device()),
                "gguf_target_revision": "e8a2cecf0e78914f07cc27b9be711a9b2c7561d9" if args.gguf_trace else None,
                "generated": tokens,
                "proposals": proposals,
                "accepted": accepted,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
