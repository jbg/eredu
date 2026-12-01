#!/usr/bin/env python3
"""Record full-vocabulary rows from the pinned Inkling 2 Mini SafeTensors reference."""
import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Inkling2LoopForConditionalGeneration
from transformers.core_model_loading import Inkling2LoopDequantizeExperts

REFERENCE_REVISION = "046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3"


def preserve_scale_companions(convert, artifact):
    """Supply the publisher's F32 maxima and denominators to Transformers."""

    def with_source_scales(
        converter,
        input_dict,
        source_patterns,
        target_patterns,
        model=None,
        full_layer_name=None,
        **kwargs,
    ):
        scale_patterns = source_patterns[2:]
        if len(scale_patterns) == 2 and all(pattern in input_dict for pattern in scale_patterns):
            layer = re.search(r"layers\.(\d+)\.", full_layer_name).group(1)
            projection = "w13" if full_layer_name.endswith("gate_up_proj") else "w2"
            stem = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
            input_dict = dict(input_dict)
            for pattern, suffix in zip(
                scale_patterns, ("amax", "outer_scale_denominator"), strict=True
            ):
                stored = artifact.get_tensor(f"{stem}_{suffix}")
                input_dict[pattern] = [stored] if isinstance(input_dict[pattern], list) else stored
        return convert(
            converter,
            input_dict,
            source_patterns,
            target_patterns,
            model=model,
            full_layer_name=full_layer_name,
            **kwargs,
        )

    return with_source_scales


def load_publisher_target(checkpoint):
    convert = Inkling2LoopDequantizeExperts.convert
    shard = checkpoint / "model-00001-of-00001.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as artifact:
        Inkling2LoopDequantizeExperts.convert = preserve_scale_companions(convert, artifact)
        try:
            return Inkling2LoopForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="eager", experts_implementation="grouped_mm",
            ).eval()
        finally:
            Inkling2LoopDequantizeExperts.convert = convert


def prepare_publisher_rgb(checkpoint, pixels, size):
    from PIL import Image
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

    processor = Inkling2ImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    return processor(Image.frombytes("RGB", size, pixels), return_tensors="pt")


def token_ids(value):
    try:
        tokens = [int(token) for token in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated token IDs") from exc
    if any(token < 0 for token in tokens):
        raise argparse.ArgumentTypeError("token IDs must be nonnegative")
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", type=token_ids, default=[1, 3, 2])
    parser.add_argument("--fed-token-ids", type=token_ids)
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--activations", action="store_true")
    parser.add_argument("--last-prefill-row", action="store_true",
                        help="Project only the last prompt position to vocabulary scores")
    parser.add_argument("--image-rgb", type=Path)
    parser.add_argument("--image-size", type=token_ids)
    parser.add_argument("--image-after", type=int, default=0)
    args = parser.parse_args()
    if args.decode_steps < 1 or args.threads < 1:
        parser.error("decode steps and CPU threads must be positive")
    if args.fed_token_ids is not None and len(args.fed_token_ids) != args.decode_steps:
        parser.error("the number of supplied cached token IDs must equal --decode-steps")
    output = args.output.resolve().with_suffix(".safetensors")
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("reference outputs must be outside the repository")
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    model = load_publisher_target(args.checkpoint)

    activations = {}
    projected = {}
    invocation = logical_visit = 0

    def record_visit(_layer, _inputs, value):
        nonlocal logical_visit
        activations[f"activations.{invocation}.{logical_visit}"] = value.float().contiguous()
        logical_visit += 1

    handles = [
        layer.register_forward_hook(record_visit)
        for layer in model.model.language_model.layers
    ] if args.activations else []
    if args.image_rgb and args.activations:
        def record_projection(_module, _inputs, output):
            projected["input.image_embeddings.0"] = output.pooler_output.float().contiguous()

        handles.append(model.model.vision_tower.register_forward_hook(record_projection))
    prompt = args.prompt
    model_prompt = prompt
    image = {}
    if args.image_rgb:
        if not args.image_size or len(args.image_size) != 2:
            parser.error("--image-size must be width,height with --image-rgb")
        width, height = args.image_size
        if width < 1 or height < 1 or not 0 <= args.image_after <= len(prompt):
            parser.error("invalid image size or insertion point")
        pixels = args.image_rgb.read_bytes()
        if len(pixels) != width * height * 3:
            parser.error("RGB byte count differs from image dimensions")
        image = prepare_publisher_rgb(args.checkpoint, pixels, (width, height))
        image_tokens = [model.config.image_token_id] * image["pixel_values"].shape[0]
        model_prompt = prompt[:args.image_after] + image_tokens + prompt[args.image_after:]
    with torch.inference_mode():
        result = model(input_ids=torch.tensor([model_prompt]), use_cache=True,
                       logits_to_keep=1 if args.last_prefill_row else 0, **image)
        prefill = result.logits[0].float().contiguous()
        greedy = [int(prefill[-1].argmax())]
        fed = []
        decode = []
        for step in range(args.decode_steps):
            invocation, logical_visit = step + 1, 0
            fed.append(greedy[-1] if args.fed_token_ids is None else args.fed_token_ids[step])
            result = model(
                input_ids=torch.tensor([[fed[-1]]]),
                cache=result.past_key_values,
                use_cache=True,
            )
            decode.append(result.logits[0, -1].float())
            greedy.append(int(decode[-1].argmax()))

    for handle in handles:
        handle.remove()
    if args.activations or image:
        prefill = prefill[-1:].clone()
    save_file({
        "prefill.logits": prefill, "decode.logits": torch.stack(decode), **activations, **projected,
    }, output)
    report = {
        "input": {"token_ids": prompt},
        "output": {
            "fed_token_ids": fed,
            "greedy_token_ids": greedy,
            "tensor_file": output.name,
        },
        "reference": {
            "implementation": "transformers",
            "revision": REFERENCE_REVISION,
            "device": "cpu",
            "dtype": "bfloat16",
            "torch_version": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "prefill_logits_to_keep": 1 if args.last_prefill_row else 0,
            "attention": "eager",
            "experts": "grouped_mm",
        },
        "model": {
            "repo": "thinkingmachines/Inkling-2-Mini",
            "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
        },
    }
    if image:
        report["input"]["text_segments"] = [prompt[:args.image_after], prompt[args.image_after:]]
        report["input"]["image_size"] = args.image_size
        report["reference"]["image_processor"] = "Inkling2ImageProcessor"
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
