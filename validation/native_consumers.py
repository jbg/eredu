"""Run native consumer tests or one shard of ordinary example builds."""

import argparse
import json
import subprocess


PACKAGES = (
    "oi-kit-inference", "oi-kit-inference-cli", "safemlx", "safemlx-sys",
    "safemlx-tests", "safemlx-internal-macros", "oi-kit-inference-backend-mlx-macros",
    "oi-kit-inference-ios",
)
SELECTION = [
    "--locked", *(arg for package in PACKAGES for arg in ("-p", package)),
    "--features", "oi-kit-inference-backend-mlx/metal,oi-kit-inference-backend-mlx/accelerate",
]
SKIPS = [
    "--skip", "cpu_stream_creation_is_concurrent_safe",
    "--skip", "async_eval_cpu_streams_are_concurrent_safe",
]
SHARDS = 3


def ordinary_examples():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"], text=True
    ))
    examples = [
        (package, target)
        for package in metadata["packages"] if package["name"] in PACKAGES
        for target in package["targets"] if target["kind"] == ["example"] and not target["test"]
    ]
    requirements = (feature for _, target in examples for feature in target.get("required-features", []))
    if any("/" in feature for feature in requirements):
        # Let Cargo resolve dependency features, including renamed and platform-specific deps.
        candidates = {(package["id"], target["name"]) for package, target in examples}
        output = subprocess.check_output(
            ["cargo", "check", *SELECTION, "--examples", "--profile", "test",
             "--message-format=json-render-diagnostics"], text=True
        )
        artifacts = (json.loads(line) for line in output.splitlines())
        built = {
            (record["package_id"], record["target"]["name"])
            for record in artifacts
            if record["reason"] == "compiler-artifact" and record["target"]["kind"] == ["example"]
        }
        return sorted({name for _, name in candidates & built})
    # Resolve with exactly the packages and features used by the build. Workspace-wide
    # metadata would also enable features requested by unrelated members.
    roots = subprocess.check_output(
        ["cargo", "tree", *SELECTION, "--depth", "0", "--prefix", "none", "-f", "{p}|{f}"],
        text=True,
    )
    enabled = {}
    for line in roots.splitlines():
        if line:
            package, features = line.split("|")
            enabled[package.split()[0]] = set(features.split(","))
    return sorted({
        target["name"] for package, target in examples
        if enabled[package["name"]].issuperset(target.get("required-features", []))
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-shard", type=int, choices=range(1, SHARDS + 1))
    args = parser.parse_args()
    if args.example_shard is None:
        # --tests includes test=true examples and benches, as in the default Cargo selection.
        for targets in ("--tests", "--doc"):
            subprocess.run(["cargo", "test", *SELECTION, "--timings", targets, "--", *SKIPS],
                           check=True)
    else:
        examples = ordinary_examples()[args.example_shard - 1::SHARDS]
        print(f"Example shard {args.example_shard}/{SHARDS}: {', '.join(examples)}", flush=True)
        if examples:
            subprocess.run(["cargo", "build", *SELECTION, "--timings", "--profile", "test",
                            *(arg for name in examples for arg in ("--example", name))], check=True)


if __name__ == "__main__":
    main()
