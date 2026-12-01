#!/usr/bin/env python3
"""Build every publishable workspace crate against an ephemeral local registry."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from graphlib import TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


MAX_ARCHIVE_BYTES = 10 * 1024 * 1024
SOURCE_EPOCH = 946684800  # Stable source mtimes across fresh CI checkouts.


def run(
    command: list[str],
    *,
    cwd: Path,
    capture: bool = False,
    env: dict[str, str] | None = None,
) -> str:
    print(f"+ {shlex.join(command)}", flush=True)
    started = time.monotonic()
    result = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        env=env,
    )
    print(f"    elapsed: {time.monotonic() - started:.2f}s", flush=True)
    return result.stdout if capture else ""


def cargo_metadata(workspace: Path) -> dict[str, Any]:
    return json.loads(
        run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=workspace,
            capture=True,
        )
    )


def toolchain_environment(workspace: Path) -> dict[str, str]:
    """Keep archive and consumer checks on the invoking workspace's toolchain."""
    environment = os.environ.copy()
    if "RUSTUP_TOOLCHAIN" not in environment and shutil.which("rustup") is not None:
        active = run(
            ["rustup", "show", "active-toolchain"], cwd=workspace, capture=True
        ).split()
        if not active:
            raise RuntimeError("rustup did not report an active workspace toolchain")
        environment["RUSTUP_TOOLCHAIN"] = active[0]
    return environment


def publishable_packages(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    members = set(metadata["workspace_members"])
    return {
        package["name"]: package
        for package in metadata["packages"]
        if package["id"] in members and package["publish"] != []
    }


def release_order(packages: dict[str, dict[str, Any]]) -> list[str]:
    """Cargo also resolves versioned development dependencies for packaged lockfiles."""
    graph = TopologicalSorter()
    for name, package in sorted(packages.items()):
        dependencies = set()
        for dependency in package["dependencies"]:
            other = dependency["name"]
            if other in packages:
                dependencies.add(other)
            elif dependency.get("path") is not None:
                raise RuntimeError(f"{name} has a path dependency on private package {other}")
        graph.add(name, *sorted(dependencies))
    return list(graph.static_order())


@contextmanager
def staging_directory(base: Path):
    """Stable paths, exclusive writers, and no accumulated source snapshots."""
    base.mkdir(parents=True, exist_ok=True)
    with (base / "lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.write(b"\0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        active = base / "active"
        # A previous interrupted invocation may have left generated files.
        shutil.rmtree(active, ignore_errors=True)
        active.mkdir()
        try:
            yield active
        finally:
            shutil.rmtree(active)


def staging_root(workspace: Path) -> Path:
    # Cargo searches ancestor manifests/configuration, including above target.
    # Keep archive/consumer checks outside the invoking workspace entirely.
    identity = hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"oi-kit-inference-release-staging-{identity}"


def normalize_source_times(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            os.utime(path, (SOURCE_EPOCH, SOURCE_EPOCH))


def index_path(crate_name: str) -> Path:
    name = crate_name.lower()
    if len(name) == 1:
        return Path("1") / name
    if len(name) == 2:
        return Path("2") / name
    if len(name) == 3:
        return Path("3") / name[0] / name
    return Path(name[:2]) / name[2:4] / name


def split_features(
    features: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split index-v1 features from names requiring the index-v2 grammar."""
    modern = {
        name
        for name, values in features.items()
        if any(value.startswith("dep:") or "?/" in value for value in values)
    }
    changed = True
    while changed:
        changed = False
        for name, values in features.items():
            feature_references = {
                value for value in values if "/" not in value and not value.startswith("dep:")
            }
            if name not in modern and feature_references & modern:
                modern.add(name)
                changed = True
    old = {name: values for name, values in features.items() if name not in modern}
    new = {name: values for name, values in features.items() if name in modern}
    return old, new


def registry_dependency(
    dependency: dict[str, Any], publishable_names: set[str]
) -> dict[str, Any]:
    actual_name = dependency["name"]
    renamed = dependency.get("rename")
    source = dependency.get("source")
    if actual_name in publishable_names:
        registry = None
    elif dependency.get("path") is not None:
        # Unchanged workspace dependencies are deliberately resolved from the
        # real registry, just as they will be after this release is published.
        registry = "https://github.com/rust-lang/crates.io-index"
    elif source and source.startswith("registry+"):
        registry = source.removeprefix("registry+")
    else:
        raise RuntimeError(f"cannot stage non-registry dependency {actual_name}: {source}")

    result: dict[str, Any] = {
        "name": renamed or actual_name,
        "req": dependency["req"],
        "features": dependency["features"],
        "optional": dependency["optional"],
        "default_features": dependency["uses_default_features"],
        "target": dependency.get("target"),
        "kind": dependency.get("kind") or "normal",
        "registry": registry,
    }
    if renamed:
        result["package"] = actual_name
    return result


def registry_record(
    package: dict[str, Any], checksum: str, publishable_names: set[str]
) -> dict[str, Any]:
    old_features, new_features = split_features(package["features"])
    record: dict[str, Any] = {
        "name": package["name"],
        "vers": package["version"],
        "deps": [
            registry_dependency(dependency, publishable_names)
            for dependency in package["dependencies"]
        ],
        "cksum": checksum,
        "features": old_features,
        "yanked": False,
    }
    if package.get("links") is not None:
        record["links"] = package["links"]
    if package.get("rust_version") is not None:
        record["rust_version"] = package["rust_version"]
    if new_features:
        record["features2"] = new_features
        record["v"] = 2
    return record


def write_cargo_config(
    config: Path, staged: list[dict[str, Any]],
    root_package: tuple[str, Path] | None = None,
) -> None:
    lines = []
    for package in staged:
        lines.extend([f'[registries.{package["name"]}]',
                      f'index = {json.dumps(package["index"].as_uri())}', ""])
    if staged:
        lines.extend(["", "[patch.crates-io]"])
        for package in staged:
            if root_package is not None and package["name"] == root_package[0]:
                lines.append(f'{json.dumps(package["name"])} = {{ path = {json.dumps(str(root_package[1]))} }}')
            else:
                lines.append(
                    f'{json.dumps(package["name"])} = '
                    f'{{ version = "={package["version"]}", registry = "{package["name"]}" }}'
                )
        if root_package is not None:
            root = next(package for package in staged if package["name"] == root_package[0])
            # A test helper may depend back on the package under test. Resolve
            # that edge to this extracted archive, preserving Rust type identity.
            lines.extend([
                "", f'[patch.{json.dumps(root["index"].as_uri())}]',
                f'{json.dumps(root_package[0])} = {{ path = {json.dumps(str(root_package[1]))} }}',
            ])
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")


def git_commit_index(index: Path, relative_path: Path, message: str) -> None:
    run(["git", "add", "config.json", str(relative_path)], cwd=index)
    run(
        [
            "git",
            "-c",
            "user.name=oi-kit-inference release validation",
            "-c",
            "user.email=release-validation@invalid",
            "commit",
            "--quiet",
            "-m",
            message,
        ],
        cwd=index,
    )


def stage_package(
    package: dict[str, Any],
    archive: Path,
    destination: Path,
    staged: list[dict[str, Any]],
) -> dict[str, Any]:
    name = package["name"]
    version = package["version"]
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    # Each archive has its own immutable registry. Adding the next crate must
    # not change the identities of dependencies that Cargo already compiled.
    dependencies = {entry["name"]: entry["index"].as_uri() for entry in staged}
    record = registry_record(package, checksum, set(dependencies))
    for dependency in record["deps"]:
        dependency_name = dependency.get("package", dependency["name"])
        if dependency_name in dependencies:
            dependency["registry"] = dependencies[dependency_name]
    encoded = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
    identity = hashlib.sha256(encoded.encode()).hexdigest()
    root = destination / identity
    index = root / "index"
    downloads = root / "downloads"
    if index.exists():
        if ((index / index_path(name)).read_text() != encoded
                or hashlib.sha256((downloads / name / version / "download").read_bytes()).hexdigest() != checksum):
            raise RuntimeError(f"immutable registry contents changed: {root}")
        return {"name": name, "version": version, "index": index}
    index.mkdir(parents=True)
    download = downloads / name / version / "download"
    download.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(archive, download)
    (index / "config.json").write_text(
        json.dumps({"dl": downloads.as_uri(), "api": "http://127.0.0.1:9"}) + "\n")
    run(["git", "init", "--quiet", "--initial-branch=main"], cwd=index)
    relative_index_path = index_path(name)
    index_file = index / relative_index_path
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(encoded, encoding="utf-8")
    git_commit_index(index, relative_index_path, f"Stage {name} {version}")
    print(f"    immutable registry: {identity}", flush=True)
    return {"name": name, "version": version, "index": index}


def validate_packaged_tests(
    package: dict[str, Any],
    archive: Path,
    destination: Path,
    config: Path,
    environment: dict[str, str],
    staged: list[dict[str, Any]] | None = None,
) -> None:
    destination = destination / hashlib.sha256(archive.read_bytes()).hexdigest()
    shutil.unpack_archive(archive, destination, "gztar")
    package_root = (destination / f'{package["name"]}-{package["version"]}').resolve()
    normalize_source_times(package_root)
    if staged is not None:
        config = destination / "cargo-config.toml"
        write_cargo_config(config, staged, (package["name"], package_root))
    # Preserve Cargo package's default-feature build verification after staging.
    run(["cargo", "build", "--config", str(config)], cwd=package_root, env=environment)
    library_kinds = {"lib", "proc-macro"}
    if not any(library_kinds.intersection(target["kind"]) for target in package["targets"]):
        return
    run(
        [
            "cargo",
            "test",
            "--timings",
            "--no-run",
            "--all-targets",
            "--no-default-features",
            "--config",
            str(config),
        ],
        cwd=package_root,
        env=environment,
    )
    run(
        [
            "cargo",
            "test",
            "--doc",
            "--no-default-features",
            "--config",
            str(config),
        ],
        cwd=package_root,
        env=environment,
    )


def validate_downstream_consumer(
    package: dict[str, Any],
    destination: Path,
    config: Path,
    environment: dict[str, str],
) -> None:
    if package["name"] == "oi-kit-inference-cli":
        destination.mkdir(parents=True, exist_ok=True)
        installation = destination / "installed"
        run(
            ["cargo", "install", package["name"], "--locked", "--version", f"={package['version']}",
             "--registry", package["name"], "--debug", "--root", str(installation),
             "--config", str(config)],
            cwd=destination, env=environment,
        )
        executable = "oi-kit-inference.exe" if os.name == "nt" else "oi-kit-inference"
        run([str(installation / "bin" / executable), "--help"], cwd=destination, env=environment)
        return
    library_kinds = {"lib", "proc-macro"}
    if not any(library_kinds.intersection(target["kind"]) for target in package["targets"]):
        return

    consumer = destination / package["name"]
    source = consumer / "src"
    source.mkdir(parents=True)
    (consumer / "Cargo.toml").write_text(
        "\n".join(
            [
                "[package]",
                f'name = "{package["name"]}-release-consumer"',
                'version = "0.0.0"',
                'edition = "2021"',
                "",
                "[dependencies]",
                f'{package["name"]} = {{ version = "={package["version"]}", '
                f'registry = "{package["name"]}", default-features = false }}',
                "",
            ]
        ),
        encoding="utf-8",
    )
    consumer_source = ""
    if package["name"] == "oi-kit-inference-nn":
        consumer_source = (
            "#[derive(oi_kit_inference_nn::Parameterized)]\n"
            '#[parameterized(tensor = "u32")]\n'
            "pub struct External {}\n"
        )
    elif package["name"] == "oi-kit-inference-backend-mlx-macros":
        # PhysicalParameters targets its caller's module contract. Exercise
        # delegation through an explicitly qualified module in another crate.
        consumer_source = """pub mod physical {
    pub mod module {
        pub type ModuleParamRef<'a> = &'a ();
        pub type ModuleParamMut<'a> = &'a mut ();
        pub trait PhysicalParameters {
            fn freeze_parameters(&mut self, recursive: bool);
            fn unfreeze_parameters(&mut self, recursive: bool);
            fn parameters(&self) -> ModuleParamRef<'_>;
            fn parameters_mut(&mut self) -> ModuleParamMut<'_>;
            fn trainable_parameters(&self) -> ModuleParamRef<'_>;
        }
    }
}

#[derive(oi_kit_inference_backend_mlx_macros::PhysicalParameters)]
#[module(root = crate::physical)]
pub enum External<T: physical::module::PhysicalParameters> {
    Layer(T),
}
"""
    (source / "lib.rs").write_text(consumer_source, encoding="utf-8")
    normalize_source_times(consumer)
    run(
        ["cargo", "check", "--timings", "--config", str(config)],
        cwd=consumer,
        env=environment,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-msrv", action="store_true",
        help="compile each archive and its downstream consumer with the package's declared minimum Rust version",
    )
    parser.add_argument("--print-order", action="store_true", help="print publishable packages in dependency order, one per line")
    parser.add_argument(
        "--packages", nargs="+", help="release roots; add unpublished workspace dependencies automatically",
    )
    parser.add_argument(
        "--packages-json", help="JSON release roots from the CI release plan (an empty list validates nothing)",
    )
    parser.add_argument(
        "--target-dir", type=Path, help="retain compiled dependencies between archive-validation runs",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="validate tracked and untracked working-tree source instead of requiring a clean tree",
    )
    return parser.parse_args()


def published(name: str, version: str) -> bool:
    request = urllib.request.Request(
        f"https://index.crates.io/{index_path(name).as_posix()}",
        headers={"User-Agent": "oi-kit-inference-release-validation"},
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            records = response.read().splitlines()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    return any(record["vers"] == version and not record.get("yanked", False)
               for line in records if (record := json.loads(line)))


def release_closure(packages: dict[str, dict[str, Any]], roots: list[str], available=published) -> list[str]:
    """Stage release roots plus unpublished dependencies, never all consumers."""
    unknown = set(roots) - packages.keys()
    if unknown:
        raise RuntimeError(f"unknown release crates: {sorted(unknown)}")
    selected = set(roots)
    checked = set(roots)
    pending = list(roots)
    while pending:
        for dependency in packages[pending.pop()]["dependencies"]:
            name = dependency["name"]
            if name in packages and name not in checked:
                checked.add(name)
                if not available(name, packages[name]["version"]):
                    selected.add(name)
                    pending.append(name)
    return [name for name in release_order(packages) if name in selected]


def main() -> int:
    arguments = parse_arguments()
    workspace = Path(__file__).resolve().parents[1]
    if arguments.print_order:
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=workspace,
        ))
        print("\n".join(release_order(publishable_packages(metadata))))
        return 0
    status = run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=workspace,
        capture=True,
    )
    if status and not arguments.allow_dirty:
        raise RuntimeError("working tree is dirty; commit changes or pass --allow-dirty")

    metadata = cargo_metadata(workspace)
    packages = publishable_packages(metadata)
    if arguments.packages is not None and arguments.packages_json is not None:
        raise RuntimeError("use only one of --packages or --packages-json")
    roots = arguments.packages
    if arguments.packages_json is not None:
        roots = json.loads(arguments.packages_json)
        if not isinstance(roots, list) or not all(isinstance(name, str) for name in roots):
            raise RuntimeError("--packages-json must contain a list of crate names")
    order = release_order(packages) if roots is None else release_closure(packages, roots)
    if not order:
        print("No release archives selected.")
        return 0

    sizes: list[tuple[str, int]] = []
    with staging_directory(staging_root(workspace)) as root:
        target_dir = arguments.target_dir.resolve() if arguments.target_dir else root / "target"
        target_dir.mkdir(parents=True, exist_ok=True)
        config = root / "cargo-config.toml"
        staged: list[dict[str, Any]] = []
        write_cargo_config(config, staged)
        environment = toolchain_environment(workspace)
        environment["CARGO_TARGET_DIR"] = str(target_dir)

        # Cargo stages selected dependencies in a temporary registry and writes
        # their registry checksums into each archive's distributable lockfile.
        selection = [arg for name in order for arg in ("-p", name)]
        flags = ["--allow-dirty"] if arguments.allow_dirty else []
        packaging_environment = environment.copy()
        # The workspace toolchain supports multi-package registry lockfiles.
        # Extracted archives and consumers use the requested verification toolchain.
        packaging_environment.pop("RUSTUP_TOOLCHAIN", None)
        run(["cargo", "package", "--locked", "--no-verify", *flags, *selection],
            cwd=workspace, env=packaging_environment)
        for crate_name in order:
            package = packages[crate_name]
            archive = target_dir / "package" / f"{crate_name}-{package['version']}.crate"
            size = archive.stat().st_size
            sizes.append((crate_name, size))
            if size > MAX_ARCHIVE_BYTES:
                raise RuntimeError(
                    f"{archive.name} is {size:,} bytes; crates.io permits at most "
                    f"{MAX_ARCHIVE_BYTES:,} bytes"
                )
            print(f"    archive size: {size / 1024:.1f} KiB", flush=True)
            entry = stage_package(package, archive, root / "registries", staged)
            staged.append(entry)
            write_cargo_config(config, staged)

        for entry in staged:
            package = packages[entry["name"]]
            archive = target_dir / "package" / f"{package['name']}-{package['version']}.crate"
            verification_environment = environment
            if arguments.package_msrv:
                minimum = package["rust_version"]
                if not minimum:
                    raise RuntimeError(f"{package['name']} must declare rust-version for MSRV verification")
                verification_environment = dict(environment, RUSTUP_TOOLCHAIN=minimum)
                print(f"Verifying {package['name']} with Rust {minimum}", flush=True)
            validate_packaged_tests(
                package, archive, root / "unit-tests", config, verification_environment, staged,
            )
            validate_downstream_consumer(
                package,
                root / "downstream-consumers" / entry["index"].parent.name,
                config,
                verification_environment,
            )

    print("\nValidated publishable crate archives:")
    for crate_name, size in sizes:
        print(f"  {crate_name:<28} {size / 1024:>9.1f} KiB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
