#!/usr/bin/env python3
"""Compare registry uploads with the exact archives approved for a release."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from validate_release_packages import publishable_packages, release_order


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def archive_checksum(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def package_tag(name, version):
    prefix = "crate-" if name.startswith("oi-kit-inference") else ""
    return f"{prefix}{name}-v{version}"


def prepare(directory):
    if output("git", "status", "--porcelain"):
        raise ValueError("release receipts require a clean checkout")
    commit = output("git", "rev-parse", "HEAD")
    packages = publishable_packages(json.loads(output(
        "cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"
    )))
    tags = set(output("git", "tag", "--list").splitlines())
    versions = {}
    for name in release_order(packages):
        version = packages[name]["version"]
        tag = package_tag(name, version)
        if tag in tags and output("git", "rev-parse", f"{tag}^{{commit}}") != commit:
            continue
        versions[name] = version
    if not versions:
        raise ValueError("no release candidates at this commit")
    directory.mkdir(parents=True, exist_ok=False)
    selection = [arg for name in versions for arg in ("-p", name)]
    subprocess.run(["cargo", "package", "--locked", "--no-verify", "--target-dir",
                    str(directory), *selection], check=True)
    records = []
    for name, version in versions.items():
        stem = f"{name}-{version}"
        archive = directory / "package" / f"{stem}.crate"
        with tarfile.open(archive, "r:gz") as tar:
            info = json.load(tar.extractfile(f"{stem}/.cargo_vcs_info.json"))
        if info["git"]["sha1"] != commit or info["git"].get("dirty"):
            raise ValueError(f"{archive.name} has unexpected VCS provenance")
        records.append(dict(name=name, version=version,
                            sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    (directory / "receipts.json").write_text(json.dumps({
        "commit": commit, "cargo": output("cargo", "-V"), "packages": records
    }, indent=2) + "\n")


def open_url(url):
    request = Request(url, headers={"User-Agent": "oi-kit-inference release verification "
                                    "(https://github.com/aaif-goose/oi-kit-inference)"})
    return urlopen(request, timeout=60)


def verify(directory, require_published):
    receipts = json.loads((directory / "receipts.json").read_text())
    if output("git", "rev-parse", "HEAD") != receipts["commit"]:
        raise ValueError("checked-out commit differs from the release receipts")
    for record in receipts["packages"]:
        name, version, expected = record["name"], record["version"], record["sha256"]
        with (directory / "package" / f"{name}-{version}.crate").open("rb") as archive:
            if archive_checksum(archive) != expected:
                raise ValueError(f"{name} {version}: local archive differs from receipt")
        endpoint = f"https://crates.io/api/v1/crates/{name}/{version}"
        try:
            with open_url(endpoint) as response:
                published = json.load(response)["version"]
        except HTTPError as error:
            if error.code == 404 and not require_published:
                print(f"{name} {version}: pending")
                continue
            raise
        if published["checksum"] != expected or published["yanked"]:
            raise ValueError(f"{name} {version}: unexpected registry checksum or yanked version")
        with open_url(f"https://static.crates.io/crates/{name}/{name}-{version}.crate") as remote:
            if archive_checksum(remote) != expected:
                raise ValueError(f"{name} {version}: downloaded archive differs from receipt")
        print(f"{name} {version}: verified {expected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "confirm"])
    parser.add_argument("directory", type=Path, help="release receipt directory outside checkout")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory.resolve())
    else:
        verify(args.directory, require_published=args.action == "confirm")
