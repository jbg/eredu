# Releasing workspace crates

There is deliberately no workspace-wide package version. Each publishable
crate declares and advances its own version, so a crate can release without
forcing unrelated workspace crates to release. When a crate version changes,
update the corresponding requirement in `[workspace.dependencies]` and any
dependent crates that need the new release; Cargo includes those requirements
when it packages path dependencies.

Choose the next version by comparing all pending changes with the latest
version actually published on crates.io, not with an earlier development
phase. Reuse that pending version until publication unless later changes need
a different compatibility level. For these pre-1.0 crates,
breaking public API changes require the next minor version; compatible fixes
use the next patch. Leave unchanged crates at their published version and
start new crates at `0.1.0`. A binary-only crate can take a patch for internal
dependency updates when its command-line interface remains compatible.

## Git lineage notices

When retiring an API experiment or rewriting a branch used by consumers, preserve
the displaced history under a named archive ref and add a dated
[changelog entry](../CHANGELOG.md) linked from the README. Name the affected public
APIs, the last previously published branch revision, the immutable archive snapshot,
the base or replacement lineage, and the pinning or migration path. Distinguish an
archival checkpoint from a validated release. Publish that notice with the branch
change so consumers do not have to reconstruct the transition from diffs or reflogs.

## Archive validation

Every publishable crate must pass the same archive validation before a release:

```bash
python3 validation/validate_release_packages.py
```

The validator creates archives with the repository's pinned Cargo. By default
it compiles extracted archives and external consumers using the invoking
toolchain. The `--package-msrv` option selects each package's declared minimum
for these builds. The portable facade and MLX support Rust 1.89. The optional
Candle backend requires Rust 1.94. To exercise both minima locally:

```bash
rustup toolchain install 1.89.0 --profile minimal --component llvm-tools-preview
rustup toolchain install 1.94.0 --profile minimal --component llvm-tools-preview
python3 validation/validate_release_packages.py --package-msrv
```

Cargo packages the selected workspace members together with `cargo package --locked
--no-verify`. This produces distributable lockfiles with checksums for registry
dependencies. The validator derives the package order from Cargo metadata,
including optional, target-specific, build, and development dependencies. Each
archive must fit within 10 MiB. The validator stages the archives in temporary
local registries before checking extracted sources, default features, test targets,
doctests and downstream resolution. An explicit `--target-dir` retains compiler
outputs and the original `.crate` files for release auditing. For development
work on uncommitted changes, pass `--allow-dirty`.

The release-package workflow verifies the archives on Ubuntu at each declared
minimum and on stable with the CPU MLX prerequisites. To run the stable leg locally:

```bash
rustup toolchain install stable --profile minimal
RUSTUP_TOOLCHAIN=stable python3 validation/validate_release_packages.py
```

Archive test targets are compiled and doctests run without default features,
while Cargo's normal package verification still compiles each crate's default
packaged targets. Packaging does not need an Apple or NVIDIA runner:
target-native Metal and CUDA coverage remains in the platform workflows.

Routine **CI** checks workspace formatting with the pinned Rust toolchain and
runs three test jobs on code pull requests and main pushes:

- **Portable workspace** on Linux runs the portable crate tests, including host
  media processing, facade/backend conformance, and validation-tooling tests.
- **Native backend** on macOS runs the ordinary isolated Metal backend units and
  native CLI tests, sharing one native build and Rust cache.
- **Candle CPU facade and CLI** on Linux checks the facade with image, audio and
  tensor capture enabled and runs the CLI decision tests.

Documentation-only changes skip these jobs. New commits cancel superseded runs.
Vendored MLX patch, test, or archive changes add one focused Linux patch-test job
on the PR; this job does not repeat on the merge push. Routine CI does not run a
release planner, cross-compilation matrix, CUDA builds, Windows builds, MSRV
matrix, package archives, ignored Ring smoke tests, or native integration/doctest
sweeps.

The **Native release gate** runs weekly and by manual dispatch or reusable-workflow
call. Run it once for the exact release commit before publication. Its `full` input
is enabled by default and selects workspace tests, all six Apple cross targets
(including tvOS and visionOS device/simulator pairs), Linux CPU/MSRV/CUDA/NCCL,
Windows CPU and CUDA 12.9.1/13.0.2, and package validation on stable and at each declared minimum.
These compatibility jobs have no PR, main-push, or nightly triggers. The weekly
sweep retains active-platform coverage, including iOS, but excludes tvOS and
visionOS: those four device/simulator builds run only for releases. The separate
Windows CUDA compatibility workflow is manual, for focused checks without
repeating the weekly or release gate. Self-hosted GPU execution remains opt-in
through `run_windows_gpu` and `run_linux_gpu`.

The release gate's Linux build denies workspace Clippy warnings and checks each
weakly forwarded facade feature (`metal`, `cuda`, `nccl`, `image`, and `audio`)
without `mlx` at the minimum supported Rust version. Full native validation
includes integration and documentation targets, ignored semantic/cache tests,
and five representative Ring smoke contracts. The macOS consumer job runs the
tests and doctests. Three additional macOS jobs divide the enabled example
executables between them and link each one with the same package features and
test profile. Each runner uses Cargo's default compiler parallelism.

For a deliberately scoped release check, disable `full`. The planner compares
the candidate with the most recent successful full main gate, retaining the
plan as the `release-plan` artifact. Only its narrow reviewed implementation
scope is eligible: public surface, native/build/toolchain, external dependency,
and unrecognized changes require the complete matrix. More than 20 files or
1,000 changed lines also requires full coverage. This classifier never expands routine PR CI.
Weekly checks always select full coverage, apart from the release-only targets. Missing or expired receipts fall back to the
verified baseline `084458c34eabd80eb3bf8d85d13d3c7ea1c5b499`.

The **Extended Ring conformance** workflow runs the complete synthetic Ring suite
weekly and on manual dispatch, independently of routine CI and the release
compatibility gate. It builds the `oi-kit-inference` native Ring integration executable
once with the optimized `conformance` profile. Five synthetic cases exercise
partitioned checkpoint loading, bounded consensus, rank-local failure agreement,
and realtime execution and publication. Released-checkpoint cases run separately
with their pinned fixtures. Each CI case runs in a fresh process with a deadline
that also covers its child workers. Selected tests, logs and timings are saved
as artifacts.

Run a focused case locally by name:

```bash
python3 validation/run_native_ring_tests.py \
  --filter ring_two_process_partition_load --results-dir /tmp/oi-kit-inference-ring-results
```

Before publication, require a successful **manual dispatch or reusable-call**
release gate for the exact release commit and inspect its release plan. Either automatically
selected scope is valid; do not manually omit a failed required check. Reuse that
successful run rather than launching a second identical matrix. These are
verification workflows; they never publish crates or create release tags.

For a bounded release, validate just its release roots and unpublished workspace
dependencies (normal, build, development, optional and target-specific):

```bash
python3 validation/validate_release_packages.py \
  --packages oi-kit-inference-architectures oi-kit-inference-backend-mlx oi-kit-inference oi-kit-inference-cli \
  --target-dir target/release-validation
```

Unselected published dependencies resolve from crates.io, rather than being
repackaged from the workspace. Registry lookup errors fail validation; they do
not count as proof that a dependency is published. The CI plan supplies pending crate roots in publication order, comparing each
crate with its own current-version release tag. Previously published scoped
changes therefore do not accumulate in the next release's archive set. Full
release checks validate every package. Both the stable and minimum-version archive jobs
remain mandatory. The target directory can persist across runs. Each staged
registry is identified by the archive checksum and its complete index record.
A process lock protects staging. Temporary registries and extracted sources
are removed at the end of validation.

To run the native release preflight locally on an Apple silicon host outside a
sandbox:

```bash
bash validation/preflight.sh
```

Native initialization failure is an error, never a skip. See
[the development iteration guide](development.md) for focused test commands,
reference-harness filtering, and the independent native build cache.

The two production-model realtime parity tests are explicit opt-in gates
because their released model directories are not stored in the repository or
provisioned on the GitHub-hosted runner. Run either test separately with its
documented `OI_KIT_INFERENCE_MOSHI_NATIVE_FIXTURE` or
`OI_KIT_INFERENCE_MOSHI_PERSONAPLEX_FIXTURE` directory when validating those artifacts.

## Release identities and automation

The package tag for the facade is `crate-oi-kit-inference-v<version>`. Its
siblings use `crate-<cargo-package-name>-v<version>`. SafeMLX continues to
use `<cargo-package-name>-v<version>`. Each published package has its own
release history and changelog in its package directory. The root changelog
records project notices. The separate `oi-kit-inference-v<version>` tag marks
a project announcement and identifies its exact commit.

[release-plz](https://release-plz.dev/docs/config) compares each package with its
crates.io baseline, updates dependent requirements as necessary, and opens a
release PR. Review the dependency lower bounds and changelog for every package
that needs a changed dependency. The two private packages are excluded. The
release PR uses a repository-scoped GitHub App so its changes trigger ordinary
CI. Configure `RELEASE_APP_CLIENT_ID` and the `RELEASE_APP_PRIVATE_KEY` secret
for an organisation-managed App installed on this repository with contents and
pull-request write access. Set up a protected `crates-io` environment with
maintainer reviewers and deployment restricted to `main`.

After bootstrap, enable the repository variable `RELEASE_AUTOMATION_ENABLED=true`.
Squash-merge the reviewed release PR, then dispatch **Native release gate** on
`main` at that SHA. The publish job runs after a successful manual gate for a
merged release PR, checks out the tested SHA, and serializes publication across
packages. Squashing makes the SHA selected by release-plz match the SHA used by
the gate. Confirm the SHA, package set, gate coverage and recovery receipts
before approving the protected environment. The workflow verifies the gate's
retained SHA and complete package set, then saves the approved archives and
checksums before uploading. It checks every available candidate against the
registry before release and every candidate after release. Release-plz publishes in dependency
order, waits for indexing, and creates per-package tags and GitHub releases.
The package releases leave the project's latest-release marker available for a
project announcement. [Release command](https://release-plz.dev/docs/usage/release)

The workflow requests an OIDC token for publication. Each public crate needs a
crates.io trusted publisher for `aaif-goose/oi-kit-inference`, filename
`release-plz.yml`, environment `crates-io`. Configure this binding and
organisation recovery ownership with explicit approval. Grant access to at least
two maintainers who can manage crate ownership as individual crate owners,
as well as the approved GitHub team. Confirm invitations and test access with
those maintainers. Team ownership alone has limited administration rights.
[Trusted Publishing](https://crates.io/docs/trusted-publishing) ·
[Cargo ownership](https://doc.rust-lang.org/cargo/reference/publishing.html#cargo-owner)

## Initial publication

The first publication creates 17 public oi-kit-inference packages at `0.1.0`.
A new crate has no trusted publisher configuration until it exists. Use
an expiring, scoped token with `publish-new` for the first uploads. An
existing SafeMLX crate requires `publish-update` or its own configured trusted
publisher. Obtain explicit approval before issuing credentials, publishing,
or changing ownership. Keep regular automated publication disabled through
bootstrap. This one-time Cargo procedure records evidence for resuming a
partially completed release. [Release-plz authentication](https://release-plz.dev/docs/github/quickstart)

1. Complete [repository transfer](repository-transfer.md), record the approved
   full Git SHA and check it out in a clean clone of the destination. Confirm
   that the complete native release gate and packaged consumers passed at that
   SHA. Record unavailable hardware or failed verification before deciding
   readiness. Retain all evidence in a release directory outside the checkout.
2. Run the following in the clean checkout, with `RECEIPTS` set to that
   directory. Compare every public name, version, tag and owner with the
   registry and the release scope. A 404 for a name is a point-in-time
   availability check. A 403, timeout or other failed lookup needs investigation.

   ```bash
   git rev-parse HEAD > "$RECEIPTS/commit"
   cargo metadata --locked --no-deps --format-version 1 > "$RECEIPTS/metadata.json"
   jq -e '[.packages[] | select(.publish != [] and (.name | startswith("oi-kit-inference")))] |
     length == 17 and all(.version == "0.1.0")' "$RECEIPTS/metadata.json"
   python3 validation/validate_release_packages.py --print-order > "$RECEIPTS/order"
   python3 validation/validate_release_packages.py --target-dir "$RECEIPTS/rehearsal"
   ```

3. Prepare receipts for the candidates at the frozen SHA. The receipt command
   selects packages with a new package tag or a tag already at this commit.
   At bootstrap this yields the 17 renamed packages, `safemlx` and
   `safemlx-sys`. The published `safemlx-internal-macros` release resolves
   from crates.io. The command records the commit, toolchain version, package
   order, archive bytes and SHA-256 digests. Check the selection and run the
   rehearsal for exactly these packages, using the repository's pinned toolchain.
   Compare each retained candidate archive with its tested counterpart.

   ```bash
   python3 validation/release_receipts.py prepare "$RECEIPTS/candidates"
   jq -e '.packages | length == 19' "$RECEIPTS/candidates/receipts.json"
   packages=$(jq -c '[.packages[].name]' "$RECEIPTS/candidates/receipts.json")
   python3 validation/validate_release_packages.py --packages-json "$packages" \
     --target-dir "$RECEIPTS/tested"
   for archive in "$RECEIPTS"/candidates/package/*.crate; do
     cmp "$archive" "$RECEIPTS/tested/package/${archive##*/}" || exit 1
   done
   python3 validation/release_receipts.py check "$RECEIPTS/candidates"
   ```

4. For each new or updated crate in the recorded order, first resolve the
   exact name and version on crates.io. For a previously completed upload,
   follow the recovery procedure below. Otherwise run `cargo publish --locked
   --dry-run -p NAME` using the pinned toolchain and a dedicated target
   directory. Compare the resulting `.crate` with its approved rehearsal
   archive. Investigate any difference before upload. After approval, run
   `cargo publish --locked -p NAME` using the same checkout and environment.
   Keep the uploaded archive and registry checksum with the release receipts.
   Wait until the index serves the version before advancing to dependents.
5. For each confirmed upload, add its unique package tag to the frozen SHA
   and push just that tag. Use `gh release create TAG --verify-tag --latest=false
   --notes-file FILE` with package-specific notes. Verify any existing tag
   peels to the approved SHA. Historical tags and releases remain available.
6. Run `python3 validation/release_receipts.py confirm "$RECEIPTS/candidates"`
   to require matching registry metadata and downloaded bytes for every candidate.
   Confirm the actual registry graph from a clean consumer directory and clean
   Cargo home, with dependencies specified by version only. Check default and
   minimal facade builds, CLI installation (`cargo install oi-kit-inference-cli
   --version 0.1.0 --locked`), CLI execution, downstream macros, and the same
   portable and native inference cases as the rehearsal. Verify docs.rs build
   status at `https://docs.rs/crate/NAME/VERSION/builds` for each public
   library. Record the platform coverage and inspect native documentation.
7. With approval, set permanent recovery ownership and OIDC for each crate,
   revoke the bootstrap token, and enable the ongoing workflow. Once the set
   is verified, create the annotated `oi-kit-inference-v0.1.0` tag at the frozen
   SHA. Push just that tag. Create the project GitHub release with
   `gh release create oi-kit-inference-v0.1.0 --verify-tag --latest
   --notes-file doc/migration.md`. This is the migration announcement.

### Recovery after an interrupted release

Keep the commit, package names, versions, archived bytes and checksum list
from the approved execution. Pause publication while resolving an uncertain
outcome. Check both the registry version record
(`https://crates.io/api/v1/crates/NAME/VERSION`, field `version.checksum`)
and the sparse index entry. Download the registry archive and compare its
SHA-256 with the retained approved archive. Confirm its embedded
`.cargo_vcs_info.json` commit when present. A matching version string alone
cannot identify the release. Retain the verified evidence for each completed
upload before proceeding to the next package or retrying release-plz. Download
the original workflow's `release-receipts-<attempt>` artifact after a failed
automated release. At its frozen SHA, run `python3 validation/release_receipts.py
check DIRECTORY` on those original receipts before authorizing a rerun. The
`check` command allows pending versions. The `confirm` command requires
every candidate to be published.

| Observation | Action |
| --- | --- |
| 401/403 | Verify token scope, crate ownership and expiry, or the workflow's repository, filename, environment and OIDC permission. Resume the same release after authorization is restored. |
| 429 | Honor `Retry-After` and recheck the registry before retrying. First uploads and updates have separate rate limits. |
| Upload returned success or timed out, index entry missing | Poll the API and sparse index with backoff. Contact the registry if the upload remains ambiguous. |
| Version visible and checksum matches | Record the receipt, then complete any missing package tag and GitHub release at the frozen SHA. Continue with pending uploads. |
| Version visible and checksum differs | Stop and establish ownership and provenance. Preserve all artifacts. Obtain review for the corrective version and affected dependency requirements. |
| Archive fails before upload | Fix the defect, freeze a newly reviewed commit, and repeat affected package and consumer acceptance. Plan around any versions already uploaded. |

Release-plz can skip an existing tag or an already indexed version. Check for
missing tags and GitHub releases as well as missing registry artifacts before
resuming. A published version is immutable. A verified defect in a published
crate requires a separately approved corrective release; record its affected
versions and the downstream action. Legacy releases retain their original
availability.

## Native numerical validation

Native numerical validation sets `MLX_ENABLE_TF32=0` before MLX initialization
so FP32 reference tolerances apply on NAX-capable Macs as well. The backend unit
runner defaults to one fresh process per test to isolate global allocator
observations, failed submissions, and process-lifetime stream workers. Each process
also receives a temporary prepared-checkpoint cache: cold fixtures are repeatable
and warm-cache checks reuse entries within their own test. An explicit
`--batch-size` groups tests sequentially; `MLX_ENABLE_TF32=1` selects native TF32
dispatch for targeted compatibility checks.
