# oi-kit-inference-evaluation

`oi-kit-inference-evaluation` owns backend-independent evidence, comparison, statistics,
and evaluation drivers. It is not tied to one model family, execution mode, or
backend.

The crate currently provides:

- path-addressed portable evidence over the observation records in
  `oi-kit-inference-core`;
- one parity engine for exact values, numeric tensors, and vocabulary logits;
- categorical-distribution metrics including KL divergence, target NLL delta,
  centered-logit RMSE, top-1 agreement, and top-k overlap;
- reusable latency and deadline summaries;
- a text-checkpoint artifact adapter and the `oi-kit-inference-parity` command used by the
  cross-backend validation workflow; and
- the PersonaPlex dense-versus-quantized driver and blinded suite tooling.

Concrete backends do not implement evaluation policy. They implement ordinary
output observation and, where supported, named activation inspection through
the neutral core contracts. Backend-specific examples may select a device and
load artifacts, but comparisons and thresholds belong here.

The [validation guide](../validation/VALIDATION.md#compare-checkpoint-scores) explains how to compare complete-model scores. Checked-in evidence contains
compact provenance and results; numerical tensors and narrow component
investigations stay outside the repository. Shared execution drivers cover state
contracts across families.

See the [evaluation architecture guide](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/evaluation.md)
and the [PersonaPlex quantization evaluation guide](doc/personaplex-quantization.md).
