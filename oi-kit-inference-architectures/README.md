# oi-kit-inference-architectures

`oi-kit-inference-architectures` provides oi-kit-inference's backend-neutral text, multimodal, and
realtime model families. It owns model configuration, checkpoint schemas,
parameter topology, state geometry, parallel semantic plans, and model
execution equations. It also owns the total cold selector, architecture-aware
inspection state, and exact prepared-source roles consumed by backends.

`construct_prepared_execution` consumes the retained selection and source bundle
through sealed typed routes. It owns prediction/source agreement, communication
consistency, processor preparation and common executable facts. Backends supply
native contexts, materializers, visitors and final adapters. Explicit state-profile
sets share visitor dispatch while retaining each profile's static trait bounds;
a minimal key/value route does not require optional neural mechanisms.

Architecture implementations are generic over the traits from `oi-kit-inference-nn`.
Concrete backends retain control of tensors, storage, graph construction,
kernel fusion, streams, caches, and collectives. This keeps every model family
available without enabling a concrete backend or native runtime.

Architecture-owned processor requests are executed as portable host
transformations through `oi-kit-inference-media`; a concrete backend receives only the
validated processed buffer and lowers it to its native tensor type.

Most applications should use
[`oi-kit-inference`](https://github.com/aaif-goose/oi-kit-inference/tree/main/oi-kit-inference). Backend authors and
model-family integrations can use this crate with `oi-kit-inference-runtime` and
`oi-kit-inference-nn` to assemble portable execution.

See the [backend architecture
guide](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/backend-architecture.md) for
the ownership and dependency rules.

## License

Licensed under either Apache-2.0 or MIT.

## Verification

The [model support matrix](../doc/model-support.md#family-matrix) links to released-checkpoint evidence. Numerical
acceptance compares the same checkpoint with an independent pinned implementation;
shared execution conformance covers state and residency contracts. Narrow
component investigations and generated tensors stay outside the tracked tree.
