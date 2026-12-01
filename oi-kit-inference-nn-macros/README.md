# oi-kit-inference-nn-macros

`oi-kit-inference-nn-macros` provides derive macros used by `oi-kit-inference-nn`. Its
`Parameterized` derive implements backend-neutral parameter traversal for
neural modules while allowing fields to be skipped explicitly.

This is a support crate. Most users should depend on
[`oi-kit-inference-nn`](https://github.com/aaif-goose/oi-kit-inference/tree/main/oi-kit-inference-nn), which re-exports
the derive macro alongside the traits it implements.

## License

Licensed under either Apache-2.0 or MIT.
