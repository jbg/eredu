//! Architecture-neutral neural-network building blocks.

pub(crate) mod arithmetic;
/// Shared attention inputs, transforms, cache updates, and kernels.
pub mod attention;
pub(crate) mod codebooks;
/// Architecture-neutral block-scaled FP8 projections.
pub mod fp8;
pub(crate) mod gated_arithmetic;
pub(crate) mod gated_convolution;
/// Gated-delta recurrent scans shared by linear-attention architectures.
pub mod gated_delta;
pub(crate) mod grouped;
pub(crate) mod grouping;
pub(crate) mod layer_norm_memory;
/// Activation functions.
pub mod layers;
pub(crate) mod linear;
pub(crate) mod matrix;
/// Allocation-free memory facts for reusable mechanisms.
pub mod memory;
pub(crate) mod mixed_projection;
pub(crate) mod module;
pub(crate) mod native_quantization;
pub(crate) mod nested;
pub(crate) mod normalization;
/// Bounded execution of retained NVFP4 values and exact scale companions.
pub(crate) mod nvfp4;
pub(crate) mod ordered_bf16_attention;
pub(crate) mod ordered_f32;
pub(crate) mod parameter_conversion;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) mod prefill_workspace;
pub(crate) mod primitives;
/// Opt-in capture and isolated replay for native projection diagnostics.
#[cfg(feature = "projection-profiling")]
pub mod projection_profile;
pub(crate) mod relative_attention;
pub(crate) mod rope;
pub(crate) mod selective_scan;
/// Backend-neutral architecture operators specialized to MLX.
pub mod shared;
mod sparse_q8;
/// Shared tensor and attention-mask helpers.
pub mod tensor;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) mod windowed_overlap_add;
