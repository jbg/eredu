//! Exact host arithmetic represented as lazy MLX dependencies.

use crate::{
    error::Result,
    utils::{guard::Guarded, runtime_lock},
    Array, Stream,
};

/// Builds an ordered FP32 row-bank query on a CPU stream. The inputs stay
/// lazy and the result is placed on the selected output stream.
pub fn mix_rows(
    values: &Array,
    queries: &Array,
    query_count: i32,
    scale: f32,
    host: &Stream,
    output: &Stream,
) -> Result<Array> {
    let _guard = runtime_lock::enter();
    // SAFETY: The handles remain live through the call. The native primitive
    // validates their geometry and retains both arrays for evaluation.
    Array::try_from_op(|result| unsafe {
        safemlx_sys::mlx_exact_row_mix_f32(
            result,
            values.as_ptr(),
            queries.as_ptr(),
            query_count,
            scale,
            host.as_ptr(),
            output.as_ptr(),
        )
    })
}

/// Builds the exact scalar FP32 softcapped gated product on a CPU stream.
/// Reads the existing input views and leaves the result on that stream.
pub fn softcapped_silu(
    gate: &Array,
    up: &Array,
    gate_cap: f32,
    up_cap: f32,
    host: &Stream,
) -> Result<Array> {
    let _guard = runtime_lock::enter();
    // SAFETY: The native operation retains both borrowed inputs and validates
    // the operands before publishing an output array.
    Array::try_from_op(|result| unsafe {
        safemlx_sys::mlx_exact_softcapped_silu_f32(
            result,
            gate.as_ptr(),
            up.as_ptr(),
            gate_cap,
            up_cap,
            host.as_ptr(),
        )
    })
}

/// Evaluates ordered, unmasked FP32 self-attention for equal
/// `[batch, heads, tokens, width]` arrays. The CPU primitive reads strided
/// inputs as scheduled dependencies and retains one score row per worker.
pub fn unmasked_attention(
    queries: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    host: &Stream,
    output: &Stream,
) -> Result<Array> {
    let _guard = runtime_lock::enter();
    // SAFETY: All handles outlive the call. The native primitive validates
    // the arrays and streams and retains the three input dependencies.
    Array::try_from_op(|result| unsafe {
        safemlx_sys::mlx_unmasked_attention_f32(
            result,
            queries.as_ptr(),
            keys.as_ptr(),
            values.as_ptr(),
            scale,
            host.as_ptr(),
            output.as_ptr(),
        )
    })
}

/// Applies FP32 GELU using the host's scalar float error function. The
/// primitive reads the input view directly when the CPU stream evaluates it.
pub fn scalar_erf_gelu(input: &Array, host: &Stream, output: &Stream) -> Result<Array> {
    let _guard = runtime_lock::enter();
    // SAFETY: All handles outlive the call. The native operation validates
    // the dtype and host stream and retains its input.
    Array::try_from_op(|result| unsafe {
        safemlx_sys::mlx_scalar_erf_gelu_f32(result, input.as_ptr(), host.as_ptr(), output.as_ptr())
    })
}
