//! Register-resident selective recurrence for MLX's four-values-per-lane reduction.
use crate::MlxTensor;
use oi_kit_inference_nn::{SelectiveStateSpaceScanInput, SelectiveStateSpaceScanOutput};
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    ops::indexing::TryIndexOp,
    Array, DeviceType, Dtype, Stream,
};

pub(super) fn run(
    input: &SelectiveStateSpaceScanInput<'_, MlxTensor>,
    [batch, tokens, heads, width]: [i32; 4],
    stream: &Stream,
) -> Result<Option<SelectiveStateSpaceScanOutput<MlxTensor>>, Exception> {
    let values = input.values.as_array();
    let Some(banks) = batch.checked_mul(heads) else {
        return Ok(None);
    };
    // MLX uses its contiguous row reduction for at least 32 output rows.
    if input.input_state.as_array().dim(3) != 128
        || i64::from(banks) * i64::from(width) < 32
        || ![
            input.values,
            input.input_state,
            input.output_state,
            input.time_step,
            input.time_step_bias,
            input.transition_log,
            input.skip,
        ]
        .into_iter()
        .chain(input.initial_state)
        .all(|v| {
            matches!(
                v.as_array().dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        })
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let bias = input
        .time_step_bias
        .as_array()
        .as_dtype(Dtype::Float32, stream)?;
    let transition = input
        .transition_log
        .as_array()
        .as_dtype(Dtype::Float32, stream)?
        .exp(stream)?
        .negative(stream)?;
    let mut state = input.initial_state.map(|v| v.as_array().clone());
    let mut outputs = Vec::new();
    let chunk = i32::try_from(input.chunk_size).unwrap_or(i32::MAX);
    let mut start = 0;
    while start < tokens {
        let end = start.saturating_add(chunk).min(tokens);
        let steps = input
            .time_step
            .as_array()
            .try_index_device((.., start..end, ..), stream)?;
        let dt = crate::nn::softplus(steps.add(&bias, stream)?, stream)?;
        let dt = safemlx::ops::maximum(dt, Array::from_f32(input.time_step_floor), stream)?;
        let decay = dt.multiply(&transition, stream)?.exp(stream)?;
        let config = CustomKernelConfig::new()
            .with_template_arg_dtype("T", values.dtype())
            .with_template_arg_bool("HAS_INITIAL", state.is_some())
            .with_grid([32, width, banks])
            .with_thread_group([32, 1, 1])
            .with_output_arg([batch, heads, width, 128], Dtype::Float32)
            .with_output_arg([batch, end - start, heads, width], values.dtype());
        thread_local! { static KERNEL: std::cell::RefCell<Option<MetalKernel>> = const { std::cell::RefCell::new(None) }; }
        let mut result = KERNEL.with_borrow_mut(|slot| {
            if slot.is_none() {
                *slot = Some(MetalKernel::new(
                    "selective_prefill_128",
                    [
                        "x", "bvec", "cvec", "dt", "decay", "skip", "initial", "start",
                    ],
                    ["state", "output"],
                    include_str!("prefill.metal"),
                    "",
                    false,
                    false,
                )?);
            }
            slot.as_ref()
                .expect("initialized scan kernel")
                .apply_device(
                    [
                        values,
                        input.input_state.as_array(),
                        input.output_state.as_array(),
                        &dt,
                        &decay,
                        input.skip.as_array(),
                        state.as_ref().unwrap_or(values),
                        &Array::from_int(start),
                    ],
                    &config,
                    stream,
                )
        })?;
        let output = result.pop().expect("scan output");
        let next = result.pop().expect("scan state");
        if tokens > chunk {
            safemlx::transforms::eval([&next, &output])?;
        }
        state = Some(next);
        outputs.push(output);
        start = end;
    }
    let output = if outputs.len() == 1 {
        outputs.pop().expect("one chunk")
    } else {
        safemlx::ops::concatenate_axis(&outputs, 1, stream)?
    };
    Ok(Some(SelectiveStateSpaceScanOutput {
        state: MlxTensor::from_array(state.expect("nonempty scan")),
        output: MlxTensor::from_array(output),
    }))
}
