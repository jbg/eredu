//! MLX kernels and chunked execution for the selective state-space recurrence.
use crate::MlxTensor;
use oi_kit_inference_nn::{Error, SelectiveStateSpaceScanInput, SelectiveStateSpaceScanOutput};
use safemlx::Stream;

#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod prefill;

pub(super) fn run(
    input: &SelectiveStateSpaceScanInput<'_, MlxTensor>,
    dimensions: [i32; 4],
    stream: &Stream,
) -> Result<SelectiveStateSpaceScanOutput<MlxTensor>, Error> {
    if dimensions[1] == 1 {
        if let Some(output) = single_step(input, stream)? {
            return Ok(output);
        }
    } else {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(output) = prefill::run(input, dimensions, stream).map_err(Error::classified)? {
            return Ok(output);
        }
    }
    chunked(input, dimensions, stream)
}

fn single_step(
    input: &SelectiveStateSpaceScanInput<'_, MlxTensor>,
    stream: &Stream,
) -> Result<Option<SelectiveStateSpaceScanOutput<MlxTensor>>, Error> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use oi_kit_inference_nn::Tensor;
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            ops::{sum_axis, zeros},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        let eligible = input.time_step_floor.is_finite()
            && input.time_step_floor >= 0.0
            && [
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
            .all(|t| t.as_array().dtype() == Dtype::Float32);
        if eligible
            && stream
                .get_device()
                .and_then(|d| d.get_type())
                .map_err(Error::classified)?
                == DeviceType::Gpu
        {
            let b = input.values.dim(0);
            let h = input.values.dim(2);
            let d = input.values.dim(3);
            let n = input.input_state.dim(3);
            let state_shape = [b, h, d, n];
            let output_shape = [b, 1, h, d];
            let elements = [b, h, d, n]
                .into_iter()
                .try_fold(1_i32, |a, b| a.checked_mul(b))
                .ok_or_else(|| Error::backend("selective recurrence grid overflow"))?;
            let initial = match input.initial_state {
                Some(t) => t.as_array().clone(),
                None => zeros::<f32>(&state_shape, stream).map_err(Error::classified)?,
            };
            let floor = safemlx::Array::from_f32(input.time_step_floor);
            let columns = d
                .checked_mul(n)
                .and_then(|v| v.checked_add(255))
                .map(|v| (v / 256) * 256)
                .ok_or_else(|| Error::backend("selective recurrence tile overflow"))?;
            let groups = b
                .checked_mul(h)
                .ok_or_else(|| Error::backend("selective recurrence group overflow"))?;
            let config = CustomKernelConfig::new()
                .with_template_arg_int("HEADS", h)
                .with_template_arg_int("WIDTH", d)
                .with_template_arg_int("STATE_WIDTH", n)
                .with_template_arg_int("ELEMENTS", elements)
                .with_grid([columns, groups, 1])
                .with_thread_group([256, 1, 1])
                .with_output_arg(state_shape, Dtype::Float32)
                .with_output_arg(state_shape, Dtype::Float32)
                .with_output_arg(output_shape, Dtype::Float32);
            thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
            let mut outputs = KERNEL
                .with(|cell| {
                    if cell.borrow().is_none() {
                        *cell.borrow_mut() = Some(MetalKernel::new(
                            "selective_state_update_f32",
                            [
                                "values",
                                "input_vector",
                                "output_vector",
                                "time_step",
                                "bias",
                                "transition_log",
                                "skip",
                                "initial",
                                "floor",
                            ],
                            ["state", "weighted", "direct"],
                            include_str!("selective_scan.metal"),
                            "#pragma clang fp contract(off)\n",
                            true,
                            false,
                        )?);
                    }
                    cell.borrow()
                        .as_ref()
                        .expect("initialized selective kernel")
                        .apply_device(
                            [
                                input.values.as_array(),
                                input.input_state.as_array(),
                                input.output_state.as_array(),
                                input.time_step.as_array(),
                                input.time_step_bias.as_array(),
                                input.transition_log.as_array(),
                                input.skip.as_array(),
                                &initial,
                                &floor,
                            ],
                            &config,
                            stream,
                        )
                })
                .map_err(Error::classified)?;
            let direct = outputs.pop().expect("direct output");
            let weighted = outputs.pop().expect("weighted output");
            let state = outputs.pop().expect("state output");
            // Preserve MLX's projection reduction order, including cancellation.
            let output = sum_axis(&weighted, -1, false, stream)
                .and_then(|t| t.reshape(&output_shape, stream))
                .and_then(|t| t.add(&direct, stream))
                .map_err(Error::classified)?;
            return Ok(Some(SelectiveStateSpaceScanOutput {
                state: MlxTensor::from_array(state),
                output: MlxTensor::from_array(output),
            }));
        }
    }
    let _ = (input, stream);
    Ok(None)
}

fn chunked(
    input: &SelectiveStateSpaceScanInput<'_, MlxTensor>,
    [batch, sequence, heads, head_dimensions]: [i32; 4],
    context: &Stream,
) -> Result<SelectiveStateSpaceScanOutput<MlxTensor>, Error> {
    use super::shared::compute;
    use oi_kit_inference_nn::Tensor;
    use safemlx::{
        ops::{
            indexing::{NewAxis, TryIndexOp},
            maximum,
        },
        Array, Dtype,
    };

    let state_dimensions = input.input_state.dim(3);
    let mut state = match input.initial_state {
        Some(state) => compute(state.as_array().as_dtype(Dtype::Float32, context))?,
        None => compute(safemlx::ops::zeros::<f32>(
            &[batch, heads, head_dimensions, state_dimensions],
            context,
        ))?,
    };
    let values = compute(input.values.as_array().as_dtype(Dtype::Float32, context))?;
    let input_state = compute(
        input
            .input_state
            .as_array()
            .as_dtype(Dtype::Float32, context),
    )?;
    let output_state = compute(
        input
            .output_state
            .as_array()
            .as_dtype(Dtype::Float32, context),
    )?;
    let transition = compute(safemlx::ops::exp(
        compute(
            input
                .transition_log
                .as_array()
                .as_dtype(Dtype::Float32, context),
        )?,
        context,
    ))?;
    let transition = compute(transition.multiply(Array::from_f32(-1.0), context))?
        .reshape(&[1, heads, 1, 1], context)
        .map_err(Error::backend)?;
    let skip = compute(input.skip.as_array().as_dtype(Dtype::Float32, context))?
        .reshape(&[1, heads, 1], context)
        .map_err(Error::backend)?;
    let bias = compute(
        input
            .time_step_bias
            .as_array()
            .as_dtype(Dtype::Float32, context),
    )?
    .reshape(&[1, 1, heads], context)
    .map_err(Error::backend)?;
    let mut outputs = Vec::with_capacity(sequence as usize);
    let chunk = i32::try_from(input.chunk_size).unwrap_or(i32::MAX).max(1);
    let evaluate_chunks = sequence > chunk;
    let mut chunk_start = 0;
    while chunk_start < sequence {
        let chunk_end = (chunk_start + chunk).min(sequence);
        for token in chunk_start..chunk_end {
            let value = compute(values.try_index_device((.., token, .., ..), context))?;
            let b = compute(input_state.try_index_device((.., token, .., ..), context))?;
            let c = compute(output_state.try_index_device((.., token, .., ..), context))?;
            let dt = compute(
                input
                    .time_step
                    .as_array()
                    .try_index_device((.., token..token + 1, ..), context),
            )?;
            let dt = compute(dt.add(&bias, context))?;
            let dt = compute(crate::nn::softplus(dt, context))?;
            let floor = Array::from_f32(input.time_step_floor);
            let dt = compute(maximum(dt, floor, context))?;
            let dt = compute(dt.as_dtype(Dtype::Float32, context))?
                .reshape(&[batch, heads], context)
                .map_err(Error::backend)?;
            let dt_transition = compute(dt.reshape(&[batch, heads, 1, 1], context))?;
            let decay = compute(safemlx::ops::exp(
                compute(dt_transition.multiply(&transition, context))?,
                context,
            ))?;
            let dt_input = compute(dt.reshape(&[batch, heads, 1], context))?;
            let discretized_b = compute(dt_input.multiply(&b, context))?;
            let value_column = compute(value.try_index_device((.., .., .., NewAxis), context))?;
            let input_row =
                compute(discretized_b.try_index_device((.., .., NewAxis, ..), context))?;
            let update = compute(value_column.multiply(&input_row, context))?;
            state = compute(compute(state.multiply(&decay, context))?.add(&update, context))?;
            let output_row = compute(c.try_index_device((.., .., NewAxis, ..), context))?;
            let projected = compute(safemlx::ops::sum_axis(
                compute(state.multiply(&output_row, context))?,
                -1,
                false,
                context,
            ))?;
            let output =
                compute(projected.add(&compute(value.multiply(&skip, context))?, context))?;
            outputs.push(compute(
                output.try_index_device((.., NewAxis, .., ..), context),
            )?);
        }
        if evaluate_chunks {
            // Complete both the recurrent carry and emitted outputs before
            // building another chunk. Unevaluated outputs otherwise retain
            // every intermediate recurrent state across the whole prefill.
            compute(safemlx::transforms::eval(
                std::iter::once(&state).chain(outputs[chunk_start as usize..].iter()),
            ))?;
        }
        chunk_start = chunk_end;
    }
    let output = compute(safemlx::ops::concatenate_axis(&outputs, 1, context))?;
    let output = compute(output.as_dtype(input.values.as_array().dtype(), context))?;
    Ok(SelectiveStateSpaceScanOutput {
        state: MlxTensor::from_array(state),
        output: MlxTensor::from_array(output),
    })
}
