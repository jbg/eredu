//! Native realization of reproducible weighted-normalization arithmetic.
use safemlx::{error::Exception, Array, Dtype, Stream};

// A tile amortizes scheduling and shares one moments workspace across its rows.
// Keep short calls on the serial path and CUDA on its host-transfer path.
pub(super) fn cascaded_tile_rows(rows: u64, width: u64) -> Option<u64> {
    if cfg!(feature = "cuda") || width == 0 {
        return None;
    }
    let tile = 65_536u64.div_ceil(width);
    (rows >= (1u64 << 21).div_ceil(width) && rows / tile >= 4).then_some(tile)
}

/// Portable FP32 reductions using exact row order.
pub(crate) fn ordered_layer_norm(
    input: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    epsilon: f32,
    arithmetic: oi_kit_inference_nn::LayerNormalizationArithmetic,
    stream: &Stream,
) -> Result<Array, Exception> {
    use oi_kit_inference_nn::LayerNormalizationArithmetic;
    use safemlx::{DeviceType, Dtype};
    let blocked = arithmetic == LayerNormalizationArithmetic::BlockedFloat32;
    let width = input
        .shape()
        .last()
        .copied()
        .filter(|&n| n > 0)
        .ok_or_else(|| Exception::custom("layer normalization requires a positive final axis"))?;
    let floating = |value: &Array| {
        matches!(
            value.dtype(),
            Dtype::Float32 | Dtype::Float64 | Dtype::Bfloat16 | Dtype::Float16
        )
    };
    if (blocked && width % 32 != 0)
        || !floating(input)
        || [weight, bias]
            .into_iter()
            .flatten()
            .any(|value| !floating(value))
    {
        return Err(Exception::custom(
            "ordered layer normalization requires floating representations",
        ));
    }
    if !epsilon.is_finite()
        || epsilon <= 0.0
        || [weight, bias]
            .into_iter()
            .flatten()
            .any(|x| x.shape() != [width])
    {
        return Err(Exception::custom(
            "invalid ordered layer normalization parameters",
        ));
    }
    if input.size() == 0 {
        return safemlx::ops::zeros_dtype(input.shape(), input.dtype(), stream);
    }
    if stream.get_device()?.get_type()? != DeviceType::Cpu {
        let cpu = super::matrix::host_compute_stream(stream)?;
        let host = input.copy(&cpu)?;
        let weight = weight.map(|value| value.copy(&cpu)).transpose()?;
        let bias = bias.map(|value| value.copy(&cpu)).transpose()?;
        return ordered_layer_norm(
            &host,
            weight.as_ref(),
            bias.as_ref(),
            epsilon,
            arithmetic,
            &cpu,
        )?
        .copy(stream);
    }
    let wide = input
        .as_dtype(Dtype::Float32, stream)?
        .contiguous(false, stream)?
        .into_evaluated()?;
    let convert = |value: &Array| {
        value
            .as_dtype(Dtype::Float32, stream)?
            .contiguous(false, stream)?
            .into_evaluated()
    };
    let weight = weight.map(convert).transpose()?;
    let bias = bias.map(convert).transpose()?;
    let weight = weight.as_ref().map(|value| value.as_slice::<f32>());
    let bias = bias.as_ref().map(|value| value.as_slice::<f32>());
    let reduced = matches!(input.dtype(), Dtype::Bfloat16 | Dtype::Float16);
    let source = wide.as_slice::<f32>();
    if !blocked {
        let width = width as usize;
        if let Some(tile_rows) = cascaded_tile_rows((source.len() / width) as u64, width as u64) {
            use rayon::prelude::*;
            let tile = tile_rows as usize * width;
            let output = super::tensor::init_host_f32(input.shape(), |output| {
                source
                    .par_chunks(tile)
                    .zip(output.par_chunks_mut(tile))
                    .for_each(|(rows, out)| {
                        oi_kit_inference_nn::arithmetic::normalize_cascaded_f32_rows(
                            rows, out, width, weight, bias, epsilon, reduced,
                        )
                    });
                Ok(())
            })?;
            return output.as_dtype(input.dtype(), stream);
        }
    }
    let mut output = Vec::with_capacity(input.size());
    for row in source.chunks_exact(width as usize) {
        if blocked {
            let start = output.len();
            output.extend_from_slice(row);
            let values = &mut output[start..];
            oi_kit_inference_nn::arithmetic::normalize_blocked_f32(values, epsilon);
            for (column, value) in values.iter_mut().enumerate() {
                if let Some(weight) = weight {
                    *value *= weight[column];
                }
                if let Some(bias) = bias {
                    *value += bias[column];
                }
            }
            continue;
        }
        let start = output.len();
        output.extend_from_slice(row);
        oi_kit_inference_nn::arithmetic::normalize_cascaded_f32(
            &mut output[start..],
            weight,
            bias,
            epsilon,
            reduced,
        );
    }
    Array::from_slice(&output, input.shape()).as_dtype(input.dtype(), stream)
}

/// Channel-major RMS traversal without depending on the realized input strides.
pub(crate) fn channel_major_rms(
    input: &Array,
    grouped_channels: bool,
    weight: Option<&Array>,
    offset: Option<f32>,
    epsilon: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    if input.ndim() != 3 || input.shape().iter().any(|&n| n <= 0) {
        return Err(Exception::custom(
            "channel-major RMS requires [batch, time, channel]",
        ));
    }
    let time = input.dim(1) as usize;
    let width = input.dim(2) as usize;
    if time == 1 || width == 1 {
        return Ok(None);
    }
    let offset = offset.unwrap_or(0.0);
    if stream.get_device()?.get_type()? == DeviceType::Cpu {
        let wide = input
            .as_dtype(Dtype::Float32, stream)?
            .contiguous(false, stream)?;
        let scale = weight
            .map(|value| {
                value
                    .as_dtype(Dtype::Float32, stream)?
                    .contiguous(false, stream)
            })
            .transpose()?;
        let wide = wide.into_evaluated()?;
        let values = wide.as_slice::<f32>();
        let scale = scale.map(Array::into_evaluated).transpose()?;
        let scale = scale.as_ref().map(|value| value.as_slice::<f32>());
        let mut output = Vec::with_capacity(values.len());
        for (row, values) in values.chunks_exact(width).enumerate() {
            let variance = oi_kit_inference_nn::arithmetic::channel_major_rms_sum(
                values,
                time,
                row,
                grouped_channels,
            ) / width as f32;
            let inverse = 1.0 / (variance + epsilon).sqrt();
            for (column, value) in values.iter().enumerate() {
                let normalized = value * inverse;
                output.push(match scale {
                    Some(gain) => normalized * (gain[column] + offset),
                    None => normalized,
                });
            }
        }
        return Array::from_slice(&output, input.shape())
            .as_dtype(input.dtype(), stream)
            .map(Some);
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if stream.get_device()?.get_type()? == DeviceType::Gpu {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let rows = i32::try_from(input.size() / width)
            .map_err(|_| Exception::custom("RMS row count overflow"))?;
        let constants = Array::from_slice(&[epsilon, offset], &[2]);
        // Other representations use the same FP32 conversions as the host path.
        let operand = |value: &Array| match value.dtype() {
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16 => Ok(value.clone()),
            _ => value.as_dtype(Dtype::Float32, stream),
        };
        let values = operand(input)?;
        let gain = weight.map(operand).transpose()?;
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width as i32)
            .with_template_arg_bool("GROUPED", grouped_channels)
            .with_template_arg_bool("WEIGHTED", gain.is_some())
            .with_template_arg_dtype("Output", values.dtype())
            .with_grid([32, rows, 1])
            .with_thread_group([32, 1, 1])
            .with_output_arg(input.shape(), values.dtype());
        let output = KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "channel_major_rms",
                    ["input", "weight", "constants"],
                    ["output"],
                    include_str!("channel_major_rms.metal"),
                    include_str!("channel_major_sum.metal"),
                    false,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("RMS kernel initialized")
                .apply_one_device(
                    [&values, gain.as_ref().unwrap_or(&constants), &constants],
                    &config,
                    stream,
                )
        })?;
        return output.as_dtype(input.dtype(), stream).map(Some);
    }
    // A backend without the native kernel retains the same bounded activation
    // operation through ordinary device copies; no checkpoint parameter bank is
    // expanded or made resident by this fallback.
    let cpu = Stream::new_with_device(&safemlx::Device::new(DeviceType::Cpu, 0));
    let host_input = input.copy(&cpu)?;
    let host_weight = weight.map(|value| value.copy(&cpu)).transpose()?;
    channel_major_rms(
        &host_input,
        grouped_channels,
        host_weight.as_ref(),
        Some(offset),
        epsilon,
        &cpu,
    )?
    .map(|value| value.copy(stream))
    .transpose()
}

/// Weightless RMS with FP32 reduction and one final low-precision cast.
pub(crate) fn weightless_rms(
    input: &Array,
    epsilon: f32,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(output) = fused_bf16_rms(input, None, epsilon, 4, stream)? {
        return Ok(output);
    }
    let dtype = input.dtype();
    let wide = if matches!(dtype, safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16) {
        input.as_dtype(safemlx::Dtype::Float32, stream)?
    } else {
        input.clone()
    };
    let normalized = match f32_weightless_rms(&wide, epsilon, 4, stream)? {
        Some(output) => output,
        None => {
            let variance = wide.square(stream)?.mean_axis(-1, true, stream)?;
            let denominator = variance
                .add(Array::from_f32(epsilon), stream)?
                .rsqrt(stream)?;
            wide.multiply(denominator, stream)?
        }
    };
    normalized.as_dtype(dtype, stream)
}

/// Learned RMS normalization with an input-precision boundary before the gain.
/// Keep the same rounding order as the native low-precision operator, using
/// the shared float32 reduction to make half-way cases reproducible on Metal.
pub(crate) fn input_precision_rms(
    input: &Array,
    weight: &Array,
    epsilon: f32,
    stream: &Stream,
) -> Result<Array, Exception> {
    if input.dtype() == Dtype::Float32
        && weight.dtype() == Dtype::Float32
        && input.size() != 0
        && super::ordered_f32::supported(stream)?
    {
        return wide_square_rms(input, Some(weight), epsilon, stream);
    }
    if matches!(
        input.dtype(),
        safemlx::Dtype::Bfloat16 | safemlx::Dtype::Float16
    ) && input
        .shape()
        .last()
        .is_some_and(|width| weight.shape() == [*width])
    {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(output) = fused_bf16_rms(input, Some(weight), epsilon, 4, stream)? {
            return Ok(output);
        }
        return weightless_rms(input, epsilon, stream)?.multiply(weight, stream);
    }
    safemlx::fast::rms_norm(input, weight, epsilon, stream)
}

pub(crate) fn wide_square_rms(
    input: &Array,
    weight: Option<&Array>,
    epsilon: f32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::transforms::eval;
    let width = input.dim(-1);
    if width <= 0 || weight.is_some_and(|weight| weight.shape() != [width]) {
        return Err(Exception::custom("invalid ordered RMS width"));
    }
    let rows = input.size() / width as usize;
    if crate::backend::nn::native_quantization::uses_metal_device(stream.get_device()?.get_type()?)
    {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
            static MULTI_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        let rows = i32::try_from(rows).map_err(|_| Exception::custom("RMS row count overflows"))?;
        let epsilon = Array::from_slice(&[epsilon], &[1]);
        const SIMD_WIDTH: i32 = 32;
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_bool("WEIGHTED", weight.is_some())
            .with_output_arg(input.shape(), Dtype::Float32);
        let (slot, name, source, config) =
            if (2048..=4096).contains(&width) && (1..=4).contains(&rows) {
                // Small batches have little row-level parallelism. Wide rows share
                // work across groups with at most 16 KiB of staged squares.
                const SIMD_GROUPS: i32 = 8;
                let threads = SIMD_WIDTH * SIMD_GROUPS;
                (
                    &MULTI_KERNEL,
                    "wide_square_rms_multi",
                    include_str!("ordered_f32_rms_multi.metal"),
                    config
                        .with_template_arg_int("SIMD_GROUPS", SIMD_GROUPS)
                        .with_grid([threads, rows, 1])
                        .with_thread_group([threads, 1, 1]),
                )
            } else {
                // Batch rows independently once staging would use too much scratch
                // across the grid. Each staged row uses at most 32 KiB.
                const STAGED_MAX_WIDTH: i32 = 8192;
                const STAGED_MAX_ROWS: i32 = 512;
                let staged = width <= STAGED_MAX_WIDTH && rows <= STAGED_MAX_ROWS;
                let (grid, group) = if staged {
                    ([SIMD_WIDTH, rows, 1], [SIMD_WIDTH, 1, 1])
                } else {
                    ([rows, 1, 1], [64, 1, 1])
                };
                (
                    &KERNEL,
                    "wide_square_rms",
                    include_str!("ordered_f32_rms.metal"),
                    config
                        .with_template_arg_bool("STAGED", staged)
                        .with_grid(grid)
                        .with_thread_group(group),
                )
            };
        return slot.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    name,
                    ["input", "gain", "epsilon"],
                    ["out"],
                    source,
                    include_str!("ordered_f32_rms_guard.metal"),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("RMS kernel initialized")
                .apply_one_device(
                    [input, weight.unwrap_or(&epsilon), &epsilon],
                    &config,
                    stream,
                )
        });
    }
    let contiguous = input.contiguous(false, stream)?;
    eval(std::iter::once(&contiguous).chain(weight))?;
    let x = contiguous.evaluated()?;
    let gain = weight
        .map(|weight| {
            weight
                .evaluated()?
                .try_to_vec::<f32>()
                .map_err(|error| Exception::custom(error.to_string()))
        })
        .transpose()?;
    let x = x
        .try_as_slice::<f32>()
        .map_err(|error| Exception::custom(error.to_string()))?;
    let mut output = Vec::with_capacity(input.size());
    for row in x.chunks_exact(width as usize) {
        let sum: f64 = row.iter().map(|&x| f64::from(x * x)).sum();
        let mean = (sum / f64::from(width)) as f32;
        let inverse = (mean + epsilon).sqrt().recip();
        if let Some(gain) = &gain {
            output.extend(row.iter().zip(gain).map(|(&x, &w)| (x * inverse) * w));
        } else {
            output.extend(row.iter().map(|&x| x * inverse));
        }
    }
    Array::from_slice(&output, input.shape()).copy(stream)
}

/// Complete first-level chunks can run independently until the cascade carries
/// into its next level after sixteen chunks.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn rms_cascade_chunks(width: i32, lanes: i32) -> i32 {
    let chunk_width = 16 * 4 * lanes;
    let chunks = width / chunk_width;
    if width % chunk_width == 0 && (2..16).contains(&chunks) {
        chunks
    } else {
        1
    }
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn fused_bf16_rms(
    input: &Array,
    gain: Option<&Array>,
    epsilon: f32,
    lanes: i32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{
        fast::{CustomKernelConfig, MetalKernel},
        DeviceType, Dtype,
    };
    use std::cell::RefCell;

    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let Some(&width) = input.shape().last() else {
        return Ok(None);
    };
    if input.dtype() != Dtype::Bfloat16
        || gain.is_some_and(|gain| gain.dtype() != Dtype::Bfloat16 || gain.shape() != [width])
        || input.size() == 0
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let rows = i32::try_from(input.size() / width as usize)
        .map_err(|_| Exception::custom("normalization row count overflow"))?;
    let chunks = if rows <= 4 || (lanes == 8 && width == 2048) {
        rms_cascade_chunks(width, lanes)
    } else {
        1
    };
    let epsilon = Array::from_slice(&[epsilon], &[1]);
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("LANES", lanes)
        .with_template_arg_int("WEIGHTED", i32::from(gain.is_some()))
        .with_template_arg_int("CHUNKS", chunks)
        .with_grid([32, rows, chunks])
        .with_thread_group([32, 1, chunks])
        .with_output_arg(input.shape(), Dtype::Bfloat16);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "fused_bf16_rms",
                ["input", "gain", "epsilon"],
                ["output"],
                include_str!("rms_bf16.metal"),
                concat!(
                    include_str!("rms_cascade.metal"),
                    r#"
                    struct SquaredBfloat {
                        const device bfloat16_t* values;
                        float operator[](size_t index) const thread {
                            float value = float(values[index]);
                            return value * value;
                        }
                    };
                    "#
                ),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("fused RMS kernel initialized")
            .apply_one_device([input, gain.unwrap_or(input), &epsilon], &config, stream)
            .map(Some)
    })
}

fn f32_weightless_rms(
    input: &Array,
    epsilon: f32,
    lanes: i32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    f32_cascade_rms(input, None, epsilon, lanes, Dtype::Float32, stream)
}

/// Cascaded FP32 RMS with the optional gain applied before output rounding.
pub(crate) fn f32_cascade_rms(
    input: &Array,
    gain: Option<&Array>,
    epsilon: f32,
    lanes: i32,
    output: Dtype,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let floating = |dtype| matches!(dtype, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16);
        if input.size() == 0
            || !floating(input.dtype())
            || !floating(output)
            || gain.is_some_and(|gain| gain.shape() != [input.dim(-1)] || !floating(gain.dtype()))
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let width = input.dim(-1);
        let rows = i32::try_from(input.size() / width as usize)
            .map_err(|_| Exception::custom("normalization row count overflow"))?;
        let chunks = if rows <= 4 && lanes == 4 {
            rms_cascade_chunks(width, lanes)
        } else {
            1
        };
        let grid = if lanes == 4 {
            [32, rows, chunks]
        } else {
            [rows, 1, 1]
        };
        let epsilon = Array::from_slice(&[epsilon], &[1]);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("LANES", lanes)
            .with_template_arg_int("ROWS", rows)
            .with_template_arg_int("CHUNKS", chunks)
            .with_template_arg_dtype("Output", output)
            .with_template_arg_bool("WEIGHTED", gain.is_some())
            .with_grid(grid)
            .with_thread_group([32, 1, chunks])
            .with_output_arg(input.shape(), output);
        KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_cascade_rms",
                    ["input", "gain", "epsilon"],
                    ["output"],
                    include_str!("rms_f32_cascade.metal"),
                    concat!(
                        include_str!("rms_cascade.metal"),
                        r#"
                        template <typename Pointer> struct SquaredRmsRows {
                            Pointer values;
                            float operator[](size_t index) const thread {
                                float value = float(values[index]);
                                return value * value;
                            }
                        };
                        template <typename Pointer>
                        inline SquaredRmsRows<Pointer> squared_rms_rows(Pointer values) {
                            return {values};
                        }
                        "#,
                    ),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("normalization kernel initialized")
                .apply_one_device([input, gain.unwrap_or(input), &epsilon], &config, stream)
                .map(Some)
        })
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, gain, epsilon, lanes, output, stream);
        Ok(None)
    }
}

/// Fuses ordered reduction, normalization and optional learned gain.
/// Independent cascade chains and gain application run in parallel per row.
/// Group and offset semantics come from the neutral normalization specification.
pub(crate) fn f32_grouped_rms(
    input: &Array,
    weight: Option<&Array>,
    groups: i32,
    epsilon: f32,
    offset: Option<f32>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if input.dtype() != Dtype::Float32
            || input.size() == 0
            || input.shape().is_empty()
            || groups <= 0
            || input.dim(-1) % groups != 0
            || weight.is_some_and(|weight| {
                weight.dtype() != Dtype::Float32 || weight.shape() != [input.dim(-1)]
            })
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let width = input.dim(-1) / groups;
        let rows = i32::try_from(input.size() / width as usize)
            .map_err(|_| Exception::custom("normalization row count overflow"))?;
        let squared = input.square(stream)?;
        let extent = rows
            .checked_mul(32)
            .ok_or_else(|| Exception::custom("normalization grid extent overflow"))?;
        let scalars = Array::from_slice(&[epsilon, offset.unwrap_or(0.0)], &[2]);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("GROUPS", groups)
            .with_template_arg_bool("WEIGHTED", weight.is_some())
            .with_template_arg_bool("OFFSET", offset.is_some())
            .with_grid([extent, 1, 1])
            .with_thread_group([32, 1, 1])
            .with_output_arg(input.shape(), Dtype::Float32);
        let mut output = KERNEL.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "f32_grouped_rms",
                    ["input", "squared", "weight", "scalars"],
                    ["output"],
                    r#"
                    #pragma clang fp contract(off)
                    uint row = threadgroup_position_in_grid.x;
                    uint lane = thread_position_in_threadgroup.x;
                    size_t base = size_t(row) * WIDTH;
                    float sum = parallel_cascade_sum_f32(squared + base, WIDTH, lane);
                    float variance = sum / float(WIDTH);
                    float inverse = 1.0f / metal::precise::sqrt(variance + scalars[0]);
                    size_t gain_base = size_t(row % GROUPS) * WIDTH;
                    for (uint i=lane; i<WIDTH; i+=32) {
                        // Keep the F32 product boundary before applying gain.
                        float normalized = input[base+i] * inverse;
                        if (WEIGHTED) {
                            float gain = OFFSET
                                ? weight[gain_base+i] + scalars[1]
                                : weight[gain_base+i];
                            output[base+i] = normalized * gain;
                        } else {
                            output[base+i] = normalized;
                        }
                    }
                    "#,
                    include_str!("rms_cascade.metal"),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("normalization kernel initialized")
                .apply_device(
                    [input, &squared, weight.unwrap_or(input), &scalars],
                    &config,
                    stream,
                )
        })?;
        Ok(output.pop())
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, weight, groups, epsilon, offset, stream);
        Ok(None)
    }
}

pub(crate) fn f32_sum_last(input: &Array, stream: &Stream) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType, Dtype,
        };
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        if input.dtype() != Dtype::Float32
            || input.size() == 0
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let width = input.dim(-1);
        let rows = i32::try_from(input.size() / width as usize)
            .map_err(|_| Exception::custom("row sum count overflow"))?;
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("row sum rank") = 1;
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("ROWS", rows)
            .with_grid([rows, 1, 1])
            .with_thread_group([32, 1, 1])
            .with_output_arg(shape.as_slice(), Dtype::Float32);
        let mut output=KERNEL.with(|cell| -> Result<Vec<Array>,Exception> {
            if cell.borrow().is_none() { *cell.borrow_mut()=Some(MetalKernel::new("f32_sum_last",["input"],["output"],
                "uint row=thread_position_in_grid.x; if(row>=ROWS) return; output[row]=cascade_sum_f32(input+size_t(row)*WIDTH,WIDTH);",
                include_str!("rms_cascade.metal"),true,false)?); }
            cell.borrow().as_ref().expect("row sum kernel initialized").apply_device([input],&config,stream)
        })?;
        Ok(output.pop())
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, stream);
        Ok(None)
    }
}

// Four vector lanes and four independent accumulation chains, with the same
// four-level carry and scalar-tail merge as rms_cascade.metal.
/// Explicit contiguous FP32 reduction; native backend normalization remains a
/// separate policy. Metal shares the existing grouped cascade with one group.
pub(crate) fn cascaded_rms(
    input: &Array,
    weight: Option<&Array>,
    offset: Option<f32>,
    epsilon: f32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::{DeviceType, Dtype};
    let width = input
        .shape()
        .last()
        .copied()
        .filter(|&n| n > 0)
        .ok_or_else(|| Exception::custom("cascaded RMS requires a positive feature width"))?;
    if weight.is_some_and(|value| value.shape() != [width]) {
        return Err(Exception::custom("cascaded RMS gain geometry differs"));
    }
    if stream.get_device()?.get_type()? != DeviceType::Cpu {
        if let Some(value) = f32_grouped_rms(input, weight, 1, epsilon, offset, stream)? {
            return Ok(value);
        }
        let cpu = super::matrix::host_compute_stream(stream)?;
        let host = input.copy(&cpu)?;
        let weight = weight.map(|value| value.copy(&cpu)).transpose()?;
        return cascaded_rms(&host, weight.as_ref(), offset, epsilon, &cpu)?.copy(stream);
    }
    let wide = input
        .as_dtype(Dtype::Float32, stream)?
        .contiguous(false, stream)?
        .into_evaluated()?;
    let weight = weight
        .map(|value| {
            value
                .as_dtype(Dtype::Float32, stream)?
                .contiguous(false, stream)?
                .into_evaluated()
        })
        .transpose()?;
    let weight = weight.as_ref().map(|value| value.as_slice::<f32>());
    let mut output = Vec::with_capacity(input.size());
    for row in wide.as_slice::<f32>().chunks_exact(width as usize) {
        let variance =
            oi_kit_inference_nn::arithmetic::cascaded_sum_squares::<4>(row) / width as f32;
        let inverse = 1.0_f32 / (variance + epsilon).sqrt();
        for (column, &value) in row.iter().enumerate() {
            let normalized = value * inverse;
            output.push(match weight {
                Some(scale) => normalized * (scale[column] + offset.unwrap_or(0.0)),
                None => normalized,
            });
        }
    }
    Array::from_slice(&output, input.shape()).as_dtype(input.dtype(), stream)
}

pub(crate) fn eight_lane_rms(
    input: &Array,
    weight: Option<&Array>,
    epsilon: f32,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(output) = fused_bf16_rms(input, weight, epsilon, 8, stream)? {
        return Ok(output);
    }

    let wide = input.as_dtype(Dtype::Float32, stream)?;
    let normalized = if let Some(output) = f32_weightless_rms(&wide, epsilon, 8, stream)? {
        output
    } else {
        // MLX retains a worker per evaluated CPU stream for the life of the process.
        let cpu = super::matrix::host_compute_stream(stream)?;
        let values = wide.copy(&cpu)?.contiguous(false, &cpu)?.into_evaluated()?;
        let width = input.dim(-1) as usize;
        let mut output = Vec::with_capacity(input.size());
        for row in values.as_slice::<f32>().chunks_exact(width) {
            let variance =
                oi_kit_inference_nn::arithmetic::cascaded_sum_squares::<8>(row) / width as f32;
            let inverse = 1.0_f32 / (variance + epsilon).sqrt();
            output.extend(row.iter().map(|value| value * inverse));
        }
        Array::from_slice(&output, input.shape())
    };
    let normalized = normalized.as_dtype(input.dtype(), stream)?;
    match weight {
        Some(gain) => normalized.multiply(gain, stream),
        None => Ok(normalized),
    }
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn tanh_gated_rms(
    input: &Array,
    message: &Array,
    gates: &Array,
    gain: &Array,
    epsilon: f32,
    profile: oi_kit_inference_nn::arithmetic::GatedRmsArithmetic,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use oi_kit_inference_nn::arithmetic::GatedRmsArithmetic;
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    let output = match profile {
        GatedRmsArithmetic::PairedBf16 => Dtype::Bfloat16,
        GatedRmsArithmetic::OrderedF32 => Dtype::Float32,
    };
    let [banks, 1, 1, width] = *input.shape() else {
        return Ok(None);
    };
    if banks <= 0
        || width <= 0
        || width > 3072
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || !matches!(
            gain.dtype(),
            Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16
        )
        || input.shape() != message.shape()
        || gates.shape() != [banks.saturating_mul(2), 1, 1, width]
        || gain.shape() != [banks, width]
        || [input, message, gates]
            .iter()
            .any(|v| v.dtype() != Dtype::Float32)
        || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
    {
        return Ok(None);
    }
    let paired = output == Dtype::Bfloat16;
    let chunks = if paired {
        rms_cascade_chunks(width, 4)
    } else {
        1
    };
    let threads = if chunks > 1 { chunks * 32 } else { 128 };
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", output)
        .with_template_arg_int("BANKS", banks)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_bool("PAIRED", paired)
        .with_template_arg_int("CHUNKS", chunks)
        .with_template_arg_int("THREADS", threads)
        .with_grid([threads, banks, 1])
        .with_thread_group([threads, 1, 1])
        .with_output_arg(input.shape(), output);
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let epsilon = Array::from_slice(&[epsilon], &[1]);
    KERNEL.with_borrow_mut(|slot| {
        if slot.is_none() {
            let header = [
                super::arithmetic::metal_arithmetic_header(),
                super::arithmetic::ordered_sigmoid_header(),
                include_str!("ordered_f32_tanh.metal"),
                include_str!("paired_f32_tanh.metal"),
                include_str!("ordered_f32_rms_guard.metal"),
                include_str!("rms_cascade.metal"),
            ]
            .concat();
            *slot = Some(MetalKernel::new(
                "tanh_gated_rms",
                ["input", "message", "gates", "gain", "epsilon"],
                ["out"],
                include_str!("tanh_gated_rms.metal"),
                header,
                true,
                false,
            )?);
        }
        slot.as_ref()
            .unwrap()
            .apply_one_device([input, message, gates, gain, &epsilon], &config, stream)
            .map(Some)
    })
}
