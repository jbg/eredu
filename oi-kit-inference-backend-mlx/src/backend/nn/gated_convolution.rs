use safemlx::{error::Exception, Array, Stream};

#[cfg(all(feature = "metal", not(feature = "cuda")))]
use safemlx::{
    fast::{CustomKernelConfig, MetalKernel},
    DeviceType, Dtype,
};

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn depthwise_f32_sum(
    input: &Array,
    weight: &Array,
    tokens: i32,
    dilation: i32,
    reduction: oi_kit_inference_nn::arithmetic::DepthwiseTapReduction,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use std::cell::RefCell;
    let ([batch, time, channels], [outputs, taps, 1]) = (input.shape(), weight.shape()) else {
        return Ok(None);
    };
    if channels != outputs
        || *channels <= 0
        || *batch <= 0
        || tokens <= 0
        || dilation <= 0
        || !(1..=16).contains(taps)
        || i64::from(tokens) + i64::from(taps - 1) * i64::from(dilation) != i64::from(*time)
        || input.dtype() != Dtype::Float32
        || weight.dtype() != Dtype::Float32
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let config = CustomKernelConfig::new()
        .with_template_arg_bool(
            "FOUR_LANE",
            reduction == oi_kit_inference_nn::arithmetic::DepthwiseTapReduction::FourLane,
        )
        .with_template_arg_int("TAPS", *taps)
        .with_template_arg_int("DILATION", dilation)
        .with_grid([*channels, tokens, *batch])
        .with_thread_group([128, 1, 1])
        .with_output_arg([*batch, tokens, *channels], Dtype::Float32);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "depthwise_f32_sum",
                ["input", "weight"],
                ["output"],
                r#"
            uint channel = thread_position_in_grid.x, row = thread_position_in_grid.y, batch = thread_position_in_grid.z;
            size_t base = batch * input_strides[0] + row * input_strides[1] + channel * input_strides[2];
            float sums[4] = {};
            #pragma unroll
            for (uint tap = 0; tap < TAPS; ++tap) {
                uint lane = FOUR_LANE && tap < TAPS/4*4 ? tap % 4 : 0;
                sums[lane] += input[base + tap*DILATION*input_strides[1]] * weight[channel*weight_strides[0] + tap*weight_strides[1]];
            }
            output[(size_t(batch) * threads_per_grid.y + row) * threads_per_grid.x + channel] =
                FOUR_LANE ? ((sums[0]+sums[1])+sums[2])+sums[3] : sums[0];
            "#,
                "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n",
                false,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("depthwise sum kernel initialized")
            .apply_one_device([input, weight], &config, stream)
            .map(Some)
    })
}

pub(crate) fn causal_depthwise_step(
    projected: &Array,
    history: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<(Array, Array)>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }

        let [batch, 1, width] = *projected.shape() else {
            return Ok(None);
        };
        let [channels, 1, taps] = *weight.shape() else {
            return Ok(None);
        };
        let dtype = projected.dtype();
        if batch <= 0
            || channels <= 0
            || channels.checked_mul(3) != Some(width)
            || taps <= 1
            || history.shape() != [batch, taps - 1, channels]
            || !matches!(dtype, Dtype::Float32 | Dtype::Bfloat16)
            || history.dtype() != dtype
            || weight.dtype() != dtype
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }

        let config = CustomKernelConfig::new()
            .with_template_arg_dtype("T", dtype)
            .with_template_arg_int("CHANNELS", channels)
            .with_template_arg_int("TAPS", taps)
            .with_grid([channels, batch, 1])
            .with_thread_group([128, 1, 1])
            .with_output_arg([batch, 1, channels], dtype)
            .with_output_arg(history.shape(), dtype);
        KERNEL.with(|cell| {
            let mut kernel = cell.borrow_mut();
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "gated_causal_depthwise_step",
                    ["projected", "history", "weights"],
                    ["output", "next_history"],
                    include_str!("gated_causal_depthwise_step.metal"),
                    "",
                    true,
                    false,
                )?);
            }
            let outputs = kernel
                .as_ref()
                .expect("gated convolution kernel initialized")
                .apply_device([projected, history, weight], &config, stream)?;
            let [output, next_history] = outputs
                .try_into()
                .map_err(|_| Exception::custom("gated convolution requires two outputs"))?;
            Ok(Some((output, next_history)))
        })
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (projected, history, weight, stream);
        Ok(None)
    }
}

pub(crate) fn causal_depthwise_block(
    projected: &Array,
    history: Option<&Array>,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<(Array, Array)>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }

        let [batch, rows, width] = *projected.shape() else {
            return Ok(None);
        };
        let [channels, 1, taps] = *weight.shape() else {
            return Ok(None);
        };
        if batch <= 0
            || rows <= 1
            || channels <= 0
            || taps <= 1
            || channels.checked_mul(3) != Some(width)
            || rows.checked_add(taps - 1).is_none()
            || projected.dtype() != Dtype::Bfloat16
            || weight.dtype() != Dtype::Bfloat16
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let history_shape = [batch, taps - 1, channels];
        if history
            .is_some_and(|value| value.shape() != history_shape || value.dtype() != Dtype::Bfloat16)
        {
            return Ok(None);
        }

        let config = CustomKernelConfig::new()
            .with_template_arg_int("CHANNELS", channels)
            .with_template_arg_int("ROWS", rows)
            .with_template_arg_int("TAPS", taps)
            .with_template_arg_bool("HAS_HISTORY", history.is_some())
            .with_grid([channels, rows, batch])
            .with_thread_group([128, 1, 1])
            .with_output_arg([batch, rows, channels], Dtype::Bfloat16)
            .with_output_arg(history_shape, Dtype::Bfloat16);
        KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "bf16_gated_causal_depthwise_block",
                    ["projected", "history", "weights"],
                    ["output", "next_history"],
                    include_str!("bf16_gated_causal_depthwise_block.metal"),
                    "",
                    true,
                    false,
                )?);
            }
            let outputs = cell
                .borrow()
                .as_ref()
                .expect("gated convolution block kernel initialized")
                .apply_device(
                    [projected, history.unwrap_or(projected), weight],
                    &config,
                    stream,
                )?;
            let [output, next_history] = outputs
                .try_into()
                .map_err(|_| Exception::custom("gated convolution block requires two outputs"))?;
            Ok(Some((output, next_history)))
        })
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (projected, history, weight, stream);
        Ok(None)
    }
}

/// Binds a validated input block directly to its immutable history and weights.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn residual_depthwise_block(
    input: &Array,
    history: Option<&Array>,
    weights: &Array,
    modulation: Option<(&Array, oi_kit_inference_nn::arithmetic::TapModulation)>,
    scale: oi_kit_inference_nn::arithmetic::ResidualScale,
    stream: &Stream,
) -> Result<Option<(Array, Array)>, Exception> {
    use oi_kit_inference_nn::arithmetic::{ResidualScale, TapModulation};
    use std::cell::RefCell;

    let ([batch, rows, channels], [outputs, taps]) = (input.shape(), weights.shape()) else {
        return Ok(None);
    };
    let (batch, rows, channels, taps) = (*batch, *rows, *channels, *taps);
    let supported =
        |a: &Array| matches!(a.dtype(), Dtype::Bfloat16 | Dtype::Float32 | Dtype::Float16);
    if batch <= 0 || rows <= 0 || channels <= 0 || channels != *outputs || !(2..=16).contains(&taps)
        || history.is_some_and(|h| h.shape() != [batch, taps - 1, channels] || h.dtype() != Dtype::Float32)
        || !supported(input) || !supported(weights)
        || modulation.is_some_and(|(offsets, _)| {
            !supported(offsets)
                || !matches!(offsets.shape(), [b, r, groups, k] if *b == batch && *r == rows && *groups > 0 && channels % *groups == 0 && *k == taps)
        })
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let (divide, factor) = match scale {
        ResidualScale::Multiply(factor) => (false, factor),
        ResidualScale::Divide(denominator) => (true, denominator),
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", input.dtype())
        .with_template_arg_int("TAPS", taps)
        .with_template_arg_bool("HAS_HISTORY", history.is_some())
        .with_template_arg_bool("MODULATED", modulation.is_some())
        .with_template_arg_bool(
            "ADD_PRODUCTS",
            modulation.is_some_and(|(_, mode)| mode == TapModulation::AddProducts),
        )
        .with_template_arg_bool("DIVIDE", divide)
        .with_grid([channels, rows, batch])
        .with_thread_group([128, 1, 1])
        .with_output_arg(input.shape(), input.dtype())
        .with_output_arg([batch, taps - 1, channels], Dtype::Float32);
    let scale = Array::from_slice(&[factor], &[1]);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                "residual_depthwise_block",
                ["input", "history", "weights", "offsets", "scale"],
                ["output", "next_history"],
                include_str!("residual_depthwise_block.metal"),
                "",
                false,
                false,
            )?);
        }
        let outputs = slot
            .as_ref()
            .expect("residual depthwise kernel initialized")
            .apply_device(
                [
                    input,
                    history.unwrap_or(input),
                    weights,
                    modulation.map_or(input, |(offsets, _)| offsets),
                    &scale,
                ],
                &config,
                stream,
            )?;
        let [output, history] = outputs
            .try_into()
            .map_err(|_| Exception::custom("residual convolution requires two outputs"))?;
        Ok(Some((output, history)))
    })
}
