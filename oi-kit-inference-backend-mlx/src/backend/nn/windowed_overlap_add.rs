//! Windowed FP32 frame accumulation without padded phase tensors.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

pub(crate) fn apply(
    frames: &Array,
    window: &Array,
    hop: i32,
    constrain: bool,
    stream: &Stream,
) -> Result<Option<(Array, Array)>, Exception> {
    let [batch, taps, count] = *frames.shape() else {
        return Ok(None);
    };
    if batch <= 0
        || count <= 1
        || !(1..=taps).contains(&hop)
        || window.shape() != [1, taps, 1]
        || frames.dtype() != Dtype::Float32
        || window.dtype() != Dtype::Float32
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let samples = (count - 1)
        .checked_mul(hop)
        .and_then(|n| n.checked_add(taps))
        .ok_or_else(|| Exception::custom("windowed overlap-add extent exceeds i32"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_bool("CONSTRAIN", constrain)
        .with_template_arg_int("HOP", hop)
        .with_template_arg_int("TAPS", taps)
        .with_grid([samples, batch, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg([batch, samples, 1], Dtype::Float32)
        .with_output_arg([1, samples, 1], Dtype::Float32);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                "windowed_overlap_add",
                ["frames", "window"],
                ["audio", "envelope"],
                include_str!("windowed_overlap_add.metal"),
                "",
                false,
                false,
            )?);
        }
        let outputs = slot
            .as_ref()
            .expect("overlap-add kernel initialized")
            .apply_device([frames, window], &config, stream)?;
        let [audio, envelope] = outputs
            .try_into()
            .map_err(|_| Exception::custom("overlap-add requires two outputs"))?;
        Ok(Some((audio, envelope)))
    })
}
