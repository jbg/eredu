use std::cell::RefCell;

use safemlx::{
    error::Result,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};

/// Scans the token mask once and copies complete embedding rows at its true positions.
pub(super) fn rows(
    target: &Array,
    mask: &Array,
    source: &Array,
    stream: &Stream,
) -> Result<Option<Array>> {
    let [batch, tokens, width] = *target.shape() else {
        return Ok(None);
    };
    let [source_rows, source_width] = *source.shape() else {
        return Ok(None);
    };
    if mask.shape() != [batch, tokens]
        || mask.dtype() != Dtype::Bool
        || source_width != width
        || source_rows == 0
        || mask.size() > i32::MAX as usize
        || width < 32
        || target.size() < 32 * 1024
        || !matches!(
            target.dtype(),
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        )
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }

    let offsets = mask.cumsum(None, false, false, stream)?;
    let source = source.as_dtype(target.dtype(), stream)?;
    let config = CustomKernelConfig::new()
        .with_grid([width, tokens, batch])
        .with_thread_group([width.min(256), 1, 1])
        .with_output_arg(target.shape(), target.dtype());
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "masked_row_scatter",
                ["target", "mask", "offsets", "source"],
                ["out"],
                include_str!("masked_scatter.metal"),
                "",
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("kernel initialized")
            .apply_one_device([target, mask, &offsets, &source], &config, stream)
            .map(Some)
    })
}
