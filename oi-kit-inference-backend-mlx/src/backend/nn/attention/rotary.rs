use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

pub(super) fn apply(
    value: &Array,
    cosine: &Array,
    sine: &Array,
    dimensions: i32,
    traditional: bool,
    work_type: Dtype,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let Some(batch_heads) = value.dim(0).checked_mul(value.dim(1)) else {
        return Ok(None);
    };
    // Small rotations gain little from a specialized Metal dispatch.
    if value.size() < 32 * 1024
        || !matches!(
            value.dtype(),
            Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
        )
        || stream.get_device()?.get_type()? != DeviceType::Gpu
    {
        return Ok(None);
    }
    let width = value.dim(3);
    let config = CustomKernelConfig::new()
        .with_template_arg_int("DIMENSIONS", dimensions)
        .with_template_arg_bool("TRADITIONAL", traditional)
        .with_template_arg_bool("HALF_TABLE", cosine.dim(3) != dimensions)
        .with_template_arg_dtype("Work", work_type)
        .with_grid([width, value.dim(2), batch_heads])
        .with_thread_group([width.min(256), 1, 1])
        .with_output_arg(value.shape(), value.dtype());

    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "explicit_table_rotary",
                ["value", "cosine", "sine"],
                ["out"],
                include_str!("rotary.metal"),
                "",
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("explicit rotary kernel initialized")
            .apply_one_device([value, cosine, sine], &config, stream)
            .map(Some)
    })
}
