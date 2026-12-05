use safemlx::{
    error::Result,
    ops::{indexing::TryIndexOp, matmul},
    Array, Stream,
};

pub(super) fn selected_logits(
    hidden: &Array,
    weight: &Array,
    tokens: &Array,
    stream: &Stream,
) -> Result<Array> {
    let batch = tokens.dim(0);
    let sequence = tokens.dim(1);
    let count = tokens.dim(2);
    let width = weight.dim(1);

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(rows) = batch.checked_mul(sequence) {
        // Match the native GEMV reduction with four adjacent elements per lane.
        // Narrow inputs and large width-to-count ratios use different reduction trees.
        if rows > 0
            && width >= 128
            && width % 128 == 0
            && i64::from(width) < 16 * i64::from(count)
            && weight.dtype() == hidden.dtype()
            && matches!(
                weight.dtype(),
                safemlx::Dtype::Float32 | safemlx::Dtype::Float16 | safemlx::Dtype::Bfloat16
            )
            && matches!(
                tokens.dtype(),
                safemlx::Dtype::Int32 | safemlx::Dtype::Int64
            )
            && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
        {
            return project_metal(hidden, weight, tokens, rows, stream);
        }
    }

    let ids = tokens.reshape(&[-1], stream)?;
    let selected = weight
        .try_index_device(&ids, stream)?
        .reshape(&[batch, sequence, count, width], stream)?
        .swap_axes(-1, -2, stream)?;
    matmul(hidden.expand_dims(-2, stream)?, selected, stream)?.squeeze_axes(&[-2], stream)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn project_metal(
    hidden: &Array,
    weight: &Array,
    tokens: &Array,
    rows: i32,
    stream: &Stream,
) -> Result<Array> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("T", weight.dtype())
        .with_grid([32, tokens.dim(2), rows])
        .with_thread_group([32, 8, 1])
        .with_output_arg(tokens.shape(), weight.dtype());
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "selected_vocabulary_projection",
                ["hidden", "weight", "ids"],
                ["out"],
                include_str!("masked_projection.metal"),
                "",
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("kernel initialized")
            .apply_one_device([hidden, weight, tokens], &config, stream)
    })
}
