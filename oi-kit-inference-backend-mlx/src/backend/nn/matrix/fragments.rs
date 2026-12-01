//! BF16 operand preparation for ordered 8-by-8 Metal matrix products.
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, Dtype, Stream,
};
use std::cell::RefCell;

const MIN_ROWS: i32 = 64;

pub(super) fn eligible(rows: i32, width: i32, outputs: i32) -> bool {
    rows >= MIN_ROWS
        && outputs >= 128
        && outputs % 16 == 0
        && width >= 256
        && width % 32 == 0
        && (rows as u64 + outputs as u64) * paired_row_bytes(width) <= 64 * 1024 * 1024
}

fn paired_row_bytes(width: i32) -> u64 {
    (width as u64).div_ceil(256) * 512
}

pub(crate) fn weight_payload(array: &Array) -> Option<u64> {
    let [outputs, width] = *array.shape() else {
        return None;
    };
    (array.dtype() == Dtype::Bfloat16 && eligible(MIN_ROWS, width, outputs))
        .then(|| outputs as u64 * paired_row_bytes(width))
}

pub(crate) fn retained_weight(weight: &Array, stream: &Stream) -> Result<Option<Array>, Exception> {
    super::super::parameter_conversion::retained_with(
        weight,
        oi_kit_inference_core::residency::ParameterConversionKind::ProjectionLayout,
        || pack(weight, weight.dim(0), weight.dim(1), true, stream),
    )
}

pub(super) fn pack(
    input: &Array,
    rows: i32,
    width: i32,
    weights: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let blocks = 1 + (width - 1) / 256;
    let (columns, batches) = if weights {
        (blocks * 256, rows / 8)
    } else {
        (blocks * 32, rows)
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_bool("WEIGHTS", weights)
        .with_grid([columns, batches, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg([rows, blocks * 128], Dtype::Uint32);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_bf16_operand_pairs",
                ["input"],
                ["output"],
                include_str!("pack_pairs.metal"),
                concat!(
                    include_str!("fragment_layout.metal"),
                    include_str!("fragments.metal")
                ),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized pair packer")
            .apply_one_device([input], &config, stream)
    })
}

pub(super) fn dense(
    input: &Array,
    weight: &Array,
    rows: i32,
    width: i32,
    outputs: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("projection feature axis") = outputs;
    let input = pack(input, rows, width, false, stream)?;
    let weight = match retained_weight(weight, stream)? {
        Some(pairs) => pairs,
        None => pack(weight, outputs, width, true, stream)?,
    };
    // A 64-row by eight-column panel needs enough independent workgroups
    // to occupy the device. Four staged visits use one packed row each.
    let row_tiles = if i64::from(rows) * i64::from(outputs) >= 256 * 1024
        && 4 * paired_row_bytes(width) <= 24 * 1024
    {
        8
    } else {
        1
    };
    let column_tiles = if row_tiles == 1 { 2 } else { 1 };
    let row_groups = 1 + (rows - 1) / (8 * row_tiles);
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("ROW_TILES", row_tiles)
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_grid([32, outputs / 8, row_groups * row_tiles])
        .with_thread_group([32, column_tiles, row_tiles])
        .with_output_arg(shape, Dtype::Bfloat16);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_bf16_dense_fragments",
                ["input", "weight"],
                ["output"],
                include_str!("dense_fragments.metal"),
                concat!(
                    include_str!("fragment_layout.metal"),
                    include_str!("weight_panel.metal"),
                    include_str!("fragments.metal")
                ),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized matrix projection")
            .apply_one_device([&input, &weight], &config, stream)
    })
}
