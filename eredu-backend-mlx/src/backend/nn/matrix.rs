//! Matrix projections and their FP32 reduction policies.
use eredu_nn::arithmetic::{bf16_row_block_ends, Bf16DotGeometry};
#[cfg(all(feature = "metal", not(feature = "cuda")))]
use safemlx::Dtype;
use safemlx::{error::Exception, Array, Stream};

#[cfg(target_vendor = "apple")]
pub(crate) fn host_compute_stream(context: &Stream) -> Result<Stream, Exception> {
    if context.get_device()?.get_type()? == safemlx::DeviceType::Cpu {
        return Ok(context.clone());
    }
    thread_local! {
        static HOST: Result<Stream, Exception> =
            Stream::try_new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    }
    HOST.with(|stream| {
        stream
            .as_ref()
            .cloned()
            .map_err(|error| Exception::custom(error.to_string()))
    })
}

#[cfg(target_vendor = "apple")]
pub(crate) fn host_f32_projection(
    input: &Array,
    weight: &Array,
    independent_rows: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    let width = input.dim(-1) as usize;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("projection feature axis") = weight.dim(0);
    let input = input.contiguous(false, stream)?.into_evaluated()?;
    let weight = weight.contiguous(false, stream)?.into_evaluated()?;
    let values = safemlx::ops::aligned_f32_projection(
        input.as_slice::<f32>(),
        weight.as_slice::<f32>(),
        width,
        independent_rows,
    )?;
    Ok(Array::from_slice(&values, &shape))
}

/// Geometry-selected dot order retained across query tiles. Small products use
/// sequential accumulation; larger score products use the fixed row reduction.
/// Ordinary value GEMM remains independently selected. Batch/head axes do not
/// contribute to the small-product cutoff.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchedDotReduction {
    Native,
    Row32,
    Sequential,
}

impl BatchedDotReduction {
    pub(crate) fn for_scores(geometry: Bf16DotGeometry) -> Self {
        if geometry.uses_sequential() {
            Self::Sequential
        } else {
            Self::Row32
        }
    }

    pub(crate) fn for_native_values(geometry: Bf16DotGeometry) -> Self {
        if geometry.uses_sequential() {
            Self::Sequential
        } else {
            Self::Native
        }
    }
}

fn row_dot(width: usize, product: impl Fn(usize) -> f32) -> f32 {
    let [block_end, tail_end] = bf16_row_block_ends(width);
    let mut k = 0;
    let mut lanes = [0.0_f32; 32];
    while k < block_end {
        for lane in 0..32 {
            lanes[lane] += product(k + lane);
        }
        k += 32;
    }
    for width in [16, 8, 4] {
        for lane in 0..width {
            lanes[lane] += lanes[lane + width];
        }
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    let mut tail = [0.0_f32; 4];
    while k < tail_end {
        for lane in 0..4 {
            tail[lane] += product(k + lane);
            tail[lane] += product(k + lane + 4);
        }
        k += 8;
    }
    sum += (tail[0] + tail[1]) + (tail[2] + tail[3]);
    while k < width {
        sum += product(k);
        k += 1;
    }
    sum
}

/// Reference-ordered CPU BF16 dots with one final cast. Native GEMM can change
/// a BF16 tie when physical strides change. Shared KV heads stay unreplicated;
/// bounded BF16 layouts are borrowed and products convert in registers.
pub(crate) fn ordered_bf16_batched_product(
    lhs: &Array,
    rhs: &Array,
    reduction: BatchedDotReduction,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    if !matches!(
        reduction,
        BatchedDotReduction::Sequential | BatchedDotReduction::Row32
    ) || lhs.dtype() != Dtype::Bfloat16
        || rhs.dtype() != Dtype::Bfloat16
        || stream.get_device()?.get_type()? != DeviceType::Cpu
    {
        return Ok(None);
    }
    if lhs.ndim() != 4
        || rhs.ndim() != 4
        || lhs.dim(0) != rhs.dim(0)
        || rhs.dim(1) <= 0
        || lhs.dim(1) % rhs.dim(1) != 0
        || lhs.dim(3) != rhs.dim(2)
    {
        return Err(Exception::custom("invalid ordered batched BF16 geometry"));
    }
    let (batch, heads, rows, width) = (
        lhs.dim(0) as usize,
        lhs.dim(1) as usize,
        lhs.dim(2) as usize,
        lhs.dim(3) as usize,
    );
    let (physical_heads, columns) = (rhs.dim(1) as usize, rhs.dim(3) as usize);
    let left = lhs.contiguous(false, stream)?;
    let right = rhs.contiguous(false, stream)?;
    let left = left.evaluated()?;
    let right = right.evaluated()?;
    let left = left.as_slice::<half::bf16>();
    let right = right.as_slice::<half::bf16>();
    let count = batch
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(rows))
        .and_then(|n| n.checked_mul(columns))
        .ok_or_else(|| Exception::custom("ordered product size overflow"))?;
    let mut output = vec![half::bf16::ZERO; count];
    for b in 0..batch {
        for h in 0..heads {
            for row in 0..rows {
                for column in 0..columns {
                    let l = ((b * heads + h) * rows + row) * width;
                    let r = (b * physical_heads + h / (heads / physical_heads)) * width * columns
                        + column;
                    let product = |k: usize| left[l + k].to_f32() * right[r + k * columns].to_f32();
                    let sum = if reduction == BatchedDotReduction::Row32 {
                        row_dot(width, product)
                    } else {
                        let mut sum = 0.0_f32;
                        for k in 0..width {
                            sum += product(k);
                        }
                        sum
                    };
                    output[((b * heads + h) * rows + row) * columns + column] =
                        half::bf16::from_f32(sum);
                }
            }
        }
    }
    Ok(Some(Array::from_slice(
        &output,
        &[lhs.dim(0), lhs.dim(1), lhs.dim(2), rhs.dim(3)],
    )))
}

/// Supplies the native row-dot mechanism when its dtype and device apply.
/// Weights remain row-major, including the leading bank axis for selected rows.
pub(crate) fn bf16_row_projection(
    input: &Array,
    weight: &Array,
    groups: Option<&Array>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    bf16_projection(
        input,
        weight,
        groups.map(ProjectionGroups::Unchecked),
        false,
        BatchedDotReduction::Native,
        None,
        stream,
        groups.is_none(),
    )
}

/// Reduced-precision column-major affine dot order. Parameters retain packed
/// BF16 storage; CPU borrowing converts individual products in registers only.
pub(crate) fn bf16_column_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    ordered_bf16_affine(input, weight, None, true, stream)
}

/// Complete FP32 row-dot plus bias, with one BF16 output rounding.
pub(crate) fn bf16_affine_projection(
    input: &Array,
    weight: &Array,
    bias: Option<&Array>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    ordered_bf16_affine(input, weight, bias, false, stream)
}

fn ordered_bf16_affine(
    input: &Array,
    weight: &Array,
    bias: Option<&Array>,
    columns_order: bool,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    if input.dtype() != Dtype::Bfloat16 || weight.dtype() != Dtype::Bfloat16 {
        return Ok(None);
    }
    if input.ndim() < 2
        || weight.ndim() != 2
        || input.dim(-1) != weight.dim(1)
        || bias.is_some_and(|value| value.shape() != [weight.dim(0)])
    {
        return Err(Exception::custom("invalid ordered affine geometry"));
    }
    if stream.get_device()?.get_type()? != DeviceType::Cpu {
        let contiguous_input = input.contiguous(false, stream)?;
        let contiguous_weight = weight.contiguous(false, stream)?;
        let contiguous_bias = bias
            .map(|value| value.contiguous(false, stream))
            .transpose()?;
        if let Some(output) = bf16_projection(
            &contiguous_input,
            &contiguous_weight,
            None,
            columns_order,
            BatchedDotReduction::Native,
            contiguous_bias.as_ref(),
            stream,
            false,
        )? {
            return Ok(Some(output));
        }
        let cpu = Stream::new_with_device(&safemlx::Device::new(DeviceType::Cpu, 0));
        let host_input = input.copy(&cpu)?;
        let host_weight = weight.copy(&cpu)?;
        let host_bias = bias.map(|value| value.copy(&cpu)).transpose()?;
        return ordered_bf16_affine(
            &host_input,
            &host_weight,
            host_bias.as_ref(),
            columns_order,
            &cpu,
        )?
        .map(|value| value.copy(stream))
        .transpose();
    }
    let width = input.dim(-1) as usize;
    let rows = input.size() / width;
    let columns = weight.dim(0) as usize;
    let left = input.contiguous(false, stream)?.into_evaluated()?;
    let right = weight.contiguous(false, stream)?.into_evaluated()?;
    let left = left.as_slice::<half::bf16>();
    let right = right.as_slice::<half::bf16>();
    let bias = bias
        .map(|value| {
            value
                .as_dtype(Dtype::Float32, stream)?
                .contiguous(false, stream)?
                .into_evaluated()
        })
        .transpose()?;
    let bias = bias.as_ref().map(|value| value.as_slice::<f32>());
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| Exception::custom("affine output size overflow"))?;
    let mut output = vec![half::bf16::ZERO; count];
    for row in 0..rows {
        for column in 0..columns {
            let product =
                |k: usize| left[row * width + k].to_f32() * right[column * width + k].to_f32();
            let mut sum = if columns_order {
                eredu_nn::arithmetic::bf16_channel_dot(width, product)
            } else {
                row_dot(width, product)
            };
            if let Some(bias) = bias {
                sum += bias[column];
            }
            output[row * columns + column] = half::bf16::from_f32(sum);
        }
    }
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("validated affine rank") = weight.dim(0);
    Ok(Some(Array::from_slice(&output, &shape)))
}

// Host-generated batch indices are bounded by construction. Preserve device
// validation for arbitrary routed rows without synchronizing every attention tile.
enum ProjectionGroups<'a> {
    Unchecked(&'a Array),
    ContiguousBatches(&'a Array),
}
impl ProjectionGroups<'_> {
    fn values(&self) -> &Array {
        match self {
            Self::Unchecked(ids) | Self::ContiguousBatches(ids) => ids,
        }
    }
}

fn bf16_projection(
    input: &Array,
    weight: &Array,
    groups: Option<ProjectionGroups<'_>>,
    columns: bool,
    reduction: BatchedDotReduction,
    bias: Option<&Array>,
    stream: &Stream,
    tile_dense: bool,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType,
        };
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        let width = input.dim(-1);
        if input.dtype() != Dtype::Bfloat16
            || weight.dtype() != Dtype::Bfloat16
            || (!columns && width % 32 != 0 && reduction != BatchedDotReduction::Sequential)
            || width == 0
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let rows = input.size() / width as usize;
        let tile_rows = tile_dense && rows > 1;
        let outputs = weight.dim(-2);
        if rows == 0 {
            return Ok(None);
        }
        let rows =
            i32::try_from(rows).map_err(|_| Exception::custom("matrix row count overflow"))?;
        if weight.dim(-1) != width || weight.ndim() != if groups.is_some() { 3 } else { 2 } {
            return Err(Exception::custom("invalid row projection geometry"));
        }
        let paired_rows = rows > 1 && outputs % 32 == 0;
        if tile_dense
            && (rows == 1 || paired_rows || rows >= 8)
            && outputs >= 64
            && outputs % 8 == 0
        {
            return bf16_row_tile(input, weight, rows, width, outputs, None, stream).map(Some);
        }
        if let Some(group) = &groups {
            let ids = group.values();
            if ids.ndim() != 1
                || ids.dim(0) != rows
                || !matches!(
                    ids.dtype(),
                    Dtype::Int32 | Dtype::Uint32 | Dtype::Int64 | Dtype::Uint64
                )
            {
                return Err(Exception::custom("invalid row projection group indices"));
            }
            if matches!(group, ProjectionGroups::Unchecked(_)) {
                let valid = ids
                    .ge(Array::from_int(0), stream)?
                    .logical_and(ids.lt(Array::from_int(weight.dim(0)), stream)?, stream)?;
                if !valid.all(None, stream)?.try_item::<bool>(stream)? {
                    return Err(Exception::custom(
                        "row projection group index is outside the bank",
                    ));
                }
            }
        }
        let ids = groups
            .as_ref()
            .map(|group| group.values().clone())
            .unwrap_or_else(|| Array::from_slice(&[0i32], &[1]));
        let ids = ids.as_dtype(Dtype::Int32, stream)?;
        let bias_values = bias
            .cloned()
            .unwrap_or_else(|| Array::from_slice(&[0f32], &[1]));
        let config = CustomKernelConfig::new()
            .with_template_arg_int("BIAS", i32::from(bias.is_some()))
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("COLUMNS", i32::from(columns))
            .with_template_arg_int(
                "SEQUENTIAL",
                i32::from(reduction == BatchedDotReduction::Sequential),
            )
            .with_template_arg_int("OUTPUTS", outputs)
            .with_template_arg_int("GROUPED", i32::from(groups.is_some()))
            // Each lane reuses one weight load across four independent dots.
            .with_template_arg_int("TILE_ROWS", i32::from(tile_rows))
            .with_template_arg_int("ROWS", if tile_rows { rows } else { 0 })
            .with_grid([
                32,
                if tile_rows { (rows - 1) / 4 + 1 } else { rows },
                outputs,
            ])
            .with_thread_group([32, 1, 1])
            .with_output_arg([rows, outputs], Dtype::Bfloat16);
        let mut output = KERNEL.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "bf16_row_projection", ["input", "weight", "groups", "bias"], ["output"],
                    concat!(
                        "uint lane = thread_position_in_grid.x;",
                        "uint col = thread_position_in_grid.z;",
                        "uint row = thread_position_in_grid.y;",
                        "uint group = GROUPED ? uint(groups[row]) : 0;",
                        "size_t base = (size_t(group) * OUTPUTS + col) * WIDTH;",
                        "if (TILE_ROWS) {",
                        " row *= 4;",
                        " float a=0.0f, b=0.0f, c=0.0f, d=0.0f;",
                        " for (uint k=lane; k<WIDTH; k+=32) {",
                        "   float w=float(weight[base+k]);",
                        "   a += float(input[size_t(row+0)*WIDTH+k])*w;",
                        "   if(row+1<ROWS) b += float(input[size_t(row+1)*WIDTH+k])*w;",
                        "   if(row+2<ROWS) c += float(input[size_t(row+2)*WIDTH+k])*w;",
                        "   if(row+3<ROWS) d += float(input[size_t(row+3)*WIDTH+k])*w;",
                        " }",
                        " a += simd_shuffle_down(a,16);",
                        " a += simd_shuffle_down(a,8);",
                        " a += simd_shuffle_down(a,4);",
                        " float a1=simd_shuffle(a,1), a2=simd_shuffle(a,2), a3=simd_shuffle(a,3);",
                        " b += simd_shuffle_down(b,16);",
                        " b += simd_shuffle_down(b,8);",
                        " b += simd_shuffle_down(b,4);",
                        " float b1=simd_shuffle(b,1), b2=simd_shuffle(b,2), b3=simd_shuffle(b,3);",
                        " c += simd_shuffle_down(c,16);",
                        " c += simd_shuffle_down(c,8);",
                        " c += simd_shuffle_down(c,4);",
                        " float c1=simd_shuffle(c,1), c2=simd_shuffle(c,2), c3=simd_shuffle(c,3);",
                        " d += simd_shuffle_down(d,16);",
                        " d += simd_shuffle_down(d,8);",
                        " d += simd_shuffle_down(d,4);",
                        " float d1=simd_shuffle(d,1), d2=simd_shuffle(d,2), d3=simd_shuffle(d,3);",
                        " if(lane==0) {",
                        "   output[size_t(row+0)*OUTPUTS+col]=bfloat16_t((a+a1)+(a2+a3));",
                        "   if(row+1<ROWS) output[size_t(row+1)*OUTPUTS+col]=bfloat16_t((b+b1)+(b2+b3));",
                        "   if(row+2<ROWS) output[size_t(row+2)*OUTPUTS+col]=bfloat16_t((c+c1)+(c2+c3));",
                        "   if(row+3<ROWS) output[size_t(row+3)*OUTPUTS+col]=bfloat16_t((d+d1)+(d2+d3));",
                        " } return;",
                        "}",
                        "float sum = 0.0f;",
                        "if (SEQUENTIAL) { if(lane==0) { for(uint k=0;k<WIDTH;++k) sum+=float(input[size_t(row)*WIDTH+k])*float(weight[base+k]); output[size_t(row)*OUTPUTS+col]=bfloat16_t(BIAS ? sum + float(bias[col]) : sum); } return; }",
                        "if (COLUMNS) {",
                        " if(lane<4) { for(uint k=lane; k+3-lane<WIDTH; k+=4) sum+=float(input[size_t(row)*WIDTH+k])*float(weight[base+k]); }",
                        " if(lane==0) { for(uint k=(WIDTH/4)*4; k<WIDTH; ++k) sum+=float(input[size_t(row)*WIDTH+k])*float(weight[base+k]); }",
                        " float s1=simd_shuffle(sum,1), s2=simd_shuffle(sum,2), s3=simd_shuffle(sum,3);",
                        " if(lane==0) { float result=((sum+s1)+s2)+s3; output[size_t(row)*OUTPUTS+col]=bfloat16_t(BIAS ? result+float(bias[col]) : result); }",
                        " return; }",
                        "for (uint k = lane; k < WIDTH; k += 32) {",
                        " sum += float(input[size_t(row) * WIDTH + k]) * float(weight[base + k]);",
                        "}",
                        "sum += simd_shuffle_down(sum, 16);",
                        "sum += simd_shuffle_down(sum, 8);",
                        "sum += simd_shuffle_down(sum, 4);",
                        "float s1 = simd_shuffle(sum, 1);",
                        "float s2 = simd_shuffle(sum, 2);",
                        "float s3 = simd_shuffle(sum, 3);",
                        "if (lane == 0) { float result=(sum+s1)+(s2+s3); output[size_t(row)*OUTPUTS+col]=bfloat16_t(BIAS ? result+float(bias[col]) : result); }"
                    ), "", true, false,
                )?);
            }
            cell.borrow().as_ref().expect("row projection kernel initialized")
                .apply_device([input, weight, &ids, &bias_values], &config, stream)
        })?;
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("matrix input rank") = outputs;
        output
            .pop()
            .expect("row projection output")
            .reshape(&shape, stream)
            .map(Some)
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (
            input, weight, groups, columns, reduction, bias, stream, tile_dense,
        );
        Ok(None)
    }
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
struct ProjectionBatches {
    query_heads: i32,
    key_value_heads: i32,
    query_banks: i32,
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_row_tile(
    input: &Array,
    weight: &Array,
    rows: i32,
    width: i32,
    outputs: i32,
    batches: Option<ProjectionBatches>,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    // Four query rows per tile leave room for a second output accumulator
    // and let each activation load serve both output columns.
    if batches.is_none() && rows > 1 && outputs % 32 == 0 {
        return bf16_paired_row_tile(input, weight, rows, width, outputs, stream);
    }
    let grouped = batches.is_some();
    let batches = batches.unwrap_or(ProjectionBatches {
        query_heads: 1,
        key_value_heads: 1,
        query_banks: 1,
    });
    let tile_rows = match (rows, grouped) {
        (1, _) => 1,
        (_, true) => 4,
        _ => 8,
    };
    let row_tiles = (rows - 1) / tile_rows + 1;
    let grid_depth = batches
        .query_banks
        .checked_mul(row_tiles)
        .ok_or_else(|| Exception::custom("projection tile count overflow"))?;
    let (grid_columns, simd_groups) = if grouped {
        (((outputs - 1) / 16 + 1) * 4, 4)
    } else {
        (outputs / 4, if outputs % 16 == 0 { 4 } else { 2 })
    };
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("matrix input rank") = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("TILE_ROWS", tile_rows)
        .with_template_arg_bool("GROUPED", grouped)
        .with_template_arg_int("HEADS", batches.query_heads)
        .with_template_arg_int("KV_HEADS", batches.key_value_heads)
        .with_template_arg_int("REPEATS", batches.query_heads / batches.key_value_heads)
        .with_template_arg_int("ROW_TILES", row_tiles)
        .with_grid([32, grid_columns, grid_depth])
        .with_thread_group([32, simd_groups, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "bf16_dense_tile",
                ["input", "weight"],
                ["output"],
                include_str!("bf16_dense_tile.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("dense tile kernel initialized")
            .apply_one_device([input, weight], &config, stream)
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_paired_row_tile(
    input: &Array,
    weight: &Array,
    rows: i32,
    width: i32,
    outputs: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        static STAGED: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    // Two shared-memory fills cover this reduction without enlarging the
    // accumulator tile. Longer reductions keep the direct-load implementation.
    let staged = width == 2048 && rows >= 8;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("matrix input rank") = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("UNROLL", if rows >= 512 { 4 } else { 2 })
        .with_grid([32, outputs / 8, (rows - 1) / 4 + 1])
        .with_thread_group([32, 4, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    let kernel = if staged { &STAGED } else { &KERNEL };
    kernel.with(|cell| {
        if cell.borrow().is_none() {
            let (name, source) = if staged {
                (
                    "bf16_staged_row_tile",
                    include_str!("bf16_staged_row_tile.metal"),
                )
            } else {
                (
                    "bf16_paired_row_tile",
                    include_str!("bf16_paired_row_tile.metal"),
                )
            };
            *cell.borrow_mut() = Some(MetalKernel::new(
                name,
                ["input", "weight"],
                ["output"],
                source,
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("paired row tile kernel initialized")
            .apply_one_device([input, weight], &config, stream)
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_value_tile(
    input: &Array,
    values: &Array,
    outputs: i32,
    batches: ProjectionBatches,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let rows = input.dim(2);
    let mut shape = input.shape().to_vec();
    shape[3] = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", input.dim(3))
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("HEADS", batches.query_heads)
        .with_template_arg_int("KV_HEADS", batches.key_value_heads)
        .with_template_arg_int("REPEATS", batches.query_heads / batches.key_value_heads)
        .with_grid([outputs, rows, batches.query_banks])
        .with_thread_group([32, 1, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "bf16_grouped_value_tile",
                ["input", "values"],
                ["output"],
                include_str!("bf16_grouped_value_tile.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("grouped value tile kernel initialized")
            .apply_one_device([input, values], &config, stream)
    })
}

/// Invocation-local RHS layouts for exact batched BF16 products.
/// Query tiles share the contiguous layout nodes. A multi-row value tile reads
/// channels directly from token-major values, and the scalar path uses its
/// transposed layout. Unused layouts stay lazy.
pub(crate) struct PreparedBf16BatchedProduct {
    weights: Array,
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    value_rows: Option<Array>,
    batch: i32,
    heads: i32,
    width: i32,
    outputs: i32,
    columns: bool,
    reduction: BatchedDotReduction,
}

impl PreparedBf16BatchedProduct {
    pub(crate) fn new(
        rhs: &Array,
        columns: bool,
        reduction: BatchedDotReduction,
        query_rows: i32,
        stream: &Stream,
    ) -> Result<Option<Self>, Exception> {
        if !cfg!(all(feature = "metal", not(feature = "cuda")))
            || rhs.size() == 0
            || rhs.dtype() != safemlx::Dtype::Bfloat16
            || rhs.ndim() != 4
            || (!columns && rhs.dim(2) % 32 != 0 && reduction != BatchedDotReduction::Sequential)
            || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
        {
            return Ok(None);
        }
        let batches = rhs
            .dim(0)
            .checked_mul(rhs.dim(1))
            .ok_or_else(|| Exception::custom("matrix batch count overflow"))?;
        let width = rhs.dim(2);
        let outputs = rhs.dim(3);
        let weights = rhs
            .swap_axes(-1, -2, stream)?
            .reshape(&[batches, outputs, width], stream)?
            .contiguous(false, stream)?;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        let value_rows = (columns
            && reduction == BatchedDotReduction::Native
            && query_rows > 1
            && outputs % 32 == 0)
            .then(|| rhs.contiguous(false, stream))
            .transpose()?;
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        let _ = query_rows;
        Ok(Some(Self {
            weights,
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            value_rows,
            batch: rhs.dim(0),
            heads: rhs.dim(1),
            width,
            outputs,
            columns,
            reduction,
        }))
    }

    pub(crate) fn apply(&self, lhs: &Array, stream: &Stream) -> Result<Option<Array>, Exception> {
        if lhs.size() == 0
            || lhs.dtype() != safemlx::Dtype::Bfloat16
            || lhs.ndim() != 4
            || lhs.dim(0) != self.batch
            || lhs.dim(1) % self.heads != 0
            || lhs.dim(3) != self.width
        {
            return Ok(None);
        }
        let rows = lhs.dim(2);
        let heads = lhs.dim(1);
        let repeats = heads / self.heads;
        let query_banks = self
            .batch
            .checked_mul(heads)
            .ok_or_else(|| Exception::custom("matrix batch count overflow"))?;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        let batches = ProjectionBatches {
            query_heads: heads,
            key_value_heads: self.heads,
            query_banks,
        };
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(values) = self.value_rows.as_ref().filter(|_| rows > 1) {
            return bf16_value_tile(lhs, values, self.outputs, batches, stream).map(Some);
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if !self.columns && self.reduction == BatchedDotReduction::Row32 && self.outputs >= 64 {
            return bf16_row_tile(
                lhs,
                &self.weights,
                rows,
                self.width,
                self.outputs,
                Some(batches),
                stream,
            )
            .map(Some);
        }
        let input = lhs.reshape(&[-1, self.width], stream)?;
        // query_banks = batch * heads and repeats = heads / key-value heads;
        // every generated bank is in 0..batch*key-value-heads (weights.dim(0)).
        let ids = (0..query_banks)
            .flat_map(|head| std::iter::repeat_n(head / repeats, rows as usize))
            .collect::<Vec<_>>();
        let groups = Array::from_slice(&ids, &[ids.len() as i32]);
        bf16_projection(
            &input,
            &self.weights,
            Some(ProjectionGroups::ContiguousBatches(&groups)),
            self.columns,
            self.reduction,
            None,
            stream,
            false,
        )?
        .map(|output| output.reshape(&[self.batch, heads, rows, self.outputs], stream))
        .transpose()
    }
}
