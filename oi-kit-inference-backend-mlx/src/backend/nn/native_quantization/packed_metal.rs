use super::*;
use crate::backend::nn::grouping::GroupedProjectionRows;

thread_local! {
    static QUANTIZE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static GATED_QUANTIZE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static DOT: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MATRIX_TILE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

const GROUP_TILE_ROWS: i32 = 8;

#[derive(Clone, Copy)]
pub(crate) enum ProjectionActivation<'a> {
    Rows,
    Indexed(&'a Array),
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    Shared,
    Softcapped {
        gate: f32,
        up: f32,
    },
}

impl ProjectionActivation<'_> {
    fn softcaps(self) -> Option<(f32, f32)> {
        match self {
            Self::Softcapped { gate, up } => Some((gate, up)),
            _ => None,
        }
    }

    fn shared(self) -> bool {
        match self {
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            Self::Shared => true,
            Self::Rows | Self::Indexed(_) | Self::Softcapped { .. } => false,
        }
    }
}

pub(crate) fn fused_q5_decode(rows: u64, columns: u64) -> bool {
    rows == 1 && (64..=4096).contains(&columns) && columns.is_multiple_of(64)
}

pub(crate) fn dense_q8_matrix_tile(rows: u64) -> bool {
    rows >= GROUP_TILE_ROWS as u64
}

pub(super) fn linear(
    input: &Array,
    view: &storage::NativeQuantizedTensor,
    encoding: GgmlType,
    q8_block_pairs: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    project(
        input,
        view,
        encoding,
        None,
        q8_block_pairs,
        ProjectionActivation::Rows,
        None,
        stream,
    )
}

/// The two Q5_0 matrices consume the same FP32 rows on the same stream.
/// Only their lazy graphs own the quantized activation after this call returns.
pub(crate) fn q5_prefill_pair(
    input: &Array,
    left: &NativeQuantizedTensor,
    right: &NativeQuantizedTensor,
    stream: &Stream,
) -> Result<(Array, Array), Exception> {
    let mut blocks = None;
    let mut apply = |weight| {
        project(
            input,
            weight,
            GgmlType::Q5_0,
            None,
            false,
            ProjectionActivation::Rows,
            Some(&mut blocks),
            stream,
        )
    };
    Ok((apply(left)?, apply(right)?))
}

fn q5_decode(
    input: &Array,
    view: &NativeQuantizedTensor,
    blocks: i32,
    shape: &[i32],
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let groups = (view.rows - 1) / 16 + 1;
    let grid = groups
        .checked_mul(128)
        .ok_or_else(|| Exception::custom("fused Q5_0 projection grid overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("BLOCKS", blocks)
        .with_template_arg_int("OUTPUTS", view.rows)
        .with_template_arg_int("ROW_START", view.row_start)
        .with_grid([grid, 1, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    KERNEL.with(|cell| {
        let mut kernel = cell.borrow_mut();
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "gguf_q5_0_fused_decode",
                ["input", "weights"],
                ["out"],
                include_str!("q5_fused_decode.metal"),
                concat!(
                    include_str!("packed_dot.metal"),
                    "\n",
                    include_str!("q8_activation_block.metal")
                ),
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized Q5_0 decode kernel")
            .apply_one_device([input, view.storage.bytes()], &config, stream)
    })
}

pub(super) fn grouped(
    input: &Array,
    view: &storage::NativeQuantizedTensor,
    encoding: GgmlType,
    groups: &mut GroupedProjectionRows<'_>,
    activation: ProjectionActivation<'_>,
    stream: &Stream,
) -> Result<Array, Exception> {
    dispatch::validate_activation_dtype(input)?;
    let input = input.as_dtype(Dtype::Float32, stream)?;
    let group_ids = groups.ids.as_dtype(Dtype::Int32, stream)?;
    let matrix_count = view.matrix_count;
    let tiles = if (1..=1022).contains(&matrix_count)
        && group_ids.dim(0) / matrix_count >= GROUP_TILE_ROWS
    {
        Some(groups.tiles(matrix_count, GROUP_TILE_ROWS, stream)?)
    } else {
        None
    };
    project(
        &input,
        view,
        encoding,
        Some((&group_ids, tiles.as_ref())),
        false,
        activation,
        None,
        stream,
    )
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) enum RoutedDecodeActivation {
    Shared,
    Softcapped { gate: f32, up: f32 },
}

/// Projects slot-ordered decode routes, optionally sharing one input row.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn routed_decode_projection(
    input: &Array,
    weights: &Array,
    shape: [i32; 3],
    encoding: GgmlType,
    group_ids: &Array,
    activation: RoutedDecodeActivation,
    stream: &Stream,
) -> Result<Array, Exception> {
    let activation = match activation {
        RoutedDecodeActivation::Shared => ProjectionActivation::Shared,
        RoutedDecodeActivation::Softcapped { gate, up } => {
            ProjectionActivation::Softcapped { gate, up }
        }
    };
    let width = shape[2]
        .checked_mul(if activation.softcaps().is_some() {
            2
        } else {
            1
        })
        .ok_or_else(|| Exception::custom("packed routed decode projection width overflows"))?;
    if !matches!(encoding, GgmlType::IQ4NL | GgmlType::Q8_0)
        || input.ndim() != 2
        || input.dim(1) != width
        || group_ids.ndim() != 1
        || group_ids.dtype() != Dtype::Int32
        || input.dim(0)
            != if activation.shared() {
                1
            } else {
                group_ids.dim(0)
            }
    {
        return Err(Exception::custom(
            "packed routed decode projection geometry mismatch",
        ));
    }
    let view = NativeQuantizedTensor::from_iq_array(
        weights.clone(),
        &shape,
        encoding,
        GgufEndian::Little,
    )?;
    project(
        input,
        &view,
        encoding,
        Some((group_ids, None)),
        false,
        activation,
        None,
        stream,
    )
}

// Grouped projections and ordinary projections use the same dot lowering.
#[allow(clippy::too_many_arguments)]
fn project(
    input: &Array,
    view: &storage::NativeQuantizedTensor,
    encoding: GgmlType,
    groups: Option<(&Array, Option<&Array>)>,
    q8_block_pairs: bool,
    activation_rows: ProjectionActivation<'_>,
    shared_q5_blocks: Option<&mut Option<Vec<Array>>>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let (group_ids, tiles) = groups.map_or((None, None), |(ids, tiles)| (Some(ids), tiles));
    let shared_input = activation_rows.shared();
    let indexed_rows = match activation_rows {
        ProjectionActivation::Indexed(rows) => Some(rows),
        _ => None,
    };
    let softcaps = activation_rows.softcaps();
    let dtype = dispatch::validate_activation_dtype(input)?;
    let consumed_width = if softcaps.is_some() {
        2 * view.columns as usize
    } else {
        view.columns as usize
    };
    let input_rows = i32::try_from(input.size() / consumed_width)
        .map_err(|_| Exception::custom("packed Metal activation row count overflows"))?;
    let mut shape = input.shape().to_vec();
    let rows = if shared_input || indexed_rows.is_some() {
        let rows = group_ids
            .expect("routed activations have expert groups")
            .dim(0);
        shape[0] = rows;
        rows
    } else {
        input_rows
    };
    *shape.last_mut().expect("validated projection width") = view.rows;
    if rows == 0 {
        return safemlx::ops::zeros_dtype(&shape, dtype, stream);
    }
    let (width, bytes) = view.format().block_geometry();
    let blocks = view.columns / width;
    if group_ids.is_none()
        && encoding == GgmlType::Q5_0
        && fused_q5_decode(rows as u64, view.columns as u64)
    {
        return q5_decode(input, view, blocks, &shape, stream);
    }
    let count = input_rows
        .checked_mul(blocks)
        .ok_or_else(|| Exception::custom("packed Metal activation block count overflows"))?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let scalar_rows = group_ids.is_none()
        && (2..=8).contains(&rows)
        && super::has_scalar_projection_scope(stream.get_index()?);
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let scalar_rows = false;
    let matrix_tile = tiles.is_some()
        || (group_ids.is_none()
            && encoding == GgmlType::Q8_0
            && !q8_block_pairs
            && !scalar_rows
            && dense_q8_matrix_tile(rows as u64));
    // Matrix fragments consume binary16 codes. Every signed activation code
    // is exactly representable, so the conversion can be shared across outputs.
    let code_dtype = if matrix_tile {
        Dtype::Float16
    } else {
        Dtype::Int8
    };
    let activation = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_bool("MATRIX_CODES", matrix_tile)
        .with_output_arg([count, width], code_dtype)
        .with_output_arg([count], Dtype::Float32)
        .with_output_arg([count, if width == 32 { 1 } else { 8 }], Dtype::Int32);
    let inputs = if let Some((gate, up)) = softcaps {
        const LANES: i32 = 32;
        let grid = count
            .checked_mul(LANES)
            .ok_or_else(|| Exception::custom("gated activation grid overflows"))?;
        let caps = Array::from_slice(&[gate, up, gate.recip(), up.recip()], &[4]);
        let config = activation
            .with_template_arg_int("BLOCKS", blocks)
            .with_grid([grid, 1, 1])
            .with_thread_group([128, 1, 1]);
        GATED_QUANTIZE.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(gated_activation_kernel()?);
            }
            cell.borrow()
                .as_ref()
                .expect("gated quantizer initialized")
                .apply_device([input, &caps], &config, stream)
        })?
    } else {
        let grid = count
            .checked_mul(if width == 32 { 32 } else { 1 })
            .ok_or_else(|| Exception::custom("packed activation grid overflows"))?;
        let config = activation
            .with_grid([grid, 1, 1])
            .with_thread_group([64, 1, 1]);
        let make = || {
            QUANTIZE.with(|cell| {
                if cell.borrow().is_none() {
                    *cell.borrow_mut() = Some(activation_kernel()?);
                }
                cell.borrow()
                    .as_ref()
                    .expect("quantizer initialized")
                    .apply_device([input], &config, stream)
            })
        };
        match shared_q5_blocks {
            Some(Some(blocks)) => blocks.clone(),
            Some(slot) => {
                let blocks = make()?;
                *slot = Some(blocks.clone());
                blocks
            }
            None => make()?,
        }
    };
    if softcaps.is_some()
        && input.nbytes() / 2
            > crate::backend::nn::gated_arithmetic::MAX_LAZY_EXPERT_ACTIVATION_BYTES
    {
        // Retain the prefill activation boundary after producing packed codes,
        // so large routed batches cannot accumulate intermediates across visits.
        safemlx::transforms::eval(&inputs)?;
    }
    let row_indices = indexed_rows.unwrap_or(&inputs[2]);
    if matrix_tile {
        // Dense or expert-grouped tiles share each packed weight across rows.
        // SIMD matrix products compute the 32-term integer dots exactly.
        // Four SIMD groups each project an eight-row tile onto sixteen columns.
        const TILE_COLUMNS: i32 = 64;
        let outputs = view.rows;
        let tile_count = tiles.map_or((rows - 1) / GROUP_TILE_ROWS + 1, |tiles| tiles.dim(0) - 1);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("TILE_COLUMNS", TILE_COLUMNS)
            .with_template_arg_bool("IQ4", encoding == GgmlType::IQ4NL)
            .with_template_arg_bool("GROUPED", tiles.is_some())
            .with_template_arg_int("ROWS", rows)
            .with_template_arg_int("BLOCKS", blocks)
            .with_template_arg_int("OUTPUTS", outputs)
            .with_template_arg_int("ROW_START", view.row_start)
            .with_template_arg_int("MATRIX_COUNT", view.matrix_count)
            .with_template_arg_int("PHYSICAL_ROWS", view.physical_rows)
            .with_template_arg_bool("INDEXED_INPUT", indexed_rows.is_some())
            .with_thread_group([128, 1, 1])
            .with_grid([128, (outputs - 1) / TILE_COLUMNS + 1, tile_count])
            .with_output_arg(shape, dtype);
        return MATRIX_TILE.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "packed_matrix_tiles",
                    ["codes", "scales", "weights", "tiles", "row_indices"],
                    ["out"],
                    include_str!("packed_matrix_tiles.metal"),
                    format!("#include <metal_simdgroup_matrix>\n{}", packed_dot_header()),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("initialized packed matrix tile")
                .apply_one_device(
                    [
                        &inputs[0],
                        &inputs[1],
                        view.storage.bytes(),
                        tiles.unwrap_or(&inputs[2]),
                        row_indices,
                    ],
                    &config,
                    stream,
                )
        });
    }
    let format = match encoding {
        GgmlType::Q5_0 => 0,
        GgmlType::Q8_0 => 1,
        GgmlType::Q4K => 2,
        GgmlType::Q5K => 3,
        GgmlType::Q6K => 4,
        GgmlType::IQ4NL => 5,
        _ => unreachable!("selected integer dot encoding"),
    };
    let dense = group_ids.is_none() && !shared_input && indexed_rows.is_none();
    let q5_lanes = dense && encoding == GgmlType::Q5_0;
    let k_lanes = dense && matches!(encoding, GgmlType::Q4K | GgmlType::Q6K);
    let row_tile = if (q5_lanes || q8_block_pairs) && rows >= 4 {
        4
    } else if format == 5 && group_ids.is_some() && !shared_input && rows >= 32 {
        2
    } else {
        1
    };
    // With enough independent outputs, a quad can finish a 32-value integer
    // dot before advancing to the next block. Rows paired for expert reuse
    // retain their block-parallel layout.
    let enough_outputs = i64::from(rows) * i64::from(view.rows) >= 16 * 1024;
    let lanes = match encoding {
        _ if q5_lanes => 8,
        _ if k_lanes => 32,
        GgmlType::IQ4NL if group_ids.is_some() && row_tile == 1 && enough_outputs => 4,
        GgmlType::IQ4NL | GgmlType::Q8_0 => 8,
        _ => 1,
    };
    let grid_width = view
        .rows
        .checked_mul(lanes)
        .ok_or_else(|| Exception::custom("packed Metal projection grid overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("FORMAT", format)
        .with_template_arg_int("Q8_BLOCK_PAIRS", i32::from(q8_block_pairs))
        .with_template_arg_int("BLOCKS", blocks)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("BLOCK_BYTES", bytes)
        .with_template_arg_int("OUTPUTS", view.rows)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("ROW_TILE", row_tile)
        .with_template_arg_int("LANES", lanes)
        .with_template_arg_int("ROW_START", view.row_start)
        .with_template_arg_int("GROUPED", i32::from(group_ids.is_some()))
        .with_template_arg_bool("SHARED_INPUT", shared_input)
        .with_template_arg_bool("INDEXED_INPUT", indexed_rows.is_some())
        .with_template_arg_int("MATRIX_COUNT", view.matrix_count)
        .with_template_arg_int("PHYSICAL_ROWS", view.physical_rows)
        .with_template_arg_int("TILED_ROWS", if scalar_rows { 0 } else { rows / 4 * 4 })
        .with_template_arg_dtype("T", dtype)
        .with_thread_group([64, 1, 1])
        .with_grid([grid_width, (rows - 1) / row_tile + 1, 1])
        .with_output_arg(shape, dtype);
    DOT.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(dot_kernel()?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized packed dot kernel")
            .apply_one_device(
                [
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    view.storage.bytes(),
                    group_ids.unwrap_or(&inputs[2]),
                    row_indices,
                ],
                &config,
                stream,
            )
    })
}

fn activation_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "gguf_integer_dot_activations",
        ["input"],
        ["codes", "scales", "sums"],
        r#"
        uint index = thread_position_in_grid.x;
        if (WIDTH == 32) {
            uint block = index / 32;
            float value = float(input[index]);
            float peak = simd_max(isnan(value) ? 0.0f : abs(value));
            float scale = q8_activation_scale(peak);
            if (index % 32 == 0) {
                scales[block] = float(half(scale));
                sums[block] = 0;
            }
            codes[q8_code_index<MATRIX_CODES>(index)] = q8_activation_code(value, q8_activation_inverse(scale));
        } else {
            uint block = index;
            uint start = block * WIDTH;
            float peak = 0.0f;
            for (uint i = 0; i < WIDTH; ++i) {
                float value = float(input[start + i]);
                if (abs(value) > abs(peak)) peak = value;
            }
            float inverse = peak == 0.0f ? 0.0f : metal::precise::divide(-127.0f, peak);
            scales[block] = peak == 0.0f ? 0.0f : metal::precise::divide(1.0f, inverse);
            for (uint group = 0; group < 8; ++group) {
                int sum = 0;
                for (uint j = 0; j < 32; ++j) {
                    uint i = start + group * 32 + j;
                    char code = char(rint(float(input[i]) * inverse));
                    codes[i] = code;
                    sum += int(code);
                }
                sums[block * 8 + group] = sum;
            }
        }
        "#,
        include_str!("q8_activation_block.metal"),
        true,
        false,
    )
}

fn gated_activation_kernel() -> Result<MetalKernel, Exception> {
    let mut header = crate::backend::nn::gated_arithmetic::ordered_softcap_header();
    header.push_str(include_str!("q8_activation_block.metal"));
    MetalKernel::new(
        "gguf_gated_dot_activations",
        ["input", "caps"],
        ["codes", "scales", "sums"],
        r#"
        uint index = thread_position_in_grid.x;
        uint block = index / WIDTH;
        uint lane = index % WIDTH;
        uint row_width = BLOCKS * WIDTH;
        uint row_offset = (block / BLOCKS) * 2 * row_width;
        uint column = (block % BLOCKS) * WIDTH + lane;
        float value = ordered_softcapped_product_f32(input[row_offset + column],
            input[row_offset + row_width + column], float4(caps[0], caps[1], caps[2], caps[3]));
        float peak = simd_max(isnan(value) ? 0.0f : abs(value));
        float scale = q8_activation_scale(peak);
        if (lane == 0) {
            scales[block] = float(half(scale));
            sums[block] = 0;
        }
        codes[q8_code_index<MATRIX_CODES>(index)] = q8_activation_code(value, q8_activation_inverse(scale));
        "#,
        &header,
        true,
        false,
    )
}

fn packed_dot_header() -> String {
    let mut header = String::from(include_str!("packed_dot.metal"));
    let values = kernels::iq_codebook(NativeQuantizationFormat::GgufIQ4NL)
        .i8_values()
        .expect("canonical IQ4_NL codebook");
    header.push_str("constant half2 IQ4_NL_PAIRS[256] = {");
    for &high in values {
        for &low in values {
            write!(header, "half2({low},{high}),").expect("write to string");
        }
    }
    header.push_str("};\n");
    header
}

fn dot_kernel() -> Result<MetalKernel, Exception> {
    let header = packed_dot_header();
    MetalKernel::new(
        "gguf_integer_dot_projection",
        [
            "codes",
            "scales",
            "sums",
            "weights",
            "group_ids",
            "row_indices",
        ],
        ["out"],
        r#"
        uint column = thread_position_in_grid.x / LANES;
        uint lane = thread_position_in_grid.x % LANES;
        uint row = thread_position_in_grid.y * ROW_TILE;
        uint source_count = uint(scales_shape[0]) / BLOCKS;
        uint source = INDEXED_INPUT ? uint(row_indices[row]) : (SHARED_INPUT ? 0 : row);
        uint offset = source * BLOCKS;
        uint group = GROUPED ? uint(group_ids[row]) : 0;
        if (INDEXED_INPUT && source >= source_count) group = MATRIX_COUNT;
        if (FORMAT == 5 || (FORMAT == 1 && !Q8_BLOCK_PAIRS)) {
            uint other_group = MATRIX_COUNT;
            uint other_source = source;
            if (ROW_TILE == 2 && row + 1 < ROWS) {
                other_source = INDEXED_INPUT ? uint(row_indices[row + 1]) : row + 1;
                if (!INDEXED_INPUT || other_source < source_count) {
                    other_group = uint(group_ids[row + 1]);
                }
            }
            bool shared = group < MATRIX_COUNT && group == other_group;
            size_t row_stride = BLOCKS * BLOCK_BYTES;
            // Four lanes share one integer block dot. The eight-lane layout
            // assigns a complete block to each lane. Both accumulate the
            // scaled dots in ascending block order.
            constexpr uint lanes_per_block = LANES == 4 ? 4 : 1;
            constexpr uint parallel_blocks = LANES / lanes_per_block;
            uint base_lane = thread_position_in_threadgroup.x % 32 - lane;
            uint tile_count = shared ? 1 : ROW_TILE;
            for (uint tile = 0; tile < tile_count && row + tile < ROWS; ++tile) {
                uint expert = tile == 0 ? group : other_group;
                if (expert >= MATRIX_COUNT) {
                    if (lane == 0) out[(row + tile) * OUTPUTS + column] = T(0);
                    continue;
                }
                size_t physical_row = size_t(expert) * PHYSICAL_ROWS + ROW_START + column;
                const device uchar* weight = weights + physical_row * row_stride;
                uint activation = tile == 0 ? offset : other_source * BLOCKS;
                uint next_activation = other_source * BLOCKS;
                float sum = 0.0f, next_sum = 0.0f;
                for (uint first = 0; first < BLOCKS; first += parallel_blocks) {
                    uint block = first + lane / lanes_per_block;
                    float dot = 0.0f, next_dot = 0.0f;
                    float scale = 0.0f, next_scale = 0.0f;
                    if (block < BLOCKS) {
                        const device uchar* w = weight + block * BLOCK_BYTES;
                        const device int8_t* a = codes + (activation + block) * WIDTH;
                        const device int8_t* next = shared
                            ? codes + (next_activation + block) * WIDTH : a;
                        // Products of signed bytes and all 32-term partial sums
                        // are exact in FP32. The block reduction order is unchanged.
                        for (uint j = 4 * (lane % lanes_per_block); j < 16; j += 4 * lanes_per_block) {
                            float4 lo, hi;
                            if (FORMAT == 1) {
                                lo = packed_signed4(w + 2 + j);
                                hi = packed_signed4(w + 18 + j);
                            } else {
                                const uchar4 packed = uchar4(*reinterpret_cast<device const packed_uchar4*>(w + 2 + j));
                                for (uint k = 0; k < 4; ++k) {
                                    half2 pair = IQ4_NL_PAIRS[packed[k]];
                                    lo[k] = float(pair.x);
                                    hi[k] = float(pair.y);
                                }
                            }
                            dot += metal::dot(packed_signed4(a + j), lo) +
                                   metal::dot(packed_signed4(a + j + 16), hi);
                            if (shared) {
                                next_dot += metal::dot(packed_signed4(next + j), lo) +
                                            metal::dot(packed_signed4(next + j + 16), hi);
                            }
                        }
                        float weight_scale = packed_half(w);
                        scale = scales[activation + block] * weight_scale;
                        if (shared) next_scale = scales[next_activation + block] * weight_scale;
                    }
                    if (lanes_per_block == 4) {
                        dot = quad_sum(dot);
                        if (shared) next_dot = quad_sum(next_dot);
                    }
                    for (uint j = 0; j < parallel_blocks && first + j < BLOCKS; ++j) {
                        float product = parallel_blocks == 1 ? dot : simd_shuffle(dot, base_lane + j);
                        float factor = parallel_blocks == 1 ? scale : simd_shuffle(scale, base_lane + j);
                        sum = fma(product, factor, sum);
                        if (ROW_TILE == 2) {
                            float next_product = parallel_blocks == 1 ? next_dot : simd_shuffle(next_dot, base_lane + j);
                            float next_factor = parallel_blocks == 1 ? next_scale : simd_shuffle(next_scale, base_lane + j);
                            next_sum = fma(next_product, next_factor, next_sum);
                        }
                    }
                }
                if (lane == 0) {
                    out[(row + tile) * OUTPUTS + column] = T(sum);
                    if (shared) out[(row + 1) * OUTPUTS + column] = T(next_sum);
                }
            }
            return;
        }
        if (group >= MATRIX_COUNT) {
            out[row * OUTPUTS + column] = T(0);
            return;
        }
        size_t physical_row = size_t(group) * PHYSICAL_ROWS + ROW_START + column;
        const device uchar* weights_row = weights + physical_row * BLOCKS * BLOCK_BYTES;
        if (Q8_BLOCK_PAIRS || (FORMAT == 0 && LANES == 8)) {
            uint pair = lane % 4;
            uint parity = lane / 4;
            float sums[ROW_TILE] = {};
            uint tile_rows = min(uint(ROW_TILE), uint(ROWS) - row);
            for (uint block = parity; block < (BLOCKS & ~1u); block += 2) {
                const device uchar* w = weights_row + block * BLOCK_BYTES;
                uint i = offset + block;
                float4 a_weights, b_weights;
                if (FORMAT == 0) {
                    q5_weight_quads(w, pair, a_weights, b_weights);
                } else {
                    a_weights = packed_signed4(w + 2 + pair * 4);
                    b_weights = packed_signed4(w + 18 + pair * 4);
                }
                float weight_scale = packed_half(w);
                for (uint tile = 0; tile < tile_rows; ++tile) {
                    uint activation = i + tile * BLOCKS;
                    const device int8_t* a = codes + activation * WIDTH + pair * 4;
                    float dot = metal::dot(packed_signed4(a), a_weights) +
                                metal::dot(packed_signed4(a + 16), b_weights);
                    sums[tile] = fma(dot, scales[activation] * weight_scale, sums[tile]);
                }
            }
            for (uint tile = 0; tile < tile_rows; ++tile) {
                float sum = sums[tile];
                float pair_sum = sum + simd_shuffle_down(sum, 1);
                float quad_sum = pair_sum + simd_shuffle_down(pair_sum, 2);
                sum = quad_sum + simd_shuffle_down(quad_sum, 4);
                if (lane == 0) {
                    if (BLOCKS % 2 != 0) {
                        uint block = BLOCKS - 1;
                        const device uchar* w = weights_row + block * BLOCK_BYTES;
                        uint i = offset + tile * BLOCKS + block;
                        int4 dots = pair_dots(codes + i * WIDTH, w, FORMAT == 1);
                        sum = fma(float(dots.x + dots.y + dots.z + dots.w), scales[i] * packed_half(w), sum);
                    }
                    out[(row + tile) * OUTPUTS + column] = T(sum);
                }
            }
            return;
        }
        if (LANES == 32 && (FORMAT == 2 || FORMAT == 4)) {
            float sum = 0.0f;
            for (uint block = 0; block < BLOCKS; ++block) {
                device const uchar* w = weights_row + block * BLOCK_BYTES;
                uint i = offset + block;
                device const int8_t* a = codes + i * WIDTH;
                if (FORMAT == 2) {
                    sum = min_k_block<true>(a, scales[i], sums + i * 8, w, false, sum, lane);
                } else {
                    int local = 0;
                    for (uint group = 0; group < 8; ++group) {
                        int code = q6_code(w, group / 4, group % 4, lane);
                        int multiplier = int(as_type<char>(w[192 + 2 * group + lane / 16]));
                        local += code * int(a[group * 32 + lane]) * multiplier;
                    }
                    float dot = float(simd_sum(local));
                    float scale = scales[i] * packed_half(w + 208);
                    sum = row < TILED_ROWS ? fma(dot, scale, sum) : sum + dot * scale;
                }
            }
            if (lane == 0) out[row * OUTPUTS + column] = T(sum);
            return;
        }
        float sum = 0.0f;
        if (FORMAT == 0) {
            float4 even = 0.0f;
            float4 odd = 0.0f;
            uint b = 0;
            for (; b + 1 < BLOCKS; b += 2) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                even = fma(float4(pair_dots(codes + i * WIDTH, w, false)), scales[i] * packed_half(w), even);
                odd = fma(float4(pair_dots(codes + (i + 1) * WIDTH, w + BLOCK_BYTES, false)),
                          scales[i + 1] * packed_half(w + BLOCK_BYTES), odd);
            }
            sum = ((even.x + even.y) + (even.z + even.w)) +
                  ((odd.x + odd.y) + (odd.z + odd.w));
            if (b < BLOCKS) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                int4 dots = pair_dots(codes + i * WIDTH, w, false);
                sum = fma(float(dots.x + dots.y + dots.z + dots.w), scales[i] * packed_half(w), sum);
            }
        } else {
            for (uint b = 0; b < BLOCKS; ++b) {
                const device uchar* w = weights_row + b * BLOCK_BYTES;
                uint i = offset + b;
                const device int8_t* a = codes + i * WIDTH;
                if (FORMAT == 4) {
                    sum = q6_k_block(a, scales[i], w, row < TILED_ROWS, sum);
                } else {
                    sum = min_k_block(a, scales[i], sums + i * 8, w, FORMAT == 3, sum);
                }
            }
        }
        out[row * OUTPUTS + column] = T(sum);
        "#,
        &header,
        true,
        false,
    )
}
