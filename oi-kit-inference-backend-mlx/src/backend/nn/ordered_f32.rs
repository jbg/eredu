//! MLX arrays and native kernels for ordered binary32 arithmetic.

use oi_kit_inference_nn::arithmetic::ordered_f32;
use safemlx::{
    error::Exception,
    fast::{CustomKernelConfig, MetalKernel},
    Array, DeviceType, Dtype, Stream,
};
use std::cell::RefCell;

thread_local! {
    static PRODUCT: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    static ROWS: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SOFTMAX: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static FUSED_ATTENTION: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static ATTENTION_SCORES: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static DECODE_VALUES: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

const SOFTMAX_SIMD_WIDTH: i32 = 32;
const SOFTMAX_MIN_WIDTH: i32 = 128;
const STAGED_ATTENTION_MAX_POSITIONS: i32 = 8192;
// One mass per four scores. Larger rows reuse this threadgroup storage in order.
const SOFTMAX_MAX_GROUPS: u32 = 2048;
const INLINE_ATTENTION_MAX_POSITIONS: i32 = 4096;
const FUSED_ATTENTION_THREADS: i32 = 256;
const DECODE_SOFTMAX_THREADS: i32 = 256;
pub(super) const ROW_SUM_SOURCE: &str = include_str!("ordered_f32_sum_last.metal");

fn metal(stream: &Stream) -> Result<bool, Exception> {
    Ok(super::native_quantization::uses_metal_device(
        stream.get_device()?.get_type()?,
    ))
}

pub(super) fn supported(stream: &Stream) -> Result<bool, Exception> {
    let device = stream.get_device()?.get_type()?;
    Ok(device == DeviceType::Cpu || super::native_quantization::uses_metal_device(device))
}

pub(crate) fn ordered_row_mix_geometry(queries: i32, entries: i32, width: i32) -> bool {
    queries > 0 && (1..=128).contains(&entries) && width > 0
}

/// Ordered query, softmax and value reductions within one Metal workgroup.
pub(crate) fn mix_rows(
    values: &Array,
    queries: &Array,
    [batch, positions, entries, width]: [i32; 4],
    query_count: i32,
    scale: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    if batch == 0
        || positions == 0
        || !ordered_row_mix_geometry(query_count, entries, width)
        || !metal(stream)?
    {
        return Ok(None);
    }
    let positions_total = batch
        .checked_mul(positions)
        .ok_or_else(|| Exception::custom("ordered row mix position count overflows"))?;
    let scale = Array::from_slice(&[scale], &[1]);
    const THREADS: i32 = 128;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("ENTRIES", entries)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("QUERIES", query_count)
        .with_template_arg_int("THREADS", THREADS)
        .with_grid([THREADS, positions_total, query_count])
        .with_thread_group([THREADS, 1, 1])
        .with_output_arg([batch, positions, query_count, width], Dtype::Float32);
    thread_local! { static MIX: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    MIX.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_row_mix",
                ["values", "queries", "scale"],
                ["out"],
                include_str!("ordered_f32_row_mix.metal"),
                &scalar_tail_softmax_header(),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered row mix kernel initialized")
            .apply_one_device([values, queries, &scale], &config, stream)
            .map(Some)
    })
}

/// Position-local attention with the shared-query FP32 reduction profile.
pub(crate) fn shared_query_attention(
    queries: &Array,
    values: &Array,
    scale: f32,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let [1, 1, query_count, width] = *queries.shape() else {
        return Ok(None);
    };
    let [batch, positions, entries, value_width] = *values.shape() else {
        return Ok(None);
    };
    if !shared_query_geometry(query_count, entries, width)
        || width != value_width
        || batch == 0
        || positions == 0
        || queries.dtype() != Dtype::Float32
        || values.dtype() != Dtype::Float32
        || !metal(stream)?
    {
        return Ok(None);
    }
    let positions_total = batch
        .checked_mul(positions)
        .ok_or_else(|| Exception::custom("shared-query position count overflows"))?;
    const THREADS: i32 = 128;
    let scale = Array::from_slice(&[scale], &[1]);
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("ENTRIES", entries)
        .with_template_arg_int("QUERIES", query_count)
        .with_template_arg_int("THREADS", THREADS)
        .with_grid([THREADS, positions_total, query_count])
        .with_thread_group([THREADS, 1, 1])
        .with_output_arg([batch, positions, query_count, width], Dtype::Float32);
    thread_local! { static SHARED_QUERY: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    SHARED_QUERY.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "shared_query_f32_attention",
                ["queries", "values", "scale"],
                ["out"],
                include_str!("shared_query_f32_attention.metal"),
                super::arithmetic::metal_arithmetic_header(),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("shared-query attention kernel initialized")
            .apply_one_device([queries, values, &scale], &config, stream)
            .map(Some)
    })
}

/// Aligned vector and small-matrix shared-query reductions.
pub(crate) fn shared_query_geometry(query_count: i32, entries: i32, width: i32) -> bool {
    // The matrix profile has two full 1024-feature tiles and a short final tile.
    let supported_width = match query_count {
        1 => (1024..=4608).contains(&width),
        3 | 4 => (2176..=2560).contains(&width),
        _ => false,
    };
    supported_width && width % 128 == 0 && (1..=8).contains(&entries)
}

/// Full-key attention with the ordered score, softmax and value reductions.
pub(super) fn fused_attention(
    query: &Array,
    keys: &Array,
    transposed_values: &Array,
    mask: Option<&Array>,
    scale: f32,
    query_rows: u64,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let [batch, heads, rows, width] = *query.shape() else {
        return Ok(None);
    };
    let positions = keys.dim(2);
    let kv_heads = keys.dim(1);
    let output_width = transposed_values.dim(2);
    let decode = query_rows == 1;
    let staged_prefill = !decode
        && positions > INLINE_ATTENTION_MAX_POSITIONS
        && mask.is_some_and(|mask| mask.dtype() == Dtype::Bool);
    let max_positions = if decode || staged_prefill {
        STAGED_ATTENTION_MAX_POSITIONS
    } else {
        INLINE_ATTENTION_MAX_POSITIONS
    };
    let min_positions = if decode { 1 } else { 128 };
    if !(min_positions..=max_positions).contains(&positions)
        || query.size() == 0
        || output_width == 0
        || !metal(stream)?
    {
        return Ok(None);
    }
    let shape = [batch, heads, rows, positions];
    let (mask, mask_mode) = if let Some(mask) = mask {
        let mode = match mask.dtype() {
            Dtype::Bool => 1,
            Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16 => 2,
            _ => return Ok(None),
        };
        if mask.ndim() > 4 {
            return Ok(None);
        }
        let mut axes = [1; 4];
        axes[4 - mask.ndim()..].copy_from_slice(mask.shape());
        if axes
            .iter()
            .zip(shape)
            .any(|(&axis, size)| axis != 1 && axis != size)
        {
            return Ok(None);
        }
        (mask.reshape(&axes, stream)?, mode)
    } else {
        (query.clone(), 0)
    };
    let row_count = batch
        .checked_mul(heads)
        .and_then(|count| count.checked_mul(rows))
        .ok_or_else(|| Exception::custom("ordered attention row count overflows"))?;
    let dimensions = Array::from_slice(
        &[heads, rows, width, kv_heads, positions, output_width],
        &[6],
    );
    let scale = Array::from_slice(&[scale], &[1]);
    if decode || staged_prefill {
        let scores = metal_attention_scores(
            [query, keys, &mask, query, &dimensions, &scale],
            mask_mode,
            shape,
            row_count,
            stream,
        )?;
        if staged_prefill {
            let probabilities = softmax(&scores, stream)?;
            let lanes = ordered_f32::attention_value_lanes(query_rows) as i32;
            return attention_product(&probabilities, transposed_values, true, lanes, stream)
                .map(Some);
        }
        // Long rows share one ordered softmax across all value-column groups.
        // The inline path keeps short rows in threadgroup memory.
        let normalized = positions > INLINE_ATTENTION_MAX_POSITIONS;
        return metal_decode_values(
            [&scores, transposed_values, &dimensions],
            None,
            DecodeValues {
                output: [batch, heads, rows, output_width],
                capacity: (positions as u32).max(4).next_power_of_two() as i32,
                normalized,
                zero_sink: false,
            },
            stream,
        )
        .map(Some);
    }
    inline_attention(
        [
            query,
            keys,
            transposed_values,
            &mask,
            query,
            &dimensions,
            &scale,
        ],
        mask_mode,
        ordered_f32::attention_value_lanes(query_rows) as i32,
        AttentionTile {
            queries: 1,
            capacity: (positions as u32).next_power_of_two() as i32,
        },
        stream,
    )
    .map(Some)
}

struct AttentionTile {
    queries: i32,
    capacity: i32,
}

/// Keeps the ordered score, probability and value reductions local to a query tile.
fn inline_attention(
    [query, keys, transposed_values, mask, sinks, dimensions, scale]: [&Array; 7],
    mask_mode: i32,
    value_lanes: i32,
    tile: AttentionTile,
    stream: &Stream,
) -> Result<Array, Exception> {
    let [batch, heads, rows, _] = *query.shape() else {
        return Err(Exception::custom(
            "ordered attention expects rank-four queries",
        ));
    };
    let output_width = transposed_values.dim(2);
    let tiles = batch
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(1 + (rows - 1) / tile.queries))
        .ok_or_else(|| Exception::custom("ordered attention tile count overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("CAPACITY", tile.capacity)
        .with_template_arg_int("MASK_MODE", mask_mode)
        .with_template_arg_int("QUERY_TILE", tile.queries)
        .with_template_arg_int("THREADS", FUSED_ATTENTION_THREADS)
        .with_template_arg_int("VALUE_LANES", value_lanes)
        .with_grid([FUSED_ATTENTION_THREADS, tiles, 1])
        .with_thread_group([FUSED_ATTENTION_THREADS, 1, 1])
        .with_output_arg([batch, heads, rows, output_width], Dtype::Float32);
    let query = query.contiguous(false, stream)?;
    let keys = keys.contiguous(false, stream)?;
    let values = transposed_values.contiguous(false, stream)?;
    FUSED_ATTENTION.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_fused_attention",
                ["query", "keys", "values", "mask", "sinks", "shape", "scale"],
                ["out"],
                include_str!("ordered_f32_fused_attention.metal"),
                &scalar_tail_softmax_header(),
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered fused attention kernel initialized")
            .apply_one_device(
                [&query, &keys, &values, mask, sinks, dimensions, scale],
                &config,
                stream,
            )
    })
}

pub(super) fn relative_prefill(
    queries: &Array,
    input: &oi_kit_inference_nn::RelativeAttentionInput<'_, crate::MlxTensor>,
    sinks: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let keys = input.keys.as_array();
    let positions = keys.dim(2);
    let visible = positions.min(input.window.unwrap_or(positions));
    // When a block attends a much longer dense prefix, share both operands
    // across matrix tiles in the staged score and value products. Keep the
    // inline window for cropped keys and its absolute reduction alignment.
    let rows = queries.dim(2);
    // Up to 256 MiB each for scores and probabilities when staging is optional.
    const MAX_SCORE_ELEMENTS: usize = 64 * 1024 * 1024;
    let staged_tile = input.window.is_none()
        && input.key_offset == 0
        && positions > 1024
        && positions / 3 >= rows
        && queries.dtype() == Dtype::Float32
        && keys.dtype() == Dtype::Float32
        && input.values.as_array().dtype() == Dtype::Float32
        && attention_matrix_tile(rows, positions, queries.dim(3))
        && attention_matrix_tile(rows, input.values.as_array().dim(3), positions)
        && queries.size() / queries.dim(3) as usize <= MAX_SCORE_ELEMENTS / positions as usize;
    if staged_tile
        || rows < 4
        || positions < 128
        || !(1..=INLINE_ATTENTION_MAX_POSITIONS).contains(&visible)
        || !supports_relative_scores(input, sinks, stream)?
    {
        return Ok(None);
    }
    const VALUE_LANES: i32 = 16;
    let row_capacity = (visible as u32).next_power_of_two() as i32;
    let queries_per_tile = (INLINE_ATTENTION_MAX_POSITIONS / row_capacity).min(4);
    let leading = input.key_offset.rem_euclid(VALUE_LANES);
    let capacity = if visible == positions && leading == 0 {
        row_capacity.max(4)
    } else {
        super::relative_attention::relative_tile_span(
            positions,
            visible,
            queries_per_tile,
            VALUE_LANES,
            leading,
        )
    };
    let values = input.values.as_array().swap_axes(-1, -2, stream)?;
    let dimensions = relative_dimensions(queries, input, positions, 0);
    let scale = Array::from_slice(&[input.scale], &[1]);
    inline_attention(
        [
            queries,
            keys,
            &values,
            input.profiles.as_array(),
            sinks,
            &dimensions,
            &scale,
        ],
        3,
        VALUE_LANES,
        AttentionTile {
            queries: queries_per_tile,
            capacity,
        },
        stream,
    )
    .map(Some)
}

struct DecodeValues {
    output: [i32; 4],
    capacity: i32,
    normalized: bool,
    zero_sink: bool,
}

fn metal_decode_values(
    [scores, values, shape]: [&Array; 3],
    gate_logits: Option<&Array>,
    layout: DecodeValues,
    stream: &Stream,
) -> Result<Array, Exception> {
    let [batch, heads, rows, width] = layout.output;
    let row_count = batch
        .checked_mul(heads)
        .and_then(|count| count.checked_mul(rows))
        .ok_or_else(|| Exception::custom("ordered attention row count overflows"))?;
    let attention_rows = if layout.normalized {
        staged_softmax(
            scores,
            scores.dim(-1),
            row_count,
            DECODE_SOFTMAX_THREADS,
            layout.zero_sink,
            stream,
        )?
    } else {
        scores.clone()
    };
    let (threads, columns) = if layout.zero_sink {
        (128, 32)
    } else {
        (256, 16)
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_bool("NORMALIZED", layout.normalized)
        .with_template_arg_bool("ZERO_SINK", layout.zero_sink)
        .with_template_arg_bool("GATED", gate_logits.is_some())
        .with_template_arg_int(
            "CAPACITY",
            if layout.normalized {
                4
            } else {
                layout.capacity
            },
        )
        .with_template_arg_int("THREADS", threads)
        .with_grid([threads, row_count, (width - 1) / columns + 1])
        .with_thread_group([threads, 1, 1])
        .with_output_arg(layout.output, Dtype::Float32);
    DECODE_VALUES.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_decode_values",
                ["attention_rows", "values", "shape", "gate_logits"],
                ["out"],
                include_str!("ordered_f32_decode_values.metal"),
                &scalar_tail_softmax_header(),
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered decode value kernel initialized")
            .apply_one_device(
                [
                    &attention_rows,
                    values,
                    shape,
                    gate_logits.unwrap_or(&attention_rows),
                ],
                &config,
                stream,
            )
    })
}

/// Relative decode with an explicitly bounded, reusable score workspace.
pub(super) fn prepared_relative_decode(
    queries: &Array,
    input: &oi_kit_inference_nn::RelativeAttentionInput<'_, crate::MlxTensor>,
    sinks: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::transforms::graph_replay::{DynamicAxis, ReplayGraph};
    const BUCKET: i32 = 128;
    let keys = input.keys.as_array();
    let values = input.values.as_array();
    let positions = keys.dim(2);
    if queries.dim(2) != 1 || !supports_relative_scores(input, sinks, stream)? {
        return Ok(None);
    }
    // Keep the softmax groups and value lanes anchored to logical key positions
    // when a sliding cache drops a prefix.
    let leading = input.key_offset % 16;
    let Some(capacity) = positions
        .checked_add(leading + BUCKET - 1)
        .map(|padded| padded / BUCKET * BUCKET)
        .filter(|&capacity| capacity > 0 && capacity <= i32::MAX / 16)
    else {
        return Ok(None);
    };
    let dimensions = relative_dimensions(queries, input, capacity, leading);
    let scale = Array::from_slice(&[input.scale], &[1]);
    let profiles = input.profiles.as_array();
    let gate_logits = input.output_gate_logits.map(crate::MlxTensor::as_array);
    let key = (capacity, gate_logits.is_some());
    let bindings = [
        queries,
        keys,
        values,
        profiles,
        sinks,
        &dimensions,
        &scale,
        gate_logits.unwrap_or(queries),
    ];
    thread_local! {
        // Windowed and full-context visits can alternate at different capacities.
        static RELATIVE_DECODE: RefCell<[Option<((i32, bool), ReplayGraph)>; 2]> =
            const { RefCell::new([None, None]) };
    }
    RELATIVE_DECODE.with(|cell| {
        let slot = usize::from(input.window.is_some());
        if let Some((_, plan)) = cell.borrow()[slot]
            .as_ref()
            .filter(|(cached, _)| *cached == key)
        {
            if let Some(mut outputs) = plan.apply(&bindings, stream)? {
                return outputs
                    .pop()
                    .map(Some)
                    .ok_or_else(|| Exception::custom("prepared attention has no output"));
            }
        }
        let output_shape = [queries.dim(0), queries.dim(1), 1, values.dim(3)];
        let scores = relative_scores(
            [queries, keys, profiles, sinks, &dimensions, &scale],
            [output_shape[0], output_shape[1], 1, capacity],
            stream,
        )?;
        let output = metal_decode_values(
            [&scores, values, &dimensions],
            gate_logits,
            DecodeValues {
                output: output_shape,
                capacity,
                // Long score rows amortize a separate softmax over the value tiles.
                normalized: capacity > INLINE_ATTENTION_MAX_POSITIONS
                    || (capacity >= 1024 && output_shape[3] > 32),
                zero_sink: true,
            },
            stream,
        )?;
        if let Some(plan) = ReplayGraph::record(
            &bindings,
            &[&output],
            stream,
            &[
                "ordered_f32_attention_scores",
                "ordered_f32_simd_softmax",
                "ordered_f32_decode_values",
            ],
            &[
                DynamicAxis {
                    input: 1,
                    axis: 2,
                    maximum: capacity,
                },
                DynamicAxis {
                    input: 2,
                    axis: 2,
                    maximum: capacity,
                },
            ],
        )? {
            cell.borrow_mut()[slot] = Some((key, plan));
        }
        Ok(Some(output))
    })
}

fn relative_dimensions(
    queries: &Array,
    input: &oi_kit_inference_nn::RelativeAttentionInput<'_, crate::MlxTensor>,
    score_width: i32,
    leading: i32,
) -> Array {
    Array::from_slice(
        &[
            queries.dim(1),
            queries.dim(2),
            queries.dim(3),
            input.keys.as_array().dim(1),
            input.keys.as_array().dim(2),
            input.values.as_array().dim(3),
            input.query_offset,
            input.key_offset,
            input.window.unwrap_or(0),
            input.profiles.as_array().dim(3),
            score_width,
            leading,
        ],
        &[12],
    )
}

/// Scores causal queries against retained keys with a learned relative profile.
pub(super) fn relative_attention_scores(
    queries: &Array,
    input: &oi_kit_inference_nn::RelativeAttentionInput<'_, crate::MlxTensor>,
    sinks: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let shape = [
        queries.dim(0),
        queries.dim(1),
        queries.dim(2),
        input.keys.as_array().dim(2),
    ];
    if !supports_relative_scores(input, sinks, stream)? {
        return Ok(None);
    }
    let dimensions = relative_dimensions(queries, input, shape[3], 0);
    let scale = Array::from_slice(&[input.scale], &[1]);
    relative_scores(
        [
            queries,
            input.keys.as_array(),
            input.profiles.as_array(),
            sinks,
            &dimensions,
            &scale,
        ],
        shape,
        stream,
    )
    .map(Some)
}

fn supports_relative_scores(
    input: &oi_kit_inference_nn::RelativeAttentionInput<'_, crate::MlxTensor>,
    sinks: &Array,
    stream: &Stream,
) -> Result<bool, Exception> {
    Ok(input.profiles.as_array().dtype() == Dtype::Float32
        && sinks.dtype() == Dtype::Float32
        && metal(stream)?)
}

fn relative_scores(
    inputs: [&Array; 6],
    shape: [i32; 4],
    stream: &Stream,
) -> Result<Array, Exception> {
    let row_count = shape[0]
        .checked_mul(shape[1])
        .and_then(|count| count.checked_mul(shape[2]))
        .ok_or_else(|| Exception::custom("ordered attention row count overflows"))?;
    metal_attention_scores(inputs, 3, shape, row_count, stream)
}

// Complete tiles need no masked memory reads and keep every reduction lane live.
fn attention_matrix_tile(rows: i32, columns: i32, width: i32) -> bool {
    rows >= 32
        && rows % 8 == 0
        && columns >= 64
        && columns % 32 == 0
        && width >= 64
        && width % 16 == 0
}

fn metal_attention_scores(
    inputs: [&Array; 6],
    mask_mode: i32,
    shape: [i32; 4],
    row_count: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let tiled = inputs[0].dtype() == Dtype::Float32
        && inputs[1].dtype() == Dtype::Float32
        && shape[3] == inputs[1].dim(2)
        && attention_matrix_tile(shape[2], shape[3], inputs[0].dim(3));
    let width = shape[3]
        .checked_mul(if tiled { 4 } else { 16 })
        .ok_or_else(|| Exception::custom("ordered attention score grid width overflows"))?;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("MASK_MODE", mask_mode)
        .with_template_arg_int("WIDTH", inputs[0].dim(3))
        .with_template_arg_bool("MATRIX_TILE", tiled)
        .with_grid([width, if tiled { row_count / 8 } else { row_count }, 1])
        .with_thread_group([128, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    ATTENTION_SCORES.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_attention_scores",
                ["query", "keys", "mask", "sinks", "shape", "scale"],
                ["out"],
                include_str!("ordered_f32_attention_scores.metal"),
                concat!(
                    "#pragma clang fp contract(off)\n",
                    include_str!("ordered_f32_attention_tile.metal")
                ),
                false,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered attention score kernel initialized")
            .apply_one_device(inputs, &config, stream)
    })
}

/// Full matrix tiles accumulate their FP32 features in order. Short or
/// independently batched rows use the caller's vector dot.
pub(super) fn matrix_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let [.., rows, width] = input.shape() else {
        return Ok(None);
    };
    let (rows, width, columns) = (*rows, *width, weight.dim(0));
    if !metal(stream)? {
        #[cfg(target_vendor = "apple")]
        if stream.get_device()?.get_type()? == DeviceType::Cpu {
            return super::matrix::host_f32_projection(input, weight, false, stream).map(Some);
        }
        return Ok(None);
    }
    // Narrow output matrices need more independent workgroups.
    let tile_rows = if columns <= 128 { 8 } else { 16 };
    let grid_width = ((columns - 1) / 32 + 1)
        .checked_mul(128)
        .ok_or_else(|| Exception::custom("ordered projection grid overflows"))?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("validated projection feature axis") = columns;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("COLS", columns)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("TILE_ROWS", tile_rows)
        .with_thread_group([128, 1, 1])
        .with_grid([grid_width, (rows - 1) / tile_rows + 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    thread_local! { static TILE: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    TILE.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_matrix_tile",
                ["input", "weight"],
                ["out"],
                include_str!("ordered_f32_matrix_tile.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized FP32 matrix tile")
            .apply_one_device([input, weight], &config, stream)
            .map(Some)
    })
}

// Both operands have contiguous rows; every K/V head serves a contiguous group
// of query heads. No explicit head expansion is required.
pub(super) fn attention_product(
    left: &Array,
    right: &Array,
    values: bool,
    lanes: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let [batch, heads, rows, width] = left.shape() else {
        return Err(Exception::custom(
            "ordered product expects rank-four query rows",
        ));
    };
    let [kv_batch, kv_heads, columns, kv_width] = right.shape() else {
        return Err(Exception::custom(
            "ordered product expects rank-four state rows",
        ));
    };
    let (batch, heads, rows, width, kv_heads, columns) =
        (*batch, *heads, *rows, *width, *kv_heads, *columns);
    if *kv_batch != batch || *kv_width != width || kv_heads <= 0 || heads % kv_heads != 0 {
        return Err(Exception::custom("ordered attention dimensions differ"));
    }
    let shape = [batch, heads, rows, columns];
    let row_count = batch
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(rows))
        .ok_or_else(|| Exception::custom("ordered attention row count overflows"))?;
    if row_count == 0 || columns == 0 || width == 0 {
        return safemlx::ops::zeros_dtype(&shape, Dtype::Float32, stream);
    }
    if metal(stream)? {
        let dimensions = Array::from_slice(
            &[
                heads,
                rows,
                width,
                kv_heads,
                columns,
                lanes,
                i32::from(values),
            ],
            &[7],
        );
        let steps = if row_count == 1 && lanes == 16 && !values {
            dot_prefetch_steps(width, columns)
        } else {
            0
        };
        let tile_rows = if lanes == 16
            && attention_matrix_tile(rows, columns, width)
            && left.dtype() == Dtype::Float32
            && right.dtype() == Dtype::Float32
        {
            8
        } else if width == 16
            && lanes == 16
            && !values
            && rows >= 32
            && columns >= 32
            && left.dtype() == Dtype::Float32
            && right.dtype() == Dtype::Float32
        {
            // A sixteen-feature dot has one product per lane. One thread can
            // reuse the complete packed column across four query rows.
            4
        } else {
            1
        };
        let column_threads = if steps > 0 {
            PREFETCH_THREADS
        } else if tile_rows == 8 {
            4
        } else if tile_rows > 1 {
            1
        } else {
            lanes
        };
        let group_threads = if steps > 0 { PREFETCH_THREADS } else { 128 };
        let grid_width = columns
            .checked_mul(column_threads)
            .ok_or_else(|| Exception::custom("ordered attention grid width overflows"))?;
        let row_tiles = (row_count / rows) * (1 + (rows - 1) / tile_rows);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("PREFETCH_STEPS", steps)
            .with_template_arg_int("PREFETCH_THREADS", PREFETCH_THREADS)
            .with_template_arg_int("PREFETCH_WIDTH", if steps > 0 { width } else { 0 })
            .with_template_arg_int("TILE_ROWS", tile_rows)
            .with_grid([grid_width, row_tiles, 1])
            .with_thread_group([group_threads, 1, 1])
            .with_output_arg(shape, Dtype::Float32);
        return PRODUCT.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(product_kernel()?);
            }
            cell.borrow()
                .as_ref()
                .expect("ordered product kernel initialized")
                .apply_one_device([left, right, &dimensions], &config, stream)
        });
    }
    let left = left.contiguous(false, stream)?.into_evaluated()?;
    let right = right.contiguous(false, stream)?.into_evaluated()?;
    let left = left
        .try_as_slice::<f32>()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let right = right
        .try_as_slice::<f32>()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let (heads, rows, width, kv_heads, columns) = (
        heads as usize,
        rows as usize,
        width as usize,
        kv_heads as usize,
        columns as usize,
    );
    let output_len = (row_count as usize)
        .checked_mul(columns)
        .ok_or_else(|| Exception::custom("ordered attention output size overflows"))?;
    let mut output = vec![0.; output_len];
    use rayon::prelude::*;
    output
        .par_chunks_mut(columns)
        .with_min_len(64)
        .enumerate()
        .for_each(|(row, out)| {
            let batch = row / (heads * rows);
            let head = (row / rows % heads) / (heads / kv_heads);
            let base = (batch * kv_heads + head) * columns * width;
            let query = &left[row * width..][..width];
            for (out, key) in out.iter_mut().zip(right[base..].chunks_exact(width)) {
                *out = if lanes == 4 {
                    ordered_f32::dot::<4>(query, key, values)
                } else {
                    ordered_f32::dot::<16>(query, key, values)
                };
            }
        });
    Array::from_slice(&output, &shape).copy(stream)
}

pub(crate) fn sum_last(input: &Array, stream: &Stream) -> Result<Option<Array>, Exception> {
    if input.dtype() != Dtype::Float32 || input.ndim() == 0 || input.size() == 0 || !metal(stream)?
    {
        return Ok(None);
    }
    let width = input.dim(-1);
    let rows = i32::try_from(input.size() / width as usize)
        .map_err(|_| Exception::custom("ordered row sum count overflows"))?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("nonempty shape") = 1;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_grid([rows, 1, 1])
        .with_thread_group([64, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    thread_local! { static SUM: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    SUM.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_sum_last",
                ["input"],
                ["out"],
                "uint row = thread_position_in_grid.x; out[row] = ordered_row_sum<WIDTH, false>(input + size_t(row) * WIDTH);",
                &["#pragma clang fp contract(off)\n", ROW_SUM_SOURCE].concat(),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered row sum kernel initialized")
            .apply_one_device([input], &config, stream)
            .map(Some)
    })
}

pub(crate) fn l2_clip(
    input: &Array,
    gain: Option<&Array>,
    threshold: f32,
    epsilon: f32,
    arithmetic: oi_kit_inference_nn::L2ClipArithmetic,
    output: Dtype,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    let floating = |dtype| matches!(dtype, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16);
    if !floating(input.dtype())
        || !floating(output)
        || gain.is_some_and(|gain| {
            !floating(gain.dtype()) || gain.ndim() == 0 || !input.shape().ends_with(gain.shape())
        })
        || input.ndim() == 0
        || input.size() == 0
        || input.dim(-1) > 256
        || !metal(stream)?
    {
        return Ok(None);
    }
    let width = input.dim(-1);
    let rows = i32::try_from(input.size() / width as usize)
        .map_err(|_| Exception::custom("ordered L2 row count overflows"))?;
    let settings = Array::from_slice(&[threshold, epsilon], &[2]);
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", output)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int(
            "GAIN_ROWS",
            gain.map_or(0, |g| (g.size() / width as usize) as i32),
        )
        .with_template_arg_bool(
            "BLOCKED",
            arithmetic == oi_kit_inference_nn::L2ClipArithmetic::Blocked,
        )
        .with_template_arg_bool(
            "FOUR_LANE",
            arithmetic == oi_kit_inference_nn::L2ClipArithmetic::FourLane,
        )
        .with_grid([32, rows, 1])
        .with_thread_group([32, 1, 1])
        .with_output_arg(input.shape(), output);
    thread_local! { static CLIP: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    CLIP.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "ordered_f32_l2_clip",
                ["input", "gain", "settings"],
                ["out"],
                include_str!("ordered_f32_l2_clip.metal"),
                &["#pragma clang fp contract(off)\n", ROW_SUM_SOURCE].concat(),
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered L2 kernel initialized")
            .apply_one_device(
                [input, gain.unwrap_or(&settings), &settings],
                &config,
                stream,
            )
            .map(Some)
    })
}

pub(super) fn softmax(input: &Array, stream: &Stream) -> Result<Array, Exception> {
    map_rows(input, RowOperation::Softmax, stream)
}

pub(super) fn softmax_with_zero_sink(input: &Array, stream: &Stream) -> Result<Array, Exception> {
    map_rows(input, RowOperation::SoftmaxWithZeroSink, stream)
}

pub(super) fn silu(input: &Array, stream: &Stream) -> Result<Array, Exception> {
    map_rows(input, RowOperation::Silu, stream)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowOperation {
    Softmax,
    SoftmaxWithZeroSink,
    Silu,
}

fn map_rows(input: &Array, operation: RowOperation, stream: &Stream) -> Result<Array, Exception> {
    if input.size() == 0 || input.ndim() == 0 {
        return Ok(input.clone());
    }
    let width = input.dim(-1);
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if metal(stream)? {
        let silu = operation == RowOperation::Silu;
        let zero_sink = operation == RowOperation::SoftmaxWithZeroSink;
        let work_items = if silu {
            input.size()
        } else {
            input.size() / width as usize
        };
        let work_items = i32::try_from(work_items)
            .map_err(|_| Exception::custom("ordered work item count overflows"))?;
        if !silu && width >= SOFTMAX_MIN_WIDTH {
            return staged_softmax(
                input,
                width,
                work_items,
                SOFTMAX_SIMD_WIDTH,
                zero_sink,
                stream,
            );
        }
        let dimensions = Array::from_slice(&[width], &[1]);
        let config = CustomKernelConfig::new()
            .with_template_arg_bool("SILU", silu)
            .with_template_arg_bool("ZERO_SINK", zero_sink)
            .with_grid([work_items, 1, 1])
            .with_thread_group([64, 1, 1])
            .with_output_arg(input.shape(), Dtype::Float32);
        return ROWS.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(row_kernel()?);
            }
            cell.borrow()
                .as_ref()
                .expect("ordered row kernel initialized")
                .apply_one_device([input, &dimensions], &config, stream)
        });
    }
    let mut data = input
        .evaluated()?
        .try_to_vec::<f32>()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let apply = match operation {
        RowOperation::Silu => ordered_f32::silu,
        RowOperation::Softmax => ordered_f32::softmax,
        RowOperation::SoftmaxWithZeroSink => ordered_f32::softmax_with_zero_sink,
    };
    for row in data.chunks_exact_mut(width as usize) {
        apply(row);
    }
    Array::from_slice(&data, input.shape()).copy(stream)
}

fn staged_softmax(
    input: &Array,
    width: i32,
    rows: i32,
    threads: i32,
    zero_sink: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    // Reuse the same pipeline as the cached sequence grows.
    let capacity = (width as u32)
        .div_ceil(4)
        .min(SOFTMAX_MAX_GROUPS)
        .next_power_of_two() as i32;
    let dimensions = Array::from_slice(&[width], &[1]);
    let config = CustomKernelConfig::new()
        .with_template_arg_int("GROUP_CAPACITY", capacity)
        .with_template_arg_bool("ZERO_SINK", zero_sink)
        .with_template_arg_int("THREADS", threads)
        .with_grid([threads, rows, 1])
        .with_thread_group([threads, 1, 1])
        .with_output_arg(input.shape(), Dtype::Float32);
    SOFTMAX.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(softmax_kernel()?);
        }
        cell.borrow()
            .as_ref()
            .expect("ordered softmax kernel initialized")
            .apply_one_device([input, &dimensions], &config, stream)
    })
}

pub(super) const PREFETCH_THREADS: i32 = 64;
pub(super) const DOT_PREFETCH_SOURCE: &str = concat!(
    "#pragma clang fp contract(off)\n",
    include_str!("ordered_dot_prefetch.metal"),
);

/// Four sets of sixteen lanes prefetch segments of long dots with few outputs.
pub(super) fn dot_prefetch_steps(width: i32, columns: i32) -> i32 {
    if width < 1024 || width % PREFETCH_THREADS != 0 || columns > 256 {
        return 0;
    }
    let blocks = width / PREFETCH_THREADS;
    (1..=blocks.min(24))
        .rev()
        .find(|n| blocks % n == 0)
        .unwrap_or(1)
}

fn product_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "ordered_f32_attention_product",
        ["left", "right", "shape"],
        ["out"],
        include_str!("ordered_f32_attention_product.metal"),
        concat!(
            "#pragma clang fp contract(off)\n",
            include_str!("ordered_dot_prefetch.metal"),
            include_str!("ordered_f32_attention_tile.metal")
        ),
        true,
        false,
    )
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn row_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "ordered_f32_attention_rows",
        ["input", "shape"],
        ["out"],
        r#"
        uint width = shape[0];
        uint index = thread_position_in_grid.x;
        if (SILU) {
            uint column = index % width;
            float x = input[index];
            float e = column < (width/4)*4 ? vector_exp_f32(-x) : stable_exp_f32(-x);
            out[index] = metal::precise::divide(x, 1.0f+e);
        } else {
            size_t base = size_t(index) * width;
            float peak = ZERO_SINK ? 0.0f : -INFINITY;
            for (uint i = 0; i < width; ++i) peak = max(peak, input[base+i]);
            float high = 0.0f;
            float low = 0.0f;
            uint groups = (width + 3) / 4;
            for (uint group = 0; group < groups + uint(ZERO_SINK); ++group) {
                uint i = group * 4;
                float4 values = 0.0f;
                for (uint j = 0; j < 4 && i+j < width; ++j) {
                    values[j] = vector_exp_f32(input[base+i+j] - peak);
                    out[base+i+j] = values[j];
                }
                float mass = group == groups ? ordered_exp_f32(-peak) : softmax_mass(values);
                add_softmax_mass(mass, high, low);
            }
            float inverse = softmax_inverse(high, low);
            for (uint i = 0; i < width; ++i) out[base+i] *= inverse;
        }
        "#,
        &scalar_tail_softmax_header(),
        true,
        false,
    )
}

fn softmax_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "ordered_f32_simd_softmax",
        ["input", "shape"],
        ["out"],
        include_str!("ordered_f32_softmax.metal"),
        &scalar_tail_softmax_header(),
        true,
        false,
    )
}

fn scalar_tail_softmax_header() -> String {
    let mut header = row_arithmetic_header();
    header.push_str(super::arithmetic::ordered_sigmoid_header());
    header
}

pub(super) fn packed_gated_silu_header() -> String {
    // Suppress contraction only in the activation code, leaving the packed
    // projection body on the same arithmetic as its standalone kernel.
    format!(
        "#define OI_KIT_INFERENCE_LOCAL_EXP_CONTRACTION\n{}",
        row_arithmetic_header()
    )
}

fn row_arithmetic_header() -> String {
    [
        super::arithmetic::metal_arithmetic_header(),
        include_str!("exp_vector_f32.metal"),
        r#"
        inline float softmax_mass(float4 values) {
            return (values.x + values.y) + (values.z + values.w);
        }
        inline void add_softmax_mass(float mass, thread float& high, thread float& low) {
            float sum = high + mass;
            float split = sum - high;
            float error = (high - (sum - split)) + (mass - split) + low;
            high = sum + error;
            low = error - (high - sum);
        }
        inline float softmax_inverse(float high, float low) {
            float quotient = metal::precise::divide(1.0f, high);
            float error = fma(-quotient, high, 1.0f) - quotient * low;
            return quotient + metal::precise::divide(error, high);
        }
        "#,
    ]
    .concat()
}
