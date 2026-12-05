//! NVFP4 projection from packed matrices and expert banks with bounded tile conversion.

use std::{borrow::Cow, collections::BTreeMap};

use super::grouped::selection::RoutedColumnSum;
use oi_kit_inference_checkpoint::nvfp4::NvFp4MatrixFormat;
use oi_kit_inference_nn::LinearRowLayout;
use safemlx::{
    error::Exception,
    ops::{
        self,
        indexing::{scatter_single, TryIndexOp},
    },
    Array, Dtype, Stream,
};

pub(crate) const ROW_TILE: usize = 128;

fn error(detail: impl ToString) -> Exception {
    Exception::custom(detail.to_string())
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod metal_decode;

fn decode_tile(
    weight: &Array,
    scales: &Array,
    global: &Array,
    rows: std::ops::Range<usize>,
    outer_factor: bool,
    dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    let columns = usize::try_from(weight.dim(-1)).map_err(error)? * 8;
    let start = i32::try_from(rows.start).map_err(error)?;
    let end = i32::try_from(rows.end).map_err(error)?;
    let packed_view = weight.try_index_device((start..end, ..), stream)?;
    let scales_view = scales.try_index_device((start..end, ..), stream)?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(decoded) = metal_decode::decode(
        &packed_view,
        &scales_view,
        global,
        outer_factor,
        dtype,
        stream,
    )? {
        return Ok(decoded);
    }
    let packed = packed_view.evaluated()?;
    let scales = scales_view.evaluated()?;
    let global = global.evaluated()?;
    let words = packed.try_as_cow::<u32>().map_err(error)?;
    let bytes = if cfg!(target_endian = "little") {
        Cow::Borrowed(bytemuck::cast_slice::<u32, u8>(&words))
    } else {
        Cow::Owned(words.iter().flat_map(|w| w.to_le_bytes()).collect())
    };
    let block_scales = scales.try_as_cow::<u8>().map_err(error)?;
    let global = global.try_as_cow::<f32>().map_err(error)?;
    let format = NvFp4MatrixFormat::new(rows.len(), columns, 1).map_err(error)?;
    let limit = rows
        .len()
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| error("NVFP4 tile size overflow"))?;
    let decoded = if outer_factor {
        format.decode_amax_rows(&bytes, &block_scales, global[0], 1.0, 0..rows.len(), limit)
    } else {
        format.decode_rows(&bytes, &block_scales, &global, 0..rows.len(), limit)
    }
    .map_err(error)?;
    Array::from_slice(&decoded, &[end - start, columns as i32])
        .copy(stream)?
        .as_dtype(dtype, stream)
}

fn geometry(
    weight: &Array,
    scales: &Array,
    global: &Array,
    layout: LinearRowLayout,
) -> Result<(usize, usize, usize), Exception> {
    if weight.ndim() != 2
        || scales.ndim() != 2
        || weight.dtype() != Dtype::Uint32
        || scales.dtype() != Dtype::Uint8
        || global.dtype() != Dtype::Float32
    {
        return Err(error(
            "NVFP4 requires a U32 matrix, U8 block scales, and F32 global scales",
        ));
    }
    let rows = weight.dim(0) as usize;
    let columns = weight.dim(1) as usize * 8;
    let width = layout.rows_per_partition(rows).map_err(error)?;
    NvFp4MatrixFormat::new(rows, columns, layout.partitions()).map_err(error)?;
    if scales.shape() != [rows as i32, (columns / 16) as i32]
        || global.size() != layout.partitions()
    {
        return Err(error("NVFP4 block/global scale geometry mismatch"));
    }
    Ok((rows, columns, width))
}

/// Executes one selected matrix using at most 128 converted output rows at once.
pub(crate) fn linear(
    input: &Array,
    weight: &Array,
    scales: &Array,
    global: &Array,
    layout: LinearRowLayout,
    outer_factor: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    if weight.dtype().is_float() {
        return super::linear::dense_projection(input, weight, stream);
    }
    let (rows, columns, partition_rows) = geometry(weight, scales, global, layout)?;
    if input.ndim() == 0 || input.dim(-1) as usize != columns || !input.dtype().is_float() {
        return Err(error("NVFP4 projection input geometry or dtype mismatch"));
    }
    let globals = global.reshape(&[layout.partitions() as i32], stream)?;
    let mut tiles = Vec::new();
    let mut start = 0;
    while start < rows {
        let part = start / partition_rows;
        let end = (start + ROW_TILE).min((part + 1) * partition_rows);
        let scale = globals.try_index_device(part as i32, stream)?;
        let decoded = decode_tile(
            weight,
            scales,
            &scale,
            start..end,
            outer_factor,
            input.dtype(),
            stream,
        )?;
        let value = ops::matmul(input, decoded.transpose(stream)?, stream)?;
        // Complete before dropping the tile to bound both conversion and graph retention.
        safemlx::transforms::eval([&value])?;
        tiles.push(value);
        start = end;
    }
    ops::concatenate_axis(&tiles, -1, stream)
}

fn validate_packed_bank(
    weight: &Array,
    scales: &Array,
    global: &Array,
    [groups, outputs, columns]: [i32; 3],
    layout: LinearRowLayout,
) -> Result<(), Exception> {
    if columns <= 0
        || columns % 16 != 0
        || weight.shape() != [groups, outputs, columns / 8]
        || groups <= 0
        || outputs <= 0
        || scales.shape() != [groups, outputs, columns / 16]
        || global.shape().first() != Some(&groups)
        || global.size() != groups as usize * layout.partitions()
        || weight.dtype() != Dtype::Uint32
        || scales.dtype() != Dtype::Uint8
        || global.dtype() != Dtype::Float32
    {
        return Err(error(
            "NVFP4 selected projection weights or scales differ from declaration",
        ));
    }
    layout.rows_per_partition(outputs as usize).map_err(error)?;
    Ok(())
}

/// Retained decode table for an immutable expert scale binding.
#[derive(Debug, Clone, Default)]
pub(crate) struct BankDecoder {
    pub outer_factor: bool,
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    palette: Option<(Array, Array, bool)>,
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
impl BankDecoder {
    pub(super) fn slot_tile<'a>(
        &'a mut self,
        weight: &Array,
        scales: &'a Array,
        global: &Array,
        shape: [i32; 3],
        layout: LinearRowLayout,
        stream: &Stream,
    ) -> Result<super::matrix::NvFp4Tile<'a>, Exception> {
        validate_packed_bank(weight, scales, global, shape, layout)?;
        self.tile(scales, global, layout, stream)
    }

    fn tile<'a>(
        &'a mut self,
        scales: &'a Array,
        global: &Array,
        layout: LinearRowLayout,
        stream: &Stream,
    ) -> Result<super::matrix::NvFp4Tile<'a>, Exception> {
        Ok(super::matrix::NvFp4Tile {
            scales,
            palette: self.palette(global, stream)?,
            partitions: layout.partitions() as i32,
        })
    }

    fn palette(&mut self, global: &Array, stream: &Stream) -> Result<&Array, Exception> {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        if !self.palette.as_ref().is_some_and(|(binding, _, order)| {
            binding.graph_identity() == global.graph_identity() && *order == self.outer_factor
        }) {
            let size = i32::try_from(global.size())
                .map_err(error)?
                .checked_mul(128 * 16)
                .ok_or_else(|| error("NVFP4 table size overflow"))?;
            let config = CustomKernelConfig::new()
                .with_template_arg_bool("OUTER_LAST", self.outer_factor)
                .with_grid([size, 1, 1])
                .with_thread_group([128, 1, 1])
                .with_output_arg([size], Dtype::Uint16);
            let table = KERNEL.with(|cell| {
                if cell.borrow().is_none() {
                    *cell.borrow_mut() = Some(MetalKernel::new(
                        "nvfp4_bf16_palette",
                        ["global_scale"],
                        ["table"],
                        include_str!("nvfp4_bf16_palette.metal"),
                        "",
                        true,
                        false,
                    )?);
                }
                cell.borrow()
                    .as_ref()
                    .expect("NVFP4 palette initialized")
                    .apply_one_device([global], &config, stream)
            })?;
            self.palette = Some((global.clone(), table, self.outer_factor));
        }
        Ok(&self.palette.as_ref().expect("valid NVFP4 table").1)
    }
}

impl BankDecoder {
    /// Projects rows in sorted expert-ID order. Both the indexed and tiled paths preserve this order.
    pub(crate) fn grouped_linear(
        &mut self,
        input: Array,
        weight: &Array,
        scales: &Array,
        global: &Array,
        routes: &mut super::grouping::GroupedProjectionRows<'_>,
        source_rows: Option<&Array>,
        activation: Option<oi_kit_inference_nn::GatedProductPolicy>,
        layout: LinearRowLayout,
        sum: Option<RoutedColumnSum<'_>>,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        // Each down strip starts on a complete 16-column panel. Only the
        // final strip may be shorter, where the bank width bounds the writes.
        if sum
            .as_ref()
            .is_some_and(|sum| activation.is_some() || sum.columns <= 0 || sum.columns % 16 != 0)
        {
            return Err(error("invalid NVFP4 down-projection strip"));
        }
        let ids = routes.ids;
        let gather = || match source_rows {
            Some(rows) => input.take_axis(rows, 0, stream),
            None => Ok(input.clone()),
        };
        let finish = |output: Array| {
            let output = match activation {
                Some(policy) => {
                    let half = output.dim(1) / 2;
                    super::layers::gated_product(
                        output.try_index_device((.., ..half), stream)?,
                        output.try_index_device((.., half..), stream)?,
                        policy,
                        stream,
                    )
                }
                None => Ok(output),
            }?;
            match &sum {
                Some(sum) => super::grouped::weighted_group_sum(
                    output,
                    sum.weights,
                    sum.plan,
                    sum.weights.dim(0),
                    oi_kit_inference_nn::GroupReduction::Sum,
                    stream,
                ),
                None => Ok(output),
            }
        };
        if weight.dtype().is_float() {
            return super::grouping::grouped_matmul(
                &gather()?,
                &weight.swap_axes(-1, -2, stream)?,
                ids,
                false,
                stream,
            )
            .and_then(finish);
        }
        if weight.ndim() != 3
            || scales.ndim() != 3
            || input.ndim() != 2
            || ids.ndim() != 1
            || !source_rows.map_or(ids.dim(0) == input.dim(0), |rows| {
                rows.shape() == ids.shape() && rows.dtype() == Dtype::Int32
            })
            || global.ndim() == 0
            || global.dim(0) != weight.dim(0)
        {
            return Err(error("NVFP4 selected-bank geometry mismatch"));
        }
        let columns = input.dim(1);
        let groups = weight.dim(0);
        let outputs = weight.dim(1);
        validate_packed_bank(weight, scales, global, [groups, outputs, columns], layout)?;
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if self.outer_factor
            && input.dtype() == Dtype::Bfloat16
            && input.dim(0) > 0
            && columns % 32 == 0
            && outputs % 4 == 0
            && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
        {
            let packed = self.tile(scales, global, layout, stream)?;
            let ids = routes.validated_ids(groups, stream)?;
            let rows = ids.dim(0);
            if super::matrix::uses_expert_panel(groups, rows, columns, outputs) {
                let softcaps = activation.and_then(super::gated_arithmetic::bf16_lookup_softcaps);
                let output = super::matrix::sorted_expert_panel(
                    input,
                    weight,
                    routes,
                    Some(packed),
                    source_rows,
                    softcaps,
                    sum.as_ref(),
                    stream,
                )?;
                if sum.is_some() || softcaps.is_some() {
                    return Ok(output);
                }
                return finish(output);
            }
            return super::matrix::bf16_group_tile(
                &gather()?,
                weight,
                &ids,
                true,
                Some(packed),
                stream,
            )
            .and_then(finish);
        }
        let input = gather()?;
        let native_ids = ids.as_dtype(Dtype::Int32, stream)?;
        let evaluated_ids = native_ids.evaluated()?;
        let mut routes = BTreeMap::<i32, Vec<i32>>::new();
        for (route, id) in evaluated_ids
            .try_to_vec::<i32>()
            .map_err(error)?
            .into_iter()
            .enumerate()
        {
            if id < 0 || id >= weight.dim(0) {
                return Err(error("NVFP4 selected expert is outside the bank"));
            }
            routes
                .entry(id)
                .or_default()
                .push(i32::try_from(route).map_err(error)?);
        }
        let mut output = ops::zeros_dtype(&[input.dim(0), weight.dim(1)], input.dtype(), stream)?;
        for (group, routes) in routes {
            let indices = Array::from_slice(&routes, &[routes.len() as i32]);
            let rows = input.take_axis(&indices, 0, stream)?;
            let value = linear(
                &rows,
                &weight.try_index_device(group, stream)?,
                &scales.try_index_device(group, stream)?,
                &global.try_index_device(group, stream)?,
                layout,
                self.outer_factor,
                stream,
            )?;
            output = scatter_single(
                output,
                &indices,
                value.reshape(&[routes.len() as i32, 1, weight.dim(1)], stream)?,
                0,
                stream,
            )?;
            safemlx::transforms::eval([&output])?;
        }
        finish(output)
    }
}

/// Decodes an explicitly reserved effective parameter for inspection or editing.
pub(crate) fn dequantize(
    weight: &Array,
    scales: &Array,
    global: &Array,
    layout: LinearRowLayout,
    outer_factor: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    if weight.ndim() == 3 {
        let mut matrices = Vec::new();
        for group in 0..weight.dim(0) {
            matrices.push(dequantize(
                &weight.try_index_device(group, stream)?,
                &scales.try_index_device(group, stream)?,
                &global.try_index_device(group, stream)?,
                layout,
                outer_factor,
                stream,
            )?);
        }
        return ops::stack_axis(&matrices, 0, stream);
    }
    let (rows, _, width) = geometry(weight, scales, global, layout)?;
    let globals = global.reshape(&[layout.partitions() as i32], stream)?;
    let mut tiles = Vec::new();
    let mut start = 0;
    while start < rows {
        let part = start / width;
        let end = (start + ROW_TILE).min((part + 1) * width);
        let tile = decode_tile(
            weight,
            scales,
            &globals.try_index_device(part as i32, stream)?,
            start..end,
            outer_factor,
            Dtype::Float32,
            stream,
        )?;
        safemlx::transforms::eval([&tile])?;
        tiles.push(tile);
        start = end;
    }
    ops::concatenate_axis(&tiles, 0, stream)
}
