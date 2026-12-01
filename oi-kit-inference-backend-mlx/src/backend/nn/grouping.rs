//! Device-side grouped-selection helpers.

use safemlx::{
    error::{Exception, Result},
    ops::{argsort, gather_mm, indexing::take_axis},
    Array, Dtype, Stream,
};

/// Base workspace for sorted expert projections before any additional prefill grant.
pub(super) const GROUPED_PREFILL_WORK_BYTES: usize = 64 << 20;

/// Device-side selection plan for grouped execution.
///
/// The plan is produced by sorting flattened group/group ids. `selection_indices` maps every sorted
/// selection back to its original flattened selection position. For top-k selection,
/// `token_indices` identifies the source token for each selection.
#[derive(Debug)]
pub struct GroupedSelectionPlan {
    /// Group or group id for each sorted selection.
    pub sorted_group_ids: Array,
    /// Original flattened selection index for each sorted selection.
    pub selection_indices: Array,
    /// Source row for each sorted selection.
    pub token_indices: Array,
}

/// Sort flattened group ids on-device and return indices useful for grouped kernels.
///
/// `group_ids` can be 1-D (`[selections]`) or 2-D (`[tokens, slots]`). The returned
/// `sorted_group_ids` are suitable for `grouped_matmul(..., sorted_indices = true)`, while
/// `token_indices` can be used to gather source rows and later reduce grouped outputs back to
/// tokens with [`segment_sum_by_index`].
pub fn group_by_id(
    group_ids: impl AsRef<Array>,
    stream: impl AsRef<Stream>,
) -> Result<GroupedSelectionPlan> {
    let stream = stream.as_ref();
    let group_ids = group_ids.as_ref();
    let top_k = if group_ids.ndim() >= 2 {
        group_ids.dim(-1)
    } else {
        1
    };
    let flat_group_ids = group_ids
        .reshape(&[-1], stream)?
        .as_dtype(Dtype::Int32, stream)?;
    let order = argsort(&flat_group_ids, stream)?;
    plan_from_order(&flat_group_ids, order, top_k, stream)
}

fn plan_from_order(
    flat_group_ids: &Array,
    order: Array,
    top_k: i32,
    stream: &Stream,
) -> Result<GroupedSelectionPlan> {
    let sorted_group_ids = flat_group_ids.take(&order, stream)?;
    let selection_indices = order.as_dtype(Dtype::Int32, stream)?;
    let token_indices = selection_indices.floor_divide(Array::from_int(top_k), stream)?;

    Ok(GroupedSelectionPlan {
        sorted_group_ids,
        selection_indices,
        token_indices,
    })
}

/// Sort several token windows in one batched device operation. Indices stay
/// local to each window for both the indexed projection and the slot reduction.
pub(super) fn plan_selection_windows(
    group_ids: &Array,
    window: i32,
    stream: &Stream,
) -> Result<Vec<GroupedSelectionPlan>> {
    use safemlx::ops::{argsort_axis, concatenate_axis, full, indexing::TryIndexOp, minimum};
    let tokens = group_ids.dim(0);
    let slots = group_ids.dim(1);
    if tokens <= window {
        return Ok(vec![group_by_id(group_ids, stream)?]);
    }
    let domains = 1 + (tokens - 1) / window;
    let rows = window
        .checked_mul(slots)
        .ok_or_else(|| Exception::custom("route window overflow"))?;
    let flat = group_ids
        .reshape(&[-1], stream)?
        .as_dtype(Dtype::Int32, stream)?;
    let tail = tokens % window;
    let keys = if tail == 0 {
        flat.clone()
    } else {
        // Reserve the final sort key for padding even if the caller supplied
        // an invalid maximum ID. The projection still validates the original ID.
        let bounded = minimum(&flat, Array::from_int(i32::MAX - 1), stream)?;
        let padding = full::<i32>(
            &[(window - tail) * slots],
            Array::from_int(i32::MAX),
            stream,
        )?;
        concatenate_axis(&[bounded, padding], 0, stream)?
    };
    let orders = argsort_axis(keys.reshape(&[domains, rows], stream)?, 1, stream)?;
    (0..domains)
        .map(|domain| {
            let start = domain * window;
            let count = window.min(tokens - start) * slots;
            let ids = flat.try_index_device(start * slots..start * slots + count, stream)?;
            let order = orders.try_index_device((domain, ..count), stream)?;
            plan_from_order(&ids, order, slots, stream)
        })
        .collect()
}

/// Matrix multiplication for rows assigned to variable-sized groups.
///
/// `inputs` has shape `[selections, in_dim]`, `weights` has shape
/// `[num_groups, in_dim, out_dim]`, and `group_ids` has shape `[selections]`. When `group_ids` are
/// already sorted, pass `sorted_indices = true` to allow kernels to reuse weights across rows.
pub fn grouped_matmul(
    inputs: impl AsRef<Array>,
    weights: impl AsRef<Array>,
    group_ids: impl AsRef<Array>,
    sorted_indices: bool,
    stream: impl AsRef<Stream>,
) -> Result<Array> {
    let stream = stream.as_ref();
    let inputs = inputs.as_ref();
    let weights = weights.as_ref();
    let group_ids = group_ids.as_ref();
    let device = stream.get_device()?.get_type()?;
    if device == safemlx::DeviceType::Cpu
        && matches!(inputs.dtype(), Dtype::Bfloat16 | Dtype::Float16)
    {
        return grouped_matmul_cpu(inputs, weights, group_ids, stream);
    }
    if let Some(output) = super::matrix::bf16_row_projection(
        inputs,
        &weights.swap_axes(-1, -2, stream)?,
        Some((group_ids, sorted_indices)),
        stream,
    )? {
        return Ok(output);
    }
    let selections = inputs.dim(0);
    let in_dim = inputs.dim(-1);
    let out_dim = weights.dim(-1);
    let inputs = inputs.reshape(&[selections, 1, in_dim], stream)?;
    gather_mm(
        &inputs,
        weights,
        None::<&Array>,
        group_ids,
        sorted_indices,
        stream,
    )?
    .reshape(&[selections, out_dim], stream)
}

/// Sorted rows shared by the projections of one grouped batch.
pub(crate) struct GroupedProjectionRows<'a> {
    pub(super) ids: &'a Array,
    pub(super) funded_panel: bool,
    tiles: Option<((i32, i32), Array)>,
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    validated: Option<(i32, Array)>,
}

impl<'a> GroupedProjectionRows<'a> {
    pub(crate) fn new(sorted_ids: &'a Array) -> Self {
        Self {
            ids: sorted_ids,
            funded_panel: false,
            tiles: None,
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            validated: None,
        }
    }
    pub(super) fn tiles(&mut self, banks: i32, rows: i32, stream: &Stream) -> Result<Array> {
        let key = (banks, rows);
        if let Some((old, tiles)) = &self.tiles {
            if *old == key {
                return Ok(tiles.clone());
            }
        }
        let ids = self.ids.as_dtype(Dtype::Int32, stream)?;
        let tiles = plan_group_tiles(&ids, banks, rows, stream)?;
        self.tiles = Some((key, tiles.clone()));
        Ok(tiles)
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    pub(super) fn validated_ids(&mut self, banks: i32, stream: &Stream) -> Result<Array> {
        if let Some((old, ids)) = &self.validated {
            if *old == banks {
                return Ok(ids.clone());
            }
        }
        let ids =
            super::matrix::validate_projection_groups(self.ids, self.ids.dim(0), banks, stream)?;
        self.validated = Some((banks, ids.clone()));
        Ok(ids)
    }
}

/// Builds device descriptors for tiles of consecutive rows of each sorted group.
pub(crate) fn plan_group_tiles(
    group_ids: &Array,
    matrix_count: i32,
    tile_rows: i32,
    stream: &Stream,
) -> Result<Array> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static GROUP_PLAN: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let rows = group_ids.dim(0);
    let bins = matrix_count + 2;
    // ceil(n / TILE_ROWS) uses at most TILE_ROWS - 1 units of padding
    // for each nonempty run.
    let capacity = i32::try_from(
        (i64::from(rows) + i64::from(rows.min(bins)) * i64::from(tile_rows - 1))
            / i64::from(tile_rows),
    )
    .map_err(|_| Exception::custom("group tile count overflows"))?;
    const THREADS: i32 = 128;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("BINS", bins)
        .with_template_arg_int("CAPACITY", capacity)
        .with_template_arg_int("THREADS", THREADS)
        .with_template_arg_int("TILE_ROWS", tile_rows)
        .with_grid([THREADS, 1, 1])
        .with_thread_group([THREADS, 1, 1])
        .with_output_arg([capacity + 1, 3], Dtype::Int32);
    GROUP_PLAN.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "group_tiles",
                ["group_ids"],
                ["tiles"],
                include_str!("group_tiles.metal"),
                r#"
                inline int group_lower_bound(const device int* ids, int length, int group) {
                    int start = 0;
                    int end = length;
                    while (start < end) {
                        int middle = start + (end - start) / 2;
                        if (ids[middle] < group) start = middle + 1;
                        else end = middle;
                    }
                    return start;
                }
                "#,
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("initialized group tile planner")
            .apply_one_device([group_ids], &config, stream)
    })
}

// CPU GatherMM accepts F32 only. Ordinary CPU matmul supports reduced precision;
// execute contiguous runs against views of each selected matrix, avoiding an
// expanded selection-sized weight tensor or a widened copy of the whole bank.
fn grouped_matmul_cpu(
    inputs: &Array,
    weights: &Array,
    ids: &Array,
    stream: &Stream,
) -> Result<Array> {
    use safemlx::ops::indexing::TryIndexOp;
    if inputs.ndim() != 2
        || weights.ndim() != 3
        || ids.ndim() != 1
        || ids.dim(0) != inputs.dim(0)
        || inputs.dim(1) != weights.dim(1)
        || inputs.dtype() != weights.dtype()
        || !matches!(
            ids.dtype(),
            Dtype::Int32 | Dtype::Uint32 | Dtype::Int64 | Dtype::Uint64
        )
    {
        return Err(safemlx::error::Exception::custom(
            "invalid grouped matrix multiplication geometry or dtype",
        ));
    }
    if inputs.dim(0) == 0 {
        return safemlx::ops::zeros_dtype(&[0, weights.dim(2)], inputs.dtype(), stream);
    }
    let valid = ids
        .ge(Array::from_int(0), stream)?
        .logical_and(ids.lt(Array::from_int(weights.dim(0)), stream)?, stream)?;
    if !valid.all(None, stream)?.try_item::<bool>(stream)? {
        return Err(safemlx::error::Exception::custom(
            "grouped matrix index is outside the bank",
        ));
    }
    let ids = ids.as_dtype(Dtype::Int32, stream)?.into_evaluated()?;
    let ids = ids.as_slice::<i32>();
    let mut products = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let mut end = start + 1;
        while end < ids.len() && ids[end] == ids[start] {
            end += 1;
        }
        let rows = inputs.try_index_device((start as i32..end as i32, ..), stream)?;
        // Integer advanced indexing materializes the transposed matrix in
        // column order. A unit slice retains the resident bank's strides and
        // avoids an extra expert-sized copy.
        let matrix = weights
            .try_index_device((ids[start]..ids[start] + 1, .., ..), stream)?
            .squeeze_axes(&[0], stream)?;
        products.push(rows.matmul(&matrix, stream)?);
        start = end;
    }
    safemlx::ops::concatenate_axis(&products, 0, stream)
}

/// Gather source rows according to a selection plan.
pub fn gather_grouped_rows(
    rows: impl AsRef<Array>,
    plan: &GroupedSelectionPlan,
    stream: impl AsRef<Stream>,
) -> Result<Array> {
    take_axis(rows, &plan.token_indices, 0, stream)
}

/// Gather flattened per-selection values according to a selection plan.
///
/// This is useful for top-k selection weights with shape `[tokens, top_k]`.
pub fn gather_selection_values(
    values: impl AsRef<Array>,
    plan: &GroupedSelectionPlan,
    stream: impl AsRef<Stream>,
) -> Result<Array> {
    values
        .as_ref()
        .reshape(&[-1], stream.as_ref())?
        .take(&plan.selection_indices, stream)
}

/// Build a sorted top-k selection plan from `[tokens, top_k]` group ids.
pub fn topk_group_plan(
    group_indices: impl AsRef<Array>,
    stream: impl AsRef<Stream>,
) -> Result<GroupedSelectionPlan> {
    group_by_id(group_indices, stream)
}
