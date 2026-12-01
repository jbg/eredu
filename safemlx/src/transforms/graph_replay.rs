//! Prepared execution for a fixed-shape native Metal graph region.

use std::{
    cell::Cell,
    ffi::{c_void, CString},
    ptr::NonNull,
};

use crate::{
    error::Result,
    utils::{guard::Guarded, runtime_lock, VectorArray},
    Array, Stream,
};

/// Native fixed-shape replay events on the calling thread.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayActivity {
    /// Regions successfully recorded by MLX.
    pub recordings: u64,
    /// Applications whose bindings matched and produced replay outputs.
    pub hits: u64,
    /// Applications that declined incompatible bindings.
    pub misses: u64,
    /// Total operations bound by successful replay.
    pub replayed_operations: u64,
    /// Prepared regions whose operations were encoded on the calling thread.
    pub encoded_regions: u64,
    /// Cumulative bytes allocated for new private scratch arenas.
    pub scratch_allocated_bytes: u64,
    /// Heuristic Metal commits deferred to a compatible prepared consumer.
    pub join_commit_deferrals: u64,
}

thread_local! {
    static ACTIVITY: Cell<ReplayActivity> = const { Cell::new(ReplayActivity {
        recordings: 0, hits: 0, misses: 0, replayed_operations: 0,
        encoded_regions: 0, scratch_allocated_bytes: 0, join_commit_deferrals: 0,
    }) };
}

/// Reads native replay activity without materializing or submitting work.
pub fn replay_activity() -> ReplayActivity {
    let mut activity = ACTIVITY.get();
    // SAFETY: All output pointers refer to live, distinct u64 values.
    unsafe {
        safemlx_sys::mlx_prepared_metal_region_activity(
            &mut activity.encoded_regions,
            &mut activity.scratch_allocated_bytes,
            &mut activity.join_commit_deferrals,
        );
    }
    activity
}

/// Reports whether native prepared Metal regions are included in this build.
pub fn is_available() -> bool {
    // SAFETY: Queries build-time support without accessing a native object.
    unsafe { safemlx_sys::mlx_prepared_metal_regions_available() }
}

impl ReplayActivity {
    /// Returns the activity since an earlier snapshot on the same thread.
    pub fn since(self, before: Self) -> Self {
        Self {
            recordings: self.recordings.saturating_sub(before.recordings),
            hits: self.hits.saturating_sub(before.hits),
            misses: self.misses.saturating_sub(before.misses),
            replayed_operations: self
                .replayed_operations
                .saturating_sub(before.replayed_operations),
            encoded_regions: self.encoded_regions.saturating_sub(before.encoded_regions),
            scratch_allocated_bytes: self
                .scratch_allocated_bytes
                .saturating_sub(before.scratch_allocated_bytes),
            join_commit_deferrals: self
                .join_commit_deferrals
                .saturating_sub(before.join_commit_deferrals),
        }
    }
}

/// Bounded description of a pure Metal region and its private scratch layout.
#[derive(Debug)]
pub struct ReplayGraph {
    tape: NonNull<c_void>,
    operations: u64,
}

// SAFETY: the native plan owns its operation descriptors and constants.
// Its scratch is private and bound to the original Metal stream.
unsafe impl Send for ReplayGraph {}
// SAFETY: binding only reads the plan. Scratch initialization is synchronized and
// the Metal encoder orders accesses to it on the bound stream.
unsafe impl Sync for ReplayGraph {}

/// One input dimension that can vary without changing a prepared kernel's
/// grid, output geometry, or storage layout for intermediate tensors.
#[derive(Debug, Clone, Copy)]
pub struct DynamicAxis {
    /// Index of the input binding.
    pub input: usize,
    /// Axis of that input's tensor.
    pub axis: usize,
    /// Largest admitted logical extent.
    pub maximum: i32,
}

impl ReplayGraph {
    /// Records a region whose changing inputs are explicit. The caller
    /// certifies that the named custom kernels only write declared outputs.
    /// Consumers of a dynamic binding must use its live shape metadata and
    /// keep launch and output geometry fixed for its admitted extents.
    pub fn record(
        inputs: &[&Array],
        outputs: &[&Array],
        stream: &Stream,
        replayable_kernels: &[&str],
        dynamic_axes: &[DynamicAxis],
    ) -> Result<Option<Self>> {
        let mut axes = Vec::new();
        let mut maxima = Vec::new();
        if !dynamic_axes.is_empty() {
            axes.resize(inputs.len(), -1);
            maxima.resize(inputs.len(), 0);
            for &DynamicAxis {
                input,
                axis,
                maximum,
            } in dynamic_axes
            {
                if input >= inputs.len() || axis >= inputs[input].ndim() || axes[input] >= 0 {
                    return Err(crate::error::Exception::custom(
                        "invalid prepared region dynamic binding",
                    ));
                }
                axes[input] = i32::try_from(axis)
                    .map_err(|error| crate::error::Exception::custom(error.to_string()))?;
                maxima[input] = maximum;
            }
        }
        let names = replayable_kernels
            .iter()
            .map(|&name| {
                CString::new(name)
                    .map_err(|error| crate::error::Exception::custom(error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let name_ptrs: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
        let _guard = runtime_lock::enter_for_metadata();
        let inputs = VectorArray::try_from_iter(inputs.iter().copied())?;
        let outputs = VectorArray::try_from_iter(outputs.iter().copied())?;
        let mut result = std::ptr::null_mut();
        // SAFETY: the handles and writable out pointer stay live for the call.
        <()>::try_from_op(|_| unsafe {
            safemlx_sys::mlx_record_fixed_shape_graph(
                &mut result,
                inputs.as_ptr(),
                outputs.as_ptr(),
                stream.as_ptr(),
                name_ptrs.as_ptr(),
                name_ptrs.len(),
                if axes.is_empty() {
                    std::ptr::null()
                } else {
                    axes.as_ptr()
                },
                if maxima.is_empty() {
                    std::ptr::null()
                } else {
                    maxima.as_ptr()
                },
            )
        })?;
        Ok(NonNull::new(result).map(|tape| {
            // SAFETY: A successful recording transfers a live immutable tape.
            let operations =
                unsafe { safemlx_sys::mlx_fixed_shape_graph_operations(tape.as_ptr()) };
            let mut activity = ACTIVITY.get();
            activity.recordings = activity.recordings.saturating_add(1);
            ACTIVITY.set(activity);
            Self {
                tape,
                operations: operations as u64,
            }
        }))
    }

    /// Binds one lazy native region invocation, or declines incompatible inputs.
    pub fn apply(&self, inputs: &[&Array], stream: &Stream) -> Result<Option<Vec<Array>>> {
        let _guard = runtime_lock::enter_for_metadata();
        let inputs = VectorArray::try_from_iter(inputs.iter().copied())?;
        let mut matched = false;
        // SAFETY: the tape and its input handles stay live, and native code writes
        // only the initialized output vector and the borrowed match flag.
        let output = VectorArray::try_from_op(|result| unsafe {
            safemlx_sys::mlx_apply_fixed_shape_graph(
                result,
                &mut matched,
                self.tape.as_ptr(),
                inputs.as_ptr(),
                stream.as_ptr(),
            )
        })?;
        let mut activity = ACTIVITY.get();
        if matched {
            let values = output.try_into_values()?;
            activity.hits = activity.hits.saturating_add(1);
            activity.replayed_operations =
                activity.replayed_operations.saturating_add(self.operations);
            ACTIVITY.set(activity);
            Ok(Some(values))
        } else {
            activity.misses = activity.misses.saturating_add(1);
            ACTIVITY.set(activity);
            Ok(None)
        }
    }
}

impl Drop for ReplayGraph {
    fn drop(&mut self) {
        let _guard = runtime_lock::enter_for_metadata();
        // SAFETY: this handle uniquely owns the tape.
        unsafe { safemlx_sys::mlx_free_fixed_shape_graph(self.tape.as_ptr()) };
    }
}
