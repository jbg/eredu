//! Private capacity backing with immutable, independently advanceable prefixes.
#[cfg(not(feature = "cuda"))]
use crate::utils::VectorArray;
use crate::{
    error::{Exception, Result},
    ops,
    utils::guard::Guarded,
    Array, Dtype, Stream,
};
use std::{cell::Cell, rc::Rc};

#[derive(Debug)]
struct Geometry {
    shape: Vec<i32>,
    dtype: Dtype,
    bytes: usize,
}

/// An append-only native buffer. Clones share a published immutable prefix.
/// A suffix is reserved once before any native work; divergent, truncated or
/// discarded descendants copy their visible prefix into independent capacity.
/// Physical spare storage is private. No safe caller can obtain its array.
/// Native nodes are one-use and reject graph tracing/replay. Ordinary completion
/// events retain their inputs/backing, including after the buffer is dropped.
#[derive(Debug, Clone)]
pub struct PrefixAppendBuffer {
    backing: Array,
    geometry: Rc<Geometry>,
    frontier: Rc<Cell<i32>>,
    length: i32,
    axis: usize,
}
impl PrefixAppendBuffer {
    /// Creates private capacity whose initial values remain immutable.
    /// Spare capacity allocates independent storage; a full buffer may share
    /// the input because it contains no writable suffix.
    pub fn new(initial: &Array, capacity: i32, axis: i32, stream: &Stream) -> Result<Self> {
        let shape = initial.shape();
        let axis = if axis < 0 {
            shape.len() as i32 + axis
        } else {
            axis
        };
        if axis < 0 || axis >= shape.len() as i32 || capacity < shape[axis as usize] {
            return Err(Exception::custom("invalid prefix append capacity/axis"));
        }
        let length = shape[axis as usize];
        let dtype = initial.dtype();
        let mut padding = shape.to_vec();
        padding[axis as usize] = capacity - length;
        // MLX copy may share immutable storage. A full buffer has no writable
        // suffix; any future growth allocates independent spare capacity.
        let backing = if capacity == length {
            ops::copy(initial, stream)?
        } else {
            let zeros = ops::zeros_dtype(&padding, dtype, stream)?;
            ops::concatenate_axis(&[initial, &zeros], axis, stream)?
        };
        let geometry = Rc::new(Geometry {
            shape: backing.shape().to_vec(),
            dtype,
            bytes: backing.nbytes(),
        });
        Ok(Self {
            backing,
            geometry,
            frontier: Rc::new(Cell::new(length)),
            length,
            axis: axis as usize,
        })
    }
    /// Current visible extent along the append axis.
    pub fn length(&self) -> i32 {
        self.length
    }
    /// Physical reserved extent along the append axis.
    pub fn capacity(&self) -> i32 {
        self.geometry.shape[self.axis]
    }
    /// Complete private logical backing payload, including spare capacity.
    pub fn capacity_bytes(&self) -> usize {
        self.geometry.bytes
    }
    /// Unpublished payload beyond the immutable prefix, without native queries.
    pub fn spare_capacity_bytes(&self) -> usize {
        if self.capacity() == 0 {
            0
        } else {
            self.geometry.bytes / self.capacity() as usize
                * (self.capacity() - self.length) as usize
        }
    }
    /// Whether this append can reserve unused slots in the current allocation.
    pub fn can_append(&self, count: i32) -> bool {
        count >= 0
            && self.length == self.frontier.get()
            && self
                .length
                .checked_add(count)
                .is_some_and(|end| end <= self.capacity())
    }
    /// Whether the native implementation reuses existing storage for this append.
    /// CUDA retains an immutable-copy fallback even when capacity is sufficient.
    pub fn can_append_without_copy(&self, count: i32) -> bool {
        cfg!(not(feature = "cuda")) && self.can_append(count)
    }
    /// Immutable logical view; spare capacity never escapes through this API.
    pub fn prefix(&self, stream: &Stream) -> Result<Array> {
        self.view(self.length, stream)
    }
    fn view(&self, length: i32, stream: &Stream) -> Result<Array> {
        let starts = vec![0; self.geometry.shape.len()];
        let mut ends = self.geometry.shape.clone();
        ends[self.axis] = length;
        let strides = vec![1; self.geometry.shape.len()];
        // SAFETY: validated geometry and initialized vectors live for the FFI call.
        Array::try_from_op(|out| unsafe {
            safemlx_sys::mlx_slice(
                out,
                self.backing.as_ptr(),
                starts.as_ptr(),
                starts.len(),
                ends.as_ptr(),
                ends.len(),
                strides.as_ptr(),
                strides.len(),
                stream.as_ptr(),
            )
        })
    }
    /// Binds one update's private suffixes to a single native operation.
    /// Growth or a divergent frontier copies the committed prefix before
    /// reserving. All candidates share the specified queue and growth bound.
    pub fn appended<const N: usize>(
        appends: [(&Self, &Array); N],
        capacity: i32,
        stream: &Stream,
    ) -> Result<[Self; N]> {
        for (prefix, update) in appends {
            prefix.validate_append(update, capacity)?;
        }
        let mut candidates = Vec::with_capacity(N);
        #[cfg(not(feature = "cuda"))]
        let mut writes = Vec::with_capacity(N);
        for (prefix, update) in appends {
            let count = update.shape()[prefix.axis];
            if count == 0 {
                candidates.push(prefix.clone());
                continue;
            }
            let mut candidate = if prefix.can_append(count) {
                prefix.clone()
            } else {
                let required = prefix.length + count;
                if capacity < required {
                    return Err(Exception::custom(
                        "prefix append capacity below required extent",
                    ));
                }
                Self::new(
                    &prefix.prefix(stream)?,
                    capacity,
                    prefix.axis as i32,
                    stream,
                )?
            };
            #[cfg(feature = "cuda")]
            {
                // CUDA host copies may read the entire allocation.
                let combined = ops::concatenate_axis(
                    &[&candidate.prefix(stream)?, update],
                    candidate.axis as i32,
                    stream,
                )?;
                candidate = Self::new(
                    &combined,
                    candidate.capacity(),
                    candidate.axis as i32,
                    stream,
                )?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                let start = candidate.length;
                candidate.length = start + count;
                // Consume the suffix even if construction, submission, or
                // completion fails. Another descendant uses independent backing.
                candidate.frontier.set(candidate.length);
                writes.push((candidates.len(), update, start));
            }
            candidates.push(candidate);
        }
        #[cfg(not(feature = "cuda"))]
        if !writes.is_empty() {
            let axes: Vec<_> = writes
                .iter()
                .map(|(i, _, _)| candidates[*i].axis as i32)
                .collect();
            let starts: Vec<_> = writes.iter().map(|(_, _, start)| *start).collect();
            let inputs = VectorArray::try_from_iter(
                writes
                    .iter()
                    .flat_map(|(i, update, _)| [&candidates[*i].backing, *update]),
            )?;
            // SAFETY: Each suffix was reserved exactly once above. The backing
            // array and its spare capacity stay private to this wrapper.
            let outputs = VectorArray::try_from_op(|out| unsafe {
                safemlx_sys::_mlx_prefix_append_group(
                    out,
                    inputs.as_ptr(),
                    axes.as_ptr(),
                    starts.as_ptr(),
                    writes.len(),
                    stream.as_ptr(),
                )
            })?
            .try_into_values::<Vec<_>>()?;
            if outputs.len() != writes.len() {
                return Err(Exception::custom("prefix append result count differs"));
            }
            for ((i, _, _), backing) in writes.into_iter().zip(outputs) {
                candidates[i].backing = backing;
            }
        }
        candidates
            .try_into()
            .map_err(|_| Exception::custom("prefix candidate count differs"))
    }

    fn validate_append(&self, update: &Array, capacity: i32) -> Result<()> {
        let shape = update.shape();
        if shape.len() != self.geometry.shape.len()
            || update.dtype() != self.geometry.dtype
            || shape
                .iter()
                .zip(&self.geometry.shape)
                .enumerate()
                .any(|(i, (a, b))| i != self.axis && a != b)
        {
            return Err(Exception::custom("prefix append geometry/dtype differs"));
        }
        let count = shape[self.axis];
        let end = self
            .length
            .checked_add(count)
            .ok_or_else(|| Exception::custom("prefix append overflow"))?;
        if count != 0 && !self.can_append(count) && capacity < end {
            return Err(Exception::custom(
                "prefix append capacity below required extent",
            ));
        }
        Ok(())
    }
    /// Produces an older immutable prefix. Its next append diverges and copies.
    pub fn truncated(&self, length: i32) -> Result<Self> {
        if length < 0 || length > self.length {
            return Err(Exception::custom("invalid prefix truncation"));
        }
        Ok(Self {
            length,
            ..self.clone()
        })
    }
}
