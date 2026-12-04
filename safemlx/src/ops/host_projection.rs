//! Bounded host compatibility operations.
use crate::error::{Exception, Result};

#[cfg(target_vendor = "apple")]
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line([f32; 16]);
#[cfg(target_vendor = "apple")]
fn padded_lines(values: &[f32]) -> impl Iterator<Item = Line> + '_ {
    values.chunks(16).map(|chunk| {
        let mut line = Line([0.0; 16]);
        line.0[..chunk.len()].copy_from_slice(chunk);
        line
    })
}

#[cfg(target_vendor = "apple")]
enum AlignedOperand<'a> {
    Borrowed(&'a [f32]),
    Packed(Vec<Line>),
}

#[cfg(target_vendor = "apple")]
impl<'a> AlignedOperand<'a> {
    fn contiguous(values: &'a [f32]) -> Self {
        if (values.as_ptr() as usize).is_multiple_of(align_of::<Line>()) {
            Self::Borrowed(values)
        } else {
            Self::Packed(padded_lines(values).collect())
        }
    }

    fn as_ptr(&self) -> *const f32 {
        match self {
            Self::Borrowed(values) => values.as_ptr(),
            Self::Packed(lines) => lines.as_ptr().cast(),
        }
    }
}

/// FP32 matrix projection with 64-byte-aligned BLAS operands.
///
/// Accelerate's one-row dot reduction depends on the input address alignment.
/// Keeping both operands aligned gives a stable reduction independently of the
/// tensor allocator. This operation owns only the selected projection's buffers.
#[cfg(target_vendor = "apple")]
pub fn aligned_f32_projection(
    input: &[f32],
    weight: &[f32],
    width: usize,
    independent_rows: bool,
) -> Result<Vec<f32>> {
    let invalid = || Exception::custom("invalid aligned FP32 projection geometry");
    if width == 0
        || input.is_empty()
        || weight.is_empty()
        || !input.len().is_multiple_of(width)
        || !weight.len().is_multiple_of(width)
    {
        return Err(invalid());
    }
    let rows = i32::try_from(input.len() / width).map_err(|_| invalid())?;
    let outputs = i32::try_from(weight.len() / width).map_err(|_| invalid())?;
    let width = i32::try_from(width).map_err(|_| invalid())?;
    let count = (rows as usize)
        .checked_mul(outputs as usize)
        .ok_or_else(invalid)?;
    let width_usize = width as usize;
    let input_stride = if independent_rows {
        width_usize.next_multiple_of(16)
    } else {
        width_usize
    };
    let left = if input_stride == width_usize || rows == 1 {
        AlignedOperand::contiguous(input)
    } else {
        let mut lines = Vec::with_capacity(rows as usize * width_usize.div_ceil(16));
        for row in input.chunks_exact(width_usize) {
            lines.extend(padded_lines(row));
        }
        AlignedOperand::Packed(lines)
    };
    let right = AlignedOperand::contiguous(weight);
    let mut output = vec![0.0; count];
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            layout: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
    let rows_per_product = if independent_rows { 1 } else { rows };
    for row in (0..rows as usize).step_by(rows_per_product as usize) {
        // SAFETY: Each checked row range lies within the aligned input
        // and disjoint output buffers. SGEMM is synchronous.
        unsafe {
            cblas_sgemm(
                101,
                111,
                112,
                rows_per_product,
                outputs,
                width,
                1.0,
                left.as_ptr().add(row * input_stride),
                width,
                right.as_ptr(),
                width,
                0.0,
                output.as_mut_ptr().add(row * outputs as usize),
                outputs,
            );
        }
    }
    Ok(output)
}

#[cfg(target_vendor = "apple")]
struct AlignedScores {
    storage: Vec<f32>,
    start: usize,
}

#[cfg(target_vendor = "apple")]
impl AsRef<[f32]> for AlignedScores {
    fn as_ref(&self) -> &[f32] {
        &self.storage[self.start..]
    }
}

/// Forms FP32 scores between a shared set of queries and batches of key rows.
/// The returned slice is the aligned SGEMM destination, in batch, query, key order.
#[cfg(target_vendor = "apple")]
pub fn aligned_f32_query_scores(
    queries: &[f32],
    keys: &[f32],
    width: usize,
    key_rows: usize,
) -> Result<impl AsRef<[f32]>> {
    let invalid = || Exception::custom("invalid aligned FP32 query score geometry");
    let key_span = width
        .checked_mul(key_rows)
        .filter(|&span| span != 0)
        .ok_or_else(invalid)?;
    if queries.is_empty()
        || !queries.len().is_multiple_of(width)
        || keys.is_empty()
        || !keys.len().is_multiple_of(key_span)
    {
        return Err(invalid());
    }
    let query_rows = queries.len() / width;
    let count = (keys.len() / width)
        .checked_mul(query_rows)
        .ok_or_else(invalid)?;
    let m = i32::try_from(key_rows).map_err(|_| invalid())?;
    let n = i32::try_from(query_rows).map_err(|_| invalid())?;
    let k = i32::try_from(width).map_err(|_| invalid())?;
    let queries = AlignedOperand::contiguous(queries);
    let keys = AlignedOperand::contiguous(keys);
    // Keep the aligned BLAS destination as the returned score storage.
    let padding = align_of::<Line>() / size_of::<f32>() - 1;
    let mut storage = vec![0.0f32; count.checked_add(padding).ok_or_else(invalid)?];
    let start = storage.as_ptr().align_offset(align_of::<Line>());
    storage.truncate(start + count);
    let out = &mut storage[start..];
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn sgemm_(
            transpose_a: *const u8,
            transpose_b: *const u8,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *const f32,
            ldb: *const i32,
            beta: *const f32,
            c: *mut f32,
            ldc: *const i32,
        );
    }
    for batch in 0..count / (query_rows * key_rows) {
        let key_offset = batch * key_span;
        let output_offset = batch * query_rows * key_rows;
        // SAFETY: The checked geometry bounds all three column-major views
        // within the aligned inputs and disjoint output. SGEMM is synchronous.
        unsafe {
            sgemm_(
                &b'T',
                &b'N',
                &m,
                &n,
                &k,
                &1.0,
                keys.as_ptr().add(key_offset),
                &k,
                queries.as_ptr(),
                &k,
                &0.0,
                out.as_mut_ptr().add(output_offset),
                &m,
            );
        }
    }
    Ok(AlignedScores { storage, start })
}
