//! Exact row-local MXFP8 weight decoding without native tensors.

use std::ops::Range;

const BLOCK_COLUMNS: usize = 32;

// Nonfinite encodings propagate through scaling to the same per-column check as overflow.
static E4M3FN: [f32; 256] = {
    let mut values = [f32::NAN; 256];
    let mut i = 0;
    while i < values.len() {
        if let Some(value) = decode_e4m3fn(i as u8) {
            values[i] = value;
        }
        i += 1;
    }
    values
};

/// A row-major E4M3FN matrix with one E8M0 scale byte per 32 columns.
///
/// For a bank of experts, each expert is an independent matrix with the same
/// geometry. The caller can select one expert before decoding its rows.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub struct MxFp8MatrixFormat {
    rows: usize,
    columns: usize,
}

/// Failure before or during bounded MXFP8 decoding.
#[derive(Debug, Clone, thiserror::Error, Eq, PartialEq)]
pub enum MxFp8Error {
    /// The matrix, selected rows or companion lengths disagree.
    #[error("invalid MXFP8 matrix geometry")]
    Geometry,
    /// The encoded value, scale byte or decoded result is nonfinite.
    #[error("nonfinite MXFP8 value at output row {row}, input column {column}")]
    NonFinite {
        /// Logical output row.
        row: usize,
        /// Logical input column.
        column: usize,
    },
    /// The selected output exceeds the caller's byte budget.
    #[error("MXFP8 decoding needs {required} bytes, exceeding limit {limit}")]
    Budget {
        /// Exact F32 output size.
        required: usize,
        /// Caller's conversion budget.
        limit: usize,
    },
}

impl MxFp8MatrixFormat {
    /// Validates the logical matrix geometry without accessing its payload.
    pub fn new(rows: usize, columns: usize) -> Result<Self, MxFp8Error> {
        if rows == 0
            || columns == 0
            || !columns.is_multiple_of(BLOCK_COLUMNS)
            || rows.checked_mul(columns).is_none()
        {
            return Err(MxFp8Error::Geometry);
        }
        Ok(Self { rows, columns })
    }

    /// Exact shape of byte-sized E4M3FN weights.
    pub const fn weight_shape(self) -> [usize; 2] {
        [self.rows, self.columns]
    }

    /// Exact shape of the byte-sized scale companion.
    pub const fn scale_shape(self) -> [usize; 2] {
        [self.rows, self.columns / BLOCK_COLUMNS]
    }

    /// Widens the selected contiguous rows into F32 within an explicit budget.
    /// The weight and scale inputs remain borrowed.
    pub fn decode_rows(
        self,
        weights: &[u8],
        scales: &[u8],
        rows: Range<usize>,
        output_byte_limit: usize,
    ) -> Result<Vec<f32>, MxFp8Error> {
        self.decode_rows_as(
            weights,
            scales,
            rows,
            output_byte_limit,
            std::convert::identity,
        )
    }

    pub(crate) fn decode_rows_as<T>(
        self,
        weights: &[u8],
        scales: &[u8],
        rows: Range<usize>,
        output_byte_limit: usize,
        encode: impl Fn(f32) -> T,
    ) -> Result<Vec<T>, MxFp8Error> {
        let blocks_per_row = self.columns / BLOCK_COLUMNS;
        if weights.len() != self.rows * self.columns
            || scales.len() != self.rows * blocks_per_row
            || rows.start > rows.end
            || rows.end > self.rows
        {
            return Err(MxFp8Error::Geometry);
        }
        let elements = rows.len() * self.columns;
        let required = elements
            .checked_mul(size_of::<f32>())
            .ok_or(MxFp8Error::Geometry)?;
        if required > output_byte_limit {
            return Err(MxFp8Error::Budget {
                required,
                limit: output_byte_limit,
            });
        }

        let mut decoded = Vec::with_capacity(elements);
        for row in rows {
            let row_weights = &weights[row * self.columns..(row + 1) * self.columns];
            let row_scales = &scales[row * blocks_per_row..(row + 1) * blocks_per_row];
            for (block, (weights, &scale)) in row_weights
                .chunks_exact(BLOCK_COLUMNS)
                .zip(row_scales)
                .enumerate()
            {
                let column = block * BLOCK_COLUMNS;
                let multiplier = match scale {
                    0 => f32::from_bits(1 << 22),
                    255 => return Err(MxFp8Error::NonFinite { row, column }),
                    value => f32::from_bits(u32::from(value) << 23),
                };
                for (offset, &bits) in weights.iter().enumerate() {
                    let error = || MxFp8Error::NonFinite {
                        row,
                        column: column + offset,
                    };
                    let value = E4M3FN[usize::from(bits)] * multiplier;
                    if !value.is_finite() {
                        return Err(error());
                    }
                    decoded.push(encode(value));
                }
            }
        }
        Ok(decoded)
    }
}

/// Decodes a finite E4M3FN scalar, preserving its sign including signed zero.
pub(crate) const fn decode_e4m3fn(bits: u8) -> Option<f32> {
    let magnitude = bits & 0x7f;
    if magnitude == 0x7f {
        return None;
    }
    let exponent = magnitude >> 3;
    let fraction = (magnitude & 7) as f32;
    let value = if exponent == 0 {
        fraction * (1.0 / 512.0)
    } else {
        (1.0 + fraction / 8.0) * f32::from_bits((exponent as u32 + 120) << 23)
    };
    Some(if bits & 0x80 == 0 { value } else { -value })
}
