//! Bounded ModelOpt NVFP4 weight decoding, independent of native execution.

use std::ops::Range;

/// Logical geometry of a packed E2M1 matrix with block-16 E4M3 scales.
/// Global F32 scales apply to contiguous, equally sized output-row partitions.
/// A fused gate/up matrix uses two partitions; an ordinary matrix uses one.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub struct NvFp4MatrixFormat {
    rows: usize,
    columns: usize,
    scale_partitions: usize,
}

/// Packed expert weights and their block and outer scale companions.
pub(crate) struct AmaxScaledWeights<'a> {
    pub packed: &'a [u8],
    pub block_scales: &'a [u8],
    pub amax: f32,
    pub denominator: f32,
}

/// Failure before or during bounded NVFP4 decoding.
#[derive(Debug, Clone, thiserror::Error, Eq, PartialEq)]
pub enum NvFp4Error {
    /// Shapes, selected rows or packed companion lengths disagree.
    #[error("invalid NVFP4 matrix geometry")]
    Geometry,
    /// A block/global scale is nonfinite, negative or overflows F32 decoding.
    #[error("invalid NVFP4 scale at output row {row}, block {block}")]
    Scale {
        /// Logical output row.
        row: usize,
        /// Input block within the row.
        block: usize,
    },
    /// The selected output exceeds the caller's explicit byte budget.
    #[error("NVFP4 decoding needs {required} bytes, exceeding limit {limit}")]
    Budget {
        /// Exact F32 output size.
        required: usize,
        /// Caller's conversion budget.
        limit: usize,
    },
}

impl NvFp4MatrixFormat {
    /// Validates matrix and fused-projection scale geometry without reading values.
    pub fn new(rows: usize, columns: usize, scale_partitions: usize) -> Result<Self, NvFp4Error> {
        if rows == 0
            || columns == 0
            || !columns.is_multiple_of(16)
            || scale_partitions == 0
            || !rows.is_multiple_of(scale_partitions)
            || rows.checked_mul(columns).is_none()
        {
            return Err(NvFp4Error::Geometry);
        }
        Ok(Self {
            rows,
            columns,
            scale_partitions,
        })
    }

    /// Logical output width.
    pub const fn rows(self) -> usize {
        self.rows
    }

    /// Logical input width.
    pub const fn columns(self) -> usize {
        self.columns
    }

    /// Number of contiguous row partitions with independent global scales.
    pub const fn scale_partitions(self) -> usize {
        self.scale_partitions
    }

    /// Exact U8 shape, with the earlier column in each byte's low nibble.
    pub const fn packed_shape(self) -> [usize; 2] {
        [self.rows, self.columns / 2]
    }

    /// Exact E4M3 block-scale shape.
    pub const fn block_scale_shape(self) -> [usize; 2] {
        [self.rows, self.columns / 16]
    }

    /// Decodes only the selected contiguous output rows into bounded F32 storage.
    /// Packed bytes and companions remain borrowed. Input-quantizer scales are
    /// not weight-dequantization factors and are not multiplied into weights.
    pub fn decode_rows(
        self,
        packed: &[u8],
        block_scales: &[u8],
        global_scales: &[f32],
        rows: Range<usize>,
        output_byte_limit: usize,
    ) -> Result<Vec<f32>, NvFp4Error> {
        self.decode_scaled_rows(
            packed,
            block_scales,
            GlobalScale::Direct(global_scales),
            rows,
            output_byte_limit,
            std::convert::identity,
        )
    }

    /// Decodes one expert whose outer factor is stored as an amax and denominator.
    /// Applies the E4M3 block scale before the derived F32 outer factor.
    pub fn decode_amax_rows(
        self,
        packed: &[u8],
        block_scales: &[u8],
        amax: f32,
        denominator: f32,
        rows: Range<usize>,
        output_byte_limit: usize,
    ) -> Result<Vec<f32>, NvFp4Error> {
        self.decode_amax_rows_as(
            AmaxScaledWeights {
                packed,
                block_scales,
                amax,
                denominator,
            },
            rows,
            output_byte_limit,
            std::convert::identity,
        )
    }

    pub(crate) fn decode_amax_rows_as<T>(
        self,
        weights: AmaxScaledWeights<'_>,
        rows: Range<usize>,
        output_byte_limit: usize,
        encode: impl Fn(f32) -> T,
    ) -> Result<Vec<T>, NvFp4Error> {
        let AmaxScaledWeights {
            packed,
            block_scales,
            amax,
            denominator,
        } = weights;
        if self.scale_partitions != 1 {
            return Err(NvFp4Error::Geometry);
        }
        if !amax.is_finite() || amax < 0.0 || !denominator.is_finite() || denominator <= 0.0 {
            return Err(NvFp4Error::Scale {
                row: rows.start,
                block: 0,
            });
        }
        let factor = amax / denominator;
        if !factor.is_finite() {
            return Err(NvFp4Error::Scale {
                row: rows.start,
                block: 0,
            });
        }
        self.decode_scaled_rows(
            packed,
            block_scales,
            GlobalScale::AmaxFactor(factor),
            rows,
            output_byte_limit,
            encode,
        )
    }

    fn decode_scaled_rows<T>(
        self,
        packed: &[u8],
        block_scales: &[u8],
        global_scale: GlobalScale<'_>,
        rows: Range<usize>,
        output_byte_limit: usize,
        encode: impl Fn(f32) -> T,
    ) -> Result<Vec<T>, NvFp4Error> {
        if packed.len() != self.rows * (self.columns / 2)
            || block_scales.len() != self.rows * (self.columns / 16)
            || matches!(global_scale, GlobalScale::Direct(scales) if scales.len() != self.scale_partitions)
            || rows.start > rows.end
            || rows.end > self.rows
        {
            return Err(NvFp4Error::Geometry);
        }
        let elements = (rows.end - rows.start)
            .checked_mul(self.columns)
            .ok_or(NvFp4Error::Geometry)?;
        let required = elements.checked_mul(4).ok_or(NvFp4Error::Geometry)?;
        if required > output_byte_limit {
            return Err(NvFp4Error::Budget {
                required,
                limit: output_byte_limit,
            });
        }
        let blocks = self.columns / 16;
        let partition_rows = self.rows / self.scale_partitions;
        let mut result = Vec::with_capacity(elements);
        for row in rows {
            let global = match global_scale {
                GlobalScale::Direct(scales) => scales[row / partition_rows],
                GlobalScale::AmaxFactor(factor) => factor,
            };
            if !global.is_finite()
                || (matches!(global_scale, GlobalScale::Direct(_)) && global <= 0.0)
            {
                return Err(NvFp4Error::Scale { row, block: 0 });
            }
            for block in 0..blocks {
                let scale_byte = block_scales[row * blocks + block];
                let scale = decode_scale(scale_byte).ok_or(NvFp4Error::Scale { row, block })?;
                let (block_multiplier, outer_multiplier) = match global_scale {
                    GlobalScale::Direct(_) => (scale * global, 1.0),
                    GlobalScale::AmaxFactor(_) => (scale, global),
                };
                if !block_multiplier.is_finite() {
                    return Err(NvFp4Error::Scale { row, block });
                }
                let first_byte = row * (self.columns / 2) + block * 8;
                for byte in &packed[first_byte..first_byte + 8] {
                    for bits in [byte & 15, byte >> 4] {
                        let value = (decode_value(bits) * block_multiplier) * outer_multiplier;
                        if !value.is_finite() {
                            return Err(NvFp4Error::Scale { row, block });
                        }
                        result.push(encode(value));
                    }
                }
            }
        }
        Ok(result)
    }
}

#[derive(Clone, Copy)]
enum GlobalScale<'a> {
    Direct(&'a [f32]),
    AmaxFactor(f32),
}

fn decode_value(bits: u8) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(bits & 7)];
    if bits & 8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn decode_scale(bits: u8) -> Option<f32> {
    if bits & 128 != 0 {
        return None;
    }
    crate::mxfp8::decode_e4m3fn(bits)
}
