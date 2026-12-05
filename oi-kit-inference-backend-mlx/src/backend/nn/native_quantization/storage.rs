use super::decode::*;
use super::dispatch::*;
use super::*;

/// Physical quantization encoding retained from a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeQuantizationFormat {
    /// GGUF NVFP4 blocks with four interleaved UE4M3 scales per 64 values.
    GgufNvFp4,
    /// GGUF Q4_0 blocks with one FP16 scale per 32 signed values.
    GgufQ4_0,
    /// GGUF Q5_0 blocks with an FP16 scale per 32 signed values.
    GgufQ5_0,
    /// GGUF/GGML Q4_K blocks: 256 weights in 144 bytes.
    GgufQ4K,
    /// GGUF/GGML Q5_K blocks: 256 weights in 176 bytes.
    GgufQ5K,
    /// GGUF/GGML Q6_K blocks: 256 weights in 210 bytes.
    GgufQ6K,
    /// GGUF/GGML Q5_1 blocks: 32 weights in 24 bytes.
    GgufQ5_1,
    /// GGUF/GGML Q8_0 blocks: 32 signed weights and one FP16 scale in 34 bytes.
    GgufQ8_0,
    /// GGUF/GGML IQ2_XXS codebook blocks.
    GgufIQ2XXS,
    /// GGUF/GGML IQ2_XS codebook blocks.
    GgufIQ2XS,
    /// GGUF/GGML IQ3_XXS codebook blocks.
    GgufIQ3XXS,
    /// GGUF/GGML IQ1_S codebook blocks.
    GgufIQ1S,
    /// GGUF/GGML IQ4_NL nonlinear blocks.
    GgufIQ4NL,
    /// GGUF/GGML IQ3_S codebook blocks.
    GgufIQ3S,
    /// GGUF/GGML IQ2_S codebook blocks.
    GgufIQ2S,
    /// GGUF/GGML IQ4_XS nonlinear blocks.
    GgufIQ4XS,
    /// GGUF/GGML IQ1_M codebook blocks.
    GgufIQ1M,
}

impl NativeQuantizationFormat {
    /// Maps a native-executable GGML type to its execution metadata.
    pub fn from_ggml_type(ty: GgmlType) -> Option<Self> {
        Some(match ty {
            GgmlType::NvFp4 => Self::GgufNvFp4,
            GgmlType::Q4_0 => Self::GgufQ4_0,
            GgmlType::Q5_0 => Self::GgufQ5_0,
            GgmlType::Q4K => Self::GgufQ4K,
            GgmlType::Q5K => Self::GgufQ5K,
            GgmlType::Q6K => Self::GgufQ6K,
            GgmlType::Q5_1 => Self::GgufQ5_1,
            GgmlType::Q8_0 => Self::GgufQ8_0,
            GgmlType::IQ2XXS => Self::GgufIQ2XXS,
            GgmlType::IQ2XS => Self::GgufIQ2XS,
            GgmlType::IQ3XXS => Self::GgufIQ3XXS,
            GgmlType::IQ1S => Self::GgufIQ1S,
            GgmlType::IQ4NL => Self::GgufIQ4NL,
            GgmlType::IQ3S => Self::GgufIQ3S,
            GgmlType::IQ2S => Self::GgufIQ2S,
            GgmlType::IQ4XS => Self::GgufIQ4XS,
            GgmlType::IQ1M => Self::GgufIQ1M,
            _ => return None,
        })
    }

    /// Returns the GGML type for this native format.
    pub fn ggml_type(self) -> Option<GgmlType> {
        Some(match self {
            Self::GgufNvFp4 => GgmlType::NvFp4,
            Self::GgufQ4_0 => GgmlType::Q4_0,
            Self::GgufQ5_0 => GgmlType::Q5_0,
            Self::GgufQ4K => GgmlType::Q4K,
            Self::GgufQ5K => GgmlType::Q5K,
            Self::GgufQ6K => GgmlType::Q6K,
            Self::GgufQ5_1 => GgmlType::Q5_1,
            Self::GgufQ8_0 => GgmlType::Q8_0,
            Self::GgufIQ2XXS => GgmlType::IQ2XXS,
            Self::GgufIQ2XS => GgmlType::IQ2XS,
            Self::GgufIQ3XXS => GgmlType::IQ3XXS,
            Self::GgufIQ1S => GgmlType::IQ1S,
            Self::GgufIQ4NL => GgmlType::IQ4NL,
            Self::GgufIQ3S => GgmlType::IQ3S,
            Self::GgufIQ2S => GgmlType::IQ2S,
            Self::GgufIQ4XS => GgmlType::IQ4XS,
            Self::GgufIQ1M => GgmlType::IQ1M,
        })
    }

    /// Returns `(values_per_block, bytes_per_block)`.
    pub fn block_geometry(self) -> (i32, i32) {
        match self {
            Self::GgufQ4K => (Q4_K_BLOCK_VALUES, Q4_K_BLOCK_BYTES),
            Self::GgufQ5K => (Q5_K_BLOCK_VALUES, Q5_K_BLOCK_BYTES),
            Self::GgufQ6K => (Q6_K_BLOCK_VALUES, Q6_K_BLOCK_BYTES),
            Self::GgufQ5_1 => (Q5_1_BLOCK_VALUES, Q5_1_BLOCK_BYTES),
            Self::GgufQ8_0 => (Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES),
            iq => {
                let (values, bytes) = iq
                    .ggml_type()
                    .expect("IQ format")
                    .block_and_bytes()
                    .expect("canonical IQ geometry");
                (values as i32, bytes as i32)
            }
        }
    }
}

/// Device execution backend selected independently of model architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NativeExecutionBackend {
    /// Custom kernels evaluated through [`MetalKernel`].
    Metal,
    /// Transient dequantization followed by portable MLX operations.
    GenericFallback,
}

/// Persistent physical byte storage shared by one or more logical views.
#[derive(Debug)]
pub(super) struct NativeStorage {
    pub(super) format: NativeQuantizationFormat,
    pub(super) endian: GgufEndian,
    pub(super) bytes: Array,
}

impl NativeStorage {
    /// Raw MLX byte array consumed by device kernels.
    pub(super) fn bytes(&self) -> &Array {
        &self.bytes
    }
}

/// A zero-copy logical matrix-bank view over checkpoint-native physical rows.
///
/// Physical rows are `[matrix, physical_row, input]`. `row_start..row_start +
/// rows` selects the logical rows inside every matrix, which represents fused
/// gate/up group banks without splitting or repacking their bytes.
#[derive(Debug, Clone)]
pub struct NativeQuantizedTensor {
    pub(super) storage: Arc<NativeStorage>,
    pub(super) matrix_count: i32,
    pub(super) physical_rows: i32,
    pub(super) row_start: i32,
    pub(super) rows: i32,
    pub(super) columns: i32,
}

impl NativeQuantizedTensor {
    /// Retains an already materialized MLX byte array in native GGML blocks.
    pub fn from_iq_array(
        bytes: Array,
        shape: &[i32],
        ty: GgmlType,
        endian: GgufEndian,
    ) -> Result<Self, Exception> {
        let format = NativeQuantizationFormat::from_ggml_type(ty)
            .ok_or_else(|| Exception::custom(format!("{ty:?} has no native execution support")))?;
        let (block_values, block_bytes) = format.block_geometry();
        Self::from_native_array(bytes, shape, format, block_values, block_bytes, endian)
    }

    pub(super) fn from_native_array(
        bytes: Array,
        shape: &[i32],
        format: NativeQuantizationFormat,
        block_values: i32,
        block_bytes: i32,
        endian: GgufEndian,
    ) -> Result<Self, Exception> {
        let (matrix_count, physical_rows, columns) = match shape {
            [rows, columns] => (1, *rows, *columns),
            [matrices, rows, columns] => (*matrices, *rows, *columns),
            _ => {
                return Err(Exception::custom(format!(
                    "native {format:?} expects rank-2 or rank-3 shape, got {shape:?}"
                )))
            }
        };
        if bytes.dtype() != Dtype::Uint8 {
            return Err(Exception::custom(format!(
                "native {format:?} storage must be uint8, got {:?}",
                bytes.dtype()
            )));
        }
        let expected = i64::from(matrix_count)
            .checked_mul(i64::from(physical_rows))
            .and_then(|rows| rows.checked_mul(i64::from(columns / block_values)))
            .and_then(|blocks| blocks.checked_mul(i64::from(block_bytes)));
        if matrix_count <= 0
            || physical_rows <= 0
            || columns <= 0
            || columns % block_values != 0
            || expected != Some(bytes.size() as i64)
        {
            return Err(Exception::custom(format!(
                "native {format:?} storage shape mismatch: logical {shape:?}, {} bytes",
                bytes.size()
            )));
        }
        Ok(Self {
            storage: Arc::new(NativeStorage {
                format,
                endian,
                bytes,
            }),
            matrix_count,
            physical_rows,
            row_start: 0,
            rows: physical_rows,
            columns,
        })
    }

    /// Native encoding.
    pub fn format(&self) -> NativeQuantizationFormat {
        self.storage.format
    }

    /// Logical shape, including an group/matrix dimension when present.
    pub fn shape(&self) -> Vec<i32> {
        if self.matrix_count == 1 {
            vec![self.rows, self.columns]
        } else {
            vec![self.matrix_count, self.rows, self.columns]
        }
    }

    /// Applies this native matrix to `input`.
    ///
    /// Supported little-endian formats contract binary32 activations with the
    /// original integer weight blocks. Other formats use bounded float decoding
    /// or a native device kernel.
    pub fn linear(
        &self,
        input: &Array,
        transpose: bool,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        self.linear_with_arithmetic(
            input,
            transpose,
            oi_kit_inference_nn::LinearArithmetic::Native,
            stream,
        )
    }

    pub(crate) fn linear_with_arithmetic(
        &self,
        input: &Array,
        transpose: bool,
        arithmetic: oi_kit_inference_nn::LinearArithmetic,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        if self.matrix_count != 1 {
            return Err(Exception::custom(
                "native linear expects a single logical matrix",
            ));
        }
        let backend = native_execution_backend(stream)?;
        let q8_reduction = arithmetic.q8_reduction();
        let integer_kernel = arithmetic == oi_kit_inference_nn::LinearArithmetic::GgmlBlockDot
            && input.dtype() == Dtype::Float32
            && self.storage.endian == GgufEndian::Little;
        if !integer_kernel
            && backend == NativeExecutionBackend::Metal
            && transpose
            && q8_reduction.is_none()
        {
            let little_endian = self.storage.endian == GgufEndian::Little;
            match self.format() {
                NativeQuantizationFormat::GgufNvFp4 => {
                    return nvfp4_linear_metal(input, self, stream)
                }
                NativeQuantizationFormat::GgufQ4K if little_endian => {
                    return q4k_linear_metal(input, self, stream)
                }
                NativeQuantizationFormat::GgufQ5K if little_endian => {
                    return q5k_linear_metal(input, self, stream)
                }
                NativeQuantizationFormat::GgufQ6K if little_endian => {
                    return q6k_linear_metal(input, self, stream)
                }
                NativeQuantizationFormat::GgufQ8_0 if little_endian => {
                    return q8_0_linear_metal(input, self, stream)
                }
                NativeQuantizationFormat::GgufQ5_1 if little_endian => {
                    return q5_1_linear_metal(input, self, stream)
                }
                _ => {}
            }
        }
        if q8_reduction.is_some()
            && backend == NativeExecutionBackend::GenericFallback
            && stream.get_device()?.get_type()? != DeviceType::Cpu
            && transpose
            && input.dtype() == Dtype::Float32
            && self.format() == NativeQuantizationFormat::GgufQ8_0
            && self.storage.endian == GgufEndian::Little
        {
            let cpu = Stream::new_with_device(&safemlx::Device::new(DeviceType::Cpu, 0));
            let mut view = self.clone();
            view.storage = Arc::new(NativeStorage {
                format: self.storage.format,
                endian: self.storage.endian,
                bytes: self.storage.bytes.copy(&cpu)?,
            });
            return view
                .linear_with_arithmetic(&input.copy(&cpu)?, transpose, arithmetic, &cpu)?
                .copy(stream);
        }
        if let Some(encoding) = self.format().ggml_type().filter(|ty| {
            transpose
                && input.dtype() == Dtype::Float32
                && ((backend == NativeExecutionBackend::Metal
                    && !matches!(ty, GgmlType::NvFp4 | GgmlType::IQ4NL))
                    || stream
                        .get_device()
                        .and_then(|device| device.get_type())
                        .ok()
                        == Some(DeviceType::Cpu))
                && self.storage.endian == GgufEndian::Little
                && oi_kit_inference_gguf::packed_dot::supports_packed_dot(*ty)
        }) {
            if input.shape().last() != Some(&self.columns) {
                return Err(Exception::custom("packed projection input width mismatch"));
            }
            let q8_block_pairs = q8_reduction == Some(oi_kit_inference_nn::Q8BlockReduction::Pairs);
            return match backend {
                NativeExecutionBackend::Metal => {
                    super::packed_metal::linear(input, self, encoding, q8_block_pairs, stream)
                }
                NativeExecutionBackend::GenericFallback => {
                    packed_linear_cpu(input, self, encoding, q8_block_pairs, stream)
                }
            };
        }
        if q8_reduction.is_some() {
            return Err(Exception::custom(
                "ordered Q8_0 dots require an FP32 integer-dot projection",
            ));
        }
        if backend == NativeExecutionBackend::Metal && transpose {
            return iq_linear_metal(input, self, stream);
        }
        self.linear_fallback(input, transpose, stream)
    }

    /// Looks up and dequantizes selected rows from a native matrix.
    pub fn embedding(&self, indices: &Array, stream: &Stream) -> Result<Array, Exception> {
        if self.matrix_count != 1 {
            return Err(Exception::custom(
                "native embedding expects a single logical matrix",
            ));
        }
        if native_execution_backend(stream)? == NativeExecutionBackend::Metal {
            return match self.format() {
                NativeQuantizationFormat::GgufQ4K if self.storage.endian == GgufEndian::Little => {
                    q4k_embedding_metal(indices, self, stream)
                }
                NativeQuantizationFormat::GgufQ8_0 if self.storage.endian == GgufEndian::Little => {
                    q8_0_embedding_metal(indices, self, stream)
                }
                NativeQuantizationFormat::GgufQ5_1 if self.storage.endian == GgufEndian::Little => {
                    q5_1_embedding_metal(indices, self, stream)
                }
                _ => iq_embedding_metal(indices, self, stream),
            };
        }
        self.embedding_cpu_streaming(indices, stream)
    }

    /// Transiently dequantizes this logical view to float32.
    pub fn dequantize(&self, stream: &Stream) -> Result<Array, Exception> {
        let evaluated = self.storage.bytes.evaluated()?;
        let raw = evaluated.as_slice::<u8>();
        let packed = self.packed_rows(raw)?;
        let matrix_len = (self.rows as usize)
            .checked_mul(self.columns as usize)
            .ok_or_else(|| Exception::custom("native decoded matrix size overflows"))?;
        let count = (self.matrix_count as usize)
            .checked_mul(matrix_len)
            .ok_or_else(|| Exception::custom("native decoded view size overflows"))?;
        let dense = decoded_array(&self.shape(), count, stream, |values| {
            for (matrix, output) in values.chunks_exact_mut(matrix_len).enumerate() {
                let start = self.physical_row(matrix as i32, 0)?;
                packed
                    .decode_rows(start..start + self.rows as usize, output)
                    .map_err(block_decode_error)?;
            }
            Ok(())
        })?;
        eval([&dense])?;
        Ok(dense)
    }

    pub(super) fn linear_fallback(
        &self,
        input: &Array,
        transpose: bool,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        if native_execution_backend(stream)? == NativeExecutionBackend::GenericFallback {
            return self.linear_cpu_streaming(input, transpose, stream);
        }
        let dense = self.dequantize(stream)?;
        if transpose {
            matmul(input, dense.transpose(stream)?, stream)
        } else {
            matmul(input, dense, stream)
        }
    }

    pub(super) fn linear_cpu_streaming(
        &self,
        input: &Array,
        transpose: bool,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        let expected = if transpose { self.columns } else { self.rows };
        if input.dim(-1) != expected {
            return Err(Exception::custom(format!(
                "native CPU linear expected trailing dimension {expected}, got {:?}",
                input.shape()
            )));
        }
        let outer = input.size() as i32 / expected;
        let input = input.as_dtype(Dtype::Float32, stream)?;
        eval([&input, self.storage.bytes()])?;
        let evaluated_input = input.evaluated()?;
        let input_values = evaluated_input.as_slice::<f32>();
        let evaluated_storage = self.storage.bytes.evaluated()?;
        let raw = evaluated_storage.as_slice::<u8>();

        let packed = self.packed_rows(raw)?;
        let mut weights = vec![0.0; self.columns as usize];
        let output_width = if transpose { self.rows } else { self.columns };
        let mut output = vec![0.0f32; outer as usize * output_width as usize];
        if transpose {
            for output_row in 0..self.rows {
                self.decode_row(&packed, 0, output_row, &mut weights)?;
                for input_row in 0..outer as usize {
                    let input_start = input_row * self.columns as usize;
                    output[input_row * self.rows as usize + output_row as usize] = dot_f32(
                        &input_values[input_start..input_start + self.columns as usize],
                        &weights,
                    );
                }
            }
        } else {
            for weight_row in 0..self.rows {
                self.decode_row(&packed, 0, weight_row, &mut weights)?;
                for input_row in 0..outer as usize {
                    let scale = input_values[input_row * self.rows as usize + weight_row as usize];
                    let output_row = &mut output[input_row * self.columns as usize
                        ..(input_row + 1) * self.columns as usize];
                    for (value, weight) in output_row.iter_mut().zip(&weights) {
                        *value += scale * weight;
                    }
                }
            }
        }
        let mut shape = input.shape()[..input.ndim() - 1].to_vec();
        shape.push(output_width);
        Array::from_slice(&output, &shape).copy(stream)
    }

    pub(super) fn embedding_cpu_streaming(
        &self,
        indices: &Array,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        let indices = indices.as_dtype(Dtype::Int32, stream)?;
        eval([&indices, self.storage.bytes()])?;
        let evaluated_indices = indices.evaluated()?;
        let index_values = evaluated_indices
            .try_as_cow::<i32>()
            .map_err(|error| Exception::custom(error.to_string()))?;
        let evaluated_storage = self.storage.bytes.evaluated()?;
        let raw = evaluated_storage.as_slice::<u8>();
        let packed = self.packed_rows(raw)?;
        let columns = self.columns as usize;
        let count = index_values
            .len()
            .checked_mul(columns)
            .ok_or_else(|| Exception::custom("native decoded embedding size overflows"))?;
        let mut shape = indices.shape().to_vec();
        shape.push(self.columns);
        decoded_array(&shape, count, stream, |output| {
            for (&index, row) in index_values.iter().zip(output.chunks_exact_mut(columns)) {
                if index < 0 || index >= self.rows {
                    return Err(Exception::custom(format!(
                        "native embedding index {index} is outside 0..{}",
                        self.rows
                    )));
                }
                self.decode_row(&packed, 0, index, row)?;
            }
            Ok(())
        })
    }
}

// On Apple targets both CPU and Metal arrays have host-writable storage.
fn decoded_array(
    shape: &[i32],
    count: usize,
    stream: &Stream,
    decode: impl FnOnce(&mut [f32]) -> Result<(), Exception>,
) -> Result<Array, Exception> {
    if !cfg!(target_vendor = "apple") {
        let mut values = vec![0.0; count];
        decode(&mut values)?;
        return Array::from_slice(&values, shape).copy(stream);
    }
    crate::backend::nn::tensor::init_host_f32(shape, decode)
}
