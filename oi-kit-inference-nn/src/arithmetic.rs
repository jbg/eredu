//! Scalar arithmetic and tensor composition for exact neural operator profiles.

pub mod ordered_f32;
mod paired_f32_tanh;
mod residual_depthwise;
pub use residual_depthwise::{ResidualDepthwiseFilter, ResidualScale, TapModulation};

use crate::{Error, Index, NeuralBackend, PadMode, Tensor, TensorElementType};

/// Reduction used to mix a position-local bank with learned queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowMixArithmetic {
    /// Shared-query FP32 softmax and value product.
    SharedQuery,
    /// Ordered FP32 dot, softmax and value reductions.
    Ordered,
}

/// Tanh, residual merge, RMS reduction and output precision for a gated row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedRmsArithmetic {
    /// Paired tanh, (1 − forget) × input, cascade RMS and final BF16 rounding.
    PairedBf16,
    /// Ordered scalar tanh, input − forget × input and wide FP32 RMS.
    OrderedF32,
}

/// Arithmetic of an independent projection within a bank of equal-shaped matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionArithmetic {
    /// The backend's normal linear projection.
    Linear,
    /// FP32 dot order selected from the individual matrix geometry.
    OrderedF32,
    /// Independent FP32 product even when projecting several positions.
    IndependentF32,
}

/// Project each activation bank with one or more matrices. Matrix i reads
/// activation bank i modulo the number of banks. Weights remain independently owned.
pub fn project_banks<B: NeuralBackend>(
    input: &B::Tensor,
    weights: &[&B::Tensor],
    arithmetic: ProjectionArithmetic,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let banks = input.shape().first().copied().unwrap_or(0);
    if input.shape().len() < 2
        || banks <= 0
        || weights.is_empty()
        || !weights.len().is_multiple_of(banks as usize)
        || weights.iter().any(|w| {
            w.shape().len() != 2
                || w.shape().iter().any(|&dimension| dimension <= 0)
                || w.shape() != weights[0].shape()
                || w.shape().last() != input.shape().last()
        })
    {
        return Err(Error::backend("invalid banked projection geometry"));
    }
    if let Some(output) = B::try_project_banks(input, weights, arithmetic, context)? {
        return Ok(output);
    }
    let outputs = weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let x = input.index(&[Index::At((i % banks as usize) as i32)], context)?;
            match arithmetic {
                ProjectionArithmetic::Linear => B::Tensor::linear_projection(&x, w, true, context),
                ProjectionArithmetic::OrderedF32 => B::ordered_f32_projection(&x, w, context),
                ProjectionArithmetic::IndependentF32 => {
                    B::independent_f32_projection(&x, w, context)
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    B::Tensor::stack(&outputs, 0, context)
}

/// Evaluates the independent FP32 factors of divided-tanh SwiGLU before the
/// final product rounds to the projection dtype.
pub fn softcapped_silu_factors<B: NeuralBackend>(
    gate: &B::Tensor,
    up: &B::Tensor,
    gate_cap: f32,
    up_cap: f32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<(B::Tensor, B::Tensor), Error> {
    let gate = gate.cast_float(TensorElementType::F32, context)?;
    let up = up.cast_float(TensorElementType::F32, context)?;
    let gated = ordered_f32::divided_tanh_cap(&gate, gate_cap, context)?
        .multiply(&B::sigmoid(gate, context)?, context)?;
    Ok((gated, ordered_f32::divided_tanh_cap(&up, up_cap, context)?))
}

/// Composes weighted FP32 normalization with a single final rounding.
pub fn rms_norm_f32_with_weight<B: NeuralBackend>(
    input: &B::Tensor,
    weight: &B::Tensor,
    epsilon: f32,
    output: TensorElementType,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let input = input.cast_float(TensorElementType::F32, context)?;
    let weight = weight.cast_float(TensorElementType::F32, context)?;
    B::rms_norm_without_weight(&input, epsilon, context)?
        .multiply(&weight, context)?
        .cast_float(output, context)
}

/// Projects rows with FP32 arithmetic and an independent product for each row.
pub fn independent_f32_projection<T: Tensor>(
    input: &T,
    weights: &T,
    context: &T::Context,
) -> Result<T, Error> {
    let shape = independent_f32_projection_shape(input, weights)?;
    let input = input.cast_float(TensorElementType::F32, context)?;
    let weights = weights.cast_float(TensorElementType::F32, context)?;
    if shape.contains(&0) {
        return T::matmul(&input, &weights.transpose(context)?, context);
    }
    let input = input.reshape(&[-1, weights.dim(1)], context)?;
    let weights = weights.transpose(context)?;
    if input.dim(0) == 1 {
        return T::matmul(&input, &weights, context)?.reshape(&shape, context);
    }
    let projected = (0..input.dim(0))
        .map(|row| {
            let input = input.index(&[Index::Range(row, row + 1), Index::Full], context)?;
            T::matmul(&input, &weights, context)
        })
        .collect::<Result<Vec<_>, _>>()?;
    T::concatenate(&projected, 0, context)?.reshape(&shape, context)
}

/// Validates an F32 projection and returns its output shape.
pub fn f32_projection_shape<T: Tensor>(input: &T, weights: &T) -> Result<Vec<i32>, Error> {
    if [input, weights]
        .into_iter()
        .any(|tensor| tensor.element_type() != Some(TensorElementType::F32))
    {
        return Err(Error::backend("invalid FP32 projection operands"));
    }
    projection_shape(input, weights)
}

/// Validates an independent projection with narrow or FP32 floating storage.
pub fn independent_f32_projection_shape<T: Tensor>(
    input: &T,
    weights: &T,
) -> Result<Vec<i32>, Error> {
    if [input, weights].into_iter().any(|tensor| {
        !matches!(
            tensor.element_type(),
            Some(TensorElementType::F32 | TensorElementType::Bf16 | TensorElementType::F16)
        )
    }) {
        return Err(Error::backend(
            "invalid independent FP32 projection operands",
        ));
    }
    projection_shape(input, weights)
}

fn projection_shape<T: Tensor>(input: &T, weights: &T) -> Result<Vec<i32>, Error> {
    let [outputs, features] = *weights.shape() else {
        return Err(Error::backend("FP32 projection expects matrix weights"));
    };
    let mut shape = input.shape().to_vec();
    if shape.last() != Some(&features) || features <= 0 || outputs <= 0 {
        return Err(Error::backend("invalid FP32 projection operands"));
    }
    *shape.last_mut().expect("validated feature axis") = outputs;
    Ok(shape)
}

/// Portable scalar exponential source for C-like device compilers. Uses
/// FP32 fused multiply-add, nearest-even integer rounding, and power-of-two
/// scaling. The backend supplies the surrounding kernel and math intrinsics.
pub const STABLE_EXP_SOURCE: &str = include_str!("arithmetic/stable_exp.h");

/// Scalar FP32 activations whose arithmetic is independent of tensor geometry.
#[derive(Clone, Copy)]
pub enum ScalarF32Activation {
    /// Direct FP32 exponential, sum, and quotient.
    Sigmoid,
    /// Scalar FP32 hyperbolic tangent.
    Tanh,
    /// Hyperbolic tangent with two-component FP32 intermediates.
    PairedTanh,
}

impl ScalarF32Activation {
    /// Evaluates the scalar reference operation over an F32 tensor.
    pub fn apply<T: Tensor>(self, input: &T, context: &T::Context) -> Result<T, Error> {
        if input.element_type() != Some(TensorElementType::F32) {
            return Err(Error::backend("scalar FP32 activation requires F32 input"));
        }
        let operation = match self {
            Self::Sigmoid => ordered_f32::scalar_sigmoid,
            Self::Tanh => f32::tanh,
            Self::PairedTanh => paired_f32_tanh::tanh,
        };
        ordered_f32::map_scalar(input, context, operation)
    }
}

/// Reconstructs the Q8_0 activation values of a GGML dot product when the
/// selected weight representation uses decoded floating-point matrices.
pub fn gguf_q8_dot_input<T: Tensor>(input: &T, context: &T::Context) -> Result<T, Error> {
    let width = input.shape().last().copied().unwrap_or(0);
    if input.element_type() != Some(TensorElementType::F32) || width <= 0 || width % 32 != 0 {
        return Err(Error::backend(
            "GGUF Q8 dot activations require F32 rows with whole 32-value blocks",
        ));
    }
    let mut values = input.to_f32_vec(context)?;
    for block in values.as_chunks_mut::<32>().0 {
        let packed = oi_kit_inference_gguf::activation::quantize_q8_activation(block);
        *block = packed.values.map(|code| f32::from(code) * packed.scale);
    }
    T::from_f32_slice(&values, input.shape(), context)
}

/// Scales shared-query scores, applies four-lane softmax and mixes the bank.
/// Backends that specialize the score product can reuse the remaining steps
/// in the same execution context.
pub fn apply_shared_query_f32_attention<T: Tensor>(
    scores: &T,
    key_values: &T,
    scale: f32,
    context: &T::Context,
) -> Result<T, Error> {
    let scores = scores.multiply_scalar(scale, context)?;
    let probabilities = four_lane_f32_softmax(&scores, context)?;
    T::matmul(&probabilities, key_values, context)
}

/// Softmax over F32 rows with the shared stable exponential and a rounded
/// reciprocal. Rows with fewer than four values reduce in element order.
/// Longer rows accumulate by lane, including the partial final group, then
/// merge the even and odd lanes.
pub fn four_lane_f32_softmax<T: Tensor>(input: &T, context: &T::Context) -> Result<T, Error> {
    let width = input.shape().last().copied().unwrap_or(0);
    if input.element_type() != Some(TensorElementType::F32) || width <= 0 {
        return Err(Error::backend(
            "four-lane softmax requires nonempty F32 rows",
        ));
    }
    let mut values = input.to_f32_vec(context)?;
    for row in values.chunks_exact_mut(width as usize) {
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in row.iter_mut() {
            *value = stable_exp_f32(*value - maximum);
        }
        let sum = if row.len() < 4 {
            row.iter().copied().sum::<f32>()
        } else {
            let mut lanes = [0.0; 4];
            for group in row.chunks(4) {
                for (lane, &value) in lanes.iter_mut().zip(group) {
                    *lane += value;
                }
            }
            (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])
        };
        let inverse = sum.recip();
        for value in row {
            *value *= inverse;
        }
    }
    T::from_f32_slice(&values, input.shape(), context)
}

/// FP32 exponential used before rounding input-precision attention probabilities.
///
/// The range reduction and polynomial are adapted from SLEEF xexpf. See the
/// source above for the revision, copyright, and license.
pub fn stable_exp_f32(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value > 100.0 {
        return f32::INFINITY;
    }
    if value < -104.0 {
        return 0.0;
    }
    let exponent = (value * std::f32::consts::LOG2_E).round_ties_even();
    let remainder = exponent.mul_add(-0.693_145_75, value);
    let remainder = exponent.mul_add(-1.428_606_8e-6, remainder);
    let poly = 0.000_198_527_62_f32
        .mul_add(remainder, 0.001_393_043_6)
        .mul_add(remainder, 0.008_333_361)
        .mul_add(remainder, 0.041_666_485)
        .mul_add(remainder, 0.166_666_67)
        .mul_add(remainder, 0.5);
    let mantissa = 1.0 + (remainder * remainder).mul_add(poly, remainder);
    let exponent = exponent as i32;
    let half = exponent >> 1;
    libm::scalbnf(libm::scalbnf(mantissa, half), exponent - half)
}

const BF16_VALUE_LANES: usize = 4;

/// Logical BF16 batched dot dimensions, excluding batches and heads.
#[derive(Clone, Copy)]
pub struct Bf16DotGeometry {
    /// Output rows per batch and head.
    pub rows: u64,
    /// Number of terms in each dot.
    pub width: u64,
    /// Output columns per batch and head.
    pub columns: u64,
}

impl Bf16DotGeometry {
    /// Selects the accumulation order using the full product before tiling.
    pub const fn uses_sequential(self) -> bool {
        self.rows != 0
            && self.width != 0
            && self.columns != 0
            && self
                .rows
                .saturating_mul(self.width)
                .saturating_mul(self.columns)
                < 400
    }

    /// Plans an ordered value dot over the full logical reduction width.
    ///
    /// The four-lane profile folds the lanes from left to right after all
    /// contributions. A native value GEMM can use its own large-dot kernel.
    pub const fn value_reduction(self) -> Bf16ValueReduction {
        if self.uses_sequential() {
            Bf16ValueReduction {
                lanes: 1,
                aligned_end: 0,
            }
        } else {
            Bf16ValueReduction {
                lanes: BF16_VALUE_LANES,
                aligned_end: self.width / BF16_VALUE_LANES as u64 * BF16_VALUE_LANES as u64,
            }
        }
    }
}

/// End positions of the complete 32-element and 8-element groups of a
/// nonsequential BF16 score dot. The remaining positions accumulate serially.
pub const fn bf16_row_block_ends(width: usize) -> [usize; 2] {
    [width / 32 * 32, width / 8 * 8]
}

/// Ordered BF16 value geometry shared by contiguous and partitioned products.
#[derive(Clone, Copy)]
pub struct Bf16ValueReduction {
    lanes: usize,
    aligned_end: u64,
}

impl Bf16ValueReduction {
    /// Number of FP32 lanes per output element.
    pub const fn lanes(self) -> usize {
        self.lanes
    }

    /// Maps part of the reduction axis onto the original accumulator lanes.
    pub fn page(self, start: u64, width: usize) -> Bf16ValuePage {
        Bf16ValuePage {
            first_lane: (start % self.lanes as u64) as usize,
            interleaved: self.aligned_end.saturating_sub(start).min(width as u64) as usize,
        }
    }
}

/// Lane assignment for a contiguous span of an ordered BF16 value dot.
#[derive(Clone, Copy)]
pub struct Bf16ValuePage {
    /// Lane of the first interleaved position, relative to the full dot.
    pub first_lane: usize,
    /// Number of positions in complete groups. The tail goes to lane zero.
    pub interleaved: usize,
}

impl Bf16ValuePage {
    /// Lane for a local position, including the serial tail.
    pub const fn lane(self, offset: usize) -> usize {
        if offset < self.interleaved {
            (self.first_lane + offset % BF16_VALUE_LANES) % BF16_VALUE_LANES
        } else {
            0
        }
    }
}

/// FP32 four-lane column projection with a serial tail in the first lane.
pub fn bf16_channel_dot(width: usize, product: impl Fn(usize) -> f32) -> f32 {
    let mut lanes = [0.0_f32; 4];
    let aligned = width / 4 * 4;
    for start in (0..aligned).step_by(4) {
        for (lane, total) in lanes.iter_mut().enumerate() {
            *total += product(start + lane);
        }
    }
    for index in aligned..width {
        lanes[0] += product(index);
    }
    ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]
}

/// Channel-major RMS sum for one time row of a nondegenerate tensor.
pub fn channel_major_rms_sum(
    values: &[f32],
    time: usize,
    row: usize,
    grouped_channels: bool,
) -> f32 {
    let lanes = if !grouped_channels && row % time < (time / 16) * 16 {
        1
    } else {
        4
    };
    channel_major_sum_squares(values, lanes)
}

fn channel_major_sum_squares(values: &[f32], parallel: usize) -> f32 {
    let steps = values.len() / parallel;
    let log = usize::BITS as usize - steps.saturating_sub(1).leading_zeros() as usize;
    let power = 4.max(log / 4);
    let chunk = 1usize << power;
    let mut sums = [[0.0_f32; 4]; 4];
    let mut index = 0;
    while index + chunk <= steps {
        let end = index + chunk;
        while index < end {
            for p in 0..parallel {
                let value = values[index * parallel + p];
                sums[0][p] += value * value;
            }
            index += 1;
        }
        for level in 1..4 {
            for p in 0..parallel {
                sums[level][p] += sums[level - 1][p];
                sums[level - 1][p] = 0.0;
            }
            if index & ((chunk - 1) << (level * power)) != 0 {
                break;
            }
        }
    }
    while index < steps {
        for p in 0..parallel {
            let value = values[index * parallel + p];
            sums[0][p] += value * value;
        }
        index += 1;
    }
    for level in 1..4 {
        for p in 0..parallel {
            sums[0][p] += sums[level][p];
        }
    }
    for value in &values[steps * parallel..] {
        sums[0][0] += value * value;
    }
    for p in 1..parallel {
        sums[0][0] += sums[0][p];
    }
    sums[0][0]
}

/// Contiguous cascaded FP32 sum of squares using the specified vector width.
pub fn cascaded_sum_squares<const LANES: usize>(values: &[f32]) -> f32 {
    let vectors = values.len() / LANES;
    let steps = vectors / 4;
    let log = usize::BITS as usize - steps.saturating_sub(1).leading_zeros() as usize;
    let power = 4.max(log / 4);
    let chunk = 1usize << power;
    let mut sums = [[[0.0_f32; LANES]; 4]; 4];
    let mut index = 0;
    while index + chunk <= steps {
        let end = index + chunk;
        while index < end {
            for p in 0..4 {
                for lane in 0..LANES {
                    let value = values[(index * 4 + p) * LANES + lane];
                    sums[0][p][lane] += value * value;
                }
            }
            index += 1;
        }
        for level in 1..4 {
            for p in 0..4 {
                for lane in 0..LANES {
                    sums[level][p][lane] += sums[level - 1][p][lane];
                    sums[level - 1][p][lane] = 0.0;
                }
            }
            if index & ((chunk - 1) << (level * power)) != 0 {
                break;
            }
        }
    }
    while index < steps {
        for p in 0..4 {
            for lane in 0..LANES {
                let value = values[(index * 4 + p) * LANES + lane];
                sums[0][p][lane] += value * value;
            }
        }
        index += 1;
    }
    for level in 1..4 {
        for p in 0..4 {
            for lane in 0..LANES {
                sums[0][p][lane] += sums[level][p][lane];
            }
        }
    }
    for vector in steps * 4..vectors {
        for lane in 0..LANES {
            let value = values[vector * LANES + lane];
            sums[0][0][lane] += value * value;
        }
    }
    for p in 1..4 {
        for lane in 0..LANES {
            sums[0][0][lane] += sums[0][p][lane];
        }
    }
    let mut sum = 0.0_f32;
    for &value in &values[vectors * LANES..] {
        sum += value * value;
    }
    for &lane_sum in &sums[0][0] {
        sum += lane_sum;
    }
    sum
}

#[derive(Clone, Copy, Default)]
struct Moments {
    count: usize,
    mean: [f32; 4],
    square: [f32; 4],
}
impl Moments {
    fn add(&mut self, other: Self) {
        let count = self.count + other.count;
        let coefficient = if count == 0 {
            0.0
        } else {
            other.count as f32 / count as f32
        };
        for lane in 0..4 {
            let delta = other.mean[lane] - self.mean[lane];
            self.mean[lane] += coefficient * delta;
            self.square[lane] +=
                other.square[lane] + delta * delta * coefficient * self.count as f32;
        }
        self.count = count;
    }
}

fn moments_stack(width: usize, reduced: bool) -> Vec<Moments> {
    let chunks = (width / if reduced { 8 } else { 4 }).div_ceil(16);
    let depth = usize::BITS - chunks.saturating_sub(1).leading_zeros();
    vec![Moments::default(); depth.max(1) as usize]
}

fn rowwise_moments(values: &[f32], reduced: bool, stack: &mut [Moments]) -> (f32, f32) {
    let vector = if reduced { 8 } else { 4 };
    let vectors = values.len() / vector;
    let chunks = vectors.div_ceil(16);
    let depth = stack.len();
    for chunk in 0..chunks {
        let count = 16.min(vectors - chunk * 16);
        for half in 0..(vector / 4) {
            let mut local = Moments {
                count,
                ..Moments::default()
            };
            for index in 0..count {
                let coefficient = 1.0_f32 / (index + 1) as f32;
                for lane in 0..4 {
                    let value = values[(chunk * 16 + index) * vector + half * 4 + lane];
                    let delta = value - local.mean[lane];
                    local.mean[lane] = delta.mul_add(coefficient, local.mean[lane]);
                    local.square[lane] =
                        delta.mul_add(value - local.mean[lane], local.square[lane]);
                }
            }
            stack[0].add(local);
        }
        let mut mask = chunk + 1;
        for level in 1..depth {
            if mask & 1 != 0 {
                break;
            }
            let prior = stack[level - 1];
            stack[level].add(prior);
            stack[level - 1] = Moments::default();
            mask >>= 1;
        }
    }
    for level in 1..depth {
        let prior = stack[level];
        stack[0].add(prior);
    }
    let mut count = 0usize;
    let mut mean = 0.0_f32;
    let mut square = 0.0_f32;
    for &value in &values[vectors * vector..] {
        let delta = value - mean;
        count += 1;
        mean += delta / count as f32;
        square += delta * (value - mean);
    }
    let additional = vectors * vector / 4;
    for lane in 0..4 {
        let next = count + additional;
        let coefficient = if next == 0 {
            0.0
        } else {
            additional as f32 / next as f32
        };
        let delta = stack[0].mean[lane] - mean;
        mean = coefficient.mul_add(delta, mean);
        square += (delta * delta * coefficient).mul_add(count as f32, stack[0].square[lane]);
        count = next;
    }
    (mean, square / values.len() as f32)
}

/// Cascaded FP32 layer normalization, including the selected affine order.
pub fn normalize_cascaded_f32(
    values: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
    reduced: bool,
) {
    let affine = cascaded_affine(
        values,
        weight,
        bias,
        epsilon,
        reduced,
        &mut moments_stack(values.len(), reduced),
    );
    for (column, value) in values.iter_mut().enumerate() {
        *value = affine(column, *value);
    }
}

/// Normalizes complete rows directly into an equally sized output slice,
/// reusing the cascaded moments workspace across the rows.
/// The width must be positive and divide the input length. Supplied gain and
/// bias slices must each cover a complete row.
pub fn normalize_cascaded_f32_rows(
    input: &[f32],
    output: &mut [f32],
    width: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
    reduced: bool,
) {
    assert_eq!(input.len(), output.len());
    assert!(width != 0 && input.len().is_multiple_of(width));
    let mut stack = moments_stack(width, reduced);
    for (source, dest) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        stack.fill(Moments::default());
        let affine = cascaded_affine(source, weight, bias, epsilon, reduced, &mut stack);
        for (column, (value, &x)) in dest.iter_mut().zip(source).enumerate() {
            *value = affine(column, x);
        }
    }
}

fn cascaded_affine<'a>(
    values: &[f32],
    weight: Option<&'a [f32]>,
    bias: Option<&'a [f32]>,
    epsilon: f32,
    reduced: bool,
    stack: &mut [Moments],
) -> impl Fn(usize, f32) -> f32 + 'a {
    let (mean, variance) = rowwise_moments(values, reduced, stack);
    let inverse = 1.0_f32 / (variance + epsilon).sqrt();
    let shift = -inverse * mean;
    move |column, value| {
        let normalized = if reduced {
            value * inverse + shift
        } else {
            (value - mean) * inverse
        };
        normalized * weight.map_or(1.0, |w| w[column]) + bias.map_or(0.0, |b| b[column])
    }
}

/// Fused update of operands already rounded to binary16, returned as FP32.
pub fn binary16_mul_add(x: f32, y: f32, accumulator: f32) -> f32 {
    let exact = f64::from(x).mul_add(f64::from(y), f64::from(accumulator));
    let mut rounded = exact as f32;
    // A binary16 midpoint has an even FP32 low bit. Jam any lost bits into
    // an odd FP32 result so the final cast cannot double-round at a midpoint.
    if rounded.is_finite() && rounded.to_bits() & 1 == 0 && f64::from(rounded) != exact {
        let bits = rounded.abs().to_bits();
        let odd = if f64::from(rounded.abs()) < exact.abs() {
            bits + 1
        } else {
            bits - 1
        };
        rounded = f32::from_bits(odd).copysign(rounded);
    }
    half::f16::from_f32(rounded).to_f32()
}

/// Composes eight binary16 lanes using the supplied native lane update.
pub fn linear_binary16_lanes<T: Tensor>(
    input: &T,
    weight: &T,
    context: &T::Context,
    update: impl Fn(&T, &T, &T, &T::Context) -> Result<T, Error>,
) -> Result<T, Error> {
    let &[rows, width] = input.shape() else {
        return Err(Error::backend("FP16 projection requires a matrix input"));
    };
    let &[outputs, weight_width] = weight.shape() else {
        return Err(Error::backend("FP16 projection requires a matrix weight"));
    };
    if width <= 0 || width != weight_width {
        return Err(Error::backend("invalid FP16 projection feature width"));
    }
    let padding = (8 - width % 8) % 8;
    let padded_width = width
        .checked_add(padding)
        .ok_or_else(|| Error::backend("FP16 projection padded width overflows"))?;
    let prepare = |value: &T| {
        let value = value
            .cast_float(TensorElementType::F16, context)?
            .cast_float(TensorElementType::F32, context)?;
        if padding == 0 {
            Ok(value)
        } else {
            T::pad(&value, &[(0, 0), (0, padding)], PadMode::Constant, context)
        }
    };
    let input = prepare(input)?;
    let weight = prepare(weight)?;
    let mut lanes = T::full_f32(0., &[rows, outputs, 8], context)?;
    for start in (0..padded_width).step_by(8) {
        let slice = [Index::Full, Index::Range(start, start + 8)];
        let x = input
            .index(&slice, context)?
            .reshape(&[rows, 1, 8], context)?;
        let y = weight
            .index(&slice, context)?
            .reshape(&[1, outputs, 8], context)?;
        lanes = update(&x, &y, &lanes, context)?;
    }
    let combined = lanes
        .index(&[Index::Full, Index::Full, Index::Range(0, 4)], context)?
        .add(
            &lanes.index(&[Index::Full, Index::Full, Index::Range(4, 8)], context)?,
            context,
        )?;
    let lane = |i| combined.index(&[Index::Full, Index::Full, Index::At(i)], context);
    lane(0)?
        .add(&lane(1)?, context)?
        .add(&lane(2)?.add(&lane(3)?, context)?, context)
}

fn pairwise_sum4([a, b, c, d]: [f32; 4]) -> f32 {
    (a + b) + (c + d)
}

// The macOS ARM reduction merges the partial sums in a different order
// for a single block and for a sequence of blocks.
fn layer_norm_sum(row: &[f32], squared: bool) -> f32 {
    let (blocks, _) = row.as_chunks::<32>();
    if let [block] = blocks {
        let lanes = std::array::from_fn(|i| {
            let term = |group: usize| {
                let x = block[4 * group + i];
                let y = block[4 * (group + 4) + i];
                if squared {
                    y.mul_add(y, x * x)
                } else {
                    x
                }
            };
            let mut sum = (term(0) + term(2)) + (term(1) + term(3));
            if !squared {
                for group in 4..8 {
                    sum += block[4 * group + i];
                }
            }
            sum
        });
        return pairwise_sum4(lanes);
    }
    let [first, middle @ .., last] = blocks else {
        unreachable!()
    };
    let mut head = [0.0f32; 16];
    let mut tail = [0.0f32; 16];
    for i in 0..16 {
        if squared {
            head[i] = first[i] * first[i];
            tail[i] = first[16 + i] * first[16 + i];
        } else {
            head[i] = first[i] + first[16 + i];
        }
    }
    for block in middle {
        for i in 0..16 {
            if squared {
                head[i] = block[i].mul_add(block[i], head[i]);
                tail[i] = block[16 + i].mul_add(block[16 + i], tail[i]);
            } else {
                head[i] += block[i];
                tail[i] += block[16 + i];
            }
        }
    }
    for i in 0..16 {
        if squared {
            head[i] = last[i].mul_add(last[i], head[i]) + tail[i];
            head[i] = last[16 + i].mul_add(last[16 + i], head[i]);
        } else {
            head[i] += tail[i];
            head[i] += last[i];
            head[i] += last[16 + i];
        }
    }
    let lanes = std::array::from_fn(|i| (head[i] + head[i + 8]) + (head[i + 4] + head[i + 12]));
    pairwise_sum4(lanes)
}

/// Centers and normalizes an FP32 row in the blocked-moments profile.
/// The row must have a positive width divisible by 32.
pub fn normalize_blocked_f32(row: &mut [f32], epsilon: f32) {
    let width = row.len() as f32;
    let mean = layer_norm_sum(row, false) / width;
    for value in &mut *row {
        *value -= mean;
    }
    let variance = layer_norm_sum(row, true) / width;
    let inv = (variance + epsilon).sqrt().recip();
    for value in row {
        *value *= inv;
    }
}

/// Row-major sine/cosine pairs for the FP32 recurrence profile.
pub fn recurrent_rotary_tables(
    sequence: usize,
    width: usize,
    base: f32,
    scale: f32,
    offset: i32,
) -> Vec<(f32, f32)> {
    let mut table = Vec::with_capacity(sequence * (width / 2));
    table.extend(recurrent_rotary_pairs(sequence, width, base, scale, offset));
    table
}

/// Yields row-major sine/cosine pairs without materializing an interleaved table.
pub fn recurrent_rotary_pairs(
    sequence: usize,
    width: usize,
    base: f32,
    scale: f32,
    offset: i32,
) -> impl Iterator<Item = (f32, f32)> {
    recurrent_rotary_pairs_with(sequence, width, base, scale, offset, None)
}

/// Uses an explicit paired binary32 function when required by the rotary arithmetic.
pub fn recurrent_rotary_pairs_with(
    sequence: usize,
    width: usize,
    base: f32,
    scale: f32,
    offset: i32,
    paired: Option<fn(f32) -> (f32, f32)>,
) -> impl Iterator<Item = (f32, f32)> {
    let pair = paired.unwrap_or(libm::sincosf);
    let step = base.powf(-2. / width as f32);
    (0..sequence).flat_map(move |position| {
        rotary_angles((i64::from(offset) + position as i64) as f32, width, step)
            .map(move |angle| pair(angle * scale))
    })
}

fn rotary_angles(position: f32, width: usize, step: f32) -> impl Iterator<Item = f32> {
    let mut angle = position;
    (0..width / 2).map(move |_| {
        let current = angle;
        angle *= step;
        current
    })
}

/// Composes the per-operation rounding boundaries of capped, masked attention.
pub fn capped_attention_probabilities<T: crate::Tensor>(
    logits: &T,
    mask: &T,
    softcap: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    softcap_attention_scores(logits, softcap, context)?
        .add(mask, context)?
        .softmax_axis(-1, false, context)
}

/// Applies a positive tanh cap to scaled scores before masking.
pub fn softcap_attention_scores<T: crate::Tensor>(
    scores: &T,
    softcap: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    if !softcap.is_finite() || softcap <= 0. {
        return Err(crate::Error::backend(
            "attention softcap must be finite and positive",
        ));
    }
    scores
        .multiply_scalar(softcap.recip(), context)?
        .tanh(context)?
        .multiply_scalar(softcap, context)
}

/// FP32 reduction order for a depthwise filter in oldest-to-newest tap order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthwiseTapReduction {
    /// Accumulate the rounded products into one sum.
    Sequential,
    /// Accumulate complete quartets in four lanes and append leftover taps to lane zero.
    FourLane,
}

/// Sums depthwise products from padded `[batch, time, channels]` input and
/// `[channels, taps, 1]` weights. Both operands and the result are FP32.
pub fn depthwise_f32_sum<T: Tensor>(
    input: &T,
    weight: &T,
    dilation: i32,
    reduction: DepthwiseTapReduction,
    context: &T::Context,
) -> Result<T, Error> {
    let ([batch, time, channels], [outputs, taps, 1]) = (input.shape(), weight.shape()) else {
        return Err(Error::backend(
            "depthwise FP32 sum requires rank-three input and per-channel taps",
        ));
    };
    let history = taps
        .checked_sub(1)
        .and_then(|t| t.checked_mul(dilation))
        .filter(|&h| h >= 0 && h < *time);
    if *channels != *outputs
        || *channels <= 0
        || *batch <= 0
        || *taps <= 0
        || dilation <= 0
        || input.element_type() != Some(TensorElementType::F32)
        || weight.element_type() != input.element_type()
    {
        return Err(Error::backend("invalid depthwise FP32 sum operands"));
    }
    let tokens = time
        - history.ok_or_else(|| Error::backend("depthwise FP32 filter exceeds padded input"))?;
    if let Some(output) =
        T::try_depthwise_f32_sum(input, weight, tokens, dilation, reduction, context)?
    {
        return Ok(output);
    }
    let prototype = input.index(
        &[Index::Full, Index::Range(0, tokens), Index::Full],
        context,
    )?;
    let lanes = if reduction == DepthwiseTapReduction::FourLane {
        4
    } else {
        1
    };
    let mut sums = vec![T::zeros_like(&prototype, context)?; lanes];
    for tap in 0..*taps {
        let start = tap * dilation;
        let values = input.index(
            &[
                Index::Full,
                Index::Range(start, start + tokens),
                Index::Full,
            ],
            context,
        )?;
        let gain = weight
            .index(&[Index::Full, Index::At(tap), Index::At(0)], context)?
            .reshape(&[1, 1, *channels], context)?;
        let lane = if lanes == 4 && tap < taps / 4 * 4 {
            tap as usize % 4
        } else {
            0
        };
        sums[lane] = sums[lane].add(&values.multiply(&gain, context)?, context)?;
    }
    let mut sums = sums.into_iter();
    let first = sums.next().expect("at least one depthwise sum");
    sums.try_fold(first, |sum, next| sum.add(&next, context))
}
