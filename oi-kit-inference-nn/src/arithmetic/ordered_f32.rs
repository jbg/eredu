//! Scalar reference for ordered binary32 attention and activation arithmetic.

// The ARM vector exponential computes 2^n * (1 + p(remainder)).
// Range reduction and polynomial coefficients are from Arm Optimized Routines
// via ggml. See THIRD-PARTY-NOTICES.
/// Exponential for the four-lane FP32 arithmetic.
pub fn exp(x: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.;
    const LN_2_HIGH: f32 = f32::from_bits(0x3f31_7200);
    const LN_2_LOW: f32 = f32::from_bits(0x35bf_be8e);
    let biased = x.mul_add(std::f32::consts::LOG2_E, SHIFT);
    let n = biased - SHIFT;
    if !x.is_finite() || n.abs() > 126. {
        return x.exp();
    }
    let b = (-n).mul_add(LN_2_LOW, (-n).mul_add(LN_2_HIGH, x));
    let scale = f32::from_bits((biased.to_bits() << 23).wrapping_add(1f32.to_bits()));
    let b2 = b * b;
    let low = b.mul_add(f32::from_bits(0x3e2a_af33), f32::from_bits(0x3eff_fedb));
    let high = b.mul_add(f32::from_bits(0x3c07_2010), f32::from_bits(0x3d2b_9f17));
    let adjustment = high
        .mul_add(b2, low)
        .mul_add(b2, f32::from_bits(0x3f7f_fff6) * b);
    scale.mul_add(adjustment, scale)
}

/// Applies SiLU with the vector exponential on complete four-value groups.
pub fn silu(row: &mut [f32]) {
    let (groups, tail) = row.as_chunks_mut::<4>();
    for x in groups.iter_mut().flatten() {
        *x /= 1. + exp(-*x);
    }
    for x in tail {
        *x /= 1. + (-*x).exp();
    }
}

/// Evaluates the direct FP32 sigmoid with separate exponential, sum and quotient.
pub fn scalar_sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Clips each final-axis vector with the selected FP32 norm and scaling order.
pub fn l2_clip<T: crate::Tensor>(
    input: &T,
    gain: Option<&T>,
    threshold: f32,
    epsilon: f32,
    arithmetic: crate::L2ClipArithmetic,
    output: crate::TensorElementType,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let input = input.cast_float(crate::TensorElementType::F32, context)?;
    let input = match gain {
        Some(gain) => input.multiply(
            &gain.cast_float(crate::TensorElementType::F32, context)?,
            context,
        )?,
        None => input,
    };
    if arithmetic != crate::L2ClipArithmetic::Blocked {
        let width = input
            .shape()
            .last()
            .copied()
            .filter(|&w| w > 0)
            .ok_or_else(|| crate::Error::backend("L2 clipping requires a positive final axis"))?;
        let mut values = input.to_f32_vec(context)?;
        for row in values.chunks_exact_mut(width as usize) {
            let mut sum = 0.0f32;
            let mut tail = &row[..];
            if arithmetic == crate::L2ClipArithmetic::FourLane {
                let (vectors, remainder) = row.as_chunks::<4>();
                let mut lanes = [0.0; 4];
                for vector in vectors {
                    for (lane, value) in lanes.iter_mut().zip(vector) {
                        *lane += value * value;
                    }
                }
                sum = lanes.into_iter().sum();
                tail = remainder;
            }
            for value in tail {
                sum += value * value;
            }
            let factor = ((sum.sqrt() + epsilon).recip() * threshold).clamp(0.0, 1.0);
            for value in row {
                *value *= factor;
            }
        }
        return T::from_f32_slice(&values, input.shape(), context)?.cast_float(output, context);
    }
    let scalar = |value| T::full_f32(value, &[1], context);
    let norm = T::ordered_f32_sum_last(&input.square(context)?, context)?
        .sqrt(context)?
        .add(&scalar(epsilon)?, context)?;
    let scale =
        scalar(threshold)?
            .divide(&norm, context)?
            .clip(&scalar(0.0)?, &scalar(1.0)?, context)?;
    input.multiply(&scale, context)?.cast_float(output, context)
}

/// Applies input-precision RMS with an implicit unit gain.
pub fn unit_rms<B: crate::NeuralBackend>(
    input: &B::Tensor,
    epsilon: f32,
    context: &<B::Tensor as crate::Tensor>::Context,
) -> Result<B::Tensor, crate::Error> {
    use crate::Tensor;
    let width = input
        .shape()
        .last()
        .copied()
        .filter(|&width| width > 0)
        .ok_or_else(|| crate::Error::backend("ordered RMS requires a positive final axis"))?;
    let gain = B::Tensor::full_f32(1.0, &[width], context)?;
    B::rms_norm_with_weight(input, &gain, epsilon, context)
}

/// Applies an ordered FP32 sigmoid followed by a separate product.
pub fn sigmoid_product<T: crate::Tensor>(
    logits: &T,
    values: &T,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let gate = T::scalar_f32_activation(logits, super::ScalarF32Activation::Sigmoid, context)?;
    values.multiply(&gate, context)
}

/// Applies FP32 SwiGLU softcaps using rounded reciprocal scales.
pub fn softcapped_silu<T: crate::Tensor>(
    gate: &T,
    up: &T,
    gate_cap: f32,
    up_cap: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    if gate.shape() != up.shape()
        || [gate, up]
            .into_iter()
            .any(|tensor| tensor.element_type() != Some(crate::TensorElementType::F32))
        || [gate_cap, up_cap]
            .into_iter()
            .any(|cap| !cap.is_finite() || cap <= 0.0)
    {
        return Err(crate::Error::backend(
            "ordered softcaps require matching FP32 projections and positive finite caps",
        ));
    }
    let gate_inverse = gate_cap.recip();
    let up_inverse = up_cap.recip();
    let mut values = gate.to_f32_vec(context)?;
    for (gate, up) in values.iter_mut().zip(up.to_f32_vec(context)?) {
        let raw = *gate;
        let capped_gate = (raw * gate_inverse).tanh() * gate_cap;
        let capped_up = (up * up_inverse).tanh() * up_cap;
        *gate = (capped_gate * scalar_sigmoid(raw)) * capped_up;
    }
    T::from_f32_slice(&values, gate.shape(), context)
}

/// Applies the FP32 divide, scalar tanh and multiply of a tanh softcap.
pub(crate) fn divided_tanh_cap<T: crate::Tensor>(
    input: &T,
    bound: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    map_scalar(input, context, |value| (value / bound).tanh() * bound)
}

/// Applies erf GELU with FP32 argument, error-function result, and affine steps.
pub fn gelu<T: crate::Tensor>(input: &T, context: &T::Context) -> Result<T, crate::Error> {
    gelu_with_erf(input, context, |x| libm::erf(f64::from(x)) as f32)
}

/// Applies the shared FP32 GELU arithmetic using a scalar error function.
pub fn gelu_with_erf<T: crate::Tensor>(
    input: &T,
    context: &T::Context,
    erf: impl Fn(f32) -> f32,
) -> Result<T, crate::Error> {
    map_scalar(input, context, |value| {
        let argument = value * std::f32::consts::FRAC_1_SQRT_2;
        (0.5 * value) * (1.0 + erf(argument))
    })
}

/// Samples a flattened FP32 spatial table in the requested output order.
/// Half-pixel coordinates divide by the rounded destination-to-source scale.
/// The four-corner blend retains its explicit FP32 rounding and fusion order.
pub fn bilinear_table<T: crate::Tensor>(
    table: &T,
    [source_height, source_width]: [usize; 2],
    [height, width]: [usize; 2],
    positions: &[(usize, usize)],
    context: &T::Context,
) -> Result<T, crate::Error> {
    let invalid = || crate::Error::backend("invalid ordered FP32 bilinear table geometry");
    let [source_rows, features] = *table.shape() else {
        return Err(invalid());
    };
    if [source_height, source_width, height, width].contains(&0)
        || source_rows <= 0
        || features <= 0
        || source_height.checked_mul(source_width) != Some(source_rows as usize)
        || table.element_type() != Some(crate::TensorElementType::F32)
        || positions.iter().any(|&(y, x)| y >= height || x >= width)
    {
        return Err(invalid());
    }
    let output_rows = i32::try_from(positions.len()).map_err(crate::Error::from)?;
    if positions.is_empty() {
        return T::from_f32_slice(&[], &[0, features], context);
    }
    let channels = features as usize;
    table.with_f32_values(context, |values| {
        T::init_f32(&[output_rows, features], context, |output| {
            let row = |y, x| &values[(y * source_width + x) * channels..][..channels];
            let y_scale = height as f32 / source_height as f32;
            let x_scale = width as f32 / source_width as f32;
            let axis = |index: usize, scale: f32, extent: usize| {
                let coordinate = (index as f32 + 0.5) / scale - 0.5;
                let lower = coordinate.floor();
                let lo = (lower as usize).min(extent - 1);
                let hi = ((lower + 1.0) as usize).min(extent - 1);
                (lo, hi, (coordinate - lo as f32).clamp(0.0, 1.0))
            };
            for (&(y, x), dst) in positions.iter().zip(output.chunks_exact_mut(channels)) {
                if height == source_height && width == source_width {
                    dst.copy_from_slice(row(y, x));
                    continue;
                }
                let (y0, y1, dy) = axis(y, y_scale, source_height);
                let (x0, x1, dx) = axis(x, x_scale, source_width);
                let x0_weight = 1.0 - dx;
                let y0_weight = 1.0 - dy;
                let corners = row(y0, x0)
                    .iter()
                    .zip(row(y0, x1))
                    .zip(row(y1, x0))
                    .zip(row(y1, x1));
                for (value, (((&a, &b), &c), &d)) in dst.iter_mut().zip(corners) {
                    let top = (a * x0_weight).mul_add(y0_weight, (b * dx) * y0_weight);
                    let with_left = (c * x0_weight).mul_add(dy, top);
                    *value = (d * dx).mul_add(dy, with_left);
                }
            }
        })
    })
}

/// Rotates FP32 `[tokens, heads, features]` rows in adjacent pairs. Angle tables
/// are token-major and each pair fuses the product of its first input.
pub fn rotate_interleaved<T: crate::Tensor>(
    input: &T,
    cosines: &[f32],
    sines: &[f32],
    context: &T::Context,
) -> Result<T, crate::Error> {
    let invalid = || crate::Error::backend("invalid FP32 interleaved rotary geometry");
    let &[tokens, heads, width] = input.shape() else {
        return Err(invalid());
    };
    if tokens <= 0
        || heads <= 0
        || width <= 0
        || width % 2 != 0
        || input.element_type() != Some(crate::TensorElementType::F32)
    {
        return Err(invalid());
    }
    let (tokens, heads, width) = (tokens as usize, heads as usize, width as usize);
    let pairs = width / 2;
    if cosines.len() != tokens * pairs || sines.len() != cosines.len() {
        return Err(invalid());
    }
    let mut values = input.to_f32_vec(context)?;
    for (token, row) in values.chunks_exact_mut(heads * width).enumerate() {
        let cosines = &cosines[token * pairs..][..pairs];
        let sines = &sines[token * pairs..][..pairs];
        for head in row.chunks_exact_mut(width) {
            for (([real, imaginary], &cosine), &sine) in head
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(cosines)
                .zip(sines)
            {
                let (x, y) = (*real, *imaginary);
                *real = x.mul_add(cosine, -(y * sine));
                *imaginary = x.mul_add(sine, y * cosine);
            }
        }
    }
    T::from_f32_slice(&values, input.shape(), context)
}

pub(crate) fn map_scalar<T: crate::Tensor>(
    input: &T,
    context: &T::Context,
    operation: impl Fn(f32) -> f32,
) -> Result<T, crate::Error> {
    let mut values = input.to_f32_vec(context)?;
    for value in &mut values {
        *value = operation(*value);
    }
    T::from_f32_slice(&values, input.shape(), context)
}

/// Normalizes a nonempty row with the blocked FP32 exponential and FP64 mass.
/// The caller supplies visible scores or negative infinity as the mask.
pub fn softmax(row: &mut [f32]) {
    softmax_with_tail(row, false, None);
}

/// Normalizes a row with a zero-logit sink added to the mass after reduction.
pub fn softmax_with_zero_sink(row: &mut [f32]) {
    softmax_with_tail(row, false, Some(0.0));
}

fn softmax_with_tail(row: &mut [f32], scalar_tail: bool, sink: Option<f32>) {
    let max = row
        .iter()
        .copied()
        .fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
    let (groups, tail) = row.as_chunks_mut::<4>();
    let mut sum = 0.0f64;
    for group in groups {
        for x in group.iter_mut() {
            *x = exp(*x - max);
        }
        sum += f64::from(sum4(*group));
    }
    if scalar_tail {
        for x in tail {
            *x = (*x - max).exp();
            sum += f64::from(*x);
        }
    } else {
        // A partial vector contributes zero in its unused probability lanes.
        let mut last = [0.; 4];
        for (x, lane) in tail.iter_mut().zip(&mut last) {
            *x = exp(*x - max);
            *lane = *x;
        }
        sum += f64::from(sum4(last));
    }
    if let Some(sink) = sink {
        sum += f64::from((sink - max).exp());
    }
    let inverse = sum.recip() as f32;
    for x in row {
        *x *= inverse;
    }
}

/// Pairwise sum of four FP32 lanes.
pub fn sum4([a, b, c, d]: [f32; 4]) -> f32 {
    (a + b) + (c + d)
}

/// Lane count for the value product of an unpartitioned query batch.
pub const fn attention_value_lanes(query_rows: u64) -> usize {
    if query_rows >= 4 {
        4
    } else {
        16
    }
}

/// Fused dot with four or sixteen lanes and a fixed pairwise merge.
/// The caller selects whether the tail occupies its original lanes.
pub fn dot<const N: usize>(a: &[f32], b: &[f32], pad: bool) -> f32 {
    let mut lanes = [0.; N];
    let aligned = a.len() / N * N;
    let end = if pad { a.len() } else { aligned };
    for (a, b) in a[..end].chunks(N).zip(b[..end].chunks(N)) {
        for ((sum, &a), &b) in lanes.iter_mut().zip(a).zip(b) {
            *sum = a.mul_add(b, *sum);
        }
    }
    let mut sum = reduce_dot_lanes(&mut lanes);
    for (&a, &b) in a[end..].iter().zip(&b[end..]) {
        sum = a.mul_add(b, sum);
    }
    sum
}

/// Merges four or sixteen FP32 lanes.
pub fn reduce_dot_lanes(lanes: &mut [f32]) -> f32 {
    for step in [8, 4] {
        if lanes.len() > step {
            for lane in 0..step {
                lanes[lane] += lanes[lane + step];
            }
        }
    }
    sum4(lanes[..4].try_into().expect("four dot product lanes"))
}

/// A sixteen-lane dot with scalar accumulation after the last complete group.
pub fn unpacked_dot(a: &[f32], b: &[f32]) -> f32 {
    dot::<16>(a, b, false)
}

/// A single full FP32 matrix accumulates features in order. Short matrices
/// and independent batches use the sixteen-lane vector dot.
pub fn uses_matrix_dot(input_shape: &[i32], outputs: i32) -> bool {
    matches!(input_shape, [batch @ .., rows, width]
        if (*rows).min(*width).min(outputs) >= 32 && batch.iter().all(|&extent| extent == 1))
}

/// Projects rows with the ordered matrix or vector reduction for their geometry.
pub fn project_rows<T: crate::Tensor>(
    input: &T,
    weights: &T,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let matrix =
        matches!(weights.shape(), [outputs, _] if uses_matrix_dot(input.shape(), *outputs));
    let dot = if matrix {
        |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0.0, |sum, (&a, &b)| a.mul_add(b, sum))
    } else {
        unpacked_dot
    };
    project_rows_with(input, weights, context, dot)
}

/// Projects binary16-rounded samples against FP32 weights. Each 64-value
/// block dot rounds to FP32 before its contribution is accumulated in FP64.
pub fn project_half_rounded_rows<T: crate::Tensor>(
    input: &T,
    weights: &T,
    context: &T::Context,
) -> Result<T, crate::Error> {
    project_rows_with(input, weights, context, |samples, weight| {
        samples
            .chunks(64)
            .zip(weight.chunks(64))
            .map(|(sample, weight)| f64::from(unpacked_dot(sample, weight)))
            .sum::<f64>() as f32
    })
}

fn project_rows_with<T: crate::Tensor>(
    input: &T,
    weights: &T,
    context: &T::Context,
    dot: impl Fn(&[f32], &[f32]) -> f32,
) -> Result<T, crate::Error> {
    let shape = super::f32_projection_shape(input, weights)?;
    let width = weights.dim(1) as usize;
    let outputs = weights.dim(0) as usize;
    input.with_f32_values(context, |input| {
        weights.with_f32_values(context, |weights| {
            T::init_f32(&shape, context, |values| {
                for (row, result) in input
                    .chunks_exact(width)
                    .zip(values.chunks_exact_mut(outputs))
                {
                    for (dst, weight) in result.iter_mut().zip(weights.chunks_exact(width)) {
                        *dst = dot(row, weight);
                    }
                }
            })
        })
    })
}

/// Reduces FP32 rows with alternating sixteen-lane accumulators and a
/// pairwise merge. The remaining values enter the merged four lanes.
/// The reduced axis is retained for broadcasting.
pub fn sum_last<T: crate::Tensor>(input: &T, context: &T::Context) -> Result<T, crate::Error> {
    let mut shape = input.shape().to_vec();
    let width = shape
        .last_mut()
        .filter(|width| **width > 0)
        .ok_or_else(|| crate::Error::backend("ordered row sum needs a positive final axis"))?;
    let row_width = *width as usize;
    *width = 1;
    let values = input.to_f32_vec(context)?;
    let sums = values
        .chunks_exact(row_width)
        .map(sum_row)
        .collect::<Vec<_>>();
    T::from_f32_slice(&sums, &shape, context)
}

/// Sums a row with the shared blocked FP32 reduction.
pub fn sum_row(row: &[f32]) -> f32 {
    let add = |output: &mut [f32], input: &[f32]| {
        for (sum, value) in output.iter_mut().zip(input) {
            *sum += value;
        }
    };
    let blocks = row.len() / 16;
    let paired_blocks = if blocks == 1 { 1 } else { blocks & !1 };
    let (blocked, tail) = row.split_at(paired_blocks * 16);
    let mut lanes = [0.0; 4];
    if let Some((first, rest)) = blocked.as_chunks::<16>().0.split_first() {
        let mut main = *first;
        if let Some((second, rest)) = rest.split_first() {
            add(&mut main, second);
            let pairs = rest.as_chunks::<2>().0;
            if let Some(([even, odd], earlier)) = pairs.split_last() {
                let mut secondary = [0.0; 16];
                for [even, odd] in earlier {
                    add(&mut main, even);
                    add(&mut secondary, odd);
                }
                add(&mut main, &secondary);
                add(&mut main, even);
                add(&mut main, odd);
            }
        }
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = (main[i] + main[i + 8]) + (main[i + 4] + main[i + 12]);
        }
    }
    let (groups, tail) = tail.as_chunks::<4>();
    for group in groups {
        add(&mut lanes, group);
    }
    let (pairs, tail) = tail.as_chunks::<2>();
    if let Some(pair) = pairs.first() {
        add(&mut lanes, pair);
    }
    if let Some(&last) = tail.first() {
        lanes[0] += last;
    }
    sum4(lanes)
}

fn row_matrix_dot(a: &[f32], b: &[f32], output_rows: usize, query_count: usize) -> f32 {
    if query_count >= 4 && output_rows.is_multiple_of(4) && a.len().is_multiple_of(4) {
        return dot::<4>(a, b, false);
    }
    // The vector dot rounds leftover groups of four products before summation.
    // The final scalar products use fused multiply-add.
    let lanes_end = a.len() / 16 * 16;
    let rounded_end = a.len() / 4 * 4;
    let mut sum = unpacked_dot(&a[..lanes_end], &b[..lanes_end]);
    for (&a, &b) in a[lanes_end..rounded_end]
        .iter()
        .zip(&b[lanes_end..rounded_end])
    {
        sum += a * b;
    }
    for (&a, &b) in a[rounded_end..].iter().zip(&b[rounded_end..]) {
        sum = a.mul_add(b, sum);
    }
    sum
}

fn value_scratch_rows(tokens: usize, width: usize, query_count: usize) -> usize {
    if query_count >= 4 && tokens.is_multiple_of(4) && width.is_multiple_of(4) {
        4
    } else if tokens >= 16 {
        16
    } else {
        0
    }
}

/// Number of host FP32 elements held by one unmasked self-attention call.
/// The query buffer also holds the output. All heads share the softmax row
/// and value-product scratch.
pub fn unmasked_self_attention_host_elements(
    batch_heads: usize,
    tokens: usize,
    width: usize,
) -> Option<usize> {
    let inputs = batch_heads
        .checked_mul(tokens)?
        .checked_mul(width)?
        .checked_mul(3)?;
    let scratch = value_scratch_rows(tokens, width, tokens).checked_mul(width)?;
    inputs.checked_add(tokens)?.checked_add(scratch)
}

// Each output feature follows row_matrix_dot's reduction order. Visiting all
// features of a value row together keeps the innermost operations contiguous.
fn attention_value_row<'a>(
    mut rows: impl Iterator<Item = &'a [f32]>,
    mut scores: &[f32],
    output: &mut [f32],
    lanes: &mut [f32],
) {
    let width = output.len();
    if lanes.is_empty() {
        output.fill(0.0);
    } else {
        let lane_count = lanes.len() / width;
        let blocks = scores.chunks_exact(lane_count);
        scores = blocks.remainder();
        lanes.fill(0.0);
        for block in blocks {
            for ((&score, row), lane) in block
                .iter()
                .zip(rows.by_ref())
                .zip(lanes.chunks_exact_mut(width))
            {
                for (sum, &value) in lane.iter_mut().zip(row) {
                    *sum = value.mul_add(score, *sum);
                }
            }
        }
        for step in [8, 4] {
            if lane_count > step {
                let (low, high) = lanes.split_at_mut(step * width);
                for (sum, &value) in low.iter_mut().zip(high.iter()) {
                    *sum += value;
                }
            }
        }
        for (i, dest) in output.iter_mut().enumerate() {
            *dest = sum4([
                lanes[i],
                lanes[width + i],
                lanes[2 * width + i],
                lanes[3 * width + i],
            ]);
        }
    }
    let (rounded, fused) = scores.split_at(scores.len() / 4 * 4);
    for (&score, row) in rounded.iter().zip(rows.by_ref()) {
        for (sum, &value) in output.iter_mut().zip(row) {
            *sum += value * score;
        }
    }
    for (&score, row) in fused.iter().zip(rows) {
        for (sum, &value) in output.iter_mut().zip(row) {
            *sum = value.mul_add(score, *sum);
        }
    }
}

/// Computes unmasked FP32 self-attention for equal `[batch, heads, tokens,
/// features]` inputs. Keys and values reduce in their supplied token order.
/// The score product uses sixteen fused lanes. The softmax uses a scalar tail
/// and FP64 mass. Only a single probability row is retained at a time.
pub fn unmasked_self_attention<T: crate::Tensor>(
    query: &T,
    key: &T,
    value: &T,
    scale: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let invalid = || crate::Error::backend("invalid ordered FP32 self-attention geometry");
    let shape = query.shape();
    let &[batch, heads, tokens, width] = shape else {
        return Err(invalid());
    };
    if [batch, heads, tokens, width].iter().any(|&axis| axis <= 0)
        || !scale.is_finite()
        || scale <= 0.0
        || [query, key, value].iter().any(|tensor| {
            tensor.shape() != shape || tensor.element_type() != Some(crate::TensorElementType::F32)
        })
    {
        return Err(invalid());
    }
    let (tokens, width) = (tokens as usize, width as usize);
    let head_len = tokens * width;
    let mut queries = query.to_f32_vec(context)?;
    let keys = key.to_f32_vec(context)?;
    let values = value.to_f32_vec(context)?;
    let mut probabilities = vec![0.0; tokens];
    let mut lanes = vec![0.0; value_scratch_rows(tokens, width, tokens) * width];
    for ((queries, keys), values) in queries
        .chunks_exact_mut(head_len)
        .zip(keys.chunks_exact(head_len))
        .zip(values.chunks_exact(head_len))
    {
        for query in queries.chunks_exact_mut(width) {
            for (probability, key) in probabilities.iter_mut().zip(keys.chunks_exact(width)) {
                *probability = dot::<16>(query, key, false) * scale;
            }
            softmax_with_tail(&mut probabilities, true, None);
            attention_value_row(
                values.chunks_exact(width),
                &probabilities,
                query,
                &mut lanes,
            );
        }
    }
    T::from_f32_slice(&queries, shape, context)
}

/// Validates the row bank and returns its batch, position, entry and feature dimensions.
pub fn row_mix_shape<T: crate::Tensor>(
    values: &T,
    queries: &T,
    query_count: i32,
    scale: f32,
) -> Result<[i32; 4], crate::Error> {
    let [batch, tokens, rows, features] = *values.shape() else {
        return Err(crate::Error::backend("expected a row bank for mixing"));
    };
    if batch < 0
        || tokens < 0
        || !scale.is_finite()
        || [values, queries]
            .into_iter()
            .any(|value| value.element_type() != Some(crate::TensorElementType::F32))
        || rows <= 0
        || features <= 0
        || query_count <= 0
        || !(queries.shape() == [query_count, features]
            || (query_count == 1 && queries.shape() == [features]))
    {
        return Err(crate::Error::backend("invalid row mixture geometry"));
    }
    Ok([batch, tokens, rows, features])
}

/// Queries an FP32 bank of rows independently at each batch and token position.
pub fn mix_rows<T: crate::Tensor>(
    values: &T,
    queries: &T,
    query_count: i32,
    scale: f32,
    context: &T::Context,
) -> Result<T, crate::Error> {
    let [batch, tokens, rows, features] = row_mix_shape(values, queries, query_count, scale)?;
    let shape = [batch, tokens, query_count, features];
    if batch == 0 || tokens == 0 {
        return T::from_f32_slice(&[], &shape, context);
    }
    let values = values.to_f32_vec(context)?;
    let queries = queries.to_f32_vec(context)?;
    let width = features as usize;
    let row_count = rows as usize;
    let query_count_usize = query_count as usize;
    let mut scores = vec![0.0; row_count];
    let banks = values.chunks_exact(row_count * width);
    // Tile the feature axis so the reduction scratch stays in cache even for wide banks.
    let lane_count = value_scratch_rows(row_count, width, query_count_usize);
    let tile = if lane_count == 0 {
        width
    } else {
        width.min(128)
    };
    let mut lanes = vec![0.0; lane_count * tile];
    T::init_f32(&shape, context, |output| {
        for (token, targets) in banks.zip(output.chunks_exact_mut(queries.len())) {
            for (query, target) in queries
                .chunks_exact(width)
                .zip(targets.chunks_exact_mut(width))
            {
                for (score, row) in scores.iter_mut().zip(token.chunks_exact(width)) {
                    *score = row_matrix_dot(row, query, row_count, query_count_usize) * scale;
                }
                softmax_with_tail(&mut scores, true, None);
                for (i, chunk) in target.chunks_mut(tile).enumerate() {
                    let lanes = &mut lanes[..lane_count * chunk.len()];
                    let start = i * tile;
                    let end = start + chunk.len();
                    let rows = token.chunks_exact(width).map(|row| &row[start..end]);
                    attention_value_row(rows, &scores, chunk, lanes);
                }
            }
        }
    })
}
