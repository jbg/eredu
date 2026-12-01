// Each group consumes its own value columns. Short rows also normalize their
// scores locally. Long rows share a previously normalized probability row.
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
uint heads = shape[0], kv_heads = shape[3], outputs = shape[5];
uint positions = ZERO_SINK ? values_shape[2] : shape[4];
uint leading = ZERO_SINK ? shape[11] : 0;
uint score_positions = positions + leading;
uint batch = row / heads, kv_head = (row % heads) / (heads / kv_heads);
size_t score_base = size_t(row) * (ZERO_SINK ? shape[10] : positions);
threadgroup float probabilities[CAPACITY];
threadgroup float masses[CAPACITY / 4];
threadgroup float group_maxima[THREADS / 32];
threadgroup float row_inverse;
threadgroup float partials[ZERO_SINK ? THREADS : 1];

if (!NORMALIZED) {
    float peak = ZERO_SINK ? 0.0f : -INFINITY;
    for (uint i = tid; i < score_positions; i += THREADS) peak = max(peak, attention_rows[score_base + i]);
    peak = simd_max(peak);
    if (tid % 32 == 0) group_maxima[tid / 32] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = group_maxima[0];
    for (uint group = 1; group < THREADS / 32; ++group) peak = max(peak, group_maxima[group]);

    uint groups = (score_positions + 3) / 4;
    for (uint group = tid; group < groups; group += THREADS) {
        uint i = group * 4;
        float4 exps = 0.0f;
        for (uint j = 0; j < 4 && i + j < score_positions; ++j) {
            exps[j] = vector_exp_f32(attention_rows[score_base + i + j] - peak);
            probabilities[i + j] = exps[j];
        }
        masses[group] = softmax_mass(exps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float high = 0.0f, low = 0.0f;
        for (uint group = 0; group < groups; ++group) add_softmax_mass(masses[group], high, low);
        if (ZERO_SINK) add_softmax_mass(ordered_exp_f32(-peak), high, low);
        row_inverse = softmax_inverse(high, low);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < score_positions; i += THREADS) probabilities[i] *= row_inverse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (ZERO_SINK) {
    // Each SIMD group handles one residue modulo four in the sixteen
    // ordered value chains. Its lanes load adjacent output columns.
    uint residue = tid / 32;
    uint channel = tid % 32;
    uint column = threadgroup_position_in_grid.z * 32 + channel;
    size_t base = batch * values_strides[0] + kv_head * values_strides[1]
                + column * values_strides[3];
    float sums[4] = {};
    if (column < outputs) {
        uint complete = positions / 16 * 16;
        #pragma clang loop unroll_count(8)
        for (uint position = 0; position < complete; position += 16) {
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                uint i = position + ((4 * k + residue - leading) & 15);
                float probability = NORMALIZED ? attention_rows[score_base + i + leading] : probabilities[i + leading];
                sums[k] = fma(probability, values[base + i * values_strides[2]], sums[k]);
            }
        }
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            uint i = complete + ((4 * k + residue - leading) & 15);
            if (i < positions) {
                float probability = NORMALIZED ? attention_rows[score_base + i + leading] : probabilities[i + leading];
                sums[k] = fma(probability, values[base + i * values_strides[2]], sums[k]);
            }
        }
    }
    partials[tid] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (residue == 0 && column < outputs) {
        float value = (partials[channel] + partials[channel + 32])
                    + (partials[channel + 64] + partials[channel + 96]);
        if (GATED) {
            size_t gate_index = batch * gate_logits_strides[0]
                + (row % heads) * gate_logits_strides[1] + column * gate_logits_strides[3];
            value = ordered_sigmoid_product(gate_logits[gate_index], value);
        }
        out[size_t(row) * outputs + column] = value;
    }
    return;
}

// Interleave two value columns so adjacent lanes load adjacent channels.
// The sixteen independent accumulators keep the separate product's order.
uint lane = (tid % 32) / 2;
uint column = threadgroup_position_in_grid.z * (THREADS / 16) + (tid / 32) * 2 + tid % 2;
if (column < outputs) {
    size_t value = batch * values_strides[0] + kv_head * values_strides[1]
                 + column * values_strides[2];
    float sum = 0.0f;
    for (uint i = lane; i < positions; i += 16) {
        float probability = NORMALIZED ? attention_rows[score_base + i] : probabilities[i];
        sum = fma(probability, values[value + i * values_strides[3]], sum);
    }
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    float pair = simd_shuffle_down(sum, 2);
    float third = simd_shuffle_down(sum, 4);
    float fourth = simd_shuffle_down(sum, 6);
    if (lane == 0) out[size_t(row) * outputs + column] = (sum + pair) + (third + fourth);
}
