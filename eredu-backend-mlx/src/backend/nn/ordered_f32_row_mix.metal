uint local_index = thread_position_in_threadgroup.x;
uint position = threadgroup_position_in_grid.y;
uint query = threadgroup_position_in_grid.z;
constexpr uint entries = ENTRIES, width = WIDTH, queries_count = QUERIES;
size_t bank = size_t(position) * entries * width;
size_t weights = size_t(query) * width;
threadgroup float probabilities[ENTRIES];

constexpr bool four_scores = queries_count >= 4 && entries % 4 == 0 && width % 4 == 0;
constexpr uint score_lanes = four_scores ? 4 : 16;
uint lane = local_index % score_lanes;
uint complete = width / score_lanes * score_lanes;
uint vector_end = width / 4 * 4;
for (uint first = 0; first < entries; first += THREADS / score_lanes) {
    uint entry = first + local_index / score_lanes;
    size_t start = bank + size_t(entry) * width;
    float sum = 0.0f;
    if (entry < entries) {
        // Independent loads can overlap while each lane retains its ordered FMA chain.
        #pragma clang loop unroll_count(four_scores ? 32 : 16)
        for (uint i = lane; i < complete; i += score_lanes)
            sum = fma(values[start + i], queries[weights + i], sum);
    }
    if (score_lanes == 16) {
        sum += simd_shuffle_down(sum, 8);
        sum += simd_shuffle_down(sum, 4);
    }
    float second = simd_shuffle_down(sum, 1);
    float third = simd_shuffle_down(sum, 2);
    float fourth = simd_shuffle_down(sum, 3);
    if (lane == 0 && entry < entries) {
        sum = (sum + second) + (third + fourth);
        for (uint i = complete; i < vector_end; ++i)
            sum += values[start + i] * queries[weights + i];
        for (uint i = vector_end; i < width; ++i)
            sum = fma(values[start + i], queries[weights + i], sum);
        probabilities[entry] = sum * scale[0];
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if (local_index == 0) {
    float peak = -INFINITY;
    for (uint entry = 0; entry < entries; ++entry)
        peak = max(peak, probabilities[entry]);
    float high = 0.0f, low = 0.0f;
    uint end = entries / 4 * 4;
    for (uint i = 0; i < end; i += 4) {
        float4 block;
        for (uint j = 0; j < 4; ++j) {
            block[j] = vector_exp_f32(probabilities[i + j] - peak);
            probabilities[i + j] = block[j];
        }
        add_softmax_mass(softmax_mass(block), high, low);
    }
    for (uint i = end; i < entries; ++i) {
        float probability = ordered_exp_f32(probabilities[i] - peak);
        probabilities[i] = probability;
        add_softmax_mass(probability, high, low);
    }
    float inverse = softmax_inverse(high, low);
    for (uint i = 0; i < entries; ++i) probabilities[i] *= inverse;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr bool four_values = four_scores;
uint value_lanes = four_values ? 4 : 16;
uint block_end = entries / value_lanes * value_lanes;
uint tail_end = entries / 4 * 4;
for (uint column = local_index; column < width; column += THREADS) {
    float sums[16] = {};
    for (uint entry = 0; entry < block_end; entry += value_lanes) {
        for (uint j = 0; j < value_lanes; ++j) {
            size_t index = bank + size_t(entry + j) * width + column;
            sums[j] = fma(values[index], probabilities[entry + j], sums[j]);
        }
    }
    if (!four_values) {
        for (uint j = 0; j < 8; ++j) sums[j] += sums[j + 8];
        for (uint j = 0; j < 4; ++j) sums[j] += sums[j + 4];
    }
    float value = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (uint i = block_end; i < tail_end; ++i)
        value += values[bank + size_t(i) * width + column] * probabilities[i];
    for (uint i = tail_end; i < entries; ++i)
        value = fma(values[bank + size_t(i) * width + column], probabilities[i], value);
    out[(size_t(position) * queries_count + query) * width + column] = value;
}
