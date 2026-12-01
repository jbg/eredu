// One threadgroup reuses each key and value load across adjacent query rows.
uint tid = thread_position_in_threadgroup.x;
uint tile = threadgroup_position_in_grid.y;
uint heads = shape[0], rows = shape[1], width = shape[2];
uint kv_heads = shape[3], positions = shape[4], outputs = shape[5];
uint tiles = (rows - 1) / QUERY_TILE + 1;
// Align a partial final tile to the last complete set of inputs. Only
// its previously unowned rows write output, so every inner loop stays fixed.
uint first_output = (tile % tiles) * QUERY_TILE;
uint first = min(first_output, rows - uint(QUERY_TILE));
uint head_row = tile / tiles;
uint head = head_row % heads, batch = head_row / heads;
uint kv_row = batch * kv_heads + head / (heads / kv_heads);
size_t first_row = size_t(head_row) * rows + first;
size_t key_base = size_t(kv_row) * positions * width;
threadgroup float probabilities[QUERY_TILE][CAPACITY];
threadgroup float masses[QUERY_TILE][CAPACITY / 4];
threadgroup float group_maxima[QUERY_TILE][THREADS / 32];
threadgroup float inverse[QUERY_TILE];

int64_t mask_base = 0;
if (MASK_MODE != 0) {
    mask_base = (mask_shape[0] == 1 ? 0 : batch * mask_strides[0])
              + (mask_shape[1] == 1 ? 0 : head * mask_strides[1]);
}
// Clip the tile to the union of its causal windows. Round the lower edge
// down to retain the absolute value-lane and four-element softmax groups.
int key_begin = 0;
uint key_end = positions;
if (MASK_MODE == 3) {
    long first_key = long(shape[6]) + first - long(shape[7]);
    key_end = uint(clamp(first_key + QUERY_TILE, 0L, long(positions)));
    int lower = shape[8] > 0 ? int(clamp(first_key + 1 - long(shape[8]), 0L, long(positions))) : 0;
    key_begin = lower - int((uint(shape[7]) + uint(lower)) % VALUE_LANES);
}
uint lane = tid % 16, end = width / 16 * 16;
uint span = key_end - key_begin;
for (uint slot = tid / 16; slot < span; slot += THREADS / 16) {
    int position = key_begin + int(slot);
    if (position < 0) {
        if (lane == 0) for (uint r = 0; r < QUERY_TILE; ++r) probabilities[r][slot] = -INFINITY;
        continue;
    }
    bool valid[QUERY_TILE];
    int64_t mask_index[QUERY_TILE];
    bool any_valid = false;
    for (uint r = 0; r < QUERY_TILE; ++r) {
        valid[r] = true;
        if (MASK_MODE == 3) {
            int distance = shape[6] + int(first + r) - (shape[7] + int(position));
            valid[r] = distance >= 0 && (shape[8] == 0 || distance < shape[8]);
            mask_index[r] = mask_base + (first + r) * mask_strides[2];
        } else if (MASK_MODE != 0) {
            mask_index[r] = mask_base + (mask_shape[2] == 1 ? 0 : (first + r) * mask_strides[2])
                    + (mask_shape[3] == 1 ? 0 : position * mask_strides[3]);
            if (MASK_MODE == 1) valid[r] = bool(mask[mask_index[r]]);
        }
        any_valid |= valid[r];
        if (lane == 0 && !valid[r]) probabilities[r][slot] = -INFINITY;
    }
    if (!any_valid) continue;
    size_t key = key_base + size_t(position) * width;
    float sums[QUERY_TILE] = {};
    for (uint i = lane; i < end; i += 16) {
        float k = keys[key + i];
        for (uint r = 0; r < QUERY_TILE; ++r)
            sums[r] = fma(query[(first_row + r) * width + i], k, sums[r]);
    }
    for (uint r = 0; r < QUERY_TILE; ++r) {
        float sum = sums[r];
        sum += simd_shuffle_down(sum, 8);
        sum += simd_shuffle_down(sum, 4);
        float pair = simd_shuffle_down(sum, 1);
        float third = simd_shuffle_down(sum, 2), fourth = simd_shuffle_down(sum, 3);
        if (lane == 0 && valid[r]) {
            float score = (sum + pair) + (third + fourth);
            for (uint i = end; i < width; ++i)
                score = fma(query[(first_row + r) * width + i], keys[key + i], score);
            score *= scale[0];
            if (MASK_MODE == 2) score += float(mask[mask_index[r]]);
            if (MASK_MODE == 3) {
                uint distance = shape[6] + first + r - (shape[7] + position);
                float bias = distance < uint(shape[9]) ? float(mask[mask_index[r] + distance * mask_strides[3]]) : 0.0f;
                size_t sink = batch * sinks_strides[0] + head * sinks_strides[1] + (first + r) * sinks_strides[2];
                score += bias - float(sinks[sink]);
            }
            probabilities[r][slot] = score;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = 0; r < QUERY_TILE; ++r) {
    float peak = MASK_MODE == 3 ? 0.0f : -INFINITY;
    for (uint i = tid; i < span; i += THREADS) peak = max(peak, probabilities[r][i]);
    peak = simd_max(peak);
    if (tid % 32 == 0) group_maxima[r][tid / 32] = peak;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint groups = (span + 3) / 4;
for (uint r = 0; r < QUERY_TILE; ++r) {
    float peak = group_maxima[r][0];
    for (uint g = 1; g < THREADS / 32; ++g) peak = max(peak, group_maxima[r][g]);
    for (uint g = tid; g < groups; g += THREADS) {
        float4 exps = 0.0f;
        for (uint j = 0; j < 4 && 4*g+j < span; ++j) {
            exps[j] = vector_exp_f32(probabilities[r][4*g+j] - peak);
            probabilities[r][4*g+j] = exps[j];
        }
        masses[r][g] = softmax_mass(exps);
    }
    if (MASK_MODE == 3 && tid == r) inverse[r] = ordered_exp_f32(-peak);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < QUERY_TILE) {
    float high = 0.0f, low = 0.0f;
    for (uint g = 0; g < groups; ++g) add_softmax_mass(masses[tid][g], high, low);
    if (MASK_MODE == 3) add_softmax_mass(inverse[tid], high, low);
    inverse[tid] = softmax_inverse(high, low);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = 0; r < QUERY_TILE; ++r)
    for (uint i = tid; i < span; i += THREADS) probabilities[r][i] *= inverse[r];
threadgroup_barrier(mem_flags::mem_threadgroup);

uint value_lane = tid % VALUE_LANES;
for (uint column = tid / VALUE_LANES; column < outputs; column += THREADS / VALUE_LANES) {
    size_t value = (size_t(kv_row) * outputs + column) * positions;
    float sums[QUERY_TILE] = {};
    uint first_slot = key_begin + int(value_lane) < 0 ? value_lane + VALUE_LANES : value_lane;
    for (uint i = first_slot; i < span; i += VALUE_LANES) {
        float v = values[value + uint(key_begin + int(i))];
        for (uint r = 0; r < QUERY_TILE; ++r) sums[r] = fma(probabilities[r][i], v, sums[r]);
    }
    for (uint r = 0; r < QUERY_TILE; ++r) {
        float sum = sums[r];
        if (VALUE_LANES == 16) {
            sum += simd_shuffle_down(sum, 8);
            sum += simd_shuffle_down(sum, 4);
        }
        float pair = simd_shuffle_down(sum, 1);
        float third = simd_shuffle_down(sum, 2), fourth = simd_shuffle_down(sum, 3);
        if (value_lane == 0 && first + r >= first_output) out[(first_row + r) * outputs + column] = (sum + pair) + (third + fourth);
    }
}
