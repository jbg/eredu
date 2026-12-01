uint slot = thread_position_in_grid.x / 16;
uint lane = thread_position_in_grid.x % 16;
uint row = thread_position_in_grid.y;
uint heads = shape[0], rows = shape[1], width = WIDTH, kv_heads = shape[3];
uint positions = MASK_MODE == 3 ? keys_shape[2] : shape[4];
uint score_width = MASK_MODE == 3 ? shape[10] : positions;
uint leading = MASK_MODE == 3 ? shape[11] : 0;
if (MATRIX_TILE) {
    slot *= 4;
    row *= 8;
}
uint batch = row / (heads * rows), head = row / rows % heads;
uint query_position = row % rows;
uint kv_head = head / (heads / kv_heads);
auto mask_index_at = [&](uint query_pos, uint position) {
    return (mask_shape[0] == 1 ? 0 : batch * mask_strides[0])
         + (mask_shape[1] == 1 ? 0 : head * mask_strides[1])
         + (mask_shape[2] == 1 ? 0 : query_pos * mask_strides[2])
         + (mask_shape[3] == 1 ? 0 : position * mask_strides[3]);
};
auto valid = [&](uint query_pos, uint pos) {
    if (MASK_MODE == 1) return bool(mask[mask_index_at(query_pos, pos)]);
    if (MASK_MODE != 3) return true;
    int distance = (shape[6] + int(query_pos)) - (shape[7] + int(pos));
    return distance >= 0 && (shape[8] == 0 || distance < shape[8]);
};
auto score_at = [&](uint query_pos, uint pos, float dot) {
    float score = dot * scale[0];
    if (MASK_MODE == 2) score += float(mask[mask_index_at(query_pos, pos)]);
    if (MASK_MODE == 3) {
        uint distance = shape[6] + query_pos - (shape[7] + pos);
        size_t profile = batch * mask_strides[0] + head * mask_strides[1] + query_pos * mask_strides[2];
        size_t sink = batch * sinks_strides[0] + head * sinks_strides[1] + query_pos * sinks_strides[2];
        float bias = distance < uint(shape[9]) ? float(mask[profile + distance * mask_strides[3]]) : 0.0f;
        score += bias - float(sinks[sink]);
    }
    return score;
};
if (slot >= score_width) return;
uint position = slot - leading;
if (!MATRIX_TILE && (slot < leading || position >= positions || !valid(query_position, position))) {
    if (lane == 0) out[size_t(row) * score_width + slot] = -INFINITY;
    return;
}
size_t q = batch * query_strides[0] + head * query_strides[1] + query_position * query_strides[2];
size_t k = batch * keys_strides[0] + kv_head * keys_strides[1] + position * keys_strides[2];
if (MATRIX_TILE) {
    if (MASK_MODE == 3) {
        int first_distance = (shape[6] + int(query_position)) - (shape[7] + int(position + 3));
        int last_distance = (shape[6] + int(query_position + 7)) - (shape[7] + int(position));
        if (last_distance < 0 || (shape[8] > 0 && first_distance >= shape[8])) {
            for (uint i = lane; i < 32; i += 16)
                out[(size_t(row) + i / 4) * score_width + slot + i % 4] = -INFINITY;
            return;
        }
    }
    ordered_attention_tile(
        query + q, query_strides[2], query_strides[3],
        keys + k, keys_strides[2], keys_strides[3], width, lane, [&](uint i, uint j, float dot) {
            uint qp = query_position + i, kp = position + j;
            out[(size_t(row) + i) * score_width + slot + j] = valid(qp, kp) ? score_at(qp, kp, dot) : -INFINITY;
        });
    return;
}
uint end = width / 16 * 16;
float sum = 0.0f;
#pragma clang loop unroll_count(8)
for (uint i = lane; i < end; i += 16) {
    sum = fma(query[q + i * query_strides[3]], keys[k + i * keys_strides[3]], sum);
}
sum += simd_shuffle_down(sum, 8);
sum += simd_shuffle_down(sum, 4);
float pair = simd_shuffle_down(sum, 1);
float third = simd_shuffle_down(sum, 2);
float fourth = simd_shuffle_down(sum, 3);
if (lane == 0) {
    float score = (sum + pair) + (third + fourth);
    for (uint i = end; i < width; ++i) {
        score = fma(query[q + i * query_strides[3]], keys[k + i * keys_strides[3]], score);
    }
    out[size_t(row) * score_width + slot] = score_at(query_position, position, score);
}
