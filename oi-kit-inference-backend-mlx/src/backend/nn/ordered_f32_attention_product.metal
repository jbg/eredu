uint index = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint heads = shape[0], rows = shape[1], width = shape[2], kv_heads = shape[3], columns = shape[4];
if (TILE_ROWS == 8) {
    row *= 8;
    uint head_row = row / rows;
    uint kv_row = (head_row / heads) * kv_heads + (head_row % heads) / (heads / kv_heads);
    uint column = (index / 16) * 4;
    ordered_attention_tile(left + size_t(row) * width, width, 1,
        right + (size_t(kv_row) * columns + column) * width, width, 1, width, index % 16,
        [&](uint i, uint j, float dot) { out[(size_t(row) + i) * columns + column + j] = dot; });
    return;
}
if (TILE_ROWS > 1) {
    uint tiles = (rows - 1) / TILE_ROWS + 1;
    uint head_row = row / tiles;
    uint kv_index = (head_row / heads) * kv_heads + (head_row % heads) / (heads / kv_heads);
    uint first = row % tiles * TILE_ROWS;
    size_t weight = (size_t(kv_index) * columns + index) * 16;
    const device packed_float4* w = reinterpret_cast<const device packed_float4*>(right + weight);
    float4 w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint r = 0; r < TILE_ROWS && first + r < rows; ++r) {
        size_t source = size_t(head_row) * rows + first + r;
        const device packed_float4* x = reinterpret_cast<const device packed_float4*>(left + source * 16);
        float4 lo = fma(float4(x[0]), w0, 0.0f) + fma(float4(x[2]), w2, 0.0f);
        float4 hi = fma(float4(x[1]), w1, 0.0f) + fma(float4(x[3]), w3, 0.0f);
        float4 v = lo + hi;
        out[source * columns + index] = (v.x + v.y) + (v.z + v.w);
    }
    return;
}
uint batch = row / (heads * rows);
uint head = (row / rows % heads) / (heads / kv_heads);
uint nlanes = shape[5];
uint tid = thread_position_in_threadgroup.x;
uint column = PREFETCH_STEPS ? threadgroup_position_in_grid.x : index / nlanes;
uint lane = PREFETCH_STEPS ? tid % 16 : index % nlanes;
size_t a = size_t(row) * width;
size_t b = (size_t(batch * kv_heads + head) * columns + column) * width;
uint end = shape[6] ? width : (width / nlanes) * nlanes;
float sum = 0.0f;
threadgroup float carry[16];
if (PREFETCH_STEPS) {
    sum = prefetched_dot16<PREFETCH_WIDTH, PREFETCH_THREADS, PREFETCH_STEPS>(
        left + a, right + b, carry, tid);
    if (tid >= 16) return;
} else {
    for (uint i = lane; i < end; i += nlanes) sum = fma(left[a+i], right[b+i], sum);
}
if (nlanes == 16) {
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
}
float pair = simd_shuffle_down(sum, 1);
float third = simd_shuffle_down(sum, 2);
float fourth = simd_shuffle_down(sum, 3);
if (lane == 0) {
    float result = (sum + pair) + (third + fourth);
    for (uint i = end; i < width; ++i) result = fma(left[a+i], right[b+i], result);
    out[size_t(row) * columns + column] = result;
}
