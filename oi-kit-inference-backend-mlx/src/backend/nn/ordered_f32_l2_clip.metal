// One SIMD group stages a row after the rounded FP32 gain product.
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
size_t start = size_t(row) * WIDTH;
threadgroup float values[WIDTH];
for (uint i = lane; i < WIDTH; i += 32) {
    float x = float(input[start + i]);
    if constexpr (GAIN_ROWS > 0) x *= float(gain[size_t(row % GAIN_ROWS) * WIDTH + i]);
    values[i] = x;
}
simdgroup_barrier(mem_flags::mem_threadgroup);
float sum = 0.0f;
if constexpr (FOUR_LANE) {
    if (lane < 4) {
        for (uint i = lane; i < WIDTH / 4 * 4; i += 4) sum += values[i] * values[i];
    }
    float b = simd_shuffle(sum, 1), c = simd_shuffle(sum, 2), d = simd_shuffle(sum, 3);
    if (lane == 0) {
        sum = ((sum + b) + c) + d;
        for (uint i = WIDTH / 4 * 4; i < WIDTH; ++i) sum += values[i] * values[i];
    }
} else if (lane == 0) {
    if constexpr (BLOCKED) {
        sum = ordered_row_sum<WIDTH, true>(values);
    } else {
        for (uint i = 0; i < WIDTH; ++i) sum += values[i] * values[i];
    }
}
float scale = 0.0f;
if (lane == 0) {
    float norm = metal::precise::sqrt(sum) + settings[1];
    float ratio = BLOCKED ? metal::precise::divide(settings[0], norm)
                          : metal::precise::divide(1.0f, norm) * settings[0];
    scale = isnan(ratio) ? ratio : min(max(ratio, 0.0f), 1.0f);
}
scale = simd_shuffle(scale, 0);
for (uint i = lane; i < WIDTH; i += 32) out[start + i] = Output(values[i] * scale);
