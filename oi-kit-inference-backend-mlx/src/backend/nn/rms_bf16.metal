#pragma clang fp contract(off)
uint row = threadgroup_position_in_grid.y;
uint lane = thread_position_in_threadgroup.x;
uint chunk = thread_position_in_threadgroup.z;
size_t base = size_t(row) * WIDTH;
SquaredBfloat squared{input + base};
threadgroup float partial[CHUNKS > 1 ? CHUNKS * LANES * 4 : 1];
float sum;
if constexpr (CHUNKS > 1) {
    sum = chunked_cascade_sum_f32<LANES, CHUNKS>(squared, partial, lane, chunk);
} else {
    sum = parallel_cascade_sum_f32<LANES>(squared, WIDTH, lane);
}
float inverse = metal::precise::divide(1.0f, metal::precise::sqrt(metal::precise::divide(sum, float(WIDTH)) + epsilon[0]));
for (uint i = chunk * 32 + lane; i < WIDTH; i += CHUNKS * 32) {
    // Learned gain consumes the rounded normalized value.
    bfloat16_t normalized = bfloat16_t(float(input[base + i]) * inverse);
    output[base + i] = WEIGHTED ? bfloat16_t(float(normalized) * float(gain[i])) : normalized;
}
