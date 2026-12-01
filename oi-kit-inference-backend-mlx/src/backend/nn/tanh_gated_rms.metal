#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint row = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
size_t base = size_t(row) * WIDTH;
threadgroup float merged[WIDTH];
threadgroup float squares[WIDTH];
threadgroup float inverse;

for (uint col = tid; col < WIDTH; col += THREADS) {
    size_t i = base + col;
    float forget = gates[i];
    float gain_logit = gates[size_t(BANKS) * WIDTH + i];
    forget = PAIRED ? paired_tanh_f32(forget) : ordered_tanh_f32(forget);
    float gain_factor = PAIRED ? paired_tanh_f32(gain_logit) : ordered_tanh_f32(gain_logit);
    float x = input[i];
    float retained = PAIRED ? (1.0f - forget) * x : x - forget * x;
    float value = retained + gain_factor * message[i];
    merged[col] = value;
    squares[col] = value * value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float partial[CHUNKS > 1 ? CHUNKS * 16 : 1];
if constexpr (CHUNKS > 1) {
    float sum = chunked_cascade_sum_f32<4, CHUNKS>(squares, partial, tid % 32, tid / 32);
    if (tid == 0) inverse = metal::precise::divide(1.0f, metal::precise::sqrt(sum / float(WIDTH) + epsilon[0]));
} else if (tid < 32) {
    float mean;
    if (PAIRED) {
        mean = parallel_cascade_sum_f32(squares, WIDTH, tid) / float(WIDTH);
    } else {
        mean = certified_rms_mean(squares, WIDTH, tid);
        if (tid == 0 && mean < 0) mean = ordered_rms_mean_from_squares(squares, WIDTH);
    }
    if (tid == 0) inverse = metal::precise::divide(1.0f, metal::precise::sqrt(mean + epsilon[0]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint col = tid; col < WIDTH; col += THREADS) {
    out[base + col] = Output((merged[col] * inverse) * float(gain[base + col]));
}
