// The wrapper binds w to this bank's resident matrix.
device const auto* x = input + size_t(bank % BANKS) * WIDTH;
uint tid = thread_position_in_threadgroup.x;
uint lane = tid % LANES;
uint col = threadgroup_position_in_grid.y * PER_GROUP;
if (!PREFETCH_STEPS) col += tid / LANES;
if (col >= COLS) return;
size_t offset = size_t(col) * WIDTH;
threadgroup float carry[16];
float sum = 0.0f;
if (PREFETCH_STEPS) {
    sum = prefetched_dot16<WIDTH, PREFETCH_THREADS, PREFETCH_STEPS>(x, w + offset, carry, tid);
    if (tid >= 16) return;
} else if (MODE == 0) {
    sum = row_dot32_chain<WIDTH, LOAD_STEPS>(x, w + offset, lane);
} else {
    for (uint k = lane; k < WIDTH; k += LANES) {
        if (MODE == 1) sum = fma(float(x[k]), float(w[offset + k]), sum);
        else sum += float(x[k]) * float(w[offset + k]);
    }
}
if (MODE == 0) sum += simd_shuffle_down(sum, 16);
if (MODE != 2) {
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
}
float b = simd_shuffle_down(sum, 1);
float c = simd_shuffle_down(sum, 2);
float d = simd_shuffle_down(sum, 3);
float result = MODE == 2 ? ((sum + b) + c) + d : (sum + b) + (c + d);
if (MODE == 2) {
    b = simd_shuffle_down(result, 4);
    c = simd_shuffle_down(result, 8);
    d = simd_shuffle_down(result, 12);
    result = ((result + b) + c) + d;
}
if (lane == 0) out[size_t(bank) * COLS + col] = Output(result);
