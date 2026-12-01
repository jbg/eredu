// Successive groups of sixteen lanes prefetch disjoint feature ranges.
// Passing each partial sum through carry preserves the sixteen FMA chains.
template <uint Width, uint Threads, uint Steps, typename X, typename W>
inline float prefetched_dot16(device const X* left, device const W* right,
                              threadgroup float* carry, uint tid) {
    uint lane = tid % 16;
    float sum = 0.0f;
    constexpr uint steps = Steps ? Steps : 1;
    for (uint base = 0; base < Width; base += Threads * steps) {
        float x[steps], w[steps];
        for (uint i = 0; i < steps; ++i) {
            uint k = base + (tid / 16) * steps * 16 + i * 16 + lane;
            x[i] = float(left[k]);
            w[i] = float(right[k]);
        }
        for (uint group = 0; group < Threads / 16; ++group) {
            if (tid / 16 == group) {
                if (base || group) sum = carry[lane];
                for (uint i = 0; i < steps; ++i) sum = fma(x[i], w[i], sum);
                carry[lane] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return carry[lane];
}
