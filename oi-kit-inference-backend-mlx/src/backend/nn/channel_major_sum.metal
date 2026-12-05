// Each SIMD lane accumulates a complete first-level chunk of one chain.
// Fold those chunks in the same order as the four-level FP32 cascade.
template <uint Width, uint Chains, typename T>
inline float channel_major_sum(const device T* row, size_t stride, uint lane) {
#pragma clang fp contract(off)
    constexpr uint steps = Width / Chains;
    const uint log = steps <= 1 ? 0 : 32 - metal::clz(steps - 1);
    const uint power = metal::max(4u, log / 4);
    const uint chunk = 1u << power;
    const uint chunks = steps / chunk;
    constexpr uint per_simd = 32 / Chains;
    const uint chain = lane % Chains;
    float levels[4] = {};
    for (uint first = 0; first < chunks; first += per_simd) {
        uint block = first + lane / Chains;
        float local = 0.0f;
        if (block < chunks) {
            for (uint i = 0; i < chunk; ++i) {
                float x = float(row[((block * chunk + i) * Chains + chain) * stride]);
                local += x * x;
            }
        }
        for (uint i = 0; i < metal::min(per_simd, chunks - first); ++i) {
            levels[1] += simd_shuffle(local, i * Chains + chain);
            uint completed = first + i + 1;
            if (completed % chunk == 0) {
                levels[2] += levels[1];
                levels[1] = 0.0f;
                if (completed % (chunk * chunk) == 0) {
                    levels[3] += levels[2];
                    levels[2] = 0.0f;
                }
            }
        }
    }
    for (uint i = chunks * chunk; i < steps; ++i) {
        float x = float(row[(i * Chains + chain) * stride]);
        levels[0] += x * x;
    }
    float sum = ((levels[0] + levels[1]) + levels[2]) + levels[3];
    if (chain == 0) {
        for (uint i = steps * Chains; i < Width; ++i) {
            float x = float(row[i * stride]);
            sum += x * x;
        }
    }
    float result = simd_shuffle(sum, 0);
    for (uint i = 1; i < Chains; ++i) result += simd_shuffle(sum, i);
    return result;
}
