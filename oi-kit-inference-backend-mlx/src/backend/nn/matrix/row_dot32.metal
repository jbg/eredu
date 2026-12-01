// Each lane retains its original stride-32 FP32 chain. With few output
// columns, issue several operand loads before consuming them in feature order.
template <uint Width, uint Steps, typename X, typename W>
inline float row_dot32_chain(X input, W weight, uint lane) {
    float sum = 0.0f;
    for (uint base = lane; base < Width; base += 32 * Steps) {
        float x[Steps], w[Steps];
        #pragma unroll
        for (uint j = 0; j < Steps; ++j) {
            uint k = base + j * 32;
            if (k < Width) {
                x[j] = float(input[k]);
                w[j] = float(weight[k]);
            }
        }
        #pragma unroll
        for (uint j = 0; j < Steps; ++j)
            if (base + j * 32 < Width) sum += x[j] * w[j];
    }
    return sum;
}
