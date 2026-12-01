// One 16-lane group computes eight query rows against four contiguous
// output columns. Each dot keeps the scalar kernel's sixteen FMA chains.
template <typename Left, typename Right, typename Store>
inline void ordered_attention_tile(
    const device Left* left, size_t left_row_stride, size_t left_feature_stride,
    const device Right* right, size_t right_row_stride, size_t right_feature_stride,
    uint width, uint lane, Store store) {
    float sums[8][4] = {};
    for (uint k = lane; k < width; k += 16) {
        float4 weights;
        for (uint j = 0; j < 4; ++j)
            weights[j] = right[j * right_row_stride + k * right_feature_stride];
        for (uint i = 0; i < 8; ++i) {
            float x = left[i * left_row_stride + k * left_feature_stride];
            for (uint j = 0; j < 4; ++j) sums[i][j] = fma(x, weights[j], sums[i][j]);
        }
    }
    for (uint i = 0; i < 8; ++i) {
        for (uint j = 0; j < 4; ++j) {
            float sum = sums[i][j];
            sum += simd_shuffle_down(sum, 8);
            sum += simd_shuffle_down(sum, 4);
            float pair = simd_shuffle_down(sum, 1);
            float third = simd_shuffle_down(sum, 2), fourth = simd_shuffle_down(sum, 3);
            if (lane == 0) store(i, j, (sum + pair) + (third + fourth));
        }
    }
}
