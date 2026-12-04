uint row = thread_position_in_grid.y;
uint output = thread_position_in_grid.x / 8;
uint lane = thread_position_in_grid.x % 8;
uint width = input_shape[1];
auto x = input + size_t(row) * input_strides[0];
auto w = weight + size_t(output) * weight_strides[0];
half sum = half(0);
for (uint col = lane; col < width; col += 8) {
    sum = metal::fma(half(float(x[col * input_strides[1]])),
                     half(float(w[col * weight_strides[1]])), sum);
}
// Padded lanes receive a final +0 product, including its signed-zero semantics.
if (width % 8 && lane >= width % 8) sum = metal::fma(half(0), half(0), sum);
float v = float(sum);
v += simd_shuffle_xor(v, 4);
v += simd_shuffle_xor(v, 1);
v += simd_shuffle_xor(v, 2);
if (lane == 0) out[size_t(row) * weight_shape[0] + output] = v;
