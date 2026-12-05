uint lane = thread_position_in_grid.x;
uint candidate = thread_position_in_grid.y;
uint row = thread_position_in_grid.z;
uint batch = row / ids_shape[1];
uint position = row % ids_shape[1];
long token = ids[batch * ids_strides[0] + position * ids_strides[1] + candidate * ids_strides[2]];
if (token < 0) token += weight_shape[0];
float sum = 0.0f;
if (token >= 0 && token < weight_shape[0]) {
    auto w = weight + token * weight_strides[0];
    auto h = hidden + batch * hidden_strides[0] + position * hidden_strides[1];
    if (weight_strides[1] == 1 && hidden_strides[2] == 1) {
        for (uint col = 4 * lane; col < uint(weight_shape[1]); col += 128) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                sum = fma(float(w[col + i]), float(h[col + i]), sum);
            }
        }
    } else {
        for (uint col = 4 * lane; col < uint(weight_shape[1]); col += 128) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                sum = fma(float(w[(col + i) * weight_strides[1]]),
                          float(h[(col + i) * hidden_strides[2]]), sum);
            }
        }
    }
}
for (ushort offset = 16; offset > 0; offset >>= 1) {
    sum += simd_shuffle_down(sum, offset);
}
if (lane == 0) out[size_t(row) * ids_shape[2] + candidate] = T(sum);
