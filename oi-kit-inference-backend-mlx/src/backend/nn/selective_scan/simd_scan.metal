#pragma clang fp contract(off)
// A SIMD group owns one value channel. Its 32 lanes each carry four
// adjacent state components, the same grouping as MLX's 128-wide row sum.
uint lane = thread_position_in_grid.x;
uint channel = thread_position_in_grid.y;
uint bank = thread_position_in_grid.z;
uint head = bank % dt_shape[2];
uint batch = bank / dt_shape[2];
uint component = 4 * lane;
float carry[4];
for (uint j = 0; j < 4; ++j) {
    carry[j] = HAS_INITIAL ? float(initial[batch * initial_strides[0] +
        head * initial_strides[1] + channel * initial_strides[2] +
        (component + j) * initial_strides[3]]) : 0.0f;
}

for (int t = 0; t < dt_shape[1]; ++t) {
    size_t position = size_t(start) + t;
    size_t index = (size_t(batch) * dt_shape[1] + t) * dt_shape[2] + head;
    float step = dt[batch * dt_strides[0] + t * dt_strides[1] + head * dt_strides[2]];
    float decay_factor = decay[batch * decay_strides[0] + t * decay_strides[1] +
                              head * decay_strides[2]];
    float value = float(x[batch * x_strides[0] + position * x_strides[1] +
        head * x_strides[2] + channel * x_strides[3]]);
    size_t b = batch * bvec_strides[0] + position * bvec_strides[1] + head * bvec_strides[2];
    size_t c = batch * cvec_strides[0] + position * cvec_strides[1] + head * cvec_strides[2];
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        float discretized = step * float(bvec[b + (component + j) * bvec_strides[3]]);
        carry[j] = carry[j] * decay_factor + value * discretized;
        sum += carry[j] * float(cvec[c + (component + j) * cvec_strides[3]]);
    }
    float projected = simd_sum(sum);
    if (lane == 0) {
        float direct = value * float(skip[head * skip_strides[0]]);
        output[index * x_shape[3] + channel] = T(projected + direct);
    }
}
for (uint j = 0; j < 4; ++j) {
    state[(size_t(bank) * x_shape[3] + channel) * 128 + component + j] = carry[j];
}
