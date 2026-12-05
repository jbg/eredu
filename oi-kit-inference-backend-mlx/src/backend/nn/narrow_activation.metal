uint col = thread_position_in_grid.x, row = thread_position_in_grid.y, plane = thread_position_in_grid.z;
auto offset = [&](auto strides) -> size_t {
    int last = input_ndim - 1;
    size_t base = plane ? elem_to_loc<size_t>(plane, input_shape, strides, last - 1) : 0;
    if (last > 0) base += row * strides[last - 1];
    return base + col * strides[last];
};
float x = float(input[offset(input_strides)]);
float denominator = 1.0f + stable_exp_f32(-x);
size_t i = (size_t(plane) * threads_per_grid.y + row) * threads_per_grid.x + col;
if constexpr (SIGMOID) {
    output[i] = T(metal::precise::divide(1.0f, denominator));
} else {
    // SwiGLU multiplies the rounded SiLU value by the up projection.
    T activated = T(x / denominator);
    if constexpr (GATED) {
        float factor = float(up[offset(up_strides)]);
        output[i] = T(float(activated) * factor);
    } else {
        output[i] = activated;
    }
}
