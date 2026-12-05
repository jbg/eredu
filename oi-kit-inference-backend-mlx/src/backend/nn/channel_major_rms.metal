uint row = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint time = input_shape[1];
uint t = row % time;
auto values = input + (row / time) * input_strides[0] + t * input_strides[1];
size_t stride = input_strides[2];
float sum = !GROUPED && t < (time / 16) * 16
    ? channel_major_sum<WIDTH, 1>(values, stride, lane)
    : channel_major_sum<WIDTH, 4>(values, stride, lane);
float inverse = 1.0f / metal::precise::sqrt(sum / float(WIDTH) + constants[0]);
for (uint col = lane; col < WIDTH; col += 32) {
    float x = float(values[col * stride]) * inverse;
    output[size_t(row) * WIDTH + col] = Output(WEIGHTED ? x * (float(weight[col * weight_strides[0]]) + constants[1]) : x);
}
