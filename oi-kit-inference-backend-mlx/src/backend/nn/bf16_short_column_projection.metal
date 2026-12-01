// Four interleaved FP32 chains, merged in column-dot order.
#pragma clang fp reassociate(off)
uint column = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint outputs = weight_shape[0];
constexpr uint vectors = WIDTH / 4;
auto load = [](device const bfloat16_t* data, size_t i) {
    auto bits = reinterpret_cast<device const packed_ushort4*>(data)[i];
    return as_type<float4>(uint4(ushort4(bits)) << 16);
};
float4 sum = 0.0f;
#pragma unroll
for (uint k = 0; k < vectors; ++k) {
    sum += load(input, size_t(row) * vectors + k)
         * load(weight, size_t(column) * vectors + k);
}
output[size_t(row) * outputs + column] = bfloat16_t(((sum.x + sum.y) + sum.z) + sum.w);
