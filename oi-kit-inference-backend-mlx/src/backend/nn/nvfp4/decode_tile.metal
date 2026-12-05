#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint word = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint bits = packed[row * packed_strides[0] + word * packed_strides[1]];
uchar scale = scales[row * scales_strides[0] + (word / 2) * scales_strides[1]];
// E4M3 and binary16 differ by eight in exponent bias.
float block = float(as_type<half>(ushort(scale << 7))) * 256.0f;
constexpr float magnitudes[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
size_t base = (size_t(row) * threads_per_grid.x + word) * 8;
#pragma unroll
for (uint i = 0; i < 8; ++i) {
    uint code = (bits >> (4 * i)) & 15;
    float value = (code & 8) ? -magnitudes[code & 7] : magnitudes[code];
    decoded[base + i] = Output(OUTER_LAST ? (value * block) * factor[0] : value * (block * factor[0]));
}
