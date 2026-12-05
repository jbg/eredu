// Sixteen output columns share one quantized activation row in threadgroup memory.
threadgroup char codes[BLOCKS * 32];
threadgroup float scales[BLOCKS];
uint tid = thread_index_in_threadgroup;
uint lane = tid % 32;
for (uint block = tid / 32; block < BLOCKS; block += 4) {
    uint i = block * 32 + lane;
    float x = float(input[i]);
    float scale = q8_activation_scale(simd_max(isnan(x) ? 0.0f : abs(x)));
    codes[i] = q8_activation_code(x, q8_activation_inverse(scale));
    if (lane == 0) scales[block] = float(half(scale));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint column = thread_position_in_grid.x / 8;
if (column >= OUTPUTS) return;
uint quad = tid % 4;
uint parity = (tid / 4) % 2;
device const uchar* weight = weights + (size_t(ROW_START) + column) * BLOCKS * 22;
float sum = 0.0f;
for (uint block = parity; block < BLOCKS; block += 2) {
    device const uchar* w = weight + block * 22;
    threadgroup const char* a = codes + block * 32 + quad * 4;
    float4 lo, hi;
    q5_weight_quads(w, quad, lo, hi);
    float4 a_lo = float4(*reinterpret_cast<threadgroup const packed_char4*>(a));
    float4 a_hi = float4(*reinterpret_cast<threadgroup const packed_char4*>(a + 16));
    float dot = metal::dot(a_lo, lo) + metal::dot(a_hi, hi);
    sum = fma(dot, scales[block] * packed_half(w), sum);
}
sum += simd_shuffle_down(sum, 1);
sum += simd_shuffle_down(sum, 2);
sum += simd_shuffle_down(sum, 4);
if (tid % 8 == 0) out[column] = sum;
