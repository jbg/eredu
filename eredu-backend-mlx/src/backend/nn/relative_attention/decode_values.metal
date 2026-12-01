// Eight neighboring channels share the four interleaved position chains in one
// SIMD group. The original incomplete quartet belongs entirely to chain zero.
#pragma clang fp reassociate(off)
uint bank = threadgroup_position_in_grid.z;
uint heads = probs_shape[1];
uint batch = bank / heads;
uint kv_head = (bank % heads) / (heads / uint(v_shape[1]));
uint positions = probs_shape[2];
uint lane = thread_position_in_threadgroup.x;
uint chain = lane / 8;
uint column = threadgroup_position_in_grid.y * 8 + lane % 8;
size_t base = batch * v_strides[0] + kv_head * v_strides[1] + column * v_strides[3];
auto probability = probs + size_t(bank) * positions;
uint end = positions & ~3u;
float sum = 0.0f;
#pragma clang loop unroll_count(8)
for (uint t = chain; t < end; t += 4)
    sum += float(probability[t]) * float(v[base + t * v_strides[2]]);
if (chain == 0) {
    for (uint t = end; t < positions; ++t)
        sum += float(probability[t]) * float(v[base + t * v_strides[2]]);
}
float b = simd_shuffle_down(sum, 8);
float c = simd_shuffle_down(sum, 16);
float d = simd_shuffle_down(sum, 24);
if (chain == 0)
    output[size_t(bank) * WIDTH + column] = bfloat16_t(((sum + b) + c) + d);
