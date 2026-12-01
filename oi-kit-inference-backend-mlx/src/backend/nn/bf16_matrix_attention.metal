// Each SIMD group computes 8 query-by-key scores at a time in each dimension.
// Both score-storage schedules use these operands and ordered reductions.
#pragma clang fp reassociate(off)
constexpr uint width = 128, tile = 8, simds = THREADS / 32;
constexpr uint words = 32 * width / 2;
uint tid = thread_index_in_threadgroup, lane = tid % 32, simd = tid / 32;
uint bank = threadgroup_position_in_grid.z;
uint heads = q_shape[1], rows = q_shape[2], batch = bank / heads, head = bank % heads;
uint kv_head = head / (heads / uint(k_shape[1])), positions = k_shape[2];
uint owner = threadgroup_position_in_grid.y * tile;
uint first = min(owner, rows - tile);
int relative = offsets[0] + int(first) - offsets[1];
auto lower = [&](uint row) { return uint(clamp(long(relative) + row + 1 - offsets[2], 0L, long(positions))); };
auto upper = [&](uint row) { return uint(clamp(long(relative) + row + 1, 0L, long(positions))); };
uint begin = lower(0) & ~31u, end = upper(tile - 1);
size_t qb = batch*q_strides[0] + head*q_strides[1] + first*q_strides[2];
size_t pb = batch*profiles_strides[0] + head*profiles_strides[1] + first*profiles_strides[2];
size_t sb = batch*sinks_strides[0] + head*sinks_strides[1] + first*sinks_strides[2];
size_t vb = batch*v_strides[0] + kv_head*v_strides[1];
auto packed = pairs + size_t(batch*k_shape[1] + kv_head) * ((positions + 31) / 32) * 2 * words;
uint row = fragment_row(lane), col = fragment_column(lane);
auto query = q + qb + row*q_strides[2];
uint4 left_pairs[8];
for (uint visit = 0; visit < 8; ++visit) {
    uint feature = col*32 + fragment_quartet(visit)*4;
    ushort4 a = 0, b = 0;
    if (col < 4) {
        a = attention_bf16_four(query + feature*q_strides[3], q_strides[3]);
        b = attention_bf16_four(query + (feature + 32)*q_strides[3], q_strides[3]);
    }
    left_pairs[visit] = pair_bf16_quartets(a, b);
}

// One SIMD group computes eight query-by-key dots. The four partial
// chains, BF16 rounding boundaries, profile bias and causal mask are shared.
auto score_pair = [&](uint start) {
    auto keys = reinterpret_cast<device const uint4*>(packed + (start/32)*2*words)
                + ((start%32)/8)*128;
    float2 partials[3][4], dot = 0;
    #pragma clang loop unroll(full)
    for (uint visit = 0; visit < 8; ++visit) {
        // Both half-SIMDs load the same compact key fragment. Mask the
        // four padding rows by bits so even a nonfinite key pads with zero.
        uint4 right = keys[fragment_quartet(visit)*16 + lane%16] & uint4(-int(row < 4));
        float2 chains[4];
        for (uint chain = 0; chain < 4; ++chain) {
            simdgroup_bfloat8x8 a, b;
            auto x = as_type<bfloat2>(left_pairs[visit][chain]);
            auto y = as_type<bfloat2>(right[chain]);
            a.thread_elements()[0] = x.x;
            a.thread_elements()[1] = x.y;
            b.thread_elements()[0] = y.x;
            b.thread_elements()[1] = y.y;
            simdgroup_float8x8 product;
            simdgroup_multiply(product, a, b);
            float2 value(product.thread_elements()[0], product.thread_elements()[1]);
            chains[chain] = ordered_fragment_partial(partials, visit, chain, value);
        }
        if (visit == 7) dot = (chains[0] + chains[1]) + (chains[2] + chains[3]);
    }
    float2 scaled = float2(bfloat2(float2(bfloat2(dot)) * scale[0]));
    float2 logits = -INFINITY;
    for (uint j = 0; j < 2; ++j) {
        uint key = start + col + j;
        int lag = relative + int(row) - int(key);
        if (key < end && lag >= 0 && lag < offsets[2]) {
            float bias = lag < profiles_shape[3]
                ? float(profiles[pb + row*profiles_strides[2] + lag*profiles_strides[3]]) : 0.0f;
            logits[j] = float(bfloat16_t(scaled[j] + bias));
        }
    }
    return logits;
};
uint lo = lower(row), hi = upper(row), aligned = positions & ~3u;
bool finite = finite_banks[batch*finite_banks_strides[0] + kv_head*finite_banks_strides[1]];

auto store = [&](uint feature, float4 chains, float3 tail) {
    auto value = v + vb + feature*v_strides[3];
    float sum = chains.x;
    // Keys in the cache's incomplete quartet belong to the first chain.
    for (uint t = max(begin, aligned); t < end; ++t)
        sum += tail[t%4] * float(value[t*v_strides[2]]);
    sum = ((sum + chains.y) + chains.z) + chains.w;
    if (!finite) {
        for (uint t = 0; t < begin; ++t) if (!isfinite(float(value[t*v_strides[2]]))) sum = NAN;
        for (uint t = end; t < positions; ++t) if (!isfinite(float(value[t*v_strides[2]]))) sum = NAN;
    }
    if (lo == hi && !isfinite(float(sinks[sb + row*sinks_strides[2]]))) sum = NAN;
    output[(size_t(bank)*rows + first+row)*width + feature] = bfloat16_t(sum);
};
