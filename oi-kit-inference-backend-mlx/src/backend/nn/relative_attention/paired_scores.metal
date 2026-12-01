// Reuse the same BF16 storage for scores and matrix-ready probability pairs.
// Include the aligned leading keys and staggered end of the query tile.
// Each value fragment can then load consecutive BF16 probabilities with
// zeros already in every masked slot.
constexpr uint panels = (CAPACITY + tile - 1 + 31 + 31) / 32;
threadgroup uint probability_pairs[panels * 4 * 32];
auto scores = reinterpret_cast<threadgroup bfloat16_t*>(probability_pairs);
auto slot = [&](uint r, uint t) {
    uint local = t - begin, chain = local % 4;
    // Invert fragment_row/fragment_column for the value product's left operand.
    uint column = (local % 32) / 4;
    uint owner_lane = (r / 4) * 16 + (r % 4) * 2 + (column / 4) * 8 + (column % 4) / 2;
    uint word = ((local / 32) * 4 + chain) * 32 + (owner_lane ^ (chain * 2));
    return 2 * word + column % 2;
};
// The score product owns two adjacent keys per lane. Store the pair in
// key order until softmax has consumed the entire row.
for (uint start = begin + simd*8; start < end; start += simds*8) {
    uint index = row * panels * 32 + start - begin + col;
    probability_pairs[index / 2] = as_type<uint>(bfloat2(score_pair(start)));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// One SIMD group per query retains its FP32 numerators until the four
// denominator chains have consumed the visible keys and the sink.
static_assert(simds == tile, "one softmax row per SIMD group");
uint r = simd, first_key = lower(r), last_key = upper(r);
auto score_row = scores + r * panels * 32;
float sink = float(sinks[sb + r*sinks_strides[2]]), peak = sink;
bool invalid = isnan(sink);
for (uint t = first_key + lane; t < last_key; t += 32) {
    float score = float(score_row[t - begin]);
    peak = max(peak, score);
    invalid |= isnan(score);
}
peak = simd_any(invalid) ? NAN : simd_max(peak);
uint panel_count = (end - begin + 31) / 32;
float numerators[panels], mass = 0;
for (uint i = 0; i < panel_count; ++i) {
    uint local = i*32 + lane, t = begin + local;
    float e = t >= first_key && t < last_key ? stable_exp_f32(float(score_row[local]) - peak) : 0.0f;
    numerators[i] = e;
    for (uint j = 0; j < 8; ++j) mass += simd_shuffle(e, 4*j + lane%4);
}
if (lane%4 == positions%4) mass += stable_exp_f32(sink - peak);
float inverse = bf16_softmax_inverse(simd_shuffle(mass, 0), simd_shuffle(mass, 1),
                                     simd_shuffle(mass, 2), simd_shuffle(mass, 3));
// The probability layout interleaves rows. All groups finish reading
// their scores before any group overwrites the shared storage.
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = 0; i < panel_count; ++i) {
    uint t = begin + i*32 + lane;
    scores[slot(r, t)] = t >= first_key && t < last_key ? bfloat16_t(numerators[i] * inverse) : bfloat16_t(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float3 trailing = 0;
for (uint t = max(begin, aligned); t < end; ++t)
    if (t >= lo && t < hi) trailing[t%4] = float(scores[slot(row, t)]);
uint limit = min(end, aligned);
for (uint matrix = simd; matrix < width/8; matrix += simds) {
    uint feature = matrix*8 + col;
    simdgroup_float8x8 sums[4];
    for (uint chain = 0; chain < 4; ++chain) sums[chain] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint base = begin; base < limit; base += 32) {
        auto values = packed + (base/32)*2*words + words + matrix*128;
        for (uint chain = 0; chain < 4; ++chain) {
            simdgroup_bfloat8x8 a, b;
            auto probabilities = as_type<bfloat2>(probability_pairs[((base - begin) / 32 * 4 + chain)*32 + (lane ^ (chain * 2))]);
            auto vpair = as_type<bfloat2>(values[chain*32 + lane]);
            a.thread_elements()[0] = probabilities.x;
            a.thread_elements()[1] = probabilities.y;
            b.thread_elements()[0] = vpair.x;
            b.thread_elements()[1] = vpair.y;
            simdgroup_multiply_accumulate(sums[chain], a, b, sums[chain]);
        }
    }
    if (first + row < owner) continue;
    for (uint j = 0; j < 2; ++j) {
        store(feature+j, float4(sums[0].thread_elements()[j], sums[1].thread_elements()[j],
                                sums[2].thread_elements()[j], sums[3].thread_elements()[j]), trailing);
    }
}
