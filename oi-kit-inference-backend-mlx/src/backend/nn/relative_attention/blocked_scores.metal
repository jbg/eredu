constexpr uint stride = simds * 8;
constexpr uint key_block = 256;
static_assert(stride % 32 == 0 && key_block % stride == 0, "exchange complete key panels");
constexpr uint rounds_per_block = key_block / stride;
// Alignment and the eight staggered query windows can add up to 38 keys.
float2 numerators[(CAPACITY + (tile - 1) + 31 + stride - 1) / stride];
uint rounds = (end - begin + stride - 1) / stride;
float peak = float(sinks[sb + row*sinks_strides[2]]);
bool invalid = isnan(peak);
for (uint index = 0; index < rounds; ++index) {
    uint start = begin + index*stride + simd*8;
    float2 logits = start < end ? score_pair(start) : float2(-INFINITY);
    numerators[index] = logits;
    peak = max(peak, max(logits.x, logits.y));
    invalid |= any(isnan(logits));
}
threadgroup float peaks[tile][simds];
// Lanes differing in bits zero and three own the other keys for this query.
peak = max(peak, simd_shuffle_xor(peak, 1));
peak = max(peak, simd_shuffle_xor(peak, 8));
uint bad = uint(invalid);
bad |= simd_shuffle_xor(bad, 1);
bad |= simd_shuffle_xor(bad, 8);
if (col == 0) peaks[row][simd] = bad ? NAN : peak;
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float row_peaks[tile];
if (tid < tile) {
    float maximum = -INFINITY;
    bool has_nan = false;
    for (uint group = 0; group < simds; ++group) {
        float value = peaks[tid][group];
        maximum = max(maximum, value);
        has_nan |= isnan(value);
    }
    row_peaks[tid] = has_nan ? NAN : maximum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
peak = row_peaks[row];
// Offset consecutive rows by four words for the four denominator lanes.
threadgroup float exps[tile][key_block + 4];
threadgroup float inverse[tile];
float mass = 0;
for (uint block = 0; block < rounds; block += rounds_per_block) {
    for (uint part = 0; part < rounds_per_block && block + part < rounds; ++part) {
        uint local = part * stride + simd * 8 + col;
        float2 e = 0;
        for (uint j = 0; j < 2; ++j) {
            uint t = begin + block * stride + local + j;
            if (t >= lo && t < hi) e[j] = stable_exp_f32(numerators[block + part][j] - peak);
            exps[row][local + j] = e[j];
        }
        numerators[block + part] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        uint r = tid / 4, chain = tid % 4;
        uint count = min(key_block, end - (begin + block * stride));
        for (uint k = chain; k < count; k += 4) mass += exps[r][k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid < 32) {
    uint r = tid / 4;
    if (lane % 4 == positions % 4)
        mass += stable_exp_f32(float(sinks[sb + r*sinks_strides[2]]) - row_peaks[r]);
    float denominator = bf16_softmax_inverse(simd_shuffle(mass, r*4), simd_shuffle(mass, r*4+1),
                                              simd_shuffle(mass, r*4+2), simd_shuffle(mass, r*4+3));
    if (lane % 4 == 0) inverse[r] = denominator;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Reuse the exchange storage to broadcast normalized probabilities to all
// feature tiles. Individual value chains still consume keys in absolute order.
auto probs = reinterpret_cast<threadgroup bfloat16_t*>(&exps[0][0]);
threadgroup bfloat16_t tail[tile][4];
// A SIMD group reuses each probability fragment across its feature tiles.
static_assert(width % (8 * simds) == 0, "partition complete value fragments");
constexpr uint feature_tiles = width / (8 * simds);
simdgroup_float8x8 sums[feature_tiles][4];
for (uint f = 0; f < feature_tiles; ++f)
    for (uint chain = 0; chain < 4; ++chain)
        sums[f][chain] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
for (uint block = 0; block < rounds; block += rounds_per_block) {
    for (uint part = 0; part < rounds_per_block && block + part < rounds; ++part) {
        uint local = part * stride + simd * 8 + col;
        for (uint j = 0; j < 2; ++j) {
            uint t = begin + block * stride + local + j;
            bfloat16_t value = t >= lo && t < hi ? bfloat16_t(numerators[block+part][j] * inverse[row]) : bfloat16_t(0);
            probs[row*key_block + local + j] = t < aligned ? value : bfloat16_t(0);
            if (t >= aligned && t < end) tail[row][t%4] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first_key = begin + block * stride;
    uint stop = min(end, aligned);
    for (uint k = 0; k < key_block && first_key + k < stop; k += 32) {
        auto panel = packed + ((first_key + k)/32)*2*words + words;
        for (uint chain = 0; chain < 4; ++chain) {
            simdgroup_bfloat8x8 a;
            for (uint j = 0; j < 2; ++j)
                a.thread_elements()[j] = probs[row * key_block + k + (col+j)*4 + chain];
            for (uint f = 0; f < feature_tiles; ++f) {
                uint matrix = simd + f*simds;
                auto vpair = as_type<bfloat2>(panel[matrix*128 + chain*32 + lane]);
                simdgroup_bfloat8x8 b;
                // The packed V operand already zeros the incomplete quartet.
                b.thread_elements()[0] = vpair.x;
                b.thread_elements()[1] = vpair.y;
                simdgroup_multiply_accumulate(sums[f][chain], a, b, sums[f][chain]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (first + row < owner) return;
float3 trailing = 0;
for (uint t = max(begin, aligned); t < end; ++t) trailing[t%4] = float(tail[row][t%4]);
for (uint f = 0; f < feature_tiles; ++f) {
    uint feature = (simd + f*simds)*8 + col;
    for (uint j = 0; j < 2; ++j) {
        store(feature+j, float4(sums[f][0].thread_elements()[j], sums[f][1].thread_elements()[j],
                                sums[f][2].thread_elements()[j], sums[f][3].thread_elements()[j]), trailing);
    }
}
