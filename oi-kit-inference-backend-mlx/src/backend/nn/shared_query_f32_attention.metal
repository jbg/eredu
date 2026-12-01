#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

uint local = thread_position_in_threadgroup.x;
uint position = threadgroup_position_in_grid.y;
uint query = threadgroup_position_in_grid.z;
size_t bank = size_t(position) * ENTRIES * WIDTH;
size_t query_base = size_t(query) * WIDTH;
constexpr uint max_chunks = (WIDTH + 383) / 384;
threadgroup float partials[ENTRIES * max_chunks];
threadgroup float probabilities[ENTRIES];

// The vector product accumulates four interleaved feature chains. The
// final vector in each chunk is multiplied before adding to the chains.
bool vector_dot = QUERIES == 1 || ENTRIES == 1;
bool compact_dot = QUERIES == 3 && ENTRIES <= 3 && !vector_dot;
bool single_chunk = QUERIES == 4 && ENTRIES == 2;
uint chunk_size = vector_dot ? 512 : (compact_dot ? 384 : (single_chunk ? WIDTH : 1024));
uint chunks = (WIDTH + chunk_size - 1) / chunk_size;
if (vector_dot || compact_dot) {
    uint lane = local % 4;
    for (uint part = local / 4; part < ENTRIES * chunks; part += THREADS / 4) {
        uint entry = part / chunks;
        uint begin = (part % chunks) * chunk_size;
        uint end = min(uint(WIDTH), begin + chunk_size);
        size_t key_base = bank + size_t(entry) * WIDTH;
        const device float* key_row = values + key_base + lane;
        const device float* query_row = queries + query_base + lane;
        float sum;
        if (compact_dot) {
            // The small matrix edge has four chains per lane. Its tail feeds
            // the last chain first, and updates the two merged pairs with FMA.
            float p0 = key_row[begin] * query_row[begin];
            float p1 = 0.0f, p2 = 0.0f;
            for (uint i = begin; i < end - 16; i += 16) {
                p0 = fma(key_row[i + 12], query_row[i + 12], p0);
                p1 = fma(key_row[i + 4], query_row[i + 4], p1);
                p2 = fma(key_row[i + 8], query_row[i + 8], p2);
            }
            float p3 = key_row[end - 4] * query_row[end - 4];
            for (uint i = begin + 16; i < end; i += 16)
                p3 = fma(key_row[i], query_row[i], p3);
            float left = fma(key_row[end - 12], query_row[end - 12], p0 + p1);
            float right = fma(key_row[end - 8], query_row[end - 8], p2 + p3);
            sum = left + right;
        } else {
            sum = 0.0f;
            // Fetch eight independent pairs before advancing the ordered FMA
            // chain. Admitted feature widths and chunk tails are 128-aligned.
            for (uint i = begin; i < end; i += 32) {
                float x[8], w[8];
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    x[j] = key_row[i + 4 * j];
                    w[j] = query_row[i + 4 * j];
                }
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    if (j == 7 && i + 32 == end) sum += x[j] * w[j];
                    else sum = fma(x[j], w[j], sum);
                }
            }
        }
        float b = simd_shuffle_down(sum, 1);
        float c = simd_shuffle_down(sum, 2);
        float d = simd_shuffle_down(sum, 3);
        bool odd_tail = ENTRIES == 1 ? QUERIES % 2 && query + 1 == QUERIES
                                     : ENTRIES % 2 && entry + 1 == ENTRIES;
        if (lane == 0)
            partials[part] = (compact_dot || odd_tail) ? (sum + c) + (b + d)
                                                       : (sum + b) + (c + d);
    }
} else {
    // A scalar chain uses the same feature order within each matrix tile.
    for (uint part = local; part < ENTRIES * chunks; part += THREADS) {
        uint entry = part / chunks;
        uint begin = (part % chunks) * chunk_size;
        uint end = min(uint(WIDTH), begin + chunk_size);
        size_t key_base = bank + size_t(entry) * WIDTH;
        float sum = 0.0f;
        auto x = reinterpret_cast<device const packed_float4*>(values + key_base + begin);
        auto w = reinterpret_cast<device const packed_float4*>(queries + query_base + begin);
        for (uint i = 0; i < (end - begin) / 4; i += 8) {
            float4 a[8], b[8];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                a[j] = x[i + j];
                b[j] = w[i + j];
            }
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                for (uint k = 0; k < 4; ++k)
                    sum = fma(a[j][k], b[j][k], sum);
        }
        partials[part] = sum;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (local == 0) {
    float maximum = -INFINITY;
    for (uint entry = 0; entry < ENTRIES; ++entry) {
        float score = partials[entry * chunks];
        for (uint chunk = 1; chunk < chunks; ++chunk)
            score += partials[entry * chunks + chunk];
        probabilities[entry] = score * scale[0];
        maximum = max(maximum, probabilities[entry]);
    }
    float4 mass = 0.0f;
    for (uint entry = 0; entry < ENTRIES; ++entry) {
        float probability = stable_exp_f32(probabilities[entry] - maximum);
        probabilities[entry] = probability;
        mass[entry % 4] += probability;
    }
    float inverse = ENTRIES < 4 ? metal::precise::divide(1.0f, (mass[0] + mass[1]) + mass[2])
                                : bf16_softmax_inverse(mass[0], mass[1], mass[2], mass[3]);
    for (uint entry = 0; entry < ENTRIES; ++entry)
        probabilities[entry] *= inverse;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint column = local; column < WIDTH; column += THREADS) {
    float value = 0.0f;
    for (uint entry = 0; entry < ENTRIES; ++entry)
        value = fma(probabilities[entry], values[bank + size_t(entry) * WIDTH + column], value);
    out[(size_t(position) * QUERIES + query) * WIDTH + column] = value;
}
