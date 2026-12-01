// Each eight-lane subgroup computes TILE_COLUMNS adjacent outputs. Four adjacent BF16
// values give each thread four independent chains of the original row dot.
// The packed vector type also accepts contiguous views at BF16-aligned offsets.
uint lane = thread_position_in_threadgroup.x;
uint chain_group = lane % 8;
uint first_column = (thread_position_in_grid.y * 4 + lane / 8) * TILE_COLUMNS;
uint tile = thread_position_in_grid.z;
uint head = 0;
uint bank = 0;
if (GROUPED) {
    head = tile / ROW_TILES;
    bank = (head / HEADS) * KV_HEADS + (head % HEADS) / REPEATS;
    tile %= ROW_TILES;
}
uint first_row = tile * TILE_ROWS;
uint valid_rows;
if (ROUTED_TILES) {
    if (tile >= uint(indices[0])) {
        return;
    }
    uint descriptor = (tile + 1) * 3;
    bank = uint(indices[descriptor]);
    first_row = uint(indices[descriptor + 1]);
    valid_rows = uint(indices[descriptor + 2]);
} else {
    valid_rows = min(uint(TILE_ROWS), uint(ROWS) - first_row);
}
if (INDEXED) {
    bank = uint(indices[first_row]);
}
device const auto* weights = reinterpret_cast<device const packed_ushort4*>(weight);
device const auto* activations = reinterpret_cast<device const packed_ushort4*>(input);
constexpr uint vectors = WIDTH / 4;
// Padded subgroups participate in the shuffles with a valid weight address.
uint weight_column = GROUPED ? min(first_column, uint(OUTPUTS - 1)) : first_column;
size_t weight_base = (size_t(bank) * OUTPUTS + weight_column) * vectors;
size_t input_base = SHARED_INPUT ? 0 : (size_t(head) * ROWS + first_row) * vectors;
float4 sums[TILE_ROWS][TILE_COLUMNS] = {};

// Repeat the last valid activation for spare rows. Statically indexed sums
// let partial expert tiles use the same register loop as full tiles. Only
// the valid rows are published below.
#pragma clang loop unroll_count(TILE_ROWS == 1 ? 8 : 2)
for (uint k = chain_group; k < vectors; k += 8) {
    float4 w[TILE_COLUMNS];
    #pragma unroll
    for (uint c = 0; c < TILE_COLUMNS; ++c) {
#ifdef PACKED_NVFP4
        size_t pos = weight_base + c * vectors + k;
        uint factor = bank * PARTITIONS + (first_column + c) / (OUTPUTS / PARTITIONS);
        w[c] = as_type<float4>(uint4(nvfp4_weights(weight, scales, palette, factor, pos)) << 16);
#else
        w[c] = as_type<float4>(uint4(ushort4(weights[weight_base + c * vectors + k])) << 16);
#endif
    }
    #pragma unroll
    for (uint row = 0; row < TILE_ROWS; ++row) {
        size_t offset = input_base + size_t(min(row, valid_rows - 1)) * vectors + k;
        float4 x = as_type<float4>(uint4(ushort4(activations[offset])) << 16);
        #pragma unroll
        for (uint c = 0; c < TILE_COLUMNS; ++c) {
            sums[row][c] += x * w[c];
        }
    }
}

// Shuffles by 4, 2 and 1 now combine original chains 16, 8 and 4 apart.
// The final scalar merge has the same pairing as the original four lanes.
#pragma unroll
for (uint row = 0; row < TILE_ROWS; ++row) {
    #pragma unroll
    for (uint c = 0; c < TILE_COLUMNS; ++c) {
        uint column = first_column + c;
        float4 sum = sums[row][c];
        sum += simd_shuffle_down(sum, 4);
        sum += simd_shuffle_down(sum, 2);
        sum += simd_shuffle_down(sum, 1);
        if (chain_group == 0 && row < valid_rows && (!GROUPED || column < OUTPUTS)) {
            output[(size_t(head) * ROWS + first_row + row) * OUTPUTS + column] =
                bfloat16_t((sum.x + sum.y) + (sum.z + sum.w));
        }
    }
}
