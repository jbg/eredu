// Each SIMD group shares an activation load across output columns. Each
// column keeps the same 32 independent FP32 chains and final SIMD reduction.
uint lane = thread_position_in_grid.x;
uint first_column = thread_position_in_grid.y * COLUMN_TILE;
uint first_row = thread_position_in_grid.z * BATCH_TILE;

// Clamp padded row addresses once, outside the block loop. Padded rows are
// never written, and never change the accumulators of a live row.
Offset row_offsets[BATCH_TILE];
#pragma unroll
for (uint row = 0; row < BATCH_TILE; ++row) {
    row_offsets[row] = Offset(min(first_row + row, uint(ROWS) - 1)) * IN_DIM;
}

float accumulators[COLUMN_TILE][BATCH_TILE] = {};
if (first_column < OUT_DIM) {
    for (uint block = 0; block < BLOCKS; ++block) {
        uint input_column = block * 32 + lane;
        float decoded[COLUMN_TILE];
        #pragma unroll
        for (uint c = 0; c < COLUMN_TILE; ++c) {
            uint column = first_column + c;
            Offset base = ((Offset(ROW_START) + column) * BLOCKS + block) * 34;
            decoded[c] = column < OUT_DIM
                ? q8_0_scale(weight, base) * float(q8_0_quant(weight, base + 2 + lane))
                : 0.0f;
        }
        #pragma unroll
        for (uint r = 0; r < BATCH_TILE; ++r) {
            float activation = float(input[row_offsets[r] + input_column]);
            #pragma unroll
            for (uint c = 0; c < COLUMN_TILE; ++c) {
                accumulators[c][r] += activation * decoded[c];
            }
        }
    }
}
#pragma unroll
for (uint c = 0; c < COLUMN_TILE; ++c) {
    uint column = first_column + c;
    #pragma unroll
    for (uint r = 0; r < BATCH_TILE; ++r) {
        float total = simd_sum(accumulators[c][r]);
        uint row = first_row + r;
        if (lane == 0 && row < ROWS && column < OUT_DIM) out[Offset(row) * OUT_DIM + column] = T(total);
    }
}
