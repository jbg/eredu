// A workgroup shares 32-feature tiles across input rows and output columns.
// Each thread owns one column and keeps its row accumulators in feature order.
uint tid = thread_position_in_threadgroup.x;
uint row0 = threadgroup_position_in_grid.y * TILE_ROWS;
uint col0 = threadgroup_position_in_grid.x * 32;
uint r = (tid / 32) * (TILE_ROWS / 4);
uint c = tid % 32;
threadgroup float activations[TILE_ROWS][32];
threadgroup float weights[32][33];
float sums[TILE_ROWS / 4] = {};

for (uint base = 0; base < WIDTH; base += 32) {
    for (uint i = tid; i < TILE_ROWS * 32; i += 128) {
        uint row = i / 32, k = i % 32;
        activations[row][k] = row0 + row < ROWS && base + k < WIDTH
            ? input[size_t(row0 + row) * WIDTH + base + k] : 0.0f;
    }
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint col = i / 32, k = i % 32;
        weights[k][col] = col0 + col < COLS && base + k < WIDTH
            ? weight[size_t(col0 + col) * WIDTH + base + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k = 0; k < 32; ++k) {
        #pragma unroll
        for (uint j = 0; j < TILE_ROWS / 4; ++j) {
            sums[j] = fma(activations[r + j][k], weights[k][c], sums[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (col0 + c < COLS) {
    for (uint j = 0; j < TILE_ROWS / 4 && row0 + r + j < ROWS; ++j) {
        out[size_t(row0 + r + j) * COLS + col0 + c] = sums[j];
    }
}
