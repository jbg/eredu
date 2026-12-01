constexpr uint blocks = (WIDTH + 255) / 256;
// Four consecutive visits reuse the same scratch before loading the next four.
constexpr uint visits = 4;
uint tid = thread_index_in_threadgroup, lane = tid % 32;
uint row = thread_position_in_grid.z * 8 + fragment_row(lane);
uint group = thread_position_in_grid.y;
uint column = group * 8 + fragment_column(lane);
auto x = reinterpret_cast<device const uint4*>(input)
    + size_t(min(row, uint(ROWS - 1))) * 32 * blocks;
auto w = reinterpret_cast<device const uint4*>(weight) + size_t(group) * 256 * blocks;
auto read_pair = [&](uint local, uint, uint quartet, uint block) {
    return w[(quartet * blocks + block) * 32 + local];
};
threadgroup uint4 panel[ROW_TILES > 1 ? visits * blocks * 32 : 1];
auto prepare = [&](uint visit) {
    if constexpr (ROW_TILES > 1)
        stage_weight_panel<visits, blocks, 1>(panel, tid, ROW_TILES * 32, visit, read_pair);
};
auto weight_pair = [&](uint visit, uint quartet, uint block) {
    if constexpr (ROW_TILES > 1) return panel[((visit % visits) * blocks + block) * 32 + lane];
    return read_pair(lane, 0, quartet, block);
};
float2 values = ordered_matrix_dot<blocks, ROW_TILES == 1 ? 1 : 8>(x, fragment_column(lane), true, prepare, weight_pair);
if (row < ROWS) {
    output[size_t(row) * OUTPUTS + column] = bfloat16_t(values.x);
    output[size_t(row) * OUTPUTS + column + 1] = bfloat16_t(values.y);
}
