// Sorted rows of one expert share up to 32 KiB of decoded BF16 pairs.
constexpr uint blocks = (WIDTH + 255) / 256;
constexpr uint columns = PANEL_COLUMNS;
constexpr uint visits = WIDTH <= 2048 ? 8 : 4;
constexpr uint groups = columns / 8;
uint threads = threads_per_threadgroup.x;
uint tid = thread_index_in_threadgroup;
uint lane = tid % 32;
uint simd = tid / 32;
uint output_width = uint(column_offset[1]);
uint panel = uint(column_offset[0]) + threadgroup_position_in_grid.y * columns;
uint tile = threadgroup_position_in_grid.z;
if (tile >= uint(indices[0])) return;
uint descriptor = (tile + 1) * 3;
uint bank = uint(max(indices[descriptor], 0));
uint first = indices[descriptor + 1];
uint count = indices[descriptor + 2];

auto read_pair = [&](uint local, uint column_group, uint quartet, uint block) {
    uint column = panel + column_group * 8 + fragment_column(local);
    uint k = (block * 8 + fragment_row(local)) * 8 + quartet;
    if (column >= OUTPUTS || k >= WIDTH / 4) return uint4(0);
    uint c0 = GATED ? column / 2 : column;
    uint c1 = GATED ? c0 + OUTPUTS / 2 : c0 + 1;
    auto read = [&](uint c) {
        size_t pos = (size_t(bank) * OUTPUTS + c) * (WIDTH / 4) + k;
        uint factor = bank * PARTITIONS + c / (OUTPUTS / PARTITIONS);
        return panel_weights(weight, scales, palette, factor, pos);
    };
    return pair_bf16_quartets(read(c0), read(c1));
};

threadgroup uint4 pairs[visits * blocks * groups * 32];
if constexpr (visits == 8)
    stage_weight_panel<visits, blocks, groups, true>(pairs, tid, threads, 0, read_pair);
uint group = simd % groups;
uint column = panel + group * 8 + fragment_column(lane);
uint start = 8 * (simd / groups);
if constexpr (visits == 8) {
    if (start >= count) return;
}
uint r = start + fragment_row(lane);
uint sorted_row = first + min(r, count - 1);
uint source = INDEXED ? uint(rows[sorted_row]) : sorted_row;
auto x = reinterpret_cast<device const uint4*>(input) + size_t(source) * 32 * blocks;
auto prepare_visit = [&](uint visit) {
    if constexpr (visits < 8) {
        stage_weight_panel<visits, blocks, groups, true>(pairs, tid, threads, visit, read_pair);
    }
};
float2 values = ordered_matrix_dot<blocks, 8, visits == 8 ? blocks : 2>(x, fragment_column(lane), start < count,
    prepare_visit, [&](uint visit, uint, uint block) {
        return pairs[(((visit % visits) * blocks + block) * groups + group) * 32 + lane];
    });
if (r < count && column - uint(column_offset[0]) < output_width) {
    bfloat16_t low = bfloat16_t(values.x);
    bfloat16_t high = bfloat16_t(values.y);
    if (GATED) {
        output[size_t(sorted_row) * (OUTPUTS / 2) + column / 2] =
            bfloat16_t(float(gate_factors[as_type<ushort>(low)]) * float(up_factors[as_type<ushort>(high)]));
    } else {
        output[size_t(sorted_row) * output_width + column - column_offset[0]] = low;
        output[size_t(sorted_row) * output_width + column + 1 - column_offset[0]] = high;
    }
}
