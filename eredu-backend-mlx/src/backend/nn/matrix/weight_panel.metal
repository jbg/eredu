// Stage consecutive reduction visits for all prompt-row fragments in a workgroup.
// ReadPair maps a matrix lane and logical quartet to a pair of BF16 operands.
template <uint Visits, uint Blocks, uint Groups, bool RowMajor = false, typename ReadPair>
inline void stage_weight_panel(threadgroup uint4* panel, uint tid, uint threads,
                               uint visit, ReadPair read_pair) {
    if (visit % Visits != 0) return;
    if (visit != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < Visits * Blocks * Groups * 32; i += threads) {
        if constexpr (RowMajor) {
            // Adjacent readers fetch neighboring quartets of a checkpoint row.
            // Scatter them into the SIMD matrix lane and reduction-visit order.
            uint row = (i / Visits) % 8;
            uint block = (i / (8 * Visits)) % Blocks;
            uint pair = (i / (8 * Visits * Blocks)) % 4;
            uint group = i / (32 * Visits * Blocks);
            uint lane = (row / 4) * 16 + (row % 4) * 2 + (pair / 2) * 8 + pair % 2;
            uint quartet = fragment_quartet(visit) + (i % Visits) * (8 / Visits);
            uint part = fragment_quartet(quartet) % Visits;
            panel[((part * Blocks + block) * Groups + group) * 32 + lane] =
                read_pair(lane, group, quartet, block);
        } else {
            // The retained weight layout already follows matrix lane order.
            uint part = i / (Blocks * Groups * 32);
            panel[i] = read_pair(i % 32, (i / 32) % Groups, fragment_quartet(visit + part),
                                 (i / (Groups * 32)) % Blocks);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
