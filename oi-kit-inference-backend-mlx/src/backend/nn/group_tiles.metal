uint lane = thread_position_in_threadgroup.x;
threadgroup int starts[BINS];
threadgroup int ends[BINS];
threadgroup int offsets[BINS + 1];
for (uint bin = lane; bin < BINS; bin += THREADS) {
    // The first and last bin collect invalid group IDs so every row has a
    // descriptor, including rows whose projection must be zero.
    int first = bin == 0 ? 0 : group_lower_bound(group_ids, ROWS, int(bin) - 1);
    int end = bin == BINS - 1 ? ROWS : group_lower_bound(group_ids, ROWS, int(bin));
    starts[bin] = first;
    ends[bin] = end;
    offsets[bin] = end == first ? 0 : 1 + (end - first - 1) / TILE_ROWS;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
    int total = 0;
    for (uint bin = 0; bin < BINS; ++bin) {
        int count = offsets[bin];
        offsets[bin] = total;
        total += count;
    }
    offsets[BINS] = total;
    tiles[0] = total;
    tiles[1] = 0;
    tiles[2] = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint bin = lane; bin < BINS; bin += THREADS) {
    for (int tile = offsets[bin]; tile < offsets[bin + 1]; ++tile) {
        int first = starts[bin] + (tile - offsets[bin]) * TILE_ROWS;
        uint at = (uint(tile) + 1) * 3;
        tiles[at] = (bin == 0 || bin == BINS - 1) ? -1 : int(bin) - 1;
        tiles[at + 1] = first;
        tiles[at + 2] = min(TILE_ROWS, ends[bin] - first);
    }
}
for (uint tile = uint(offsets[BINS]) + lane; tile < CAPACITY; tile += THREADS) {
    uint at = (tile + 1) * 3;
    tiles[at] = -1;
    tiles[at + 1] = 0;
    tiles[at + 2] = 0;
}
