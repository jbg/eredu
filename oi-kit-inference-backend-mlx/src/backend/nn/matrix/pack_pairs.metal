// Reorder BF16 storage into the two elements each matrix lane consumes.
// Padding completes the last matrix block without reading past a source row.
constexpr uint blocks = (WIDTH + 255) / 256;
constexpr uint vectors = WIDTH / 4;
uint index = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
device const auto* source = reinterpret_cast<device const packed_ushort4*>(input);
ushort4 low = 0, high = 0;
if (WEIGHTS) {
    uint lane = index % 32;
    uint block = (index / 32) % blocks;
    uint quartet = index / (32 * blocks);
    uint k = (block * 8 + fragment_row(lane)) * 8 + quartet;
    size_t start = size_t(row * 8 + fragment_column(lane)) * vectors;
    if (k < vectors) {
        low = source[start + k];
        high = source[start + vectors + k];
    }
} else {
    uint block = (index / 4) % blocks;
    uint quartet = index / (4 * blocks);
    uint k = (block * 8 + (index % 4) * 2) * 8 + quartet;
    size_t start = size_t(row) * vectors;
    if (k < vectors) low = source[start + k];
    if (k + 8 < vectors) high = source[start + k + 8];
}
reinterpret_cast<device uint4*>(output)[size_t(row) * (WEIGHTS ? 256 : 32) * blocks + index] =
    pair_bf16_quartets(low, high);
