// Place 32 retained keys and values in the lane order of their 8-by-8
// matrix fragments. Both regions contain the original BF16 bits.
uint i = thread_position_in_grid.x;
uint panel = threadgroup_position_in_grid.y;
uint bank = threadgroup_position_in_grid.z;
uint batch = bank / k_shape[1], head = bank % k_shape[1];
uint positions = k_shape[2];
constexpr uint words = 32 * 128 / 2;
device uint* tile = pairs + (size_t(bank) * ((positions + 31) / 32) + panel) * 2 * words;
if (i < words / 4) {
    uint lane = i % 16, quartet = (i / 16) % 8;
    uint t = panel * 32 + (i / 128) * 8 + fragment_column(lane);
    uint feature = fragment_row(lane) * 32 + quartet * 4;
    auto read = [&](uint key) {
        if (key >= positions) return ushort4(0);
        auto source = k + batch*k_strides[0] + head*k_strides[1]
                        + key*k_strides[2] + feature*k_strides[3];
        return attention_bf16_four(source, k_strides[3]);
    };
    reinterpret_cast<device uint4*>(tile)[i] = pair_bf16_quartets(read(t), read(t + 1));
}
uint lane = i % 32, chain = (i / 32) % 4;
uint t = panel * 32 + fragment_row(lane) * 4 + chain;
uint col = (i / 128) * 8 + fragment_column(lane);
ushort2 value = 0;
// The scalar tail consumes the incomplete quartet from the original V.
if (t < (positions & ~3u)) {
    auto source = v + batch*v_strides[0] + head*v_strides[1] + t*v_strides[2] + col*v_strides[3];
    value = ushort2(as_type<ushort>(source[0]), as_type<ushort>(source[v_strides[3]]));
}
tile[words + i] = as_type<uint>(value);
