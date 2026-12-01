template <bool SQUARE>
inline float ordered_row_value(float value) {
    return SQUARE ? value * value : value;
}

template <uint WIDTH, bool SQUARE, typename Row>
inline float ordered_row_sum(Row values) {
    constexpr uint blocks = WIDTH / 16;
    constexpr uint paired_blocks = blocks == 1 ? 1 : (blocks & ~1u);
    float4 lanes = 0.0f;
    if (paired_blocks > 0) {
        for (uint lane = 0; lane < 4; ++lane) {
            float4 main, secondary = 0.0f;
            for (uint j = 0; j < 4; ++j) main[j] = ordered_row_value<SQUARE>(values[j * 4 + lane]);
            if (paired_blocks >= 2) {
                for (uint j = 0; j < 4; ++j) main[j] += ordered_row_value<SQUARE>(values[16 + j * 4 + lane]);
            }
            if (paired_blocks >= 4) {
                for (uint block = 2; block + 2 < paired_blocks; block += 2) {
                    for (uint j = 0; j < 4; ++j) {
                        size_t offset = block * 16 + j * 4 + lane;
                        main[j] += ordered_row_value<SQUARE>(values[offset]);
                        secondary[j] += ordered_row_value<SQUARE>(values[offset + 16]);
                    }
                }
                for (uint j = 0; j < 4; ++j) {
                    size_t offset = (paired_blocks - 2) * 16 + j * 4 + lane;
                    main[j] += secondary[j];
                    main[j] += ordered_row_value<SQUARE>(values[offset]);
                    main[j] += ordered_row_value<SQUARE>(values[offset + 16]);
                }
            }
            lanes[lane] = (main.x + main.z) + (main.y + main.w);
        }
    }
    uint i = paired_blocks * 16;
    for (; i + 4 <= WIDTH; i += 4) {
        for (uint j = 0; j < 4; ++j) lanes[j] += ordered_row_value<SQUARE>(values[i + j]);
    }
    if (i + 2 <= WIDTH) {
        lanes.x += ordered_row_value<SQUARE>(values[i++]);
        lanes.y += ordered_row_value<SQUARE>(values[i++]);
    }
    if (i < WIDTH) lanes.x += ordered_row_value<SQUARE>(values[i]);
    return (lanes.x + lanes.y) + (lanes.z + lanes.w);
}
