// Each lane of an Apple 8-by-8 matrix fragment owns two adjacent columns.
inline uint fragment_row(uint lane) {
    return ((lane / 4) & 4) + (lane / 2) % 4;
}
inline uint fragment_column(uint lane) {
    return ((lane / 4) & 2) * 2 + (lane % 2) * 2;
}
inline uint4 pair_bf16_quartets(ushort4 low, ushort4 high) {
    return uint4(low) | (uint4(high) << 16);
}

inline uint fragment_quartet(uint visit) {
    return ((visit & 1) << 2) + (visit & 2) + ((visit & 4) >> 2);
}

inline float2 ordered_fragment_partial(thread float2 (&partials)[3][4], uint visit,
                                       uint chain, float2 value) {
    if (visit & 1) value = partials[0][chain] + value;
    else partials[0][chain] = value;
    if ((visit & 3) == 3) value = partials[1][chain] + value;
    else if ((visit & 3) == 1) partials[1][chain] = value;
    if (visit == 7) return partials[2][chain] + value;
    if (visit == 3) partials[2][chain] = value;
    return value;
}
