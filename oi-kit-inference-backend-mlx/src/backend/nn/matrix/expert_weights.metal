// Each loader supplies the same four BF16 lanes to the ordered matrix dot.
inline ushort4 panel_weights(device const uint* weight, device const uchar* scales,
                             device const ushort* palette, uint factor, size_t quartet) {
    return nvfp4_weights(weight, scales, palette, factor, quartet);
}

inline ushort4 panel_weights(device const bfloat16_t* weight, device const int*,
                             device const int*, uint, size_t quartet) {
    return ushort4(reinterpret_cast<device const packed_ushort4*>(weight)[quartet]);
}
