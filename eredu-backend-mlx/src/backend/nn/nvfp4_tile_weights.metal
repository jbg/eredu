// Each packed halfword supplies the four adjacent BF16 dot-product chains.
inline ushort4 nvfp4_weights(device const uint* weight, device const uchar* scales,
                             device const ushort* palette, uint factor, size_t pos) {
    ushort bits = reinterpret_cast<device const ushort*>(weight)[pos];
    uint4 codes = (uint4(bits) >> uint4(0, 4, 8, 12)) & 15u;
    size_t origin = (size_t(factor) * 128 + min(uint(scales[pos / 4]), 127u)) * 16;
    device const ushort* table = palette + origin;
    return ushort4(table[codes.x], table[codes.y], table[codes.z], table[codes.w]);
}
