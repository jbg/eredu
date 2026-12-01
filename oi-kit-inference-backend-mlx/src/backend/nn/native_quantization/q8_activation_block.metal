// Preserve the stored half scale and round codes against the FP32 scale.
inline float q8_activation_scale(float peak) {
    return metal::precise::divide(abs(peak), 127.0f);
}

inline float q8_activation_inverse(float scale) {
    return scale == 0.0f ? 0.0f : metal::precise::divide(1.0f, scale);
}

inline char q8_activation_code(float value, float inverse) {
    return char(rint(value * inverse));
}

// A matrix lane consumes an adjacent pair from each eight-feature fragment.
// Place its four pairs together for two half4 loads per block.
template <bool Matrix>
inline uint q8_code_index(uint index) {
    if (!Matrix) return index;
    uint lane = index % 32;
    uint pair = (lane % 8) / 2;
    uint fragment_index = lane / 8;
    return index - lane + pair * 8 + fragment_index * 2 + lane % 2;
}
