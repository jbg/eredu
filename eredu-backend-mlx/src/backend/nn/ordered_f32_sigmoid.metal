inline float2 sigmoid_normalize(float2 a) {
    float high = a.x + a.y;
    return float2(high, (a.x - high) + a.y);
}

inline float2 ordered_exp_components(float x, thread int& exponent) {
    // Match the range reduction and quadratic used by the scalar host
    // exponential. Preserve the low components until FP32 rounding.
    constexpr float c0 = 0x1.715476p+7f;
    constexpr float c1 = 0x1.4ae0cp-19f;
    constexpr float c2 = -0x1p-44f;
    float product = x * c0;
    float integer = rint(product);
    float tail = x * c1;
    float2 fraction = sigmoid_normalize(pair_sum(
        float2(product - integer, fma(x, c0, -product)),
        float2(tail, fma(x, c1, -tail) + x * c2)));
    if (fraction.x > 0.5f || (fraction.x == 0.5f && fraction.y > 0.0f)) {
        integer += 1.0f;
        fraction.x -= 1.0f;
    } else if (fraction.x < -0.5f || (fraction.x == -0.5f && fraction.y < 0.0f)) {
        integer -= 1.0f;
        fraction.x += 1.0f;
    }
    int index = int(integer);
    constexpr float2 quadratic = float2(0x1.ebfbep-17f, -0x1.9e5354p-46f);
    constexpr float2 linear = float2(0x1.62e446p-8f, -0x1.83de4ap-33f);
    float2 correction = pair_mul(fraction, pair_sum(linear, pair_mul(quadratic, fraction)));
    float2 scale = sigmoid_exp2_table[uint(index) & 127u];
    exponent = index >> 7;
    return pair_sum(scale, pair_mul(scale, correction));
}

inline float ordered_exp_f32(float x) {
    if (isnan(x)) return x;
    if (x <= -104.0f) return 0.0f;
    if (x >= 89.0f) return INFINITY;
    int exponent;
    float2 value = ordered_exp_components(x, exponent);
    return ldexp(value.x + value.y, exponent);
}

inline float ordered_sigmoid_f32(float logit) {
    // Beyond these finite bounds the separately rounded sigmoid is 1 or 0.
    if (isnan(logit)) return logit;
    if (logit >= 17.0f) return 1.0f;
    if (logit <= -89.0f) return 0.0f;
    return metal::precise::divide(1.0f, 1.0f + ordered_exp_f32(-logit));
}

inline float ordered_sigmoid_product(float logit, float value) {
    return value * ordered_sigmoid_f32(logit);
}
