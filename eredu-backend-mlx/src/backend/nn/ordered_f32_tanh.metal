// The scalar tanh reduces small inputs with a separate polynomial in x^2
// and larger inputs with (1 - exp(-2|x|)) / (1 + exp(-2|x|)).
inline float ordered_tanh_f32(float x) {
    float magnitude = abs(x);
    if (isnan(x)) return x;
    if (magnitude >= as_type<float>(0x41102cb4u)) return copysign(1.0f, x);
    if (magnitude >= 0.75f) {
        int exponent;
        float2 e = ordered_exp_components(-2.0f * magnitude, exponent);
        e = float2(ldexp(e.x, exponent), ldexp(e.y, exponent));
        float2 numerator = pair_sum(float2(1.0f, 0.0f), -e);
        float2 denominator = pair_sum(float2(1.0f, 0.0f), e);
        float q = metal::precise::divide(numerator.x, denominator.x);
        float residual = fma(-q, denominator.y, fma(-q, denominator.x, numerator.x)) + numerator.y;
        return copysign(q + metal::precise::divide(residual, denominator.x), x);
    }
    if (magnitude < as_type<float>(0x32000000u)) return x;
    float square = x * x;
    float polynomial;
    if (magnitude < 0.125f) {
        polynomial = fma(as_type<float>(0x3e075604u), square, as_type<float>(0xbeaaa9edu));
    } else {
        bool small = magnitude < 0.5f;
        float a = as_type<float>(small ? 0xbbd621d2u : 0xbb883eccu);
        float b = as_type<float>(small ? 0x3cadd2b4u : 0x3c991673u);
        float c = as_type<float>(small ? 0xbd5cb058u : 0xbd585d60u);
        float d = as_type<float>(small ? 0x3e088701u : 0x3e0851d2u);
        float e = as_type<float>(small ? 0xbeaaaaa6u : 0xbeaaa8aeu);
        polynomial = fma(fma(fma(fma(a, square, b), square, c), square, d), square, e);
    }
    return fma(x, square * polynomial, x);
}
