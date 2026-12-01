// Adapted from SLEEF xtanhf, expk2f and df.h at revision
// 5a1d179df9cf652951b59010a2d2075372d67f68. See THIRD-PARTY-NOTICES.

inline float2 pair_exp(float x) {
    int exponent = int(rint(x * 0x1.715476p+0f));
    float multiple = float(exponent);
    float2 reduced = pair_sum(float2(x, 0.0f), float2(multiple * -0.69314575f, 0.0f));
    reduced = pair_sum(reduced, float2(multiple * -1.4286068e-6f, 0.0f));
    float polynomial = fma(0.00019809602f, reduced.x, 0.0013942565f);
    polynomial = fma(polynomial, reduced.x, 0.008333457f);
    polynomial = fma(polynomial, reduced.x, 0.041666374f);
    float2 tail = pair_sum(pair_mul(reduced, float2(polynomial, 0.0f)), float2(0.16666666f, 0.0f));
    tail = pair_sum(pair_mul(reduced, tail), float2(0.5f, 0.0f));
    float2 fraction = pair_sum(reduced, pair_mul(pair_square(reduced), tail));
    float scale = as_type<float>(uint(127 + exponent) << 23);
    return pair_ordered_sum(float2(1.0f, 0.0f), fraction) * scale;
}

inline float paired_tanh_f32(float value) {
    if (isnan(value)) return value;
    if (abs(value) > 8.66434f) return copysign(1.0f, value);
    float2 exponential = pair_exp(abs(value));
    float high = metal::precise::divide(1.0f, exponential.x);
    float error = fma(-exponential.y, high, fma(-exponential.x, high, 1.0f));
    float2 inverse = float2(high, high * error);
    float2 difference = pair_ordered_sum(exponential, -inverse);
    float2 total = pair_ordered_sum(exponential, inverse);
    float reciprocal = metal::precise::divide(1.0f, total.x);
    float quotient = difference.x * reciprocal;
    float quotient_error = fma(difference.x, reciprocal, -quotient);
    float inverse_error = fma(-total.y, reciprocal, fma(-total.x, reciprocal, 1.0f));
    return copysign(quotient + fma(quotient, inverse_error,
        fma(difference.y, reciprocal, quotient_error)), value);
}
