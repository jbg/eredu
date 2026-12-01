// Adapted from SLEEF xtanhf, expk2f and df.h at revision
// 5a1d179df9cf652951b59010a2d2075372d67f68. See THIRD-PARTY-NOTICES.
#pragma clang fp contract(off)

inline float2 pair_sum(float2 a, float2 b) {
    float high = a.x + b.x;
    float carried = high - a.x;
    float low = (a.x - (high - carried)) + (b.x - carried);
    return float2(high, low + (a.y + b.y));
}

inline float2 pair_ordered_sum(float2 a, float2 b) {
    float high = a.x + b.x;
    float error = (a.x - high) + b.x;
    return float2(high, (error + a.y) + b.y);
}

inline float2 pair_mul(float2 a, float2 b) {
    float high = a.x * b.x;
    return float2(high, fma(a.x, b.y, fma(a.y, b.x, fma(a.x, b.x, -high))));
}

inline float2 pair_square(float2 a) {
    float high = a.x * a.x;
    return float2(high, fma(a.x + a.x, a.y, fma(a.x, a.x, -high)));
}
