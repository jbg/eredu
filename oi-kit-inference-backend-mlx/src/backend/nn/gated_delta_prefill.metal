uint elem = thread_position_in_grid.x;
uint vd = elem % VD;
uint group = elem / VD;
uint h = group % H;
uint b = group / H;
uint state_base = group * KD * VD + vd;
// Each thread owns one value column for the entire chunk. Bound its private
// storage for wide keys, which use the output buffer between tokens.
constexpr bool keep_local = KD > 0 && KD <= 256;
float memory[keep_local ? KD : 1];
if constexpr (keep_local) {
    for (uint kd = 0; kd < KD; ++kd) {
        memory[kd] = float(state[state_base + kd * VD]);
    }
}
for (uint t = 0; t < L; ++t) {
    uint gh = (b * L + t) * H + h;
    uint vec_base = gh * KD;
    uint value_base = gh * VD;
    float kv_mem = 0.0f;
    for (uint kd = 0; kd < KD; ++kd) {
        float gate = metal::exp(float(g[VECTOR_DECAY ? vec_base + kd : gh]));
        uint index = state_base + kd * VD;
        float prev = keep_local ? memory[kd] : (t == 0 ? float(state[index]) : state_out[index]);
        kv_mem += prev * gate * float(key[vec_base + kd]);
    }
    float delta = (float(value[value_base + vd]) - kv_mem) * float(beta[gh]);
    float acc = 0.0f;
    for (uint kd = 0; kd < KD; ++kd) {
        float gate = metal::exp(float(g[VECTOR_DECAY ? vec_base + kd : gh]));
        uint index = state_base + kd * VD;
        float prev = keep_local ? memory[kd] : (t == 0 ? float(state[index]) : state_out[index]);
        float updated = prev * gate + float(key[vec_base + kd]) * delta;
        if constexpr (keep_local) {
            memory[kd] = updated;
        } else {
            state_out[index] = updated;
        }
        acc += updated * float(query[vec_base + kd]);
    }
    out[value_base + vd] = OutT(acc);
}
if constexpr (keep_local) {
    for (uint kd = 0; kd < KD; ++kd) {
        state_out[state_base + kd * VD] = memory[kd];
    }
}
