#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

uint channel = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
size_t input_base = batch * input_strides[0] + channel * input_strides[2];
size_t history_base = batch * history_strides[0] + channel * history_strides[2];
float signal[TAPS];
#pragma unroll
for (uint tap = 0; tap < TAPS - 1; ++tap) {
    uint position = row + tap;
    signal[tap] = position < TAPS - 1
        ? (HAS_HISTORY ? float(history[history_base + position * history_strides[1]]) : 0.0f)
        : float(input[input_base + (position - (TAPS - 1)) * input_strides[1]]);
}
float current = float(input[input_base + row * input_strides[1]]);
signal[TAPS - 1] = current;
size_t weight_base = channel * weights_strides[0];
float sum = 0.0f;
if (!MODULATED || ADD_PRODUCTS) {
    #pragma unroll
    for (uint tap = 0; tap < TAPS; ++tap)
        sum += signal[tap] * float(weights[weight_base + tap * weights_strides[1]]);
}
if constexpr (MODULATED) {
    uint group = channel / (threads_per_grid.x / offsets_shape[2]);
    size_t base = batch * offsets_strides[0] + row * offsets_strides[1] + group * offsets_strides[2];
    #pragma unroll
    for (uint lag = 0; lag < TAPS; ++lag) {
        uint tap = TAPS - 1 - lag;
        float gain = float(offsets[base + lag * offsets_strides[3]]);
        if (!ADD_PRODUCTS) gain += float(weights[weight_base + tap * weights_strides[1]]);
        float term = signal[tap] * gain;
        sum = (!ADD_PRODUCTS && lag == 0) ? term : sum + term;
    }
}
float residual = current + sum;
output[(size_t(batch) * threads_per_grid.y + row) * threads_per_grid.x + channel] =
    Output(DIVIDE ? metal::precise::divide(residual, scale[0]) : residual * scale[0]);
if (row + 1 == threads_per_grid.y) {
    #pragma unroll
    for (uint tap = 0; tap < TAPS - 1; ++tap)
        next_history[(size_t(batch) * (TAPS - 1) + tap) * threads_per_grid.x + channel] = signal[tap + 1];
}
