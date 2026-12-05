#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint sample = thread_position_in_grid.x;
uint batch = thread_position_in_grid.y;
uint block = sample / HOP;
uint first = sample < TAPS ? 0 : (sample - TAPS) / HOP + 1;
uint last = metal::min(block, uint(frames_shape[2]) - 1);
uint tap = sample - first * HOP;
auto values = frames + batch * frames_strides[0];
float sum = 0.0f;
float energy = 0.0f;
for (uint frame = first; frame <= last; ++frame, tap -= HOP) {
    float w = window[tap * window_strides[1]];
    float x = values[tap * frames_strides[1] + frame * frames_strides[2]];
    if constexpr (CONSTRAIN) {
        // MLX maximum/minimum propagate NaNs and take the bound on ties.
        float lower = -1.0f * w;
        x = metal::isnan(x) || x > lower ? x : lower;
        x = metal::isnan(x) || x < w ? x : w;
    }
    float term = x * w;
    // The highest phase initializes the sum; absent phases contribute +0.
    sum = (block - frame == (TAPS - 1) / HOP) ? term : sum + term;
    if (batch == 0) energy += w * w;
}
audio[size_t(batch) * threads_per_grid.x + sample] = last < block ? sum + 0.0f : sum;
if (batch == 0) envelope[sample] = energy;
