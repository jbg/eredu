#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
uint index = thread_position_in_threadgroup.x;
uint lane = index % LANES;
uint column = threadgroup_position_in_grid.y * (THREADS / LANES) + index / LANES;
uint row = threadgroup_position_in_grid.z;
size_t x = size_t(row) * WIDTH;
size_t w = size_t(column) * WIDTH;
constexpr bool wide = LANES == 32;
constexpr uint block_width = wide ? 64 : 16;
constexpr uint complete = WIDTH / block_width * block_width;

// A wide dot has four independent feature chains per logical lane. A SIMD
// group computes them as two halves before merging to sixteen logical lanes.
float first = 0.0f;
float second = 0.0f;
if (column < COLUMNS) {
    for (uint i = lane; i < complete; i += block_width) {
        first += float(input[x + i]) * float(weight[w + i]);
        if (wide) second += float(input[x + i + 32]) * float(weight[w + i + 32]);
    }
}
if (wide) {
    float other_first = simd_shuffle_down(first, 16);
    float other_second = simd_shuffle_down(second, 16);
    first = ((first + other_first) + second) + other_second;
}

float a = simd_shuffle_down(first, 1);
float b = simd_shuffle_down(first, 2);
float c = simd_shuffle_down(first, 3);
float group = ((first + a) + b) + c;
float next = simd_shuffle_down(group, 4);
float third = simd_shuffle_down(group, 8);
float last = simd_shuffle_down(group, 12);
if (lane == 0 && column < COLUMNS) {
    float result = ((group + next) + third) + last;
    for (uint i = complete; i < WIDTH; ++i)
        result += float(input[x + i]) * float(weight[w + i]);
    out[size_t(row) * COLUMNS + column] = result;
}
