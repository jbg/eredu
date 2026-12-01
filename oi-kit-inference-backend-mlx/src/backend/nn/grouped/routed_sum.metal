#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint col = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
size_t first = size_t(token) * SLOTS;
Output sum = Output(0);
for (uint slot = 0; slot < SLOTS; ++slot) {
    size_t row = size_t(inverse[first + slot]);
    Output weighted = Output(float(values[row * WIDTH + col]) * float(weights[first + slot]));
    sum = Output(float(weighted) + float(sum));
}
out[size_t(token) * WIDTH + col] = sum;
