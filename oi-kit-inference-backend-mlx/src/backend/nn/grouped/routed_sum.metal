#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint col = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
size_t first = size_t(token) * SLOTS;
Output sum = Output(0);
for (uint slot = 0; slot < SLOTS; ++slot) {
    size_t index = size_t(indices[first + slot]);
    size_t row = TOKEN_LOCAL ? first + index : index;
    size_t coefficient = TOKEN_LOCAL ? row : first + slot;
    Output weighted = Output(float(values[row * WIDTH + col]) * float(weights[coefficient]));
    sum = Output(float(weighted) + float(sum));
}
out[size_t(token) * WIDTH + col] = sum;
