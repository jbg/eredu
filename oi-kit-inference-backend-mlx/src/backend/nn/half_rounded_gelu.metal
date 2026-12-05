uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
// Read each full 32-by-8 tile in column order for a transposed matrix.
if (x_ndim == 2 && x_strides[0] < x_strides[1]) {
    uint left = col & ~31u, top = row & ~7u;
    if (left + 32 <= uint(x_shape[1]) && top + 8 <= uint(x_shape[0])) {
        uint lane = 32 * (row - top) + col - left;
        row = top + lane % 8;
        col = left + lane / 8;
    }
}
size_t start = x_ndim == 2 ? row * x_strides[0] :
    elem_to_loc<size_t>(row, x_shape, x_strides, x_ndim - 1);
float v = x[start + col * x_strides[x_ndim - 1]];
uint i = row * x_shape[x_ndim - 1] + col;
out[i] = v <= -10.0f ? 0.0f :
    (v < 10.0f ? table[as_type<ushort>(half(v))] : v);
