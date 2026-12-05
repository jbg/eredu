#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint col = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
uint batch_head = thread_position_in_grid.z;
uint batch = batch_head / uint(value_shape[1]);
uint head = batch_head % uint(value_shape[1]);
auto row = value + batch * value_strides[0] + head * value_strides[1] + token * value_strides[2];
size_t dst = (size_t(batch_head) * value_shape[2] + token) * value_shape[3] + col;
auto x = row[col * value_strides[3]];
if (col >= DIMENSIONS) {
    out[dst] = x;
    return;
}
constexpr uint half_width = DIMENSIONS / 2;
bool first = TRADITIONAL ? (col % 2 == 0) : col < half_width;
uint partner = TRADITIONAL ? (col ^ 1) : (first ? col + half_width : col - half_width);
uint coefficient = HALF_TABLE ? (TRADITIONAL ? col / 2 : col % half_width) : col;
uint table_batch = cosine_shape[0] == 1 ? 0 : batch;
float c = float(cosine[table_batch * cosine_strides[0] + token * cosine_strides[2] + coefficient * cosine_strides[3]]);
float s = float(sine[table_batch * sine_strides[0] + token * sine_strides[2] + coefficient * sine_strides[3]]);
float y = float(row[partner * value_strides[3]]);
if constexpr (RECURRENT) {
    // Round the second component's product before fusing the first component.
    float rotated = first ? metal::fma(float(x), c, -(y * s)) : metal::fma(y, s, float(x) * c);
    out[dst] = decltype(x)(rotated);
} else {
    Work p = Work(float(x) * c);
    Work q = Work((first ? -y : y) * s);
    out[dst] = decltype(x)(float(p) + float(q));
}
