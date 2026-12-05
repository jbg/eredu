uint feature = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
size_t row = size_t(batch) * target_shape[1] + token;
size_t dst = row * target_shape[2] + feature;
bool replace = mask[batch * mask_strides[0] + token * mask_strides[1]];
int source_row = offsets[row * offsets_strides[0]];

// Metal masked scatter retains the destination once the source is exhausted.
if (replace && source_row < source_shape[0]) {
    out[dst] = source[source_row * source_strides[0] + feature * source_strides[1]];
} else {
    auto base = batch * target_strides[0] + token * target_strides[1];
    out[dst] = target[base + feature * target_strides[2]];
}
