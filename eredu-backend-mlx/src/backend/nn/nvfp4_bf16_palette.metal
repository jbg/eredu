// One entry per (outer factor, E4M3 block scale, E2M1 code).
uint i = thread_position_in_grid.x;
constexpr float magnitudes[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
float value = (i & 8) ? -magnitudes[i & 7] : magnitudes[i & 7];
uint scale = (i >> 4) & 127;
float block = scale == 127 ? NAN : float(as_type<half>(ushort(scale << 7))) * 256.0f;
float outer = global_scale[i >> 11];
float scaled = OUTER_LAST ? (value * block) * outer : value * (block * outer);
table[i] = as_type<ushort>(bfloat16_t(scaled));
