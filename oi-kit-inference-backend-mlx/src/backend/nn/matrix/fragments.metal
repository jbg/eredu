// The four packed pairs hold successive terms of four independent FP32
// chains. The eight quartets are visited in bit-reversed order so adjacent
// partials reproduce the scalar kernel's shuffle-down tree (4, 2, 1).
template <uint Blocks, uint VisitUnroll = 1, uint BlockUnroll = 2, typename PrepareVisit, typename WeightPairs>
inline float2 ordered_matrix_dot(device const uint4* input_pairs, uint pair_column,
                                 bool active, PrepareVisit prepare_visit, WeightPairs weight_pairs) {
    float2 partials[3][4];
    float2 result = 0;
    #pragma clang loop unroll_count(VisitUnroll)
    for (uint visit = 0; visit < 8; ++visit) {
        uint quartet = fragment_quartet(visit);
        prepare_visit(visit);
        if (!active) continue;
        simdgroup_float8x8 sums[4];
        for (uint chain = 0; chain < 4; ++chain)
            sums[chain] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll_count(BlockUnroll)
        for (uint block = 0; block < Blocks; ++block) {
            uint4 x = input_pairs[(quartet * Blocks + block) * 4 + pair_column / 2];
            uint4 w = weight_pairs(visit, quartet, block);
            for (uint chain = 0; chain < 4; ++chain) {
                simdgroup_bfloat8x8 left, right;
                bfloat2 a = as_type<bfloat2>(x[chain]);
                bfloat2 b = as_type<bfloat2>(w[chain]);
                left.thread_elements()[0] = a.x;
                left.thread_elements()[1] = a.y;
                right.thread_elements()[0] = b.x;
                right.thread_elements()[1] = b.y;
                simdgroup_multiply_accumulate(sums[chain], left, right, sums[chain]);
            }
        }
        float2 final_chains[4];
        for (uint chain = 0; chain < 4; ++chain) {
            float2 value(sums[chain].thread_elements()[0], sums[chain].thread_elements()[1]);
            final_chains[chain] = ordered_fragment_partial(partials, visit, chain, value);
        }
        if (visit == 7)
            result = (final_chains[0] + final_chains[1]) + (final_chains[2] + final_chains[3]);
    }
    return result;
}
