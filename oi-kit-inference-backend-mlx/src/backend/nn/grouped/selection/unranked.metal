// One SIMD group collaborates on the two scans of a single value-only
// partition. Each exchange pairs the same two positions as the serial scan.
threadgroup uint ids[COOPERATIVE ? WIDTH : 1];
threadgroup float values[COOPERATIVE ? WIDTH : 1];
threadgroup uint left[COOPERATIVE ? WIDTH / 2 : 1], right[COOPERATIVE ? WIDTH / 2 : 1];
threadgroup uint pivot_position, changed;

if constexpr (!COOPERATIVE) {
    uint row = thread_position_in_grid.x;
    thread uint local_ids[WIDTH];
    for (int i = 0; i < WIDTH; ++i) local_ids[i] = i;
    route_partition(scores + row * WIDTH, local_ids, COUNT - 1, WIDTH);
    for (int i = 0; i < COUNT; ++i) out[row * COUNT + i] = local_ids[i];
} else {
    uint lane = thread_position_in_grid.x;
    for (uint i = lane; i < WIDTH; i += 32) {
        ids[i] = i;
        values[i] = scores[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    int first = 0, last = WIDTH;
    constexpr int nth = COUNT - 1;
    while (true) {
        int mid = first + (last - first) / 2;
        auto equivalent = [&](int a, int b) {
            return !route_less(values, ids[a], ids[b]) && !route_less(values, ids[b], ids[a]);
        };
        // Finish a small subrange or a tied pivot using the serial guards.
        if (last - first <= 16 || equivalent(first, mid) ||
            equivalent(first, last - 1) || equivalent(mid, last - 1)) {
            if (lane == 0) route_partition(values, ids + first, nth - first, last - first);
            break;
        }
        if (lane == 0) {
            changed = route_sort3(values, ids, first, mid, last - 1);
            pivot_position = mid;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint pivot = ids[mid];
        bool active[WIDTH / 32], smaller[WIDTH / 32];
        int less_count = 0;
        #pragma unroll
        for (uint block = 0; block < WIDTH / 32; ++block) {
            int pos = int(lane + 32 * block);
            active[block] = first < pos && pos < last - 1;
            smaller[block] = active[block] && route_less(values, ids[pos], pivot);
            less_count += simd_sum(uint(smaller[block]));
        }
        int boundary = first + 1 + less_count;
        uint left_count = 0, right_count = 0;
        #pragma unroll
        for (uint block = 0; block < WIDTH / 32; ++block) {
            int pos = int(lane + 32 * block);
            uint low = active[block] && pos < boundary && !smaller[block];
            uint high = smaller[block] && pos >= boundary;
            uint low_index = left_count + simd_prefix_exclusive_sum(low);
            uint high_index = right_count + simd_prefix_exclusive_sum(high);
            if (low) left[low_index] = pos;
            if (high) right[high_index] = pos;
            left_count += simd_sum(low);
            right_count += simd_sum(high);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lane; j < left_count; j += 32) {
            int low = left[j], high = right[left_count - 1 - j];
            route_swap(ids, low, high);
            if (low == mid) pivot_position = high;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && boundary != pivot_position &&
            route_less(values, ids[pivot_position], ids[boundary])) {
            route_swap(ids, boundary, pivot_position);
            changed = 1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (boundary == nth) break;
        if (left_count == 0 && !changed) {
            if (lane == 0) route_partition(values, ids + first, nth - first, last - first);
            break;
        }
        if (nth < boundary) last = boundary;
        else first = boundary + 1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < COUNT) out[lane] = ids[lane];
}
