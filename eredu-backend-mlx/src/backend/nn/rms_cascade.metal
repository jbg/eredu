// Fixed four-level FP32 row reduction shared with the CPU normalization mechanism.
template <size_t lanes = 4, size_t parallel = 4, typename Pointer>
inline float cascade_sum_f32(Pointer values, size_t size) {
  const size_t vectors = size / lanes;
  const size_t steps = vectors / parallel;
  size_t ceil_log = 0;
  for (size_t n = steps > 0 ? steps - 1 : 0; n; n >>= 1) {
    ++ceil_log;
  }
  const size_t power = metal::max(size_t(4), ceil_log / 4);
  const size_t chunk = size_t(1) << power;
  float sums[4][parallel][lanes] = {};
  size_t i = 0;
  for (; i + chunk <= steps;) {
    for (size_t end = i + chunk; i < end; ++i) {
      for (size_t p = 0; p < parallel; ++p) {
        for (size_t lane = 0; lane < lanes; ++lane) {
          sums[0][p][lane] += values[(i * parallel + p) * lanes + lane];
        }
      }
    }
    for (size_t level = 1; level < 4; ++level) {
      for (size_t p = 0; p < parallel; ++p) {
        for (size_t lane = 0; lane < lanes; ++lane) {
          sums[level][p][lane] += sums[level - 1][p][lane];
          sums[level - 1][p][lane] = 0;
        }
      }
      if (i & ((chunk - 1) << (level * power))) {
        break;
      }
    }
  }
  for (; i < steps; ++i) {
    for (size_t p = 0; p < parallel; ++p) {
      for (size_t lane = 0; lane < lanes; ++lane) {
        sums[0][p][lane] += values[(i * parallel + p) * lanes + lane];
      }
    }
  }
  for (size_t level = 1; level < 4; ++level) {
    for (size_t p = 0; p < parallel; ++p) {
      for (size_t lane = 0; lane < lanes; ++lane) {
        sums[0][p][lane] += sums[level][p][lane];
      }
    }
  }
  for (size_t v = steps * parallel; v < vectors; ++v) {
    for (size_t lane = 0; lane < lanes; ++lane) {
      sums[0][0][lane] += values[v * lanes + lane];
    }
  }
  for (size_t p = 1; p < parallel; ++p) {
    for (size_t lane = 0; lane < lanes; ++lane) {
      sums[0][0][lane] += sums[0][p][lane];
    }
  }
  float sum = 0;
  for (size_t tail = vectors * lanes; tail < size; ++tail) {
    sum += values[tail];
  }
  for (size_t lane = 0; lane < lanes; ++lane) {
    sum += sums[0][0][lane];
  }
  return sum;
}

// One thread per independent chain preserves the cascade's FP32 addition order.
// A 32-thread SIMD group exchanges chains without changing the merge tree.
template <size_t lanes = 4, typename Pointer>
inline float parallel_cascade_sum_f32(Pointer values, size_t size, uint lane_id) {
  constexpr size_t parallel = 4;
  static_assert(lanes * parallel <= 32, "cascade chains must fit in one SIMD group");
  const size_t vectors = size / lanes;
  const size_t steps = vectors / parallel;
  size_t ceil_log = 0;
  for (size_t n = steps > 0 ? steps - 1 : 0; n; n >>= 1) {
    ++ceil_log;
  }
  const size_t power = metal::max(size_t(4), ceil_log / 4);
  const size_t chunk = size_t(1) << power;
  float partial = 0;
  if (lane_id < parallel * lanes) {
    const size_t p = lane_id / lanes;
    const size_t lane = lane_id % lanes;
    float sums[4] = {};
    size_t i = 0;
    for (; i + chunk <= steps;) {
      for (size_t end = i + chunk; i < end; ++i) {
        sums[0] += values[(i * parallel + p) * lanes + lane];
      }
      for (size_t level = 1; level < 4; ++level) {
        sums[level] += sums[level - 1];
        sums[level - 1] = 0;
        if (i & ((chunk - 1) << (level * power))) {
          break;
        }
      }
    }
    for (; i < steps; ++i) {
      sums[0] += values[(i * parallel + p) * lanes + lane];
    }
    for (size_t level = 1; level < 4; ++level) {
      sums[0] += sums[level];
    }
    if (p == 0) {
      for (size_t v = steps * parallel; v < vectors; ++v) {
        sums[0] += values[v * lanes + lane];
      }
    }
    partial = sums[0];
  }
  // All lanes participate in each shuffle. Each component keeps p=0,1,2,3
  // addition order; all lanes then receive the same tail-first completed sum.
  const uint component = lane_id % lanes;
  float merged = simd_shuffle(partial, component);
  for (uint p = 1; p < parallel; ++p) {
    merged += simd_shuffle(partial, p * lanes + component);
  }
  float sum = 0;
  for (size_t tail = vectors * lanes; tail < size; ++tail) {
    sum += values[tail];
  }
  for (uint lane = 0; lane < lanes; ++lane) {
    sum += simd_shuffle(merged, lane);
  }
  return sum;
}

// One SIMD group per complete first-level chunk. Join the chunk sums in
// order before the parallel chains and feature lanes are folded together.
template <uint Lanes, uint Chunks, typename Pointer>
inline float chunked_cascade_sum_f32(Pointer values, threadgroup float* partial,
                                     uint lane, uint chunk) {
  constexpr uint chains = 4 * Lanes;
  static_assert(chains <= 32 && Chunks < 16, "complete first-level chunks");
  if (lane < chains) {
    float sum = 0.0f;
    #pragma unroll
    for (uint step = 0; step < 16; ++step)
      sum += values[(chunk * 16 + step) * chains + lane];
    partial[chunk * chains + lane] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float chain = 0.0f;
  if (lane < chains) {
    #pragma unroll
    for (uint c = 0; c < Chunks; ++c) chain += partial[c * chains + lane];
  }
  uint component = lane % Lanes;
  float merged = simd_shuffle(chain, component);
  #pragma unroll
  for (uint p = 1; p < 4; ++p) merged += simd_shuffle(chain, p * Lanes + component);
  float total = 0.0f;
  #pragma unroll
  for (uint i = 0; i < Lanes; ++i) total += simd_shuffle(merged, i);
  return total;
}
