#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/c/private/prepared_array_output.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
using namespace mlx::core;

// Runs disjoint output ranges with a bounded fan-out. Dispatch joins before
// the MLX command encoder can signal the result of the operation.
template<typename Apply>
void apply_host_ranges(size_t count, size_t minimum_range, const Apply& apply) {
#ifdef __APPLE__
  const size_t workers = std::min(size_t{4}, count / minimum_range);
  if (workers > 1) {
    const size_t length = count / workers;
    auto work = [&](size_t i) {
      apply(i * length, i + 1 == workers ? count : (i + 1) * length);
    };
    dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &work, [](void* context, size_t i) {
      (*static_cast<decltype(work)*>(context))(i);
    });
    return;
  }
#else
  (void)minimum_range;
#endif
  apply(0, count);
}

int64_t logical_offset(size_t position, const array& operand) {
  int64_t offset = 0;
  for (size_t dimension = operand.ndim(); dimension > 0;) {
    --dimension;
    const auto length = size_t(operand.shape(dimension));
    offset += int64_t(position % length) * operand.strides()[dimension];
    position /= length;
  }
  return offset;
}

class ExactSoftcappedSiluF32 final : public UnaryPrimitive {
 public:
  ExactSoftcappedSiluF32(Stream stream, float gate_cap, float up_cap)
      : UnaryPrimitive(stream), gate_cap_(gate_cap), up_cap_(up_cap) {}

  const char* name() const override { return "ExactSoftcappedSiluF32"; }

  void eval_cpu(const std::vector<array>& inputs, array& out) override {
    const auto& gate = inputs[0];
    const auto& up = inputs[1];
    out.set_data(allocator::malloc(out.nbytes()));
    auto& encoder = cpu::get_command_encoder(stream());
    encoder.set_input_array(gate);
    encoder.set_input_array(up);
    encoder.set_output_array(out);
    encoder.dispatch([gate = array::unsafe_weak_copy(gate),
                      up = array::unsafe_weak_copy(up),
                      result = array::unsafe_weak_copy(out),
                      gate_cap = gate_cap_,
                      up_cap = up_cap_]() mutable {
      const float gate_inverse = 1.0f / gate_cap;
      const float up_inverse = 1.0f / up_cap;
      const auto* gate_data = gate.data<float>();
      const auto* up_data = up.data<float>();
      auto* target = result.data<float>();
      auto apply = [&](float raw, float up_value) {
        const float capped_gate = std::tanh(raw * gate_inverse) * gate_cap;
        const float capped_up = std::tanh(up_value * up_inverse) * up_cap;
        const float sigmoid = 1.0f / (1.0f + std::exp(-raw));
        return (capped_gate * sigmoid) * capped_up;
      };
      apply_host_ranges(result.size(), 16384, [&](size_t start, size_t end) {
        if (gate.flags().row_contiguous && up.flags().row_contiguous) {
          for (size_t i = start; i < end; ++i) {
            target[i] = apply(gate_data[i], up_data[i]);
          }
        } else if (gate.ndim() == 2 && gate.strides()[1] == 1 && up.strides()[1] == 1) {
          // Gate and up are often two column slices of one packed projection.
          const size_t width = gate.shape(1);
          while (start < end) {
            const auto row = start / width;
            const auto column = start % width;
            const auto count = std::min(end - start, width - column);
            const auto* gate_row = gate_data + int64_t(row) * gate.strides()[0] + column;
            const auto* up_row = up_data + int64_t(row) * up.strides()[0] + column;
            for (size_t i = 0; i < count; ++i) {
              target[start + i] = apply(gate_row[i], up_row[i]);
            }
            start += count;
          }
        } else {
          for (size_t i = start; i < end; ++i) {
            target[i] = apply(gate_data[logical_offset(i, gate)], up_data[logical_offset(i, up)]);
          }
        }
      });
    });
  }

  void eval_gpu(const std::vector<array>&, array&) override {
    throw std::invalid_argument("ExactSoftcappedSiluF32 requires a CPU stream");
  }

 private:
  float gate_cap_, up_cap_;
};

// The blocked exp and dot use explicit fused operations. The products in
// the incomplete vector group round separately before addition.
float blocked_exp(float x) {
  const auto bits = [](uint32_t value) { return std::bit_cast<float>(value); };
  constexpr float shift = 12582912.0f;
  const float biased = std::fma(x, 0x1.715476p+0f, shift);
  const float n = biased - shift;
  if (!std::isfinite(x) || std::abs(n) > 126.0f) {
    return std::exp(x);
  }
  const float b = std::fma(-n, bits(0x35bfbe8e), std::fma(-n, bits(0x3f317200), x));
  const float scale = bits((std::bit_cast<uint32_t>(biased) << 23) + 0x3f800000u);
  const float b2 = b * b;
  const float low = std::fma(b, bits(0x3e2aaf33), bits(0x3efffedb));
  const float high = std::fma(b, bits(0x3c072010), bits(0x3d2b9f17));
  const float adjustment = std::fma(std::fma(high, b2, low), b2, bits(0x3f7ffff6) * b);
  return std::fma(scale, adjustment, scale);
}

float row_dot(const float* a, const float* b, size_t size, bool four) {
  float lanes[16]{};
  const size_t lane_count = four ? 4 : 16;
  const size_t aligned = size / lane_count * lane_count;
  const size_t rounded = size / 4 * 4;
  for (size_t i = 0; i < aligned; i += lane_count) {
    for (size_t j = 0; j < lane_count; ++j) {
      lanes[j] = std::fma(a[i + j], b[i + j], lanes[j]);
    }
  }
  if (!four) {
    for (size_t j = 0; j < 8; ++j) {
      lanes[j] += lanes[j + 8];
    }
    for (size_t j = 0; j < 4; ++j) {
      lanes[j] += lanes[j + 4];
    }
  }
  float sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
  for (size_t i = aligned; i < rounded; ++i) {
    volatile float product = a[i] * b[i];
    sum += product;
  }
  for (size_t i = rounded; i < size; ++i) {
    sum = std::fma(a[i], b[i], sum);
  }
  return sum;
}

void mix_columns(const float* bank, const std::vector<float>& scores,
                 size_t width, bool four, float* target) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const size_t lanes = four ? 4 : 16;
  const size_t aligned = scores.size() / lanes * lanes;
  const size_t rounded = scores.size() / 4 * 4;
  constexpr size_t feature_tile = 32;
  for (size_t first = 0; first < width; first += feature_tile) {
    const size_t count = std::min(feature_tile, width - first);
    if (aligned == 0) {
      std::fill_n(target + first, count, 0.0f);
    } else {
      float partial[16][feature_tile]{};
      for (size_t row = 0; row < aligned; ++row) {
        const auto* input = bank + row * width + first;
        auto& acc = partial[row % lanes];
        for (size_t i = 0; i < count; ++i) {
          acc[i] = std::fma(input[i], scores[row], acc[i]);
        }
      }
      for (size_t i = 0; i < count; ++i) {
        if (!four) {
          for (size_t lane = 0; lane < 4; ++lane) {
            partial[lane][i] = (partial[lane][i] + partial[lane + 8][i]) +
                               (partial[lane + 4][i] + partial[lane + 12][i]);
          }
        }
        target[first + i] = (partial[0][i] + partial[1][i]) +
                            (partial[2][i] + partial[3][i]);
      }
    }
    for (size_t row = aligned; row < rounded; ++row) {
      const auto* input = bank + row * width + first;
      for (size_t i = 0; i < count; ++i) {
#if defined(__clang__)
        const float product = input[i] * scores[row];
#else
        volatile float product = input[i] * scores[row];
#endif
        target[first + i] += product;
      }
    }
    for (size_t row = rounded; row < scores.size(); ++row) {
      const auto* input = bank + row * width + first;
      for (size_t i = 0; i < count; ++i) {
        target[first + i] = std::fma(input[i], scores[row], target[first + i]);
      }
    }
  }
}

void normalize_scores(std::vector<float>& scores, float peak) {
  double mass = 0.0;
  const size_t grouped = scores.size() / 4 * 4;
  for (size_t i = 0; i < grouped; i += 4) {
    for (size_t j = 0; j < 4; ++j) {
      scores[i + j] = blocked_exp(scores[i + j] - peak);
    }
    mass += static_cast<double>((scores[i] + scores[i + 1]) +
                               (scores[i + 2] + scores[i + 3]));
  }
  for (size_t i = grouped; i < scores.size(); ++i) {
    scores[i] = std::exp(scores[i] - peak);
    mass += static_cast<double>(scores[i]);
  }
  const float inverse = static_cast<float>(1.0 / mass);
  for (auto& score : scores) {
    score *= inverse;
  }
}

class ExactRowMixF32 final : public UnaryPrimitive {
 public:
  ExactRowMixF32(Stream stream, float scale)
      : UnaryPrimitive(stream), scale_(scale) {}

  const char* name() const override { return "ExactRowMixF32"; }

  void eval_cpu(const std::vector<array>& inputs, array& out) override {
    const auto& values = inputs[0];
    const auto& queries = inputs[1];
    out.set_data(allocator::malloc(out.nbytes()));
    auto& encoder = cpu::get_command_encoder(stream());
    encoder.set_input_array(values);
    encoder.set_input_array(queries);
    encoder.set_output_array(out);
    encoder.dispatch([values = array::unsafe_weak_copy(values),
                      queries = array::unsafe_weak_copy(queries),
                      output = array::unsafe_weak_copy(out),
                      scale = scale_]() mutable {
      const size_t entries = values.shape(2);
      const size_t width = values.shape(3);
      const size_t query_count = output.shape(2);
      const size_t bank_size = entries * width;
      // Both products see the same divisibility requirements in this geometry.
      const bool four = query_count >= 4 && entries % 4 == 0 && width % 4 == 0;
      const auto* banks = values.data<float>();
      const auto* weights = queries.data<float>();
      auto* result = output.data<float>();
      const size_t minimum_range = std::max(size_t{8}, 65536 / bank_size / query_count);
      apply_host_ranges(values.size() / bank_size, minimum_range, [&](size_t start, size_t end) {
        std::vector<float> scores(entries);
        auto* target = result + start * query_count * width;
        for (size_t position = start; position < end; ++position) {
          const auto* bank = banks + position * bank_size;
          for (size_t query = 0; query < query_count; ++query) {
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t entry = 0; entry < entries; ++entry) {
              scores[entry] = row_dot(bank + entry * width, weights + query * width, width, four) * scale;
              peak = std::fmax(peak, scores[entry]);
            }
            normalize_scores(scores, peak);
            mix_columns(bank, scores, width, four, target);
            target += width;
          }
        }
      });
    });
  }

  void eval_gpu(const std::vector<array>&, array&) override {
    throw std::invalid_argument("ExactRowMixF32 requires a CPU stream");
  }

 private:
  float scale_;
};
} // namespace

extern "C" int mlx_exact_row_mix_f32(
    mlx_array* result, mlx_array values, mlx_array queries, int query_count,
    float scale, mlx_stream host, mlx_stream output) {
  try {
    const auto& bank = mlx_array_get_(values);
    const auto& weights = mlx_array_get_(queries);
    const auto& host_stream = mlx_stream_get_(host);
    const auto& output_stream = mlx_stream_get_(output);
    if (bank.ndim() != 4 || bank.size() == 0 || bank.dtype() != float32 ||
        weights.dtype() != float32 || query_count <= 0 || !std::isfinite(scale) ||
        host_stream.device.type != Device::cpu) {
      throw std::invalid_argument("invalid ExactRowMixF32 input, stream, or scale");
    }
    const auto width = bank.shape(3);
    if (weights.shape() != Shape{query_count, width} &&
        !(query_count == 1 && weights.shape() == Shape{width})) {
      throw std::invalid_argument("invalid ExactRowMixF32 query shape");
    }
    mlx_array_output_preparation_ publication(*result);
    array mixed({bank.shape(0), bank.shape(1), query_count, width}, float32,
        std::make_shared<ExactRowMixF32>(host_stream, scale),
        {contiguous(bank, false, output_stream), contiguous(weights, false, output_stream)});
    publication.publish(host_stream == output_stream ? mixed : copy(mixed, output_stream));
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}

extern "C" int mlx_exact_softcapped_silu_f32(
    mlx_array* result, mlx_array gate, mlx_array up, float gate_cap,
    float up_cap, mlx_stream host) {
  try {
    const auto& x = mlx_array_get_(gate);
    const auto& y = mlx_array_get_(up);
    const auto& host_stream = mlx_stream_get_(host);
    if (x.dtype() != float32 || y.dtype() != float32 || x.shape() != y.shape() ||
        x.size() == 0 || !std::isfinite(gate_cap) || !std::isfinite(up_cap) ||
        gate_cap <= 0.0f || up_cap <= 0.0f || host_stream.device.type != Device::cpu) {
      throw std::invalid_argument("invalid ExactSoftcappedSiluF32 inputs, stream, or caps");
    }
    mlx_array_output_preparation_ publication(*result);
    publication.publish(array(x.shape(), float32,
        std::make_shared<ExactSoftcappedSiluF32>(host_stream, gate_cap, up_cap), {x, y}));
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}
