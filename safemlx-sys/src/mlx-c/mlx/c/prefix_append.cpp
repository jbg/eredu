// Append-only private backing. The safe wrapper grants each suffix once and
// never exposes the capacity array; callers can observe only immutable prefixes.
#include "mlx/c/private/mlx.h"
#include "mlx/c/private/prefix_append.h"
#include "mlx/c/error.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include <atomic>
#ifdef MLX_C_PREFIX_APPEND_GPU
#include "mlx/backend/gpu/copy.h"
#endif

namespace {
using namespace mlx::core;

struct Suffix {
  int axis;
  int start;
};

class PrefixAppend final : public Primitive {
 public:
  PrefixAppend(Stream stream, std::vector<Suffix> suffixes)
      : Primitive(stream), suffixes_(std::move(suffixes)) {}
  const char* name() const override { return "PrefixAppend"; }

  void eval_cpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    write(inputs, outputs, [&](const array& update, array& out, int64_t offset) {
      copy_cpu_inplace(update, out, update.shape(), update.strides(), out.strides(),
          0, offset, CopyType::GeneralGeneral, stream());
    });
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
#ifdef MLX_C_PREFIX_APPEND_GPU
    write(inputs, outputs, [&](const array& update, array& out, int64_t offset) {
      copy_gpu_inplace(update, out, update.shape(), update.strides(), out.strides(),
          0, offset, CopyType::GeneralGeneral, stream());
    });
#else
    throw std::runtime_error("Prefix append GPU execution unavailable");
#endif
  }

 private:
  template <typename Copy>
  void write(const std::vector<array>& inputs, std::vector<array>& outputs,
      const Copy& copy) {
    if (detail::InTracing::in_tracing() || used_.exchange(true)) {
      throw std::invalid_argument("Prefix append is a one-use state operation");
    }
    for (size_t i = 0; i < suffixes_.size(); ++i) {
      const auto& update = inputs[2 * i + 1];
      const auto& [axis, start] = suffixes_[i];
      auto& out = outputs[i];
      out.copy_shared_buffer(inputs[2 * i]);
      copy(update, out, start * int64_t(out.strides()[axis]));
    }
  }

  std::vector<Suffix> suffixes_;
  std::atomic<bool> used_{false};
};
}

std::shared_ptr<mlx::core::Primitive> mlx::core::pending_prefix_append(
    const array& binding, Stream stream) {
  const auto pending_on_stream = [&](const array& value) {
    return value.status() == array::Status::unscheduled && value.has_primitive() &&
        value.primitive().stream() == stream;
  };
  if (!pending_on_stream(binding)) return {};
  const auto* producer = &binding;
  if (dynamic_cast<const Slice*>(&binding.primitive()) && binding.inputs().size() == 1) {
    producer = &binding.inputs().front();
  }
  if (!pending_on_stream(*producer) ||
      !dynamic_cast<const PrefixAppend*>(&producer->primitive())) return {};
  return producer->primitive_ptr();
}

extern "C" int _mlx_prefix_append_group(mlx_vector_array* result,
    mlx_vector_array bindings, const int* axes, const int* starts,
    size_t count, mlx_stream stream) {
  try {
    if (detail::InTracing::in_tracing()) {
      throw std::invalid_argument("Prefix append is unavailable in graph transforms");
    }
    const auto& inputs = mlx_vector_array_get_(bindings);
    if (count == 0 || inputs.size() % 2 != 0 || count != inputs.size() / 2) {
      throw std::invalid_argument("Invalid prefix append binding count");
    }
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    std::vector<Suffix> suffixes;
    shapes.reserve(count);
    dtypes.reserve(count);
    suffixes.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto& old = inputs[2 * i];
      const auto& next = inputs[2 * i + 1];
      int axis = axes[i], start = starts[i];
      if (axis < 0 || axis >= old.ndim() || start < 0 || old.dtype() != next.dtype()
          || old.ndim() != next.ndim() || next.shape(axis) > old.shape(axis) - start) {
        throw std::invalid_argument("Invalid prefix append geometry");
      }
      for (int j = 0; j < old.ndim(); ++j) {
        if (j != axis && old.shape(j) != next.shape(j)) {
          throw std::invalid_argument("Prefix append non-axis dimensions differ");
        }
      }
      shapes.push_back(old.shape());
      dtypes.push_back(old.dtype());
      suffixes.push_back({axis, start});
    }
    mlx_vector_array_set_(*result, array::make_arrays(std::move(shapes), dtypes,
        std::make_shared<PrefixAppend>(mlx_stream_get_(stream), std::move(suffixes)),
        inputs));
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}
