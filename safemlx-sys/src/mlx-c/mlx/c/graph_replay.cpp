#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#ifdef MLX_C_PREPARED_METAL_REGION
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
#include "mlx/c/private/prefix_append.h"
#endif

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using namespace mlx::core;
#ifdef MLX_C_PREPARED_METAL_REGION

// Bound recording work and retained allocations independently of input size.
constexpr size_t max_operations = 256;
constexpr size_t max_slots = 512;
constexpr size_t max_constant_bytes = 4096;
constexpr size_t max_region_bytes = 8 * 1024 * 1024;
constexpr size_t metal_offset_alignment = 256;
thread_local uint64_t encoded_regions = 0;
thread_local uint64_t scratch_allocated_bytes = 0;

struct TensorSignature {
  Shape shape;
  Dtype dtype;
  size_t source_slot;
  int dynamic_axis = -1;
  int maximum = 0;

  bool matches(const array& value) const {
    if (value.dtype() != dtype || value.ndim() != shape.size()) return false;
    for (int i = 0; i < value.ndim(); ++i) {
      auto dim = value.shape(i);
      if (i == dynamic_axis ? (dim < 1 || dim > maximum) : dim != shape[i]) return false;
    }
    return true;
  }
};

struct Operation {
  std::shared_ptr<Primitive> primitive;
  std::vector<size_t> inputs;
  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  std::vector<size_t> outputs;
  // A certified kernel writes each declared output in full.
  fast::CustomKernel* kernel = nullptr;
};

struct ScratchArena {
  explicit ScratchArena(size_t slots) : views(slots) {}
  std::vector<std::optional<array>> views;
};

struct Program {
  explicit Program(Stream stream) : stream(stream) {}
  Stream stream;
  std::vector<TensorSignature> inputs;
  std::vector<std::pair<size_t, array>> constants;
  std::vector<Operation> operations;
  std::vector<size_t> outputs;
  std::vector<Shape> output_shapes;
  std::vector<Dtype> output_dtypes;
  size_t slots = 0;
  std::vector<std::optional<size_t>> scratch_offsets;
  size_t scratch_bytes = 0;
  std::mutex scratch_mutex;
  std::shared_ptr<const ScratchArena> scratch;

  bool plan_storage() {
    // Ordinary primitives may publish views or donate input memory. Trace
    // through all such dependencies of public outputs conservatively.
    std::vector<bool> escapes(slots, false);
    for (auto slot : outputs) {
      escapes[slot] = true;
    }
    size_t bytes = 0;
    scratch_offsets.resize(slots);
    for (auto op = operations.rbegin(); op != operations.rend(); ++op) {
      for (size_t i = 0; i < op->outputs.size(); ++i) {
        auto slot = op->outputs[i];
        if (escapes[slot] && !op->kernel) {
          for (auto input : op->inputs) escapes[input] = true;
        }
        size_t elements = 1;
        for (auto dimension : op->shapes[i]) {
          if (dimension <= 0 || size_t(dimension) > max_region_bytes / elements) {
            return false;
          }
          elements *= size_t(dimension);
        }
        size_t length = elements * size_of(op->dtypes[i]);
        if (length > max_region_bytes - bytes) return false;
        bytes += length;
        if (op->kernel && !escapes[slot]) {
          scratch_offsets[slot] = scratch_bytes;
          scratch_bytes += (length + metal_offset_alignment - 1) /
              metal_offset_alignment * metal_offset_alignment;
        }
      }
    }
    return scratch_bytes <= max_region_bytes;
  }

  std::shared_ptr<const ScratchArena> acquire_scratch() {
    if (scratch_bytes == 0) return {};
    auto lock = std::lock_guard(scratch_mutex);
    if (scratch) return scratch;

    auto arena = std::make_shared<ScratchArena>(slots);
    auto backing = array(allocator::malloc(scratch_bytes),
        Shape{static_cast<int>(scratch_bytes)}, uint8);
    for (const auto& op : operations) {
      for (size_t i = 0; i < op.outputs.size(); ++i) {
        auto slot = op.outputs[i];
        if (auto offset = scratch_offsets[slot]) {
          auto& view = arena->views[slot].emplace(op.shapes[i], op.dtypes[i],
              nullptr, std::vector<array>{});
          const bool column_contiguous = view.size() <= 1 || view.size() ==
              size_t(*std::max_element(view.shape().begin(), view.shape().end()));
          view.copy_shared_buffer(backing, view.strides(), {true, true, column_contiguous},
              view.size(), *offset / view.itemsize());
        }
      }
    }
    scratch_allocated_bytes += scratch_bytes;
    scratch = std::move(arena);
    return scratch;
  }
};

class PreparedMetalRegion final : public Primitive, public gpu::EncodingContinuation {
 public:
  PreparedMetalRegion(std::shared_ptr<Program> program, std::shared_ptr<Primitive> append)
      : Primitive(program->stream), program_(std::move(program)), append_(std::move(append)) {}

  const Primitive* encoding_start() const noexcept override { return append_.get(); }

  const char* name() const override { return "PreparedMetalRegion"; }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PreparedMetalRegion requires Metal execution");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    if (detail::InTracing::in_tracing()) {
      throw std::invalid_argument("PreparedMetalRegion cannot execute a transform");
    }
    auto scratch = program_->acquire_scratch();
    auto values = std::make_shared<std::vector<std::optional<array>>>(program_->slots);
    for (size_t i = 0; i < inputs.size(); ++i) (*values)[i] = inputs[i];
    for (const auto& [slot, value] : program_->constants) (*values)[slot] = value;

    auto& encoder = metal::get_command_encoder(stream());
    // Install retention before any encoding. Keep scratch in the encoder's
    // ordinary hazard tracking across invocations and command buffers.
    encoder.add_completed_handler(
        [values, scratch, program = program_](MTL::CommandBuffer*) {});

    std::vector<array> arguments, results;
    for (const auto& op : program_->operations) {
      arguments.clear();
      results.clear();
      for (auto slot : op.inputs) arguments.push_back(*(*values)[slot]);
      for (size_t i = 0; i < op.outputs.size(); ++i) {
        auto slot = op.outputs[i];
        if (program_->scratch_offsets[slot]) {
          (*values)[slot] = scratch->views[slot];
        } else {
          // MLX built-ins can obtain their stream from the output primitive.
          // The program already owns dependencies, so no graph edges are needed.
          auto& value = (*values)[slot].emplace(op.shapes[i], op.dtypes[i],
              op.primitive, std::vector<array>{});
          if (op.kernel) value.set_data(allocator::malloc(value.nbytes()));
        }
        results.push_back(*(*values)[slot]);
      }
      if (op.kernel) {
        op.kernel->encode_gpu(arguments, results);
      } else {
        op.primitive->eval_gpu(arguments, results);
      }
      for (size_t i = 0; i < op.outputs.size(); ++i) {
        (*values)[op.outputs[i]] = results[i];
      }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      outputs[i].copy_shared_buffer(*(*values)[program_->outputs[i]]);
    }
    ++encoded_regions;
  }

 private:
  std::shared_ptr<Program> program_;
  std::shared_ptr<Primitive> append_;
};

bool supported(
    const array& value,
    const char* const* kernel_names,
    size_t num_kernel_names) {
  const auto& primitive = value.primitive();
  const auto name = std::string_view(primitive.name());
  if (name == "CustomKernel") {
    auto* kernel = dynamic_cast<const fast::CustomKernel*>(&primitive);
    if (!kernel) {
      return false;
    }
    const auto state = kernel->state();
    if (std::get<6>(state).has_value() || !std::get<7>(state).empty() ||
        std::get<8>(state) || std::get<9>(state) != 0) {
      return false;
    }
    auto kernel_name = std::string_view(std::get<0>(state));
    constexpr std::string_view prefix = "custom_kernel_";
    if (!kernel_name.starts_with(prefix)) {
      return false;
    }
    kernel_name.remove_prefix(prefix.size());
    if (auto specialization = kernel_name.find("__");
        specialization != std::string_view::npos) {
      kernel_name = kernel_name.substr(0, specialization);
    } else {
      // Untemplated Metal kernels have only the generated operand ABI suffix.
      // Remove the complete signature before matching the allowlisted base.
      std::string signature;
      for (const auto& input : value.inputs()) {
        signature += "_" + get_type_string(input.dtype());
        if (input.ndim() == 0) signature += "s";
        else if (input.size() < 8) signature += "c";
      }
      for (const auto& output : value.outputs()) {
        signature += "_" + get_type_string(output.dtype());
      }
      if (!kernel_name.ends_with(signature)) return false;
      kernel_name.remove_suffix(signature.size());
    }
    for (size_t i = 0; i < num_kernel_names; ++i) {
      if (kernel_name == kernel_names[i]) {
        return true;
      }
    }
    return false;
  }
  return name == "Add" || name == "ArgPartition" || name == "ArgSort" ||
      name == "AsType" || name == "Broadcast" || name == "BroadcastAxes" ||
      name == "Concatenate" || name == "Contiguous" || name == "Copy" ||
      name == "Divide" || name == "Equal" || name == "Exp" || name == "Full" ||
      name == "ExpandDims" ||
      name == "Gather" || name == "GatherAxis" || name == "Greater" ||
      name == "Maximum" || name == "Minimum" ||
      name == "Min" || name == "Multiply" || name == "Negative" ||
      name == "Or" || name == "Reshape" || name == "Sigmoid" ||
      name == "Slice" || name == "Split" || name == "Sqrt" || name == "Square" ||
      name == "Squeeze" ||
      name == "Subtract" || name == "Sum" ||
      name == "Transpose" || name == "Sort";
}

struct Recorder {
  Program& tape;
  const char* const* kernel_names;
  size_t num_kernel_names;
  std::unordered_map<uintptr_t, size_t> known;
  size_t constant_bytes = 0;

  std::optional<size_t> record(const array& value, size_t depth = 0) {
    if (auto found = known.find(value.id()); found != known.end()) {
      return found->second;
    }
    if (depth >= max_operations || tape.slots >= max_slots || value.is_tracer()) {
      return std::nullopt;
    }
    if (!value.has_primitive()) {
      // In particular, a tiny view into a large backing buffer is ineligible.
      if (!value.is_available() || !value.data_shared_ptr()) {
        return std::nullopt;
      }
      const auto bytes = value.buffer().ptr() ? value.buffer_size() : 0;
      if (bytes > max_constant_bytes - constant_bytes) {
        return std::nullopt;
      }
      const auto slot = tape.slots++;
      constant_bytes += bytes;
      tape.constants.emplace_back(slot, value);
      known.emplace(value.id(), slot);
      return slot;
    }
    auto& primitive = value.primitive();
    if (primitive.stream() != tape.stream ||
        !supported(value, kernel_names, num_kernel_names)) {
      return std::nullopt;
    }
    Operation op;
    op.primitive = value.primitive_ptr();
    op.kernel = dynamic_cast<fast::CustomKernel*>(&primitive);
    op.inputs.reserve(value.inputs().size());
    for (const auto& input : value.inputs()) {
      auto slot = record(input, depth + 1);
      if (!slot) {
        return std::nullopt;
      }
      if (*slot < tape.inputs.size() && tape.inputs[*slot].dynamic_axis >= 0 && !op.kernel) {
        return std::nullopt;
      }
      op.inputs.push_back(*slot);
    }
    const auto outputs = value.outputs();
    if (tape.operations.size() >= max_operations ||
        outputs.size() > max_slots - tape.slots) {
      return std::nullopt;
    }
    for (const auto& output : outputs) {
      const auto slot = tape.slots++;
      known.emplace(output.id(), slot);
      op.shapes.push_back(output.shape());
      op.dtypes.push_back(output.dtype());
      op.outputs.push_back(slot);
    }
    tape.operations.push_back(std::move(op));
    return known.at(value.id());
  }
};
#endif
} // namespace

extern "C" int mlx_record_fixed_shape_graph(
    void** result,
    mlx_vector_array inputs,
    mlx_vector_array outputs,
    mlx_stream stream,
    const char* const* kernel_names,
    size_t num_kernel_names,
    const int* dynamic_axes,
    const int* max_extents) {
  try {
    *result = nullptr;
#ifdef MLX_C_PREPARED_METAL_REGION
    if (mlx_stream_get_(stream).device.type != Device::gpu ||
        detail::InTracing::in_tracing()) {
      return 0;
    }
    const auto& bindings = mlx_vector_array_get_(inputs);
    const auto& results = mlx_vector_array_get_(outputs);
    if (bindings.size() > max_slots || results.empty() ||
        results.size() > max_slots) {
      return 0;
    }

    auto tape = std::make_shared<Program>(mlx_stream_get_(stream));
    Recorder recorder{*tape, kernel_names, num_kernel_names, {}};
    for (const auto& value : bindings) {
      if (value.is_tracer()) return 0;
      auto slot = tape->slots++;
      int axis = dynamic_axes ? dynamic_axes[slot] : -1;
      int maximum = max_extents ? max_extents[slot] : 0;
      if (axis >= 0) {
        // MLX emits a device buffer argument at eight elements or more. Keep
        // the same argument ABI even at the smallest admitted extent.
        if (axis >= value.ndim() || value.shape(axis) < 1 ||
            maximum < value.shape(axis) || value.size() / value.shape(axis) < 8) {
          return 0;
        }
      }
      auto source = recorder.known.try_emplace(value.id(), slot).first->second;
      if (source != slot && (tape->inputs[source].dynamic_axis != axis ||
          tape->inputs[source].maximum != maximum)) return 0;
      tape->inputs.push_back({value.shape(), value.dtype(), source, axis, maximum});
    }
    for (const auto& value : results) {
      auto slot = recorder.record(value);
      if (!slot || (*slot < tape->inputs.size() && tape->inputs[*slot].dynamic_axis >= 0)) {
        return 0;
      }
      tape->outputs.push_back(*slot);
      tape->output_shapes.push_back(value.shape());
      tape->output_dtypes.push_back(value.dtype());
    }
    if (!tape->operations.empty() && tape->plan_storage()) {
      *result = new std::shared_ptr<Program>(std::move(tape));
    }
#endif
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}

extern "C" int mlx_apply_fixed_shape_graph(
    mlx_vector_array* output,
    bool* matched,
    const void* tape_ptr,
    mlx_vector_array inputs,
    mlx_stream stream) {
  try {
    *matched = false;
#ifdef MLX_C_PREPARED_METAL_REGION
    const auto& program = *static_cast<const std::shared_ptr<Program>*>(tape_ptr);
    const auto& bindings = mlx_vector_array_get_(inputs);
    if (bindings.size() != program->inputs.size() ||
        mlx_stream_get_(stream) != program->stream ||
        detail::InTracing::in_tracing()) {
      return 0;
    }
    for (size_t i = 0; i < bindings.size(); ++i) {
      const auto& input = program->inputs[i];
      if (bindings[i].is_tracer() || !input.matches(bindings[i]) ||
          (input.source_slot != i &&
           bindings[i].id() != bindings[input.source_slot].id())) {
        return 0;
      }
    }
    std::shared_ptr<Primitive> append;
    size_t history_count = 0;
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (program->inputs[i].dynamic_axis < 0) continue;
      auto producer = pending_prefix_append(bindings[i], program->stream);
      if (!producer || (append && producer != append)) {
        append.reset();
        break;
      }
      append = std::move(producer);
      ++history_count;
    }
    if (history_count < 2) append.reset();
    mlx_vector_array_set_(*output, array::make_arrays(
        program->output_shapes, program->output_dtypes,
        std::make_shared<PreparedMetalRegion>(program, std::move(append)), bindings));
    *matched = true;
#endif
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}

extern "C" size_t mlx_fixed_shape_graph_operations(const void* tape) {
#ifdef MLX_C_PREPARED_METAL_REGION
  return (*static_cast<const std::shared_ptr<Program>*>(tape))->operations.size();
#else
  return 0;
#endif
}

extern "C" void mlx_free_fixed_shape_graph(void* tape) {
#ifdef MLX_C_PREPARED_METAL_REGION
  delete static_cast<std::shared_ptr<Program>*>(tape);
#endif
}

extern "C" bool mlx_prepared_metal_regions_available() {
#ifdef MLX_C_PREPARED_METAL_REGION
  return true;
#else
  return false;
#endif
}

extern "C" void mlx_prepared_metal_region_activity(
    uint64_t* encoded, uint64_t* scratch_bytes, uint64_t* join_deferrals) {
#ifdef MLX_C_PREPARED_METAL_REGION
  *encoded = encoded_regions;
  *scratch_bytes = scratch_allocated_bytes;
  *join_deferrals = mlx::core::gpu::encoding_commit_deferrals();
#else
  *encoded = 0;
  *scratch_bytes = 0;
  *join_deferrals = 0;
#endif
}
