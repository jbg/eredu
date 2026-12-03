/* Copyright © 2023-2024 Apple Inc. */

#include "mlx/c/error.h"

#include <exception>
#include <ios>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

extern "C" mlx_error_kind mlx_current_error_kind(void) {
  auto exception = std::current_exception();
  if (!exception) {
    return MLX_ERROR_OTHER;
  }
  try {
    std::rethrow_exception(exception);
  } catch (const std::bad_alloc&) {
    return MLX_ERROR_RESOURCE_EXHAUSTED;
  } catch (const std::length_error&) {
    return MLX_ERROR_RESOURCE_EXHAUSTED;
  } catch (const std::invalid_argument&) {
    return MLX_ERROR_INVALID_INPUT;
  } catch (const std::out_of_range&) {
    return MLX_ERROR_INVALID_INPUT;
  } catch (const std::domain_error&) {
    return MLX_ERROR_INVALID_INPUT;
  } catch (const std::ios_base::failure&) {
    return MLX_ERROR_IO;
  } catch (const std::system_error& error) {
    const auto code = error.code();
    if (code == std::errc::not_enough_memory || code == std::errc::no_space_on_device) {
      return MLX_ERROR_RESOURCE_EXHAUSTED;
    }
    if (code == std::errc::not_supported ||
        code == std::errc::operation_not_supported ||
        code == std::errc::function_not_supported) {
      return MLX_ERROR_UNSUPPORTED;
    }
    if (code == std::errc::device_or_resource_busy) {
      return MLX_ERROR_BUSY;
    }
    if (code == std::errc::invalid_argument) {
      return MLX_ERROR_INVALID_INPUT;
    }
    if (code == std::errc::io_error) {
      return MLX_ERROR_IO;
    }
  } catch (...) {
  }
  return MLX_ERROR_OTHER;
}

static void mlx_error_handler_default_(const char* msg, void* data) {
  printf("MLX error: %s\n", msg);
  exit(-1);
}

static std::shared_ptr<void> mlx_error_handler_data_ = nullptr;
static mlx_error_handler_func mlx_error_handler_ = mlx_error_handler_default_;

extern "C" void mlx_set_error_handler(
    mlx_error_handler_func handler,
    void* data,
    void (*dtor)(void*)) {
  if (dtor) {
    mlx_error_handler_data_ = std::shared_ptr<void>(data, dtor);
  } else {
    mlx_error_handler_data_ = nullptr;
  }
  if (handler) {
    mlx_error_handler_ = handler;
  } else {
    mlx_error_handler_ = mlx_error_handler_default_;
  }
}

extern "C" void
_mlx_error(const char* file, const int line, const char* fmt, ...) {
  va_list args, args_copy;
  va_start(args, fmt);

  // compute total size
  va_copy(args_copy, args);
  int size = vsnprintf(nullptr, 0, fmt, args_copy);
  va_end(args_copy);
  int size_loc = snprintf(nullptr, 0, " at %s:%d", file, line);

  std::vector<char> msg(size + size_loc + 1); // \0 at the end
  size = vsnprintf(msg.data(), size + 1, fmt, args);
  snprintf(msg.data() + size, size_loc + 1, " at %s:%d", file, line);
  va_end(args);

  mlx_error_handler_(msg.data(), mlx_error_handler_data_.get());
}
