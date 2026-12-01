#pragma once
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core {

// Inspects a live binding without evaluating it or claiming its reservation.
std::shared_ptr<Primitive> pending_prefix_append(const array& binding, Stream stream);

} // namespace mlx::core
