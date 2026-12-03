//! MLX model capability derivation, resource observation, and admission adapter.

use oi_kit_inference_core::{ObservationKind, Observed};

fn unavailable_counter(error: safemlx::error::Exception) -> Observed<u64> {
    Observed::Unavailable {
        reason: error.to_string(),
    }
}

fn runtime_counter(
    function: fn() -> Result<usize, safemlx::error::Exception>,
    source: &'static str,
) -> Observed<u64> {
    match function() {
        Ok(value) => match u64::try_from(value) {
            Ok(value) => Observed::Available {
                value,
                kind: ObservationKind::Observational,
                source: source.into(),
            },
            Err(_) => Observed::Unavailable {
                reason: "counter does not fit u64".into(),
            },
        },
        Err(error) => unavailable_counter(error),
    }
}

fn native_memory_facts() -> oi_kit_inference_core::capability::NativeMemoryFacts {
    oi_kit_inference_core::capability::NativeMemoryFacts {
        pinned_host_bytes: Observed::unsupported(
            "MLX does not expose a pinned host memory counter",
        ),
        active_allocation_bytes: runtime_counter(
            safemlx::memory::active_memory,
            "process-global MLX active allocation counter",
        ),
        allocator_cache_bytes: runtime_counter(
            safemlx::memory::cache_memory,
            "process-global MLX allocator cache counter",
        ),
        device_allocated_bytes: Observed::unsupported(
            "MLX reports its allocator counters separately",
        ),
        physical_semantics: oi_kit_inference_core::host_memory::apple_metal_semantics(),
    }
}

pub use crate::backend::residency::available_memory;

/// Observations on the device retained by a model execution stream.
pub(super) fn placement_memory(
    queue: &safemlx::Stream,
) -> Result<
    oi_kit_inference_core::capability::ParameterMemoryFacts,
    oi_kit_inference_core::BackendFailure,
> {
    use oi_kit_inference_core::{
        capability::{ExecutionMemoryPlacement, ParameterMemoryFacts},
        BackendFailure,
    };
    let device = queue.get_device().map_err(BackendFailure::from_error)?;
    let host_execution =
        device.get_type().map_err(BackendFailure::from_error)? == safemlx::DeviceType::Cpu;
    let index = device.get_index().map_err(BackendFailure::from_error)?;
    let accelerator = if cfg!(feature = "cuda") {
        "cuda"
    } else {
        "metal"
    };
    let family = if host_execution { "cpu" } else { accelerator };
    Ok(ParameterMemoryFacts {
        placement: ExecutionMemoryPlacement {
            device: oi_kit_inference_core::DevicePlan::new("mlx", format!("{family}:{index}"))
                .map_err(BackendFailure::from_error)?,
            host_execution,
            allocator: Some("mlx:process".into()),
        },
        native: native_memory_facts(),
        available: available_memory().map_err(BackendFailure::from_error)?,
        allocator_cache_limit: match crate::allocator_cache_policy() {
            Ok(policy) => Observed::exact(
                policy.limit_bytes,
                format!(
                    "MLX allocator-cache policy {:?}: {} bytes",
                    policy.source, policy.limit_bytes
                ),
            ),
            Err(error) => Observed::unavailable(error.to_string()),
        },
    })
}
