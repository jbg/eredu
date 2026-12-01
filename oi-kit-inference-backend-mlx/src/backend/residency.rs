//! MLX observations for backend-neutral residency telemetry.

use oi_kit_inference_core::residency::AllocatorMemoryMetrics;
use oi_kit_inference_core::{AvailableMemory, CapabilityError};
#[cfg(any(target_os = "ios", target_os = "tvos", target_os = "visionos"))]
use oi_kit_inference_core::{ObservationKind, Observed};
use safemlx::error::Exception;

/// Samples the MLX allocator without exposing MLX through the core contract.
pub fn sample_allocator_memory() -> Result<AllocatorMemoryMetrics, Exception> {
    let active = safemlx::memory::active_memory()?;
    let cached = safemlx::memory::cache_memory()?;
    let peak = safemlx::memory::peak_memory()?;
    Ok(AllocatorMemoryMetrics::new(
        u64::try_from(active).unwrap_or(u64::MAX),
        u64::try_from(cached).unwrap_or(u64::MAX),
        u64::try_from(peak).unwrap_or(u64::MAX),
    ))
}

/// Queries system memory that can be used as an admission signal.
///
/// Apple Silicon reports one unified physical capacity; logical host/device
/// residency tiers must not be added as independent physical capacities.
pub fn available_memory() -> Result<AvailableMemory, CapabilityError> {
    let memory = oi_kit_inference_core::host_memory::observe(
        oi_kit_inference_core::host_memory::apple_metal_semantics(),
    );
    #[cfg(any(target_os = "ios", target_os = "tvos", target_os = "visionos"))]
    let memory = AvailableMemory {
        available_memory_bytes: Observed::Available {
            value: safemlx::system::app_memory_headroom(),
            kind: ObservationKind::Estimated,
            source: "point-in-time app allocation headroom from os_proc_available_memory".into(),
        },
        ..memory
    };
    Ok(memory)
}

/// Additional allocations must fit both unified physical headroom and the MLX limit.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) fn unified_allocation_headroom() -> Option<u64> {
    let memory = available_memory().ok()?;
    let available = *memory.available_memory_bytes.value()?;
    let allocator = safemlx::memory::memory_limit()
        .ok()?
        .saturating_sub(safemlx::memory::active_memory().ok()?);
    Some(available.min(allocator as u64))
}
