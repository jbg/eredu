//! Shared inspection and memory forecasting through the selected backend.

use std::path::Path;

use eredu_core::{BackendFailure, ExecutionPlan};

pub use eredu_runtime::BackendInspection;

/// Inspects an artifact against the selected backend and plan without loading it.
/// A distributed plan uses the same per-rank request as target selection.
pub fn inspect_execution(
    backend: &impl BackendInspection,
    path: impl AsRef<Path>,
    plan: &ExecutionPlan,
    parallel: Option<eredu_runtime::ParallelLoadRequest>,
) -> Result<eredu_architectures::ModelInspectionOutcome, BackendFailure> {
    crate::runtime::model_loading::inspect_execution(backend, path.as_ref(), plan, parallel)
}
