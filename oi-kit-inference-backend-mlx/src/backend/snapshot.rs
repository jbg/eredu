//! Completed independent host tensor copies for portable value snapshots.

use oi_kit_inference_core::{
    execution_control::{SnapshotCostOverflow, SnapshotEstimate, SnapshotRetention, SnapshotValue},
    BackendFailure,
};
use safemlx::{Array, Stream};

use super::{
    ordinary_retirement::{self, OrdinaryRetirement},
    submission_recovery::{self, Recovery, Retention, Status},
};

// MLX retains native streams and their workers for the process lifetime.
thread_local! {
    static SNAPSHOT_STREAM: Stream =
        Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
}

struct CopyResources {
    source: Array,
    copied: Option<Array>,
    contiguous: Option<Array>,
    stream: Stream,
    _retention: SnapshotRetention,
}
struct CopyRetention(OrdinaryRetirement<CopyResources>);
impl Retention for CopyRetention {
    fn observe(&self, _: Status) {}
}

pub(crate) fn estimate_array(source: &Array) -> Result<SnapshotEstimate, BackendFailure> {
    // Source payload, compaction temporary and independent output, including
    // conservative native descriptors. This is logical snapshot accounting,
    // not a census of an aliased source's physical backing or allocator workspace.
    let bytes = (source.nbytes() as u64)
        .checked_add(4096)
        .and_then(|bytes| bytes.checked_add((source.shape().len() as u64).checked_mul(16)?))
        .and_then(|bytes| bytes.checked_mul(3))
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<CopyResources>() as u64))
        .ok_or_else(|| BackendFailure::from_error(SnapshotCostOverflow))?;
    Ok(SnapshotEstimate {
        retained_bytes: bytes,
        copy_bytes: bytes,
    })
}

pub(crate) fn copy_array(
    source: &Array,
    retention: &SnapshotRetention,
) -> Result<Array, BackendFailure> {
    submission_recovery::reap();
    ordinary_retirement::reclaim();
    let mut recovery = Recovery::begin(CopyRetention(OrdinaryRetirement::new(CopyResources {
        source: source.clone(),
        copied: None,
        contiguous: None,
        stream: SNAPSHOT_STREAM.with(Clone::clone),
        _retention: retention.clone(),
    })))
    .map_err(BackendFailure::from_error)?;
    let resources = &recovery.retention().0;
    let contiguous = resources
        .source
        .contiguous(false, &resources.stream)
        .map_err(BackendFailure::from_error)?;
    recovery.retention_mut().0.contiguous = Some(contiguous);
    let resources = &recovery.retention().0;
    let compact = resources
        .contiguous
        .as_ref()
        .expect("retained compact source");
    let evaluated = compact.evaluated().map_err(BackendFailure::from_error)?;
    // CPU compaction copies strided inputs into fresh row-major storage.
    // For row-contiguous inputs MLX may share the source allocation.
    let source = resources
        .source
        .evaluated()
        .map_err(BackendFailure::from_error)?;
    let copied = if source
        .is_row_contiguous()
        .map_err(BackendFailure::from_error)?
    {
        evaluated
            .deep_clone()
            .map_err(BackendFailure::from_error)?
            .into_array()
            .expect("deep clone owns its array")
    } else {
        compact.clone()
    };
    recovery.retention_mut().0.copied = Some(copied);
    recovery.seal();
    let status = recovery.wait();
    if status.failed || status.blocked {
        return Err(BackendFailure::from_error(
            safemlx::error::Exception::custom(
                "tensor snapshot copy failed; unresolved resources remain retained",
            ),
        ));
    }
    let copied = recovery
        .retention_mut()
        .0
        .copied
        .take()
        .expect("completed independent copy");
    recovery.finish();
    ordinary_retirement::reclaim();
    Ok(copied)
}

impl SnapshotValue for crate::MlxTensor {
    fn estimate_snapshot_value(&self) -> Result<SnapshotEstimate, BackendFailure> {
        estimate_array(self.as_array())
    }
    fn copy_snapshot_value(&self, retention: &SnapshotRetention) -> Result<Self, BackendFailure> {
        copy_array(self.as_array(), retention).map(Self::from_array)
    }
}
