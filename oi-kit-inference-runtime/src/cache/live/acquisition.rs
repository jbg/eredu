//! Ordered block acquisition, promotion, prefetch, and leases.

use std::borrow::Borrow;

use super::*;
use crate::cache::scheduling::CachePagePrefetch;
use oi_kit_inference_core::cache::mechanisms::{CachePrefetchFailure, CachePrefetchMechanisms};

/// Fixed current-plus-next cache-block promotion window.
pub struct CacheBlockPrefetch<M: LiveCacheBackend, I: Iterator = std::vec::IntoIter<CacheBlockId>> {
    pub(super) manager: CacheResidencyManager<M>,
    window: CachePagePrefetch<CacheBlockLease<M>, I>,
    pub(super) transfer_stream: Queue<M>,
    pub(super) execution_stream: Queue<M>,
}

impl<M: LiveCacheBackend, I: Iterator> CacheBlockPrefetch<M, I>
where
    I::Item: Borrow<CacheBlockId>,
{
    pub(super) fn new(
        manager: CacheResidencyManager<M>,
        ids: I,
        execution_stream: &Queue<M>,
    ) -> Result<Self, CacheResidencyError> {
        let device = M::device(execution_stream)?;
        let transfer_stream = M::transfer_queue(device, CacheTransferLane::Promotion)?;
        Ok(Self {
            window: CachePagePrefetch::new(ids, manager.options().device_budget_bytes()),
            manager,
            transfer_stream,
            execution_stream: execution_stream.clone(),
        })
    }

    /// Returns the next ordered block. At most the current and following block
    /// hold leases; a one-block device budget falls back to demand promotion.
    pub fn next_block(&mut self) -> Result<Option<CacheBlockLease<M>>, CacheResidencyError> {
        let lease = self.window.next(&self.manager, &self.transfer_stream)?;
        if let Some(lease) = &lease {
            lease.wait_on(&self.execution_stream)?;
        }
        Ok(lease)
    }
}

impl<M: LiveCacheBackend> CachePrefetchMechanisms for CacheResidencyManager<M> {
    type Lease = CacheBlockLease<M>;
    type Error = CacheResidencyError;
    type Context = Queue<M>;

    fn page_bytes(&self, id: &CacheBlockId) -> Result<u64, Self::Error> {
        self.lock()?
            .blocks
            .get(id)
            .map(|record| record.bytes)
            .ok_or_else(|| CacheLifecycleError::MissingBlock(id.clone()).into())
    }

    fn leased_bytes(lease: &CacheBlockLease<M>) -> u64 {
        lease.bytes()
    }

    fn prepare_page(
        &self,
        id: &CacheBlockId,
        context: &Queue<M>,
    ) -> Result<CacheBlockLease<M>, CachePrefetchFailure<CacheResidencyError>> {
        self.prepare_block_transfer(id, context)
            .map_err(|error| match error {
                CacheResidencyError::BudgetExceeded {
                    tier: CacheTier::Device,
                    ..
                } => CachePrefetchFailure::DevicePressure(error),
                error => CachePrefetchFailure::Transfer(error),
            })
    }
}

/// One device-cataloged block and its single-shot promotion completion.
///
/// The lease orders its events before exposing arrays to a consumer.
pub struct CacheBlockLease<M: LiveCacheBackend> {
    pub(super) id: CacheBlockId,
    pub(super) arrays: Page<M>,
    pub(super) manager: CacheResidencyManager<M>,
    pub(super) completions: TransferEvents<M>,
    pub(super) _transfer_reservation: Option<CachePoolReservation>,
    pub(super) released: bool,
}

impl<M: LiveCacheBackend> CacheBlockLease<M> {
    /// Returns the leased block identity.
    pub fn id(&self) -> &CacheBlockId {
        &self.id
    }

    /// Returns the leased device arrays.
    pub fn arrays(&self) -> &Page<M> {
        &self.arrays
    }

    /// Returns the logical device byte count of the leased arrays.
    pub fn bytes(&self) -> u64 {
        page_bytes::<M>(&self.arrays)
    }

    pub(super) fn wait_on(&self, stream: &Queue<M>) -> Result<(), CacheResidencyError> {
        for completion in &self.completions {
            M::wait_on(completion, stream)?;
        }
        Ok(())
    }
}

impl<M: LiveCacheBackend> Drop for CacheBlockLease<M> {
    fn drop(&mut self) {
        if !self.released {
            self.manager.release_lease(&self.id);
            self.released = true;
        }
    }
}

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    /// Promotes and leases one cache block for use on `stream`.
    pub fn lease_block(
        &self,
        id: &CacheBlockId,
        stream: &Queue<M>,
    ) -> Result<CacheBlockLease<M>, CacheResidencyError> {
        let lease = self.prepare_block_transfer(id, stream)?;
        lease.wait_on(stream)?;
        Ok(lease)
    }

    /// Creates a fixed two-block promotion window on a shared transfer stream for
    /// the execution stream's device.
    pub fn prefetch_blocks<I>(
        &self,
        ids: I,
        execution_stream: &Queue<M>,
    ) -> Result<CacheBlockPrefetch<M, I::IntoIter>, CacheResidencyError>
    where
        I: IntoIterator,
        I::Item: Borrow<CacheBlockId>,
    {
        CacheBlockPrefetch::new(self.clone(), ids.into_iter(), execution_stream)
    }

    pub(super) fn prepare_block_transfer(
        &self,
        id: &CacheBlockId,
        transfer_stream: &Queue<M>,
    ) -> Result<CacheBlockLease<M>, CacheResidencyError> {
        self.bind_transfer_device(transfer_stream)?;
        let started = Instant::now();
        let mut loaded_from_disk = false;
        loop {
            let mut state = self.lock()?;
            let generation = state.generation;
            let physical = state
                .blocks
                .get(id)
                .ok_or_else(|| CacheLifecycleError::MissingBlock(id.clone()))?
                .physical
                .clone();

            match physical.phase() {
                CacheStoragePhase::DemotingToHost => {
                    let ticket = physical
                        .host_demotion()
                        .expect("demoting phase owns its exact completion")
                        .clone();
                    drop(state);
                    self.finish_device_demotion(&ticket)?;
                }
                CacheStoragePhase::DiskReady | CacheStoragePhase::DiskReading => {
                    let location = physical
                        .backing()
                        .expect("disk phase owns its backing")
                        .clone();
                    let worker = self.inner.disk_worker.as_ref().ok_or_else(|| {
                        CacheResidencyError::Runtime("cache disk worker is unavailable".into())
                    })?;
                    let (ticket, submission, joined, _transfer_reservation, reserved_host_bytes) =
                        match physical.phase() {
                            CacheStoragePhase::DiskReading => {
                                let pending = physical
                                    .io()
                                    .expect("disk-reading phase owns its exact completion");
                                (
                                    pending.ticket.clone(),
                                    None,
                                    true,
                                    None,
                                    pending
                                        .reserved_host_bytes
                                        .expect("disk-read completion owns its host reservation"),
                                )
                            }
                            CacheStoragePhase::DiskReady => {
                                let record = state
                                    .blocks
                                    .get(id)
                                    .ok_or_else(|| CacheLifecycleError::MissingBlock(id.clone()))?;
                                let bytes = record.bytes;
                                let reserved_host_bytes = host_cache_layout_capacity_upper_bound::<
                                    M,
                                >(
                                    &record.shapes, &record.dtypes
                                )?;
                                let required_host_bytes =
                                    state.usage.host_bytes.saturating_add(reserved_host_bytes);
                                if required_host_bytes > self.options().host_budget_bytes() {
                                    let candidate = state.blocks.lifecycle.indexed_victim(
                                        CacheTier::Host,
                                        Some(id),
                                        0,
                                    );
                                    let pending_spill = state.pending_spill().cloned();
                                    drop(state);
                                    if let Some(candidate) = candidate {
                                        match self.begin_host_demotion(&candidate)? {
                                            HostDemotionProgress::Retry
                                            | HostDemotionProgress::Freed => continue,
                                            HostDemotionProgress::Pending(ticket) => {
                                                self.wait_for_host_release(&ticket)?;
                                                continue;
                                            }
                                        }
                                    }
                                    if let Some(ticket) = pending_spill {
                                        self.wait_for_host_release(&ticket)?;
                                        continue;
                                    }
                                    return Err(CacheResidencyError::BudgetExceeded {
                                        tier: CacheTier::Host,
                                        required: required_host_bytes,
                                        budget: self.options().host_budget_bytes(),
                                    });
                                }
                                let host_admission = state.pool.reserve(CachePoolUsage {
                                    host_bytes: reserved_host_bytes,
                                    ..CachePoolUsage::default()
                                })?;
                                let transfer_reservation =
                                    Arc::new(state.pool.reserve_transfer(bytes)?);
                                let submission = worker.prepare_read(
                                    generation,
                                    id,
                                    &location,
                                    record,
                                    host_admission,
                                    Arc::clone(&transfer_reservation),
                                )?;
                                let ticket = submission.ticket.clone();
                                state
                                    .blocks
                                    .edit(id, |record| {
                                        record.physical.begin_read(CacheIoEntry {
                                            ticket: ticket.clone(),
                                            reserved_host_bytes: Some(reserved_host_bytes),
                                        })
                                    })
                                    .ok_or_else(|| {
                                        CacheLifecycleError::MissingBlock(id.clone())
                                    })??;
                                publish_usage(&mut state);
                                (
                                    ticket,
                                    Some(submission),
                                    false,
                                    Some(transfer_reservation),
                                    reserved_host_bytes,
                                )
                            }
                            _ => unreachable!("disk phase was matched above"),
                        };
                    drop(state);

                    let (outcome, result) =
                        match submission.map(DiskSubmission::enqueue).transpose() {
                            Ok(outcome) => (outcome, ticket.wait()),
                            Err(error) => (None, Err(error)),
                        };
                    let mut state = self.lock()?;
                    if joined || outcome.as_ref().is_some_and(|outcome| outcome.joined) {
                        state.telemetry.report.in_flight_waits += 1;
                        state.layer_activity_mut(id.global_layer).in_flight_waits += 1;
                    }
                    if let Some(outcome) = &outcome {
                        state.telemetry.report.queue_peak_occupancy = state
                            .telemetry
                            .report
                            .queue_peak_occupancy
                            .max(outcome.peak_occupancy);
                        state.telemetry.report.queue_backpressure +=
                            u64::from(outcome.backpressure);
                    }
                    let stale = state.generation != ticket.key.generation;
                    match result {
                        Ok(DiskResult::Read(block)) if !stale => {
                            let shapes = block.shapes()?;
                            let dtypes = block.dtypes()?;
                            let bytes = block.bytes()?;
                            let capacity = block.capacity()?;
                            let record = state
                                .blocks
                                .get(id)
                                .ok_or_else(|| CacheLifecycleError::MissingBlock(id.clone()))?;
                            if shapes != record.shapes
                                || dtypes != record.dtypes
                                || bytes != record.bytes
                            {
                                state.blocks.edit(id, |record| {
                                    record.physical.fail_io_if_matches(&ticket.key)
                                });
                                publish_usage(&mut state);
                                drop(state);
                                worker.retire(&ticket);
                                return Err(CacheResidencyError::MalformedShard {
                                    path: location.path,
                                    reason: "array shape or dtype does not match the manifest"
                                        .into(),
                                });
                            }
                            if capacity > reserved_host_bytes {
                                state.blocks.edit(id, |record| {
                                    record.physical.fail_io_if_matches(&ticket.key)
                                });
                                publish_usage(&mut state);
                                drop(state);
                                worker.retire(&ticket);
                                return Err(CacheResidencyError::Runtime(format!(
                                    "host cache allocation capacity {capacity} exceeded its pre-admitted bound {reserved_host_bytes}"
                                )));
                            }
                            if record.physical.io_matches(&ticket.key) {
                                state
                                    .blocks
                                    .edit(id, |record| {
                                        record.physical.finish_read(&ticket.key, block)
                                    })
                                    .expect("read page exists")?;
                            }
                            loaded_from_disk = true;
                            publish_usage(&mut state);
                        }
                        Ok(DiskResult::Read(_))
                        | Err(CacheResidencyError::DiskOperationCancelled { .. })
                            if stale =>
                        {
                            drop(state);
                            worker.retire(&ticket);
                            return Err(CacheResidencyError::DiskOperationCancelled {
                                generation: ticket.key.generation,
                            });
                        }
                        Ok(_) => {
                            drop(state);
                            worker.retire(&ticket);
                            return Err(CacheResidencyError::Runtime(
                                "cache disk worker returned an unexpected operation result".into(),
                            ));
                        }
                        Err(error) => {
                            state
                                .blocks
                                .edit(id, |record| record.physical.fail_io_if_matches(&ticket.key));
                            state.telemetry.report.failures += 1;
                            state.layer_activity_mut(id.global_layer).failures += 1;
                            publish_usage(&mut state);
                            drop(state);
                            worker.retire(&ticket);
                            return Err(error);
                        }
                    }
                    drop(state);
                    worker.retire(&ticket);
                }
                CacheStoragePhase::HostUnbacked
                | CacheStoragePhase::HostBacked
                | CacheStoragePhase::HostWriting => {
                    if physical.phase() == CacheStoragePhase::HostWriting {
                        let pending = physical
                            .io()
                            .expect("host-writing phase owns its exact completion");
                        drop(state);
                        self.wait_for_host_release(&pending.ticket)?;
                        continue;
                    }
                    let block = physical
                        .host_resource()
                        .expect("stable host phase owns host resources");
                    state.check_device_growth(state.blocks[id].bytes)?;
                    let capacity = block.capacity()?;
                    let transfer_reservation = state.pool.reserve_transfer(capacity)?;
                    let (device_arrays, completions) = block.copy_to_device(transfer_stream)?;
                    drop(physical);
                    if state.generation != generation {
                        return Err(CacheResidencyError::DiskOperationCancelled { generation });
                    }
                    state.blocks.lifecycle.acquire(id)?;
                    let (bytes, promotion) = state
                        .blocks
                        .edit(id, |record| {
                            (
                                record.bytes,
                                record.physical.promote_host(device_arrays.clone()),
                            )
                        })
                        .ok_or_else(|| CacheLifecycleError::MissingBlock(id.clone()))?;
                    let mut promotion = promotion?;
                    // During rollback an exclusively owned source is transfer scratch.
                    // A worker, coalesced read or export retaining a clone keeps its host
                    // reservation as well. The transfer reservation covers the source
                    // until it is released or restored to the catalog.
                    let source = promotion.source_mut();
                    let transfer_owns_source =
                        source.host_charge.as_mut().and_then(Arc::get_mut).is_some();
                    if transfer_owns_source {
                        source.host_charge = None;
                    }
                    state.telemetry.report.demand_misses += 1;
                    if loaded_from_disk {
                        state.telemetry.report.disk_promotions += 1;
                    } else {
                        state.telemetry.report.host_promotions += 1;
                    }
                    state.telemetry.report.transfer_bytes += bytes;
                    let transfer_wait = started.elapsed();
                    state.telemetry.report.transfer_wait += transfer_wait;
                    let activity = state.layer_activity_mut(id.global_layer);
                    activity.demand_misses += 1;
                    if loaded_from_disk {
                        activity.disk_promotions += 1;
                    } else {
                        activity.host_promotions += 1;
                    }
                    activity.transfer_bytes += bytes;
                    activity.transfer_wait += transfer_wait;
                    if let Err(error) = self.rebalance(state, Some(id), true) {
                        let mut state = self.lock()?;
                        if state.generation == generation {
                            state.blocks.lifecycle.release(id)?;
                            state
                                .blocks
                                .edit(id, |record| {
                                    if transfer_owns_source {
                                        promotion.source_mut().host_charge = Some(Arc::new(
                                            transfer_reservation.restore_host_charge(capacity),
                                        ));
                                    }
                                    record.physical.restore_host(promotion)
                                })
                                .transpose()?;
                            publish_usage(&mut state);
                        }
                        return Err(error);
                    }
                    return Ok(CacheBlockLease {
                        id: id.clone(),
                        arrays: device_arrays,
                        manager: self.clone(),
                        completions,
                        _transfer_reservation: Some(transfer_reservation),
                        released: false,
                    });
                }
                CacheStoragePhase::Device => {
                    let arrays = physical
                        .device_resource()
                        .expect("device phase owns device arrays")
                        .clone();
                    state.blocks.lifecycle.acquire(id)?;
                    drop(state);
                    let completion = match M::device_ready(arrays.arrays()) {
                        Ok(completion) => completion,
                        Err(source) => {
                            if let Ok(mut state) = self.lock() {
                                let _ = state.blocks.lifecycle.release(id);
                            }
                            return Err(source.into());
                        }
                    };
                    let mut state = self.lock()?;
                    if state.generation != generation {
                        state.blocks.lifecycle.release(id)?;
                        return Err(CacheResidencyError::DiskOperationCancelled { generation });
                    }
                    state.telemetry.report.demand_hits += 1;
                    let transfer_wait = started.elapsed();
                    state.telemetry.report.transfer_wait += transfer_wait;
                    let activity = state.layer_activity_mut(id.global_layer);
                    activity.demand_hits += 1;
                    activity.transfer_wait += transfer_wait;
                    if let Err(error) = self.rebalance_after_lease(state, Some(id)) {
                        if let Ok(mut state) = self.lock() {
                            let _ = state.blocks.lifecycle.release(id);
                        }
                        return Err(error);
                    }
                    return Ok(CacheBlockLease {
                        id: id.clone(),
                        arrays,
                        manager: self.clone(),
                        completions: vec![completion],
                        _transfer_reservation: None,
                        released: false,
                    });
                }
            }
        }
    }

    fn release_lease(&self, id: &CacheBlockId) {
        if let Ok(mut state) = self.inner.state.lock() {
            let released = state.blocks.lifecycle.release(id);
            debug_assert!(
                released.is_ok(),
                "cache lease release lost ownership: {released:?}"
            );
            if released.is_ok() && state.background_disk_error.is_none() {
                let _ = self.rebalance_after_lease(state, None);
            }
        }
    }
}
