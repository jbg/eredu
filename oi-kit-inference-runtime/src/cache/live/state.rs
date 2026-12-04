//! Manager-owned cache records, storage, and shared mutable state.

use super::*;
use crate::cache::catalog_telemetry::{CachePageObservation, ResidencyBytes};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub(super) struct CacheIoEntry<M: LiveCacheBackend> {
    pub(super) ticket: DiskTicket<M>,
    pub(super) reserved_host_bytes: Option<u64>,
}

impl<M: LiveCacheBackend> CacheIoOperation for CacheIoEntry<M> {
    fn key(&self) -> &CacheIoOperationKey {
        &self.ticket.key
    }
}

pub(super) type LiveCacheBlockStorage<M> = CacheBlockStorage<
    Page<M>,
    HostCacheBlock<M>,
    DiskLocation,
    HostDemotionTicket<M>,
    CacheIoEntry<M>,
>;

#[derive(Debug, Clone)]
pub(super) struct CacheBlockRecord<M: LiveCacheBackend> {
    pub(super) publication: u64,
    pub(super) physical: LiveCacheBlockStorage<M>,
    pub(super) bytes: u64,
    pub(super) shapes: [Vec<i32>; 2],
    pub(super) dtypes: [String; 2],
    pub(super) imported: bool,
}

impl<M: LiveCacheBackend> CacheBlockRecord<M> {
    pub(super) fn observation(&self) -> CachePageObservation<'_> {
        CachePageObservation {
            bytes: self.bytes,
            phase: self.physical.phase(),
            ephemeral_backing: self.disk().is_some_and(|location| !location.persistent),
            host_capacity: self.host_block().and_then(|block| block.capacity().ok()),
            demotion: self
                .host_demotion_ticket()
                .map(|ticket| (ticket.operation_id, ticket.reserved_host_bytes)),
            disk_io: self
                .pending_disk()
                .map(|operation| (&operation.ticket.key, operation.reserved_host_bytes)),
        }
    }

    pub(super) fn tier(&self) -> CacheTier {
        self.physical.tier()
    }

    pub(super) fn disk(&self) -> Option<&DiskLocation> {
        self.physical.backing()
    }

    pub(super) fn pending_disk(&self) -> Option<&CacheIoEntry<M>> {
        self.physical.io()
    }

    pub(super) fn host_block(&self) -> Option<&HostCacheBlock<M>> {
        self.physical.host_resource()
    }

    pub(super) fn host_demotion_ticket(&self) -> Option<&HostDemotionTicket<M>> {
        self.physical.host_demotion()
    }
}

/// The map exposes shared access. Every physical mutation replaces the affected
/// page's charge and records whether generation reset must retire an operation.
#[derive(Debug)]
pub(super) struct PageCatalog<M: LiveCacheBackend> {
    records: BTreeMap<CacheBlockId, CacheBlockRecord<M>>,
    // Upper bound on the length of any retained interval, including imported pages.
    max_span: i64,
    pub(super) lifecycle: CacheBlockLifecycle,
    demotions: BTreeSet<CacheBlockId>,
    disk_io: BTreeSet<CacheBlockId>,
    bytes: ResidencyBytes,
}

impl<M: LiveCacheBackend> std::ops::Deref for PageCatalog<M> {
    type Target = BTreeMap<CacheBlockId, CacheBlockRecord<M>>;

    fn deref(&self) -> &Self::Target {
        &self.records
    }
}

impl<M: LiveCacheBackend> PageCatalog<M> {
    pub(super) fn new(policy: CacheEvictionPolicy) -> Self {
        Self {
            records: BTreeMap::new(),
            max_span: 1,
            lifecycle: CacheBlockLifecycle::with_eviction_policy(policy),
            demotions: BTreeSet::new(),
            disk_io: BTreeSet::new(),
            bytes: ResidencyBytes::default(),
        }
    }

    /// Catalog keys sort by session, layer, representation, then nonnegative start.
    pub(super) fn stream_before(
        &self,
        session_id: u64,
        layer: usize,
        representation: CacheRepresentation,
        end: i64,
    ) -> impl Iterator<Item = (&CacheBlockId, &CacheBlockRecord<M>)> {
        self.stream_starting_in(session_id, layer, representation, 0, end)
    }

    fn stream_starting_in(
        &self,
        session_id: u64,
        layer: usize,
        representation: CacheRepresentation,
        start: i64,
        end: i64,
    ) -> impl Iterator<Item = (&CacheBlockId, &CacheBlockRecord<M>)> {
        let end = end.max(0);
        let first = CacheBlockId {
            session_id,
            global_layer: layer,
            representation,
            start: start.clamp(0, end),
            end: 0,
            rank: None,
        };
        let limit = CacheBlockId {
            start: end,
            ..first.clone()
        };
        self.records.range(first..limit)
    }

    /// Ordered pages ending after `start` and starting before `end`.
    /// Equal endpoints select just the pages crossing that boundary.
    pub(super) fn stream_overlapping(
        &self,
        session_id: u64,
        layer: usize,
        representation: CacheRepresentation,
        start: i64,
        end: i64,
    ) -> impl Iterator<Item = (&CacheBlockId, &CacheBlockRecord<M>)> {
        let earliest = start.saturating_sub(self.max_span - 1);
        self.stream_starting_in(session_id, layer, representation, earliest, end)
            .filter(move |(id, _)| id.end > start)
    }

    pub(super) fn charge(&self) -> ResidencyBytes {
        self.bytes
    }

    pub(super) fn pending_ids(&self) -> impl Iterator<Item = &CacheBlockId> {
        self.demotions.union(&self.disk_io)
    }

    fn pending_set(&mut self, phase: CacheStoragePhase) -> Option<&mut BTreeSet<CacheBlockId>> {
        match phase {
            CacheStoragePhase::DemotingToHost => Some(&mut self.demotions),
            CacheStoragePhase::HostWriting | CacheStoragePhase::DiskReading => {
                Some(&mut self.disk_io)
            }
            _ => None,
        }
    }

    fn update_phase(
        &mut self,
        id: &CacheBlockId,
        previous: Option<CacheStoragePhase>,
        next: Option<CacheStoragePhase>,
    ) {
        if previous != next {
            if let Some(ids) = previous.and_then(|phase| self.pending_set(phase)) {
                ids.remove(id);
            }
            if let Some(ids) = next.and_then(|phase| self.pending_set(phase)) {
                ids.insert(id.clone());
            }
        }
        self.lifecycle
            .set_eviction_tier(id, next.and_then(CacheStoragePhase::eviction_tier));
    }

    pub(super) fn pending_demotion(&self) -> Option<&HostDemotionTicket<M>> {
        self.demotions.first().map(|id| {
            self.records[id]
                .host_demotion_ticket()
                .expect("indexed demotion owns its completion")
        })
    }

    pub(super) fn edit<R>(
        &mut self,
        id: &CacheBlockId,
        edit: impl FnOnce(&mut CacheBlockRecord<M>) -> R,
    ) -> Option<R> {
        let record = self.records.get_mut(id)?;
        let previous_phase = record.physical.phase();
        self.bytes.subtract(record.observation().charge());
        let result = edit(record);
        self.bytes.add(record.observation().charge());
        let phase = record.physical.phase();
        self.update_phase(id, Some(previous_phase), Some(phase));
        Some(result)
    }

    pub(super) fn insert(
        &mut self,
        id: CacheBlockId,
        record: CacheBlockRecord<M>,
    ) -> Option<CacheBlockRecord<M>> {
        let next = record.physical.phase();
        let charge = record.observation().charge();
        self.max_span = self.max_span.max(id.end - id.start);
        let old = self.records.insert(id.clone(), record);
        if let Some(record) = &old {
            self.bytes.subtract(record.observation().charge());
        }
        self.bytes.add(charge);
        self.update_phase(
            &id,
            old.as_ref().map(|record| record.physical.phase()),
            Some(next),
        );
        old
    }

    pub(super) fn remove(&mut self, id: &CacheBlockId) -> Option<CacheBlockRecord<M>> {
        let record = self.records.remove(id)?;
        self.bytes.subtract(record.observation().charge());
        self.update_phase(id, Some(record.physical.phase()), None);
        Some(record)
    }

    pub(super) fn clear(&mut self) {
        for id in self.records.keys() {
            self.lifecycle.set_eviction_tier(id, None);
        }
        self.records.clear();
        self.max_span = 1;
        self.demotions.clear();
        self.disk_io.clear();
        self.bytes = ResidencyBytes::default();
    }
}

#[derive(Debug)]
pub(super) struct CacheManagerState<M: LiveCacheBackend> {
    pub(super) pool: CacheResidencyPool,
    pub(super) usage: CachePoolUsage,
    pub(super) generation: u64,
    pub(super) background_disk_error: Option<Arc<CacheResidencyError>>,
    pub(super) blocks: PageCatalog<M>,
    pub(super) history_retentions: Vec<Weak<CacheHistoryRetention>>,
    pub(super) host_write_reservations: HashMap<CacheIoOperationKey, HostWriteReservation<M>>,
    pub(super) retiring_host_demotions: HashMap<u64, RetiringHostDemotion>,
    pub(super) retiring_disk_reads: HashMap<CacheIoOperationKey, (usize, u64)>,
    pub(super) transfer_device: Option<M::Device>,
    pub(super) telemetry: CacheResidencyTelemetry,
    pub(super) recent_device_blocks: usize,
    pub(super) device_budget_bytes: u64,
    pub(super) host_budget_bytes: u64,
    pub(super) disk_budget_bytes: Option<u64>,
    // Last so the catalog releases its physical storage before its pool contribution.
    pub(super) pool_membership: Arc<CachePoolMembership>,
}

impl<M: LiveCacheBackend> CacheManagerState<M> {
    pub(super) fn transfer_device(&self) -> M::Device {
        self.transfer_device.clone().unwrap_or_else(M::host_device)
    }

    pub(super) fn check_device_growth(&self, bytes: u64) -> Result<(), CachePoolError> {
        self.usage
            .device_bytes
            .checked_add(bytes)
            .ok_or(CachePoolError::AccountingOverflow {
                operation: "live cache device occupancy",
            })?;
        Ok(())
    }

    /// A write retaining host capacity until its worker retires the owned bytes.
    pub(super) fn pending_spill(&self) -> Option<&DiskTicket<M>> {
        self.host_write_reservations
            .values()
            .min_by_key(|reservation| reservation.reservation_id)
            .map(|reservation| &reservation.ticket)
            .or_else(|| {
                self.blocks.pending_ids().find_map(|id| {
                    self.blocks[id]
                        .pending_disk()
                        .filter(|pending| pending.ticket.key.kind == CacheIoOperationKind::Write)
                        .map(|pending| &pending.ticket)
                })
            })
    }

    pub(super) fn layer_activity_mut(
        &mut self,
        global_layer: usize,
    ) -> &mut CacheLayerResidencyStats {
        self.telemetry.layer_activity_mut(global_layer)
    }
}

impl<M: LiveCacheBackend> Drop for CacheManagerState<M> {
    fn drop(&mut self) {
        // The final state owner has exclusive access without taking its mutex.
        // Disk commits hold only a weak reference to avoid an ownership cycle.
        // A late commit removes its own ephemeral output if this state is gone.
        for record in self.blocks.values() {
            remove_ephemeral_file(record);
        }
    }
}

#[derive(Debug)]
pub(super) struct CacheResidencyManagerInner<M: LiveCacheBackend> {
    pub(super) options: PagedCacheOptions,
    pub(super) state: Arc<Mutex<CacheManagerState<M>>>,
    pub(super) host_demotion_worker: Arc<HostDemotionWorker<M>>,
    pub(super) disk_worker: Option<Arc<DiskWorker<M>>>,
    pub(super) pool_membership: Arc<CachePoolMembership>,
}
