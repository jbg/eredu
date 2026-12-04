//! Portable accounting for a live catalog and its retained cache operations.

use std::collections::{BTreeMap, HashMap};

use oi_kit_inference_core::cache::{
    mechanisms::{CacheIoOperationKey, CacheIoOperationKind},
    CacheBlockId, CacheRepresentation, CacheStreamId, CacheTier,
};

use super::{
    CacheBlockLifecycle, CacheLayerResidencyStats, CachePoolUsage, CacheResidencyTelemetry,
    CacheStoragePhase,
};

/// The exact physical facts of one cataloged cache page.
pub struct CachePageObservation<'a> {
    /// Admitted logical device or backing extent.
    pub bytes: u64,
    /// Current phase of the page's physical resources.
    pub phase: CacheStoragePhase,
    /// Whether the page retains a live spill file charged to this cache.
    pub ephemeral_backing: bool,
    /// Actual host capacity when this page is host resident.
    pub host_capacity: Option<u64>,
    /// Exact device-to-host transfer identity and reserved host capacity.
    pub demotion: Option<(u64, u64)>,
    /// Exact backing I/O and any host capacity reserved by that operation.
    pub disk_io: Option<(&'a CacheIoOperationKey, Option<u64>)>,
}

/// Byte ownership used for admission, independent of how often reports are sampled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ResidencyBytes {
    pub pool: CachePoolUsage,
    pub resident_disk: u64,
    pub demoting: u64,
}

impl ResidencyBytes {
    pub fn add(&mut self, other: Self) {
        self.pool = self
            .pool
            .checked_add(other.pool)
            .expect("cache byte total fits in u64");
        self.resident_disk += other.resident_disk;
        self.demoting += other.demoting;
    }

    pub fn subtract(&mut self, other: Self) {
        self.pool = self
            .pool
            .checked_sub(other.pool)
            .expect("catalog owns page charge");
        self.resident_disk -= other.resident_disk;
        self.demoting -= other.demoting;
    }

    fn writing(&self) -> u64 {
        self.pool.transfer_in_flight_bytes - self.demoting
    }

    fn add_to_layer(&self, row: &mut CacheLayerResidencyStats) {
        row.current_device_bytes += self.pool.device_bytes;
        row.current_host_bytes += self.pool.host_bytes;
        row.current_disk_bytes += self.resident_disk;
        row.in_flight_host_demotion_bytes += self.demoting;
        row.in_flight_write_bytes += self.writing();
    }

    pub fn publish(&self, report: &mut super::CacheResidencyReport) {
        report.current_device_bytes = self.pool.device_bytes;
        report.current_host_bytes = self.pool.host_bytes;
        report.current_disk_bytes = self.resident_disk;
        report.in_flight_write_bytes = self.writing();
        report.in_flight_host_demotion_bytes = self.demoting;
    }
}

impl CachePageObservation<'_> {
    /// A write without a separate worker reservation retains its page's allocation.
    pub(super) fn unreserved_write<W>(
        &self,
        spills: &HashMap<CacheIoOperationKey, W>,
    ) -> Option<u64> {
        let (key, _) = self.disk_io?;
        (key.kind == CacheIoOperationKind::Write && !spills.contains_key(key))
            .then(|| self.host_capacity.expect("pending write owns host storage"))
    }

    pub(super) fn charge(&self) -> ResidencyBytes {
        let mut charge = ResidencyBytes::default();
        match self.phase.tier() {
            CacheTier::Device => {
                charge.pool.device_bytes = self.bytes;
                if self.phase == CacheStoragePhase::DemotingToHost {
                    let (_, capacity) = self.demotion.expect("demoting page owns its transfer");
                    charge.pool.host_bytes = capacity;
                    charge.pool.transfer_in_flight_bytes = capacity;
                    charge.demoting = capacity;
                }
            }
            CacheTier::Host => {
                let capacity = self
                    .host_capacity
                    .expect("host page owns inspectable capacity");
                charge.pool.host_bytes = capacity;
            }
            CacheTier::Disk => {
                charge.resident_disk = self.bytes;
                charge.pool.host_bytes =
                    self.disk_io.and_then(|(_, capacity)| capacity).unwrap_or(0);
            }
        }
        if self.ephemeral_backing {
            charge.pool.disk_bytes = self.bytes;
        }
        charge
    }
}

/// Resources retained by one spill until its worker settles.
pub struct CacheSpillObservation {
    /// Logical extent charged against the disk budget.
    pub logical_bytes: u64,
    /// Physical host allocation retained during the write.
    pub host_capacity: u64,
}

/// Resources retained by one detached device-to-host transfer.
pub struct CacheDemotionObservation<'a> {
    /// Page whose device storage is still retained.
    pub id: &'a CacheBlockId,
    /// Logical device extent held by the transfer.
    pub device_bytes: u64,
    /// Physical host capacity reserved for the transfer.
    pub host_bytes: u64,
}

/// Exact configured limits represented in cache telemetry.
pub struct CacheReportLimits {
    /// Device capacity available to the cache.
    pub device_bytes: u64,
    /// Host capacity available to the cache.
    pub host_bytes: u64,
    /// Live spill capacity, when enabled.
    pub disk_bytes: Option<u64>,
    /// Recent pages protected from eviction on each stream.
    pub recent_device_blocks: usize,
}

/// Aggregates the shared residency report and returns the charge for this pool member.
/// The caller supplies observed allocation facts while holding its catalog access.
pub fn account_cache_residency<B, W, D>(
    telemetry: &mut CacheResidencyTelemetry,
    lifecycle: &CacheBlockLifecycle,
    blocks: &BTreeMap<CacheBlockId, B>,
    spills: &HashMap<CacheIoOperationKey, W>,
    detached_demotions: &HashMap<u64, D>,
    detached_reads: &HashMap<CacheIoOperationKey, (usize, u64)>,
    limits: CacheReportLimits,
    page_facts: fn(&B) -> CachePageObservation<'_>,
    spill_facts: fn(&W) -> CacheSpillObservation,
    demotion_facts: fn(&D) -> CacheDemotionObservation<'_>,
) -> CachePoolUsage {
    let mut bytes = ResidencyBytes::default();
    let mut recent_per_stream = HashMap::<CacheStreamId, usize>::new();
    let mut per_layer = BTreeMap::<usize, CacheLayerResidencyStats>::new();
    for (stream, tail) in lifecycle.tails() {
        let row = per_layer.entry(stream.global_layer).or_default();
        row.mutable_tail_bytes += tail.bytes;
        row.current_device_bytes += tail.bytes;
        bytes.pool.device_bytes += tail.bytes;
        if !matches!(
            stream.representation,
            CacheRepresentation::AppendStream { .. }
        ) {
            row.logical_cached_tokens = row.logical_cached_tokens.max(tail.end.max(0) as u64);
        }
    }
    for (id, record) in blocks {
        let page = page_facts(record);
        let mut charge = page.charge();
        let layer_report = per_layer.entry(id.global_layer).or_default();
        if let Some(capacity) = page.unreserved_write(spills) {
            charge.pool.transfer_in_flight_bytes += capacity;
            layer_report.in_flight_write_blocks += 1;
        }
        bytes.add(charge);
        charge.add_to_layer(layer_report);
        match id.representation {
            CacheRepresentation::AppendStream { .. } => {
                layer_report.append_stream_blocks += 1;
            }
            CacheRepresentation::KeyValue => {
                layer_report.key_value_blocks += 1;
            }
            CacheRepresentation::CompressedLatentRotary => {
                layer_report.compressed_latent_blocks += 1;
            }
        }

        match page.phase.tier() {
            CacheTier::Device => {
                layer_report.device_blocks += 1;
                if page.phase == CacheStoragePhase::DemotingToHost {
                    layer_report.host_blocks += 1;
                    layer_report.in_flight_host_demotion_blocks += 1;
                }
            }
            CacheTier::Host => {
                layer_report.host_blocks += 1;
            }
            CacheTier::Disk => {
                layer_report.disk_blocks += 1;
            }
        }
        if lifecycle
            .is_protected_prefix(id)
            .expect("storage block has lifecycle state")
        {
            layer_report.protected_prefix_blocks += 1;
        } else if page.phase.tier() == CacheTier::Device && limits.recent_device_blocks > 0 {
            // The count is the smaller of the stream window and its eligible
            // page count, independent of which pages are newest.
            let count = recent_per_stream.entry(id.into()).or_default();
            if *count < limits.recent_device_blocks {
                *count += 1;
                layer_report.protected_recent_blocks += 1;
            }
        }
        if !matches!(id.representation, CacheRepresentation::AppendStream { .. }) {
            layer_report.logical_cached_tokens =
                layer_report.logical_cached_tokens.max(id.end.max(0) as u64);
        }
    }
    visit_retained_charges(
        blocks,
        spills,
        detached_demotions,
        detached_reads,
        page_facts,
        spill_facts,
        demotion_facts,
        |layer, charge, phase| {
            bytes.add(charge);
            let row = per_layer.entry(layer).or_default();
            charge.add_to_layer(row);
            match phase {
                Some(CacheStoragePhase::DemotingToHost) => {
                    row.device_blocks += 1;
                    row.host_blocks += 1;
                    row.in_flight_host_demotion_blocks += 1;
                }
                Some(CacheStoragePhase::HostWriting) => row.in_flight_write_blocks += 1,
                _ => {}
            }
        },
    );
    let sum =
        |field: fn(&CacheLayerResidencyStats) -> u64| per_layer.values().map(field).sum::<u64>();
    let report = &mut telemetry.report;
    bytes.publish(report);
    report.logical_cached_tokens = per_layer
        .values()
        .map(|row| row.logical_cached_tokens)
        .max()
        .unwrap_or(0);
    report.key_value_blocks = sum(|row| row.key_value_blocks);
    report.compressed_latent_blocks = sum(|row| row.compressed_latent_blocks);
    report.append_stream_blocks = sum(|row| row.append_stream_blocks);
    report.device_blocks = sum(|row| row.device_blocks);
    report.host_blocks = sum(|row| row.host_blocks);
    report.disk_blocks = sum(|row| row.disk_blocks);
    report.mutable_tail_bytes = sum(|row| row.mutable_tail_bytes);
    report.in_flight_write_blocks = sum(|row| row.in_flight_write_blocks);
    report.in_flight_host_demotion_blocks = sum(|row| row.in_flight_host_demotion_blocks);
    report.protected_prefix_blocks = sum(|row| row.protected_prefix_blocks);
    report.protected_recent_blocks = sum(|row| row.protected_recent_blocks);
    telemetry.finalize_snapshot(
        per_layer,
        limits.device_bytes,
        limits.host_bytes,
        limits.disk_bytes,
    );
    bytes.pool
}

/// Visits only outstanding operations and uses exact page and operation identities
/// to exclude resources already charged to a catalog entry.
pub(super) fn visit_retained_charges<B, W, D>(
    blocks: &BTreeMap<CacheBlockId, B>,
    spills: &HashMap<CacheIoOperationKey, W>,
    detached_demotions: &HashMap<u64, D>,
    detached_reads: &HashMap<CacheIoOperationKey, (usize, u64)>,
    page_facts: fn(&B) -> CachePageObservation<'_>,
    spill_facts: fn(&W) -> CacheSpillObservation,
    demotion_facts: fn(&D) -> CacheDemotionObservation<'_>,
    mut visit: impl FnMut(usize, ResidencyBytes, Option<CacheStoragePhase>),
) {
    for (operation_id, reservation) in detached_demotions {
        let reservation = demotion_facts(reservation);
        if blocks.get(reservation.id).is_some_and(|record| {
            page_facts(record)
                .demotion
                .is_some_and(|(id, _)| id == *operation_id)
        }) {
            continue;
        }
        let charge = ResidencyBytes {
            pool: CachePoolUsage {
                device_bytes: reservation.device_bytes,
                host_bytes: reservation.host_bytes,
                transfer_in_flight_bytes: reservation.host_bytes,
                ..Default::default()
            },
            demoting: reservation.host_bytes,
            ..Default::default()
        };
        visit(
            reservation.id.global_layer,
            charge,
            Some(CacheStoragePhase::DemotingToHost),
        );
    }
    for (key, reservation) in spills {
        let reservation = spill_facts(reservation);
        let page = blocks.get(&key.id).map(page_facts);
        let mut charge = ResidencyBytes::default();
        if !page.as_ref().is_some_and(|page| page.ephemeral_backing) {
            charge.pool.disk_bytes = reservation.logical_bytes;
        }
        let attached = page.is_some_and(|page| {
            page.phase == CacheStoragePhase::HostWriting
                && page.disk_io.is_some_and(|(pending, _)| pending == key)
        });
        if !attached {
            charge.pool.host_bytes = reservation.host_capacity;
        }
        charge.pool.transfer_in_flight_bytes = reservation.host_capacity;
        visit(
            key.id.global_layer,
            charge,
            Some(CacheStoragePhase::HostWriting),
        );
    }
    for (key, (layer, capacity)) in detached_reads {
        if !blocks.get(&key.id).is_some_and(|record| {
            let page = page_facts(record);
            page.phase == CacheStoragePhase::DiskReading
                && page.disk_io.is_some_and(|(pending, _)| pending == key)
        }) {
            let mut charge = ResidencyBytes::default();
            charge.pool.host_bytes = *capacity;
            visit(*layer, charge, None);
        }
    }
}
