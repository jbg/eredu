//! Bounded residency telemetry aggregation and attention accounting.

use super::*;

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    /// Records range activity before copies execute; failure and rollback do not refund it.
    pub fn record_append_stream_read(
        &self,
        layer: usize,
        blocks: u64,
        bytes: u64,
        scratch: u64,
    ) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        state.telemetry.report.append_stream_read_blocks += blocks;
        state.telemetry.report.append_stream_read_bytes += bytes;
        state.telemetry.report.append_stream_scratch_peak_bytes = state
            .telemetry
            .report
            .append_stream_scratch_peak_bytes
            .max(scratch);
        let activity = state.layer_activity_mut(layer);
        activity.append_stream_read_blocks += blocks;
        activity.append_stream_read_bytes += bytes;
        activity.append_stream_scratch_peak_bytes =
            activity.append_stream_scratch_peak_bytes.max(scratch);
        Ok(())
    }

    /// Returns a bounded aggregate snapshot without retaining per-block history.
    pub fn report(&self) -> Result<CacheResidencyReport, CacheResidencyError> {
        let mut state = self.lock()?;
        snapshot(&mut state);
        if self.options().process_sampling_enabled() {
            sample_process::<M>(&mut state.telemetry.report);
        }
        Ok(state.telemetry.report.clone())
    }

    /// Records selected reads immediately; later failures do not erase activity.
    pub fn record_selected_attention(
        &self,
        global_layer: usize,
        blocks: u64,
        bytes: u64,
        scratch_bytes: u64,
    ) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        state.telemetry.report.selected_attention_blocks += blocks;
        state.telemetry.report.selected_attention_bytes += bytes;
        state.telemetry.report.attention_scratch_peak_bytes = state
            .telemetry
            .report
            .attention_scratch_peak_bytes
            .max(scratch_bytes);
        let activity = state.layer_activity_mut(global_layer);
        activity.selected_attention_blocks += blocks;
        activity.selected_attention_bytes += bytes;
        activity.attention_scratch_peak_bytes =
            activity.attention_scratch_peak_bytes.max(scratch_bytes);
        Ok(())
    }

    /// Records one attention scan and its scratch-memory use in telemetry.
    pub fn record_attention_scan(
        &self,
        global_layer: usize,
        prefill: bool,
        blocks: u64,
        bytes: u64,
        scratch_bytes: u64,
    ) -> Result<(), CacheResidencyError> {
        let mut state = self.lock()?;
        if prefill {
            state.telemetry.report.prefill_full_attention_blocks += blocks;
            state.telemetry.report.prefill_full_attention_bytes += bytes;
            let activity = state.layer_activity_mut(global_layer);
            activity.prefill_full_attention_blocks += blocks;
            activity.prefill_full_attention_bytes += bytes;
        } else {
            state.telemetry.report.decode_full_attention_blocks += blocks;
            state.telemetry.report.decode_full_attention_bytes += bytes;
            let activity = state.layer_activity_mut(global_layer);
            activity.decode_full_attention_blocks += blocks;
            activity.decode_full_attention_bytes += bytes;
        }
        state.telemetry.report.attention_scratch_peak_bytes = state
            .telemetry
            .report
            .attention_scratch_peak_bytes
            .max(scratch_bytes);
        let activity = state.layer_activity_mut(global_layer);
        activity.attention_scratch_peak_bytes =
            activity.attention_scratch_peak_bytes.max(scratch_bytes);
        Ok(())
    }
}

use crate::cache::catalog_telemetry::{
    account_cache_residency, visit_retained_charges, CacheDemotionObservation, CacheReportLimits,
    CacheSpillObservation,
};

fn spill_facts<M: LiveCacheBackend>(
    reservation: &HostWriteReservation<M>,
) -> CacheSpillObservation {
    CacheSpillObservation {
        logical_bytes: reservation.logical_bytes,
        host_capacity: reservation.host_capacity,
    }
}

fn demotion_facts(reservation: &RetiringHostDemotion) -> CacheDemotionObservation<'_> {
    CacheDemotionObservation {
        id: &reservation.id,
        device_bytes: reservation.device_bytes,
        host_bytes: reservation.host_bytes,
    }
}

fn snapshot<M: LiveCacheBackend>(state: &mut CacheManagerState<M>) {
    account_cache_residency(
        &mut state.telemetry,
        &state.blocks.lifecycle,
        &state.blocks,
        &state.host_write_reservations,
        &state.retiring_host_demotions,
        &state.retiring_disk_reads,
        CacheReportLimits {
            device_bytes: state.device_budget_bytes,
            host_bytes: state.host_budget_bytes,
            disk_bytes: state.disk_budget_bytes,
            recent_device_blocks: state.recent_device_blocks,
        },
        CacheBlockRecord::observation,
        spill_facts,
        demotion_facts,
    );
}

/// Publishes physical occupancy at the transition, including resources retained by
/// outstanding workers. Descriptive per-layer statistics are assembled on request.
pub(super) fn publish_usage<M: LiveCacheBackend>(state: &mut CacheManagerState<M>) {
    let mut charge = state.blocks.charge();
    charge.pool.device_bytes += u64::try_from(state.blocks.lifecycle.tail_bytes())
        .expect("live tails fit admitted device occupancy");
    for id in state.blocks.pending_ids() {
        if let Some(bytes) = state.blocks[id]
            .observation()
            .unreserved_write(&state.host_write_reservations)
        {
            charge.pool.transfer_in_flight_bytes += bytes;
        }
    }
    visit_retained_charges(
        &state.blocks,
        &state.host_write_reservations,
        &state.retiring_host_demotions,
        &state.retiring_disk_reads,
        CacheBlockRecord::observation,
        spill_facts,
        demotion_facts,
        |_, retained, _| charge.add(retained),
    );
    state.usage = charge.pool;
    charge.publish(&mut state.telemetry.report);
    state.telemetry.update_peaks(
        state.device_budget_bytes,
        state.host_budget_bytes,
        state.disk_budget_bytes,
    );
    // Host buffers and pending allocations own their pool reservations directly.
    let manager_usage = CachePoolUsage {
        host_bytes: 0,
        ..charge.pool
    };
    let _ = state
        .pool
        .update_manager(state.pool_membership.manager, manager_usage);
}

fn sample_process<M: LiveCacheBackend>(report: &mut CacheResidencyReport) {
    if let Some(usage) = M::process_usage() {
        report.process_rss_bytes = Some(usage.peak_rss);
        report.process_minor_page_faults = Some(usage.minor_faults);
        report.process_major_page_faults = Some(usage.major_faults);
    }
}
