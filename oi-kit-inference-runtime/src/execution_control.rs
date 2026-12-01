//! Shared completed-token lifecycle and non-rewindable snapshot reservations.

use oi_kit_inference_core::{execution_control::*, generation::FinishReason};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

mod choice;
mod isolated;
mod sampling;
mod snapshot;
pub use choice::{TokenChoiceController, TokenChoiceError};
pub use isolated::{
    ForkStateEstimate, IsolatedStateCopy, IsolatedStateError, IsolatedStateFork,
    IsolatedStateSnapshot,
};
pub use oi_kit_inference_core::execution_control::{
    snapshot_value_estimate, SnapshotRetention, SnapshotValue,
};
pub use sampling::{
    apply_prepared_sampling_override, apply_sampling_override, validate_sampling_override,
    SamplingOverride, SamplingOverrideError, SamplingStateFacts, TextSamplingControlBackend,
    ValidatedSamplingOverride,
};

/// Installed native state paired with the identity used to validate saved copies.
///
/// The caller owns admission and resource accounting. This slot checks ownership
/// and installs an isolated copy only after the caller prepares it.
pub struct SessionState<S> {
    state: S,
    identity: Rc<()>,
}

impl<S> SessionState<S> {
    /// Creates the installed state for a new session.
    pub fn new(state: S) -> Self {
        Self {
            state,
            identity: Rc::new(()),
        }
    }

    /// Borrows installed state.
    pub fn get(&self) -> &S {
        &self.state
    }

    /// Lends installed state to execution.
    pub fn get_mut(&mut self) -> &mut S {
        &mut self.state
    }

    /// Captures an independent copy tagged with this session's ownership.
    pub fn capture_state<E>(
        &self,
        copy: impl FnOnce(&S) -> Result<S, E>,
    ) -> Result<SessionStateSnapshot<S>, E> {
        Ok(SessionStateSnapshot {
            state: copy(&self.state)?,
            identity: self.identity.clone(),
        })
    }

    /// Borrows saved state after checking the session that created it.
    pub fn saved_state<'a>(
        &self,
        saved: &'a SessionStateSnapshot<S>,
    ) -> Result<&'a S, ForeignSessionSnapshot> {
        if Rc::ptr_eq(&self.identity, &saved.identity) {
            Ok(&saved.state)
        } else {
            Err(ForeignSessionSnapshot)
        }
    }

    /// Copies a previously captured state for the same session.
    pub fn copy_state<E>(
        &self,
        saved: &SessionStateSnapshot<S>,
        copy: impl FnOnce(&S) -> Result<S, E>,
        policy_error: impl FnOnce(ForeignSessionSnapshot) -> E,
    ) -> Result<SessionStateSnapshot<S>, E> {
        Ok(SessionStateSnapshot {
            state: copy(self.saved_state(saved).map_err(policy_error)?)?,
            identity: self.identity.clone(),
        })
    }

    /// Exchanges installed and saved state after checking ownership.
    pub fn exchange_state(
        &mut self,
        saved: &mut SessionStateSnapshot<S>,
    ) -> Result<(), ForeignSessionSnapshot> {
        self.saved_state(saved)?;
        std::mem::swap(&mut self.state, &mut saved.state);
        Ok(())
    }
}

/// One isolated state paired with its original session.
pub struct SessionStateSnapshot<S> {
    state: S,
    identity: Rc<()>,
}

/// A saved state belongs to another session.
#[derive(Debug, thiserror::Error)]
#[error("snapshot belongs to a different session")]
pub struct ForeignSessionSnapshot;

/// Logical owned storage of the audited serialized intervention request DTO.
/// Native estimators and admitted handles are deliberately excluded.
#[cfg(feature = "tensor-capture")]
pub fn intervention_plan_storage_bytes(
    plan: &oi_kit_inference_core::intervention::InterventionPlan,
) -> Option<u64> {
    (std::mem::size_of_val(plan) as u64).checked_add(storage::heap_bytes(plan)?)
}
pub(crate) mod storage;
pub use snapshot::{
    ManagedTextContinuation, SnapshotTokenController, TextBranchRequest, TextContinuationBranch,
    TextContinuationSnapshot, TextSnapshotBackend, TextSnapshotError,
};

/// Quiescent, rewindable lifecycle component of a complete generation snapshot.
/// It is not native completion evidence or a substitute for a complete snapshot.
#[derive(Debug, Clone)]
pub struct GenerationBoundary {
    status: GenerationStatus,
    prediction: u64,
    finish_reason: Option<FinishReason>,
}

/// One portable lifecycle shared by all native implementations. A Running state
/// includes native completion and record delivery, not just host submission.
#[derive(Debug)]
pub struct GenerationLifecycle {
    boundary: GenerationBoundary,
    epoch: u64,
}

impl Default for GenerationLifecycle {
    fn default() -> Self {
        Self {
            boundary: GenerationBoundary {
                status: GenerationStatus::Prepared,
                prediction: 0,
                finish_reason: None,
            },
            epoch: 0,
        }
    }
}

impl GenerationLifecycle {
    /// Current state. Paused means all work and delivery at the boundary completed.
    pub fn status(&self) -> GenerationStatus {
        self.boundary.status
    }
    /// Next absolute prediction: zero is prefill, later values are decode.
    pub fn next_prediction(&self) -> u64 {
        self.boundary.prediction
    }
    /// Monotone restore epoch for consumer reconciliation. Never rewound.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Retained terminal outcome, including cancellation.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.boundary.finish_reason
    }

    fn invalid(&self, to: GenerationStatus) -> ExecutionControlError {
        ExecutionControlError::Transition {
            from: self.status(),
            to,
        }
    }

    /// Enters one prediction. Call only after observing remote pause/cancel requests.
    pub fn begin_prediction(&mut self) -> Result<(), ExecutionControlError> {
        if !matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused
        ) {
            return Err(self.invalid(GenerationStatus::Running));
        }
        self.boundary
            .prediction
            .checked_add(1)
            .ok_or(ExecutionControlError::Overflow)?;
        self.boundary.status = GenerationStatus::Running;
        Ok(())
    }

    /// Commits one prediction only after exact native completion, semantic
    /// commitment and associated capture/intervention record delivery succeed.
    pub fn complete_prediction(
        &mut self,
        reason: Option<FinishReason>,
    ) -> Result<(), ExecutionControlError> {
        if self.status() != GenerationStatus::Running {
            return Err(self.invalid(GenerationStatus::Paused));
        }
        self.boundary.prediction = self
            .boundary
            .prediction
            .checked_add(1)
            .ok_or(ExecutionControlError::Overflow)?;
        self.boundary.finish_reason = reason;
        self.boundary.status = match reason {
            Some(FinishReason::Cancelled) => GenerationStatus::Cancelled,
            Some(_) => GenerationStatus::Completed,
            None => GenerationStatus::Paused,
        };
        Ok(())
    }

    /// Completes context or refinement work after settlement and record delivery,
    /// preserving the authoritative committed-token position.
    pub fn complete_progress(&mut self) -> Result<(), ExecutionControlError> {
        if self.status() != GenerationStatus::Running {
            return Err(self.invalid(GenerationStatus::Paused));
        }
        self.boundary.status = GenerationStatus::Paused;
        Ok(())
    }

    /// Pauses an already quiescent session without advancing a prediction or RNG.
    pub fn pause(&mut self) -> Result<(), ExecutionControlError> {
        if !matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused
        ) {
            return Err(self.invalid(GenerationStatus::Paused));
        }
        self.boundary.status = GenerationStatus::Paused;
        Ok(())
    }

    /// Cancels before the next prediction, after native work is known quiescent.
    pub fn cancel(&mut self) -> Result<(), ExecutionControlError> {
        if !matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused
        ) {
            return Err(self.invalid(GenerationStatus::Cancelled));
        }
        self.boundary.status = GenerationStatus::Cancelled;
        self.boundary.finish_reason = Some(FinishReason::Cancelled);
        Ok(())
    }

    /// Completes a cancellation observed after entering Running but before the
    /// ordinary cursor submitted or committed any prediction. Call only after
    /// verifying a quiescent native boundary; this never increments position.
    pub fn cancel_without_prediction(&mut self) -> Result<(), ExecutionControlError> {
        if self.status() != GenerationStatus::Running {
            return Err(self.invalid(GenerationStatus::Cancelled));
        }
        self.boundary.status = GenerationStatus::Cancelled;
        self.boundary.finish_reason = Some(FinishReason::Cancelled);
        Ok(())
    }

    /// Fences generation after an unresolved native or semantic/delivery failure.
    /// Failure does not imply native completion; the existing native owner survives.
    pub fn fail(&mut self) {
        self.boundary.status = GenerationStatus::Failed;
    }

    /// Saves a quiescent initial, paused or normally completed boundary.
    pub fn checkpoint(&self) -> Result<GenerationBoundary, ExecutionControlError> {
        if !matches!(
            self.status(),
            GenerationStatus::Prepared | GenerationStatus::Paused | GenerationStatus::Completed
        ) {
            return Err(self.invalid(GenerationStatus::Paused));
        }
        Ok(self.boundary.clone())
    }

    /// Validates the portable restore transition before native copying begins.
    pub fn validate_restore(&self) -> Result<(), ExecutionControlError> {
        self.checkpoint()?;
        self.epoch
            .checked_add(1)
            .ok_or(ExecutionControlError::Overflow)?;
        Ok(())
    }

    /// Installs the saved boundary after compatibility checks and atomic native
    /// restoration. A completed snapshot remains terminal; an earlier snapshot
    /// can resume an otherwise completed run. Cancellation and failure stay fenced.
    pub fn restore(&mut self, saved: &GenerationBoundary) -> Result<(), ExecutionControlError> {
        self.validate_restore()?;
        self.epoch += 1;
        self.boundary = saved.clone();
        Ok(())
    }

    /// Creates child lifecycle state at the same absolute position with epoch zero.
    /// Native state and immutable admissions must be independently forked/rebound.
    pub fn fork(saved: &GenerationBoundary) -> Self {
        Self {
            boundary: saved.clone(),
            epoch: 0,
        }
    }
}

struct BudgetState {
    limits: SnapshotLimits,
    usage: SnapshotUsage,
}

/// Shared logical reservation owner for retained snapshots, child states and
/// provisional restore copies. It deliberately lives outside rewindable state.
#[derive(Clone)]
pub struct SnapshotBudget(Rc<RefCell<BudgetState>>);

impl SnapshotBudget {
    /// Creates an explicitly bounded resource owner; zero limits disable retention.
    pub fn new(limits: SnapshotLimits) -> Self {
        Self(Rc::new(RefCell::new(BudgetState {
            limits,
            usage: SnapshotUsage::default(),
        })))
    }
    /// Observes retained counts and cumulative copying without native side effects.
    pub fn usage(&self) -> SnapshotUsage {
        self.0.borrow().usage
    }
    /// Reserves known costs before copying or retaining any state. Unknown costs,
    /// overflows and limits fail without changing accounting. After admission,
    /// dropping a failed attempt releases retention but never refunds copying.
    pub fn reserve(
        &self,
        kind: SnapshotResourceKind,
        estimate: Option<SnapshotEstimate>,
    ) -> Result<SnapshotReservation, ExecutionControlError> {
        let estimate = estimate.ok_or(ExecutionControlError::UnknownEstimate)?;
        let mut state = self.0.borrow_mut();
        let add = |a: u64, b: u64| a.checked_add(b).ok_or(ExecutionControlError::Overflow);
        let next = SnapshotUsage {
            snapshots: add(
                state.usage.snapshots,
                u64::from(kind == SnapshotResourceKind::Snapshot),
            )?,
            branches: add(
                state.usage.branches,
                u64::from(kind == SnapshotResourceKind::Branch),
            )?,
            retained_bytes: add(state.usage.retained_bytes, estimate.retained_bytes)?,
            cumulative_copy_bytes: add(state.usage.cumulative_copy_bytes, estimate.copy_bytes)?,
        };
        for (exceeded, name) in [
            (
                next.snapshots > state.limits.max_snapshots,
                "snapshot count",
            ),
            (next.branches > state.limits.max_branches, "branch count"),
            (
                next.retained_bytes > state.limits.retained_bytes,
                "retained bytes",
            ),
            (
                next.cumulative_copy_bytes > state.limits.cumulative_copy_bytes,
                "cumulative copy bytes",
            ),
        ] {
            if exceeded {
                return Err(ExecutionControlError::Limit(name));
            }
        }
        state.usage = next;
        Ok(SnapshotReservation {
            lease: Rc::new(ReservationLease {
                budget: self.clone(),
                kind,
                retained_bytes: Cell::new(estimate.retained_bytes),
            }),
        })
    }
}

/// Retention lease held alongside an opaque snapshot or child state. Cloning the
/// lease is only for handles sharing that same object; copying native state needs
/// another reservation. Final drop releases retained resources, not cumulative work.
#[derive(Clone)]
pub struct SnapshotReservation {
    lease: Rc<ReservationLease>,
}

impl SnapshotReservation {
    /// Provides native work with an opaque share of this retention charge.
    pub fn authority(&self) -> SnapshotRetention {
        SnapshotRetention::from_owner(self.lease.clone())
    }

    /// Logical storage charged while any handle to this exact object is retained.
    pub fn retained_bytes(&self) -> u64 {
        self.lease.retained_bytes.get()
    }

    fn retain_additional(&self, bytes: u64) -> Result<(), ExecutionControlError> {
        let mut state = self.lease.budget.0.borrow_mut();
        let retained = self
            .lease
            .retained_bytes
            .get()
            .checked_add(bytes)
            .ok_or(ExecutionControlError::Overflow)?;
        let total = state
            .usage
            .retained_bytes
            .checked_add(bytes)
            .ok_or(ExecutionControlError::Overflow)?;
        if total > state.limits.retained_bytes {
            return Err(ExecutionControlError::Limit("retained bytes"));
        }
        state.usage.retained_bytes = total;
        self.lease.retained_bytes.set(retained);
        Ok(())
    }
}

/// High-water retention admission for one independently growing region of a child.
///
/// The initial estimate is already included in the supplied reservation. Admit a
/// prospective larger logical value before installing it. Failed admissions leave
/// accounting unchanged; successful admissions remain charged until every native,
/// recovery and host holder of the shared reservation has released it. Ordinary
/// execution growth does not consume the separate snapshot-copy allowance.
#[derive(Clone)]
pub struct SnapshotRetainedGrowth {
    retention: SnapshotReservation,
    admitted: Rc<Cell<u64>>,
}

impl SnapshotRetainedGrowth {
    /// Attaches one region whose initial storage was included in copy admission.
    pub fn new(retention: &SnapshotReservation, initial_bytes: u64) -> Self {
        Self {
            retention: retention.clone(),
            admitted: Rc::new(Cell::new(initial_bytes)),
        }
    }

    /// Shares the lifetime of the budget charge with native recovery.
    pub(crate) fn authority(&self) -> SnapshotRetention {
        self.retention.authority()
    }

    /// Admits a candidate before retaining it as committed child state.
    pub fn admit(&self, bytes: u64) -> Result<(), ExecutionControlError> {
        if bytes > self.admitted.get() {
            self.retention
                .retain_additional(bytes - self.admitted.get())?;
            self.admitted.set(bytes);
        }
        Ok(())
    }
}

struct ReservationLease {
    budget: SnapshotBudget,
    kind: SnapshotResourceKind,
    retained_bytes: Cell<u64>,
}

impl Drop for ReservationLease {
    fn drop(&mut self) {
        let mut state = self.budget.0.borrow_mut();
        state.usage.snapshots -= u64::from(self.kind == SnapshotResourceKind::Snapshot);
        state.usage.branches -= u64::from(self.kind == SnapshotResourceKind::Branch);
        state.usage.retained_bytes -= self.retained_bytes.get();
    }
}

#[cfg(test)]
mod tests;

mod trace;
pub use trace::{TraceBudget, TraceLimits};

/// Complete logical host storage of the supported immutable intervention DTO.
pub fn admitted_intervention_storage_bytes(
    plan: &oi_kit_inference_core::intervention::AdmittedInterventionPlan,
) -> Option<u64> {
    storage::heap_bytes(plan.plan())?
        .checked_add(storage::heap_bytes(plan.points())?)?
        .checked_add(plan.identity().len() as u64)?
        .checked_add(plan.intent_identity().len() as u64)?
        .checked_add(plan.artifact_identity().len() as u64)?
        .checked_add(plan.session_id().len() as u64)?
        .checked_add(std::mem::size_of_val(plan) as u64)
}
