//! Opaque independent state slots for serial ordinary-generation branches.

use super::*;
use crate::text_session_driver::{ErasedTextState, ErasedTextStateAccess};
use oi_kit_inference_core::{execution_control::SnapshotEstimate, BackendFailure};
use std::sync::Arc;

/// Native mechanisms for complete, independently writable ordinary state copies.
/// Unlike rollback checkpoints, these copies must remain stable as any descendant
/// advances. Estimation is side-effect-free; completion stays with the existing
/// backend submission owner, not this portable driver.
pub trait ReplicatedTextSnapshotPrimitives<B>: ReplicatedTextPrimitives<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
{
    /// Known logical cost for copying the exact state. None explicitly means
    /// unknown/unsupported; callers must reserve a known estimate before copying.
    fn estimate_snapshot_state(&self, state: &Self::State) -> Option<SnapshotEstimate>;

    /// Additional retained native storage through the admitted input span.
    /// No allocation, execution, or mutation is permitted during estimation.
    fn estimate_snapshot_growth(
        &self,
        _state: &Self::State,
        _additional_input_tokens: u64,
    ) -> Option<u64> {
        None
    }

    /// Logical allocation and initialization bound for a fresh empty state with
    /// the same selected realization. This includes metadata and fixed storage;
    /// it must not be inferred solely from currently populated cache tensors.
    fn estimate_reset_state(&self, _state: &Self::State) -> Option<SnapshotEstimate> {
        None
    }

    /// Copies every native state component and completes its native work,
    /// preserving geometry and positions before distributed preparation agreement.
    /// Mutable storage must be isolated. On error the source remains unchanged;
    /// all unresolved native resources stay with the existing recovery owner.
    fn copy_snapshot_state(
        &mut self,
        state: &Self::State,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<Self::State, Self::Error>;
}

/// Portable snapshot support for a typed text session.
pub trait ReplicatedTextSnapshotMechanisms<A, B>:
    ReplicatedTextSessionMechanisms<A, B> + ReplicatedTextSnapshotPrimitives<B>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    A: LayeredArchitecture<B, Self::State>,
{
}

impl<A, B, N> ReplicatedTextSnapshotMechanisms<A, B> for N
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    A: LayeredArchitecture<B, N::State>,
    N: ReplicatedTextSessionMechanisms<A, B> + ReplicatedTextSnapshotPrimitives<B>,
{
}

/// Native state plus complete portable execution metadata. This is an opaque
/// in-process slot, not a serialized snapshot or a complete generation snapshot.
/// Slots share an exact executable owner and can be exchanged serially while
/// keeping weights resident. Copying a slot requires the native copy mechanism.
pub struct ReplicatedTextControlState<S> {
    owner: Arc<()>,
    state: S,
    prompt_input_identity: Option<PreparedInputCacheIdentity>,
    local_token_prefix: Option<oi_kit_inference_core::cache::PromptCacheTokenDigest>,
}

impl<A, B, M, D> ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSnapshotMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    A::Error: std::fmt::Display,
    M::PolicyError: std::fmt::Display,
    M::Error: std::fmt::Display,
{
    /// Estimates an independent copy of the currently installed state, without
    /// allocating native storage, submitting work, evaluating or resetting state.
    pub fn estimate_control_state(&self) -> Option<SnapshotEstimate> {
        self.estimate_control_state_parts(
            &self.state,
            self.committed_prompt_input_identity.as_ref(),
        )
    }

    /// Prices a provisional empty state for an enclosing parameter transaction.
    /// The installed state is retained by exchange, without copying its tensors.
    pub fn estimate_parameter_reset_state(&self) -> Option<SnapshotEstimate> {
        let native = self.mechanisms.estimate_reset_state(&self.state)?;
        let metadata = std::mem::size_of::<ReplicatedTextControlState<()>>() as u64;
        Some(SnapshotEstimate {
            retained_bytes: native.retained_bytes.checked_add(metadata)?,
            copy_bytes: native.copy_bytes.checked_add(metadata)?,
        })
    }

    /// Prepares an empty state without changing installed state or doing a
    /// collective exchange. The enclosing parameter coordinator owns admission,
    /// preparation agreement, publication, rollback and terminal fencing.
    /// Call only after reserving `estimate_parameter_reset_state`.
    pub fn prepare_parameter_reset_state(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        ReplicatedTextControlState<M::State>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        let state = match self.selected_state.state() {
            Some(selected) => realize_live_state(
                &mut self.mechanisms,
                selected,
                self.prompt_cache_identity.as_ref(),
                context,
            )
            .map_err(ReplicatedTextSessionError::Mechanism)?,
            None => self.mechanisms.realize_stateless_state().ok_or_else(|| {
                ReplicatedTextSessionError::Contract(
                    "mechanism cannot realize a stateless parameter reset".into(),
                )
            })?,
        };
        self.validate_control_geometry(&state)?;
        Ok(ReplicatedTextControlState {
            owner: Arc::clone(&self.control_identity),
            state,
            prompt_input_identity: None,
            local_token_prefix: Some(Default::default()),
        })
    }

    /// Exchanges complete state under an enclosing parameter transaction, with
    /// no nested collective or tensor copy. A second exchange restores the exact
    /// original cache and prompt identity. Commit epochs are never rewound.
    /// Invalidate snapshots only after every peer confirms publication.
    pub fn exchange_parameter_reset_state(
        &mut self,
        slot: &mut ReplicatedTextControlState<M::State>,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.validate_control_state(slot)?;
        std::mem::swap(&mut self.state, &mut slot.state);
        std::mem::swap(&mut self.local_token_prefix, &mut slot.local_token_prefix);
        std::mem::swap(
            &mut self.committed_prompt_input_identity,
            &mut slot.prompt_input_identity,
        );
        Ok(())
    }

    /// Estimates another independent copy of an existing compatible slot.
    pub fn estimate_control_state_copy(
        &self,
        saved: &ReplicatedTextControlState<M::State>,
    ) -> Result<
        Option<SnapshotEstimate>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.validate_control_state(saved)?;
        Ok(self.estimate_control_state_parts(&saved.state, saved.prompt_input_identity.as_ref()))
    }

    /// Estimates future storage from a compatible saved slot. Architecture
    /// geometry remains in the typed state; native mechanisms price its storage.
    pub fn estimate_control_state_growth(
        &self,
        saved: &ReplicatedTextControlState<M::State>,
        additional_input_tokens: u64,
    ) -> Result<Option<u64>, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.validate_control_state(saved)?;
        Ok(self
            .mechanisms
            .estimate_snapshot_growth(&saved.state, additional_input_tokens))
    }

    /// Bounds growth of the installed state without copying or advancing it.
    pub fn estimate_installed_control_state_growth(
        &self,
        additional_input_tokens: u64,
    ) -> Option<u64> {
        self.mechanisms
            .estimate_snapshot_growth(&self.state, additional_input_tokens)
    }

    fn estimate_control_state_parts(
        &self,
        state: &M::State,
        input: Option<&PreparedInputCacheIdentity>,
    ) -> Option<SnapshotEstimate> {
        let native = self.mechanisms.estimate_snapshot_state(state)?;
        let metadata = u64::try_from(std::mem::size_of::<ReplicatedTextControlState<()>>())
            .ok()?
            .checked_add(match input {
                Some(input) => input.logical_metadata_bytes()?,
                None => 0,
            })?;
        Some(SnapshotEstimate {
            retained_bytes: native.retained_bytes.checked_add(metadata)?,
            copy_bytes: native.copy_bytes.checked_add(metadata)?,
        })
    }

    /// Copies the installed state after the caller reserves its estimated costs.
    /// Native completion must be established before exposing the returned slot.
    pub fn capture_control_state(
        &mut self,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        ReplicatedTextControlState<M::State>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        self.ensure_commit_resolved()?;
        let provisional = self
            .mechanisms
            .copy_snapshot_state(&self.state, context)
            .map_err(ReplicatedTextSessionError::Mechanism)
            .and_then(|state| {
                self.validate_control_geometry(&state)?;
                Ok(state)
            });
        let state = self.agree_control_preparation(
            provisional,
            crate::DistributedExecutionPhase::ControlCapturePreparation,
            context,
        )?;
        Ok(ReplicatedTextControlState {
            owner: Arc::clone(&self.control_identity),
            state,
            prompt_input_identity: self.committed_prompt_input_identity.clone(),
            local_token_prefix: self.local_token_prefix.clone(),
        })
    }

    /// Makes a reusable snapshot or child state from an existing saved slot,
    /// without replaying input, loading weights or changing the installed state.
    pub fn copy_control_state(
        &mut self,
        saved: &ReplicatedTextControlState<M::State>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<
        ReplicatedTextControlState<M::State>,
        ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>,
    > {
        let provisional = self.validate_control_state(saved).and_then(|()| {
            let state = self
                .mechanisms
                .copy_snapshot_state(&saved.state, context)
                .map_err(ReplicatedTextSessionError::Mechanism)?;
            self.validate_control_geometry(&state)?;
            Ok(state)
        });
        let state = self.agree_control_preparation(
            provisional,
            crate::DistributedExecutionPhase::ControlCopyPreparation,
            context,
        )?;
        Ok(ReplicatedTextControlState {
            owner: Arc::clone(&self.control_identity),
            state,
            prompt_input_identity: saved.prompt_input_identity.clone(),
            local_token_prefix: saved.local_token_prefix.clone(),
        })
    }

    /// Distributed callers advance the same operation and branch on every rank.
    /// All provisional copies finish before publication; failure leaves installed
    /// state untouched and fences the distributed session through its shared owner.
    fn agree_control_preparation<T>(
        &mut self,
        provisional: Result<T, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>>,
        phase: crate::DistributedExecutionPhase,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<T, ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        self.require_cache_control_agreement()?;
        if !D::PARTITIONED_SESSION {
            return provisional;
        }
        let agreement = self.agree_cache_control_phase(phase, provisional.is_ok(), context);
        match (provisional, agreement) {
            (Ok(value), Ok(true)) => Ok(value),
            (Ok(_), Ok(false)) => self.fence_remote_cache_control_failure(phase),
            (Ok(_), Err(error)) => Err(error),
            (Err(error), _) => {
                self.control_fence = Some(phase);
                Err(error)
            }
        }
    }

    fn validate_control_geometry(
        &self,
        state: &M::State,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        match self.selected_state.state() {
            Some(selected) => validate_realized_state(state, selected),
            None if state.optional_layout().is_none() => Ok(()),
            None => Err(ReplicatedTextSessionError::Contract(
                "stateless control contains mutable state geometry".into(),
            )),
        }
    }

    /// Exact executable identity and geometry checks performed before mutation.
    pub fn validate_control_state(
        &self,
        saved: &ReplicatedTextControlState<M::State>,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        self.ensure_commit_resolved()?;
        if !Arc::ptr_eq(&self.control_identity, &saved.owner) {
            return Err(ReplicatedTextSessionError::Contract(
                "control state belongs to a different executable".into(),
            ));
        }
        self.validate_control_geometry(&saved.state)
    }

    /// Atomically exchanges complete state at an already completed boundary.
    /// The old installed state is returned in `slot`; no array data is copied.
    /// This supports serial branch switching under one native completion owner.
    pub fn exchange_control_state(
        &mut self,
        slot: &mut ReplicatedTextControlState<M::State>,
        context: &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<(), ReplicatedTextSessionError<A::Error, M::PolicyError, M::Error>> {
        let validation = self.validate_control_state(slot);
        self.agree_control_preparation(
            validation,
            crate::DistributedExecutionPhase::ControlExchangePreparation,
            context,
        )?;
        std::mem::swap(&mut self.state, &mut slot.state);
        std::mem::swap(&mut self.local_token_prefix, &mut slot.local_token_prefix);
        std::mem::swap(
            &mut self.committed_prompt_input_identity,
            &mut slot.prompt_input_identity,
        );
        // Commit epochs and outcomes belong to the live submission owner. A
        // branch switch must never reuse a completed transaction identity.
        Ok(())
    }
}

impl<A, B, M, D> ErasedTextStateAccess<<B::Tensor as Tensor>::Context>
    for ReplicatedTextSession<A, B, M, D>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    M: ReplicatedTextSnapshotMechanisms<A, B>,
    A: LayeredArchitecture<B, M::State>,
    D: ReplicatedTextExecutionStrategy<A, B, M::State, M::ResidentPolicy, M::BoundedPolicy>,
    M::State: 'static,
    M::PolicyError: std::error::Error + Send + Sync + 'static,
    M::Error: std::error::Error + Send + Sync + 'static,
{
    fn support(
        &self,
        embedded_prediction: bool,
    ) -> oi_kit_inference_core::execution_control::ControlSupport {
        use oi_kit_inference_core::execution_control::ControlSupport;
        let reason = if D::PARTITIONED_SESSION && !D::DISTRIBUTED_PHASE_AGREEMENT {
            "partitioned state copies require bounded all-rank preparation agreement"
        } else if embedded_prediction {
            "native text snapshots do not support selected speculative execution"
        } else if self.estimate_control_state().is_none() {
            "native state isolation or a complete storage estimate is unavailable"
        } else {
            return ControlSupport::Supported;
        };
        ControlSupport::Unsupported {
            reason: reason.into(),
        }
    }

    fn estimate_copy(
        &self,
        saved: Option<&ErasedTextState>,
    ) -> Result<Option<SnapshotEstimate>, BackendFailure> {
        match saved {
            Some(saved) => self
                .estimate_control_state_copy(saved.typed()?)
                .map_err(BackendFailure::from_error),
            None => Ok(self.estimate_control_state()),
        }
    }

    fn estimate_growth(
        &self,
        saved: &ErasedTextState,
        additional: u64,
    ) -> Result<Option<u64>, BackendFailure> {
        self.estimate_control_state_growth(saved.typed()?, additional)
            .map_err(BackendFailure::from_error)
    }

    fn estimate_installed_growth(&self, additional: u64) -> Option<u64> {
        self.estimate_installed_control_state_growth(additional)
    }

    fn save(
        &mut self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ErasedTextState, BackendFailure> {
        self.capture_control_state(context)
            .map(ErasedTextState::new)
            .map_err(BackendFailure::from_error)
    }

    fn copy(
        &mut self,
        saved: &ErasedTextState,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ErasedTextState, BackendFailure> {
        self.copy_control_state(saved.typed()?, context)
            .map(ErasedTextState::new)
            .map_err(BackendFailure::from_error)
    }

    fn validate(&self, saved: &ErasedTextState) -> Result<(), BackendFailure> {
        self.validate_control_state(saved.typed()?)
            .map_err(BackendFailure::from_error)
    }

    fn exchange(
        &mut self,
        saved: &mut ErasedTextState,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), BackendFailure> {
        self.exchange_control_state(saved.typed_mut()?, context)
            .map_err(BackendFailure::from_error)
    }
    fn estimate_parameter_reset(&self) -> Option<SnapshotEstimate> {
        self.estimate_parameter_reset_state()
            .and_then(ErasedTextState::include_slot_cost)
    }

    fn prepare_parameter_reset(
        &mut self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ErasedTextState, BackendFailure> {
        self.prepare_parameter_reset_state(context)
            .map(ErasedTextState::new)
            .map_err(BackendFailure::from_error)
    }

    fn exchange_parameter_reset(
        &mut self,
        saved: &mut ErasedTextState,
    ) -> Result<(), BackendFailure> {
        self.exchange_parameter_reset_state(saved.typed_mut()?)
            .map_err(BackendFailure::from_error)
    }

    fn invalidate_parameter_snapshots(&mut self) {
        ReplicatedTextSession::invalidate_parameter_snapshots(self);
    }
}
