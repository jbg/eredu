//! Coupled VoiceChat state over one caller-owned neural transaction.
//!
//! Backbone and TTS caches share a single transaction owner. Their mutable
//! storage is branched by that owner, never by cloning native cache handles.
//! Input, speech and retained audio use the component APIs' immutable tensor
//! predecessors; component execution replaces them with candidate successors.

use oi_kit_inference_codec::ear_decoder::DecoderState;
use oi_kit_inference_core::scheduler::SemanticStateTransaction;
use oi_kit_inference_core::{execution_control::SnapshotEstimate, BackendFailure};
use oi_kit_inference_nn::{RetainedTensorRoots, Tensor};
use oi_kit_inference_runtime::execution_control::{
    snapshot_value_estimate, ForkStateEstimate, IsolatedStateCopy, IsolatedStateFork,
    SnapshotReservation, SnapshotValue,
};
use oi_kit_inference_runtime::StateLayout;

use super::{
    channel_decision::FeedbackTokens, input::InputState, perception::PerceptionState,
    speech::SpeechState,
};

/// Host-only feedback correction on an unpublished conversational candidate.
/// The enclosing semantic owner applies this only when an interruption commits;
/// neural caches, speech-code carry, RNG and component positions are retained.
pub trait InterruptionFeedback {
    /// Replaces the next backbone feedback with the released stopped-agent and
    /// quiet-function controls without appending a model position.
    fn reset_interruption_feedback(&mut self);
}

impl<T: Tensor, N, C, K> InterruptionFeedback for StateBranch<T, N, C, K> {
    fn reset_interruption_feedback(&mut self) {
        self.feedback = FeedbackTokens::new(
            super::channels::TEXT_EOS_ID as u32,
            super::channels::TEXT_PAD_ID as u32,
        )
        .expect("released interruption controls are valid");
    }
}

impl<M, Q, P, R, C> InterruptionFeedback
    for oi_kit_inference_runtime::RealtimeGenerationBranch<
        M,
        Q,
        P,
        super::agent_sampling::AgentSampler,
        R,
        C,
    >
where
    M: InterruptionFeedback,
    Q: oi_kit_inference_runtime::RealtimeScheduleState,
{
    fn reset_interruption_feedback(&mut self) {
        self.model_state_mut().reset_interruption_feedback();
        if let Some(sampler) = self.samplers_mut().first_mut() {
            sampler.reset_last_effective_for_interruption();
        }
    }
}

/// Bounded projected features awaiting their first backbone invocation.
#[derive(Debug, thiserror::Error)]
pub enum PendingAudioError {
    /// Keeping another frame would exceed the admitted source-audio bound.
    #[error("VoiceChat pending audio requires {required} frames, capacity is {capacity}")]
    Capacity {
        /// Number of frames after the requested append.
        required: u64,
        /// Admitted maximum number of source frames.
        capacity: u64,
    },
    /// Host storage for an immutable projected-frame handle could not be reserved.
    #[error("cannot reserve VoiceChat pending audio: {0}")]
    Allocation(#[source] std::collections::TryReserveError),
    /// No projected frame remains to replay.
    #[error("VoiceChat has no pending projected audio")]
    Empty,
}

/// Invalid cold geometry for the two coupled neural cache families.
#[derive(Debug, thiserror::Error)]
pub enum NeuralStateGeometryError {
    /// The bidirectional character encoder has no persistent causal cache.
    #[error("VoiceChat persistent TTS state requires the causal generator configuration")]
    NonCausalTts,
    /// Selected Nemotron state differs from the retained architecture.
    #[error("selected VoiceChat backbone state layout differs from retained geometry")]
    BackboneLayout,
    /// Selected TTS state differs from the retained architecture.
    #[error("selected VoiceChat TTS state layout differs from retained geometry")]
    TtsLayout,
}

/// Cold rejection of a requested VoiceChat state realization.
#[derive(Debug, thiserror::Error)]
pub enum VoiceChatStateSelectionError {
    /// The architecture's state profile is invalid.
    #[error(transparent)]
    Contract(#[from] oi_kit_inference_runtime::ReplicatedTextContractError),
    /// Native support facts cannot realize the profile.
    #[error(transparent)]
    Selection(#[from] oi_kit_inference_runtime::ReplicatedTextSelectionError),
}

/// Architecture-owned neural state geometry, independent of storage policy.
///
/// Nemotron processes one conversation lane. TTS classifier-free guidance uses
/// two batch rows in each cache, preserving conditioned and unconditioned state.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct NeuralStateGeometry {
    backbone: StateLayout,
    tts: StateLayout,
}

impl NeuralStateGeometry {
    /// Projects state from the retained backbone and causal speech declarations.
    pub fn new(
        backbone: &crate::nemotron_h::Declaration,
        tts: &super::tts_transformer_specs::TransformerDeclaration,
    ) -> Result<Self, NeuralStateGeometryError> {
        if !tts.config().geometry().causal {
            return Err(NeuralStateGeometryError::NonCausalTts);
        }
        Ok(Self {
            backbone: backbone.definition().state_layout().clone(),
            tts: tts.definition().state_layout().clone(),
        })
    }

    /// Complete Nemotron attention, convolution and recurrent state geometry.
    pub fn backbone_layout(&self) -> &StateLayout {
        &self.backbone
    }

    /// Complete causal TTS attention geometry, including each sliding window.
    pub fn tts_layout(&self) -> &StateLayout {
        &self.tts
    }

    /// Declares the two independently selected cache profiles in graph order.
    fn state_requirements(
        &self,
    ) -> Result<
        [oi_kit_inference_runtime::StateRealizationRequirements; 2],
        oi_kit_inference_runtime::ReplicatedTextContractError,
    > {
        use oi_kit_inference_core::checkpoint::TensorDtype;
        use oi_kit_inference_runtime::{ReplicatedTextStateAccess, StateRealizationRequirements};
        Ok([
            StateRealizationRequirements::new(
                self.backbone.clone(),
                ReplicatedTextStateAccess::AttentionWithFixed,
                Some(TensorDtype::F32),
                Vec::new(),
            )?,
            StateRealizationRequirements::new(
                self.tts.clone(),
                ReplicatedTextStateAccess::KeyValue,
                Some(TensorDtype::F32),
                Vec::new(),
            )?,
        ])
    }

    /// Selects the backbone and TTS state from exact backend facts before binding.
    pub fn select_state_realizations(
        &self,
        policy: &oi_kit_inference_runtime::CacheResidencyPolicy,
        support: &impl oi_kit_inference_runtime::ReplicatedTextMechanismSupport,
    ) -> Result<[oi_kit_inference_runtime::SelectedStateRealization; 2], VoiceChatStateSelectionError>
    {
        use oi_kit_inference_runtime::{
            select_state_realization, synthesize_state_capabilities, LayerWeightResidency,
            ReplicatedTextSelectionRequest,
        };
        let [backbone, tts] = self.state_requirements()?;
        let request = ReplicatedTextSelectionRequest::new(
            LayerWeightResidency::FullyResident,
            policy.clone(),
        )
        .with_session(oi_kit_inference_core::SessionCapabilities::new(
            true, true, true,
        ))
        .with_exact_completion(true);
        let select = |requirements: &oi_kit_inference_runtime::StateRealizationRequirements| {
            let capabilities =
                synthesize_state_capabilities(requirements, request.state(), support);
            select_state_realization(requirements, &request, &capabilities)
        };
        Ok([select(&backbone)?, select(&tts)?])
    }

    /// Number of conversation rows in each Nemotron cache tensor.
    pub const fn backbone_batch_size(&self) -> usize {
        1
    }

    /// Conditioned and unconditioned rows in each classifier-free guidance cache.
    pub const fn tts_batch_size(&self) -> usize {
        2
    }

    /// Rejects mismatched selected layouts before any native cache allocation.
    pub fn validate_layouts(
        &self,
        backbone: &StateLayout,
        tts: &StateLayout,
    ) -> Result<(), NeuralStateGeometryError> {
        if backbone != &self.backbone {
            return Err(NeuralStateGeometryError::BackboneLayout);
        }
        if tts != &self.tts {
            return Err(NeuralStateGeometryError::TtsLayout);
        }
        Ok(())
    }
}

/// Canonical component state retained by the shared realtime generation owner.
/// Native completion is established by that owner before commit or discard.
pub struct State<T: Tensor, N, C = PerceptionState<T>, K = DecoderState<T>> {
    neural: N,
    input: InputState<T, C>,
    speech: Option<SpeechState<T, K>>,
    retained_audio: Option<T>,
    pending_audio: Vec<T>,
    pending_audio_replaying: bool,
    feedback: FeedbackTokens,
}

/// Unpublished component candidates retained together until exact completion.
pub struct StateBranch<T: Tensor, N, C = PerceptionState<T>, K = DecoderState<T>> {
    started: bool,
    /// One joint owner of backbone and TTS cache candidates.
    pub neural: N,
    /// Host PCM carry, perception caches and RNNT hypotheses.
    pub input: InputState<T, C>,
    /// Speech feedback and the selected local codec carry; absent before prefill.
    pub speech: Option<SpeechState<T, K>>,
    /// Most recently consumed projected perception frame.
    pub retained_audio: Option<T>,
    /// Ordered perception frames not yet consumed by the language backbone.
    pending_audio: Vec<T>,
    pending_audio_replaying: bool,
    /// Effective previous agent and function tokens.
    pub feedback: FeedbackTokens,
}

impl<T: Tensor, N, C, K> StateBranch<T, N, C, K> {
    /// Borrows all component roots, including carry independent of visible output.
    /// The native submission owner must additionally retain and complete the
    /// joint `neural` cache roots; this traversal deliberately excludes them.
    pub fn visit_component_tensors<'a>(&'a self, visitor: &mut dyn FnMut(&'a T))
    where
        C: RetainedTensorRoots<T>,
        K: RetainedTensorRoots<T>,
    {
        self.input.visit_retained_tensors(visitor);
        if let Some(speech) = &self.speech {
            speech.visit_retained_tensors(visitor);
        }
        if let Some(audio) = &self.retained_audio {
            visitor(audio);
        }
        for audio in &self.pending_audio {
            visitor(audio);
        }
    }

    /// Number of perception frames awaiting their first backbone invocation.
    pub fn pending_audio_frames(&self) -> usize {
        self.pending_audio.len()
    }

    /// Whether this retained batch has already consumed its interruption feedback.
    pub fn pending_audio_replaying(&self) -> bool {
        self.pending_audio_replaying
    }

    /// Retains one immutable projected frame without admitting unbounded carry.
    /// The caller supplies the same maximum source-frame count as the schedule.
    pub fn retain_pending_audio(
        &mut self,
        audio: T,
        capacity: u64,
    ) -> Result<(), PendingAudioError> {
        let required = (self.pending_audio.len() as u64).saturating_add(1);
        if required > capacity {
            return Err(PendingAudioError::Capacity { required, capacity });
        }
        self.pending_audio
            .try_reserve_exact(1)
            .map_err(PendingAudioError::Allocation)?;
        self.pending_audio.push(audio);
        self.pending_audio_replaying = false;
        Ok(())
    }

    /// Marks this candidate as replaying the retained batch.
    /// Returns `true` only for its first replay, when interruption feedback must
    /// replace the previous tool-channel feedback before the backbone advances.
    pub fn begin_pending_audio_replay(&mut self) -> bool {
        if self.pending_audio_replaying || self.pending_audio.is_empty() {
            return false;
        }
        self.pending_audio_replaying = true;
        true
    }

    /// Takes the oldest unheard frame on this unpublished candidate only.
    /// Discarding the branch leaves the canonical queue unchanged.
    pub fn replay_pending_audio(&mut self) -> Result<T, PendingAudioError> {
        if self.pending_audio.is_empty() {
            return Err(PendingAudioError::Empty);
        }
        Ok(self.pending_audio.remove(0))
    }

    /// Releases perception carry after a normal return from tool work.
    pub fn clear_pending_audio(&mut self) {
        self.pending_audio = Vec::new();
        self.pending_audio_replaying = false;
    }

    /// Claims this candidate for exactly one coupled neural invocation.
    /// Call after preflight; a failed invocation retains partially advanced
    /// caches and must be discarded through its completion owner, never retried.
    /// Returns `false` without changing state when execution already started.
    pub fn begin_execution(&mut self) -> bool {
        if self.started {
            return false;
        }
        self.started = true;
        true
    }
}

impl<T: Tensor, N, C, K> State<T, N, C, K> {
    /// Borrows all retained component roots, excluding the separately owned
    /// joint neural caches. Traversal never evaluates or synchronizes tensors.
    pub fn visit_component_tensors<'a>(&'a self, visitor: &mut dyn FnMut(&'a T))
    where
        C: RetainedTensorRoots<T>,
        K: RetainedTensorRoots<T>,
    {
        self.input.visit_retained_tensors(visitor);
        if let Some(speech) = &self.speech {
            speech.visit_retained_tensors(visitor);
        }
        if let Some(audio) = &self.retained_audio {
            visitor(audio);
        }
        for audio in &self.pending_audio {
            visitor(audio);
        }
    }

    /// Creates cold component state; startup speech preparation is transactional.
    /// The caller supplies admitted initial feedback IDs and empty neural caches.
    pub fn new(input: InputState<T, C>, neural: N, feedback: FeedbackTokens) -> Self {
        Self {
            neural,
            input,
            speech: None,
            retained_audio: None,
            pending_audio: Vec::new(),
            pending_audio_replaying: false,
            feedback,
        }
    }

    /// Joint canonical neural owner, available for read-only accounting.
    pub fn neural(&self) -> &N {
        &self.neural
    }

    /// Canonical input carry and neural input caches.
    pub fn input(&self) -> &InputState<T, C> {
        &self.input
    }

    /// Admits or finishes host PCM when the enclosing session allows mutation.
    /// The session serializes this access with outstanding component branches.
    pub fn input_mut(&mut self) -> &mut InputState<T, C> {
        &mut self.input
    }

    /// Canonical speech feedback and codec carry.
    pub fn speech(&self) -> Option<&SpeechState<T, K>> {
        self.speech.as_ref()
    }

    /// Most recently committed projected perception frame.
    pub fn retained_audio(&self) -> Option<&T> {
        self.retained_audio.as_ref()
    }

    /// Number of perception frames awaiting their first backbone invocation.
    pub fn pending_audio_frames(&self) -> usize {
        self.pending_audio.len()
    }

    /// Effective previous channel tokens at the committed boundary.
    pub fn feedback(&self) -> FeedbackTokens {
        self.feedback
    }
}

impl<T: Tensor, N: SemanticStateTransaction, C: Clone, K: Clone> SemanticStateTransaction
    for State<T, N, C, K>
{
    type Branch = StateBranch<T, N::Branch, C, K>;
    type Error = N::Error;

    fn branch(&self) -> Result<Self::Branch, Self::Error> {
        Ok(StateBranch {
            started: false,
            neural: self.neural.branch()?,
            input: self.input.clone(),
            speech: self.speech.clone(),
            retained_audio: self.retained_audio.clone(),
            pending_audio: self.pending_audio.clone(),
            pending_audio_replaying: self.pending_audio_replaying,
            feedback: self.feedback,
        })
    }

    fn commit_branch(&mut self, branch: Self::Branch) -> Result<(), Self::Error> {
        // There is exactly one fallible commit. Its owner validates and adopts
        // both neural cache families atomically; only then can host/immutable
        // component candidates replace the canonical boundary.
        self.neural.commit_branch(branch.neural)?;
        self.input = branch.input;
        self.speech = branch.speech;
        self.retained_audio = branch.retained_audio;
        self.pending_audio = branch.pending_audio;
        self.pending_audio_replaying = branch.pending_audio_replaying;
        self.feedback = branch.feedback;
        Ok(())
    }

    fn discard_branch(branch: Self::Branch) -> Result<(), Self::Error> {
        N::discard_branch(branch.neural)
    }

    fn permits_parallel_branches(&self) -> bool {
        self.neural.permits_parallel_branches()
    }
}

impl<
        T: Tensor + SnapshotValue,
        N: IsolatedStateCopy,
        C: Clone + SnapshotValue,
        K: Clone + SnapshotValue,
    > IsolatedStateCopy for State<T, N, C, K>
{
    type Error = BackendFailure;

    fn estimate_isolated_copy(&self) -> Result<SnapshotEstimate, Self::Error> {
        snapshot_value_estimate::<Self>([
            self.neural
                .estimate_isolated_copy()
                .map_err(BackendFailure::from_error),
            self.input.estimate_snapshot_value(),
            self.speech.estimate_snapshot_value(),
            self.retained_audio.estimate_snapshot_value(),
            self.pending_audio.estimate_snapshot_value(),
        ])
    }
    fn copy_isolated(&self, retention: &SnapshotReservation) -> Result<Self, Self::Error> {
        self.copy_components(retention, |neural| neural.copy_isolated(retention))
    }
    fn validate_isolated_restore(&self, saved: &Self) -> Result<(), Self::Error> {
        self.neural
            .validate_isolated_restore(&saved.neural)
            .map_err(BackendFailure::from_error)
    }
    fn restore_isolated(&mut self, saved: Self) -> Result<(), Self::Error> {
        self.validate_isolated_restore(&saved)?;
        self.neural
            .restore_isolated(saved.neural)
            .map_err(BackendFailure::from_error)?;
        self.input = saved.input;
        self.speech = saved.speech;
        self.retained_audio = saved.retained_audio;
        self.pending_audio = saved.pending_audio;
        self.pending_audio_replaying = saved.pending_audio_replaying;
        self.feedback = saved.feedback;
        Ok(())
    }
}

impl<
        T: Tensor + SnapshotValue,
        N: IsolatedStateCopy,
        C: Clone + SnapshotValue,
        K: Clone + SnapshotValue,
    > State<T, N, C, K>
{
    fn copy_components(
        &self,
        retention: &SnapshotReservation,
        copy_neural: impl FnOnce(&N) -> Result<N, N::Error>,
    ) -> Result<Self, BackendFailure> {
        // All component copies complete before their result can be installed.
        // Neural copying retains the same lease on any unresolved failure.
        let authority = retention.authority();
        let input = self.input.copy_snapshot_value(&authority)?;
        let speech = self.speech.copy_snapshot_value(&authority)?;
        let retained_audio = self.retained_audio.copy_snapshot_value(&authority)?;
        let pending_audio = self.pending_audio.copy_snapshot_value(&authority)?;
        let neural = copy_neural(&self.neural).map_err(BackendFailure::from_error)?;
        Ok(Self {
            neural,
            input,
            speech,
            retained_audio,
            pending_audio,
            pending_audio_replaying: self.pending_audio_replaying,
            feedback: self.feedback,
        })
    }
}

impl<
        T: Tensor + SnapshotValue,
        N: IsolatedStateFork,
        C: Clone + SnapshotValue,
        K: Clone + SnapshotValue,
    > IsolatedStateFork for State<T, N, C, K>
{
    fn fork_isolated(&self, retention: &SnapshotReservation) -> Result<Self, Self::Error> {
        self.copy_components(retention, |neural| neural.fork_isolated(retention))
    }
}

impl<
        T: Tensor + SnapshotValue,
        N: ForkStateEstimate,
        C: Clone + SnapshotValue,
        K: Clone + SnapshotValue,
    > ForkStateEstimate for State<T, N, C, K>
{
    fn estimate_fork_branch(branch: &Self::Branch) -> Result<u64, BackendFailure> {
        let neural = N::estimate_fork_branch(&branch.neural)?;
        Ok(snapshot_value_estimate::<Self>([
            Ok(SnapshotEstimate {
                retained_bytes: neural,
                copy_bytes: 0,
            }),
            branch.input.estimate_snapshot_value(),
            branch.speech.estimate_snapshot_value(),
            branch.retained_audio.estimate_snapshot_value(),
            branch.pending_audio.estimate_snapshot_value(),
        ])?
        .retained_bytes)
    }
}
