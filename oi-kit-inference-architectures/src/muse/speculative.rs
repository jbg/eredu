//! Muse family bindings for the shared external-assistant executor.

use oi_kit_inference_runtime::speculative::{
    ConditionedAssistant, ExternalAssistantCacheCheckpoint, ExternalAssistantExecutionMechanisms,
    ExternalAssistantTarget, ExternalAssistantTensorPlacement, ExternalAssistantTransfer,
    ExternalPredictionTargetCapture, InstalledAssistantFor,
    EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH,
};

use super::{
    assistant::integration::{MuseAssistantConfig, MuseAssistantProposal},
    DFlashContext,
};
use crate::external_assistant::MuseAssistantArchitecture;

impl<M: ExternalAssistantExecutionMechanisms> ConditionedAssistant<M>
    for MuseAssistantArchitecture
{
    type TargetCapture = Vec<M::Tensor>;
    type TargetState = ExternalTargetState<M::Tensor>;
    type DraftState = ExternalDraftState<M::Tensor, MuseAssistantProposal<M::Tensor>>;

    fn max_proposals(assistant: &InstalledAssistantFor<M, MuseAssistantArchitecture>) -> usize {
        assistant.config.proposal_capacity()
    }

    fn empty_input() -> M::Error {
        M::error("Muse assistant input is empty".into())
    }

    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
    ) -> Result<Self::TargetCapture, M::Error> {
        let ExternalPredictionTargetCapture::OrderedLayerOutputs { mut target_states } = capture
        else {
            return Err(M::error(
                "Muse target returned a different assistant capture".into(),
            ));
        };
        if paths.len() != target_states.len() {
            return Err(M::error(format!(
                "Muse target capture path count {} differs from state count {}",
                paths.len(),
                target_states.len()
            )));
        }
        for (path, state) in paths.iter().copied().zip(&mut target_states) {
            *state = assistant.observers.observe_tensor(path, state)?;
        }
        Ok(target_states)
    }

    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor> {
        capture.iter()
    }

    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error> {
        let captures = capture
            .iter()
            .map(M::sequence_len)
            .collect::<Result<Vec<_>, _>>()?;
        if logits != expected || captures.iter().any(|&capture| capture != expected) {
            return Err(M::error(format!(
                "Muse target output lengths disagree: expected={expected}, logits={logits}, captures={captures:?}"
            )));
        }
        Ok(())
    }

    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor> {
        std::iter::once(logits)
            .chain(capture.iter())
            .chain(std::iter::once(inputs))
    }

    fn validate_commit(
        draft: &Self::DraftState,
        checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        accepted: usize,
        available: usize,
    ) -> Result<(), M::Error> {
        let frontier = checkpoint.frontier().map_err(M::error)?;
        if accepted > available
            || draft.cache_len != frontier
            || draft.draft_context.end != frontier
        {
            return Err(M::error(
                "Muse assistant verification/checkpoint state mismatch".into(),
            ));
        }
        Ok(())
    }

    fn committed_state(
        assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        draft: Option<Self::DraftState>,
        frontier: i32,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        let pending_context = retained
            .map(|(capture, _)| {
                let assembled = assistant
                    .module
                    .assemble_target_states(
                        capture,
                        M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
                    )
                    .map_err(M::neural_error)?;
                M::sequence_suffix(&assembled, assistant.config.sliding_window(), context)
            })
            .transpose()?;
        Ok(ExternalTargetState {
            pending_context,
            draft_context: draft.map(|draft| draft.draft_context),
            cache_len: frontier,
        })
    }

    fn begin_proposal(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        last_token: u32,
        proposal_capacity: usize,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error> {
        let maximum = assistant.config.proposal_capacity();
        if proposal_capacity > maximum {
            return Err(invalid_capacity::<M>(maximum));
        }
        let pending = state
            .pending_context
            .as_ref()
            .map(|pending| M::transfer(pending, ExternalAssistantTransfer::TargetToDraft, context))
            .transpose()?;
        let draft_context = match pending {
            Some(pending) => assistant
                .module
                .update_context(
                    state.draft_context.clone(),
                    &pending,
                    state.cache_len,
                    M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
                )
                .map_err(M::neural_error)?,
            None => state.draft_context.clone().ok_or_else(|| {
                M::error("DFlash proposal has neither pending nor committed context".into())
            })?,
        };
        if proposal_capacity == 0 {
            return Ok(ExternalDraftState {
                proposal: None,
                cursor: 0,
                proposal_capacity,
                draft_context,
                cache_len: state.cache_len,
            });
        }
        let ids = block_token_ids(
            assistant.config.proposal_layout(),
            last_token,
            assistant.config.mask_token_id(),
            proposal_capacity,
        )
        .ok_or_else(|| invalid_capacity::<M>(maximum))?;
        let embeddings = target_embeddings::<M>(target, assistant, &ids, context)?;
        let states = proposal_states::<M>(
            assistant,
            &embeddings,
            &draft_context,
            state.cache_len,
            context,
        )?;
        let proposal = prepare_proposal::<M>(target, assistant, &states, context)?;
        Ok(ExternalDraftState {
            proposal: Some(proposal),
            cursor: 0,
            proposal_capacity,
            draft_context,
            cache_len: state.cache_len,
        })
    }

    fn proposal_logits(
        _target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        state: &mut Self::DraftState,
        last_token: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        if state.cursor >= state.proposal_capacity {
            return Err(M::error("Muse assistant block is exhausted".into()));
        }
        let logits = proposal_logits_row::<M>(
            assistant,
            state
                .proposal
                .as_ref()
                .ok_or_else(|| invalid_capacity::<M>(0))?,
            state.cursor,
            last_token,
            context,
        )?;
        let logits = assistant
            .observers
            .observe_logits(EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH, &logits)?;
        state.cursor += 1;
        Ok(logits)
    }

    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64> {
        state.tensor_bytes(M::control_tensor_bytes)
    }

    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        state.map(|tensor, placement| M::control_copy_tensor(tensor, placement, context))
    }

    fn committed_context(
        state: &Self::TargetState,
    ) -> Option<oi_kit_inference_runtime::speculative::ConditionedContextObservation<'_, M::Tensor>>
    {
        Some(
            oi_kit_inference_runtime::speculative::ConditionedContextObservation {
                positions: u64::try_from(state.cache_len).ok()?,
                projected: state.projected_context_tensors(),
                pending: state.pending_context.iter().collect(),
                metadata_bytes: state.tensor_bytes(|_| Some(0)),
            },
        )
    }
}

/// Committed target and DFlash context state.
#[derive(Clone)]
pub struct ExternalTargetState<T: Clone> {
    pending_context: Option<T>,
    draft_context: Option<DFlashContext<T>>,
    cache_len: i32,
}

impl<T: Clone> ExternalTargetState<T> {
    fn map<E>(
        &self,
        mut f: impl FnMut(&T, ExternalAssistantTensorPlacement) -> Result<T, E>,
    ) -> Result<Self, E> {
        let pending_context = self
            .pending_context
            .as_ref()
            .map(|t| f(t, ExternalAssistantTensorPlacement::Target))
            .transpose()?;
        let draft_context = self
            .draft_context
            .as_ref()
            .map(|c| -> Result<_, E> {
                Ok(DFlashContext {
                    encoded: f(&c.encoded, ExternalAssistantTensorPlacement::Draft)?,
                    layers: c
                        .layers
                        .iter()
                        .map(|l| {
                            Ok(super::DFlashLayerContext {
                                keys: f(&l.keys, ExternalAssistantTensorPlacement::Draft)?,
                                values: f(&l.values, ExternalAssistantTensorPlacement::Draft)?,
                            })
                        })
                        .collect::<Result<_, E>>()?,
                    start: c.start,
                    end: c.end,
                })
            })
            .transpose()?;
        Ok(Self {
            pending_context,
            draft_context,
            cache_len: self.cache_len,
        })
    }
    fn projected_context_tensors(&self) -> Vec<&T> {
        let mut tensors = Vec::new();
        if let Some(context) = &self.draft_context {
            tensors.push(&context.encoded);
            for layer in &context.layers {
                tensors.extend([&layer.keys, &layer.values]);
            }
        }
        tensors
    }

    fn tensor_bytes(&self, mut f: impl FnMut(&T) -> Option<u64>) -> Option<u64> {
        let mut bytes = std::mem::size_of::<Self>() as u64;
        if let Some(t) = &self.pending_context {
            bytes = bytes.checked_add(f(t)?)?;
        }
        if let Some(c) = &self.draft_context {
            bytes = bytes.checked_add(f(&c.encoded)?)?;
            for l in &c.layers {
                bytes = bytes
                    .checked_add(f(&l.keys)?)?
                    .checked_add(f(&l.values)?)?
                    .checked_add(256)?;
            }
        }
        Some(bytes)
    }
}

/// Private proposal payload and committed context, isolated from target publication.
#[derive(Clone)]
pub struct ExternalDraftState<T: Clone, P: Clone> {
    proposal: Option<P>,
    cursor: usize,
    proposal_capacity: usize,
    draft_context: DFlashContext<T>,
    cache_len: i32,
}

fn block_token_ids(
    layout: super::assistant::ProposalLayout,
    anchor: u32,
    mask: u32,
    proposal_capacity: usize,
) -> Option<Vec<u32>> {
    let positions = match layout {
        super::assistant::ProposalLayout::SampleFromAnchor => proposal_capacity,
        super::assistant::ProposalLayout::AnchorThenMasks => proposal_capacity.checked_add(1)?,
    };
    if positions == 0 {
        return None;
    }
    let mut ids = vec![mask; positions];
    ids[0] = anchor;
    Some(ids)
}

fn invalid_capacity<M: ExternalAssistantExecutionMechanisms>(maximum: usize) -> M::Error {
    M::error(format!(
        "Muse assistant proposal capacity must be between 1 and {maximum}"
    ))
}

fn proposal_logits_row<'a, M: ExternalAssistantExecutionMechanisms>(
    assistant: &mut InstalledAssistantFor<M, MuseAssistantArchitecture>,
    value: &MuseAssistantProposal<M::Tensor>,
    row: usize,
    last_token: u32,
    context: M::Context<'a>,
) -> Result<M::Logits, M::Error> {
    let result = assistant
        .module
        .proposal_row(
            value,
            row,
            last_token,
            M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
        )
        .map_err(M::neural_error)?;
    if let Some(confidence) = result.confidence {
        assistant
            .observers
            .observe_tensor("external_assistant.confidence", &confidence)?;
    }
    Ok(M::into_logits(result.logits))
}

fn target_embeddings<'a, M: ExternalAssistantExecutionMechanisms>(
    target: &mut ExternalAssistantTarget<M>,
    assistant: &InstalledAssistantFor<M, MuseAssistantArchitecture>,
    ids: &[u32],
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    let ids = M::target_tokens(ids, context)?;
    let embeddings =
        M::target_operation(target, assistant.config.embedding_operation(&ids), context)?;
    M::transfer(
        &embeddings,
        ExternalAssistantTransfer::TargetToDraft,
        context,
    )
}

fn proposal_states<'a, M: ExternalAssistantExecutionMechanisms>(
    assistant: &mut InstalledAssistantFor<M, MuseAssistantArchitecture>,
    embeddings: &M::Tensor,
    committed: &DFlashContext<M::Tensor>,
    absolute_end: i32,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    let requirements = assistant
        .module
        .definition()
        .tensor_parallel_requirements()
        .map_err(M::neural_error)?;
    let parallel = requirements
        .as_ref()
        .map(|requirements| M::assistant_parallel_context(context, requirements))
        .transpose()?
        .flatten();
    assistant
        .module
        .proposal_states_selected(
            embeddings,
            committed,
            absolute_end,
            parallel,
            M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
        )
        .map_err(M::neural_error)
}

fn prepare_proposal<'a, M: ExternalAssistantExecutionMechanisms>(
    target: &mut ExternalAssistantTarget<M>,
    assistant: &mut InstalledAssistantFor<M, MuseAssistantArchitecture>,
    states: &M::Tensor,
    context: M::Context<'a>,
) -> Result<MuseAssistantProposal<M::Tensor>, M::Error> {
    let vocabulary = match &assistant.config {
        MuseAssistantConfig::Spark(c) => i32::try_from(c.released().vocabulary_size())
            .map_err(|_| M::error("Muse vocabulary exceeds i32".into()))?,
        MuseAssistantConfig::Glimmer(_) => 0,
    };
    // Transfer only when the architecture declares a target-owned head.
    let projected = if assistant.module.target_projection(states).is_some() {
        let target_states = M::transfer(states, ExternalAssistantTransfer::DraftToTarget, context)?;
        let operation = assistant
            .module
            .target_projection(&target_states)
            .ok_or_else(|| M::error("Muse target projection contract changed".into()))?;
        let projected = M::target_operation(target, operation, context)?;
        Some(M::transfer(
            &projected,
            ExternalAssistantTransfer::TargetToDraft,
            context,
        )?)
    } else {
        None
    };
    assistant
        .module
        .prepare_proposal(
            states,
            projected.as_ref(),
            vocabulary,
            M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
        )
        .map_err(M::neural_error)
}
