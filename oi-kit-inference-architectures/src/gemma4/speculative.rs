//! Gemma family bindings for the shared external-assistant executor.

use oi_kit_inference_runtime::speculative::{
    ConditionedAssistant, ExternalAssistantCacheCheckpoint, ExternalAssistantExecutionMechanisms,
    ExternalAssistantTarget, ExternalAssistantTensorPlacement, ExternalAssistantTransfer,
    ExternalPredictionTargetCapture, InstalledAssistantFor,
    EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH,
};

use super::{AssistantState, SharedAttentionStates};
use crate::external_assistant::Gemma4AssistantArchitecture;

impl<M: ExternalAssistantExecutionMechanisms> ConditionedAssistant<M>
    for Gemma4AssistantArchitecture
{
    type TargetCapture = GemmaTargetCapture<M::Tensor>;
    type TargetState = ExternalTargetState<M::Tensor>;
    type DraftState = AssistantState<M::Tensor>;

    const EXACT_OPTIMISTIC_PROMOTION: bool = true;

    fn max_proposals(assistant: &InstalledAssistantFor<M, Gemma4AssistantArchitecture>) -> usize {
        assistant.config.block_size.saturating_sub(1)
    }

    fn empty_input() -> M::Error {
        M::error("Gemma 4 speculative input must contain at least one token".into())
    }

    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
    ) -> Result<Self::TargetCapture, M::Error> {
        let ExternalPredictionTargetCapture::HiddenWithSharedAttention {
            hidden,
            mut shared_kv,
        } = capture
        else {
            return Err(M::error(
                "Gemma target returned a different assistant capture".into(),
            ));
        };
        if paths.len() != 1 + shared_kv.len() * 2 {
            return Err(M::error(format!(
                "Gemma target capture path count {} differs from tensor count {}",
                paths.len(),
                1 + shared_kv.len() * 2
            )));
        }
        let hidden = assistant.observers.observe_tensor(paths[0], &hidden)?;
        let (shared_paths, remainder) = paths[1..].as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        for ((_, keys, values), paths) in shared_kv.iter_mut().zip(shared_paths) {
            *keys = assistant.observers.observe_tensor(paths[0], keys)?;
            *values = assistant.observers.observe_tensor(paths[1], values)?;
        }
        Ok(GemmaTargetCapture { hidden, shared_kv })
    }

    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor> {
        std::iter::once(&capture.hidden).chain(
            capture
                .shared_kv
                .iter()
                .flat_map(|(_, keys, values)| [keys, values]),
        )
    }

    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error> {
        let hidden = M::sequence_len(&capture.hidden)?;
        if logits != expected || hidden != expected {
            return Err(M::error(format!(
                "Gemma target output lengths disagree: expected={expected}, logits={logits}, hidden={hidden}"
            )));
        }
        Ok(())
    }

    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor> {
        [logits, &capture.hidden, inputs].into_iter().chain(
            capture
                .shared_kv
                .iter()
                .flat_map(|(_, keys, values)| [keys, values]),
        )
    }

    fn validate_commit(
        _draft: &Self::DraftState,
        _checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        verified: usize,
        available: usize,
    ) -> Result<(), M::Error> {
        if verified == 0 || verified > available {
            return Err(M::error(format!(
                "cannot commit {verified} verified Gemma inputs from a block of {available}"
            )));
        }
        Ok(())
    }

    fn committed_state(
        _assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        _draft: Option<Self::DraftState>,
        cache_len: i32,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        let (output, row) = retained
            .ok_or_else(|| M::error("Gemma committed state requires target capture".into()))?;
        let hidden = hidden_row::<M>(&output.hidden, row, context)?;
        let shared_kv = output
            .shared_kv
            .iter()
            .map(|(policy, keys, values)| {
                Ok((
                    *policy,
                    (
                        shared_prefix::<M>(keys, cache_len, context)?,
                        shared_prefix::<M>(values, cache_len, context)?,
                    ),
                ))
            })
            .collect::<Result<SharedAttentionStates<_>, M::Error>>()?;
        Ok(ExternalTargetState {
            hidden,
            shared_kv,
            cache_len,
        })
    }

    fn begin_proposal(
        _target: &mut ExternalAssistantTarget<M>,
        _assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        _anchor: u32,
        _capacity: usize,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error> {
        let hidden = target_to_draft::<M>(&state.hidden, context)?;
        let shared_kv = state
            .shared_kv
            .iter()
            .map(|(policy, (keys, values))| {
                Ok((
                    *policy,
                    (
                        target_to_draft::<M>(keys, context)?,
                        target_to_draft::<M>(values, context)?,
                    ),
                ))
            })
            .collect::<Result<SharedAttentionStates<_>, M::Error>>()?;
        Ok(AssistantState {
            hidden,
            shared_kv,
            kv_offset: state.cache_len,
        })
    }

    fn proposal_logits(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        draft: &mut Self::DraftState,
        predecessor: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        let embedding = proposal_embedding::<M>(target, predecessor, context)?;
        draft_step::<M>(assistant, &embedding, draft, context)
    }

    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64> {
        state.tensor_bytes(M::control_tensor_bytes)
    }

    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        state.map(|tensor| {
            M::control_copy_tensor(tensor, ExternalAssistantTensorPlacement::Target, context)
        })
    }
}

/// Final target hidden states and shared attention captures proven at admission.
pub struct GemmaTargetCapture<T> {
    hidden: T,
    shared_kv: Vec<(oi_kit_inference_core::AttentionPolicy, T, T)>,
}

/// Committed Gemma 4 target state from which one private assistant round starts.
#[derive(Debug, Clone)]
pub struct ExternalTargetState<T> {
    hidden: T,
    shared_kv: SharedAttentionStates<T>,
    cache_len: i32,
}

impl<T: Clone> ExternalTargetState<T> {
    fn map<E>(&self, mut f: impl FnMut(&T) -> Result<T, E>) -> Result<Self, E> {
        Ok(Self {
            hidden: f(&self.hidden)?,
            shared_kv: self
                .shared_kv
                .iter()
                .map(|(key, (k, v))| Ok((*key, (f(k)?, f(v)?))))
                .collect::<Result<_, E>>()?,
            cache_len: self.cache_len,
        })
    }
    fn tensor_bytes(&self, mut f: impl FnMut(&T) -> Option<u64>) -> Option<u64> {
        let mut bytes = (std::mem::size_of::<Self>() as u64).checked_add(f(&self.hidden)?)?;
        for (k, v) in self.shared_kv.values() {
            bytes = bytes
                .checked_add(f(k)?)?
                .checked_add(f(v)?)?
                .checked_add(256)?;
        }
        Some(bytes)
    }
}

fn hidden_row<'a, M: ExternalAssistantExecutionMechanisms>(
    value: &M::Tensor,
    row: usize,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    M::sequence_row(
        value,
        row,
        true,
        ExternalAssistantTensorPlacement::Target,
        context,
    )
}

fn shared_prefix<'a, M: ExternalAssistantExecutionMechanisms>(
    value: &M::Tensor,
    cache_len: i32,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    M::shared_prefix(value, cache_len, context)
}

fn target_to_draft<'a, M: ExternalAssistantExecutionMechanisms>(
    value: &M::Tensor,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    M::transfer(value, ExternalAssistantTransfer::TargetToDraft, context)
}

fn proposal_embedding<'a, M: ExternalAssistantExecutionMechanisms>(
    target: &mut ExternalAssistantTarget<M>,
    token: u32,
    context: M::Context<'a>,
) -> Result<M::Tensor, M::Error> {
    let ids = M::target_tokens(&[token], context)?;
    let embedding = M::target_operation(
        target,
        crate::composite_execution::ExternalPredictionTargetOperation::TokenEmbeddings(&ids),
        context,
    )?;
    M::transfer(
        &embedding,
        ExternalAssistantTransfer::TargetToDraft,
        context,
    )
}

fn draft_step<'a, M: ExternalAssistantExecutionMechanisms>(
    assistant: &mut InstalledAssistantFor<M, Gemma4AssistantArchitecture>,
    embedding: &M::Tensor,
    state: &mut AssistantState<M::Tensor>,
    context: M::Context<'a>,
) -> Result<M::Logits, M::Error> {
    let module = &mut assistant.module;
    let logits = module
        .draft_step::<M::AttentionCache>(
            embedding,
            state,
            M::neural_context(context, ExternalAssistantTensorPlacement::Draft),
        )
        .map(M::into_logits)
        .map_err(M::neural_error)?;
    assistant
        .observers
        .observe_logits(EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH, &logits)
}
