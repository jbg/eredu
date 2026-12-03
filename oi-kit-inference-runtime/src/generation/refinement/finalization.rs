//! Constrained commitment of one position from a completed refinement block.

use oi_kit_inference_core::refinement::{PositionScoreClass, RefinementFinalizationBackend};
use oi_kit_inference_core::sampling::TokenDomain;
use oi_kit_inference_core::{refinement::PredictionScoreKind, TokenFilter};

/// Selected masked tokens and the identity reserved for unresolved positions.
pub struct RefinementSelection<'a, T> {
    /// Complete selected canvas.
    pub tokens: &'a T,
    /// A mask denotes tentative state and cannot become a finalized token.
    pub mask_token_id: u32,
}

/// A canonical candidate and the position scores restricted by current constraints.
/// These are immutable submission values; the owning driver settles execution
/// before advancing its controller or publishing a commitment.
pub struct FinalizedPosition<T, L> {
    /// Backend-native single-token candidate.
    pub token: T,
    /// Scores over the canonical vocabulary after constraint filtering.
    pub scores: L,
    /// Meaning of probabilities derived from these scores.
    pub score_kind: PredictionScoreKind,
    /// Current constraints replace a selected token, invalidating its dependent suffix.
    pub candidate_replaced: bool,
}

/// Invalid position geometry or a native filtering/selection failure.
#[derive(Debug, thiserror::Error)]
pub enum FinalizationError<E> {
    /// Constraints exclude every finite candidate, including a fixed-position seed.
    #[error("no admissible token remains at the refinement position")]
    NoAdmissibleToken,
    /// Scores do not describe the requested position in the admitted domain.
    #[error("refinement finalization requires an admitted nonempty position score matrix")]
    Geometry,
    /// A score row contains NaN or positive infinity.
    #[error("invalid finalization position scores")]
    InvalidScores,
    /// The numerical mechanism rejected filtering or candidate selection.
    #[error("refinement finalization failed: {0}")]
    Backend(#[source] E),
}

impl<E: oi_kit_inference_nn::ClassifiedError> oi_kit_inference_nn::ClassifiedError
    for FinalizationError<E>
{
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind as Kind;
        match self {
            Self::Backend(e) => e.failure_kind(),
            Self::Geometry | Self::InvalidScores | Self::NoAdmissibleToken => Kind::InvalidInput,
        }
    }
}

/// Preserves a selected masked token when current constraints admit it. Without
/// a selected token, chooses the highest-scoring admissible position token.
/// A rejected selection is replaced from the same position's complete scores;
/// the caller invalidates its dependent tentative suffix before continuing.
/// Each commitment queries the evolving controller separately; refinement never
/// applies output constraints or consumes finalization randomness.
pub fn finalize_refinement_position<B>(
    scores: &B::CanvasScores,
    position: usize,
    selected: Option<RefinementSelection<'_, B::CanvasTokens>>,
    domain: TokenDomain,
    filter: &TokenFilter,
    context: &B::FinalizationContext,
) -> Result<
    FinalizedPosition<B::CanvasTokens, B::PositionScores>,
    FinalizationError<B::FinalizationError>,
>
where
    B: RefinementFinalizationBackend,
{
    let [rows, width] = B::canvas_score_shape(scores).ok_or(FinalizationError::Geometry)?;
    if position >= rows || width == 0 || width != domain.cardinality() {
        return Err(FinalizationError::Geometry);
    }
    let scores =
        B::position_scores(scores, position, context).map_err(FinalizationError::Backend)?;
    let mut scores =
        B::filter_position_scores(&scores, filter, context).map_err(FinalizationError::Backend)?;
    if let Some(selection) = &selected {
        if selection.mask_token_id as usize >= domain.cardinality() {
            return Err(FinalizationError::Geometry);
        }
        if domain.cardinality() == 1 {
            return Err(FinalizationError::NoAdmissibleToken);
        }
        let mut allowed = vec![true; domain.cardinality()];
        allowed[selection.mask_token_id as usize] = false;
        scores = B::filter_position_scores(&scores, &TokenFilter::Allowed(allowed), context)
            .map_err(FinalizationError::Backend)?;
    }
    match B::classify_position_scores(&scores, context).map_err(FinalizationError::Backend)? {
        PositionScoreClass::Invalid => return Err(FinalizationError::InvalidScores),
        PositionScoreClass::NoFinite => return Err(FinalizationError::NoAdmissibleToken),
        PositionScoreClass::HasFinite => {}
    }
    let candidate = selected
        .map(|selection| B::candidate_at(selection.tokens, position, context))
        .transpose()
        .map_err(FinalizationError::Backend)?;
    let admissible = candidate
        .as_ref()
        .map(|candidate| B::candidate_score_is_finite(candidate, &scores, context))
        .transpose()
        .map_err(FinalizationError::Backend)?
        .unwrap_or(false);
    let candidate_replaced = candidate.is_some() && !admissible;
    let token = if admissible {
        candidate.expect("admitted candidate")
    } else {
        B::greedy_position(&scores, context).map_err(FinalizationError::Backend)?
    };
    let token =
        B::validate_candidate(&token, domain, context).map_err(FinalizationError::Backend)?;
    Ok(FinalizedPosition {
        token,
        scores,
        score_kind: PredictionScoreKind::ConstrainedFinalization,
        candidate_replaced,
    })
}
