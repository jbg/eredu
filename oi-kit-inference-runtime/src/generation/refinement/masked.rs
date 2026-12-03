//! Scalar equations for confidence-based unmasking and float64 logit noise.

use std::num::NonZeroU32;

use oi_kit_inference_core::refinement::{
    MaskedRefinementConfig, MaskedSampling, RefinementBackend, RefinementCanvas,
};

use super::{MaskedRefinementStep, RefinementError};

/// Invalid numerical input rejected before a transfer can be published.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MaskedNumericalError {
    /// Rows and token positions must have complete matching geometry.
    #[error("masked refinement has inconsistent token or score geometry")]
    Geometry,
    /// Rows must contain a finite candidate and no NaN or positive infinity.
    #[error("invalid masked refinement position scores")]
    Scores,
    /// Random draws must belong to the open unit interval.
    #[error("masked refinement requires random draws in (0, 1)")]
    Random,
}

/// Samples one complete row without losing float64 noise precision.
/// Gumbel-power selection uses the equivalent log-domain comparison, avoiding
/// overflow in `exp(logits)` while retaining the published temperature equation.
pub fn sample_position(
    logits: &[f32],
    sampling: MaskedSampling,
    temperature: f32,
    mut draw: impl FnMut() -> f64,
) -> Result<u32, MaskedNumericalError> {
    validate_row(logits)?;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(MaskedNumericalError::Scores);
    }
    let uniform = |value: f64| {
        if value.is_finite() && value > 0.0 && value < 1.0 {
            Ok(value)
        } else {
            Err(MaskedNumericalError::Random)
        }
    };
    if temperature == 0.0 {
        return Ok(argmax(logits.iter().map(|x| f64::from(*x))));
    }
    match sampling {
        MaskedSampling::GumbelPower => {
            let mut best = 0;
            let mut maximum = f64::NEG_INFINITY;
            for (id, &score) in logits.iter().enumerate() {
                let u = uniform(draw())?;
                let noisy = f64::from(score) - f64::from(temperature) * (-u.ln()).ln();
                if noisy > maximum {
                    maximum = noisy;
                    best = id as u32;
                }
            }
            Ok(best)
        }
        MaskedSampling::Categorical => {
            let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<_> = logits
                .iter()
                .map(|x| ((f64::from(*x) - f64::from(maximum)) / f64::from(temperature)).exp())
                .collect();
            let total: f64 = weights.iter().sum();
            let selected = uniform(draw())? * total;
            let mut cumulative = 0.0;
            for (id, weight) in weights.iter().enumerate() {
                cumulative += weight;
                if selected < cumulative {
                    return Ok(id as u32);
                }
            }
            // Floating-point summation can leave the final interval one ulp short.
            Ok(weights
                .iter()
                .rposition(|x| *x > 0.0)
                .expect("finite candidate") as u32)
        }
    }
}

fn validate_row(row: &[f32]) -> Result<(), MaskedNumericalError> {
    if row.is_empty() || row.len() > u32::MAX as usize {
        return Err(MaskedNumericalError::Geometry);
    }
    if row.iter().any(|x| x.is_nan() || *x == f32::INFINITY) || !row.iter().any(|x| x.is_finite()) {
        return Err(MaskedNumericalError::Scores);
    }
    Ok(())
}

fn argmax(values: impl Iterator<Item = f64>) -> u32 {
    let mut best = 0;
    let mut maximum = f64::NEG_INFINITY;
    for (id, value) in values.enumerate() {
        if value > maximum {
            best = id as u32;
            maximum = value;
        }
    }
    best
}

/// Selects masked positions by the probability of their sampled token.
/// Threshold selection keeps the most confident masked position even when all
/// probabilities fall below the threshold. Ties retain increasing position order.
pub fn transfer_positions(
    logits: &[Vec<f32>],
    sampled: &[u32],
    eligible: &[bool],
    scheduled: u32,
    threshold: Option<f32>,
) -> Result<Vec<bool>, MaskedNumericalError> {
    transfer_rows(
        logits.iter().map(Vec::as_slice),
        sampled,
        eligible,
        scheduled,
        threshold,
    )
}

fn transfer_rows<'a>(
    logits: impl ExactSizeIterator<Item = &'a [f32]>,
    sampled: &[u32],
    eligible: &[bool],
    scheduled: u32,
    threshold: Option<f32>,
) -> Result<Vec<bool>, MaskedNumericalError> {
    if logits.len() != sampled.len()
        || logits.len() != eligible.len()
        || threshold.is_some_and(|x| !x.is_finite() || !(0.0..=1.0).contains(&x))
    {
        return Err(MaskedNumericalError::Geometry);
    }
    let mut positions = Vec::new();
    for (position, row) in logits.enumerate() {
        validate_row(row)?;
        let score = *row
            .get(sampled[position] as usize)
            .ok_or(MaskedNumericalError::Geometry)?;
        if eligible[position] {
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator: f64 = row
                .iter()
                .map(|x| (f64::from(*x) - f64::from(maximum)).exp())
                .sum();
            let confidence = (f64::from(score) - f64::from(maximum)).exp() / denominator;
            positions.push((position, confidence));
        }
    }
    positions.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut mask = vec![false; sampled.len()];
    for (rank, (position, confidence)) in positions.iter().enumerate() {
        mask[*position] = match threshold {
            Some(threshold) => rank == 0 || *confidence >= f64::from(threshold),
            None => rank < scheduled as usize,
        };
    }
    Ok(mask)
}

pub(super) fn initialize_canvas<B: RefinementBackend>(
    length: NonZeroU32,
    mask_token: u32,
    layout: Option<&RefinementCanvas>,
    context: &B::Context,
) -> Result<(B::Token, u32), RefinementError<B::Error>> {
    let mut tokens = vec![mask_token; length.get() as usize];
    if let Some(layout) = layout {
        for (token, seed) in tokens.iter_mut().zip(&layout.seed_tokens) {
            *token = seed.unwrap_or(mask_token);
        }
    }
    let remaining = masked_count(&tokens, mask_token);
    let canvas = B::materialize_tokens(&tokens, context).map_err(RefinementError::Backend)?;
    Ok((canvas, remaining))
}

pub(super) fn invalidate_suffix<B: RefinementBackend>(
    canvas: &B::Token,
    position: usize,
    token: &B::Token,
    mask_token: u32,
    pins: Option<(&B::Token, &B::Mask)>,
    context: &B::Context,
) -> Result<(B::Token, u32), RefinementError<B::Error>> {
    let mut ids = B::read_tokens(canvas, context).map_err(RefinementError::Backend)?;
    let token = B::read_tokens(token, context).map_err(RefinementError::Backend)?;
    let [token] = token.as_slice() else {
        return Err(RefinementError::Geometry);
    };
    let Some((current, suffix)) = ids.get_mut(position..).and_then(<[_]>::split_first_mut) else {
        return Err(RefinementError::Geometry);
    };
    *current = *token;
    suffix.fill(mask_token);
    let len = ids.len();
    if let Some((seeds, fixed)) = pins {
        let seeds = B::read_tokens(seeds, context).map_err(RefinementError::Backend)?;
        let fixed = B::read_mask(fixed, context).map_err(RefinementError::Backend)?;
        if seeds.len() != len || fixed.len() != len {
            return Err(RefinementError::Geometry);
        }
        for position in position + 1..len {
            if fixed[position] {
                ids[position] = seeds[position];
            }
        }
    }
    let remaining = masked_count(&ids, mask_token);
    let canvas = B::materialize_tokens(&ids, context).map_err(RefinementError::Backend)?;
    Ok((canvas, remaining))
}

fn masked_count(ids: &[u32], mask: u32) -> u32 {
    ids.iter().filter(|&&id| id == mask).count() as u32
}

/// Runs the shared masked-token equations over exact native tensor transfers.
pub(crate) fn step<B: RefinementBackend>(
    canvas: &B::Token,
    previous: Option<&B::Logits>,
    logits: &B::Logits,
    mask_token: u32,
    config: MaskedRefinementConfig,
    scheduled: u32,
    random: &mut B::RandomState,
    context: &B::Context,
) -> Result<MaskedRefinementStep<B>, RefinementError<B::Error>> {
    use RefinementError::{Backend, Geometry};

    let options = config.options();
    let [positions, width] = B::masked_score_shape(logits).ok_or(Geometry)?;
    let elements = positions.checked_mul(width).ok_or(Geometry)?;
    let mut ids = B::read_tokens(canvas, context).map_err(Backend)?;
    if ids.len() != positions
        || previous.is_some_and(|p| B::masked_score_shape(p) != Some([positions, width]))
    {
        return Err(Geometry);
    }
    let mut scores = B::read_scores(logits, context).map_err(Backend)?;
    if scores.len() != elements || width == 0 || positions == 0 {
        return Err(Geometry);
    }
    let draws_per_row = if options.temperature == 0.0 {
        0
    } else {
        match options.sampling {
            MaskedSampling::GumbelPower => width,
            MaskedSampling::Categorical => 1,
        }
    };
    // Keep host noise bounded to one vocabulary row or 65,536 draws, whichever
    // is larger. Keyed native generators retain their full draw shape.
    let batch_rows = if B::PARTITION_INVARIANT_MASKED_DRAWS && draws_per_row > 0 {
        (65_536 / draws_per_row).clamp(1, positions)
    } else {
        positions
    };
    let mut sampled = Vec::with_capacity(positions);
    for batch in scores.chunks(batch_rows * width) {
        let rows = batch.chunks_exact(width);
        let count = rows.len() * draws_per_row;
        let mut draws = if count == 0 {
            Vec::new()
        } else {
            B::masked_uniforms(count, random, context).map_err(Backend)?
        }
        .into_iter();
        if draws.len() != count {
            return Err(MaskedNumericalError::Random.into());
        }
        for row in rows {
            sampled.push(sample_position(
                row,
                options.sampling,
                options.temperature,
                || draws.next().expect("complete noise geometry"),
            )?);
        }
    }
    let eligible: Vec<_> = ids.iter().map(|&id| id == mask_token).collect();
    if options.sampling == MaskedSampling::Categorical && options.temperature > 0.0 {
        for score in &mut scores {
            *score /= options.temperature;
        }
    }
    let transfer = transfer_rows(
        scores.chunks_exact(width),
        &sampled,
        &eligible,
        scheduled,
        options.confidence_threshold,
    )?;
    if let Some(previous) = previous {
        B::with_score_slice(previous, context, |old| {
            if old.len() != elements {
                return Err(Geometry);
            }
            for ((row, prior), &masked) in scores
                .chunks_exact_mut(width)
                .zip(old.chunks_exact(width))
                .zip(&eligible)
            {
                if !masked {
                    row.copy_from_slice(prior);
                }
            }
            Ok(())
        })
        .map_err(Backend)??;
    }
    for (position, id) in ids.iter_mut().enumerate() {
        if transfer[position] {
            *id = sampled[position];
        }
    }

    Ok(MaskedRefinementStep {
        remaining: masked_count(&ids, mask_token),
        canvas: B::materialize_tokens(&ids, context).map_err(Backend)?,
        scores: B::materialize_owned_scores(scores, [positions, width], context)
            .map_err(Backend)?,
        transfer: B::materialize_mask(&transfer, context).map_err(Backend)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noisy_selection_and_confidence_use_distinct_distributions() {
        let mut draws = [0.001, 0.999].into_iter();
        let token = sample_position(&[2.0, 0.0], MaskedSampling::GumbelPower, 1.0, || {
            draws.next().unwrap()
        })
        .unwrap();
        assert_eq!(token, 1);
        // Confidence is the raw probability of the noisy winner, not the maximum probability.
        let mask = transfer_positions(
            &[vec![2.0, 0.0], vec![0.0, 0.0]],
            &[token, 0],
            &[true, true],
            0,
            Some(0.9),
        )
        .unwrap();
        assert_eq!(mask, [false, true]);
    }

    #[test]
    fn transfer_preserves_fixed_positions_and_makes_threshold_progress() {
        let logits = vec![vec![0.0, 0.0]; 4];
        assert_eq!(
            transfer_positions(&logits, &[0; 4], &[false, true, true, true], 2, None).unwrap(),
            [false, true, true, false]
        );
        assert_eq!(
            transfer_positions(&logits, &[0; 4], &[false, true, true, true], 0, Some(1.0)).unwrap(),
            [false, true, false, false]
        );
        assert_eq!(
            transfer_positions(&logits, &[0; 4], &[false; 4], 0, Some(1.0)).unwrap(),
            [false; 4]
        );
    }

    #[test]
    fn greedy_sampling_consumes_no_noise_and_invalid_rows_are_rejected() {
        assert_eq!(
            sample_position(
                &[1.0, 1.0, -1.0],
                MaskedSampling::GumbelPower,
                0.0,
                || panic!("greedy draw")
            )
            .unwrap(),
            0
        );
        assert_eq!(
            sample_position(&[f32::NAN, 0.0], MaskedSampling::GumbelPower, 0.0, || 0.5),
            Err(MaskedNumericalError::Scores)
        );
        assert_eq!(
            sample_position(
                &[f32::NEG_INFINITY],
                MaskedSampling::Categorical,
                1.0,
                || 0.5
            ),
            Err(MaskedNumericalError::Scores)
        );
    }
}
