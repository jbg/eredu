use super::*;
use oi_kit_inference_core::refinement::{EntropyRefinementConfig, EntropyRefinementOptions};
use std::cell::Cell;

struct Numeric;

struct Context {
    fail_settlement: Cell<bool>,
}

fn probabilities(row: &[f32]) -> Vec<f32> {
    let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<_> = row.iter().map(|x| f32::exp(x - maximum)).collect();
    let total: f32 = weights.iter().sum();
    weights.into_iter().map(|x| x / total).collect()
}

fn entropy(row: &[f32]) -> f32 {
    probabilities(row)
        .into_iter()
        .filter(|p| *p > 0.0)
        .map(|p| -p * p.ln())
        .sum()
}

impl RefinementBackend for Numeric {
    type Logits = Vec<Vec<f32>>;
    type Token = Vec<u32>;
    type RandomState = u64;
    type Context = Context;
    type Error = &'static str;
    type Entropies = Vec<f32>;
    type Mask = Vec<bool>;
    type ConditioningFormat = ();

    fn read_tokens(tokens: &Self::Token, _: &Context) -> Result<Vec<u32>, Self::Error> {
        Ok(tokens.clone())
    }
    fn read_mask(flags: &Self::Mask, _: &Context) -> Result<Vec<bool>, Self::Error> {
        Ok(flags.clone())
    }
    fn masked_score_shape(scores: &Self::Logits) -> Option<[usize; 2]> {
        Some([scores.len(), scores.first()?.len()])
    }
    fn read_scores(scores: &Self::Logits, _: &Context) -> Result<Vec<f32>, Self::Error> {
        Ok(scores.iter().flatten().copied().collect())
    }
    fn masked_uniforms(
        count: usize,
        random: &mut u64,
        _: &Context,
    ) -> Result<Vec<f64>, Self::Error> {
        *random += count as u64;
        Ok(vec![0.5; count])
    }
    fn materialize_tokens(tokens: &[u32], _: &Context) -> Result<Self::Token, Self::Error> {
        Ok(tokens.to_vec())
    }
    fn materialize_mask(flags: &[bool], _: &Context) -> Result<Self::Mask, Self::Error> {
        Ok(flags.to_vec())
    }
    fn materialize_scores(
        scores: &[f32],
        [_, width]: [usize; 2],
        _: &Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(scores.chunks_exact(width).map(<[f32]>::to_vec).collect())
    }

    fn pin_scores(
        scores: Self::Logits,
        tokens: &Self::Token,
        pins: &Self::Mask,
        _: &Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(scores
            .into_iter()
            .enumerate()
            .map(|(p, row)| {
                if pins[p] {
                    (0..row.len())
                        .map(|i| {
                            if i == tokens[p] as usize {
                                0.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                        .collect()
                } else {
                    row
                }
            })
            .collect())
    }

    fn validate_refinement_logits(
        logits: &Self::Logits,
        canvas: NonZeroU32,
        domain: TokenDomain,
    ) -> Result<(), Self::Error> {
        if logits.len() != canvas.get() as usize
            || logits.iter().any(|row| row.len() != domain.cardinality())
        {
            Err("wrong score geometry")
        } else {
            Ok(())
        }
    }

    fn scale_temperature(
        logits: &Self::Logits,
        temperature: f32,
        _: &Context,
    ) -> Result<Self::Logits, Self::Error> {
        if logits.iter().any(|row| {
            row.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
                || !row.iter().any(|v| v.is_finite())
        }) {
            return Err("invalid scores");
        }
        Ok(logits
            .iter()
            .map(|r| r.iter().map(|x| x / temperature).collect())
            .collect())
    }

    fn uniform_tokens(
        canvas: NonZeroU32,
        domain: TokenDomain,
        random: &mut u64,
        _: &Context,
    ) -> Result<Self::Token, Self::Error> {
        // A supplied deterministic draw tape, independent of model equations.
        let result = (0..canvas.get())
            .map(|_| {
                let token = (*random % domain.cardinality() as u64) as u32;
                *random += 1;
                token
            })
            .collect();
        Ok(result)
    }

    fn categorical_tokens(
        logits: &Self::Logits,
        random: &mut u64,
        _: &Context,
    ) -> Result<Self::Token, Self::Error> {
        Ok(logits
            .iter()
            .map(|row| {
                let draw = 0.95;
                *random += 1;
                let mut cumulative = 0.0;
                probabilities(row)
                    .iter()
                    .position(|p| {
                        cumulative += p;
                        draw < cumulative
                    })
                    .unwrap() as u32
            })
            .collect())
    }

    fn argmax_tokens(logits: &Self::Logits, _: &Context) -> Result<Self::Token, Self::Error> {
        Ok(logits
            .iter()
            .map(|row| {
                let mut best = 0;
                for i in 1..row.len() {
                    if row[i] > row[best] {
                        best = i;
                    }
                }
                best as u32
            })
            .collect())
    }

    fn position_entropies(
        logits: &Self::Logits,
        _: &Context,
    ) -> Result<Self::Entropies, Self::Error> {
        Ok(logits.iter().map(|row| entropy(row)).collect())
    }

    fn entropy_bound_mask(
        values: &Self::Entropies,
        bound: f32,
        _: &Context,
    ) -> Result<Self::Mask, Self::Error> {
        let mut indices: Vec<_> = (0..values.len()).collect();
        indices.sort_by(|a, b| values[*a].total_cmp(&values[*b]).then(a.cmp(b)));
        let mut total = 0.0;
        let mut mask = vec![false; values.len()];
        for i in indices {
            total += values[i];
            mask[i] = total - values[i] <= bound;
        }
        Ok(mask)
    }

    fn select_tokens(
        mask: &Self::Mask,
        accepted: &Self::Token,
        other: &Self::Token,
        _: &Context,
    ) -> Result<Self::Token, Self::Error> {
        Ok(mask
            .iter()
            .zip(accepted)
            .zip(other)
            .map(|((m, a), b)| if *m { *a } else { *b })
            .collect())
    }

    fn retain_self_conditioning(
        logits: &Self::Logits,
        _: &(),
        _: &Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits.clone())
    }

    fn stable_and_confident(
        entropies: &Self::Entropies,
        argmax: &Self::Token,
        preceding: &[Self::Token],
        threshold: f32,
        pins: Option<&Self::Mask>,
        _: &Context,
    ) -> Result<bool, Self::Error> {
        let active: Vec<_> = entropies
            .iter()
            .enumerate()
            .filter(|(i, _)| pins.is_none_or(|pins| !pins[*i]))
            .map(|(_, entropy)| *entropy)
            .collect();
        Ok(preceding.iter().all(|old| old == argmax)
            && active.iter().sum::<f32>() / (active.len().max(1) as f32) < threshold)
    }

    fn settle_initial_canvas(
        _: &Self::Token,
        _: &u64,
        context: &Context,
    ) -> Result<(), Self::Error> {
        if context.fail_settlement.get() {
            Err("settlement failed")
        } else {
            Ok(())
        }
    }

    fn settle_refinement(
        _: &Self::Token,
        _: &Self::Token,
        _: &Self::Logits,
        _: &Self::Logits,
        _: &Self::Mask,
        _: &u64,
        context: &Context,
    ) -> Result<(), Self::Error> {
        if context.fail_settlement.get() {
            Err("unresolved native failure")
        } else {
            Ok(())
        }
    }
}

fn context() -> Context {
    Context {
        fail_settlement: Cell::new(false),
    }
}

#[test]
fn entropy_acceptance_is_not_commitment_and_final_output_is_argmax() {
    let context = context();
    let policy = EntropyRefinementOptions {
        max_denoising_steps: 1,
        t_min: 1.0,
        t_max: 1.0,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let mut state = RefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(3).unwrap(),
        TokenDomain::new(2),
        (),
        0,
        None,
        &context,
    )
    .unwrap();
    // Entropies are approximately [0.693, 0.090, 0.365]. The first and second
    // selected entropies have bound costs 0 and 0.090; adding the third costs
    // 0.455. A plain entropy-sum cutoff would incorrectly reject position 2.
    state
        .advance(
            &vec![vec![0.0, 0.0], vec![4.0, 0.0], vec![2.0, 0.0]],
            &context,
        )
        .unwrap();
    assert_eq!(state.acceptance(), Some(&vec![false, true, true]));
    assert_eq!(state.candidates(), Some(&vec![0, 0, 0]));
    assert_eq!(state.canvas(), &vec![0, 0, 1]);
    assert_eq!(state.into_random(), 9);
}

#[test]
fn adaptive_stop_requires_confidence_and_prior_stability_and_forks_replay() {
    let context = context();
    let mut state = RefinementState::<Numeric>::new(
        Default::default(),
        NonZeroU32::new(2).unwrap(),
        TokenDomain::new(2),
        (),
        1,
        None,
        &context,
    )
    .unwrap();
    let logits = vec![vec![20.0, 0.0], vec![0.0, 20.0]];
    state.advance(&logits, &context).unwrap();
    assert!(!state.is_finished());
    let mut fork = state.clone();
    state.advance(&logits, &context).unwrap();
    fork.advance(&logits, &context).unwrap();
    assert_eq!(state.completed_steps(), 2);
    assert_eq!(state.candidates(), Some(&vec![0, 1]));
    assert_eq!(state.candidates(), fork.candidates());
    assert_eq!(state.into_random(), fork.into_random());
}

#[test]
fn failed_settlement_and_invalid_geometry_do_not_advance_state_or_randomness() {
    let context = context();
    let mut state = RefinementState::<Numeric>::new(
        Default::default(),
        NonZeroU32::new(2).unwrap(),
        TokenDomain::new(2),
        (),
        3,
        None,
        &context,
    )
    .unwrap();
    let initial = state.clone();
    assert!(state.advance(&vec![vec![0.0, 1.0]], &context).is_err());
    context.fail_settlement.set(true);
    assert!(state
        .advance(&vec![vec![0.0, 1.0], vec![2.0, 0.0]], &context)
        .is_err());
    assert_eq!(state.completed_steps(), 0);
    assert!(state.draft().is_none());
    assert_eq!(state.canvas(), initial.canvas());
    assert_eq!(state.into_random(), initial.into_random());
}

#[test]
fn schedule_and_json_admission_preserve_reference_indexing() {
    let policy = EntropyRefinementConfig::default();
    assert_eq!(policy.temperature(0).unwrap(), 0.8);
    assert!((policy.temperature(47).unwrap() - (0.4 + 0.4 / 48.0)).abs() < 1e-7);
    assert!(policy.temperature(48).is_err());
    assert!(
        serde_json::from_str::<EntropyRefinementConfig>(r#"{"max_denoising_steps":0}"#).is_err()
    );
    assert!(serde_json::from_str::<EntropyRefinementConfig>(r#"{"t_min":-1}"#).is_err());
}

#[test]
fn masked_policy_preserves_selected_tokens_scores_and_isolates_failed_steps() {
    use oi_kit_inference_core::refinement::{MaskedRefinementConfig, MaskedRefinementOptions};
    let context = context();
    let config: MaskedRefinementConfig = MaskedRefinementOptions {
        max_denoising_steps: 2,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let policy = RefinementPolicy::MaskedUnmasking {
        config,
        mask_token_id: 2,
    };
    let mut state = RefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(3).unwrap(),
        TokenDomain::new(3),
        (),
        7,
        None,
        &context,
    )
    .unwrap();
    assert_eq!(state.canvas(), &[2, 2, 2]);
    let first = vec![
        vec![4.0, 0.0, -20.0],
        vec![0.0, 3.0, -20.0],
        vec![0.0, 0.1, -20.0],
    ];
    state.advance(&first, &context).unwrap();
    assert_eq!(state.canvas(), &[0, 1, 2]);
    assert!(state.self_conditioning().is_none());
    assert!(!state.is_finished());
    let mut fork = state.clone();
    let second = vec![
        vec![0.0, 9.0, -20.0],
        vec![9.0, 0.0, -20.0],
        vec![5.0, 0.0, -20.0],
    ];
    context.fail_settlement.set(true);
    assert!(matches!(
        state.advance(&second, &context),
        Err(RefinementError::Backend("unresolved native failure"))
    ));
    assert_eq!(state.canvas(), &[0, 1, 2]);
    assert_eq!(state.completed_steps(), 1);
    context.fail_settlement.set(false);
    state.advance(&second, &context).unwrap();
    fork.advance(&second, &context).unwrap();
    assert_eq!(state.candidates(), Some(&vec![0, 1, 0]));
    assert_eq!(state.candidates(), fork.candidates());
    assert_eq!(state.final_scores().unwrap()[0], first[0]);
    assert_eq!(state.final_scores().unwrap()[1], first[1]);
    assert_eq!(state.final_scores().unwrap()[2], second[2]);
    assert_eq!(state.into_random(), 7);
}

#[test]
fn masked_policy_keeps_full_canvas_and_front_loads_short_schedule() {
    use oi_kit_inference_core::refinement::{
        MaskedRefinementConfig, MaskedRefinementOptions, RefinementCanvas,
    };
    let config: MaskedRefinementConfig = MaskedRefinementOptions {
        max_denoising_steps: 2,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    assert_eq!(
        [
            config.transfer_tokens(3, 0).unwrap(),
            config.transfer_tokens(3, 1).unwrap()
        ],
        [2, 1]
    );
    let layout = RefinementCanvas {
        seed_tokens: vec![Some(1), None, None, None],
        pinned_positions: vec![0],
    };
    let mut state = RefinementState::<Numeric>::new(
        RefinementPolicy::MaskedUnmasking {
            config,
            mask_token_id: 2,
        },
        NonZeroU32::new(4).unwrap(),
        TokenDomain::new(3),
        (),
        0,
        Some(&layout),
        &context(),
    )
    .unwrap();
    let scores = vec![vec![2.0, 0.0, -20.0]; 4];
    state.advance(&scores, &context()).unwrap();
    assert_eq!(state.canvas(), &[1, 0, 0, 2]);
    state.advance(&scores, &context()).unwrap();
    assert_eq!(state.candidates(), Some(&vec![1, 0, 0, 0]));
}

#[test]
fn constrained_masked_replacement_refines_only_the_dependent_suffix() {
    use super::block::BlockRefinementState;
    use oi_kit_inference_core::refinement::{
        GenerationPhase, MaskedRefinementOptions, RefinementCanvas,
    };
    let config = MaskedRefinementOptions {
        max_denoising_steps: 1,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let layout = std::sync::Arc::new(RefinementCanvas {
        seed_tokens: vec![None, None, None, Some(1)],
        pinned_positions: vec![3],
    });
    let mut block = BlockRefinementState::<Numeric>::new(
        RefinementPolicy::MaskedUnmasking {
            config,
            mask_token_id: 2,
        },
        NonZeroU32::new(4).unwrap(),
        TokenDomain::new(3),
        (),
        9,
        Some(layout),
    );
    let context = context();
    block.context_encoded(&context, None).unwrap();
    block
        .refine(&vec![vec![4.0, 0.0, -20.0]; 4], &context)
        .unwrap();
    assert_eq!(block.phase(), GenerationPhase::Finalization);
    assert_eq!(
        block.refinement().unwrap().candidates(),
        Some(&vec![0, 0, 0, 1])
    );
    block.finalize(vec![1], true, &context).unwrap();
    assert_eq!(block.phase(), GenerationPhase::Refinement);
    assert_eq!(block.refinement().unwrap().canvas(), &[1, 2, 2, 1]);
    let mut fork = block.clone();
    let updated = vec![vec![0.0, 5.0, -20.0]; 4];
    block.refine(&updated, &context).unwrap();
    fork.refine(&updated, &context).unwrap();
    assert_eq!(
        block.refinement().unwrap().candidates(),
        Some(&vec![1, 1, 1, 1])
    );
    assert_eq!(block.refinement().unwrap().completed_steps(), 2);
    assert_eq!(block.finalization_input().unwrap().1, 1);
    assert_eq!(
        block.finalization_input().unwrap(),
        fork.finalization_input().unwrap()
    );
}

#[test]
fn block_snapshots_preserve_finalization_and_encode_only_authoritative_tokens() {
    use super::block::BlockRefinementState;
    use oi_kit_inference_core::refinement::GenerationPhase;
    let context = context();
    let policy = EntropyRefinementOptions {
        max_denoising_steps: 1,
        t_min: 1.0,
        t_max: 1.0,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let mut state = BlockRefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(2).unwrap(),
        TokenDomain::new(2),
        (),
        3,
        None,
    );
    assert!(state.finalization_input().is_err());
    context.fail_settlement.set(true);
    assert!(state.context_encoded(&context, None).is_err());
    assert_eq!(state.phase(), GenerationPhase::Context);
    context.fail_settlement.set(false);
    state.context_encoded(&context, None).unwrap();
    assert_eq!(state.refinement().unwrap().canvas(), &vec![1, 0]);
    state
        .refine(&vec![vec![3.0, 0.0], vec![0.0, 4.0]], &context)
        .unwrap();
    assert_eq!(state.phase(), GenerationPhase::Finalization);
    assert_eq!(state.finalization_input().unwrap().1, 0);
    // A constrained first commitment replaces argmax 0. This token, rather than
    // the draft or noisy canvas, is retained for the next context invocation.
    state.finalize(vec![1], false, &context).unwrap();
    assert_eq!(state.continuation_context_tokens(1), Some(0));
    assert_eq!(state.continuation_context_tokens(2), Some(2));
    assert_eq!(state.continuation_context_tokens(4), Some(4));
    let mut restored = state.clone();
    let mut alternate = state.clone();
    alternate.finalize(vec![0], false, &context).unwrap();
    assert_eq!(alternate.authoritative_tokens(), &[vec![1], vec![0]]);
    assert_eq!(state.finalization_input().unwrap().1, 1);
    state.finalize(vec![1], false, &context).unwrap();
    restored.finalize(vec![1], false, &context).unwrap();
    assert_eq!(state.authoritative_tokens(), &[vec![1], vec![1]]);
    assert_eq!(state.phase(), GenerationPhase::Context);
    assert_eq!(state.block(), 1);
    assert_eq!(state.continuation_context_tokens(0), Some(0));
    assert_eq!(state.continuation_context_tokens(1), Some(2));
    assert_eq!(state.continuation_context_tokens(3), Some(4));
    assert!(state.finalize(vec![0], false, &context).is_err());
    state.context_encoded(&context, None).unwrap();
    restored.context_encoded(&context, None).unwrap();
    assert!(state.authoritative_tokens().is_empty());
    assert_eq!(state.refinement().unwrap().canvas(), &vec![1, 0]);
    assert_eq!(
        state.refinement().unwrap().canvas(),
        restored.refinement().unwrap().canvas()
    );
    state
        .refine(&vec![vec![3.0, 0.0], vec![0.0, 4.0]], &context)
        .unwrap();
    restored
        .refine(&vec![vec![3.0, 0.0], vec![0.0, 4.0]], &context)
        .unwrap();
    assert_eq!(
        state.finalization_input().unwrap(),
        restored.finalization_input().unwrap()
    );
}

#[test]
fn pinned_positions_preserve_seed_and_one_hot_feedback_across_iterations_and_forks() {
    let context = context();
    let policy = EntropyRefinementOptions {
        max_denoising_steps: 3,
        stability_threshold: 3,
        t_max: 1.0,
        t_min: 1.0,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let layout = oi_kit_inference_core::refinement::RefinementCanvas {
        seed_tokens: vec![Some(1), Some(0), Some(2)],
        pinned_positions: vec![0, 2],
    };
    let mut state = RefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(3).unwrap(),
        TokenDomain::new(3),
        (),
        0,
        Some(&layout),
        &context,
    )
    .unwrap();
    assert_eq!(state.canvas(), &[1, 0, 2]);
    let logits = vec![
        vec![100.0, -100.0, 0.0],
        vec![0.0, 3.0, 1.0],
        vec![90.0, 0.0, -20.0],
    ];
    let mut invalid_logits = logits.clone();
    invalid_logits[0][0] = f32::NAN;
    assert!(state.advance(&invalid_logits, &context).is_err());
    assert_eq!(state.completed_steps(), 0);
    state.advance(&logits, &context).unwrap();
    assert_eq!(state.draft().unwrap(), &[1, 1, 2]);
    assert_eq!(
        probabilities(&state.self_conditioning().unwrap()[0]),
        &[0.0, 1.0, 0.0]
    );
    assert_eq!(
        probabilities(&state.self_conditioning().unwrap()[2]),
        &[0.0, 0.0, 1.0]
    );
    let mut fork = state.clone();
    for _ in 0..2 {
        state.advance(&logits, &context).unwrap();
        fork.advance(&logits, &context).unwrap();
    }
    assert_eq!(state.candidates().unwrap(), &[1, 1, 2]);
    assert_eq!(state.canvas(), fork.canvas());
    assert_eq!(state.into_random(), fork.into_random());
    let invalid = oi_kit_inference_core::refinement::RefinementCanvas {
        seed_tokens: vec![Some(1), None, Some(2)],
        pinned_positions: vec![1],
    };
    assert!(RefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(3).unwrap(),
        TokenDomain::new(3),
        (),
        0,
        Some(&invalid),
        &context
    )
    .is_err());
}

#[test]
fn pinned_template_rows_do_not_dilute_confidence_of_unresolved_positions() {
    let context = context();
    let layout = oi_kit_inference_core::refinement::RefinementCanvas {
        seed_tokens: vec![Some(0), Some(0), None],
        pinned_positions: vec![0, 1],
    };
    let policy = EntropyRefinementOptions {
        max_denoising_steps: 4,
        confidence_threshold: 0.4,
        stability_threshold: 1,
        t_max: 1.0,
        t_min: 1.0,
        ..Default::default()
    }
    .try_into()
    .unwrap();
    let mut state = RefinementState::<Numeric>::new(
        policy,
        NonZeroU32::new(3).unwrap(),
        TokenDomain::new(2),
        (),
        0,
        Some(&layout),
        &context,
    )
    .unwrap();
    let scores = vec![vec![1.0, 0.0]; 3];
    state.advance(&scores, &context).unwrap();
    state.advance(&scores, &context).unwrap();
    assert!(
        !state.is_finished(),
        "the free row entropy exceeds 0.4 even though whole-canvas mean is below it"
    );
}
