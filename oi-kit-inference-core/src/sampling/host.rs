//! Numerical sampling over one owned host vocabulary row.

use std::sync::Arc;

use crate::{
    sampling::{PenaltyConfig, SamplingBackend, TokenDomain},
    BackendFailure, BackendFailureKind, TokenFilter,
};
use oi_kit_inference_nn::mechanism_memory::{
    MechanismBacking, MechanismBytes, MechanismInvocation, MechanismMemoryContract,
    MechanismPlacement, MechanismStorage, MechanismStorageRole, SamplingMode, StorageRetention,
};

use super::host_random::HostRandomState;

/// One FP32 vocabulary row. Negative infinity denotes an excluded token.
#[derive(Clone)]
pub struct HostScores(Arc<Vec<f32>>);

impl HostScores {
    /// Takes ownership of a nonempty, token-addressable score row.
    pub fn from_row(scores: Vec<f32>) -> Result<Self, BackendFailure> {
        HostScoreRow::new(&scores)?;
        Ok(Self(Arc::new(scores)))
    }

    /// Shares a complete vocabulary row already owned by another host score container.
    pub fn from_shared_row(scores: Arc<Vec<f32>>) -> Result<Self, BackendFailure> {
        HostScoreRow::new(&scores)?;
        Ok(Self(scores))
    }

    /// Shares the row's storage. Mutating a shared row uses copy-on-write.
    pub fn shared_values(&self) -> Arc<Vec<f32>> {
        Arc::clone(&self.0)
    }

    /// Borrows the row in vocabulary order.
    pub fn values(&self) -> &[f32] {
        self.0.as_slice()
    }

    /// Filters an owned row in place when unique. Shared rows retain their original scores.
    pub fn apply_token_filter(mut self, filter: &TokenFilter) -> Result<Self, BackendFailure> {
        if let Some(mask) = filter
            .allowed_mask_for(self.0.len())
            .map_err(BackendFailure::from_error)?
        {
            mask_scores(Arc::make_mut(&mut self.0).as_mut_slice(), &mask);
        }
        self.best()?;
        Ok(self)
    }

    /// Estimates retained row storage.
    pub fn retained_bytes(&self) -> Option<u64> {
        (self.0.capacity() as u64)
            .checked_mul(size_of::<f32>() as u64)?
            .checked_add(
                (size_of::<Self>() + size_of::<Vec<f32>>() + 2 * size_of::<usize>()) as u64,
            )
    }

    /// Computes the log weights of the positive difference of two normalized rows.
    pub fn positive_difference(&self, draft: &Self) -> Result<Option<Self>, BackendFailure> {
        if self.0.len() != draft.0.len() {
            return Err(invalid("speculative vocabulary widths differ"));
        }
        let (target_max, target_mass) = self.normalization()?;
        let (draft_max, draft_mass) = draft.normalization()?;
        let mut nonempty = false;
        let scores = self
            .0
            .iter()
            .zip(draft.0.iter())
            .map(|(&target, &draft)| {
                let mass = weight(target, target_max) / target_mass
                    - weight(draft, draft_max) / draft_mass;
                if mass > 0.0 {
                    nonempty = true;
                    mass.ln() as f32
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        nonempty.then(|| Self::from_row(scores)).transpose()
    }

    fn scaled_temperature(mut self, temperature: f32) -> Result<Self, BackendFailure> {
        validate_temperature(temperature)?;
        if temperature != 1.0 {
            scale_scores(Arc::make_mut(&mut self.0).as_mut_slice(), temperature)?;
        }
        Ok(self)
    }

    fn as_row(&self) -> HostScoreRow<'_> {
        HostScoreRow(&self.0)
    }

    fn best(&self) -> Result<(u32, f32), BackendFailure> {
        self.as_row().best()
    }

    /// Returns the maximum and max-shifted probability mass.
    pub fn normalization(&self) -> Result<(f32, f64), BackendFailure> {
        self.as_row().normalization()
    }
}

/// A borrowed, token-addressable vocabulary row for read-only sampling.
#[derive(Clone, Copy)]
pub struct HostScoreRow<'a>(&'a [f32]);

impl<'a> HostScoreRow<'a> {
    /// Borrows a nonempty row whose token IDs fit in a u32.
    pub fn new(scores: &'a [f32]) -> Result<Self, BackendFailure> {
        if scores.is_empty() || u32::try_from(scores.len() - 1).is_err() {
            return Err(invalid(
                "sampling requires a nonempty token-addressable score row",
            ));
        }
        Ok(Self(scores))
    }

    /// Checks that at least one score is finite and all others are finite or excluded.
    pub fn validate(&self) -> Result<(), BackendFailure> {
        self.best().map(|_| ())
    }

    pub(super) fn best(&self) -> Result<(u32, f32), BackendFailure> {
        let mut best = None;
        for (index, &score) in self.0.iter().enumerate() {
            if score == f32::NEG_INFINITY {
                continue;
            }
            if !score.is_finite() {
                return Err(invalid("non-finite score in the admitted vocabulary"));
            }
            if best.is_none_or(|(_, maximum)| score > maximum) {
                best = Some((index as u32, score));
            }
        }
        best.ok_or_else(|| invalid("no finite score in the admitted vocabulary"))
    }

    pub(super) fn top_k_threshold(
        &self,
        k: usize,
        ordered: &mut Vec<f32>,
    ) -> Result<f32, BackendFailure> {
        if k == 1 {
            return Ok(self.best()?.1);
        }
        // -infinity excludes a token. NaN and positive infinity are invalid.
        if !self.0.iter().all(|&score| score <= f32::MAX) {
            return Err(invalid("non-finite score in the admitted vocabulary"));
        }
        let capacity = top_k_scratch_scores(self.0.len() as u64, k as u64) as usize;
        ordered.clear();
        ordered.reserve_exact(capacity);
        // Seed both ends so an increasing or decreasing row needs no further partitions.
        let (first, rest) = self.0.split_at(k);
        let (middle, last) = rest.split_at(self.0.len() - capacity);
        ordered.extend_from_slice(first);
        ordered.extend_from_slice(last);
        let partition = |scores: &mut Vec<f32>| {
            let (_, threshold, _) = scores
                .select_nth_unstable_by(k - 1, |a, b| b.partial_cmp(a).expect("validated scores"));
            let threshold = *threshold;
            scores.truncate(k);
            threshold
        };
        // Keep the best k candidates. Only a strictly better score can raise
        // the threshold, so ties need no space in the next partition.
        let mut threshold = partition(ordered);
        for &score in middle {
            if score > threshold {
                ordered.push(score);
                if ordered.len() == capacity {
                    threshold = partition(ordered);
                }
            }
        }
        if ordered.len() > k {
            threshold = partition(ordered);
        }
        if threshold == f32::NEG_INFINITY && ordered.iter().all(|&s| s == f32::NEG_INFINITY) {
            return Err(invalid("no finite score in the admitted vocabulary"));
        }
        Ok(threshold)
    }

    /// Returns the maximum and max-shifted probability mass.
    pub fn normalization(&self) -> Result<(f32, f64), BackendFailure> {
        let (_, maximum) = self.best()?;
        Ok((maximum, self.mass(maximum)))
    }

    fn mass(&self, maximum: f32) -> f64 {
        self.0.iter().map(|&score| weight(score, maximum)).sum()
    }

    /// Selects from processed logits, drawing from the supplied stream for stochastic sampling.
    pub fn sample_processed(
        &self,
        temperature: f32,
        random: Option<&mut HostRandomState>,
    ) -> Result<u32, BackendFailure> {
        if temperature == 0.0 {
            return Ok(self.best()?.0);
        }
        let (max, mass) = self.normalization()?;
        let random =
            random.ok_or_else(|| invalid("stochastic sampling requires a random stream"))?;
        let draw = random.unit_interval() * mass;
        let mut cumulative = 0.0;
        let mut last = None;
        for (id, &score) in self.0.iter().enumerate() {
            let mass = weight(score, max);
            if mass > 0.0 {
                last = Some(id as u32);
                cumulative += mass;
                if draw < cumulative {
                    return Ok(id as u32);
                }
            }
        }
        last.ok_or_else(|| invalid("no positive mass in the admitted vocabulary"))
    }
}

// For a wide top-k, partitioning the whole row once avoids repeatedly selecting large prefixes.
fn top_k_scratch_scores(vocabulary: u64, k: u64) -> u64 {
    if k > vocabulary / 4 {
        vocabulary
    } else {
        2 * k
    }
}

pub(super) fn mask_scores(scores: &mut [f32], mask: &[bool]) {
    for (score, &allowed) in scores.iter_mut().zip(mask) {
        if !allowed {
            *score = f32::NEG_INFINITY;
        }
    }
}

pub(super) fn validate_mirostat_mu(mu: f32) -> Result<(), BackendFailure> {
    if !mu.is_finite() {
        return Err(invalid("Mirostat surprise cutoff must be finite"));
    }
    Ok(())
}

pub(super) fn filter_mirostat(scores: &mut [f32], mu: f32) -> Result<(), BackendFailure> {
    let row = HostScoreRow::new(scores)?;
    let (best, max) = row.best()?;
    let cutoff = (-f64::from(mu)).exp2() * row.mass(max);
    for (id, score) in scores.iter_mut().enumerate() {
        if id != best as usize && weight(*score, max) < cutoff {
            *score = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

pub(super) fn filter_min_p(scores: &mut [f32], p: f32, maximum: f32) {
    for score in scores {
        if weight(*score, maximum) < f64::from(p) {
            *score = f32::NEG_INFINITY;
        }
    }
}

pub(super) fn filter_top_p(
    scores: &mut [f32],
    p: f32,
    max: f32,
    mass: f64,
    indices: &mut Vec<u32>,
) {
    let target = f64::from(p.max(0.0)) * mass;
    // The total weight below this score is at most the allowed tail mass,
    // even if every vocabulary entry lies in the tail.
    let finite = scores.iter().filter(|&&s| s != f32::NEG_INFINITY).count();
    let mut floor = if finite <= 256 {
        // A prior filter can leave just a handful of IDs to rank.
        f32::MIN
    } else {
        let tail_per_token = (mass - target) / finite as f64;
        (f64::from(max) + tail_per_token.ln()) as f32
    };
    loop {
        indices.clear();
        let candidates = if floor == f32::MIN {
            finite
        } else {
            scores.iter().filter(|&&score| score >= floor).count()
        };
        indices.reserve(candidates);
        indices.extend(
            scores
                .iter()
                .enumerate()
                .filter_map(|(id, &score)| (score >= floor).then_some(id as u32)),
        );
        indices.sort_unstable_by(|&a, &b| {
            scores[b as usize]
                .partial_cmp(&scores[a as usize])
                .expect("validated scores")
                .then(a.cmp(&b))
        });
        let mut cumulative = 0.0;
        if let Some(last) = indices.iter().position(|&id| {
            cumulative += weight(scores[id as usize], max);
            cumulative > target
        }) {
            if candidates < finite {
                exclude_below(scores, floor);
            }
            for &id in &indices[last + 1..] {
                scores[id as usize] = f32::NEG_INFINITY;
            }
            return;
        }
        if candidates == finite {
            return;
        }
        // Rounding in the mass estimate or score floor may require the tail.
        // Repeat the exact ranked sum with every finite candidate in that case.
        floor = f32::MIN;
    }
}

pub(super) fn exclude_below(scores: &mut [f32], threshold: f32) {
    for score in scores {
        if *score < threshold {
            *score = f32::NEG_INFINITY;
        }
    }
}

fn weight(score: f32, maximum: f32) -> f64 {
    (f64::from(score) - f64::from(maximum)).exp()
}

fn invalid(detail: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> BackendFailure {
    BackendFailure::new(
        BackendFailureKind::InvalidInput,
        std::io::Error::other(detail),
    )
}

// A short sorted history avoids clearing and scanning the whole vocabulary.
const SPARSE_HISTORY_RATIO: u64 = 1024;

/// Shared sampling arithmetic for a single host score row.
pub struct HostSampling;

impl HostSampling {
    /// Scales host scores in place, preserving exclusions and FP64 division.
    /// Discard the buffer if a score overflows during scaling.
    pub fn scale_temperature_in_place(
        scores: &mut [f32],
        temperature: f32,
    ) -> Result<(), BackendFailure> {
        validate_temperature(temperature)?;
        if temperature != 1.0 {
            scale_scores(scores, temperature)?;
        }
        Ok(())
    }
}

fn validate_temperature(temperature: f32) -> Result<(), BackendFailure> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(invalid("sampling temperature must be finite and positive"));
    }
    Ok(())
}

fn scale_scores(scores: &mut [f32], temperature: f32) -> Result<(), BackendFailure> {
    for score in scores {
        if *score != f32::NEG_INFINITY {
            *score = (f64::from(*score) / f64::from(temperature)) as f32;
            if !score.is_finite() {
                return Err(invalid("temperature scaling produced a non-finite score"));
            }
        }
    }
    Ok(())
}

pub(super) fn penalty_window(history: &[u32], penalties: PenaltyConfig) -> &[u32] {
    if penalties.is_identity() {
        return &[];
    }
    let start = usize::try_from(penalties.repeat_last_n)
        .map_or(0, |count| history.len().saturating_sub(count));
    &history[start..]
}

// Each row receives the same history. Count the occurrences once for the batch.
pub(super) fn with_penalized_rows(
    scores: &mut [f32],
    width: usize,
    history: &[u32],
    penalties: PenaltyConfig,
    mut finish: impl FnMut(&mut [f32]) -> Result<(), BackendFailure>,
) -> Result<(), BackendFailure> {
    if history.is_empty() {
        return scores.chunks_exact_mut(width).try_for_each(finish);
    }
    let apply = |score: &mut f32, count: usize| -> Result<(), BackendFailure> {
        if *score == f32::NEG_INFINITY {
            return Ok(());
        }
        *score = if *score > 0.0 {
            *score / penalties.repeat_penalty
        } else {
            *score * penalties.repeat_penalty
        };
        *score -= penalties.frequency_penalty * count as f32 + penalties.presence_penalty;
        if !score.is_finite() {
            return Err(invalid("penalties produced a non-finite score"));
        }
        Ok(())
    };
    if history.len() <= width / SPARSE_HISTORY_RATIO as usize {
        let mut ids = history.to_vec();
        ids.sort_unstable();
        for row in scores.chunks_exact_mut(width) {
            for run in ids.chunk_by(|a, b| a == b) {
                if let Some(score) = row.get_mut(run[0] as usize) {
                    apply(score, run.len())?;
                }
            }
            finish(row)?;
        }
    } else {
        let mut counts = vec![0usize; width];
        for &token in history {
            if let Some(count) = counts.get_mut(token as usize) {
                *count += 1;
            }
        }
        for row in scores.chunks_exact_mut(width) {
            for (score, &count) in row.iter_mut().zip(&counts) {
                if count != 0 {
                    apply(score, count)?;
                }
            }
            finish(row)?;
        }
    }
    Ok(())
}

impl SamplingBackend for HostSampling {
    type Logits = HostScores;
    type Token = u32;
    type RandomState = HostRandomState;
    type Context = ();
    type Error = BackendFailure;

    fn mechanism_memory(
        invocation: &MechanismInvocation,
    ) -> Result<MechanismMemoryContract, oi_kit_inference_nn::Error> {
        let MechanismInvocation::Sampling {
            rows: 1,
            vocabulary,
            element,
            mode,
            top_k,
            top_p,
            min_p,
            penalties,
            history,
        } = *invocation
        else {
            return Err(oi_kit_inference_nn::Error::backend(
                "host sampling expects one vocabulary row",
            ));
        };
        let values = invocation.logical_values()?;
        let mut storage = Vec::new();
        let mut scratch = |name: &str,
                           count: u64,
                           bytes: usize,
                           conditional: bool|
         -> Result<(), oi_kit_inference_nn::Error> {
            let bytes = count.checked_mul(bytes as u64).ok_or_else(|| {
                oi_kit_inference_nn::Error::backend("host sampling workspace overflows")
            })?;
            storage.push(MechanismStorage {
                name: name.into(),
                role: MechanismStorageRole::Scratch,
                payload: MechanismBytes {
                    lower: if conditional { 0 } else { bytes },
                    upper: Some(bytes),
                },
                capacity: MechanismBytes::unknown(if conditional { 0 } else { bytes }),
                backing: MechanismBacking::Invocation,
                placement: MechanismPlacement::Host,
                retention: StorageRetention::NativeCompletion,
                detail: "host vocabulary sampling buffer".into(),
            });
            Ok(())
        };
        scratch("host_score_row", vocabulary, size_of::<f32>(), false)?;
        if element != oi_kit_inference_nn::TensorElementType::F32 {
            scratch("score_conversion", vocabulary, size_of::<f32>(), true)?;
        }
        // A closed token filter can copy the row even for greedy sampling.
        scratch("filtered_score_row", vocabulary, size_of::<f32>(), true)?;
        if penalties || mode != SamplingMode::Greedy || top_k > 0 || top_p || min_p {
            scratch("transformed_score_row", vocabulary, size_of::<f32>(), true)?;
        }
        if penalties {
            if history <= vocabulary / SPARSE_HISTORY_RATIO {
                scratch("history_counts", history, size_of::<u32>(), true)?;
            } else {
                scratch("history_counts", vocabulary, size_of::<usize>(), true)?;
            }
        }
        if top_k > 1 && top_k < vocabulary {
            scratch(
                "top_k_threshold",
                top_k_scratch_scores(vocabulary, top_k),
                size_of::<f32>(),
                false,
            )?;
        }
        if top_p {
            scratch("top_p_order", vocabulary, size_of::<u32>(), true)?;
        }
        Ok(MechanismMemoryContract {
            values,
            storage,
            missing: vec!["allocator capacity, score extraction layout, controller mask backing and inline request state".into()],
        })
    }

    fn error(message: String) -> BackendFailure {
        invalid(message)
    }

    fn validate_token(token: &u32, domain: TokenDomain, _: &()) -> Result<u32, BackendFailure> {
        if (*token as usize) < domain.cardinality() {
            Ok(*token)
        } else {
            Err(invalid("token is outside the admitted vocabulary"))
        }
    }

    fn scale_temperature(
        logits: &HostScores,
        temperature: f32,
        _: &(),
    ) -> Result<HostScores, BackendFailure> {
        logits.clone().scaled_temperature(temperature)
    }

    fn apply_penalties(
        logits: &HostScores,
        history: &[u32],
        penalties: PenaltyConfig,
        _: &(),
    ) -> Result<HostScores, BackendFailure> {
        let history = penalty_window(history, penalties);
        let mut output = logits.clone();
        if !history.is_empty() {
            let width = output.0.len();
            with_penalized_rows(
                Arc::make_mut(&mut output.0).as_mut_slice(),
                width,
                history,
                penalties,
                |_| Ok(()),
            )?;
        }
        Ok(output)
    }

    fn apply_top_k(mut logits: HostScores, k: i32, _: &()) -> Result<HostScores, BackendFailure> {
        if k <= 0 || k as usize >= logits.0.len() {
            return Ok(logits);
        }
        let threshold = logits
            .as_row()
            .top_k_threshold(k as usize, &mut Vec::new())?;
        exclude_below(Arc::make_mut(&mut logits.0).as_mut_slice(), threshold);
        Ok(logits)
    }

    fn apply_top_p(mut logits: HostScores, p: f32, _: &()) -> Result<HostScores, BackendFailure> {
        if p >= 1.0 {
            return Ok(logits);
        }
        let (max, mass) = logits.normalization()?;
        filter_top_p(
            Arc::make_mut(&mut logits.0).as_mut_slice(),
            p,
            max,
            mass,
            &mut Vec::new(),
        );
        Ok(logits)
    }

    fn apply_min_p(mut logits: HostScores, p: f32, _: &()) -> Result<HostScores, BackendFailure> {
        if p <= 0.0 {
            return Ok(logits);
        }
        let (_, maximum) = logits.best()?;
        filter_min_p(Arc::make_mut(&mut logits.0).as_mut_slice(), p, maximum);
        Ok(logits)
    }

    fn apply_token_filter(
        logits: &HostScores,
        filter: &TokenFilter,
        _: &(),
    ) -> Result<HostScores, BackendFailure> {
        logits.clone().apply_token_filter(filter)
    }

    fn apply_mirostat(
        logits: &HostScores,
        history: &[u32],
        penalties: PenaltyConfig,
        temperature: f32,
        mu: f32,
        context: &(),
    ) -> Result<HostScores, BackendFailure> {
        validate_mirostat_mu(mu)?;
        let logits = Self::apply_penalties(logits, history, penalties, context)?;
        let mut logits = logits.scaled_temperature(temperature)?;
        filter_mirostat(Arc::make_mut(&mut logits.0).as_mut_slice(), mu)?;
        Ok(logits)
    }

    fn sample_raw(
        logits: &HostScores,
        temperature: f32,
        random: Option<&mut HostRandomState>,
        context: &(),
    ) -> Result<u32, BackendFailure> {
        if temperature == 0.0 {
            return Ok(logits.best()?.0);
        }
        let scaled = Self::scale_temperature(logits, temperature, context)?;
        Self::sample_processed(&scaled, temperature, random, context)
    }

    fn sample_processed(
        logits: &HostScores,
        temperature: f32,
        random: Option<&mut HostRandomState>,
        _: &(),
    ) -> Result<u32, BackendFailure> {
        logits.as_row().sample_processed(temperature, random)
    }

    fn token_id(token: &u32, _: &()) -> Result<u32, BackendFailure> {
        Ok(*token)
    }

    fn token_probability(logits: &HostScores, token: u32, _: &()) -> Result<f32, BackendFailure> {
        let (max, mass) = logits.normalization()?;
        let score = *logits
            .0
            .get(token as usize)
            .ok_or_else(|| invalid("token is outside the admitted vocabulary"))?;
        Ok((weight(score, max) / mass) as f32)
    }
}
