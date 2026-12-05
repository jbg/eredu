//! MLX realization of backend-neutral token-sampling primitives.

use std::collections::HashMap;

use oi_kit_inference_core::sampling::{PenaltyConfig, SamplingBackend, TokenDomain};
use safemlx::{
    argmax_axis, array, error::Exception, ops::indexing::TryIndexOp, random, Array, Dtype, Stream,
};

use crate::backend::{nn::tensor::validate_token_domain, random::RandomState};
use crate::MlxTensor;
use oi_kit_inference_core::TokenFilter;

/// MLX token-sampling capability implementation.
#[derive(Debug, Clone, Copy)]
pub struct MlxSamplingBackend;

impl SamplingBackend for MlxSamplingBackend {
    fn mechanism_memory(
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
    ) -> Result<
        oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract,
        oi_kit_inference_nn::Error,
    > {
        if !matches!(
            invocation,
            oi_kit_inference_nn::mechanism_memory::MechanismInvocation::Sampling { .. }
        ) {
            return Err(oi_kit_inference_nn::Error::backend(
                "sampling memory requires a sampling invocation",
            ));
        }
        crate::backend::nn::memory::describe(invocation)
    }

    type Logits = MlxTensor;
    type Token = MlxTensor;
    type RandomState = RandomState;
    type Context = Stream;
    type Error = Exception;

    fn error(message: String) -> Self::Error {
        Exception::invalid_input(message)
    }

    fn validate_token(
        token: &Self::Token,
        domain: TokenDomain,
        stream: &Self::Context,
    ) -> Result<Self::Token, Self::Error> {
        if !matches!(token.as_array().dtype(), Dtype::Int32 | Dtype::Uint32) {
            return Err(Exception::invalid_input(format!(
                "token IDs must use int32 or uint32 storage, got {:?}",
                token.as_array().dtype()
            )));
        }
        let cardinality = i32::try_from(domain.cardinality())
            .map_err(|_| Exception::invalid_input("token domain exceeds MLX int32 range"))?;
        if cardinality <= 0 {
            return Err(Exception::invalid_input("token domain must be non-empty"));
        }
        validate_token_domain(token.as_array(), cardinality, None, stream)
            .map(MlxTensor::from_array)
    }

    fn scale_temperature(
        logits: &MlxTensor,
        temperature: f32,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        logits
            .as_array()
            .multiply(array!(1.0 / temperature), stream)
            .map(MlxTensor::from_array)
    }

    fn apply_penalties(
        logits: &MlxTensor,
        history: &[u32],
        penalties: PenaltyConfig,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        if history.is_empty() || penalties.is_identity() {
            return Ok(logits.clone());
        }

        let logits = logits.as_array();
        let vocab_size = logits.dim(-1) as usize;
        if vocab_size == 0 {
            return Ok(MlxTensor::from_array(logits.clone()));
        }
        let start = if penalties.repeat_last_n < 0 {
            0
        } else {
            history
                .len()
                .saturating_sub(penalties.repeat_last_n as usize)
        };
        let width = logits.size().min(vocab_size);
        let history = &history[start..];
        let limit = sparse_penalty_limit(vocab_size as u64);
        if penalties.repeat_penalty != 1.0
            && width > 0
            && limit > 0
            && history.len() as u64 <= limit
        {
            return sparse_penalties(logits, history, penalties, stream).map(MlxTensor::from_array);
        }
        let tokens = history
            .iter()
            .map(|&id| id as usize)
            .filter(|&id| id < width);
        // Every row uses the same history. Broadcast along the leading dimensions.
        let shape = if width == 0 {
            logits.shape()
        } else {
            &logits.shape()[logits.ndim() - 1..]
        };

        let mut adjusted = logits.clone();
        if penalties.repeat_penalty != 1.0 {
            let mut repeat_mask = vec![false; width];
            for token in tokens.clone() {
                repeat_mask[token] = true;
            }
            let mask = Array::from_slice(&repeat_mask, shape);
            let penalized = penalize_repeated(&adjusted, penalties.repeat_penalty, stream)?;
            adjusted = safemlx::ops::r#where(mask, penalized, adjusted, stream)?;
        }
        if penalties.frequency_penalty != 0.0 || penalties.presence_penalty != 0.0 {
            let mut counts = HashMap::<usize, usize>::new();
            for token in tokens {
                *counts.entry(token).or_default() += 1;
            }
            let mut additive = vec![0.0f32; width];
            for (token, count) in counts {
                additive[token] =
                    penalties.frequency_penalty * count as f32 + penalties.presence_penalty;
            }
            adjusted = adjusted.subtract(Array::from_slice(&additive, shape), stream)?;
        }
        Ok(MlxTensor::from_array(adjusted))
    }

    fn apply_top_k(logits: MlxTensor, top_k: i32, stream: &Stream) -> Result<MlxTensor, Exception> {
        let logits = logits.into_array();
        let vocab_size = logits.dim(-1);
        if top_k <= 0 || top_k >= vocab_size {
            return Ok(MlxTensor::from_array(logits));
        }
        let top_values = safemlx::ops::indexing::topk_axis(&logits, top_k, -1, stream)?;
        let threshold = top_values.min_axis(-1, true, stream)?;
        mask_logits(logits.lt(threshold, stream)?, logits, stream).map(MlxTensor::from_array)
    }

    fn apply_top_p(logits: MlxTensor, top_p: f32, stream: &Stream) -> Result<MlxTensor, Exception> {
        let logits = logits.into_array();
        if top_p >= 1.0 {
            return Ok(MlxTensor::from_array(logits));
        }
        let descending = safemlx::ops::argsort_axis(logits.negative(stream)?, -1, stream)?;
        let sorted = safemlx::ops::indexing::take_along_axis(&logits, &descending, -1, stream)?;
        let probabilities = safemlx::ops::softmax_axis(&sorted, -1, true, stream)?;
        let cumulative = probabilities.cumsum(-1, None, None, stream)?;
        let before = cumulative.subtract(probabilities, stream)?;
        let masked = mask_logits(
            before.gt(Array::from_f32(top_p.max(0.0)), stream)?,
            sorted,
            stream,
        )?;
        let fill = Array::full::<f32>(
            logits.shape(),
            Array::from_f32(logits.dtype().finfo_min()? as f32),
            stream,
        )?
        .as_dtype(logits.dtype(), stream)?;
        safemlx::ops::indexing::put_along_axis(&fill, &descending, &masked, -1, stream)
            .map(MlxTensor::from_array)
    }

    fn apply_min_p(logits: MlxTensor, min_p: f32, stream: &Stream) -> Result<MlxTensor, Exception> {
        let logits = logits.into_array();
        if min_p <= 0.0 {
            return Ok(MlxTensor::from_array(logits));
        }
        let probabilities = safemlx::ops::softmax_axis(&logits, -1, true, stream)?;
        let maximum = probabilities.max_axis(-1, true, stream)?;
        let threshold = maximum.multiply(Array::from_f32(min_p), stream)?;
        mask_logits(probabilities.lt(threshold, stream)?, logits, stream).map(MlxTensor::from_array)
    }

    fn apply_token_filter(
        logits: &MlxTensor,
        filter: &TokenFilter,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        let vocab_size = logits.as_array().dim(-1) as usize;
        let Some(allowed) = filter.allowed_mask_for(vocab_size).map_err(|e| {
            Exception::with_source(safemlx::error::BackendFailureKind::InvalidInput, e)
        })?
        else {
            return Ok(logits.clone());
        };
        let mask = Array::from_slice(allowed.as_ref(), &[vocab_size as i32]);
        safemlx::ops::r#where(
            mask,
            logits.as_array(),
            Array::from_f32(f32::NEG_INFINITY),
            stream,
        )
        .map(MlxTensor::from_array)
    }

    fn apply_mirostat(
        logits: &MlxTensor,
        history: &[u32],
        penalties: PenaltyConfig,
        temperature: f32,
        mu: f32,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        let vocab_size = logits.as_array().dim(-1) as usize;
        if vocab_size == 0 || logits.as_array().size() / vocab_size != 1 {
            return Err(Exception::invalid_input(
                "Mirostat V2 currently requires logits for exactly one sequence",
            ));
        }
        let logits = Self::apply_penalties(logits, history, penalties, stream)?;
        let scaled = Self::scale_temperature(&logits, temperature, stream)?;
        let scaled = scaled.into_array();
        let probabilities = safemlx::ops::softmax_axis(&scaled, -1, true, stream)?;
        let cutoff = Array::from_f32((-mu).exp2());
        let maximum = probabilities.max_axis(-1, true, stream)?;
        let cutoff_mask = probabilities.lt(&cutoff, stream)?;
        let best =
            argmax_axis!(&probabilities, -1, stream = stream)?.expand_dims_axes(&[-1], stream)?;
        let fallback =
            Array::full::<bool>(logits.as_array().shape(), Array::from_bool(true), stream)?;
        let keep_best = Array::full::<bool>(best.shape(), Array::from_bool(false), stream)?;
        let fallback =
            safemlx::ops::indexing::put_along_axis(&fallback, &best, &keep_best, -1, stream)?;
        let mask =
            safemlx::ops::r#where(cutoff.gt(maximum, stream)?, fallback, cutoff_mask, stream)?;
        mask_logits(mask, scaled, stream).map(MlxTensor::from_array)
    }

    fn sample_raw(
        logits: &MlxTensor,
        temperature: f32,
        random: Option<&mut RandomState>,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        if temperature == 0.0 {
            argmax_axis!(logits.as_array(), -1, stream = stream).map(MlxTensor::from_array)
        } else {
            let scaled = Self::scale_temperature(logits, temperature, stream)?;
            sample_categorical(scaled.as_array(), random, stream).map(MlxTensor::from_array)
        }
    }

    fn sample_processed(
        logits: &MlxTensor,
        temperature: f32,
        random: Option<&mut RandomState>,
        stream: &Stream,
    ) -> Result<MlxTensor, Exception> {
        if temperature == 0.0 {
            argmax_axis!(logits.as_array(), -1, stream = stream).map(MlxTensor::from_array)
        } else {
            sample_categorical(logits.as_array(), random, stream).map(MlxTensor::from_array)
        }
    }

    fn token_id(token: &MlxTensor, stream: &Stream) -> Result<u32, Exception> {
        token.as_array().clone().try_item::<u32>(stream)
    }

    fn token_ids<const N: usize>(
        tokens: [&MlxTensor; N],
        stream: &Stream,
    ) -> Result<[u32; N], Exception> {
        if N == 0 {
            return Ok([0; N]);
        }
        let arrays = tokens
            .into_iter()
            .map(|token| {
                let value = token.as_array();
                if value.size() != 1 || !matches!(value.dtype(), Dtype::Int32 | Dtype::Uint32) {
                    return Err(Exception::invalid_input(
                        "selected token must be one int32 or uint32 scalar",
                    ));
                }
                value.as_type::<u32>(stream)?.reshape(&[1], stream)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let packed = safemlx::ops::concatenate_axis(&arrays, 0, stream)?;
        // One dependency graph and host transfer for the whole decision group.
        let evaluated = packed.evaluated()?;
        let values = evaluated
            .try_to_vec::<u32>()
            .map_err(Exception::from_source)?;
        values
            .try_into()
            .map_err(|_| Exception::invalid_input("selected token group size differs"))
    }

    fn token_probability(
        logits: &MlxTensor,
        token: u32,
        stream: &Stream,
    ) -> Result<f32, Exception> {
        let logits = logits.as_array();
        let vocab_size = logits.dim(-1) as usize;
        if token as usize >= vocab_size {
            return Err(Exception::invalid_input(format!(
                "sampled token {token} exceeds vocabulary size {vocab_size}"
            )));
        }
        let probabilities = safemlx::ops::softmax_axis(logits, -1, true, stream)?;
        let selected = match probabilities.ndim() {
            1 => probabilities.try_index_device(token as i32, stream)?,
            2 => probabilities.try_index_device((0, token as i32), stream)?,
            3 => probabilities.try_index_device((0, 0, token as i32), stream)?,
            rank => {
                return Err(Exception::invalid_input(format!(
                    "Mirostat V2 processed logits must have rank 1, 2, or 3, got rank {rank}"
                )))
            }
        };
        selected.try_item::<f32>(stream)
    }
}

fn sample_categorical(
    logits: &Array,
    random: Option<&mut RandomState>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let random = random.ok_or_else(|| {
        Exception::invalid_input("random operations require an explicit PRNG key")
    })?;
    let key = random.next_key(stream)?;
    random::categorical(logits, None, None, &key, stream)
}

fn mask_logits(mask: Array, logits: Array, stream: &Stream) -> Result<Array, Exception> {
    let minimum = Array::from_f32(f32::NEG_INFINITY);
    safemlx::ops::r#where(mask, minimum, logits, stream)
}

// A compact gather and scatter pays off for short histories over wide vocabularies.
pub(crate) fn sparse_penalty_limit(vocabulary: u64) -> u64 {
    if vocabulary >= 65_536 {
        vocabulary / 32
    } else {
        0
    }
}

fn penalize_repeated(logits: &Array, penalty: f32, stream: &Stream) -> Result<Array, Exception> {
    safemlx::ops::r#where(
        logits.gt(Array::from_f32(0.0), stream)?,
        logits.divide(array!(penalty), stream)?,
        logits.multiply(array!(penalty), stream)?,
        stream,
    )
}

fn sparse_penalties(
    logits: &Array,
    history: &[u32],
    penalties: PenaltyConfig,
    stream: &Stream,
) -> Result<Array, Exception> {
    let width = logits.dim(-1) as u32;
    let mut ids = Vec::with_capacity(history.len());
    ids.extend(history.iter().copied().filter(|&id| id < width));
    ids.sort_unstable();
    let additive = if penalties.frequency_penalty != 0.0 || penalties.presence_penalty != 0.0 {
        let mut offsets = Vec::with_capacity(ids.len());
        offsets.extend(ids.chunk_by(|a, b| a == b).map(|group| {
            penalties.frequency_penalty * group.len() as f32 + penalties.presence_penalty
        }));
        Some(Array::from_slice(&offsets, &[offsets.len() as i32]))
    } else {
        None
    };
    ids.dedup();
    let count = ids.len() as i32;
    let ids = Array::from_slice(&ids, &[count]);
    let gathered = logits.take_axis(&ids, -1, stream)?;
    let mut selected = penalize_repeated(&gathered, penalties.repeat_penalty, stream)?;
    let output = if let Some(additive) = additive {
        selected = selected.subtract(additive, stream)?;
        // Subtraction also defines dtype promotion and device handling of subnormals
        // for vocabulary entries with a zero offset.
        logits.subtract(Array::from_f32(0.0), stream)?
    } else {
        logits.as_dtype(selected.dtype(), stream)?
    };
    if count == 0 {
        return Ok(output);
    }
    // Broadcast the same distinct vocabulary IDs across all leading dimensions.
    let mut shape = vec![1; logits.ndim()];
    *shape.last_mut().expect("vocabulary axis") = count;
    output.put_along_axis(ids.reshape(&shape, stream)?, selected, -1, stream)
}
