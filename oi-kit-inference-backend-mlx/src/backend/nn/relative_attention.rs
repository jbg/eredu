//! Native profile gathering shared by contiguous and blockwise attention.
use crate::MlxTensor;
use oi_kit_inference_nn::{Error as ComputeError, RelativeAttentionInput};
use safemlx::{
    error::Exception,
    ops::{
        arange, broadcast_to, clip,
        indexing::{take_along_axis, TryIndexOp},
        maximum, r#where,
    },
    Array, Dtype, Stream,
};

#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod matrix_prefill;

/// Score slots for the union of consecutive causal windows. The lower edge
/// rounds down to a reduction-lane boundary. A retained cache can start
/// partway through the first group of lanes.
pub(super) fn relative_tile_span(
    positions: i32,
    visible: i32,
    queries: i32,
    lanes: i32,
    leading: i32,
) -> i32 {
    let span = (i64::from(positions) + i64::from(leading))
        .min(i64::from(visible) + i64::from(queries - 1) + i64::from(lanes - 1));
    ((span + i64::from(lanes - 1)) / i64::from(lanes) * i64::from(lanes)) as i32
}

pub(crate) struct RelativeAttentionKernel {
    pub queries: Array,
    profiles: Array,
    query_start: i32,
    scaling: Option<Array>,
}

impl RelativeAttentionKernel {
    pub fn new(
        input: &RelativeAttentionInput<'_, MlxTensor>,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        input
            .validate()
            .map_err(|error| Exception::custom(error.to_string()))?;
        let mut queries = input.queries.as_array().clone();
        let query_len = queries.dim(2);
        let end = input
            .query_offset
            .checked_add(query_len)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Exception::custom("relative query position overflow"))?;
        if input.query_offset < 0 {
            return Err(Exception::custom("negative relative query position"));
        }
        let scaling = if input.window.is_none() {
            input
                .log_scaling_floor
                .map(|floor| {
                    let positions = arange::<i32, i32>(input.query_offset + 1, end, 1, stream)?;
                    let ratio = positions
                        .as_dtype(Dtype::Float32, stream)?
                        .divide(Array::from_f32(floor as f32), stream)?;
                    let ratio = maximum(ratio, Array::from_f32(1.0), stream)?;
                    let tau = ratio
                        .log(stream)?
                        .multiply(Array::from_f32(input.log_scaling_alpha), stream)?;
                    tau.add(Array::from_f32(1.0), stream)?
                        .reshape(&[1, 1, query_len, 1], stream)
                })
                .transpose()?
        } else {
            None
        };
        if let Some(scale) = &scaling {
            queries = queries.multiply(scale, stream)?;
        }
        Ok(Self {
            queries,
            profiles: input.profiles.as_array().clone(),
            query_start: input.query_offset,
            scaling,
        })
    }

    /// Computes BF16 relative attention using the original GQA cache strides.
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    pub(super) fn attend_bf16_metal(
        &self,
        input: &RelativeAttentionInput<'_, MlxTensor>,
        stream: &Stream,
    ) -> Result<Option<Array>, Exception> {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        let keys = input.keys.as_array();
        let values = input.values.as_array();
        let Some(sinks) = input.sinks.map(MlxTensor::as_array) else {
            return Ok(None);
        };
        let width = self.queries.dim(3);
        let positions = keys.dim(2);
        // Three keys plus the sink supply all four softmax lanes. This fused
        // input-score reduction covers histories through 4,096 retained keys.
        if input.arithmetic != oi_kit_inference_nn::AttentionArithmetic::InputScores
            || self.scaling.is_some()
            || [&self.queries, keys, values, &self.profiles, sinks]
                .iter()
                .any(|v| v.dtype() != Dtype::Bfloat16)
            || width % 32 != 0
            || width > 256
            || !(3..=4096).contains(&positions)
            || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
        {
            return Ok(None);
        }
        let offsets = Array::from_slice(
            &[
                input.query_offset,
                input.key_offset,
                input.window.unwrap_or(i32::MAX),
            ],
            &[3],
        );
        let scale = Array::from_slice(&[input.scale], &[1]);
        let banks = self
            .queries
            .dim(0)
            .checked_mul(self.queries.dim(1))
            .ok_or_else(|| Exception::custom("relative attention head count overflows"))?;
        let rows = self.queries.dim(2);
        let visible = positions.min(input.window.unwrap_or(positions));
        const MAX_SCORE_SLOTS: i32 = 32 * 1024 / 4;
        let capacity = |tile| {
            let span = relative_tile_span(positions, visible, tile, 4, 0);
            // Bucket dense prompts without reserving a whole extra power of two
            // of threadgroup memory. A cropped window already has a fixed span.
            if visible == positions {
                ((span + 255) / 256) * 256
            } else {
                span
            }
        };
        let matrix = matrix_prefill::eligible(keys, width, rows, visible);
        // Each query tile keeps paired BF16 scores locally through 1,024 visible keys.
        // Larger histories use the same matrix fragments with a bounded exchange.
        let blocked_scores = matrix && visible > 1024;
        let tile = if matrix {
            8
        } else {
            [4, 2]
                .into_iter()
                .find(|&tile| {
                    rows >= tile && positions >= 128 && tile * capacity(tile) <= MAX_SCORE_SLOTS
                })
                .unwrap_or(1)
        };
        let capacity = if matrix {
            (visible as u32).next_power_of_two() as i32
        } else if tile == 1 {
            (positions as u32).next_power_of_two() as i32
        } else {
            capacity(tile)
        };
        // A fused vector launch has only one workgroup per head. At low head
        // counts split the value pass across independent eight-channel stripes.
        let split_values = rows == 1 && width == 128 && banks <= 32 && positions >= 128;
        // A single long query exposes only one workgroup per head. Give its
        // independent key dots more lanes without increasing per-row scratch.
        let threads = if split_values || (rows == 1 && positions >= 512 && width <= 128) {
            1024
        } else if blocked_scores || tile == 1 {
            128
        } else {
            256
        };
        let finite_banks = if tile > 1 {
            values.is_finite(stream)?.all_axes(&[2, 3], None, stream)?
        } else {
            // The single-row specialization visits the entire value history.
            scale.clone()
        };
        let config = CustomKernelConfig::new()
            .with_template_arg_int("QUERY_TILE", tile)
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("THREADS", threads)
            .with_template_arg_int("CAPACITY", capacity)
            .with_grid([threads, (rows - 1) / tile + 1, banks])
            .with_thread_group([threads, 1, 1]);
        let config = if matrix {
            config
        } else {
            config.with_template_arg_bool("PUBLISH_PROBABILITIES", split_values)
        };
        let probabilities_shape = [self.queries.dim(0), self.queries.dim(1), positions];
        let output_shape = if split_values {
            probabilities_shape.as_slice()
        } else {
            self.queries.shape()
        };
        let config = config.with_output_arg(output_shape, Dtype::Bfloat16);
        let inputs = [
            &self.queries,
            keys,
            values,
            &self.profiles,
            sinks,
            &offsets,
            &scale,
            &finite_banks,
        ];
        let names = [
            "q",
            "k",
            "v",
            "profiles",
            "sinks",
            "offsets",
            "scale",
            "finite_banks",
        ];
        thread_local! {
            static VECTOR: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
            static MATRIX: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
            static BLOCKED: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        let pairs = matrix
            .then(|| matrix_prefill::pack(keys, values, stream))
            .transpose()?;
        let (cache, name, source, header) = if blocked_scores {
            (
                &BLOCKED,
                "bf16_blocked_matrix_attention",
                concat!(
                    include_str!("bf16_matrix_attention.metal"),
                    include_str!("relative_attention/blocked_scores.metal")
                ),
                matrix_prefill::header(),
            )
        } else if matrix {
            (
                &MATRIX,
                "bf16_matrix_attention",
                concat!(
                    include_str!("bf16_matrix_attention.metal"),
                    include_str!("relative_attention/paired_scores.metal")
                ),
                matrix_prefill::header(),
            )
        } else {
            (
                &VECTOR,
                "bf16_relative_attention",
                include_str!("bf16_relative_attention.metal"),
                super::arithmetic::metal_arithmetic_header(),
            )
        };
        let result = cache.with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    name,
                    names.into_iter().chain(pairs.as_ref().map(|_| "pairs")),
                    ["output"],
                    source,
                    header,
                    false,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("relative attention kernel initialized")
                .apply_one_device(inputs.into_iter().chain(pairs.as_ref()), &config, stream)
        })?;
        if !split_values {
            return Ok(Some(result));
        }
        thread_local! { static VALUES: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_grid([32, width / 8, banks])
            .with_thread_group([32, 1, 1])
            .with_output_arg(self.queries.shape(), Dtype::Bfloat16);
        VALUES.with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "bf16_relative_values",
                    ["probs", "v"],
                    ["output"],
                    include_str!("relative_attention/decode_values.metal"),
                    "",
                    false,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("relative value kernel initialized")
                .apply_one_device([&result, values], &config, stream)
                .map(Some)
        })
    }

    /// Scores positions directly when the ordered Metal kernel supports the inputs.
    pub(super) fn attend_ordered_metal(
        &self,
        input: &RelativeAttentionInput<'_, MlxTensor>,
        sinks: &Array,
        stream: &Stream,
    ) -> Result<Option<MlxTensor>, ComputeError> {
        if self.scaling.is_some() {
            return Ok(None);
        }
        if let Some(output) =
            super::ordered_f32::prepared_relative_decode(&self.queries, input, sinks, stream)
                .map_err(ComputeError::classified)?
        {
            return Ok(Some(MlxTensor::from_array(output)));
        }
        if let Some(values) =
            super::ordered_f32::relative_prefill(&self.queries, input, sinks, stream)
                .map_err(ComputeError::classified)?
        {
            return input
                .apply_output_gate(MlxTensor::from_array(values), stream)
                .map(Some);
        }
        let Some(scores) =
            super::ordered_f32::relative_attention_scores(&self.queries, input, sinks, stream)
                .map_err(ComputeError::classified)?
        else {
            return Ok(None);
        };
        let values = self
            .attend_ordered_values(input, &scores, stream)
            .map_err(ComputeError::classified)?;
        input
            .apply_output_gate(MlxTensor::from_array(values), stream)
            .map(Some)
    }

    /// Computes relative FP32 scores with the learned sink centered in the bias.
    pub(super) fn attend_ordered(
        &self,
        input: &RelativeAttentionInput<'_, MlxTensor>,
        bias: &Array,
        sinks: &Array,
        valid: &Array,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        use super::ordered_f32;
        let scores = ordered_f32::attention_product(
            &self.queries,
            input.keys.as_array(),
            false,
            16,
            stream,
        )?;
        let centered_bias = bias.subtract(sinks, stream)?;
        let scores = scores
            .multiply(Array::from_f32(input.scale), stream)?
            .add(&centered_bias, stream)?;
        let scores = r#where(valid, scores, Array::from_f32(f32::NEG_INFINITY), stream)?;
        self.attend_ordered_values(input, &scores, stream)
    }

    fn attend_ordered_values(
        &self,
        input: &RelativeAttentionInput<'_, MlxTensor>,
        scores: &Array,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        use super::ordered_f32;
        let probabilities = ordered_f32::softmax_with_zero_sink(scores, stream)?;
        ordered_f32::attention_product(
            &probabilities,
            &input.values.as_array().swap_axes(-1, -2, stream)?,
            true,
            16,
            stream,
        )
    }

    /// Materializes only the current block's score bias. Historical keys remain
    /// cache-owned and no complete-context profile tensor is constructed.
    pub fn bias(&self, start: i64, end: i64, stream: &Stream) -> Result<Array, Exception> {
        self.bias_and_mask(start, end, None, stream)
            .map(|(bias, _)| bias)
    }

    /// Gathers profile bias and computes causal visibility from the same
    /// query-by-key distances. The attention window may exceed the profile.
    pub(super) fn bias_and_mask(
        &self,
        start: i64,
        end: i64,
        window: Option<i32>,
        stream: &Stream,
    ) -> Result<(Array, Array), Exception> {
        use safemlx::ops::indexing::NewAxis;
        let start = i32::try_from(start)
            .map_err(|_| Exception::custom("relative block position overflow"))?;
        let end = i32::try_from(end)
            .map_err(|_| Exception::custom("relative block position overflow"))?;
        if start < 0 || end <= start {
            return Err(Exception::custom("invalid relative block range"));
        }
        let query_len = self.queries.dim(2);
        let query = arange::<i32, i32>(self.query_start, self.query_start + query_len, 1, stream)?
            .try_index_device((.., NewAxis), stream)?;
        let key =
            arange::<i32, i32>(start, end, 1, stream)?.try_index_device((NewAxis, ..), stream)?;
        let distances = query.subtract(key, stream)?;
        let extent = self.profiles.dim(3);
        let gather = clip(&distances, (0, extent - 1), stream)?
            .as_dtype(Dtype::Int32, stream)?
            .try_index_device((NewAxis, NewAxis, .., ..), stream)?;
        let gather = broadcast_to(
            &gather,
            &[
                self.queries.dim(0),
                self.queries.dim(1),
                query_len,
                end - start,
            ],
            stream,
        )?;
        let bias = take_along_axis(&self.profiles, &gather, -1, stream)?;
        let causal = distances.ge(Array::from_int(0), stream)?;
        let within =
            |width| causal.logical_and(&distances.lt(Array::from_int(width), stream)?, stream);
        let in_profile = within(extent)?;
        let bias = r#where(&in_profile, bias, Array::from_f32(0.0), stream)?;
        let bias = match &self.scaling {
            Some(scale) => bias.multiply(scale, stream)?,
            None => bias,
        };
        let visible = match window {
            Some(width) if width == extent => in_profile,
            Some(width) => within(width)?,
            None => causal,
        };
        Ok((bias, visible))
    }

    pub fn prepared_bytes(&self) -> u64 {
        // Only newly scaled queries/tau are additional to the caller's inputs.
        self.scaling
            .as_ref()
            .map_or(0, |scale| (scale.nbytes() + self.queries.nbytes()) as u64)
    }
}
