//! Backend-neutral neural computation contracts.
//!
//! Architecture implementations use opaque backend tensors through this
//! interface. Tensor storage, physical layout, laziness, device placement, and
//! synchronization remain owned by the selected backend.

#![warn(missing_docs)]

extern crate self as oi_kit_inference_nn;

use std::fmt::Debug;

use oi_kit_inference_checkpoint::LinearFormat;

pub use oi_kit_inference_nn_macros::Parameterized;

/// Ordered lookup and feedback summation over stacked codebooks.
pub mod codebooks;

mod indexed_attention;
mod read_only_attention;
pub use indexed_attention::{
    compact_indexed_positions, decode_indexed_positions, IndexedAttentionInput, LocalAttentionInput,
};
pub use read_only_attention::{ReadOnlyAttentionCache, ReadOnlyCache};

mod clipped_linear;
pub use clipped_linear::{ClippedLinearSpec, LinearClippingSpec};

mod gated;
pub use gated::{FusedGatedProductSpec, GatedProductSpec};
mod gated_delta_geometry;
pub use gated_delta_geometry::GatedDeltaHeadGeometry;
mod latent_attention;
pub use latent_attention::LatentAttentionGeometry;
mod attention_projection;
pub use attention_projection::{
    AttentionHeadGeometry, AttentionQueryLayout, ClippedSelfAttentionProjectionSpec,
    SelfAttentionProjectionSpec,
};
mod joint_selector;
pub use joint_selector::JointGroupSelectorSpec;
mod routed_gated;
pub use routed_gated::RoutedGatedProductSpec;
/// Scalar activation arithmetic shared by native implementations.
pub mod activations;
/// Scalar and tensor arithmetic for exact operator profiles.
pub mod arithmetic;
mod unary_feed_forward;
pub use unary_feed_forward::{UnaryActivation, UnaryFeedForwardSpec};
mod split_gated;
pub use split_gated::SplitGatedProductSpec;

mod layer_normalization;
pub use layer_normalization::LayerNormalizationConstructionSpec;

mod parallel;
pub use parallel::RowParallelProjection;
use parallel::{agree_parallel_setup, tensor_geometry, vocabulary_project};

mod parameter_declarations;
pub use parameter_declarations::{
    validate_logical_parameter_scope, validate_logical_parameter_topology,
    DeclareGroupedParameters, DeclareLogicalParameters, LogicalParameterDeclaration,
    LogicalParameterRole, LogicalParameterTopologyError, PackedGatedProductParameters,
};

mod grouped_linear;
mod grouped_operation;
pub use grouped_operation::GroupedOperationRequirement;
mod grouped_units;
mod linear_rows;
pub use grouped_units::{GroupedUnitBatch, GroupedUnitError, GroupedUnitObserver};
pub use linear_rows::LinearRowLayout;
/// Portable additive attention masks.
pub mod attention_mask;
/// Host F32 real FFT for tensor backends without a native transform.
#[cfg(feature = "host-fft")]
pub mod host_fft;
/// Separate low-rank projection deltas over an immutable base projection.
pub mod low_rank;
/// Logical and implementation memory descriptions for reusable mechanisms.
pub mod mechanism_memory;
/// Reusable patch projection and multi-axis position operations.
pub mod multimodal;
/// Checked tensor-independent normalization and mask geometry.
pub mod operation_geometry;
/// Visibility and numerical composition for bounded attention scans.
pub mod paged_attention;
/// Portable recurrent inference with explicitly retained hidden and cell state.
pub mod recurrent;
mod retained_tensors;
pub use retained_tensors::RetainedTensorRoots;
/// Scalar reference for block-FP8 activation operands.
pub mod block_fp8;
/// Native-tensor composition of FP32 residual stream mixing.
pub mod hyper;
/// Complete residual stream geometry and portable gated mixing.
pub mod residual_streams;
/// Typed pre-dispatch controls for architecture-configured expert selectors.
pub mod routing_intervention;
pub mod routing_selection;
pub mod weighted_embedding;
pub use grouped_linear::{
    project_group_diagonal, GroupedLinearActivation, GroupedLinearOperator, GroupedLinearSpec,
};
/// Exact views on the sequence axis of batch-first tensors.
pub mod sequence;
/// Pure sequence layouts shared by patch-based encoders.
pub mod sequence_layout;
/// Indexed movement contracts for grouped operators.
pub mod tensor_movement;
/// Side-effect-free, invocation-scoped backing metadata for existing tensors.
pub mod tensor_storage;

mod failure;
pub use failure::{BackendFailureKind, ClassifiedError, Error};

/// One axis of a backend-neutral tensor view.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Index {
    /// Retains the complete axis.
    Full,
    /// Selects one element and removes the axis.
    At(i32),
    /// Retains the half-open interval `[start, end)`.
    Range(i32, i32),
}

/// Padding behavior for convolutional architecture components.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum PadMode {
    /// Pads with zeroes.
    Constant,
    /// Repeats the nearest edge value.
    Edge,
}

/// Attention masking selected by architecture code.
#[derive(Debug, Clone, Copy)]
pub enum AttentionMask<'a, T> {
    /// No attention mask.
    None,
    /// Standard causal mask.
    Causal,
    /// Backend tensor added to attention logits.
    Tensor(&'a T),
}

/// Validated expansion from a smaller logical head axis to a repeated head
/// axis. Repetition preserves grouped order: each source head is repeated
/// contiguously `target_heads / source_heads` times.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct HeadExpansion {
    /// Tensor axis containing source heads.
    pub axis: usize,
    /// Number of source heads.
    pub source_heads: i32,
    /// Number of heads after expansion.
    pub target_heads: i32,
}

impl HeadExpansion {
    /// Validates the head counts and the selected tensor axis.
    pub fn validate<T: Tensor>(&self, input: &T) -> Result<(), Error> {
        let shape = input.shape();
        if self.source_heads <= 0
            || self.target_heads <= 0
            || self.target_heads % self.source_heads != 0
            || shape.get(self.axis).copied() != Some(self.source_heads)
        {
            return Err(Error::backend(format!(
                "invalid head expansion axis={} source={} target={} shape={shape:?}",
                self.axis, self.source_heads, self.target_heads
            )));
        }
        Ok(())
    }

    /// Number of adjacent copies of each source head.
    pub const fn repeats(self) -> i32 {
        self.target_heads / self.source_heads
    }
}

/// One unmasked attention request over validated contiguous sequence segments.
#[derive(Debug, Clone, Copy)]
pub struct SegmentedAttentionInput<'a, T> {
    /// Queries shaped `[tokens, heads, dimensions]`.
    pub queries: &'a T,
    /// Keys shaped `[tokens, heads, dimensions]`.
    pub keys: &'a T,
    /// Values shaped `[tokens, heads, value_dimensions]`.
    pub values: &'a T,
    /// Positive contiguous segment lengths whose sum equals `tokens`.
    pub segment_lengths: &'a [i32],
    /// Query/key score multiplier.
    pub scale: f32,
}

impl<T: Tensor> SegmentedAttentionInput<'_, T> {
    /// Validates tensor and segment geometry without inspecting tensor values.
    pub fn validate(&self) -> Result<(), Error> {
        let query = self.queries.shape();
        let key = self.keys.shape();
        let value = self.values.shape();
        if query.len() != 3
            || key.len() != 3
            || value.len() != 3
            || query[0] <= 0
            || query[1] <= 0
            || query[2] <= 0
            || query[0] != key[0]
            || query[0] != value[0]
            || query[1] != key[1]
            || query[1] != value[1]
            || query[2] != key[2]
            || value[2] <= 0
            || !self.scale.is_finite()
            || self.scale <= 0.0
        {
            return Err(Error::backend(format!(
                "invalid segmented attention geometry q={query:?} k={key:?} v={value:?} scale={}",
                self.scale
            )));
        }
        validate_segment_lengths(query[0], self.segment_lengths)
    }
}

/// Validates positive contiguous segment lengths and their exact total.
pub fn validate_segment_lengths(total: i32, segment_lengths: &[i32]) -> Result<(), Error> {
    if total <= 0 || segment_lengths.is_empty() {
        return Err(Error::backend(format!(
            "segmented attention requires a positive total and at least one segment, got total={total} segments={segment_lengths:?}"
        )));
    }
    let mut sum = 0i32;
    for &length in segment_lengths {
        if length <= 0 {
            return Err(Error::backend(format!(
                "segmented attention lengths must be positive, got {segment_lengths:?}"
            )));
        }
        sum = sum.checked_add(length).ok_or_else(|| {
            Error::backend("segmented attention length total overflowed signed 32-bit geometry")
        })?;
        if sum > total {
            return Err(Error::backend(format!(
                "segmented attention lengths exceed total {total}: {segment_lengths:?}"
            )));
        }
    }
    if sum != total {
        return Err(Error::backend(format!(
            "segmented attention lengths sum to {sum}, expected {total}"
        )));
    }
    Ok(())
}

/// Deterministic host reference for grouped head repetition.
pub fn reference_expand_heads(
    values: &[f32],
    shape: &[usize],
    axis: usize,
    target_heads: usize,
) -> Result<(Vec<f32>, Vec<usize>), Error> {
    let source_heads = shape.get(axis).copied().unwrap_or(0);
    if source_heads == 0 || target_heads == 0 || !target_heads.is_multiple_of(source_heads) {
        return Err(Error::backend(format!(
            "invalid reference head expansion axis={axis} target={target_heads} shape={shape:?}"
        )));
    }
    let elements = shape.iter().try_fold(1usize, |total, width| {
        total
            .checked_mul(*width)
            .ok_or_else(|| Error::backend("reference head expansion element count overflowed"))
    })?;
    if elements != values.len() {
        return Err(Error::backend(format!(
            "reference head expansion expected {elements} values, got {}",
            values.len()
        )));
    }
    let outer = shape[..axis].iter().product::<usize>();
    let inner = shape[axis + 1..].iter().product::<usize>();
    let repeats = target_heads / source_heads;
    let mut output = Vec::with_capacity(outer * target_heads * inner);
    for outer_index in 0..outer {
        for source in 0..source_heads {
            let start = (outer_index * source_heads + source) * inner;
            for _ in 0..repeats {
                output.extend_from_slice(&values[start..start + inner]);
            }
        }
    }
    let mut output_shape = shape.to_vec();
    output_shape[axis] = target_heads;
    Ok((output, output_shape))
}

/// Deterministic host reference for unmasked segmented scaled-dot-product
/// attention. Inputs and output use token-major `[tokens, heads, dimensions]`
/// storage.
#[allow(clippy::too_many_arguments)]
pub fn reference_segmented_attention(
    tokens: usize,
    heads: usize,
    dimensions: usize,
    value_dimensions: usize,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    segment_lengths: &[i32],
    scale: f32,
) -> Result<Vec<f32>, Error> {
    let tokens_i32 = i32::try_from(tokens)
        .map_err(|_| Error::backend("reference segmented attention token count exceeds i32"))?;
    validate_segment_lengths(tokens_i32, segment_lengths)?;
    if heads == 0
        || dimensions == 0
        || value_dimensions == 0
        || !scale.is_finite()
        || scale <= 0.0
        || queries.len() != tokens * heads * dimensions
        || keys.len() != tokens * heads * dimensions
        || values.len() != tokens * heads * value_dimensions
    {
        return Err(Error::backend(
            "invalid reference segmented attention geometry",
        ));
    }
    let mut output = vec![0.0f32; tokens * heads * value_dimensions];
    let mut segment_start = 0usize;
    for &length in segment_lengths {
        let length = usize::try_from(length).expect("validated positive segment length");
        let segment_end = segment_start + length;
        for query_token in segment_start..segment_end {
            for head in 0..heads {
                let mut scores = Vec::with_capacity(length);
                for key_token in segment_start..segment_end {
                    let mut score = 0.0f32;
                    for dimension in 0..dimensions {
                        let query_index = (query_token * heads + head) * dimensions + dimension;
                        let key_index = (key_token * heads + head) * dimensions + dimension;
                        score += queries[query_index] * keys[key_index];
                    }
                    scores.push(score * scale);
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denominator = scores
                    .iter_mut()
                    .map(|score| {
                        *score = (*score - maximum).exp();
                        *score
                    })
                    .sum::<f32>();
                for value_dimension in 0..value_dimensions {
                    let mut result = 0.0f32;
                    for (relative, key_token) in (segment_start..segment_end).enumerate() {
                        let value_index =
                            (key_token * heads + head) * value_dimensions + value_dimension;
                        result += scores[relative] / denominator * values[value_index];
                    }
                    let output_index =
                        (query_token * heads + head) * value_dimensions + value_dimension;
                    output[output_index] = result;
                }
            }
        }
        segment_start = segment_end;
    }
    Ok(output)
}

/// Value source for an attention unit that owns key/value state.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq)]
pub enum AttentionValueSource {
    /// Values are produced by an independent projection.
    Projected,
    /// Projected keys are reused as values.
    ReuseKey,
}

/// Typed source and publication policy for attention key/value state.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq)]
pub enum AttentionStateSource {
    /// Own projections and retain state only for this attention unit.
    Local {
        /// Value projection topology.
        value: AttentionValueSource,
    },
    /// Own projections and publish state for later consumers.
    Publish {
        /// Value projection topology.
        value: AttentionValueSource,
    },
    /// Consume state published by another unit or supplied externally.
    Shared,
}

impl AttentionStateSource {
    /// Returns whether the attention unit owns projections and mutable state.
    pub const fn owns_state(self) -> bool {
        !matches!(self, Self::Shared)
    }

    /// Returns whether the resulting state must be published.
    pub const fn publishes_state(self) -> bool {
        matches!(self, Self::Publish { .. })
    }

    /// Returns the value source for a state-owning unit.
    pub const fn value(self) -> Option<AttentionValueSource> {
        match self {
            Self::Local { value } | Self::Publish { value } => Some(value),
            Self::Shared => None,
        }
    }
}

#[cfg(test)]
mod recurrent_encoder_contract_tests {
    use super::{
        reference_expand_heads, reference_segmented_attention, validate_segment_lengths,
        NormalizationConstructionSpec, NormalizationScale,
    };

    #[test]
    fn normalization_construction_rejects_invalid_geometry_and_scalars() {
        assert!(NormalizationConstructionSpec {
            reduction: crate::NormalizationReduction::Native,
            groups: None,
            dimensions: 8,
            epsilon: 1e-6,
            scale: NormalizationScale::Unit,
        }
        .validate()
        .is_ok());
        assert!(NormalizationConstructionSpec {
            reduction: crate::NormalizationReduction::Native,
            groups: None,
            dimensions: 0,
            epsilon: 1e-6,
            scale: NormalizationScale::Unit,
        }
        .validate()
        .is_err());
        assert!(NormalizationConstructionSpec {
            reduction: crate::NormalizationReduction::Native,
            groups: None,
            dimensions: 8,
            epsilon: f32::NAN,
            scale: NormalizationScale::Unit,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn head_expansion_reference_preserves_grouped_row_order() {
        let (values, shape) =
            reference_expand_heads(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2], 1, 4).unwrap();
        assert_eq!(shape, vec![1, 4, 2]);
        assert_eq!(values, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
        assert!(reference_expand_heads(&[1.0, 2.0], &[1, 2], 1, 3).is_err());
    }

    #[test]
    fn segmented_attention_reference_is_independent_per_contiguous_segment() {
        let output = reference_segmented_attention(
            3,
            1,
            1,
            1,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[2.0, 4.0, 9.0],
            &[2, 1],
            1.0,
        )
        .unwrap();
        assert_eq!(output, vec![3.0, 3.0, 9.0]);
        assert!(validate_segment_lengths(3, &[]).is_err());
        assert!(validate_segment_lengths(3, &[2, 0, 1]).is_err());
        assert!(validate_segment_lengths(3, &[2]).is_err());
        assert!(validate_segment_lengths(3, &[2, 2]).is_err());
        assert!(validate_segment_lengths(i32::MAX, &[i32::MAX, 1]).is_err());
    }
}

/// Dense attention over bounded local keys plus complete pooled history.
#[derive(Debug, Clone, Copy)]
pub struct PooledAttentionInput<'a, T> {
    /// Queries shaped `[batch, heads, query_tokens, dimensions]`.
    pub queries: &'a T,
    /// Bounded local keys and values shaped `[batch, local_tokens, dimensions]`.
    pub local: &'a T,
    /// Complete pooled keys and values shaped `[batch, pooled_tokens, dimensions]`.
    pub pooled: &'a T,
    /// Query/key score multiplier.
    pub scale: f32,
    /// Optional mask broadcastable to local scores.
    pub local_mask: Option<&'a T>,
    /// Optional mask broadcastable to pooled scores.
    pub pooled_mask: Option<&'a T>,
    /// Optional learned per-head sink logits.
    pub sinks: Option<&'a T>,
}

/// Architecture-selected pooled-position scoring request.
///
/// Backends may fuse score construction, causal masking, and top-k selection
/// without exposing device-specific partition or gather operations.
#[derive(Debug, Clone, Copy)]
pub struct PooledPositionInput<'a, T> {
    /// Rotary queries shaped `[batch, heads, query_tokens, dimensions]`.
    pub queries: &'a T,
    /// Compressed index keys shaped `[batch, pooled_tokens, dimensions]`.
    pub pooled_keys: &'a T,
    /// Per-token head weights shaped `[batch, query_tokens, heads]`.
    pub head_weights: &'a T,
    /// Optional eligibility mask shaped `[query_tokens, pooled_tokens]` or a
    /// broadcast-compatible batch variant.
    pub mask: Option<&'a T>,
    /// Number of pooled positions selected per query token.
    pub top_k: i32,
    /// Score multiplier applied after nonnegative clamping.
    pub scale: f32,
    /// Head-weight multiplier applied before reducing the head axis.
    pub head_scale: f32,
}

/// Causal attention with a learned relative-position profile.
///
/// Architecture code projects per-token relative features into `profiles`;
/// the backend owns position-index gathering and score materialization so no
/// device values cross the host boundary.
#[derive(Debug, Clone, Copy)]
pub struct RelativeAttentionInput<'a, T> {
    /// Normalized queries shaped `[batch, heads, query_tokens, dimensions]`.
    pub queries: &'a T,
    /// Normalized keys shaped `[batch, kv_heads, key_tokens, dimensions]`.
    pub keys: &'a T,
    /// Values shaped `[batch, kv_heads, key_tokens, dimensions]`.
    pub values: &'a T,
    /// Learned profiles shaped `[batch, heads, query_tokens, relative_extent]`.
    pub profiles: &'a T,
    /// Optional zero-value sink logits shaped `[batch, heads, query_tokens, 1]`.
    pub sinks: Option<&'a T>,
    /// Optional FP32 output gate logits in query layout. Each FP32 value
    /// reduction is multiplied by the ordered sigmoid of its gate logit.
    pub output_gate_logits: Option<&'a T>,
    /// Score multiplier applied to dot products.
    pub scale: f32,
    /// Score and probability rounding boundaries.
    pub arithmetic: AttentionArithmetic,
    /// Absolute position of the first query token.
    pub query_offset: i32,
    /// Absolute position of the first retained key token.
    pub key_offset: i32,
    /// Optional causal sliding-window width.
    pub window: Option<i32>,
    /// Optional position floor for logarithmic global-attention scaling.
    pub log_scaling_floor: Option<i32>,
    /// Multiplier applied to the logarithmic scale above the floor.
    pub log_scaling_alpha: f32,
}

impl<T: Tensor> RelativeAttentionInput<'_, T> {
    /// Validates exact head, sequence, and relative-profile geometry.
    pub fn validate(&self) -> Result<(), Error> {
        let query = self.queries.shape();
        let key = self.keys.shape();
        let value = self.values.shape();
        let profiles = self.profiles.shape();
        if query.len() != 4
            || key.len() != 4
            || value.len() != 4
            || profiles.len() != 4
            || query.iter().any(|dimension| *dimension <= 0)
            || key.iter().any(|dimension| *dimension <= 0)
            || query[0] != key[0]
            || key != value
            || query[2] != profiles[2]
            || query[0] != profiles[0]
            || query[1] != profiles[1]
            || query[3] != key[3]
            || query[1] % key[1] != 0
            || profiles[3] <= 0
            || self
                .sinks
                .is_some_and(|sinks| sinks.shape() != [query[0], query[1], query[2], 1])
            || self.output_gate_logits.is_some_and(|gate| {
                gate.shape() != query
                    || gate.element_type() != Some(TensorElementType::F32)
                    || self.queries.element_type() != Some(TensorElementType::F32)
                    || self.values.element_type() != Some(TensorElementType::F32)
            })
            || !self.scale.is_finite()
            || self.scale <= 0.0
            || self.query_offset < 0
            || self.key_offset < 0
            || self.query_offset.checked_add(query[2]).is_none()
            || self.key_offset.checked_add(key[2]).is_none()
            || self.window.is_some_and(|window| window <= 0)
            || self.log_scaling_floor.is_some_and(|floor| floor <= 0)
            || !self.log_scaling_alpha.is_finite()
        {
            return Err(Error::backend(format!(
                "invalid relative attention geometry q={query:?} k={key:?} v={value:?} profiles={profiles:?} window={:?} floor={:?} alpha={}",
                self.window, self.log_scaling_floor, self.log_scaling_alpha
            )));
        }
        Ok(())
    }

    /// Applies the output gate to a completed value reduction when it is not
    /// already fused into that reduction.
    pub fn apply_output_gate(&self, values: T, context: &T::Context) -> Result<T, Error> {
        match self.output_gate_logits {
            Some(logits) => T::ordered_f32_sigmoid_product(logits, &values, context),
            None => Ok(values),
        }
    }
}

/// Stable authoritative identity of one logical model parameter.
/// Clones share the immutable identifier text.
#[derive(Debug, Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ParameterId(std::sync::Arc<str>);

impl ParameterId {
    /// Creates a non-empty parameter identity.
    pub fn new(id: impl Into<String>) -> Result<Self, ParameterTopologyError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(ParameterTopologyError::EmptyId);
        }
        Ok(Self(id.into()))
    }

    /// Returns the stable checkpoint-facing identity.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for ParameterId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for ParameterId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Preferred physical storage of an immutable matrix. Logical geometry and values
/// remain unchanged; materializers may retain canonical storage when unsupported.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub enum ParameterStorageLayout {
    /// Ordinary row-major storage.
    #[default]
    Canonical,
    /// Contiguous transposed storage exposed through a logical matrix view.
    TransposedMatrix,
    /// Row projection whose immutable weight may also have a budgeted prefill layout.
    ProjectionRows,
}

/// Complete logical declaration for one parameter slot.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ParameterSpec {
    /// Stable authoritative identity.
    pub id: ParameterId,
    /// Whether optimizers may update this parameter by default.
    pub trainable: bool,
    /// Authoritative destination when this slot aliases a tied parameter.
    pub alias_of: Option<ParameterId>,
    /// Optional atomic encoding or sharding group.
    pub group: Option<String>,
    /// Semantic role within an encoded linear parameter group.
    pub linear_companion: Option<LinearCompanionRole>,
    /// Primary linear weight owned by this physical companion.
    pub linear_companion_of: Option<ParameterId>,
    /// Exact independent row-block origins of this primary linear weight.
    pub linear_row_layout: LinearRowLayout,
    /// The NVFP4 outer factor multiplies the decoded block value.
    pub nvfp4_outer_factor: bool,
    /// Backend-selected immutable storage preference; never changes logical values.
    pub storage_layout: ParameterStorageLayout,
}

impl ParameterSpec {
    /// Declares an ordinary trainable parameter.
    pub fn trainable(id: impl Into<String>) -> Result<Self, ParameterTopologyError> {
        Ok(Self {
            id: ParameterId::new(id)?,
            trainable: true,
            alias_of: None,
            group: None,
            linear_companion: None,
            linear_companion_of: None,
            linear_row_layout: LinearRowLayout::Contiguous,
            nvfp4_outer_factor: false,
            storage_layout: ParameterStorageLayout::Canonical,
        })
    }
}

/// Semantic role of a physical companion in an encoded linear parameter.
#[derive(Debug, Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub enum LinearCompanionRole {
    /// Per-group or per-block scale tensor.
    Scale,
    /// Per-group affine zero-point/bias tensor.
    AffineBias,
    /// F32 multiplier shared by a matrix or an independent output-row partition.
    GlobalScale,
}

/// Parameter metadata observed during traversal.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ParameterMetadata {
    /// Stable authoritative identity.
    pub id: ParameterId,
    /// Current trainable state.
    pub trainable: bool,
    /// Authoritative destination for a tied alias.
    pub alias_of: Option<ParameterId>,
    /// Optional atomic parameter group.
    pub group: Option<String>,
    /// Semantic role within an encoded linear parameter group.
    pub linear_companion: Option<LinearCompanionRole>,
    /// Primary linear weight owned by this physical companion.
    pub linear_companion_of: Option<ParameterId>,
    /// Exact independent row-block origins retained from construction.
    pub linear_row_layout: LinearRowLayout,
    /// The NVFP4 outer factor multiplies the decoded block value.
    pub nvfp4_outer_factor: bool,
    /// Backend-selected immutable storage preference; never changes logical values.
    pub storage_layout: ParameterStorageLayout,
}

impl ParameterMetadata {
    /// Creates traversal metadata from a construction specification.
    pub fn from_spec(spec: &ParameterSpec, trainable: bool) -> Self {
        Self {
            id: spec.id.clone(),
            trainable,
            alias_of: spec.alias_of.clone(),
            group: spec.group.clone(),
            linear_companion: spec.linear_companion,
            linear_companion_of: spec.linear_companion_of.clone(),
            linear_row_layout: spec.linear_row_layout,
            nvfp4_outer_factor: spec.nvfp4_outer_factor,
            storage_layout: spec.storage_layout,
        }
    }
}

/// Invalid stable parameter topology.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum ParameterTopologyError {
    /// A parameter identity is empty.
    #[error("parameter identity must not be empty")]
    EmptyId,
    /// The same stable identity was visited more than once.
    #[error("parameter identity {0} is duplicated")]
    DuplicateId(ParameterId),
    /// A tied alias points to an identity that is not in the topology.
    #[error("parameter alias {alias} points to missing destination {destination}")]
    MissingAliasDestination {
        /// Identity of the aliasing slot.
        alias: ParameterId,
        /// Missing authoritative destination.
        destination: ParameterId,
    },
    /// A tied alias points to another alias instead of an authoritative slot.
    #[error("parameter alias {alias} points to non-authoritative alias {destination}")]
    AliasTargetsAlias {
        /// Identity of the aliasing slot.
        alias: ParameterId,
        /// Non-authoritative destination.
        destination: ParameterId,
    },
}

/// Immutable statically dispatched parameter visitor.
pub trait ParameterVisitor<'a, T: 'a> {
    /// Visits one authoritative parameter slot.
    fn visit(&mut self, metadata: ParameterMetadata, value: &'a T);
}

/// Publishes selected immutable parameter handles by their declared logical identity.
pub fn publish_parameter_replacements<T: Tensor, P: Parameterized<T>>(
    parameters: &mut P,
    replacements: &std::collections::BTreeMap<String, T>,
) {
    struct Publish<'a, T>(&'a std::collections::BTreeMap<String, T>);
    impl<'a, T: Tensor + 'a> ParameterVisitorMut<'a, T> for Publish<'_, T> {
        fn visit_mut(&mut self, metadata: ParameterMetadata, value: &'a mut T) {
            if let Some(replacement) = self.0.get(metadata.id.as_str()) {
                value.publish_parameter(replacement);
            }
        }
    }
    parameters.visit_parameters_mut(&mut Publish(replacements));
}

/// Mutable statically dispatched parameter visitor.
pub trait ParameterVisitorMut<'a, T: 'a> {
    /// Visits one authoritative mutable parameter slot.
    fn visit_mut(&mut self, metadata: ParameterMetadata, value: &'a mut T);
}

/// Object-safe traversal of loaded parameter slots at a quiescent boundary.
/// Visitors must preserve slot topology and must not mutate shared tensor storage.
/// A transaction prepares replacements separately, then publishes infallible moves.
pub trait ParameterSlotVisitor<T> {
    /// Visits one slot without allowing a borrowed tensor to escape traversal.
    fn visit_slot(&mut self, metadata: ParameterMetadata, value: &mut T);
}

/// Backend-neutral parameter topology for a module or operator.
///
/// Immutable and mutable traversal must expose the same complete set of stable
/// identities. Repeated mutable traversals must preserve that set until a
/// visitor replaces a parameter value; runtime binding relies on this law to
/// validate the whole topology before publishing any replacement.
pub trait Parameterized<T: 'static> {
    /// Visits every parameter exactly once using stable identities.
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>;

    /// Mutably visits every parameter exactly once using stable identities.
    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>;

    /// Updates whether all parameters in this module are trainable.
    fn set_trainable(&mut self, trainable: bool);
}

/// Collects and validates the stable parameter topology exposed by a module.
pub fn validate_parameter_topology<T: 'static, M>(
    module: &M,
) -> Result<Vec<ParameterMetadata>, ParameterTopologyError>
where
    M: Parameterized<T>,
{
    struct Collector(Vec<ParameterMetadata>);
    impl<'a, T: 'a> ParameterVisitor<'a, T> for Collector {
        fn visit(&mut self, metadata: ParameterMetadata, _value: &'a T) {
            self.0.push(metadata);
        }
    }

    let mut collector = Collector(Vec::new());
    module.visit_parameters(&mut collector);
    validate_parameter_identities(
        collector
            .0
            .iter()
            .map(|metadata| (&metadata.id, metadata.alias_of.as_ref())),
        true,
    )?;
    Ok(collector.0)
}

fn validate_parameter_identities<'a>(
    entries: impl IntoIterator<Item = (&'a ParameterId, Option<&'a ParameterId>)>,
    require_destinations: bool,
) -> Result<(), ParameterTopologyError> {
    let mut topology = std::collections::BTreeMap::new();
    for (id, alias) in entries {
        if topology.insert(id, alias).is_some() {
            return Err(ParameterTopologyError::DuplicateId(id.clone()));
        }
    }
    for (&id, &alias) in &topology {
        let Some(destination) = alias else {
            continue;
        };
        let Some(target) = topology.get(destination) else {
            if !require_destinations {
                continue;
            }
            return Err(ParameterTopologyError::MissingAliasDestination {
                alias: id.clone(),
                destination: destination.clone(),
            });
        };
        if target.is_some() {
            return Err(ParameterTopologyError::AliasTargetsAlias {
                alias: id.clone(),
                destination: destination.clone(),
            });
        }
    }
    Ok(())
}

/// Shape and checkpoint identity for an affine projection.
#[derive(Debug, Clone)]
pub struct LinearSpec {
    /// Input feature count.
    pub input: i32,
    /// Output feature count.
    pub output: i32,
    /// Stable weight slot.
    pub weight: ParameterSpec,
    /// Optional stable bias slot.
    pub bias: Option<ParameterSpec>,
    /// Complete physical checkpoint encoding and exact companion identities.
    pub format: LinearFormatSpec,
}

/// Complete construction specification for a token embedding table.
#[derive(Debug, Clone)]
pub struct EmbeddingSpec {
    /// Vocabulary row count.
    pub vocabulary: i32,
    /// Embedding width.
    pub dimensions: i32,
    /// Stable embedding weight slot.
    pub weight: ParameterSpec,
    /// Complete physical checkpoint encoding and exact companion identities.
    pub format: LinearFormatSpec,
}

impl EmbeddingSpec {
    /// References this table as a bias-free output projection with its exact identity and encoding.
    /// This projection adds no logical identity; callers retain placement and materialization authority.
    pub fn output_projection(&self) -> LinearSpec {
        LinearSpec {
            input: self.dimensions,
            output: self.vocabulary,
            weight: self.weight.clone(),
            bias: None,
            format: self.format.clone(),
        }
    }
}

/// Architecture-owned physical encoding and exact companion parameters.
///
/// Backends consume these identities literally. They must never derive scale
/// or affine-bias names from the primary weight identity.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct LinearFormatSpec {
    format: LinearFormat,
    scale: Option<ParameterSpec>,
    affine_bias: Option<ParameterSpec>,
    global_scale: Option<ParameterSpec>,
    row_layout: LinearRowLayout,
    arithmetic: LinearArithmetic,
    exact_zero_inputs: bool,
    nvfp4_outer_factor: bool,
}

/// FP32 reduction of scaled 32-element integer dots for Q8_0 projections.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Q8BlockReduction {
    /// One FP32 FMA per block in ascending input order.
    Serial,
    /// Four independent lanes for even blocks and four for odd blocks.
    Pairs,
}

/// Floating affine arithmetic retained independently of physical weight encoding.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum LinearArithmetic {
    /// Ordinary backend projection and bias arithmetic.
    #[default]
    Native,
    /// Convert projection inputs to this precision; native reduction and bias
    /// arithmetic apply before restoring the caller's floating precision.
    Compute(TensorElementType),
    /// Complete FP32 affine arithmetic with the stored-row BF16 reduction tree
    /// and bias before one output cast. Other encodings use FP32 projection.
    RowMajorAffine,
    /// A channel-major `[batch, time, channel]` projection. For nonsingleton
    /// time/channel axes, dense BF16 dots use four independent FP32
    /// sums, merged left to right, then round before bias. Singleton axes use
    /// a complete FP32 affine result before returning activation precision.
    /// Other physical encodings retain their native projection reduction.
    ChannelMajorAffine,
    /// Prefer the encoding's packed Q8 activation dot for native FP32 GGML projections.
    GgmlBlockDot,
    /// Quantize FP32 activations to Q8 and apply bias after the packed dot.
    Q8Blocks(Q8BlockReduction),
}

impl LinearArithmetic {
    /// Ordered Q8 activation and weight contraction required by this projection.
    pub const fn q8_reduction(self) -> Option<Q8BlockReduction> {
        match self {
            Self::Q8Blocks(reduction) => Some(reduction),
            _ => None,
        }
    }

    /// Requested input conversion, if this policy is an ordinary native projection.
    pub const fn compute_element(self) -> Option<TensorElementType> {
        match self {
            Self::Compute(element) => Some(element),
            _ => None,
        }
    }
}

impl LinearFormatSpec {
    /// Projects companion identities while retaining encoding, row layout and arithmetic.
    pub fn map_parameters(
        &self,
        mut map: impl FnMut(&ParameterSpec) -> Result<ParameterSpec, Error>,
    ) -> Result<Self, Error> {
        let mut projected = self.clone();
        projected.scale = self.scale.as_ref().map(&mut map).transpose()?;
        projected.affine_bias = self.affine_bias.as_ref().map(&mut map).transpose()?;
        projected.global_scale = self.global_scale.as_ref().map(&mut map).transpose()?;
        projected.validate()?;
        Ok(projected)
    }

    /// Selects one complete affine arithmetic policy without changing storage.
    pub fn with_arithmetic(mut self, arithmetic: LinearArithmetic) -> Result<Self, Error> {
        if arithmetic.compute_element().is_some_and(|e| {
            !matches!(
                e,
                TensorElementType::F32 | TensorElementType::F16 | TensorElementType::Bf16
            )
        }) {
            return Err(Error::backend("linear compute precision must be floating"));
        }
        self.arithmetic = arithmetic;
        self.validate()?;
        Ok(self)
    }

    /// Applies the FP32 outer factor after the E2M1 value and E4M3 block scale.
    /// NVFP4 with a direct scale combines block and global scales first.
    pub fn with_nvfp4_outer_factor(mut self, enabled: bool) -> Result<Self, Error> {
        if enabled && self.format != LinearFormat::NvFp4 {
            return Err(Error::backend("outer factor requires NVFP4"));
        }
        self.nvfp4_outer_factor = enabled;
        Ok(self)
    }

    /// Whether to apply the independent factor after block dequantization.
    pub const fn nvfp4_outer_factor(&self) -> bool {
        self.nvfp4_outer_factor
    }
    /// Retained affine arithmetic, independently of physical weight encoding.
    pub const fn arithmetic(&self) -> LinearArithmetic {
        self.arithmetic
    }
    /// Offers an optimization hint for inputs with substantial exact-zero sparsity.
    /// This does not authorize pruning, approximation, or changing the equation.
    pub fn with_exact_zero_inputs(mut self) -> Self {
        self.exact_zero_inputs = true;
        self
    }

    /// Whether the architecture offers exact-zero input sparsity.
    pub const fn exact_zero_inputs(&self) -> bool {
        self.exact_zero_inputs
    }

    /// Requests floating projection inputs in this precision through `LinearSpec`,
    /// restoring the caller's floating precision after the projection. Parameters,
    /// accumulator precision and bias arithmetic retain their mechanism's policy.
    /// Other mechanisms using this encoding do not gain a precision override.
    /// Implementations reject unsupported requests.
    pub fn with_compute_element(self, element: Option<TensorElementType>) -> Result<Self, Error> {
        self.with_arithmetic(element.map_or(LinearArithmetic::Native, LinearArithmetic::Compute))
    }

    /// Explicit native projection input conversion, if selected.
    pub const fn compute_element(&self) -> Option<TensorElementType> {
        self.arithmetic.compute_element()
    }
    /// Declares a dense or checkpoint-native encoding with no companions.
    pub fn unscaled(format: LinearFormat) -> Result<Self, Error> {
        let spec = Self {
            format,
            scale: None,
            affine_bias: None,
            global_scale: None,
            row_layout: LinearRowLayout::Contiguous,
            arithmetic: LinearArithmetic::Native,
            exact_zero_inputs: false,
            nvfp4_outer_factor: false,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Declares GGUF NVFP4 blocks with one separately stored matrix multiplier.
    pub fn gguf_nvfp4(
        endian: oi_kit_inference_checkpoint::Endian,
        mut global_scale: ParameterSpec,
    ) -> Result<Self, Error> {
        let mut spec = Self::unscaled(LinearFormat::GgufIQuant {
            ggml_type: oi_kit_inference_checkpoint::GgmlType::NvFp4,
            endian,
        })?;
        global_scale.linear_companion = Some(LinearCompanionRole::GlobalScale);
        global_scale.linear_companion_of = None;
        spec.global_scale = Some(global_scale);
        spec.validate()?;
        Ok(spec)
    }

    /// Declares an encoding with one exact scale companion.
    pub fn scaled(format: LinearFormat, scale: ParameterSpec) -> Result<Self, Error> {
        let mut scale = scale;
        scale.linear_companion = Some(LinearCompanionRole::Scale);
        scale.linear_companion_of = None;
        let spec = Self {
            format,
            scale: Some(scale),
            affine_bias: None,
            global_scale: None,
            row_layout: LinearRowLayout::Contiguous,
            arithmetic: LinearArithmetic::Native,
            exact_zero_inputs: false,
            nvfp4_outer_factor: false,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Declares an affine encoding with exact scale and bias companions.
    pub fn affine(
        format: LinearFormat,
        scale: ParameterSpec,
        affine_bias: ParameterSpec,
    ) -> Result<Self, Error> {
        let mut scale = scale;
        scale.linear_companion = Some(LinearCompanionRole::Scale);
        scale.linear_companion_of = None;
        let mut affine_bias = affine_bias;
        affine_bias.linear_companion = Some(LinearCompanionRole::AffineBias);
        affine_bias.linear_companion_of = None;
        let spec = Self {
            format,
            scale: Some(scale),
            affine_bias: Some(affine_bias),
            global_scale: None,
            row_layout: LinearRowLayout::Contiguous,
            arithmetic: LinearArithmetic::Native,
            exact_zero_inputs: false,
            nvfp4_outer_factor: false,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Declares NVFP4 block scales and independent F32 global multipliers.
    pub fn nvfp4(scale: ParameterSpec, global_scale: ParameterSpec) -> Result<Self, Error> {
        let mut scale = scale;
        scale.linear_companion = Some(LinearCompanionRole::Scale);
        scale.linear_companion_of = None;
        let mut global_scale = global_scale;
        global_scale.linear_companion = Some(LinearCompanionRole::GlobalScale);
        global_scale.linear_companion_of = None;
        let spec = Self {
            format: LinearFormat::NvFp4,
            scale: Some(scale),
            affine_bias: None,
            global_scale: Some(global_scale),
            row_layout: LinearRowLayout::Contiguous,
            arithmetic: LinearArithmetic::Native,
            exact_zero_inputs: false,
            nvfp4_outer_factor: false,
        };
        spec.validate()?;
        Ok(spec)
    }

    fn supports_ggml_block_dot(&self) -> bool {
        use oi_kit_inference_gguf::{Endian, GgmlType};
        matches!(
            self.format,
            LinearFormat::GgufIQuant {
                ggml_type: GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K,
                endian: Endian::Little,
            }
        )
    }

    /// Retains a native activation-block preference for eligible physical encodings.
    pub fn with_packed_activation_dots(mut self, enabled: bool) -> Self {
        if enabled && self.arithmetic == LinearArithmetic::Native && self.supports_ggml_block_dot()
        {
            self.arithmetic = LinearArithmetic::GgmlBlockDot;
        }
        self
    }

    /// Physical tensor encoding.
    pub const fn encoding(&self) -> LinearFormat {
        self.format
    }

    /// Declares independent row-block origins without changing scalar geometry.
    pub fn with_row_layout(mut self, layout: LinearRowLayout) -> Result<Self, Error> {
        self.row_layout = layout;
        self.validate()?;
        Ok(self)
    }

    /// Physical row-block origins consumed by native operators and parameter access.
    pub const fn row_layout(&self) -> LinearRowLayout {
        self.row_layout
    }

    /// Exact scale companion, when stored separately.
    pub const fn scale(&self) -> Option<&ParameterSpec> {
        self.scale.as_ref()
    }

    /// Exact affine-bias companion, when stored separately.
    pub const fn affine_bias(&self) -> Option<&ParameterSpec> {
        self.affine_bias.as_ref()
    }

    /// Exact per-matrix or per-row-partition global scale companion.
    pub const fn global_scale(&self) -> Option<&ParameterSpec> {
        self.global_scale.as_ref()
    }

    /// Validates that companion cardinality matches the physical encoding.
    pub fn validate(&self) -> Result<(), Error> {
        self.format.validate().map_err(Error::backend)?;
        if self.arithmetic == LinearArithmetic::GgmlBlockDot && !self.supports_ggml_block_dot() {
            return Err(Error::backend(
                "GGML activation blocks require a supported little-endian weight encoding",
            ));
        }
        if self.arithmetic.q8_reduction().is_some()
            && !matches!(
                self.format,
                LinearFormat::GgufIQuant {
                    ggml_type: oi_kit_inference_gguf::GgmlType::Q8_0,
                    endian: oi_kit_inference_gguf::Endian::Little,
                }
            )
        {
            return Err(Error::backend(
                "ordered integer dots require little-endian Q8_0 weights",
            ));
        }
        if self.row_layout != LinearRowLayout::Contiguous
            && !matches!(
                self.format,
                LinearFormat::E4M3BlockFp8(_) | LinearFormat::NvFp4
            )
        {
            return Err(Error::backend(
                "independent row blocks require a block-scaled floating encoding",
            ));
        }
        let expected = match self.format {
            LinearFormat::Dense | LinearFormat::GgufIQuant { .. } => (false, false),
            LinearFormat::MxFp4 | LinearFormat::NvFp4 | LinearFormat::E4M3BlockFp8(_) => {
                (true, false)
            }
            LinearFormat::Affine(_) => (true, true),
        };
        if (self.scale.is_some(), self.affine_bias.is_some()) != expected {
            return Err(Error::backend(format!(
                "linear format {:?} requires scale/bias companions {:?}, got {:?}",
                self.format,
                expected,
                (self.scale.is_some(), self.affine_bias.is_some())
            )));
        }
        let gguf_nvfp4 = matches!(
            self.format,
            LinearFormat::GgufIQuant {
                ggml_type: oi_kit_inference_checkpoint::GgmlType::NvFp4,
                ..
            }
        );
        if (self.format == LinearFormat::NvFp4 && self.global_scale.is_none())
            || (self.global_scale.is_some() && self.format != LinearFormat::NvFp4 && !gguf_nvfp4)
        {
            return Err(Error::backend("invalid NVFP4 global scale companion"));
        }
        if let Some(global) = &self.global_scale {
            if global.linear_companion != Some(LinearCompanionRole::GlobalScale)
                || self
                    .scale
                    .as_ref()
                    .is_some_and(|scale| scale.id == global.id)
            {
                return Err(Error::backend(
                    "NVFP4 global and block scales require distinct identities and roles",
                ));
            }
        }
        if self
            .scale
            .as_ref()
            .zip(self.affine_bias.as_ref())
            .is_some_and(|(scale, bias)| scale.id == bias.id)
        {
            return Err(Error::backend(
                "linear scale and affine-bias companions require distinct identities",
            ));
        }
        if self
            .scale
            .as_ref()
            .is_some_and(|scale| scale.linear_companion != Some(LinearCompanionRole::Scale))
            || self
                .affine_bias
                .as_ref()
                .is_some_and(|bias| bias.linear_companion != Some(LinearCompanionRole::AffineBias))
        {
            return Err(Error::backend(
                "linear format companions have invalid semantic roles",
            ));
        }
        Ok(())
    }

    /// Validates companions against the primary weight identity.
    pub fn validate_for_weight(&self, weight: &ParameterSpec) -> Result<(), Error> {
        self.validate()?;
        if self
            .scale
            .as_ref()
            .into_iter()
            .chain(self.affine_bias.as_ref())
            .chain(self.global_scale.as_ref())
            .any(|companion| companion.id == weight.id)
        {
            return Err(Error::backend(format!(
                "linear format companion reuses primary weight identity {}",
                weight.id
            )));
        }
        Ok(())
    }
}

/// One rank's validated contiguous vocabulary ownership.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct VocabularyParallelRange {
    /// Complete logical vocabulary size.
    pub global_vocabulary: usize,
    /// Half-open row range materialized by this rank.
    pub local: std::ops::Range<usize>,
}

impl VocabularyParallelRange {
    /// Validates non-empty in-bounds ownership.
    pub fn validate(&self) -> Result<(), Error> {
        if self.global_vocabulary == 0
            || self.local.is_empty()
            || self.local.end > self.global_vocabulary
        {
            return Err(Error::backend(format!(
                "invalid vocabulary-parallel range {:?} of {}",
                self.local, self.global_vocabulary
            )));
        }
        Ok(())
    }

    /// Validates that an operator's declared global row count is exactly this
    /// ownership range's global vocabulary.
    pub fn validate_global_rows(&self, rows: i32) -> Result<(), Error> {
        self.validate()?;
        if usize::try_from(rows).ok() != Some(self.global_vocabulary) {
            return Err(Error::backend(format!(
                "vocabulary-parallel operator declares {rows} rows but ownership covers {}",
                self.global_vocabulary
            )));
        }
        Ok(())
    }

    /// Returns the exact balanced peer widths after proving this rank's local
    /// range belongs to that partition.
    ///
    /// Vocabulary-parallel architectures select balanced contiguous
    /// rows. Encoding that invariant here prevents a concrete backend from
    /// silently substituting its own peer layout during uneven gather.
    pub fn balanced_peer_widths(
        &self,
        partitions: usize,
        rank: usize,
    ) -> Result<Vec<usize>, Error> {
        self.validate()?;
        if partitions == 0 || rank >= partitions {
            return Err(Error::backend(format!(
                "invalid vocabulary partition rank {rank} of {partitions}"
            )));
        }
        let base = self.global_vocabulary / partitions;
        let remainder = self.global_vocabulary % partitions;
        let widths = (0..partitions)
            .map(|peer| base + usize::from(peer < remainder))
            .collect::<Vec<_>>();
        let start = widths[..rank].iter().sum::<usize>();
        let expected = start..start + widths[rank];
        if self.local != expected {
            return Err(Error::backend(format!(
                "vocabulary-parallel range {:?} differs from balanced rank {rank} ownership {expected:?}",
                self.local
            )));
        }
        Ok(widths)
    }
}

#[cfg(test)]
mod vocabulary_parallel_range_tests {
    use super::VocabularyParallelRange;

    #[test]
    fn balanced_peer_widths_are_neutral_and_reject_local_layout_drift() {
        let range = VocabularyParallelRange {
            global_vocabulary: 11,
            local: 4..8,
        };
        assert_eq!(range.balanced_peer_widths(3, 1).unwrap(), [4, 4, 3]);

        let drifted = VocabularyParallelRange {
            global_vocabulary: 11,
            local: 3..7,
        };
        assert!(drifted.balanced_peer_widths(3, 1).is_err());
    }
}

/// Token validation and sentinel behavior for one embedding lookup.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum EmbeddingLookupPolicy {
    /// Every token must be a non-negative row index in the embedding table.
    Strict,
    /// One negative token value produces an exact zero row instead of indexing
    /// the embedding table. Every other token remains subject to strict lookup.
    ZeroSentinel(i32),
}

impl EmbeddingLookupPolicy {
    /// Validates that the optional sentinel cannot alias an ordinary row.
    pub fn validate(self) -> Result<(), Error> {
        if let Self::ZeroSentinel(sentinel) = self {
            if sentinel >= 0 {
                return Err(Error::backend(format!(
                    "embedding zero sentinel must be negative, got {sentinel}"
                )));
            }
        }
        Ok(())
    }
}

/// One named, positive-width component of a fused projection output.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct FusedProjectionSegment {
    name: String,
    width: i32,
}

impl FusedProjectionSegment {
    /// Creates a validated component declaration.
    pub fn new(name: impl Into<String>, width: i32) -> Result<Self, Error> {
        let name = name.into();
        if name.trim().is_empty() || width <= 0 {
            return Err(Error::backend(format!(
                "fused projection segments require a name and positive width, got name={name:?} width={width}"
            )));
        }
        Ok(Self { name, width })
    }

    /// Returns the stable component name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the component width on the final projection axis.
    pub const fn width(&self) -> i32 {
        self.width
    }
}

/// Validated component-major layout of one fused affine projection.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct FusedProjectionLayout {
    segments: Vec<FusedProjectionSegment>,
    output_width: i32,
}

impl FusedProjectionLayout {
    /// Validates ordered unique components and checked total width.
    pub fn new(segments: impl IntoIterator<Item = FusedProjectionSegment>) -> Result<Self, Error> {
        let segments = segments.into_iter().collect::<Vec<_>>();
        if segments.is_empty() {
            return Err(Error::backend(
                "fused projection layout must contain at least one segment",
            ));
        }
        let mut names = std::collections::BTreeSet::new();
        let mut output_width = 0i32;
        for segment in &segments {
            if !names.insert(segment.name.clone()) {
                return Err(Error::backend(format!(
                    "fused projection segment {:?} is duplicated",
                    segment.name
                )));
            }
            output_width = output_width.checked_add(segment.width).ok_or_else(|| {
                Error::backend("fused projection output width overflowed signed 32-bit geometry")
            })?;
        }
        Ok(Self {
            segments,
            output_width,
        })
    }

    /// Returns component declarations in physical output order.
    pub fn segments(&self) -> &[FusedProjectionSegment] {
        &self.segments
    }

    /// Returns the checked total output width.
    pub const fn output_width(&self) -> i32 {
        self.output_width
    }

    /// Checked final-axis component ranges in declaration order.
    pub fn ranges(&self) -> impl Iterator<Item = std::ops::Range<i32>> + '_ {
        self.segments.iter().scan(0, |start, segment| {
            let end = *start + segment.width;
            let range = *start..end;
            *start = end;
            Some(range)
        })
    }

    /// Splits one fused result into component-major final-axis views.
    pub fn split<T: Tensor>(&self, output: &T, context: &T::Context) -> Result<Vec<T>, Error> {
        let actual = output
            .shape()
            .last()
            .copied()
            .ok_or_else(|| Error::backend("fused projection output has no feature axis"))?;
        if actual != self.output_width {
            return Err(Error::backend(format!(
                "fused projection emitted width {actual}, expected {}",
                self.output_width
            )));
        }
        let mut indexes = vec![Index::Full; output.shape().len()];
        self.ranges()
            .map(|range| {
                let last = indexes.len() - 1;
                indexes[last] = Index::Range(range.start, range.end);
                output.index(&indexes, context)
            })
            .collect()
    }
}

/// Parameterization policy for a reusable RMS normalization operator.
///
/// Architectures select the semantic scale form while the backend retains the
/// tensor implementation. In particular, learned-offset scales are evaluated
/// as `offset + weight`; the offset is not folded into checkpoint storage.
#[derive(Debug, Clone)]
pub enum NormalizationScale {
    /// Ordinary learned multiplicative scale.
    Learned(ParameterSpec),
    /// Learned scale offset by a fixed scalar at execution time.
    /// Normalization and scale arithmetic use float32; the final result is cast
    /// back to the input dtype.
    LearnedOffset {
        /// Stable checkpoint slot containing the learned offset tensor.
        weight: ParameterSpec,
        /// Fixed scalar added to every learned scale value.
        offset: f32,
    },
    /// RMS normalization without a learned scale.
    Unit,
}

/// Complete construction policy for an RMS normalization operator.
#[derive(Debug, Clone)]
pub struct NormalizationConstructionSpec {
    /// Logical input traversal retained by the FP32 reduction.
    pub reduction: NormalizationReduction,
    /// Independent reduction groups, with one scale per feature. When present,
    /// reduction and scale multiplication both use float32 before casting back.
    pub groups: Option<i32>,
    /// Normalized feature count.
    pub dimensions: i32,
    /// Numerical stability epsilon.
    pub epsilon: f32,
    /// Learned, learned-offset, or weightless scale policy.
    pub scale: NormalizationScale,
}

/// Reduction and scaling order for clipping a row to an L2 norm threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2ClipArithmetic {
    /// Blocked sum of rounded squares, followed by threshold divided by norm plus epsilon.
    Blocked,
    /// Four independent sums, merged left to right, then a scalar tail.
    /// Multiply the rounded inverse norm by the threshold.
    FourLane,
    /// Serial sum of rounded squares with the same reciprocal scaling.
    Serial,
}

/// FP32 RMS reduction traversal, independent of parameter storage.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum NormalizationReduction {
    /// Ordinary contiguous/grouped backend reduction.
    #[default]
    Native,
    /// Four-lane, four-chain FP32 cascaded reduction on each final-axis row.
    Cascaded,
    /// Eight-lane FP32 cascade with rounding before the learned gain.
    EightLaneInputPrecision,
    /// Channel-major `[batch, time, channel]` traversal. Complete sixteen-row
    /// blocks use one cascaded sum per row; remaining rows use four interleaved
    /// cascaded sums. A feature axis split into multiple logical heads uses
    /// four interleaved sums for every row. Singleton axes retain contiguous reduction.
    ChannelMajor {
        /// The source channel axis contains multiple independently normalized heads.
        grouped_channels: bool,
    },
}

/// Reduction and affine-rounding policy for final-axis layer normalization.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum LayerNormalizationArithmetic {
    /// Native backend normalization, including ordinary dtype promotion.
    #[default]
    Native,
    /// FP32 cascaded four-lane Welford moments. Reduced-precision inputs use
    /// `(x * inverse - mean * inverse) * gain + bias` before one output cast;
    /// F32 inputs subtract the mean before multiplying by the inverse. Final
    /// scalar moment merges use fused multiply-add; vector chains round their
    /// products and sums separately.
    CascadedMoments,
    /// Center the row and accumulate FP32 variance in 32-element blocks.
    /// The two 16-lane partials have explicit accumulation and merge order.
    /// The affine transform stays in FP32 before one cast to the input dtype.
    /// The validated geometry has a positive width divisible by 32.
    BlockedFloat32,
}

impl LayerNormalizationArithmetic {
    /// Optional backend mechanism required by this exact normalization equation.
    pub const fn required_operator_capabilities(self) -> NeuralOperatorCapabilities {
        match self {
            Self::Native => NeuralOperatorCapabilities::NONE,
            Self::CascadedMoments => NeuralOperatorCapabilities::CASCADED_LAYER_NORM,
            Self::BlockedFloat32 => NeuralOperatorCapabilities::BLOCKED_LAYER_NORM,
        }
    }
}

impl NormalizationConstructionSpec {
    /// Creates an RMS normalization with an ordinary learned scale.
    pub fn learned(dimensions: i32, epsilon: f32, weight: ParameterSpec) -> Self {
        Self {
            reduction: NormalizationReduction::Native,
            groups: None,
            dimensions,
            epsilon,
            scale: NormalizationScale::Learned(weight),
        }
    }

    /// Selects the FP32 reduction traversal over the complete feature axis.
    pub fn with_reduction(mut self, reduction: NormalizationReduction) -> Result<Self, Error> {
        self.reduction = reduction;
        if matches!(
            reduction,
            NormalizationReduction::ChannelMajor { .. } | NormalizationReduction::Cascaded
        ) {
            self.groups = Some(1);
        }
        self.validate()?;
        Ok(self)
    }

    /// Selects independent float32 reductions over equal contiguous groups.
    pub fn with_groups(mut self, groups: i32) -> Result<Self, Error> {
        self.groups = Some(groups);
        self.validate()?;
        Ok(self)
    }

    /// Validates feature geometry and fixed scalar policy.
    pub fn validate(&self) -> Result<(), Error> {
        let offset = match &self.scale {
            NormalizationScale::LearnedOffset { offset, .. } => Some(*offset),
            NormalizationScale::Learned(_) | NormalizationScale::Unit => None,
        };
        if self.dimensions <= 0
            || (self.reduction == NormalizationReduction::EightLaneInputPrecision
                && (self.groups.is_some() || offset.is_some()))
            || (matches!(
                self.reduction,
                NormalizationReduction::ChannelMajor { .. } | NormalizationReduction::Cascaded
            ) && self.groups != Some(1))
            || self
                .groups
                .is_some_and(|groups| groups <= 0 || self.dimensions % groups != 0)
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || offset.is_some_and(|offset| !offset.is_finite())
        {
            return Err(Error::backend(format!(
                "invalid RMS normalization construction: dimensions={} epsilon={} offset={offset:?}",
                self.dimensions, self.epsilon
            )));
        }
        Ok(())
    }
}

/// Fully normalized rotary-position algorithm selected by an architecture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RotaryAlgorithm {
    /// Unscaled rotary embeddings.
    Default,
    /// Keep full-head frequency spacing and set the remaining inverse
    /// frequencies to zero. Split-half pairing still spans the complete head.
    ZeroTail {
        /// Fraction of frequency pairs with nonzero inverse frequency.
        rotary_fraction: f32,
    },
    /// Uniform position interpolation by an extension factor.
    Linear {
        /// Context extension factor.
        factor: f32,
    },
    /// Llama 3 piecewise wavelength scaling.
    Llama3 {
        /// Context extension factor.
        factor: f32,
        /// Low-frequency wavelength boundary.
        low_frequency_factor: f32,
        /// High-frequency wavelength boundary.
        high_frequency_factor: f32,
        /// Context length used during training.
        original_max_positions: i32,
    },
    /// Rotary embeddings over a configurable prefix of each head.
    Proportional {
        /// Frequency scaling factor.
        factor: f32,
        /// Fraction of the head covered by rotary embeddings.
        rotary_fraction: f32,
    },
    /// YaRN frequency interpolation and attention concentration.
    Yarn {
        /// Context extension factor.
        factor: f32,
        /// Context length used during training.
        original_max_positions: i32,
        /// Fast correction rotation count.
        beta_fast: f32,
        /// Slow correction rotation count.
        beta_slow: f32,
        /// Explicit multiplier on rotary sine/cosine values. Architecture
        /// parsing resolves external attention-factor or mscale conventions.
        amplitude: f32,
        /// Whether correction boundaries are rounded to integer frequency slots.
        truncate: bool,
    },
}

impl RotaryAlgorithm {
    /// Validates the complete scalar geometry of this normalized algorithm.
    pub fn validate(self) -> Result<(), Error> {
        let positive = |value: f32| value.is_finite() && value > 0.0;
        let valid = match self {
            Self::Default => true,
            Self::ZeroTail { rotary_fraction } => {
                positive(rotary_fraction) && rotary_fraction <= 1.0
            }
            Self::Linear { factor } => positive(factor),
            Self::Llama3 {
                factor,
                low_frequency_factor,
                high_frequency_factor,
                original_max_positions,
            } => {
                positive(factor)
                    && positive(low_frequency_factor)
                    && positive(high_frequency_factor)
                    && high_frequency_factor > low_frequency_factor
                    && original_max_positions > 0
            }
            Self::Proportional {
                factor,
                rotary_fraction,
            } => positive(factor) && positive(rotary_fraction) && rotary_fraction <= 1.0,
            Self::Yarn {
                factor,
                original_max_positions,
                beta_fast,
                beta_slow,
                amplitude,
                ..
            } => {
                positive(factor)
                    && original_max_positions > 0
                    && positive(beta_fast)
                    && positive(beta_slow)
                    && beta_fast > beta_slow
                    && positive(amplitude)
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::backend(format!(
                "invalid normalized rotary algorithm: {self:?}"
            )))
        }
    }
}

/// Rounding policy for rotary position application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotaryArithmetic {
    /// Backend-native fused rotary application.
    Native,
    /// Advance absolute FP32 angles by a fixed FP32 factor per pair.
    /// Derive the tables from an absolute offset and round the second
    /// component’s product in FP32 before the fused update and output cast.
    RecurrentFloat32,
    /// Recurrent FP32 with platform-paired sine/cosine on supporting native paths.
    RecurrentFloat32Paired,
    /// Keep trigonometric tables, products and sums in FP32 and cast only
    /// the completed rotated value to the input dtype.
    Float32Products,
    /// Compute trigonometric values and amplitude in FP32, cast to the input
    /// dtype, and round each product before adding the rotated components.
    InputProducts,
    /// Compute trigonometric values and amplitude in FP32, round the table to
    /// the input dtype, then apply FP32 products and sums before one output cast.
    InputTableFloat32Products,
}

impl RotaryArithmetic {
    /// Whether absolute positions advance with the recurrent FP32 angle equation.
    pub const fn is_recurrent(self) -> bool {
        matches!(self, Self::RecurrentFloat32 | Self::RecurrentFloat32Paired)
    }
}

/// Complete backend-neutral rotary-position construction specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotarySpec {
    /// Explicit product rounding policy.
    pub arithmetic: RotaryArithmetic,
    /// Rotated head dimensions.
    pub dimensions: i32,
    /// Base frequency.
    pub base: f32,
    /// Whether adjacent pairs are rotated instead of split halves.
    pub traditional: bool,
    /// Fully normalized algorithm and scalar policy.
    pub algorithm: RotaryAlgorithm,
}

/// Rotary construction data consumed by a concrete backend.
#[derive(Debug, Clone)]
pub struct PreparedRotarySpec {
    /// Explicit product rounding policy.
    pub arithmetic: RotaryArithmetic,
    /// Rotated head dimensions.
    pub dimensions: i32,
    /// Base frequency for generated schedules.
    pub base: f32,
    /// Whether adjacent pairs are rotated instead of split halves.
    pub traditional: bool,
    /// Frequency representation and native application policy.
    pub algorithm: PreparedRotaryAlgorithm,
}

/// Backend rotary mechanisms after portable frequency preparation.
#[derive(Debug, Clone)]
pub enum PreparedRotaryAlgorithm {
    /// Ordinary rotary embeddings with uniform position interpolation.
    Standard {
        /// Context extension factor, or one for unscaled embeddings.
        factor: f32,
    },
    /// One frequency denominator per pair, in rotary order. An infinite
    /// denominator gives a zero inverse frequency and leaves that pair unrotated.
    FrequencyTable(Vec<f32>),
    /// Rotary embeddings over a prefix of each head.
    Proportional {
        /// Frequency scaling factor.
        factor: f32,
        /// Fraction of the head covered by rotary embeddings.
        rotary_fraction: f32,
    },
    /// YaRN interpolation with a resolved inverse-frequency table.
    Yarn {
        /// One F32 inverse frequency per rotating pair.
        inverse_frequencies: Vec<f32>,
        /// Multiplicative attention concentration for the rotary prefix.
        amplitude: f32,
    },
}

/// Frequencies a native rotary operator applies at absolute positions.
#[derive(Debug, Clone, PartialEq)]
pub struct RotaryFrequencies {
    /// One inverse frequency per rotated pair, or `None` for the generated
    /// schedule `base^(-2i / dimensions)`.
    pub inverse_frequencies: Option<Vec<f32>>,
    /// Multiplier of absolute positions.
    pub position_scale: f32,
}

impl PreparedRotarySpec {
    /// Validates the prepared geometry and algorithm and resolves the
    /// frequencies and position scale a backend applies at ordinary offsets.
    pub fn frequencies(&self) -> Result<RotaryFrequencies, Error> {
        if !self.base.is_finite()
            || self.base <= 0.
            || self.dimensions <= 0
            || self.dimensions % 2 != 0
        {
            return Err(Error::backend("invalid rotary specification"));
        }
        let pairs = self.dimensions as usize / 2;
        let inverse_frequencies = match &self.algorithm {
            PreparedRotaryAlgorithm::Standard { factor }
                if factor.is_finite() && *factor > 0. && factor.recip().is_finite() =>
            {
                None
            }
            PreparedRotaryAlgorithm::FrequencyTable(denominators)
                if denominators.len() == pairs
                    && denominators
                        .iter()
                        .all(|&frequency| frequency > 0. && frequency.recip().is_finite()) =>
            {
                Some(
                    denominators
                        .iter()
                        .map(|frequency| frequency.recip())
                        .collect(),
                )
            }
            PreparedRotaryAlgorithm::Proportional {
                factor,
                rotary_fraction,
            } if factor.is_finite()
                && *factor > 0.
                && *rotary_fraction > 0.
                && *rotary_fraction <= 1. =>
            {
                let active = (((rotary_fraction * self.dimensions as f32).round() as usize) / 2)
                    .clamp(1, pairs);
                Some(
                    (0..pairs)
                        .map(|pair| {
                            if pair < active {
                                (self.base.powf(pair as f32 / pairs as f32) / factor).recip()
                            } else {
                                0.
                            }
                        })
                        .collect(),
                )
            }
            PreparedRotaryAlgorithm::Yarn {
                inverse_frequencies,
                amplitude,
            } if inverse_frequencies.len() == pairs
                && inverse_frequencies
                    .iter()
                    .all(|value| value.is_finite() && *value > 0.)
                && amplitude.is_finite()
                && *amplitude > 0. =>
            {
                Some(inverse_frequencies.clone())
            }
            _ => {
                return Err(Error::backend(
                    "requested rotary frequency algorithm is unsupported or invalid",
                ))
            }
        };
        let position_scale = match self.algorithm {
            PreparedRotaryAlgorithm::Standard { factor } => factor.recip(),
            _ => 1.,
        };
        Ok(RotaryFrequencies {
            inverse_frequencies,
            position_scale,
        })
    }
}

fn yarn_inverse_frequencies(
    dims: i32,
    base: f32,
    factor: f32,
    original_context: f32,
    beta_fast: f32,
    beta_slow: f32,
    truncate: bool,
) -> Vec<f32> {
    let correction = |rotations: f32| {
        dims as f64
            * (original_context as f64 / (rotations as f64 * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * (base as f64).ln())
    };
    let low = if truncate {
        correction(beta_fast).floor()
    } else {
        correction(beta_fast)
    }
    .max(0.0) as f32;
    let high = if truncate {
        correction(beta_slow).ceil()
    } else {
        correction(beta_slow)
    }
    .min((dims - 1) as f64) as f32;
    let width = if low == high { 0.001 } else { high - low };
    (0..dims / 2)
        .map(|index| {
            let base_frequency = base.powf(2.0 * index as f32 / dims as f32);
            let ramp = ((index as f32 - low) / width).clamp(0.0, 1.0);
            let extrapolation_mask = 1.0 - ramp;
            (1.0 / (factor * base_frequency)) * (1.0 - extrapolation_mask)
                + (1.0 / base_frequency) * extrapolation_mask
        })
        .collect()
}

impl RotarySpec {
    /// Validates rotary geometry and prepares portable frequency tables.
    pub fn prepare(self) -> Result<PreparedRotarySpec, Error> {
        self.algorithm.validate()?;
        if self.dimensions <= 0
            || self.dimensions % 2 != 0
            || !self.base.is_finite()
            || self.base <= 0.0
        {
            return Err(Error::backend(
                "invalid rotary head geometry or frequency base",
            ));
        }
        if self.arithmetic.is_recurrent()
            && !matches!(
                self.algorithm,
                RotaryAlgorithm::Default | RotaryAlgorithm::Linear { .. }
            )
        {
            return Err(Error::backend(
                "recurrent rotary angles require uniform position scaling",
            ));
        }
        let denominator = |index: i32| self.base.powf(2.0 * index as f32 / self.dimensions as f32);
        let pairs = 0..self.dimensions / 2;
        let algorithm = match self.algorithm {
            RotaryAlgorithm::Default => PreparedRotaryAlgorithm::Standard { factor: 1.0 },
            RotaryAlgorithm::Linear { factor } => PreparedRotaryAlgorithm::Standard { factor },
            RotaryAlgorithm::ZeroTail { rotary_fraction } => {
                let active = (rotary_fraction * self.dimensions as f32) as i32 / 2;
                PreparedRotaryAlgorithm::FrequencyTable(
                    pairs
                        .map(|index| {
                            if index < active {
                                denominator(index)
                            } else {
                                f32::INFINITY
                            }
                        })
                        .collect(),
                )
            }
            RotaryAlgorithm::Llama3 {
                factor,
                low_frequency_factor,
                high_frequency_factor,
                original_max_positions,
            } => {
                let original = original_max_positions as f32;
                let low = original / low_frequency_factor;
                let high = original / high_frequency_factor;
                PreparedRotaryAlgorithm::FrequencyTable(
                    pairs
                        .map(|index| {
                            let frequency = denominator(index);
                            let wavelength = (2.0 * std::f32::consts::PI) * frequency;
                            if wavelength > low {
                                frequency * factor
                            } else if wavelength > high && wavelength < low {
                                let smooth = (wavelength.recip() * original - low_frequency_factor)
                                    / (high_frequency_factor - low_frequency_factor);
                                frequency / ((1.0 - smooth) / factor + smooth)
                            } else {
                                frequency
                            }
                        })
                        .collect(),
                )
            }
            RotaryAlgorithm::Proportional {
                factor,
                rotary_fraction,
            } => PreparedRotaryAlgorithm::Proportional {
                factor,
                rotary_fraction,
            },
            RotaryAlgorithm::Yarn {
                factor,
                original_max_positions,
                beta_fast,
                beta_slow,
                amplitude,
                truncate,
            } => PreparedRotaryAlgorithm::Yarn {
                inverse_frequencies: yarn_inverse_frequencies(
                    self.dimensions,
                    self.base,
                    factor,
                    original_max_positions as f32,
                    beta_fast,
                    beta_slow,
                    truncate,
                ),
                amplitude,
            },
        };
        Ok(PreparedRotarySpec {
            arithmetic: self.arithmetic,
            dimensions: self.dimensions,
            base: self.base,
            traditional: self.traditional,
            algorithm,
        })
    }
}

/// Physical scalar type of a neural tensor, independent of checkpoint encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorElementType {
    /// Boolean.
    Bool,
    /// IEEE half precision.
    F16,
    /// Brain floating point.
    Bf16,
    /// IEEE single precision.
    F32,
    /// IEEE double precision.
    F64,
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// Complex pair of IEEE single-precision values.
    Complex64,
}

/// Cold facts about a deferred neural observation. The prototype supplies shape;
/// these facts describe the generated value and its additional creation cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratedTensorSource {
    /// Conservative native storage bound for the source graph and temporaries.
    pub creation_bytes: u64,
    /// Actual scalar type promised by the mechanism, or unknown to that mechanism.
    pub element_type: Option<TensorElementType>,
}

/// Read-only evidence from a neural mechanism. Creating diagnostic values is deferred until
/// the observing owner has reserved their storage and transform costs.
pub trait TensorValueObserver<T: Tensor> {
    /// Borrows a value already needed by inference.
    fn observe(&mut self, input: &T) -> Result<(), Error>;
    /// Offers an additional diagnostic of exactly the prototype's geometry.
    /// `source` conservatively covers its native graph and temporaries.
    /// The factory may be omitted when the observation is not selected.
    fn observe_generated(
        &mut self,
        prototype: &T,
        source: &GeneratedTensorSource,
        generate: &mut dyn FnMut() -> Result<T, Error>,
    ) -> Result<(), Error>;
}

/// Actual projection-input evidence, including selected input quantization.
/// This name preserves the existing projection observation contract.
pub use TensorValueObserver as ProjectionInputObserver;

/// Backend-native affine projection used by shared architectures.
pub trait LinearOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Preferred floating input precision of the bound parameters, when known.
    /// This is a metadata query; it must not evaluate or materialize weights.
    /// Dense weights report their scalar type, affine weights their scale type.
    /// Formats without an unambiguous floating input precision return `None`.
    fn parameter_element_type(&self) -> Option<TensorElementType> {
        None
    }
    /// Selects explicit floating projection arithmetic. Unsupported backends reject it.
    fn set_compute_element(&mut self, element: Option<TensorElementType>) -> Result<(), Error> {
        if element.is_some() {
            Err(Error::backend(
                "explicit projection precision is unsupported",
            ))
        } else {
            Ok(())
        }
    }

    /// Returns the only parameter input of a replayable, lazy projection.
    ///
    /// A backend may certify this binding if the complete forward uses only
    /// the input, this parameter and immutable graph constants. Host evaluation
    /// and mutable operator state are incompatible with this binding.
    fn fixed_shape_replay_weight(&self, _input: &T, _context: &T::Context) -> Option<&T> {
        None
    }

    /// Applies the projection without host materialization.
    fn forward(&mut self, input: &T, context: &T::Context) -> Result<T, Error>;
    /// Projects one input with two independent weights, allowing shared activation preparation.
    fn forward_pair(
        &mut self,
        other: &mut Self,
        input: &T,
        context: &T::Context,
    ) -> Result<(T, T), Error>
    where
        Self: Sized,
    {
        Ok((
            self.forward(input, context)?,
            other.forward(input, context)?,
        ))
    }
    /// For FP32 activations and a reduced-precision floating weight, rounds
    /// the dot operands to the weight's scalar type and returns FP32.
    fn forward_with_rounded_weight_inputs(
        &mut self,
        input: &T,
        context: &T::Context,
    ) -> Result<T, Error> {
        use TensorElementType::{Bf16, F16, F32};
        if input.element_type() == Some(F32) {
            if let Some(precision @ (F16 | Bf16)) = self.parameter_element_type() {
                let rounded = input
                    .cast_float(precision, context)?
                    .cast_float(F32, context)?;
                return self.forward(&rounded, context);
            }
        }
        self.forward(input, context)
    }

    /// Projects while optionally exposing the actual multiplication input.
    /// Mechanisms that transform inputs must override this default identity path.
    fn forward_with_input_observer(
        &mut self,
        input: &T,
        context: &T::Context,
        observer: Option<&mut dyn ProjectionInputObserver<T>>,
    ) -> Result<T, Error> {
        if let Some(observer) = observer {
            observer.observe(input)?;
        }
        self.forward(input, context)
    }
}

/// Backend-native token embedding used by shared architectures.
pub trait EmbeddingOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Floating scalar type produced by lookup, without submitting a lookup.
    /// This describes the actual bound representation, including packed tables.
    fn output_element_type(&self) -> Option<TensorElementType> {
        None
    }
    /// Forms an embedding from weights over vocabulary rows. The final input
    /// axis equals the vocabulary; coefficients round to the materialized
    /// embedding arithmetic before multiplication. This neither samples tokens
    /// nor normalizes coefficients. Packed tables require bounded row access.
    /// A vocabulary-partitioned table returns its local contribution, just as
    /// lookup does; distributed composition sums contributions explicitly.
    fn weighted_sum(&mut self, coefficients: &T, context: &T::Context) -> Result<T, Error> {
        let _ = (coefficients, context);
        Err(Error::backend(
            "weighted embedding is not implemented by this backend",
        ))
    }
    /// Looks up token embeddings.
    fn forward(&mut self, input: &T, context: &T::Context) -> Result<T, Error>;
    /// Looks up global token IDs under an explicit validation/sentinel policy.
    /// A vocabulary-sharded table returns its owned contribution and typed zero
    /// for valid IDs outside its row range. This performs no collective; callers
    /// combine contributions before applying complete-embedding transformations.
    fn lookup(
        &mut self,
        input: &T,
        policy: EmbeddingLookupPolicy,
        context: &T::Context,
    ) -> Result<T, Error> {
        policy.validate()?;
        match policy {
            EmbeddingLookupPolicy::Strict => self.forward(input, context),
            EmbeddingLookupPolicy::ZeroSentinel(_)
                if input.element_type() == Some(TensorElementType::U32) =>
            {
                self.forward(input, context)
            }
            EmbeddingLookupPolicy::ZeroSentinel(sentinel) => {
                let mask = input.equal_i32(sentinel, context)?;
                let zero_id = T::full_i32(0, &[], context)?;
                let safe_ids = T::where_condition(&mask, &zero_id, input, context)?;
                let rows = self.forward(&safe_ids, context)?;
                let zero_rows = rows.zeros_like(context)?;
                T::where_condition(&mask.expand_dims(-1, context)?, &zero_rows, &rows, context)
            }
        }
    }
    /// Projects hidden states through the transposed embedding table.
    fn as_linear(&mut self, input: &T, context: &T::Context) -> Result<T, Error>;
    /// Exposes the multiplication input of a tied readout. Input-transforming
    /// mechanisms override this default identity path.
    fn as_linear_with_input_observer(
        &mut self,
        input: &T,
        context: &T::Context,
        observer: Option<&mut dyn ProjectionInputObserver<T>>,
    ) -> Result<T, Error> {
        if let Some(observer) = observer {
            observer.observe(input)?;
        }
        self.as_linear(input, context)
    }
}

/// Backend-native normalization operator.
pub trait NormalizationOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Applies normalization.
    fn forward(&mut self, input: &T, context: &T::Context) -> Result<T, Error>;
}

/// Construction specification for a normalized low-rank projection.
#[derive(Debug, Clone)]
pub struct LowRankProjectionSpec {
    /// Optional input-to-rank projection. When omitted, the input is already
    /// represented in rank space.
    pub first: Option<LinearSpec>,
    /// Normalization applied in rank space.
    pub normalization: NormalizationConstructionSpec,
    /// Rank-to-output projection.
    pub second: LinearSpec,
}

impl LowRankProjectionSpec {
    /// Validates that both projections and normalization agree on rank width.
    pub fn validate(&self) -> Result<(), Error> {
        self.logical_parameters().map(|_| ())
    }

    pub(crate) fn validate_geometry(&self) -> Result<(), Error> {
        let rank = self.normalization.dimensions;
        if rank <= 0 {
            return Err(Error::backend(format!(
                "low-rank normalization dimensions must be positive, got {rank}"
            )));
        }
        if self.second.input != rank {
            return Err(Error::backend(format!(
                "low-rank second projection expects {} inputs but rank width is {rank}",
                self.second.input
            )));
        }
        if let Some(first) = &self.first {
            if first.output != rank {
                return Err(Error::backend(format!(
                    "low-rank first projection emits {} values but rank width is {rank}",
                    first.output
                )));
            }
        }
        Ok(())
    }
}

/// Reusable normalized low-rank projection with statically dispatched backend
/// operators.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct LowRankProjection<B: NeuralBackend> {
    /// Optional input-to-rank projection.
    pub first: Option<B::Linear>,
    /// Rank-space normalization.
    pub normalization: B::Normalization,
    /// Rank-to-output projection.
    pub second: B::Linear,
}

impl<B: NeuralBackend> LowRankProjection<B> {
    /// Builds an unloaded low-rank projection from architecture-owned
    /// parameter identities and physical formats.
    pub fn new(
        spec: LowRankProjectionSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        Ok(Self {
            first: spec
                .first
                .map(|projection| B::linear(projection, context))
                .transpose()?,
            normalization: B::normalization(spec.normalization, context)?,
            second: B::linear(spec.second, context)?,
        })
    }

    /// Applies the optional first projection, rank normalization, and second
    /// projection without backend-value conversion.
    pub fn forward(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_with_normalized_rank(input, context, |rank, _| Ok(rank))
    }

    /// Runs the same projection while allowing its owner to observe or replace
    /// the normalized rank value consumed by the second matrix. Ordinary forward
    /// uses an identity callback and creates no additional tensors.
    pub fn forward_with_normalized_rank<F>(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        normalized_rank: F,
    ) -> Result<B::Tensor, Error>
    where
        F: FnOnce(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let rank = match &mut self.first {
            Some(first) => first.forward(input, context)?,
            None => input.clone(),
        };
        let rank = normalized_rank(self.normalization.forward(&rank, context)?, context)?;
        self.second.forward(&rank, context)
    }
}

/// Backend-native rotary-position operator.
pub trait RotaryOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Applies the architecture-selected rotary position source.
    /// Sequence positions occupy the penultimate axis and features the final
    /// axis; preceding axes identify independent batches or attention heads.
    fn forward(
        &mut self,
        input: &T,
        position: RotaryPosition<'_, T>,
        context: &T::Context,
    ) -> Result<T, Error>;

    /// Applies rotary positions only to the selected final-axis subspace and
    /// leaves every other feature unchanged.
    fn forward_subspace(
        &mut self,
        input: &T,
        subspace: RotarySubspace,
        position: RotaryPosition<'_, T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        let width = *input
            .shape()
            .last()
            .ok_or_else(|| Error::backend("rotary input must have a feature axis"))?;
        let (start, dimensions) = subspace.resolve(width)?;
        if start == 0 && dimensions == width {
            return self.forward(input, position, context);
        }
        let end = start + dimensions;
        let mut indexes = vec![Index::Full; input.shape().len()];
        indexes[input.shape().len() - 1] = Index::Range(start, end);
        let selected = input.index(&indexes, context)?;
        let rotated = self.forward(&selected, position, context)?;
        let mut pieces = Vec::with_capacity(3);
        if start > 0 {
            indexes[input.shape().len() - 1] = Index::Range(0, start);
            pieces.push(input.index(&indexes, context)?);
        }
        pieces.push(rotated);
        if end < width {
            indexes[input.shape().len() - 1] = Index::Range(end, width);
            pieces.push(input.index(&indexes, context)?);
        }
        T::concatenate(&pieces, -1, context)
    }
}

/// Final-axis feature range selected for rotary position encoding.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum RotarySubspace {
    /// Rotate the complete final feature axis.
    Full,
    /// Rotate one contiguous half-open final-axis range.
    Range {
        /// First rotated feature.
        start: i32,
        /// Number of rotated features.
        dimensions: i32,
    },
}

impl RotarySubspace {
    fn resolve(self, width: i32) -> Result<(i32, i32), Error> {
        let (start, dimensions) = match self {
            Self::Full => (0, width),
            Self::Range { start, dimensions } => (start, dimensions),
        };
        if width <= 0
            || start < 0
            || dimensions <= 0
            || dimensions % 2 != 0
            || start > width - dimensions
        {
            return Err(Error::backend(format!(
                "rotary subspace start={start} dimensions={dimensions} is invalid for width {width}"
            )));
        }
        Ok((start, dimensions))
    }
}

/// Position data supplied to a backend-native rotary operator.
#[derive(Debug)]
pub enum RotaryPosition<'a, T> {
    /// Ordinary contiguous sequence positions beginning at this offset.
    Offset(i32),
    /// Caller-provided cosine and sine tensors for explicit positions.
    Embeddings {
        /// Cosine values shaped for the input sequence and rotary dimensions.
        cosine: &'a T,
        /// Sine values shaped for the input sequence and rotary dimensions.
        sine: &'a T,
    },
}

impl<T> Copy for RotaryPosition<'_, T> {}

impl<T> Clone for RotaryPosition<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Architecture-selected scoring policy for top-k group selection.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum GroupScoring {
    /// Apply softmax across all group logits before selection.
    Softmax,
    /// Select the largest raw logits, then softmax only the selected entries.
    SelectedSoftmax,
    /// Apply elementwise sigmoid scores before grouped selection.
    Sigmoid,
    /// Apply the square root of softplus before selection.
    SqrtSoftplus,
}

/// Ordering of selected groups before coefficient normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSelectionOrder {
    /// Rank the selected set by descending selection score.
    Ranked,
    /// Retain value-only median-partition order without a subsequent score sort.
    /// Coefficient reductions consume this order; mixture accumulation has its
    /// own independent reduction policy.
    Partition,
}

/// Backend-neutral top-k group-selection semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopKGroupSelectionSpec {
    order: GroupSelectionOrder,
    group_count: i32,
    top_k: i32,
    scoring: GroupScoring,
    normalize_selected: bool,
    normalization_epsilon: f32,
    coefficient_scale: f32,
    selection_partitions: i32,
    selected_groups: i32,
}

/// Construction specification for a learned top-k selector projection.
#[derive(Debug, Clone)]
pub struct TopKGroupSelectorSpec {
    /// Hidden width consumed by the selector projection.
    input_dimensions: i32,
    /// Stable selector projection parameter identity.
    weight: ParameterSpec,
    /// Optional ordinary projection bias. This contributes to selector logits
    /// before scoring, selection, and selected-score normalization.
    bias: Option<ParameterSpec>,
    /// Optional correction bias used only to choose group IDs. Gathered
    /// selection scores remain unbiased.
    correction_bias: Option<ParameterSpec>,
    /// Optional learned scaling applied after weightless RMS normalization of
    /// the selector input.
    input_transform: Option<SelectorInputTransformSpec>,
    /// Optional learned per-group multiplier gathered after selection.
    coefficient_scale: Option<ParameterSpec>,
    /// Physical encoding and exact companion identities of the selector projection.
    format: LinearFormatSpec,
    /// Architecture-selected scoring and selection semantics.
    selection: TopKGroupSelectionSpec,
    arithmetic: RoutingArithmetic,
    ordered_f32_routing: bool,
    logit_scale: f32,
}

/// Arithmetic dtype for one routing stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingPrecision {
    /// Retain the dtype produced by the preceding stage.
    Preserve,
    /// Use the dtype of the original selector input.
    Input,
    /// Evaluate or retain the stage in FP32.
    Float32,
}
/// Independent precision of projection, score calculation and final coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutingArithmetic {
    /// Router dot-product precision.
    pub projection: RoutingPrecision,
    /// Nonlinearity and selected normalization precision.
    pub scores: RoutingPrecision,
    /// Dtype consumed by expert mixture multiplication.
    pub coefficients: RoutingPrecision,
}
impl RoutingArithmetic {
    /// Uses a single arithmetic dtype throughout routing.
    pub const fn uniform(precision: RoutingPrecision) -> Self {
        Self {
            projection: precision,
            scores: precision,
            coefficients: precision,
        }
    }
}

/// Learned normalization and scale applied before a selector projection.
/// Weightless normalization uses FP32 for F16/BF16 inputs, then returns to the
/// input type before scaling. Optional inverse-width scaling preserves that type.
#[derive(Debug, Clone)]
pub struct SelectorInputTransformSpec {
    /// Weightless RMS-normalization epsilon.
    epsilon: f32,
    /// Learned feature-wise multiplier.
    scale: ParameterSpec,
    /// Whether to additionally multiply by `1 / sqrt(input_dimensions)`.
    inverse_sqrt_dimensions: bool,
}

impl SelectorInputTransformSpec {
    /// Creates a validated selector-input transformation.
    pub fn new(
        epsilon: f32,
        scale: ParameterSpec,
        inverse_sqrt_dimensions: bool,
    ) -> Result<Self, Error> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::backend(
                "selector input RMS epsilon must be finite and nonnegative",
            ));
        }
        Ok(Self {
            epsilon,
            scale,
            inverse_sqrt_dimensions,
        })
    }

    /// Returns the RMS epsilon.
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }
    /// Returns the learned input scale.
    pub const fn scale(&self) -> &ParameterSpec {
        &self.scale
    }
    /// Returns whether inverse-square-root width scaling is selected.
    pub const fn inverse_sqrt_dimensions(&self) -> bool {
        self.inverse_sqrt_dimensions
    }
}

impl TopKGroupSelectorSpec {
    /// Projects exact parameter references without changing selector geometry or equations.
    pub fn map_parameters(
        &self,
        mut map: impl FnMut(&ParameterSpec) -> Result<ParameterSpec, Error>,
    ) -> Result<Self, Error> {
        let mut projected = self.clone();
        projected.weight = map(&self.weight)?;
        projected.bias = self.bias.as_ref().map(&mut map).transpose()?;
        projected.correction_bias = self.correction_bias.as_ref().map(&mut map).transpose()?;
        projected.coefficient_scale = self.coefficient_scale.as_ref().map(&mut map).transpose()?;
        if let Some(transform) = &mut projected.input_transform {
            transform.scale = map(&transform.scale)?;
        }
        projected.format = self.format.map_parameters(&mut map)?;
        projected.validate()?;
        Ok(projected)
    }

    /// Creates a selector projection with no optional parameters.
    pub fn new(
        input_dimensions: i32,
        weight: ParameterSpec,
        format: LinearFormatSpec,
        selection: TopKGroupSelectionSpec,
    ) -> Result<Self, Error> {
        let precision = match selection.scoring() {
            GroupScoring::Sigmoid | GroupScoring::SqrtSoftplus => RoutingPrecision::Float32,
            _ => RoutingPrecision::Preserve,
        };
        let spec = Self {
            logit_scale: 1.0,
            arithmetic: RoutingArithmetic::uniform(precision),
            ordered_f32_routing: false,
            input_dimensions,
            weight,
            bias: None,
            correction_bias: None,
            input_transform: None,
            coefficient_scale: None,
            format,
            selection,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Sets independent projection, score and mixture-coefficient precision.
    pub fn with_arithmetic(mut self, arithmetic: RoutingArithmetic) -> Self {
        self.arithmetic = arithmetic;
        self
    }
    /// Returns the complete arithmetic policy retained for controlled routing too.
    pub const fn arithmetic(&self) -> RoutingArithmetic {
        self.arithmetic
    }

    /// Uses an ordered FP32 projection, direct scalar sigmoid, and a blocked
    /// sum for selected-score normalization. The backend can use a full
    /// matrix product for large projections and a sixteen-lane fused dot
    /// for short projections.
    pub fn with_ordered_f32_routing(mut self) -> Result<Self, Error> {
        self.ordered_f32_routing = true;
        self.validate()?;
        Ok(self)
    }

    /// Whether this selector uses ordered FP32 routing arithmetic.
    pub const fn uses_ordered_f32_routing(&self) -> bool {
        self.ordered_f32_routing
    }

    /// Scales projected logits, including ordinary bias, before scoring and
    /// selection-only correction. The scale uses projection arithmetic.
    pub fn with_logit_scale(mut self, scale: f32) -> Result<Self, Error> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::backend(
                "selector logit scale must be finite and positive",
            ));
        }
        self.logit_scale = scale;
        Ok(self)
    }

    /// Returns the multiplier applied before the scoring nonlinearity.
    pub const fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    /// Adds an ordinary projection bias.
    pub fn with_bias(mut self, bias: ParameterSpec) -> Result<Self, Error> {
        self.bias = Some(bias);
        self.validate()?;
        Ok(self)
    }
    /// Adds a selection-only correction bias.
    pub fn with_correction_bias(mut self, bias: ParameterSpec) -> Result<Self, Error> {
        self.correction_bias = Some(bias);
        self.validate()?;
        Ok(self)
    }
    /// Adds an input normalization transformation.
    pub fn with_input_transform(mut self, transform: SelectorInputTransformSpec) -> Self {
        self.input_transform = Some(transform);
        self
    }
    /// Adds a learned coefficient multiplier.
    pub fn with_coefficient_scale(mut self, scale: ParameterSpec) -> Self {
        self.coefficient_scale = Some(scale);
        self
    }
    /// Returns the input width.
    pub const fn input_dimensions(&self) -> i32 {
        self.input_dimensions
    }
    /// Returns the selector projection parameter.
    pub const fn weight(&self) -> &ParameterSpec {
        &self.weight
    }
    /// Returns the ordinary projection bias.
    pub const fn bias(&self) -> Option<&ParameterSpec> {
        self.bias.as_ref()
    }
    /// Returns the selection correction bias.
    pub const fn correction_bias(&self) -> Option<&ParameterSpec> {
        self.correction_bias.as_ref()
    }
    /// Returns the optional input transformation.
    pub const fn input_transform(&self) -> Option<&SelectorInputTransformSpec> {
        self.input_transform.as_ref()
    }
    /// Returns the learned coefficient multiplier.
    pub const fn coefficient_scale(&self) -> Option<&ParameterSpec> {
        self.coefficient_scale.as_ref()
    }
    /// Returns the physical projection format.
    pub const fn format(&self) -> &LinearFormatSpec {
        &self.format
    }
    /// Replaces only the selector's physical encoding and companion identities.
    pub fn with_format(mut self, format: LinearFormatSpec) -> Result<Self, Error> {
        self.format = format;
        self.validate()?;
        Ok(self)
    }
    /// Returns the group-selection semantics.
    pub const fn selection(&self) -> TopKGroupSelectionSpec {
        self.selection
    }

    /// Validates positive input geometry.
    pub fn validate(&self) -> Result<(), Error> {
        self.format.validate_for_weight(&self.weight)?;
        if self.ordered_f32_routing
            && (self.format.encoding() != LinearFormat::Dense
                || self.selection.scoring() != GroupScoring::Sigmoid
                || self.arithmetic != RoutingArithmetic::uniform(RoutingPrecision::Float32))
        {
            return Err(Error::backend(
                "ordered FP32 routing requires dense weights and FP32 sigmoid scoring",
            ));
        }
        if self.input_dimensions <= 0 {
            return Err(Error::backend(format!(
                "selector input dimensions must be positive, got {}",
                self.input_dimensions
            )));
        }
        if self
            .input_transform
            .as_ref()
            .is_some_and(|transform| !transform.epsilon.is_finite() || transform.epsilon < 0.0)
        {
            return Err(Error::backend(
                "selector input RMS epsilon must be finite and nonnegative",
            ));
        }
        if self
            .bias
            .as_ref()
            .zip(self.correction_bias.as_ref())
            .is_some_and(|(bias, correction_bias)| bias.id == correction_bias.id)
        {
            return Err(Error::backend(
                "selector projection bias and correction bias require distinct parameter identities",
            ));
        }
        Ok(())
    }
}

impl TopKGroupSelectionSpec {
    /// Creates a validated top-k group-selection policy.
    pub fn new(
        group_count: i32,
        top_k: i32,
        scoring: GroupScoring,
        normalize_selected: bool,
    ) -> Result<Self, Error> {
        if group_count <= 0 {
            return Err(Error::backend(format!(
                "group count must be positive, got {group_count}"
            )));
        }
        if top_k <= 0 || top_k > group_count {
            return Err(Error::backend(format!(
                "top-k selection count must be in 1..={group_count}, got {top_k}"
            )));
        }
        Ok(Self {
            order: GroupSelectionOrder::Ranked,
            group_count,
            top_k,
            scoring,
            normalize_selected,
            normalization_epsilon: 0.0,
            coefficient_scale: 1.0,
            selection_partitions: 1,
            selected_groups: 1,
        })
    }

    /// Selects the order consumed by gathered-score normalization.
    pub const fn with_order(mut self, order: GroupSelectionOrder) -> Self {
        self.order = order;
        self
    }

    /// Returns the selected-score ordering policy.
    pub const fn order(self) -> GroupSelectionOrder {
        self.order
    }

    /// Selects grouped selection semantics.
    pub fn with_groups(
        mut self,
        selection_partitions: i32,
        selected_groups: i32,
    ) -> Result<Self, Error> {
        if selection_partitions <= 0
            || selected_groups <= 0
            || selected_groups > selection_partitions
            || self.group_count % selection_partitions != 0
            || self.top_k > selected_groups * (self.group_count / selection_partitions)
        {
            return Err(Error::backend(format!(
                "invalid grouped selection geometry: group_count={} top_k={} partitions={selection_partitions} selected_partitions={selected_groups}",
                self.group_count, self.top_k
            )));
        }
        self.selection_partitions = selection_partitions;
        self.selected_groups = selected_groups;
        Ok(self)
    }

    /// Selects denominator epsilon and final grouped contribution scale.
    pub fn with_weight_policy(
        mut self,
        normalization_epsilon: f32,
        coefficient_scale: f32,
    ) -> Result<Self, Error> {
        if !normalization_epsilon.is_finite()
            || normalization_epsilon < 0.0
            || !coefficient_scale.is_finite()
            || coefficient_scale <= 0.0
        {
            return Err(Error::backend(
                "selection normalization epsilon must be finite and nonnegative and grouped scaling must be finite and positive",
            ));
        }
        self.normalization_epsilon = normalization_epsilon;
        self.coefficient_scale = coefficient_scale;
        Ok(self)
    }

    /// Returns the total number of selectable groups.
    pub const fn group_count(self) -> i32 {
        self.group_count
    }

    /// Returns the number of selected groups per token.
    pub const fn top_k(self) -> i32 {
        self.top_k
    }

    /// Returns the score transformation applied before selection.
    pub const fn scoring(self) -> GroupScoring {
        self.scoring
    }

    /// Returns whether selected scores are renormalized to sum to one.
    pub const fn normalize_selected(self) -> bool {
        self.normalize_selected
    }

    /// Returns the epsilon added to selected-score normalization.
    pub const fn normalization_epsilon(self) -> f32 {
        self.normalization_epsilon
    }

    /// Returns the final grouped contribution multiplier.
    pub const fn coefficient_scale(self) -> f32 {
        self.coefficient_scale
    }

    /// Returns the number of equal contiguous groups.
    pub const fn selection_partitions(self) -> i32 {
        self.selection_partitions
    }

    /// Returns the number of groups eligible for group selection.
    pub const fn selected_groups(self) -> i32 {
        self.selected_groups
    }
}

/// Backend-native result of one top-k group selection.
#[derive(Debug, Clone)]
pub struct GroupSelection<T> {
    /// Selected group IDs shaped `[..., top_k]`.
    group_indices: T,
    /// Selected scores before optional top-k renormalization.
    selected_scores: T,
    /// Final normalized or unnormalized selection weights.
    coefficients: T,
}

impl<T> GroupSelection<T> {
    /// Consumes a decision into IDs, selected scores, and effective coefficients.
    pub fn into_parts(self) -> (T, T, T) {
        (self.group_indices, self.selected_scores, self.coefficients)
    }
    /// Creates one selected group batch.
    pub fn new(group_indices: T, selected_scores: T, coefficients: T) -> Self {
        Self {
            group_indices,
            selected_scores,
            coefficients,
        }
    }
    /// Returns selected group indices.
    pub const fn group_indices(&self) -> &T {
        &self.group_indices
    }
    /// Returns selected pre-normalization scores.
    pub const fn selected_scores(&self) -> &T {
        &self.selected_scores
    }
    /// Returns final group coefficients.
    pub const fn coefficients(&self) -> &T {
        &self.coefficients
    }
}

/// Geometry for joint selected-group and always-on-group weighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointGroupSelectionSpec {
    selectable_groups: i32,
    always_on_groups: i32,
    top_k: i32,
    coefficient_scale: f32,
}

impl JointGroupSelectionSpec {
    /// Creates validated joint-selection geometry.
    pub fn new(
        selectable_groups: i32,
        always_on_groups: i32,
        top_k: i32,
        coefficient_scale: f32,
    ) -> Result<Self, Error> {
        if selectable_groups <= 0
            || always_on_groups <= 0
            || selectable_groups.checked_add(always_on_groups).is_none()
            || top_k <= 0
            || top_k > selectable_groups
            || !coefficient_scale.is_finite()
            || coefficient_scale <= 0.0
        {
            return Err(Error::backend(format!(
                "invalid joint group-selection geometry selectable={selectable_groups} always_on={always_on_groups} top_k={top_k} coefficient_scale={coefficient_scale}"
            )));
        }
        Ok(Self {
            selectable_groups,
            always_on_groups,
            top_k,
            coefficient_scale,
        })
    }

    /// Returns the number of selectable groups.
    pub const fn selectable_groups(self) -> i32 {
        self.selectable_groups
    }

    /// Returns the number of always-on groups.
    pub const fn always_on_groups(self) -> i32 {
        self.always_on_groups
    }

    /// Complete projection axis, including selectable and always-on groups.
    pub const fn projected_groups(self) -> i32 {
        self.selectable_groups + self.always_on_groups
    }

    /// Returns the selected group count per row.
    pub const fn top_k(self) -> i32 {
        self.top_k
    }

    /// Returns the fixed coefficient multiplier.
    pub const fn coefficient_scale(self) -> f32 {
        self.coefficient_scale
    }
}

/// Joint sigmoid selection request with selected groups and always-on
/// shared groups normalized in one probability distribution.
#[derive(Debug, Clone, Copy)]
pub struct JointGroupSelectionInput<'a, T> {
    /// Hidden states shaped `[..., hidden]`.
    hidden: &'a T,
    /// Projection shaped `[selectable_groups + always_on_groups, hidden]`.
    weight: &'a T,
    /// Correction bias used only for grouped top-k selection.
    correction_bias: &'a T,
    /// Learned scalar multiplier applied to all final selection weights.
    global_scale: &'a T,
    /// Joint-selection geometry.
    selection: JointGroupSelectionSpec,
}

impl<'a, T: Tensor> JointGroupSelectionInput<'a, T> {
    /// Creates a validated joint group-selection request.
    pub fn new(
        hidden: &'a T,
        weight: &'a T,
        correction_bias: &'a T,
        global_scale: &'a T,
        selection: JointGroupSelectionSpec,
    ) -> Result<Self, Error> {
        let input = Self {
            hidden,
            weight,
            correction_bias,
            global_scale,
            selection,
        };
        input.validate()?;
        Ok(input)
    }
    /// Returns hidden states.
    pub const fn hidden(&self) -> &'a T {
        self.hidden
    }
    /// Returns the selection projection.
    pub const fn weight(&self) -> &'a T {
        self.weight
    }
    /// Returns the selection-only correction bias.
    pub const fn correction_bias(&self) -> &'a T {
        self.correction_bias
    }
    /// Returns the learned global scale.
    pub const fn global_scale(&self) -> &'a T {
        self.global_scale
    }
    /// Returns the number of selectable groups.
    pub const fn selectable_groups(&self) -> i32 {
        self.selection.selectable_groups()
    }
    /// Returns the number of always-on groups.
    pub const fn always_on_groups(&self) -> i32 {
        self.selection.always_on_groups()
    }
    /// Returns the selected group count per row.
    pub const fn top_k(&self) -> i32 {
        self.selection.top_k()
    }
    /// Returns the fixed coefficient multiplier.
    pub const fn coefficient_scale(&self) -> f32 {
        self.selection.coefficient_scale()
    }
}

impl<T: Tensor> JointGroupSelectionInput<'_, T> {
    /// Validates exact projection, bias, and scalar geometry.
    pub fn validate(&self) -> Result<(), Error> {
        let hidden = self.hidden.shape();
        let weight = self.weight.shape();
        let bias = self.correction_bias.shape();
        let scale = self.global_scale.shape();
        let hidden_width = hidden.last().copied().unwrap_or(0);
        if hidden.len() < 2
            || weight != [self.selection.projected_groups(), hidden_width]
            || bias != [self.selectable_groups()]
            || scale != [1]
        {
            return Err(Error::backend(format!(
                "invalid joint group selection tensors hidden={hidden:?} weight={weight:?} bias={bias:?} scale={scale:?} selectable={} always_on={} top_k={}",
                self.selectable_groups(),
                self.always_on_groups(),
                self.top_k(),
            )));
        }
        Ok(())
    }
}

/// Backend-native result of joint grouped and shared group weighting.
#[derive(Debug, Clone)]
pub struct JointGroupSelection<T> {
    /// Selected primary group IDs shaped `[tokens, top_k]`; integer dtype is
    /// backend-defined and accepted by the corresponding group operator.
    primary_indices: T,
    /// Grouped group weights shaped `[tokens, top_k]`.
    primary_coefficients: T,
    /// Always-on shared group weights shaped `[tokens, always_on_groups]`.
    always_on_coefficients: T,
}

impl<T> JointGroupSelection<T> {
    /// Creates one joint selection result.
    pub fn new(primary_indices: T, primary_coefficients: T, always_on_coefficients: T) -> Self {
        Self {
            primary_indices,
            primary_coefficients,
            always_on_coefficients,
        }
    }
    /// Returns selected primary-group indices.
    pub const fn primary_indices(&self) -> &T {
        &self.primary_indices
    }
    /// Returns primary-group coefficients.
    pub const fn primary_coefficients(&self) -> &T {
        &self.primary_coefficients
    }
    /// Returns always-on group coefficients.
    pub const fn always_on_coefficients(&self) -> &T {
        &self.always_on_coefficients
    }
}

/// Activation applied to the gate branch of a gated product.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum GatedProductActivation {
    /// `gate * sigmoid(sigmoid_multiplier * gate)`.
    Silu,
    /// Exact Gaussian error linear unit.
    Gelu,
    /// Approximate Gaussian error linear unit.
    GeluApproximate,
    /// Tanh GELU with explicit binary16 rounding on FP32 input.
    GeluApproximateF16,
}

impl GatedProductActivation {
    /// Operator capabilities required by the activation.
    pub const fn required_operator_capabilities(self) -> NeuralOperatorCapabilities {
        match self {
            Self::GeluApproximate => NeuralOperatorCapabilities::GELU_APPROXIMATE,
            Self::GeluApproximateF16 => NeuralOperatorCapabilities::GELU_APPROXIMATE_F16,
            Self::Silu | Self::Gelu => NeuralOperatorCapabilities::NONE,
        }
    }

    /// Applies the activation without gate-branch modifiers or a value product.
    pub fn apply<B: NeuralBackend>(
        self,
        input: B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match self {
            Self::Silu => B::silu(input, context),
            Self::Gelu => B::Tensor::gelu(&input, context),
            Self::GeluApproximate => B::gelu_approximate(input, context),
            Self::GeluApproximateF16 => B::gelu_approximate_f16(input, context),
        }
    }
}

/// Validated equation policy for a gated product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedProductPolicy {
    activation: GatedProductActivation,
    gate_upper_bound: Option<f32>,
    up_absolute_bound: Option<f32>,
    sigmoid_multiplier: f32,
    up_offset: f32,
    multiply_before_sigmoid: bool,
    softcaps: Option<(f32, f32)>,
    ordered_f32_softcaps: bool,
    gguf_q8_down_input: bool,
}

impl GatedProductPolicy {
    /// Creates a validated gated-product equation.
    pub fn new(
        activation: GatedProductActivation,
        gate_upper_bound: Option<f32>,
        up_absolute_bound: Option<f32>,
        sigmoid_multiplier: f32,
        up_offset: f32,
    ) -> Result<Self, Error> {
        let policy = Self {
            activation,
            gate_upper_bound,
            up_absolute_bound,
            sigmoid_multiplier,
            up_offset,
            multiply_before_sigmoid: false,
            softcaps: None,
            ordered_f32_softcaps: false,
            gguf_q8_down_input: false,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Ordinary unbounded SiLU gating.
    pub const fn ordinary_silu() -> Self {
        Self {
            activation: GatedProductActivation::Silu,
            gate_upper_bound: None,
            up_absolute_bound: None,
            sigmoid_multiplier: 1.0,
            up_offset: 0.0,
            multiply_before_sigmoid: false,
            softcaps: None,
            ordered_f32_softcaps: false,
            gguf_q8_down_input: false,
        }
    }

    /// SwiGLU that rounds the gate-times-up product before applying the sigmoid.
    pub const fn product_first_silu() -> Self {
        Self {
            multiply_before_sigmoid: true,
            ..Self::ordinary_silu()
        }
    }

    /// Whether to multiply the gate and up projections before the sigmoid.
    pub const fn multiply_before_sigmoid(self) -> bool {
        self.multiply_before_sigmoid
    }

    /// Ordinary unbounded exact-GELU gating.
    pub const fn ordinary_gelu() -> Self {
        Self {
            activation: GatedProductActivation::Gelu,
            ..Self::ordinary_silu()
        }
    }

    /// Ordinary unbounded approximate-GELU gating.
    pub const fn ordinary_gelu_approximate() -> Self {
        Self {
            activation: GatedProductActivation::GeluApproximate,
            ..Self::ordinary_silu()
        }
    }

    /// Unbounded approximate GELU gating with binary16 rounding on FP32 input.
    pub const fn gelu_approximate_f16() -> Self {
        Self {
            activation: GatedProductActivation::GeluApproximateF16,
            ..Self::ordinary_silu()
        }
    }

    /// FP32 SwiGLU with tanh caps on the linear factors and a sigmoid of the raw gate.
    /// The result rounds once to the projection dtype.
    pub fn softcapped_silu(gate: f32, up: f32) -> Result<Self, Error> {
        let policy = Self {
            softcaps: Some((gate, up)),
            ..Self::ordinary_silu()
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Softcapped gating with explicitly rounded reciprocal scales and scalar
    /// FP32 sigmoid and tanh.
    pub fn softcapped_silu_ordered_f32(gate: f32, up: f32) -> Result<Self, Error> {
        let mut policy = Self::softcapped_silu(gate, up)?;
        policy.ordered_f32_softcaps = true;
        Ok(policy)
    }

    /// Gate and up tanh caps for the raw-sigmoid SwiGLU equation.
    pub const fn softcaps(self) -> Option<(f32, f32)> {
        self.softcaps
    }

    /// Applies Q8_0 activation rounding before a decoded GGUF down projection.
    pub fn with_gguf_q8_down_input(mut self) -> Result<Self, Error> {
        if self.softcaps.is_none() {
            return Err(Error::backend(
                "GGUF Q8 down input requires softcapped gating",
            ));
        }
        self.gguf_q8_down_input = true;
        Ok(self)
    }

    /// Applies the softcapped equation through ordinary tensor operations.
    pub fn apply_softcapped<B: NeuralBackend>(
        self,
        gate: &B::Tensor,
        up: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let (gate_cap, up_cap) = self
            .softcaps
            .ok_or_else(|| Error::backend("softcaps are absent"))?;
        let dtype = gate
            .element_type()
            .ok_or_else(|| Error::backend("gate dtype is unavailable"))?;
        if up.element_type() != Some(dtype) {
            return Err(Error::backend("gate and up projection dtypes differ"));
        }
        let activated = if self.ordered_f32_softcaps {
            B::Tensor::ordered_f32_softcapped_silu(gate, up, gate_cap, up_cap, context)?
        } else {
            let (gate, up) =
                arithmetic::softcapped_silu_factors::<B>(gate, up, gate_cap, up_cap, context)?;
            gate.multiply(&up, context)?.cast_float(dtype, context)?
        };
        if self.gguf_q8_down_input {
            arithmetic::gguf_q8_dot_input(&activated, context)
        } else {
            Ok(activated)
        }
    }

    /// Creates ordinary SiLU gating with the same positive gate and up bound.
    pub fn bounded_silu(bound: f32) -> Result<Self, Error> {
        Self::new(
            GatedProductActivation::Silu,
            Some(bound),
            Some(bound),
            1.0,
            0.0,
        )
    }

    /// Validates finite scalars and positive bounds/multiplier.
    pub fn validate(self) -> Result<(), Error> {
        if self.softcaps.is_some_and(|(gate, up)| {
            !gate.is_finite() || gate <= 0.0 || !up.is_finite() || up <= 0.0
        }) || self
            .gate_upper_bound
            .is_some_and(|bound| !bound.is_finite() || bound <= 0.0)
            || self
                .up_absolute_bound
                .is_some_and(|bound| !bound.is_finite() || bound <= 0.0)
            || !self.sigmoid_multiplier.is_finite()
            || self.sigmoid_multiplier <= 0.0
            || !self.up_offset.is_finite()
        {
            return Err(Error::backend(format!(
                "invalid gated-product policy: {self:?}"
            )));
        }
        Ok(())
    }

    /// Gate activation.
    pub const fn activation(self) -> GatedProductActivation {
        self.activation
    }

    /// Optional upper bound applied to the gate branch before activation.
    pub const fn gate_upper_bound(self) -> Option<f32> {
        self.gate_upper_bound
    }

    /// Optional symmetric absolute bound applied to the up branch.
    pub const fn up_absolute_bound(self) -> Option<f32> {
        self.up_absolute_bound
    }

    /// Multiplier inside the sigmoid for SiLU gating.
    pub const fn sigmoid_multiplier(self) -> f32 {
        self.sigmoid_multiplier
    }

    /// Offset added to the up branch after optional clipping.
    pub const fn up_offset(self) -> f32 {
        self.up_offset
    }
}

impl Default for GatedProductPolicy {
    fn default() -> Self {
        Self::ordinary_silu()
    }
}

/// Statically dispatched top-k selector.
pub trait GroupSelectionOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Executes a validated pre-dispatch control using this selector's ordinary
    /// scoring, grouping, normalization and scaling policy. Unsupported backends
    /// reject rather than silently dispatching ordinary routes.
    fn select_intervened(
        &mut self,
        _input: &T,
        _control: &routing_intervention::GroupSelectionControl,
        _context: &T::Context,
    ) -> Result<routing_intervention::IntervenedGroupSelection<T>, Error> {
        Err(Error::backend(
            "pre-dispatch routing interventions are unsupported",
        ))
    }

    /// Certifies that ordinary selection is replayable with the input and
    /// all visited parameters bound explicitly. The selector must construct
    /// lazy outputs without performing host reads or mutating execution state.
    fn supports_selection_replay(&self, _input: &T, _context: &T::Context) -> bool {
        false
    }

    /// Selects group IDs and selection weights without host materialization.
    fn select(&mut self, logits: &T, context: &T::Context) -> Result<GroupSelection<T>, Error>;

    /// Selects each matrix row with the same arithmetic as a singleton call.
    /// A batched projection can change a coefficient at a later precision boundary.
    fn select_independent_rows(
        &mut self,
        input: &T,
        context: &T::Context,
    ) -> Result<GroupSelection<T>, Error> {
        let [rows, _] = *input.shape() else {
            return Err(Error::backend("independent routing requires a matrix"));
        };
        if rows == 1 {
            return self.select(input, context);
        }
        if rows <= 0 {
            return Err(Error::backend(
                "independent routing requires at least one row",
            ));
        }
        let mut ids = Vec::with_capacity(rows as usize);
        let mut scores = Vec::with_capacity(rows as usize);
        let mut weights = Vec::with_capacity(rows as usize);
        for row in 0..rows {
            let input = input.index(&[Index::Range(row, row + 1), Index::Full], context)?;
            let (selected, projected, coefficients) = self.select(&input, context)?.into_parts();
            ids.push(selected);
            scores.push(projected);
            weights.push(coefficients);
        }
        Ok(GroupSelection::new(
            T::concatenate(&ids, 0, context)?,
            T::concatenate(&scores, 0, context)?,
            T::concatenate(&weights, 0, context)?,
        ))
    }

    /// Computes scores and weights for caller-selected global group IDs.
    fn select_indices(
        &mut self,
        input: &T,
        group_indices: &T,
        context: &T::Context,
    ) -> Result<GroupSelection<T>, Error>;
}

/// Parameter identities for one gated-product group or one packed group axis.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct GatedProductGroupParameters {
    /// Gating projection weight.
    gate: GroupedProjectionSpec,
    /// Up projection weight.
    up: GroupedProjectionSpec,
    /// Down projection weight.
    down: GroupedProjectionSpec,
}

impl GatedProductGroupParameters {
    /// Creates one independently addressable gated-product parameter group.
    pub fn new(
        gate: GroupedProjectionSpec,
        up: GroupedProjectionSpec,
        down: GroupedProjectionSpec,
    ) -> Self {
        Self { gate, up, down }
    }
    /// Returns the gate projection.
    pub const fn gate(&self) -> &GroupedProjectionSpec {
        &self.gate
    }
    /// Returns the up projection.
    pub const fn up(&self) -> &GroupedProjectionSpec {
        &self.up
    }
    /// Returns the down projection.
    pub const fn down(&self) -> &GroupedProjectionSpec {
        &self.down
    }
}

/// One group projection identity and optional physical encoding.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct GroupedProjectionSpec {
    /// Stable logical parameter identity.
    weight: ParameterSpec,
    /// Optional ordinary per-output projection bias.
    bias: Option<ParameterSpec>,
    /// Complete physical checkpoint encoding and exact companion identities.
    format: LinearFormatSpec,
}

impl GroupedProjectionSpec {
    /// Projects exact primary, bias and companion references without changing storage policy.
    pub fn map_parameters(
        &self,
        mut map: impl FnMut(&ParameterSpec) -> Result<ParameterSpec, Error>,
    ) -> Result<Self, Error> {
        let mut projected = self.clone();
        projected.weight = map(&self.weight)?;
        projected.bias = self.bias.as_ref().map(&mut map).transpose()?;
        projected.format = self.format.map_parameters(&mut map)?;
        projected.validate()?;
        Ok(projected)
    }
    /// Selects storage and its row origins while preserving primary and bias ownership.
    pub fn with_format(mut self, format: LinearFormatSpec) -> Result<Self, Error> {
        self.weight.linear_row_layout = format.row_layout();
        self.weight.nvfp4_outer_factor = format.nvfp4_outer_factor();
        self.format = format;
        self.validate()?;
        Ok(self)
    }

    /// Creates one validated grouped projection description.
    pub fn new(
        mut weight: ParameterSpec,
        bias: Option<ParameterSpec>,
        format: LinearFormatSpec,
    ) -> Result<Self, Error> {
        weight.linear_row_layout = format.row_layout();
        weight.nvfp4_outer_factor = format.nvfp4_outer_factor();
        let spec = Self {
            weight,
            bias,
            format,
        };
        spec.validate()?;
        Ok(spec)
    }
    /// Returns the matrix parameter.
    pub const fn weight(&self) -> &ParameterSpec {
        &self.weight
    }
    /// Returns the optional output bias.
    pub const fn bias(&self) -> Option<&ParameterSpec> {
        self.bias.as_ref()
    }
    /// Returns the physical matrix format.
    pub const fn format(&self) -> &LinearFormatSpec {
        &self.format
    }
    fn validate(&self) -> Result<(), Error> {
        self.format.validate_for_weight(&self.weight)?;
        let parameters = self.parameters();
        for (index, parameter) in parameters.iter().enumerate() {
            if parameters[index + 1..]
                .iter()
                .any(|candidate| candidate.id == parameter.id)
            {
                return Err(Error::backend(format!(
                    "grouped projection reuses parameter identity {:?}",
                    parameter.id
                )));
            }
        }
        Ok(())
    }

    /// Returns weight, optional bias, and physical companions in binding order.
    pub fn parameters(&self) -> Vec<&ParameterSpec> {
        let mut parameters = vec![&self.weight];
        parameters.extend(self.bias.as_ref());
        parameters.extend(self.format.scale());
        parameters.extend(self.format.affine_bias());
        parameters.extend(self.format.global_scale());
        parameters
    }
}

/// Logical parameter layout for a gated-product bank.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // Packed layout stays inline on the construction hot path.
#[non_exhaustive]
pub enum GatedProductGroupLayout {
    /// Component-major fused gate-then-up and down tensors whose leading axis
    /// indexes groups.
    Packed {
        /// Concatenated gate/up projection.
        gate_up: GroupedProjectionSpec,
        /// Down projection.
        down: GroupedProjectionSpec,
    },
    /// Independently materialized group parameter triples in group-ID order.
    Independent(Vec<GatedProductGroupParameters>),
}

/// Weighted group reduction arithmetic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GroupReduction {
    /// Reduce weighted outputs using the backend's stable sum operation.
    #[default]
    Sum,
    /// Add weighted outputs in ascending group-ID order, rounding each addition
    /// to the output dtype. Top-k score order must not determine accumulation.
    SequentialGroupOrder,
}

/// Complete architecture-owned construction specification for grouped gated-product groups.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedGatedProductSpec {
    /// Number of groups.
    group_count: i32,
    /// Input hidden width.
    input_dimensions: i32,
    /// Per-group intermediate width.
    intermediate_dimensions: i32,
    /// Output hidden width.
    output_dimensions: i32,
    /// Exact gate activation, bounds, multiplier, and up offset.
    policy: GatedProductPolicy,
    reduction: GroupReduction,
    /// Stable logical parameter identities and storage organization.
    layout: GatedProductGroupLayout,
}

impl GroupedGatedProductSpec {
    /// Projects every retained projection while preserving bank geometry and equations.
    pub fn map_projections(
        &self,
        mut map: impl FnMut(&GroupedProjectionSpec) -> Result<GroupedProjectionSpec, Error>,
    ) -> Result<Self, Error> {
        let mut projected = self.clone();
        match &mut projected.layout {
            GatedProductGroupLayout::Packed { gate_up, down } => {
                *gate_up = map(gate_up)?;
                *down = map(down)?;
            }
            GatedProductGroupLayout::Independent(groups) => {
                for group in groups {
                    group.gate = map(&group.gate)?;
                    group.up = map(&group.up)?;
                    group.down = map(&group.down)?;
                }
            }
        }
        projected.validate()?;
        Ok(projected)
    }

    /// Creates one validated grouped gated-product mechanism request.
    pub fn new(
        group_count: i32,
        input_dimensions: i32,
        intermediate_dimensions: i32,
        output_dimensions: i32,
        policy: GatedProductPolicy,
        layout: GatedProductGroupLayout,
    ) -> Result<Self, Error> {
        let spec = Self {
            group_count,
            input_dimensions,
            intermediate_dimensions,
            output_dimensions,
            policy,
            reduction: GroupReduction::Sum,
            layout,
        };
        spec.validate()?;
        Ok(spec)
    }
    /// Returns a copy with placement-resolved group geometry.
    pub fn with_group_geometry(
        mut self,
        group_count: i32,
        intermediate_dimensions: i32,
    ) -> Result<Self, Error> {
        self.group_count = group_count;
        self.intermediate_dimensions = intermediate_dimensions;
        self.validate()?;
        Ok(self)
    }
    /// Returns the number of parameter groups.
    pub const fn group_count(&self) -> i32 {
        self.group_count
    }
    /// Returns the input width.
    pub const fn input_dimensions(&self) -> i32 {
        self.input_dimensions
    }
    /// Returns the per-group intermediate width.
    pub const fn intermediate_dimensions(&self) -> i32 {
        self.intermediate_dimensions
    }
    /// Returns the output width.
    pub const fn output_dimensions(&self) -> i32 {
        self.output_dimensions
    }
    /// Returns the gated-product equation policy.
    pub const fn policy(&self) -> GatedProductPolicy {
        self.policy
    }
    /// Selects the weighted-output accumulation equation.
    pub const fn with_reduction(mut self, reduction: GroupReduction) -> Self {
        self.reduction = reduction;
        self
    }
    /// Weighted-output accumulation equation.
    pub const fn reduction(&self) -> GroupReduction {
        self.reduction
    }
    /// Returns the parameter-bank layout.
    pub const fn layout(&self) -> &GatedProductGroupLayout {
        &self.layout
    }
    /// Validates positive geometry and exact independent-group cardinality.
    pub fn validate(&self) -> Result<(), Error> {
        for (name, value) in [
            ("group_count", self.group_count),
            ("input_dimensions", self.input_dimensions),
            ("intermediate_dimensions", self.intermediate_dimensions),
            ("output_dimensions", self.output_dimensions),
        ] {
            if value <= 0 {
                return Err(Error::backend(format!(
                    "gated-product group-bank {name} must be positive, got {value}"
                )));
            }
        }
        self.policy.validate()?;
        if let GatedProductGroupLayout::Independent(groups) = &self.layout {
            let expected = usize::try_from(self.group_count).map_err(Error::backend)?;
            if groups.len() != expected {
                return Err(Error::backend(format!(
                    "independent gated-product bank has {} groups, expected {expected}",
                    groups.len()
                )));
            }
        }
        let projections = match &self.layout {
            GatedProductGroupLayout::Packed { gate_up, down } => {
                gate_up
                    .format()
                    .row_layout()
                    .rows_per_partition(self.intermediate_dimensions as usize * 2)?;
                down.format()
                    .row_layout()
                    .rows_per_partition(self.output_dimensions as usize)?;
                vec![gate_up, down]
            }
            GatedProductGroupLayout::Independent(groups) => groups
                .iter()
                .flat_map(|group| [&group.gate, &group.up, &group.down])
                .collect(),
        };
        let mut identities = std::collections::BTreeSet::new();
        for projection in projections {
            projection.validate()?;
            for parameter in projection.parameters() {
                let identity = &parameter.id;
                if !identities.insert(identity) {
                    return Err(Error::backend(format!(
                        "gated-product group parameter identity {identity} is duplicated"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Rank-local grouped output split around the tensor-parallel reduction.
#[derive(Debug, Clone)]
pub struct TensorParallelGroupedOutput<T> {
    /// Rank-local projection contribution to all-sum.
    reducible: T,
    /// Replicated down bias added once after all-sum, in the calling
    /// operation's combined or uncombined output geometry.
    post_reduce: Option<T>,
}

impl<T> TensorParallelGroupedOutput<T> {
    /// Creates one rank-local grouped projection output.
    pub fn new(reducible: T, post_reduce: Option<T>) -> Self {
        Self {
            reducible,
            post_reduce,
        }
    }
    /// Returns the rank-local reducible tensor.
    pub const fn reducible(&self) -> &T {
        &self.reducible
    }
    /// Returns the optional post-reduction term.
    pub const fn post_reduce(&self) -> Option<&T> {
        self.post_reduce.as_ref()
    }
    /// Consumes the output into its reduction contribution and post-reduction term.
    pub fn into_parts(self) -> (T, Option<T>) {
        (self.reducible, self.post_reduce)
    }
}

/// Statically dispatched grouped gated-product bank.
pub trait GroupedGatedProductOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Returns the architecture-owned construction specification used by this bank.
    ///
    /// Runtime providers use this metadata when they substitute cached or remote
    /// parameters for the resident bank, so every execution path retains the
    /// same geometry, encoding, bias, and activation policy.
    fn spec(&self) -> &GroupedGatedProductSpec;

    /// Executes complete selected experts without weighting or accumulation.
    /// The result has shape `[tokens, selected_slots, output_dimensions]` in
    /// the exact slot order of `selections`. This boundary permits architecture
    /// equations such as nonlinear normalization of each expert output.
    fn forward_uncombined(
        &mut self,
        _input: &T,
        _selections: &GroupSelection<T>,
        _context: &T::Context,
        _observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<T, Error> {
        Err(Error::from(UncombinedGroupedOutputUnavailable))
    }

    /// Applies selection coefficients to per-slot outputs after any
    /// architecture-owned transformations, preserving this bank's declared
    /// reduction order and coefficient-rounding policy.
    fn combine_outputs(
        &self,
        _outputs: &T,
        _selections: &GroupSelection<T>,
        _context: &T::Context,
    ) -> Result<T, Error> {
        Err(Error::backend(
            "separate grouped accumulation is unavailable",
        ))
    }

    /// Executes selected groups and combines their outputs by selection weight.
    fn forward_grouped(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        context: &T::Context,
    ) -> Result<T, Error>;

    /// Runs with a sparse hook at the actual activated units before down projection.
    /// A missing hook takes the ordinary path with no additional tensor work.
    fn forward_grouped_with_unit_observer(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        context: &T::Context,
        observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<T, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        self.forward_grouped(input, selections, context)
    }
}

/// A selected neural mechanism cannot retain individual expert outputs.
#[derive(Debug, thiserror::Error)]
#[error("uncombined grouped expert outputs are unavailable")]
pub struct UncombinedGroupedOutputUnavailable;

/// Additive mechanism for tensor-parallel grouped gated-product partials.
pub trait TensorParallelGroupedGatedProductOperator<T: Tensor>:
    GroupedGatedProductOperator<T>
{
    /// Returns unweighted per-slot rank-local outputs and replicated down bias.
    /// Both tensors have shape `[tokens, selected_slots, output_dimensions]`.
    /// All-sum the partials and add bias once before any nonlinear expert
    /// transformation, routing multiplication or accumulation.
    fn forward_uncombined_tensor_parallel(
        &mut self,
        _input: &T,
        _selections: &GroupSelection<T>,
        _partitions: usize,
        _context: &T::Context,
        _observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<TensorParallelGroupedOutput<T>, Error> {
        Err(Error::from(UncombinedGroupedOutputUnavailable))
    }

    /// Executes a rank-local partial and separates replicated down bias for one
    /// literal post-reduction addition.
    fn forward_grouped_tensor_parallel(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        partitions: usize,
        context: &T::Context,
    ) -> Result<TensorParallelGroupedOutput<T>, Error>;

    /// Exposes the rank-local units while retaining the ordinary reduction and
    /// post-reduction bias equation. Coordinates remain local to this bank.
    fn forward_grouped_tensor_parallel_with_unit_observer(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        partitions: usize,
        context: &T::Context,
        observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<TensorParallelGroupedOutput<T>, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        self.forward_grouped_tensor_parallel(input, selections, partitions, context)
    }
}

/// Complete construction specification for packed grouped ReLU-squared groups.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct GroupedRelu2Spec {
    /// Number of groups.
    group_count: i32,
    /// Input and output hidden width.
    hidden_dimensions: i32,
    /// Per-group intermediate width.
    intermediate_dimensions: i32,
    /// Packed up-projection identity and physical format.
    up: GroupedProjectionSpec,
    /// Packed down-projection identity and physical format.
    down: GroupedProjectionSpec,
}

impl GroupedRelu2Spec {
    /// Projects retained up/down slots while preserving bank geometry and equations.
    pub fn map_projections(
        &self,
        mut map: impl FnMut(&GroupedProjectionSpec) -> Result<GroupedProjectionSpec, Error>,
    ) -> Result<Self, Error> {
        let mut projected = self.clone();
        projected.up = map(&self.up)?;
        projected.down = map(&self.down)?;
        projected.validate()?;
        Ok(projected)
    }

    /// Creates one validated grouped ReLU-squared mechanism request.
    pub fn new(
        group_count: i32,
        hidden_dimensions: i32,
        intermediate_dimensions: i32,
        up: GroupedProjectionSpec,
        down: GroupedProjectionSpec,
    ) -> Result<Self, Error> {
        let spec = Self {
            group_count,
            hidden_dimensions,
            intermediate_dimensions,
            up,
            down,
        };
        spec.validate()?;
        Ok(spec)
    }
    /// Returns a copy with placement-resolved group geometry.
    pub fn with_group_geometry(
        mut self,
        group_count: i32,
        intermediate_dimensions: i32,
    ) -> Result<Self, Error> {
        self.group_count = group_count;
        self.intermediate_dimensions = intermediate_dimensions;
        self.validate()?;
        Ok(self)
    }
    /// Returns the number of parameter groups.
    pub const fn group_count(&self) -> i32 {
        self.group_count
    }
    /// Returns the input and output width.
    pub const fn hidden_dimensions(&self) -> i32 {
        self.hidden_dimensions
    }
    /// Returns the per-group intermediate width.
    pub const fn intermediate_dimensions(&self) -> i32 {
        self.intermediate_dimensions
    }
    /// Returns the up projection.
    pub const fn up(&self) -> &GroupedProjectionSpec {
        &self.up
    }
    /// Returns the down projection.
    pub const fn down(&self) -> &GroupedProjectionSpec {
        &self.down
    }
    /// Validates positive geometry.
    pub fn validate(&self) -> Result<(), Error> {
        if self.group_count <= 0 || self.hidden_dimensions <= 0 || self.intermediate_dimensions <= 0
        {
            return Err(Error::backend("invalid ReLU2 group-bank geometry"));
        }
        self.up.validate()?;
        self.down.validate()?;
        let mut identities = std::collections::BTreeSet::new();
        for projection in [&self.up, &self.down] {
            for parameter in projection.parameters() {
                if !identities.insert(&parameter.id) {
                    return Err(Error::backend(format!(
                        "ReLU2 group parameter identity {} is duplicated",
                        parameter.id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Statically dispatched grouped ReLU-squared bank.
pub trait GroupedRelu2Operator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Returns the exact grouped specification used to construct this bank.
    fn spec(&self) -> &GroupedRelu2Spec;

    /// Executes selected groups and combines their outputs by selection weight.
    fn forward_grouped(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        context: &T::Context,
    ) -> Result<T, Error>;

    /// Runs with a sparse hook at the actual activated units before down projection.
    /// A missing hook takes the ordinary path with no additional tensor work.
    fn forward_grouped_with_unit_observer(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        context: &T::Context,
        observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<T, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        self.forward_grouped(input, selections, context)
    }
}

/// Additive mechanism for tensor-parallel grouped ReLU-squared partials.
pub trait TensorParallelGroupedRelu2Operator<T: Tensor>: GroupedRelu2Operator<T> {
    /// Executes a rank-local partial and separates replicated down bias for one
    /// literal post-reduction addition.
    fn forward_grouped_tensor_parallel(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        partitions: usize,
        context: &T::Context,
    ) -> Result<TensorParallelGroupedOutput<T>, Error>;

    /// Exposes the rank-local units while retaining the ordinary reduction and
    /// post-reduction bias equation. Coordinates remain local to this bank.
    fn forward_grouped_tensor_parallel_with_unit_observer(
        &mut self,
        input: &T,
        selections: &GroupSelection<T>,
        partitions: usize,
        context: &T::Context,
        observer: Option<&mut dyn GroupedUnitObserver<T>>,
    ) -> Result<TensorParallelGroupedOutput<T>, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        self.forward_grouped_tensor_parallel(input, selections, partitions, context)
    }
}

/// Neural backend extension for grouped computation.
pub trait GroupedNeuralBackend: NeuralBackend {
    /// Activated selected projections with an explicitly owned output partition.
    type LinearGroups: GroupedLinearOperator<Self::Tensor>;

    /// Builds a selected projection bank, retaining its complete input width.
    fn grouped_linear_bank(
        spec: GroupedLinearSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::LinearGroups, Error>;

    /// Concrete top-k selector.
    type Selector: GroupSelectionOperator<Self::Tensor>;
    /// Concrete packed or independently materialized gated-product bank.
    type GatedProductGroups: GroupedGatedProductOperator<Self::Tensor>;
    /// Concrete packed or independently materialized ReLU-squared bank.
    type Relu2Groups: GroupedRelu2Operator<Self::Tensor>;

    /// Applies one packed block-diagonal projection independently across an
    /// explicit group axis.
    fn grouped_linear(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        groups: i32,
        output_per_group: i32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;

    /// Applies the grouped projection while exposing its actual multiplication
    /// input. Mechanisms that change input precision must override this identity
    /// path, just as for `LinearOperator::forward_with_input_observer`.
    /// The observer retains the input's `[batch, groups, tokens, input]` geometry.
    fn grouped_linear_with_input_observer(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        groups: i32,
        output_per_group: i32,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<Self::Tensor, Error> {
        if groups <= 0
            || output_per_group <= 0
            || input.shape().len() != 4
            || input.dim(1) != groups
            || groups.checked_mul(output_per_group).is_none()
        {
            return Err(Error::backend(
                "invalid observed grouped projection geometry",
            ));
        }
        if let Some(observer) = observer {
            observer.observe(input)?;
        }
        Self::grouped_linear(linear, input, groups, output_per_group, context)
    }

    /// Builds a selector with architecture-selected top-k semantics.
    fn top_k_group_selector(
        spec: TopKGroupSelectorSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Selector, Error>;

    /// Builds a grouped gated-product bank.
    fn grouped_gated_product(
        spec: GroupedGatedProductSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::GatedProductGroups, Error>;

    /// Builds a grouped ReLU-squared bank.
    fn grouped_relu2(
        spec: GroupedRelu2Spec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Relu2Groups, Error>;

    /// Selects primary groups and jointly normalizes always-on group coefficients.
    fn joint_group_selection(
        input: JointGroupSelectionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<JointGroupSelection<Self::Tensor>, Error>;
}

/// Grouped backend whose selected realization provides every required
/// tensor-parallel grouped partial operation.
pub trait TensorParallelGroupedNeuralBackend: GroupedNeuralBackend {
    /// Executes per-slot unweighted rank-local outputs. Reconstruction precedes
    /// any architecture-owned nonlinear transformation and accumulation.
    fn gated_product_groups_uncombined_tensor_parallel(
        _groups: &mut Self::GatedProductGroups,
        _input: &Self::Tensor,
        _selections: &GroupSelection<Self::Tensor>,
        _partitions: usize,
        _context: &<Self::Tensor as Tensor>::Context,
        _observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        Err(Error::from(UncombinedGroupedOutputUnavailable))
    }

    /// Executes one rank-local gated-product grouped partial.
    fn gated_product_groups_tensor_parallel(
        groups: &mut Self::GatedProductGroups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error>;

    /// Executes one rank-local ReLU-squared grouped partial.
    fn relu2_groups_tensor_parallel(
        groups: &mut Self::Relu2Groups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error>;
    /// Executes rank-local grouped units with an optional sparse observer.
    fn gated_product_groups_tensor_parallel_with_unit_observer(
        groups: &mut Self::GatedProductGroups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        Self::gated_product_groups_tensor_parallel(groups, input, selections, partitions, context)
    }

    /// Executes rank-local grouped units with an optional sparse observer.
    fn relu2_groups_tensor_parallel_with_unit_observer(
        groups: &mut Self::Relu2Groups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        if observer.is_some() {
            return Err(Error::from(GroupedUnitError::Unavailable));
        }
        Self::relu2_groups_tensor_parallel(groups, input, selections, partitions, context)
    }
}

impl<B> TensorParallelGroupedNeuralBackend for B
where
    B: GroupedNeuralBackend,
    B::GatedProductGroups: TensorParallelGroupedGatedProductOperator<B::Tensor>,
    B::Relu2Groups: TensorParallelGroupedRelu2Operator<B::Tensor>,
{
    fn gated_product_groups_uncombined_tensor_parallel(
        groups: &mut Self::GatedProductGroups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        groups.forward_uncombined_tensor_parallel(input, selections, partitions, context, observer)
    }

    fn gated_product_groups_tensor_parallel(
        groups: &mut Self::GatedProductGroups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        groups.forward_grouped_tensor_parallel(input, selections, partitions, context)
    }

    fn relu2_groups_tensor_parallel(
        groups: &mut Self::Relu2Groups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        groups.forward_grouped_tensor_parallel(input, selections, partitions, context)
    }
    /// Executes rank-local grouped units with an optional sparse observer.
    fn gated_product_groups_tensor_parallel_with_unit_observer(
        groups: &mut Self::GatedProductGroups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        groups.forward_grouped_tensor_parallel_with_unit_observer(
            input, selections, partitions, context, observer,
        )
    }

    /// Executes rank-local grouped units with an optional sparse observer.
    fn relu2_groups_tensor_parallel_with_unit_observer(
        groups: &mut Self::Relu2Groups,
        input: &Self::Tensor,
        selections: &GroupSelection<Self::Tensor>,
        partitions: usize,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn GroupedUnitObserver<Self::Tensor>>,
    ) -> Result<TensorParallelGroupedOutput<Self::Tensor>, Error> {
        groups.forward_grouped_tensor_parallel_with_unit_observer(
            input, selections, partitions, context, observer,
        )
    }
}

/// Complete construction specification for one multi-stream residual mix.
#[derive(Debug, Clone)]
pub struct HyperConnectionSpec {
    /// Number of parallel residual streams.
    pub streams: i32,
    /// Hidden width of each stream.
    pub hidden_size: i32,
    /// Sinkhorn row/column normalization passes.
    pub sinkhorn_iterations: usize,
    /// Positive numerical epsilon used by Sinkhorn normalization.
    pub epsilon: f32,
    /// Projection producing pre, post, and stream-mixing logits.
    pub function: ParameterSpec,
    /// Additive base for the mixing logits.
    pub base: ParameterSpec,
    /// Learned scales for pre, post, and matrix logits.
    pub scale: ParameterSpec,
}

impl HyperConnectionSpec {
    /// Validates geometry, numerical policy, and the complete parameter scope.
    pub fn validate(&self) -> Result<(), Error> {
        self.logical_parameters().map(|_| ())
    }

    pub(crate) fn validate_geometry(&self) -> Result<(), Error> {
        if self.streams <= 0 || self.hidden_size <= 0 {
            return Err(Error::backend(
                "hyper-connection streams and hidden size must be positive",
            ));
        }
        if self.sinkhorn_iterations == 0 {
            return Err(Error::backend(
                "hyper-connection Sinkhorn iteration count must be positive",
            ));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::backend(
                "hyper-connection epsilon must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Complete construction specification for the final stream collapse.
#[derive(Debug, Clone)]
pub struct HyperHeadSpec {
    /// Number of parallel residual streams.
    pub streams: i32,
    /// Hidden width of each stream.
    pub hidden_size: i32,
    /// RMS preparation epsilon.
    pub norm_epsilon: f32,
    /// Positive offset added to collapse coefficients.
    pub epsilon: f32,
    /// Projection producing per-stream collapse logits.
    pub function: ParameterSpec,
    /// Additive base for collapse logits.
    pub base: ParameterSpec,
    /// Learned collapse-logit scale.
    pub scale: ParameterSpec,
}

impl HyperHeadSpec {
    /// Validates geometry, numerical policy, and the complete parameter scope.
    pub fn validate(&self) -> Result<(), Error> {
        self.logical_parameters().map(|_| ())
    }

    pub(crate) fn validate_geometry(&self) -> Result<(), Error> {
        if self.streams <= 0 || self.hidden_size <= 0 {
            return Err(Error::backend(
                "hyper-head streams and hidden size must be positive",
            ));
        }
        if !self.norm_epsilon.is_finite()
            || self.norm_epsilon <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err(Error::backend(
                "hyper-head epsilons must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Coefficients and collapsed value produced before one residual sublayer.
#[derive(Debug, Clone)]
pub struct HyperConnectionState<T> {
    /// Residual streams reduced to one sublayer input.
    pub collapsed: T,
    /// Coefficients used for the pre-sublayer reduction.
    pub pre: T,
    /// Coefficients used to inject the sublayer result into each stream.
    pub post: T,
    /// Doubly-stochastic stream-mixing matrix.
    pub combination: T,
}

/// Backend-native operator for one hyper-connected residual cycle.
pub trait HyperConnectionOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Performs FP32 RMS preparation, predicts mixing coefficients, applies
    /// Sinkhorn normalization, and collapses streams for a sublayer.
    fn collapse(
        &mut self,
        residual: &T,
        norm_epsilon: f32,
        context: &T::Context,
    ) -> Result<HyperConnectionState<T>, Error>;

    /// Injects a sublayer result and mixes the previous residual streams.
    fn expand(
        &mut self,
        sublayer: &T,
        residual: &T,
        state: &HyperConnectionState<T>,
        context: &T::Context,
    ) -> Result<T, Error>;
}

/// Backend-native operator for the final learned stream collapse.
pub trait HyperHeadOperator<T: Tensor>: Clone + Debug + Parameterized<T> {
    /// Collapses `[batch, tokens, streams, hidden]` into one hidden state.
    fn forward(&mut self, residual: &T, context: &T::Context) -> Result<T, Error>;

    /// Reports the actual `[batch, tokens, streams]` coefficients consumed by
    /// the final stream sum. An absent observer must preserve ordinary work.
    fn forward_with_coefficients_observer(
        &mut self,
        residual: &T,
        context: &T::Context,
        observer: Option<&mut dyn TensorValueObserver<T>>,
    ) -> Result<T, Error>;
}

/// Neural backend extension for hyper-connected residual architectures.
pub trait HyperNeuralBackend: NeuralBackend {
    /// Concrete multi-stream residual operator.
    type HyperConnection: HyperConnectionOperator<Self::Tensor>;
    /// Concrete final stream-collapse operator.
    type HyperHead: HyperHeadOperator<Self::Tensor>;

    /// Builds one unloaded hyper-connection operator.
    fn hyper_connection(
        spec: HyperConnectionSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::HyperConnection, Error>;

    /// Builds one unloaded final hyper-head operator.
    fn hyper_head(
        spec: HyperHeadSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::HyperHead, Error>;
}

/// Neutral, statically dispatched multi-stream residual layer.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct HyperConnection<B: HyperNeuralBackend> {
    operator: B::HyperConnection,
}

impl<B: HyperNeuralBackend> HyperConnection<B> {
    /// Builds the backend operator from architecture-owned parameter slots.
    pub fn new(
        spec: HyperConnectionSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        Ok(Self {
            operator: B::hyper_connection(spec, context)?,
        })
    }

    /// Collapses residual streams for one sublayer.
    pub fn collapse(
        &mut self,
        residual: &B::Tensor,
        norm_epsilon: f32,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<HyperConnectionState<B::Tensor>, Error> {
        self.operator.collapse(residual, norm_epsilon, context)
    }

    /// Expands a sublayer result back into residual streams.
    pub fn expand(
        &mut self,
        sublayer: &B::Tensor,
        residual: &B::Tensor,
        state: &HyperConnectionState<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.operator.expand(sublayer, residual, state, context)
    }
}

/// Neutral, statically dispatched final stream-collapse layer.
#[derive(Debug, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct HyperHead<B: HyperNeuralBackend> {
    operator: B::HyperHead,
}

impl<B: HyperNeuralBackend> Clone for HyperHead<B> {
    fn clone(&self) -> Self {
        Self {
            operator: self.operator.clone(),
        }
    }
}

impl<B: HyperNeuralBackend> HyperHead<B> {
    /// Builds the backend operator from architecture-owned parameter slots.
    pub fn new(
        spec: HyperHeadSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        Ok(Self {
            operator: B::hyper_head(spec, context)?,
        })
    }

    /// Collapses all residual streams to one hidden state.
    pub fn forward(
        &mut self,
        residual: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.operator.forward(residual, context)
    }

    /// Observes the actual coefficients used by the same stream collapse.
    pub fn forward_with_coefficients_observer(
        &mut self,
        residual: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        observer: Option<&mut dyn TensorValueObserver<B::Tensor>>,
    ) -> Result<B::Tensor, Error> {
        self.operator
            .forward_with_coefficients_observer(residual, context, observer)
    }
}

/// Rounding boundaries in scaled-dot-product attention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AttentionArithmetic {
    /// A fused kernel may retain score/probability intermediates in FP32.
    #[default]
    Fused,
    /// Compute QK products in FP32, apply scale to those products, then compute
    /// probabilities and value products in FP32. Round only the complete
    /// attention result to the promoted query/key/value dtype.
    Float32,
    /// Round QK products and scaled/masked scores to the query dtype. Compute
    /// softmax in FP32, then round probabilities before the value product.
    InputScores,
}

/// One backend-native scaled-dot-product attention request.
///
/// Projected queries, keys, and values remain owned backend tensors so cached,
/// uncached, paged, and sliding implementations can consume the same request
/// without cloning or host materialization. Masks and learned per-query-head
/// sink logits are borrowed architecture state.
#[derive(Debug)]
pub struct AttentionRequest<'a, T> {
    /// Arithmetic and rounding policy, independent of cache representation.
    pub arithmetic: AttentionArithmetic,
    /// Queries shaped `[batch, query_heads, query_tokens, head_dimensions]`.
    pub queries: T,
    /// Keys shaped `[batch, key_value_heads, key_tokens, head_dimensions]`.
    pub keys: T,
    /// Values shaped `[batch, key_value_heads, key_tokens, value_dimensions]`.
    pub values: T,
    /// Positive finite score scale.
    pub scale: f32,
    /// Optional positive tanh cap applied to scaled scores before masking.
    pub softcap: Option<f32>,
    /// Optional additive or boolean attention mask.
    pub mask: Option<&'a T>,
    /// Optional learned sink logit for every query head.
    pub sinks: Option<&'a T>,
}

impl<T: Tensor> AttentionRequest<'_, T> {
    /// Validates common grouped-query and sink geometry without inspecting values.
    pub fn validate(&self) -> Result<(), Error> {
        let queries = self.queries.shape();
        let keys = self.keys.shape();
        let values = self.values.shape();
        if queries.len() != 4
            || keys.len() != 4
            || values.len() != 4
            || queries[0] != keys[0]
            || keys[..3] != values[..3]
            || queries[3] != keys[3]
            || queries[1] <= 0
            || keys[1] <= 0
            || queries[1] % keys[1] != 0
            || queries[2] <= 0
            || keys[2] <= 0
            || values[3] <= 0
            || !self.scale.is_finite()
            || self.scale <= 0.0
            || self
                .softcap
                .is_some_and(|cap| !cap.is_finite() || cap <= 0.0)
        {
            return Err(Error::backend(format!(
                "invalid attention request geometry queries={queries:?} keys={keys:?} values={values:?} scale={}",
                self.scale
            )));
        }
        if let Some(sinks) = self.sinks {
            if sinks.shape() != [queries[1]] {
                return Err(Error::backend(format!(
                    "attention sinks require shape [{}], got {:?}",
                    queries[1],
                    sinks.shape()
                )));
            }
        }
        Ok(())
    }
}

/// Backend-native key/value cache operations required by attention.
pub trait AttentionCache<T: Tensor> {
    /// Installed retained history length, when the storage owner can observe it.
    /// An absolute offset is not a retained length for sliding/paged caches.
    fn memory_retained_positions(&self) -> Option<u64> {
        None
    }

    /// Describes an append against this cache's actual storage policy without
    /// changing its frontier or forcing lazy evaluation.
    fn update_memory_contract(
        &self,
        invocation: &mechanism_memory::MechanismInvocation,
    ) -> Result<mechanism_memory::MechanismMemoryContract, Error> {
        mechanism_memory::MechanismMemoryContract::unknown(invocation)
    }

    /// Whether attention must scan cache-owned history instead of the returned tensors.
    fn uses_blockwise_attention(&self) -> bool {
        false
    }
    /// Current absolute sequence offset.
    fn offset(&self) -> i32;
    /// Maximum retained history for a sliding cache.
    fn max_size(&self) -> Option<i32>;
    /// Appends projected keys and values and returns the tensors used by attention.
    fn update_for_attention(
        &mut self,
        keys: T,
        values: T,
        context: &T::Context,
    ) -> Result<(T, T), Error>;
    /// Runs cache-aware attention, including paged or quantized kernels where applicable.
    fn attention(
        &mut self,
        request: AttentionRequest<'_, T>,
        context: &T::Context,
    ) -> Result<T, Error>;
    /// Runs selected-position attention against the retained history. Resident
    /// caches use the request's source tensors; paged caches must read only
    /// blocks containing selected positions and retain leases through completion.
    fn indexed_attention<B: NeuralBackend<Tensor = T>>(
        &mut self,
        request: IndexedAttentionInput<'_, T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        if self.uses_blockwise_attention() {
            return Err(Error::backend(
                "cache lacks selected-position history access",
            ));
        }
        B::indexed_attention(request, context)
    }
    /// Applies learned relative profiles to the complete visible cache history.
    /// Resident caches use the supplied tensors; blockwise caches must override
    /// this method and scan their retained history, not only the latest append.
    fn relative_attention<B: NeuralBackend<Tensor = T>>(
        &mut self,
        request: RelativeAttentionInput<'_, T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        if self.uses_blockwise_attention() {
            return Err(Error::backend("cache lacks blockwise relative attention"));
        }
        B::relative_attention(request, context)
    }
}

/// Attention cache with a fixed set of bounded causal-convolution histories.
///
/// Slot identity is architecture policy; storage, persistence, and device
/// realization remain runtime/backend concerns.
pub trait AuxiliaryConvolutionState<T: Tensor>: AttentionCache<T> {
    /// Borrows one bounded convolution-history slot.
    fn convolution_state(&mut self, slot: u32) -> Result<&mut Option<T>, Error>;
}

/// Semantic latent and rotary components retained by compressed attention.
#[derive(Debug, Clone)]
pub struct CompressedAttentionState<T> {
    /// Head-independent latent key/value representation.
    pub latent: T,
    /// Rotary-key representation aligned to the same token range.
    pub rotary: T,
}

/// Result of appending compressed state.
#[derive(Debug, Clone)]
pub enum CompressedAttentionView<T> {
    /// Complete resident state used directly by prefill or decode attention.
    Resident(CompressedAttentionState<T>),
    /// Paged state; the appended components are retained for diagnostics while
    /// attention scans semantic blocks through the cache operator.
    Paged {
        /// Components appended by this update.
        appended: CompressedAttentionState<T>,
    },
}

impl<T> CompressedAttentionView<T> {
    /// Returns the resident state when paging is not active.
    pub const fn resident(&self) -> Option<&CompressedAttentionState<T>> {
        match self {
            Self::Resident(state) => Some(state),
            Self::Paged { .. } => None,
        }
    }

    /// Returns components suitable for non-materializing observation.
    pub const fn observable(&self) -> &CompressedAttentionState<T> {
        match self {
            Self::Resident(state) | Self::Paged { appended: state } => state,
        }
    }

    /// Returns whether block-addressable paging is active.
    pub const fn is_paged(&self) -> bool {
        matches!(self, Self::Paged { .. })
    }
}

/// One absolute token range supplied to blockwise compressed attention.
#[derive(Debug, Clone)]
pub struct CompressedAttentionBlock<T> {
    /// Inclusive absolute token start.
    pub start: i64,
    /// Exclusive absolute token end.
    pub end: i64,
    /// Latent and rotary components for this range.
    pub state: CompressedAttentionState<T>,
}

/// Aggregate observations from one paged blockwise attention scan.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct CompressedAttentionScan {
    /// Number of scanned sealed and tail blocks.
    pub blocks: u64,
    /// Number of persistent compressed bytes scanned.
    pub bytes: u64,
    /// Maximum caller-reported transient reconstruction bytes.
    pub reconstruction_scratch_bytes: u64,
}

/// Fixed request metadata for an online blockwise attention recurrence.
#[derive(Debug, Clone, Copy)]
pub struct BlockwiseAttentionSpec<'a, T> {
    /// Queries shaped `[batch, heads, query_tokens, dimensions]`.
    pub queries: &'a T,
    /// Query/key score multiplier.
    pub scale: f32,
    /// Optional complete-context mask sliced by the backend for each block.
    pub mask: Option<&'a T>,
    /// Absolute position of the first query.
    pub query_start: i64,
    /// Absolute exclusive end of the complete visible context.
    pub context_end: i64,
    /// Optional causal sliding-window width.
    pub sliding_window: Option<i32>,
    /// Number of prefix tokens visible outside a sliding window.
    pub prefix_tokens: i64,
    /// Optional learned per-head sink logits.
    pub sinks: Option<&'a T>,
}

/// Typed backend fusion for exact online softmax across ordered attention
/// blocks. Persistent caches remain compressed; only one reconstructed block
/// is live at a time.
pub trait BlockwiseAttentionBackend: NeuralBackend {
    /// Backend-native running maximum, normalization, and value accumulator.
    type BlockwiseAccumulator;

    /// Starts an empty online attention recurrence.
    fn begin_blockwise_attention(
        spec: BlockwiseAttentionSpec<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::BlockwiseAccumulator, Error>;

    /// Incorporates one absolute key/value block and reports transient bytes.
    fn accumulate_blockwise_attention(
        accumulator: &mut Self::BlockwiseAccumulator,
        start: i64,
        end: i64,
        keys: Self::Tensor,
        values: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<u64, Error>;

    /// Finishes the online recurrence.
    fn finish_blockwise_attention(
        accumulator: Self::BlockwiseAccumulator,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;
}

/// Ordered compressed history consumed by the architecture's reconstruction operator.
pub trait CompressedAttentionHistory<T: Tensor> {
    /// Visits the retained blocks without host tensor materialization.
    /// The consumer reports its transient reconstruction scratch usage.
    fn scan_blocks<F>(
        &self,
        query_tokens: i32,
        context: &T::Context,
        visitor: F,
    ) -> Result<CompressedAttentionScan, Error>
    where
        F: FnMut(CompressedAttentionBlock<T>) -> Result<u64, Error>;
}

/// Compressed-attention state over semantic components.
///
/// Checkpoints preserve the logical cache and its residency identity.
/// `finalize` seals mutable state before runtime prompt-cache persistence.
pub trait CompressedAttentionCache<T: Tensor>: Debug {
    /// Backend snapshot preserving paging and residency identity.
    type Checkpoint: Clone + Debug;

    /// Portable scan owner borrowed before invoking the reconstruction operator.
    type History: CompressedAttentionHistory<T> + ?Sized;

    /// Borrows the installed compressed-history owner.
    fn history(&self) -> Option<&Self::History>;

    /// Current absolute token frontier.
    fn offset(&self) -> i32;
    /// Whether state is block-addressable rather than fully resident.
    fn is_paged(&self) -> bool;
    /// Appends aligned latent and rotary components.
    fn append(
        &mut self,
        state: CompressedAttentionState<T>,
        context: &T::Context,
    ) -> Result<CompressedAttentionView<T>, Error>;
    /// Visits all paged blocks in absolute order without host tensor
    /// materialization. The callback reports its transient scratch usage.
    fn visit_blocks<F>(
        &mut self,
        query_tokens: i32,
        context: &T::Context,
        visitor: F,
    ) -> Result<CompressedAttentionScan, Error>
    where
        F: FnMut(CompressedAttentionBlock<T>) -> Result<u64, Error>,
    {
        self.history()
            .ok_or_else(|| Error::backend("layer has no compressed-latent attention history"))?
            .scan_blocks(query_tokens, context, visitor)
    }
    /// Captures a cheap speculative checkpoint.
    fn checkpoint(&self) -> Self::Checkpoint;
    /// Restores a previous checkpoint, removing any later paged state.
    fn restore(&mut self, checkpoint: &Self::Checkpoint, context: &T::Context)
        -> Result<(), Error>;
    /// Seals mutable tails before prompt-cache snapshot persistence.
    fn finalize(&mut self) -> Result<(), Error>;
    /// Clears all resident or paged state.
    fn clear(&mut self) -> Result<(), Error>;
}

/// Complete source windows emitted by an append-only gated-pooling stream.
#[derive(Debug, Clone)]
pub struct PoolingWindows<T> {
    /// Source values shaped `[batch, complete_source_tokens, width]`.
    pub values: T,
    /// Gate logits aligned to `values`.
    pub gates: T,
    /// Absolute source-token position of the first returned value.
    pub base_position: i32,
}

/// Previous overlap carried between adjacent gated-pooling windows.
#[derive(Debug, Clone)]
pub struct PoolingOverlap<T> {
    /// Previous-window source values, when a complete predecessor exists.
    pub values: Option<T>,
    /// Previous-window gate logits aligned to `values`.
    pub gates: Option<T>,
}

/// Backend-owned local-key and compressed-pooling state used by architectures
/// that mix bounded local attention with append-only pooled history.
///
/// Stream ordinals are architecture-owned. Implementations preserve pending,
/// pooled, and overlap components through checkpoint, rollback, prompt-cache,
/// resident, and paged realizations without exposing storage classes here.
pub trait PoolingAttentionCache<T: Tensor>: Debug {
    /// Backend snapshot preserving all local and pooling state.
    type Checkpoint: Clone + Debug;

    /// Current absolute source-token frontier.
    fn offset(&self) -> i32;
    /// Returns the configured source-token ratio for one pooling stream.
    fn pooling_ratio(&self, stream: u32) -> Option<i32>;
    /// Appends local keys and returns the bounded history used by attention,
    /// shaped `[batch, local_tokens, dimensions]`.
    fn append_local(&mut self, keys: T, context: &T::Context) -> Result<T, Error>;
    /// Builds causal eligibility for the currently retained local history.
    fn local_mask(&self, query_tokens: i32, offset: i32, context: &T::Context) -> Result<T, Error>;
    /// Accumulates source values and gates, retaining any incomplete suffix.
    fn accumulate_pooling_windows(
        &mut self,
        stream: u32,
        values: T,
        gates: T,
        absolute_offset: i32,
        context: &T::Context,
    ) -> Result<PoolingWindows<T>, Error>;
    /// Replaces overlap carried by one stream and returns its previous pair.
    fn replace_pooling_overlap(
        &mut self,
        stream: u32,
        values: T,
        gates: T,
    ) -> Result<PoolingOverlap<T>, Error>;
    /// Appends newly pooled values and returns the complete pooled history.
    fn append_pooled(&mut self, stream: u32, values: T, context: &T::Context) -> Result<T, Error>;
    /// Builds causal eligibility for one stream's complete pooled history.
    fn pooling_mask(
        &self,
        stream: u32,
        query_tokens: i32,
        offset: i32,
        context: &T::Context,
    ) -> Result<Option<T>, Error>;
    /// Captures a cheap speculative checkpoint, retaining every history member
    /// needed by a later rollback. Retention admission may fail before work.
    fn checkpoint(&self) -> Result<Self::Checkpoint, Error>;
    /// Restores a previous checkpoint.
    fn restore(&mut self, checkpoint: &Self::Checkpoint, context: &T::Context)
        -> Result<(), Error>;
    /// Seals mutable local and pooled tails before persistence.
    fn finalize(&mut self) -> Result<(), Error>;
    /// Clears all local and pooling state.
    fn clear(&mut self) -> Result<(), Error>;
}

/// Explicit optional operations a backend promises to execute.
///
/// These capabilities cover explicitly admitted methods on [`NeuralBackend`]
/// and every optional [`Tensor`] method whose default implementation fails
/// closed. Architectures validate their required set while constructing
/// modules, before parameters are loaded or a forward pass can begin.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct NeuralOperatorCapabilities(u64);

impl NeuralOperatorCapabilities {
    /// No optional forward operators.
    pub const NONE: Self = Self(0);
    /// Tanh-approximated GELU.
    pub const GELU_APPROXIMATE: Self = Self(1 << 0);
    /// Logistic sigmoid.
    pub const SIGMOID: Self = Self(1 << 1);
    /// Softplus.
    pub const SOFTPLUS: Self = Self(1 << 2);
    /// Natural exponential.
    pub const EXP: Self = Self(1 << 3);
    /// Gated grouped RMS normalization.
    pub const GATED_GROUP_RMS_NORM: Self = Self(1 << 4);
    /// L2 normalization.
    pub const L2_NORMALIZE: Self = Self(1 << 5);
    /// Float32 grouped RMS normalization with SiLU or sigmoid output gating.
    pub const OUTPUT_GATED_GROUP_RMS_NORM: Self = Self(1 << 6);
    /// Segmented attention.
    pub const SEGMENTED_ATTENTION: Self = Self(1 << 7);
    /// Gated-delta recurrent scan.
    pub const GATED_DELTA_SCAN: Self = Self(1 << 8);
    /// Selective state-space scan.
    pub const SELECTIVE_STATE_SPACE_SCAN: Self = Self(1 << 9);
    /// Indexed sparse attention.
    pub const INDEXED_ATTENTION: Self = Self(1 << 10);
    /// Dense pooled attention.
    pub const POOLED_ATTENTION: Self = Self(1 << 11);
    /// Pooled-position selection.
    pub const POOLED_POSITION_SELECTION: Self = Self(1 << 12);
    /// Pooled-mask gathering.
    pub const POOLED_MASK_GATHER: Self = Self(1 << 13);
    /// Attention with learned sink logits.
    pub const ATTENTION_SINKS: Self = Self(1 << 14);
    /// Learned relative-profile attention.
    pub const RELATIVE_ATTENTION: Self = Self(1 << 15);
    /// Joint grouped/shared group selection.
    pub const JOINT_GROUP_SELECTION: Self = Self(1 << 16);
    /// Weightless RMS normalization.
    pub const RMS_NORM_WITHOUT_WEIGHT: Self = Self(1 << 17);
    /// Grouped block-diagonal linear projection.
    pub const GROUPED_LINEAR: Self = Self(1 << 18);
    /// Tensor-parallel sum reduction.
    pub const SUM_PARALLEL: Self = Self(1 << 19);
    /// Unloaded signed 32-bit integer parameter allocation.
    pub const UNLOADED_I32: Self = Self(1 << 20);
    /// Signed 32-bit integer tensor construction from host data.
    pub const FROM_I32_SLICE: Self = Self(1 << 21);
    /// Floating-point host materialization.
    pub const TO_F32_VEC: Self = Self(1 << 22);
    /// Signed 32-bit integer host materialization.
    pub const TO_I32_VEC: Self = Self(1 << 23);
    /// Floating-point filled tensor construction.
    pub const FULL_F32: Self = Self(1 << 24);
    /// Signed 32-bit integer filled tensor construction.
    pub const FULL_I32: Self = Self(1 << 25);
    /// Elementwise hyperbolic tangent.
    pub const TANH: Self = Self(1 << 26);
    /// Elementwise clamp with tensor bounds.
    pub const CLIP: Self = Self(1 << 27);
    /// Axis-wise softmax.
    pub const SOFTMAX_AXIS: Self = Self(1 << 28);
    /// Tensor broadcasting.
    pub const BROADCAST_TO: Self = Self(1 << 29);
    /// Dtype-preserving zero allocation.
    pub const ZEROS_LIKE: Self = Self(1 << 30);
    /// Signed integer scalar comparison.
    pub const EQUAL_I32: Self = Self(1 << 31);
    /// Elementwise logical disjunction.
    pub const LOGICAL_OR: Self = Self(1 << 32);
    /// Conditional tensor selection.
    pub const WHERE_CONDITION: Self = Self(1 << 33);
    /// Masked tensor scatter.
    pub const MASKED_SCATTER: Self = Self(1 << 34);
    /// Rotary positions with caller-supplied frequencies.
    pub const ROPE_WITH_FREQUENCIES: Self = Self(1 << 35);
    /// Two-dimensional convolution.
    pub const CONV2D: Self = Self(1 << 36);
    /// Multi-axis rotary embedding construction.
    pub const MULTI_AXIS_ROTARY_EMBEDDINGS: Self = Self(1 << 37);
    /// Masked vocabulary output projection.
    pub const MASKED_OUTPUT_PROJECTION: Self = Self(1 << 38);
    /// Tanh-capped attention scores across contiguous, sliding and paged execution.
    pub const ATTENTION_SOFTCAP: Self = Self(1 << 39);
    /// Elementwise absolute value.
    pub const ABS: Self = Self(1 << 40);
    /// Elementwise sign, with zero mapped to zero.
    pub const SIGN: Self = Self(1 << 41);
    /// Elementwise square root.
    pub const SQRT: Self = Self(1 << 42);
    /// Explicit floating-point casts with declared arithmetic boundaries.
    pub const CAST_FLOAT: Self = Self(1 << 43);
    /// Inverse real FFT from separate F32 real and imaginary components.
    pub const IRFFT: Self = Self(1 << 44);
    /// Elementwise F32 sine and cosine.
    pub const SIN_COS: Self = Self(1 << 45);
    /// Forward real FFT returning separate F32 real and imaginary components.
    pub const RFFT: Self = Self(1 << 46);
    /// Weighted vocabulary-row embedding, including packed tables.
    pub const WEIGHTED_EMBEDDING: Self = Self(1 << 47);
    /// Reference-ordered cascaded layer normalization and affine rounding.
    pub const CASCADED_LAYER_NORM: Self = Self(1 << 48);
    /// Channel-major FP32 RMS reduction independent of realized tensor strides.
    pub const CHANNEL_MAJOR_RMS: Self = Self(1 << 49);
    /// Final-axis FP32 cascaded RMS normalization.
    pub const CASCADED_RMS: Self = Self(1 << 50);
    /// Signed 64-bit checkpoint buffer placeholders without narrowing.
    pub const UNLOADED_I64: Self = Self(1 << 51);
    /// Ranked, deterministic last-axis selection from floating score rows.
    pub const RANKED_TOPK: Self = Self(1 << 52);
    /// Strict unique-index final-axis scatter without integer narrowing.
    pub const SCATTER_LAST_AXIS: Self = Self(1 << 53);
    /// Finite floating-value admission, with deferred validation tied to completion.
    pub const REQUIRE_FINITE: Self = Self(1 << 54);
    /// Checked ties-to-even rounding from floating values into I32.
    pub const ROUND_TO_I32: Self = Self(1 << 55);
    /// Elementwise natural logarithm of one plus a floating value.
    pub const LOG1P: Self = Self(1 << 56);
    /// Forward F32 real FFT using the backend's host execution mechanism.
    pub const HOST_RFFT: Self = Self(1 << 57);
    /// Tanh GELU with binary16 argument and result rounding for FP32 input.
    pub const GELU_APPROXIMATE_F16: Self = Self(1 << 58);
    /// Eight-lane projection with one fused binary16 rounding per update.
    pub const FUSED_F16_PROJECTION: Self = Self(1 << 59);
    /// LayerNorm with explicit 32-element blocked FP32 moments.
    pub const BLOCKED_LAYER_NORM: Self = Self(1 << 60);
    /// Uniform recurrent FP32 rotary angles with fused FP32 rotation.
    pub const RECURRENT_F32_ROTARY: Self = Self(1 << 61);
    /// Every currently declared optional operation.
    pub const ALL: Self = Self((1 << 62) - 1);

    /// Returns the union of two capability sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns whether this set contains every required capability.
    pub const fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }

    /// Returns stable names for every required capability absent from this set.
    pub fn missing_capability_names(self, required: Self) -> Vec<&'static str> {
        const NAMES: &[(NeuralOperatorCapabilities, &str)] = &[
            (NeuralOperatorCapabilities::REQUIRE_FINITE, "require_finite"),
            (NeuralOperatorCapabilities::ROUND_TO_I32, "round_to_i32"),
            (NeuralOperatorCapabilities::LOG1P, "log1p"),
            (NeuralOperatorCapabilities::HOST_RFFT, "host_rfft"),
            (
                NeuralOperatorCapabilities::CASCADED_LAYER_NORM,
                "cascaded_layer_norm",
            ),
            (
                NeuralOperatorCapabilities::CHANNEL_MAJOR_RMS,
                "channel_major_rms",
            ),
            (NeuralOperatorCapabilities::CASCADED_RMS, "cascaded_rms"),
            (
                NeuralOperatorCapabilities::WEIGHTED_EMBEDDING,
                "weighted_embedding",
            ),
            (
                NeuralOperatorCapabilities::ATTENTION_SOFTCAP,
                "attention_softcap",
            ),
            (
                NeuralOperatorCapabilities::GELU_APPROXIMATE,
                "gelu_approximate",
            ),
            (
                NeuralOperatorCapabilities::GELU_APPROXIMATE_F16,
                "gelu_approximate_f16",
            ),
            (
                NeuralOperatorCapabilities::FUSED_F16_PROJECTION,
                "fused_f16_projection",
            ),
            (
                NeuralOperatorCapabilities::BLOCKED_LAYER_NORM,
                "blocked_layer_norm",
            ),
            (
                NeuralOperatorCapabilities::RECURRENT_F32_ROTARY,
                "recurrent_f32_rotary",
            ),
            (NeuralOperatorCapabilities::SIGMOID, "sigmoid"),
            (NeuralOperatorCapabilities::SOFTPLUS, "softplus"),
            (NeuralOperatorCapabilities::EXP, "exp"),
            (
                NeuralOperatorCapabilities::GATED_GROUP_RMS_NORM,
                "gated_group_rms_norm",
            ),
            (NeuralOperatorCapabilities::L2_NORMALIZE, "l2_normalize"),
            (
                NeuralOperatorCapabilities::OUTPUT_GATED_GROUP_RMS_NORM,
                "output_gated_group_rms_norm",
            ),
            (
                NeuralOperatorCapabilities::SEGMENTED_ATTENTION,
                "segmented_attention",
            ),
            (
                NeuralOperatorCapabilities::GATED_DELTA_SCAN,
                "gated_delta_scan",
            ),
            (
                NeuralOperatorCapabilities::SELECTIVE_STATE_SPACE_SCAN,
                "selective_state_space_scan",
            ),
            (
                NeuralOperatorCapabilities::INDEXED_ATTENTION,
                "indexed_attention",
            ),
            (
                NeuralOperatorCapabilities::POOLED_ATTENTION,
                "pooled_attention",
            ),
            (
                NeuralOperatorCapabilities::POOLED_POSITION_SELECTION,
                "select_pooled_positions",
            ),
            (
                NeuralOperatorCapabilities::POOLED_MASK_GATHER,
                "gather_pooled_mask",
            ),
            (
                NeuralOperatorCapabilities::ATTENTION_SINKS,
                "attention_sinks",
            ),
            (
                NeuralOperatorCapabilities::RELATIVE_ATTENTION,
                "relative_attention",
            ),
            (
                NeuralOperatorCapabilities::JOINT_GROUP_SELECTION,
                "joint_group_selection",
            ),
            (
                NeuralOperatorCapabilities::RMS_NORM_WITHOUT_WEIGHT,
                "rms_norm_without_weight",
            ),
            (NeuralOperatorCapabilities::GROUPED_LINEAR, "grouped_linear"),
            (NeuralOperatorCapabilities::SUM_PARALLEL, "sum_parallel"),
            (NeuralOperatorCapabilities::UNLOADED_I32, "unloaded_i32"),
            (NeuralOperatorCapabilities::UNLOADED_I64, "unloaded_i64"),
            (NeuralOperatorCapabilities::RANKED_TOPK, "ranked_topk"),
            (
                NeuralOperatorCapabilities::SCATTER_LAST_AXIS,
                "scatter_last_axis",
            ),
            (NeuralOperatorCapabilities::FROM_I32_SLICE, "from_i32_slice"),
            (NeuralOperatorCapabilities::TO_F32_VEC, "to_f32_vec"),
            (NeuralOperatorCapabilities::TO_I32_VEC, "to_i32_vec"),
            (NeuralOperatorCapabilities::FULL_F32, "full_f32"),
            (NeuralOperatorCapabilities::FULL_I32, "full_i32"),
            (NeuralOperatorCapabilities::TANH, "tanh"),
            (NeuralOperatorCapabilities::ABS, "abs"),
            (NeuralOperatorCapabilities::SIGN, "sign"),
            (NeuralOperatorCapabilities::SQRT, "sqrt"),
            (NeuralOperatorCapabilities::CAST_FLOAT, "cast_float"),
            (NeuralOperatorCapabilities::IRFFT, "irfft"),
            (NeuralOperatorCapabilities::SIN_COS, "sin_cos"),
            (NeuralOperatorCapabilities::RFFT, "rfft"),
            (NeuralOperatorCapabilities::CLIP, "clip"),
            (NeuralOperatorCapabilities::SOFTMAX_AXIS, "softmax_axis"),
            (NeuralOperatorCapabilities::BROADCAST_TO, "broadcast_to"),
            (NeuralOperatorCapabilities::ZEROS_LIKE, "zeros_like"),
            (NeuralOperatorCapabilities::EQUAL_I32, "equal_i32"),
            (NeuralOperatorCapabilities::LOGICAL_OR, "logical_or"),
            (
                NeuralOperatorCapabilities::WHERE_CONDITION,
                "where_condition",
            ),
            (NeuralOperatorCapabilities::MASKED_SCATTER, "masked_scatter"),
            (
                NeuralOperatorCapabilities::ROPE_WITH_FREQUENCIES,
                "rope_with_frequencies",
            ),
            (NeuralOperatorCapabilities::CONV2D, "conv2d"),
            (
                NeuralOperatorCapabilities::MULTI_AXIS_ROTARY_EMBEDDINGS,
                "multi_axis_rotary_embeddings",
            ),
            (
                NeuralOperatorCapabilities::MASKED_OUTPUT_PROJECTION,
                "masked_output_projection",
            ),
        ];
        NAMES
            .iter()
            .filter_map(|(capability, name)| {
                (required.contains(*capability) && !self.contains(*capability)).then_some(*name)
            })
            .collect()
    }
}

/// General neural-operator family selected by a shared architecture.
///
/// Associated concrete types make calls statically dispatched. Implementations
/// retain ownership of tensor storage, fusion, quantization, and collectives.
pub trait NeuralBackend: Sized + 'static {
    /// Describes one selected invocation without allocating execution resources.
    /// Native scratch, alignment, conversions and retention remain explicit gaps
    /// unless this backend overrides the default. This is not a peak forecast.
    fn mechanism_memory(
        invocation: &mechanism_memory::MechanismInvocation,
    ) -> Result<mechanism_memory::MechanismMemoryContract, Error> {
        mechanism_memory::MechanismMemoryContract::unknown(invocation)
    }

    /// Refines one invocation using an already selected execution context. This
    /// warm inspection may query context metadata but must not allocate tensors,
    /// submit/evaluate work, or change execution state. Cold selection uses
    /// `mechanism_memory` instead. Missing native facts remain explicit.
    fn mechanism_memory_in_context(
        invocation: &mechanism_memory::MechanismInvocation,
        _context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<mechanism_memory::MechanismMemoryContract, Error> {
        Self::mechanism_memory(invocation)
    }

    /// Describes one segment of this backend's segmented-attention primitive.
    /// Ordinary attention facts cannot be assumed to describe an overridden or
    /// reference segmented implementation. Segment slicing/concatenation is
    /// described separately by the caller. Only Attention invocations are valid.
    fn segmented_attention_memory(
        invocation: &mechanism_memory::MechanismInvocation,
        _context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<mechanism_memory::MechanismMemoryContract, Error> {
        if !matches!(invocation, mechanism_memory::MechanismInvocation::Attention {
            batch: 1, query_heads, kv_heads, queries, keys,
            arithmetic: AttentionArithmetic::Fused, softcap: false, sinks: false, ..
        } if query_heads == kv_heads && queries == keys)
        {
            return Err(Error::backend(
                "segmented attention memory requires unmasked equal-length self-attention geometry",
            ));
        }
        mechanism_memory::MechanismMemoryContract::unknown(invocation)
    }

    /// Optional forward operators explicitly supported by this backend.
    const OPERATOR_CAPABILITIES: NeuralOperatorCapabilities = NeuralOperatorCapabilities::NONE;

    /// Backend tensor handle.
    type Tensor: Tensor;
    /// Native affine projection, including packed quantized variants.
    type Linear: LinearOperator<Self::Tensor>;
    /// Native embedding table.
    type Embedding: EmbeddingOperator<Self::Tensor>;
    /// Native normalization operator.
    type Normalization: NormalizationOperator<Self::Tensor>;
    /// Native rotary-position operator.
    type Rotary: RotaryOperator<Self::Tensor>;
    /// Backend collective context used by tensor-parallel execution.
    type ParallelContext: ?Sized;

    /// Rejects an architecture before module construction when an optional
    /// forward operator is unavailable.
    fn require_operator_capabilities(
        architecture: &'static str,
        required: NeuralOperatorCapabilities,
    ) -> Result<(), Error> {
        let available = Self::OPERATOR_CAPABILITIES;
        if available.contains(required) {
            return Ok(());
        }
        Err(Error::backend(format!(
            "{architecture} requires unsupported backend operators: {}",
            available.missing_capability_names(required).join(", ")
        )))
    }

    /// Builds one affine projection.
    fn linear(
        spec: LinearSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Linear, Error>;
    /// Builds one token embedding table.
    fn embedding(
        spec: EmbeddingSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Embedding, Error>;
    /// Builds an RMS normalization with an explicit scale policy.
    fn normalization(
        spec: NormalizationConstructionSpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Normalization, Error>;
    /// Builds the model's rotary-position operator.
    fn rotary(
        spec: PreparedRotarySpec,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Rotary, Error>;
    /// Looks up a stacked codebook vector per depth and sums in depth order.
    /// The vocabulary-sized sentinel contributes zero; all other invalid indices
    /// are rejected before successful completion. See [`codebooks`].
    fn ordered_codebook_lookup_sum(
        table: &Self::Tensor,
        codes: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        codebooks::ordered_codebook_lookup_sum(table, codes, context)
    }

    /// Applies SiLU using a backend-native implementation.
    fn silu(
        input: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;
    /// Applies scalar FP32 erf GELU with explicit argument and affine rounding.
    fn ordered_f32_gelu(
        input: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::ordered_f32::gelu(input, context)
    }
    /// Applies the tanh-approximated GELU used by some encoder MLPs.
    fn gelu_approximate(
        input: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "approximate GELU is not implemented by this backend",
        ))
    }
    /// Applies the binary16-rounded tanh GELU profile to FP32 inputs and
    /// returns FP32. Values at or below -10 return zero, and values at or
    /// above 10 pass through. Inside the interval, round the input to FP16,
    /// evaluate the documented scalar approximation in FP32, and round the
    /// result to FP16 before widening. Other floating dtypes use ordinary GELU.
    fn gelu_approximate_f16(
        input: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "binary16-rounded approximate GELU is not implemented",
        ))
    }
    /// Applies the logistic sigmoid elementwise.
    fn sigmoid(
        input: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend("sigmoid is not implemented by this backend"))
    }
    /// Applies `log(1 + exp(beta * x)) / beta` with positive finite beta.
    /// Floating intermediates may widen, but the output preserves the input dtype.
    fn softplus(
        input: Self::Tensor,
        beta: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, beta, context);
        Err(Error::backend(
            "softplus is not implemented by this backend",
        ))
    }
    /// Applies the natural exponential elementwise.
    fn exp(
        input: Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "exponential is not implemented by this backend",
        ))
    }
    /// Applies SiLU gating followed by grouped RMS normalization and scale.
    /// Input and gate shapes must match; positive groups must divide the final
    /// feature axis, and epsilon must be finite and strictly positive.
    fn gated_group_rms_norm(
        input: &Self::Tensor,
        gate: &Self::Tensor,
        weight: &Self::Tensor,
        groups: i32,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, gate, weight, groups, epsilon, context);
        Err(Error::backend(
            "gated grouped RMS normalization is not implemented by this backend",
        ))
    }
    /// Applies `input / sqrt(sum(input * input) + epsilon)` over the final axis.
    /// Epsilon must be finite and strictly positive; it is additive, not a clamp.
    fn l2_normalize(
        input: &Self::Tensor,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, epsilon, context);
        Err(Error::backend(
            "L2 normalization is not implemented by this backend",
        ))
    }
    /// Applies `input / max(sqrt(sum(input * input)), epsilon)` over the final axis.
    fn l2_normalize_with_floor(
        input: &Self::Tensor,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        operation_geometry::NormalizationGeometry::new(input.shape(), epsilon)?;
        let squared = input.square(context)?;
        let denominator = Self::Tensor::sum_axis(&squared, -1, true, context)?
            .sqrt(context)?
            .maximum_scalar(epsilon, context)?;
        input.divide(&denominator, context)
    }
    /// Applies grouped RMS normalization to `input`, multiplies by a learned
    /// scale, and then modulates the result by the selected gate activation.
    /// Normalization and gate activation use FP32. The explicit arithmetic policy
    /// selects intermediate rounding; the final product returns to the input dtype.
    /// Weight has one entry per final-axis feature.
    /// Input and gate shapes must match; positive groups must divide the final
    /// feature axis, and epsilon must be finite and strictly positive.
    #[allow(clippy::too_many_arguments)]
    fn output_gated_group_rms_norm(
        input: &Self::Tensor,
        gate: &Self::Tensor,
        weight: &Self::Tensor,
        groups: i32,
        epsilon: f32,
        activation: oi_kit_inference_nn::OutputGateActivation,
        arithmetic: OutputGatedNormArithmetic,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (
            input, gate, weight, groups, epsilon, activation, arithmetic, context,
        );
        Err(Error::backend(
            "output-gated grouped RMS normalization is not implemented by this backend",
        ))
    }
    /// Repeats a validated head axis using backend-native reshape and
    /// broadcast operations.
    fn expand_heads(
        input: &Self::Tensor,
        expansion: HeadExpansion,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        expansion.validate(input)?;
        if expansion.source_heads == expansion.target_heads {
            return Ok(input.clone());
        }
        let mut expanded_shape = input.shape().to_vec();
        expanded_shape.insert(expansion.axis + 1, 1);
        let expanded = input.reshape(&expanded_shape, context)?;
        expanded_shape[expansion.axis + 1] = expansion.repeats();
        let expanded = expanded.broadcast_to(&expanded_shape, context)?;
        expanded_shape[expansion.axis] = expansion.target_heads;
        expanded_shape.remove(expansion.axis + 1);
        expanded.reshape(&expanded_shape, context)
    }
    /// Runs unmasked attention independently over contiguous validated
    /// segments without exposing backend slicing to architecture code.
    fn segmented_attention(
        input: SegmentedAttentionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        input.validate()?;
        let _ = context;
        Err(Error::backend(
            "segmented attention is not implemented by this backend",
        ))
    }
    /// Adds a residual branch, optionally retaining the accumulator in FP32.
    fn add_residual(
        residual: &Self::Tensor,
        branch: &Self::Tensor,
        fp32: bool,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = fp32;
        residual.add(branch, context)
    }
    /// Executes a gated-delta recurrent scan over projected head-major values.
    ///
    /// Inputs are `[batch, sequence, heads, dimensions]` except `beta`, which
    /// is `[batch, sequence, heads]`. The optional initial and returned state
    /// are `[batch, heads, dimensions, dimensions]` in FP32 semantic storage.
    fn gated_delta_scan(
        input: GatedDeltaScanInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<GatedDeltaScanOutput<Self::Tensor>, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "gated-delta scan is not implemented by this backend",
        ))
    }
    /// Executes a grouped selective state-space recurrence in FP32 state.
    fn selective_state_space_scan(
        input: SelectiveStateSpaceScanInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<SelectiveStateSpaceScanOutput<Self::Tensor>, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "selective state-space scan is not implemented by this backend",
        ))
    }
    /// Runs grouped-query attention over caller-selected source positions,
    /// optionally sharing softmax with a bounded local source and learned sinks.
    /// All-invalid rows without a sink produce zero output.
    fn indexed_attention(
        input: IndexedAttentionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "indexed attention is not implemented by this backend",
        ))
    }
    /// Runs dense shared-softmax attention over local and pooled history.
    fn pooled_attention(
        input: PooledAttentionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "pooled attention is not implemented by this backend",
        ))
    }
    /// Selects pooled positions for indexed attention.
    fn select_pooled_positions(
        input: PooledPositionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "pooled-position selection is not implemented by this backend",
        ))
    }
    /// Gathers one full pooled-eligibility mask at selected positions.
    fn gather_pooled_mask(
        mask: &Self::Tensor,
        selected_positions: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (mask, selected_positions, context);
        Err(Error::backend(
            "pooled-mask gathering is not implemented by this backend",
        ))
    }
    /// Runs dense attention with optional learned per-head sink logits.
    fn attention_with_sinks(
        request: AttentionRequest<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        request.validate()?;
        if request.arithmetic != AttentionArithmetic::Fused {
            return Err(Error::backend(
                "attention arithmetic requires a backend implementation",
            ));
        }
        if request.softcap.is_some() {
            return Err(Error::backend(
                "attention score soft-capping is not implemented by this backend",
            ));
        }
        if request.sinks.is_some() {
            return Err(Error::backend(
                "attention sinks are not implemented by this backend",
            ));
        }
        Self::attention(
            request.queries,
            request.keys,
            request.values,
            request.scale,
            request.mask,
            context,
        )
    }
    /// Runs causal sliding-window prefill attention with optional learned sinks.
    fn sliding_window_attention_with_sinks(
        request: AttentionRequest<'_, Self::Tensor>,
        window: i32,
        position_offset: i32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        request.validate()?;
        if request.arithmetic != AttentionArithmetic::Fused {
            return Err(Error::backend(
                "sliding attention arithmetic requires a backend implementation",
            ));
        }
        if request.softcap.is_some() {
            return Err(Error::backend(
                "attention score soft-capping is not implemented by this backend",
            ));
        }
        if request.sinks.is_some() {
            return Err(Error::backend(
                "sliding-window attention sinks are not implemented by this backend",
            ));
        }
        Self::sliding_window_attention(
            request.queries,
            request.keys,
            request.values,
            request.scale,
            window,
            position_offset,
            context,
        )
    }
    /// Optionally combine independent FP32 input and message rows using tanh
    /// forget/gain gates and finish with learned RMS normalization. The first
    /// dimension selects the bank. The gates contain all forget rows followed
    /// by all gain rows, and the RMS weight has one vector per bank.
    fn try_tanh_gated_rms(
        _input: &Self::Tensor,
        _message: &Self::Tensor,
        _gates: &Self::Tensor,
        _gain: &Self::Tensor,
        _epsilon: f32,
        _profile: arithmetic::GatedRmsArithmetic,
        _context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Option<Self::Tensor>, Error> {
        Ok(None)
    }
    /// Optionally execute several independent projections in one dispatch.
    /// Called with validated bank geometry by `arithmetic::project_banks`.
    fn try_project_banks(
        _input: &Self::Tensor,
        _weights: &[&Self::Tensor],
        _arithmetic: arithmetic::ProjectionArithmetic,
        _context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Option<Self::Tensor>, Error> {
        Ok(None)
    }
    /// Computes unmasked FP32 attention with sixteen-lane score dots, FP64
    /// softmax mass and token-ordered value accumulation.
    fn ordered_f32_unmasked_attention(
        query: &Self::Tensor,
        key: &Self::Tensor,
        value: &Self::Tensor,
        scale: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::ordered_f32::unmasked_self_attention(query, key, value, scale, context)
    }

    /// Projects FP32 rows against `[outputs, features]` weights using an
    /// ordered FP32 matrix product. Full matrices accumulate in feature order.
    /// Short and independently batched matrices use a sixteen-lane fused dot.
    /// Leading input axes are retained.
    fn ordered_f32_projection(
        input: &Self::Tensor,
        weights: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::ordered_f32::project_rows(input, weights, context)
    }
    /// Projects floating activations against `[outputs, features]` weights.
    /// Uses FP32 arithmetic and output, with the same reduction for each row
    /// as for a single-row invocation.
    fn independent_f32_projection(
        input: &Self::Tensor,
        weights: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::independent_f32_projection(input, weights, context)
    }
    /// Runs causal attention with caller-projected learned relative profiles.
    fn relative_attention(
        input: RelativeAttentionInput<'_, Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "relative-profile attention is not implemented by this backend",
        ))
    }
    /// Applies RMS normalization without a learned scale.
    /// The final feature axis must be nonempty, with finite, positive epsilon.
    /// F16/BF16 reductions and normalization use FP32, with one final input-type cast.
    fn rms_norm_without_weight(
        input: &Self::Tensor,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let _ = (input, epsilon, context);
        Err(Error::backend(
            "weightless RMS normalization is not implemented by this backend",
        ))
    }
    /// Applies RMS normalization with a caller-owned learned scale.
    /// The final feature axis must be nonempty, with finite, positive epsilon.
    ///
    /// The default keeps the operation portable by composing weightless
    /// normalization and multiplication. Backends may override it with a
    /// fused kernel when their tensor runtime provides one.
    fn rms_norm_with_weight(
        input: &Self::Tensor,
        weight: &Self::Tensor,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        Self::rms_norm_without_weight(input, epsilon, context)?.multiply(weight, context)
    }
    /// Applies a learned RMS gain in FP32 and casts after the gain.
    fn rms_norm_f32_with_weight(
        input: &Self::Tensor,
        weight: &Self::Tensor,
        epsilon: f32,
        output: TensorElementType,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::rms_norm_f32_with_weight::<Self>(input, weight, epsilon, output, context)
    }
    /// Applies the ordered FP32 RMS arithmetic with a unit gain.
    fn ordered_f32_unit_rms(
        input: &Self::Tensor,
        epsilon: f32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        arithmetic::ordered_f32::unit_rms::<Self>(input, epsilon, context)
    }
    /// Applies two linear projections to a common input and combines them with
    /// the selected gated-product equation.
    fn project_gated_product(
        gate: &mut Self::Linear,
        up: &mut Self::Linear,
        input: &Self::Tensor,
        policy: GatedProductPolicy,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let gate = gate.forward(input, context)?;
        let up = up.forward(input, context)?;
        Self::gated_product(gate, up, policy, context)
    }

    /// Applies a validated gated-product equation.
    fn gated_product(
        gate: Self::Tensor,
        up: Self::Tensor,
        policy: GatedProductPolicy,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;
    /// Runs un-cached scaled dot-product attention.
    fn attention(
        queries: Self::Tensor,
        keys: Self::Tensor,
        values: Self::Tensor,
        scale: f32,
        mask: Option<&Self::Tensor>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;
    /// Runs causal sliding-window prefill attention without a square mask.
    #[allow(clippy::too_many_arguments)]
    fn sliding_window_attention(
        queries: Self::Tensor,
        keys: Self::Tensor,
        values: Self::Tensor,
        scale: f32,
        window: i32,
        position_offset: i32,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;
    /// Builds the backend-native boolean causal mask used for a prefill.
    /// `window` is the inclusive maximum backward distance, not a token count:
    /// zero admits only the current position and one also admits its predecessor.
    ///
    /// The returned value remains a lazy/backend-owned tensor. Calling this
    /// method must not synchronize or materialize mask contents on the host.
    fn causal_mask(
        sequence: i32,
        offset: i32,
        window: Option<i32>,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;

    /// Builds one rank-local row projection and returns its replicated bias separately.
    fn prepare_row_parallel_linear(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<RowParallelProjection<Self::Tensor>, Error>;

    /// Whether this execution context supports explicit readiness and ordered completion.
    fn coordinates_parallel_readiness(_parallel: &Self::ParallelContext) -> bool {
        false
    }

    /// Completes one exact readiness exchange on a context that advertises it.
    fn complete_parallel_readiness(
        _: &Self::ParallelContext,
        _: [u64; 8],
        local_success: bool,
        _: &<Self::Tensor as Tensor>::Context,
    ) -> Result<bool, Error> {
        Ok(local_success)
    }

    /// Validates the local tensor against the exact reduction contract.
    fn validate_parallel_sum(_: &Self::Tensor, _: &Self::ParallelContext) -> Result<(), Error> {
        Ok(())
    }

    /// Submits the selected sum, completing it before the next readiness exchange
    /// when the context coordinates readiness.
    fn reduce_parallel_sum(
        value: Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;

    /// Applies a row-parallel projection and its collective reduction.
    fn row_parallel_linear(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        Self::row_parallel_linear_with_input_observer(linear, input, parallel, context, None)
    }

    /// Sequences local projection, readiness, reduction, and replicated bias.
    fn row_parallel_linear_with_input_observer(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<Self::Tensor, Error> {
        let prepared = Self::prepare_row_parallel_linear(linear, input, context, observer)
            .and_then(|prepared| {
                Self::validate_parallel_sum(&prepared.partial, parallel)?;
                Ok(prepared)
            });
        let prepared = agree_parallel_setup::<Self, _>(
            parallel,
            context,
            0x524f57504152414c,
            0,
            prepared,
            |value, words| {
                tensor_geometry(&value.partial, words);
                words.push(u64::from(value.bias.is_some()));
                words.push(value.output_cast.map_or(u64::MAX, |kind| kind as u64));
                if let Some(bias) = &value.bias {
                    tensor_geometry(bias, words);
                }
            },
        )?;
        let reduced = Self::reduce_parallel_sum(prepared.partial, parallel, context)?;
        let completed = (|| {
            let biased = match prepared.bias {
                Some(bias) => reduced.add(&bias, context)?,
                None => reduced,
            };
            match prepared.output_cast {
                Some(dtype) => biased.cast_float(dtype, context),
                None => Ok(biased),
            }
        })();
        agree_parallel_setup::<Self, _>(
            parallel,
            context,
            0x524f57504152414c,
            1,
            completed,
            tensor_geometry,
        )
    }
    /// Number of participants in a tensor-parallel collective context.
    fn parallel_size(_parallel: &Self::ParallelContext) -> usize {
        1
    }
}

/// Additive mechanisms required only by distributed vocabulary and reduction paths.
///
/// Ordinary replicated backends implement [`NeuralBackend`] without this trait.
/// Every operation here is required, so an admitted distributed architecture cannot
/// encounter an inherited forward-time “unsupported” implementation.
pub trait DistributedNeuralBackend: NeuralBackend {
    /// Actual member rank in this collective context, using the group's retained order.
    fn parallel_rank(parallel: &Self::ParallelContext) -> usize;

    /// Builds one rank-local vocabulary embedding under validated ownership.
    fn vocabulary_parallel_embedding(
        spec: EmbeddingSpec,
        range: VocabularyParallelRange,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Embedding, Error>;
    /// Builds one rank-local vocabulary output projection.
    fn vocabulary_parallel_linear(
        spec: LinearSpec,
        range: VocabularyParallelRange,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Linear, Error>;
    /// Retained vocabulary ownership of a rank-local linear projection.
    fn vocabulary_linear_range(linear: &Self::Linear) -> Option<&VocabularyParallelRange>;

    /// Retained vocabulary ownership of a rank-local embedding or tied projection.
    fn vocabulary_embedding_range(embedding: &Self::Embedding) -> Option<&VocabularyParallelRange>;

    /// Validates the exact agreed gather shape and native transport limits.
    fn validate_vocabulary_gather(
        local: &Self::Tensor,
        widths: &[usize],
        parallel: &Self::ParallelContext,
    ) -> Result<(), Error>;

    /// Gathers the admitted last-axis shards with the selected completion policy.
    fn gather_vocabulary(
        local: Self::Tensor,
        widths: &[usize],
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error>;

    /// Reassembles equally sized feature shards on the last axis in rank order.
    /// All participants agree on local preparation before submitting the gather.
    fn gather_parallel_features(
        local: Result<Self::Tensor, Error>,
        width: usize,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let widths = vec![width; Self::parallel_size(parallel)];
        vocabulary_project::<Self>(local.map(|value| (value, widths)), parallel, context, 3)
    }

    /// Looks up global token IDs and sums this rank's local contribution.
    fn vocabulary_parallel_lookup(
        embedding: &mut Self::Embedding,
        input: &Self::Tensor,
        policy: EmbeddingLookupPolicy,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let local = Self::vocabulary_embedding_range(embedding)
            .map(|_| ())
            .ok_or_else(|| Error::backend("embedding has no vocabulary ownership"))
            .and_then(|_| embedding.lookup(input, policy, context))
            .and_then(|value| {
                Self::validate_parallel_sum(&value, parallel)?;
                Ok(value)
            });
        let value = agree_parallel_setup::<Self, _>(
            parallel,
            context,
            0x564f434142,
            1,
            local,
            tensor_geometry,
        )?;
        Self::sum_parallel(value, parallel, context)
    }

    /// Forms each rank's weighted vocabulary contribution and sums the complete embedding.
    fn vocabulary_parallel_weighted_sum(
        embedding: &mut Self::Embedding,
        coefficients: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let local = Self::vocabulary_embedding_range(embedding)
            .map(|_| ())
            .ok_or_else(|| Error::backend("embedding has no vocabulary ownership"))
            .and_then(|_| embedding.weighted_sum(coefficients, context))
            .and_then(|value| {
                Self::validate_parallel_sum(&value, parallel)?;
                Ok(value)
            });
        let value = agree_parallel_setup::<Self, _>(
            parallel,
            context,
            0x564f434142,
            4,
            local,
            tensor_geometry,
        )?;
        Self::sum_parallel(value, parallel, context)
    }

    /// Projects to local vocabulary rows and gathers complete logits.
    fn vocabulary_parallel_project(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        Self::vocabulary_parallel_project_with_input_observer(
            linear, input, parallel, context, None,
        )
    }

    /// Projects and gathers while exposing the local multiplication input.
    fn vocabulary_parallel_project_with_input_observer(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<Self::Tensor, Error> {
        let prepared = (|| {
            let range = Self::vocabulary_linear_range(linear)
                .ok_or_else(|| Error::backend("linear has no vocabulary ownership"))?;
            let widths = range.balanced_peer_widths(
                Self::parallel_size(parallel),
                Self::parallel_rank(parallel),
            )?;
            let local = linear.forward_with_input_observer(input, context, observer)?;
            Ok((local, widths))
        })();
        vocabulary_project::<Self>(prepared, parallel, context, 2)
    }

    /// Projects through a rank-local vocabulary embedding and gathers complete logits.
    fn vocabulary_parallel_embedding_project(
        embedding: &mut Self::Embedding,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        Self::vocabulary_parallel_embedding_project_with_input_observer(
            embedding, input, parallel, context, None,
        )
    }

    /// Tied vocabulary projection with the same actual-input evidence contract.
    fn vocabulary_parallel_embedding_project_with_input_observer(
        embedding: &mut Self::Embedding,
        input: &Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
        observer: Option<&mut dyn ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<Self::Tensor, Error> {
        let prepared = (|| {
            let range = Self::vocabulary_embedding_range(embedding)
                .ok_or_else(|| Error::backend("embedding has no vocabulary ownership"))?;
            let widths = range.balanced_peer_widths(
                Self::parallel_size(parallel),
                Self::parallel_rank(parallel),
            )?;
            let local = embedding.as_linear_with_input_observer(input, context, observer)?;
            Ok((local, widths))
        })();
        vocabulary_project::<Self>(prepared, parallel, context, 3)
    }

    /// Sums a rank-local tensor contribution across the tensor-parallel group.
    fn sum_parallel(
        value: Self::Tensor,
        parallel: &Self::ParallelContext,
        context: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        Self::reduce_parallel_sum(value, parallel, context)
    }
}

// A local backend has no inhabitant of its parallel context, so only
// vocabulary partitioning is reachable and it is rejected.
impl<B> DistributedNeuralBackend for B
where
    B: NeuralBackend<ParallelContext = std::convert::Infallible>,
{
    fn parallel_rank(parallel: &std::convert::Infallible) -> usize {
        match *parallel {}
    }

    fn vocabulary_parallel_embedding(
        _: EmbeddingSpec,
        _: VocabularyParallelRange,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Embedding, Error> {
        Err(Error::backend(
            "partitioned vocabulary is unavailable on this backend",
        ))
    }

    fn vocabulary_parallel_linear(
        _: LinearSpec,
        _: VocabularyParallelRange,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Linear, Error> {
        Err(Error::backend(
            "partitioned vocabulary is unavailable on this backend",
        ))
    }

    fn vocabulary_linear_range(_: &B::Linear) -> Option<&VocabularyParallelRange> {
        None
    }

    fn vocabulary_embedding_range(_: &B::Embedding) -> Option<&VocabularyParallelRange> {
        None
    }

    fn validate_vocabulary_gather(
        _: &B::Tensor,
        _: &[usize],
        parallel: &std::convert::Infallible,
    ) -> Result<(), Error> {
        match *parallel {}
    }

    fn gather_vocabulary(
        _: B::Tensor,
        _: &[usize],
        parallel: &std::convert::Infallible,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match *parallel {}
    }
}

/// Projected inputs to one gated-delta recurrent scan.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaScanInput<'a, T> {
    /// Normalized queries `[batch, sequence, heads, dimensions]`.
    pub query: &'a T,
    /// Normalized keys `[batch, sequence, heads, dimensions]`.
    pub key: &'a T,
    /// Values `[batch, sequence, heads, dimensions]`.
    pub value: &'a T,
    /// Log transition decay, scalar- or vector-valued per head.
    pub log_decay: &'a T,
    /// Update strength `[batch, sequence, heads]`.
    pub beta: &'a T,
    /// Optional FP32 recurrent matrix.
    pub initial_state: Option<&'a T>,
}

/// Final state and per-token output of a gated-delta scan.
#[derive(Debug, Clone)]
pub struct GatedDeltaScanOutput<T> {
    /// FP32 recurrent state after the final token.
    pub state: T,
    /// Recurrent output `[batch, sequence, heads, dimensions]`.
    pub output: T,
}

/// Projected inputs to one Mamba-style selective state-space scan.
#[derive(Debug, Clone, Copy)]
pub struct SelectiveStateSpaceScanInput<'a, T> {
    /// Values `[batch, sequence, heads, head_dimensions]`.
    pub values: &'a T,
    /// Expanded input state vectors `[batch, sequence, heads, state_dimensions]`.
    pub input_state: &'a T,
    /// Expanded output state vectors `[batch, sequence, heads, state_dimensions]`.
    pub output_state: &'a T,
    /// Unnormalized timesteps `[batch, sequence, heads]`.
    pub time_step: &'a T,
    /// Per-head timestep bias `[heads]`.
    pub time_step_bias: &'a T,
    /// Per-head logarithmic transition magnitude `[heads]`.
    pub transition_log: &'a T,
    /// Per-head direct skip coefficient `[heads]`.
    pub skip: &'a T,
    /// Optional FP32 state `[batch, heads, head_dimensions, state_dimensions]`.
    pub initial_state: Option<&'a T>,
    /// Lower bound applied after softplus timestep discretization.
    pub time_step_floor: f32,
    /// Maximum number of prefill tokens processed per backend chunk.
    pub chunk_size: usize,
}

/// Final state and per-token output of a selective state-space scan.
#[derive(Debug, Clone)]
pub struct SelectiveStateSpaceScanOutput<T> {
    /// FP32 recurrent state after the final token.
    pub state: T,
    /// Scan output `[batch, sequence, heads, head_dimensions]`.
    pub output: T,
}

/// Deterministic host reference for the selective state-space recurrence.
#[allow(clippy::too_many_arguments)]
pub fn reference_selective_state_space_scan(
    batch: usize,
    sequence: usize,
    heads: usize,
    head_dimensions: usize,
    state_dimensions: usize,
    values: &[f32],
    input_state: &[f32],
    output_state: &[f32],
    time_step: &[f32],
    time_step_bias: &[f32],
    transition_log: &[f32],
    skip: &[f32],
    time_step_floor: f32,
    initial_state: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let groups = batch * sequence * heads;
    let values_len = groups * head_dimensions;
    let vectors_len = groups * state_dimensions;
    let state_len = batch * heads * head_dimensions * state_dimensions;
    if values.len() != values_len
        || input_state.len() != vectors_len
        || output_state.len() != vectors_len
        || time_step.len() != groups
        || time_step_bias.len() != heads
        || transition_log.len() != heads
        || skip.len() != heads
        || initial_state.is_some_and(|state| state.len() != state_len)
        || !time_step_floor.is_finite()
        || time_step_floor < 0.0
    {
        return Err(Error::backend(
            "invalid selective state-space reference geometry",
        ));
    }
    let mut state = initial_state.map_or_else(|| vec![0.0; state_len], <[f32]>::to_vec);
    let mut output = vec![0.0; values_len];
    for batch_index in 0..batch {
        for token in 0..sequence {
            for head in 0..heads {
                let group = (batch_index * sequence + token) * heads + head;
                let biased_step = time_step[group] + time_step_bias[head];
                let step = if biased_step > 20.0 {
                    biased_step
                } else {
                    biased_step.exp().ln_1p()
                };
                let dt = step.max(time_step_floor);
                let transition = (-transition_log[head].exp() * dt).exp();
                let vector_base = group * state_dimensions;
                for dimension in 0..head_dimensions {
                    let value_index = group * head_dimensions + dimension;
                    let state_base =
                        (batch_index * heads + head) * head_dimensions * state_dimensions
                            + dimension * state_dimensions;
                    let value = values[value_index];
                    let mut projected = 0.0f32;
                    for state_dimension in 0..state_dimensions {
                        let state_index = state_base + state_dimension;
                        state[state_index] = state[state_index] * transition
                            + dt * input_state[vector_base + state_dimension] * value;
                        projected +=
                            state[state_index] * output_state[vector_base + state_dimension];
                    }
                    output[value_index] = projected + value * skip[head];
                }
            }
        }
    }
    Ok((state, output))
}

/// Deterministic host reference for the gated-delta recurrence.
///
/// Query, key, and value use flattened `[batch, sequence, heads, dimensions]`
/// storage. Decay is either `[batch, sequence, heads]` or the same vector
/// shape as query/key. Returned state is `[batch, heads, key_dim, value_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn reference_gated_delta_scan(
    batch: usize,
    sequence: usize,
    heads: usize,
    key_dim: usize,
    value_dim: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    log_decay: &[f32],
    vector_decay: bool,
    beta: &[f32],
    initial_state: Option<&[f32]>,
) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let key_values = batch * sequence * heads * key_dim;
    let values = batch * sequence * heads * value_dim;
    let groups = batch * sequence * heads;
    let state_values = batch * heads * key_dim * value_dim;
    if query.len() != key_values
        || key.len() != key_values
        || value.len() != values
        || beta.len() != groups
        || log_decay.len() != if vector_decay { key_values } else { groups }
        || initial_state.is_some_and(|state| state.len() != state_values)
    {
        return Err(Error::backend("invalid gated-delta reference geometry"));
    }
    let mut state = initial_state.map_or_else(|| vec![0.0; state_values], <[f32]>::to_vec);
    let mut output = vec![0.0; values];
    for batch_index in 0..batch {
        for token in 0..sequence {
            for head in 0..heads {
                let group = (batch_index * sequence + token) * heads + head;
                let state_group = (batch_index * heads + head) * key_dim * value_dim;
                for value_index in 0..value_dim {
                    let mut memory = 0.0f32;
                    for key_index in 0..key_dim {
                        let vector_index = group * key_dim + key_index;
                        let decay = if vector_decay {
                            log_decay[vector_index]
                        } else {
                            log_decay[group]
                        }
                        .exp();
                        let state_index = state_group + key_index * value_dim + value_index;
                        state[state_index] *= decay;
                        memory += state[state_index] * key[vector_index];
                    }
                    let value_index_flat = group * value_dim + value_index;
                    let delta = (value[value_index_flat] - memory) * beta[group];
                    let mut accumulated = 0.0f32;
                    for key_index in 0..key_dim {
                        let vector_index = group * key_dim + key_index;
                        let state_index = state_group + key_index * value_dim + value_index;
                        state[state_index] += key[vector_index] * delta;
                        accumulated += state[state_index] * query[vector_index];
                    }
                    output[value_index_flat] = accumulated;
                }
            }
        }
    }
    Ok((state, output))
}

#[cfg(test)]
mod gated_delta_reference_tests {
    use super::reference_gated_delta_scan;

    #[test]
    fn chunked_continuation_matches_one_scan() {
        let query = [0.5, -0.25, 0.1, 0.2, -0.4, 0.8];
        let key = [0.3, 0.4, -0.2, 0.7, 0.6, -0.1];
        let value = [1.0, -0.5, 0.25, 0.75, -0.3, 0.9];
        let decay = [-0.2, -0.1, -0.4, -0.3, -0.5, -0.25];
        let beta = [0.8, 0.6, 0.4];
        let (expected_state, expected) = reference_gated_delta_scan(
            1, 3, 1, 2, 2, &query, &key, &value, &decay, true, &beta, None,
        )
        .unwrap();
        let (state, mut actual) = reference_gated_delta_scan(
            1,
            2,
            1,
            2,
            2,
            &query[..4],
            &key[..4],
            &value[..4],
            &decay[..4],
            true,
            &beta[..2],
            None,
        )
        .unwrap();
        let (actual_state, tail) = reference_gated_delta_scan(
            1,
            1,
            1,
            2,
            2,
            &query[4..],
            &key[4..],
            &value[4..],
            &decay[4..],
            true,
            &beta[2..],
            Some(&state),
        )
        .unwrap();
        actual.extend(tail);
        assert!(expected
            .iter()
            .zip(actual)
            .all(|(left, right)| (left - right).abs() < 1e-6));
        assert!(expected_state
            .iter()
            .zip(actual_state)
            .all(|(left, right)| (left - right).abs() < 1e-6));
    }
}

#[cfg(test)]
mod selective_state_space_reference_tests {
    use super::reference_selective_state_space_scan;

    #[test]
    fn continuation_matches_one_scan() {
        let values = [0.2, -0.4, 0.8, 0.5, -0.3, 0.7];
        let input_state = [0.1, 0.3, -0.2, 0.4, 0.6, -0.5];
        let output_state = [0.7, -0.1, 0.2, 0.5, -0.4, 0.9];
        let time_step = [-0.3, 0.1, -0.2];
        let bias = [0.05];
        let transition = [-0.4];
        let skip = [0.25];
        let (expected_state, expected) = reference_selective_state_space_scan(
            1,
            3,
            1,
            2,
            2,
            &values,
            &input_state,
            &output_state,
            &time_step,
            &bias,
            &transition,
            &skip,
            0.001,
            None,
        )
        .unwrap();
        let (state, mut actual) = reference_selective_state_space_scan(
            1,
            2,
            1,
            2,
            2,
            &values[..4],
            &input_state[..4],
            &output_state[..4],
            &time_step[..2],
            &bias,
            &transition,
            &skip,
            0.001,
            None,
        )
        .unwrap();
        let (actual_state, tail) = reference_selective_state_space_scan(
            1,
            1,
            1,
            2,
            2,
            &values[4..],
            &input_state[4..],
            &output_state[4..],
            &time_step[2..],
            &bias,
            &transition,
            &skip,
            0.001,
            Some(&state),
        )
        .unwrap();
        actual.extend(tail);
        assert!(expected
            .iter()
            .zip(actual)
            .all(|(left, right)| (left - right).abs() < 1e-6));
        assert!(expected_state
            .iter()
            .zip(actual_state)
            .all(|(left, right)| (left - right).abs() < 1e-6));
    }
}

/// Opaque identity of a tensor execution context within one backend's namespace.
/// Equal keys certify compatible device placement and execution arithmetic for
/// reusing immutable tensors. Keys must not be recycled while tensors survive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorContextKey([u64; 3]);

impl TensorContextKey {
    /// Constructs a backend-defined device/executor identity without native handles.
    pub const fn new(parts: [u64; 3]) -> Self {
        Self(parts)
    }
}

/// A backend's reusable description of a pure, fixed-shape tensor region.
///
/// Replay binds fresh inputs and produces lazy outputs in the original order.
/// The description carries no session state and performs no submission.
pub trait FixedShapeReplay<T: Tensor>: Debug + Send + Sync {
    /// Applies the region, or declines if the inputs or context are incompatible.
    fn apply(&self, inputs: &[&T], context: &T::Context) -> Result<Option<Vec<T>>, Error>;
}

/// RAII guard for an invocation's scalar-order projection selection.
#[must_use]
pub struct ScalarProjectionScope(Option<Box<dyn FnOnce()>>);

impl ScalarProjectionScope {
    /// Retains thread-local cleanup until the caller finishes building the invocation.
    pub fn new(restore: impl FnOnce() + 'static) -> Self {
        Self(Some(Box::new(restore)))
    }
}

impl Debug for ScalarProjectionScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScalarProjectionScope")
            .finish_non_exhaustive()
    }
}

impl Drop for ScalarProjectionScope {
    fn drop(&mut self) {
        if let Some(restore) = self.0.take() {
            restore();
        }
    }
}

/// Opaque tensor handle and the neural operations required by shared oi-kit-inference
/// architectures.
///
/// Implementations must preserve backend-native execution semantics. None of
/// these operations imply host materialization or synchronization.
pub trait Tensor: Clone + Debug + Sized + 'static {
    /// Backend execution context, such as a stream or command queue.
    type Context: ?Sized;

    /// Requests single-token reduction order for the projections and attention
    /// products of a multi-row causal append. A backend may decline. The scope
    /// selects operators for this invocation and does not own session state.
    fn scope_scalar_projections(
        _context: &Self::Context,
        _rows: i32,
    ) -> Option<ScalarProjectionScope> {
        None
    }

    /// Reports whether this context supports recording fixed-shape regions.
    fn supports_fixed_shape_replay(_context: &Self::Context) -> bool {
        false
    }

    /// Records a pure region delimited by explicit input and output tensors.
    ///
    /// Every changing value, including parameter bindings and state, must be an
    /// input. Any state replacement remains the caller's responsibility. Recording
    /// must not evaluate tensors or retain their backing storage, except for
    /// bounded immutable constants. An unsupported region returns `None`.
    fn record_fixed_shape_replay(
        _inputs: &[&Self],
        _outputs: &[&Self],
        _context: &Self::Context,
    ) -> Result<Option<std::sync::Arc<dyn FixedShapeReplay<Self>>>, Error> {
        Ok(None)
    }

    /// Certifies a stable context identity for immutable derived-value reuse.
    /// The default declines caching. This observation must not evaluate, submit
    /// or synchronize work. Contexts with mutable execution arithmetic must
    /// change their key when that arithmetic changes or return `None`.
    fn immutable_context_key(_context: &Self::Context) -> Result<Option<TensorContextKey>, Error> {
        Ok(None)
    }

    /// Logical tensor shape maintained without materializing tensor values.
    fn shape(&self) -> &[i32];

    /// Side-effect-free physical scalar facts, when supplied by the backend.
    /// Exact integer state readers reject unknown or floating representations.
    fn element_type(&self) -> Option<TensorElementType> {
        None
    }

    /// Inspects existing tensor backing metadata without allocation of tensors,
    /// evaluation, synchronization, or state changes. Host metadata may use
    /// space proportional to `values.len()`. Backing identities are meaningful
    /// only within the returned survey; no tensor or storage lease is retained.
    /// The default reports unavailable facts for every supplied value.
    fn inspect_storage(values: &[&Self]) -> Result<tensor_storage::TensorStorageSurvey, Error> {
        Ok(tensor_storage::TensorStorageSurvey::unavailable(
            values.len(),
        ))
    }

    /// Explicitly casts a floating tensor to F16, BF16, F32 or F64. Integer
    /// input/output is rejected; exact identity buffers use integer mechanisms.
    fn cast_float(
        &self,
        element: TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (element, context);
        Err(Error::backend(
            "floating cast is not implemented by this tensor backend",
        ))
    }

    /// Returns one logical dimension.
    fn dim(&self, axis: usize) -> i32 {
        self.shape()[axis]
    }

    /// Publishes an already-completed parameter replacement.
    ///
    /// Parameter transaction drivers use this infallible publication hook after
    /// validating and preparing all replacements. Backends may revoke derived
    /// parameter storage before replacing the handle; ordinary tensor clones and
    /// read-only parameter inspection do not invalidate that storage.
    fn publish_parameter(&mut self, replacement: &Self) {
        *self = replacement.clone();
    }

    /// Allocates an unloaded floating-point parameter tensor.
    fn unloaded_f32(shape: &[i32], context: &Self::Context) -> Result<Self, Error>;
    /// Allocates an unloaded signed 32-bit integer parameter tensor.
    fn unloaded_i32(shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        let _ = (shape, context);
        Err(Error::backend(
            "I32 parameter allocation is not implemented by this backend",
        ))
    }
    /// Allocates an unloaded signed 64-bit checkpoint buffer, preserving its
    /// integer representation through ordinary parameter binding.
    fn unloaded_i64(shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        let _ = (shape, context);
        Err(Error::backend(
            "I64 parameter allocation is not implemented by this backend",
        ))
    }
    /// Creates a floating-point tensor from host initialization data.
    fn from_f32_slice(
        values: &[f32],
        shape: &[i32],
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Initializes a row-major F32 tensor through a zero-filled host slice.
    /// Backends with host-writable tensor storage can initialize the result in place.
    fn init_f32(
        shape: &[i32],
        context: &Self::Context,
        initialize: impl FnOnce(&mut [f32]),
    ) -> Result<Self, Error> {
        let elements = shape
            .iter()
            .try_fold(1usize, |count, &dim| {
                usize::try_from(dim)
                    .ok()
                    .and_then(|dim| count.checked_mul(dim))
            })
            .ok_or_else(|| Error::backend("invalid or overflowing F32 tensor shape"))?;
        let mut values = Vec::new();
        values.try_reserve_exact(elements)?;
        values.resize(elements, 0.0);
        initialize(&mut values);
        Self::from_f32_slice(&values, shape, context)
    }
    /// Creates a signed 32-bit integer tensor from host initialization data.
    fn from_i32_slice(
        values: &[i32],
        shape: &[i32],
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (values, shape, context);
        Err(Error::backend(
            "I32 tensor construction is not implemented by this backend",
        ))
    }
    /// Explicitly materializes floating-point tensor values on the host.
    fn to_f32_vec(&self, context: &Self::Context) -> Result<Vec<f32>, Error> {
        let _ = context;
        Err(Error::backend(
            "F32 host materialization is not implemented by this backend",
        ))
    }
    /// Reads logical row-major FP32 values for the duration of a host operation.
    /// Backends with host-readable storage can lend a contiguous buffer.
    fn with_f32_values<R>(
        &self,
        context: &Self::Context,
        read: impl FnOnce(&[f32]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        read(&self.to_f32_vec(context)?)
    }
    /// Explicitly materializes signed 32-bit integer tensor values on the host.
    fn to_i32_vec(&self, context: &Self::Context) -> Result<Vec<i32>, Error> {
        let _ = context;
        Err(Error::backend(
            "I32 host materialization is not implemented by this backend",
        ))
    }
    /// Creates a floating-point tensor filled with one scalar.
    fn full_f32(value: f32, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        let _ = (value, shape, context);
        Err(Error::backend(
            "filled tensor construction is not implemented by this backend",
        ))
    }
    /// Allocates zeros directly in the requested floating precision.
    fn zeros_float(
        shape: &[i32],
        element: TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        if element == TensorElementType::F32 {
            return Self::full_f32(0.0, shape, context);
        }
        Err(Error::backend(
            "zero allocation for this floating precision is unavailable",
        ))
    }

    /// Creates a signed 32-bit integer tensor filled with one scalar.
    fn full_i32(value: i32, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        let _ = (value, shape, context);
        Err(Error::backend(
            "filled I32 tensor construction is not implemented by this backend",
        ))
    }
    /// Elementwise addition.
    fn add(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise subtraction.
    fn subtract(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise multiplication.
    fn multiply(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise multiplication by a floating-point scalar, rounding the result
    /// to the input type for floating inputs.
    fn multiply_scalar(&self, rhs: f32, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise division.
    fn divide(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise square.
    fn square(&self, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise absolute value, preserving the input floating type.
    fn abs(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "absolute value is not implemented by this tensor backend",
        ))
    }
    /// Elementwise sign (-1, 0, 1); both signed zeros map to zero.
    fn sign(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "sign is not implemented by this tensor backend",
        ))
    }
    /// Elementwise square root, preserving the input floating type.
    fn sqrt(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "square root is not implemented by this tensor backend",
        ))
    }
    /// Elementwise reciprocal square root, preserving the input floating type.
    /// The default uses the reported floating type for the scalar numerator
    /// so the division has matching operand types.
    fn reciprocal_sqrt(&self, context: &Self::Context) -> Result<Self, Error> {
        use TensorElementType::{Bf16, F16, F64};

        let one = Self::from_f32_slice(&[1.], &[], context)?;
        let one = match self.element_type() {
            Some(element @ (F16 | Bf16 | F64)) => one.cast_float(element, context)?,
            _ => one,
        };
        one.divide(&self.sqrt(context)?, context)
    }
    /// Elementwise hyperbolic tangent.
    fn tanh(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "tanh is not implemented by this tensor backend",
        ))
    }
    /// Rejects non-floating inputs and non-finite values. A backend may retain
    /// a device assertion with the submission; it must fail before successful
    /// completion and before publishing results from that submission.
    fn require_finite(&self, context: &Self::Context) -> Result<(), Error> {
        let _ = context;
        Err(Error::backend(
            "finite-value admission is not implemented by this tensor backend",
        ))
    }
    /// Rounds finite floating values to nearest integers, choosing the even
    /// integer at a tie, and returns I32 without changing shape. Rounded values
    /// outside I32 fail. Deferred admission must sanitize invalid values before
    /// native conversion and fail the owning submission before publication.
    fn round_to_i32(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "checked I32 rounding is not implemented by this tensor backend",
        ))
    }
    /// Elementwise natural logarithm of one plus the input, preserving its
    /// floating representation. Values near zero avoid the rounding of `1+x`.
    fn log1p(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "log1p is not implemented by this tensor backend",
        ))
    }
    /// Elementwise maximum with a scalar, preserving a floating input type.
    fn maximum_scalar(&self, rhs: f32, context: &Self::Context) -> Result<Self, Error>;
    /// Elementwise maximum with one signed integer while preserving an
    /// integral input representation.
    fn maximum_i32(&self, rhs: i32, context: &Self::Context) -> Result<Self, Error> {
        self.maximum_scalar(rhs as f32, context)
    }
    /// Elementwise clamp using backend tensor bounds that may be scalar or broadcastable.
    fn clip(&self, minimum: &Self, maximum: &Self, context: &Self::Context) -> Result<Self, Error> {
        let _ = (minimum, maximum, context);
        Err(Error::backend(
            "clip is not implemented by this tensor backend",
        ))
    }

    /// Soft-caps a score block before adding the visibility mask and normalizing each row.
    fn capped_attention_probabilities(
        &self,
        mask: &Self,
        softcap: f32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::capped_attention_probabilities(self, mask, softcap, context)
    }

    /// Softmax over one axis.
    fn softmax_axis(
        &self,
        axis: i32,
        precise: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (axis, precise, context);
        Err(Error::backend(
            "softmax is not implemented by this tensor backend",
        ))
    }

    /// Reshapes without changing logical element order.
    fn reshape(&self, shape: &[i32], context: &Self::Context) -> Result<Self, Error>;
    /// Broadcasts to a compatible target shape.
    fn broadcast_to(&self, shape: &[i32], context: &Self::Context) -> Result<Self, Error> {
        let _ = (shape, context);
        Err(Error::backend(
            "broadcasting is not implemented by this tensor backend",
        ))
    }
    /// Permutes axes.
    fn transpose_axes(&self, axes: &[i32], context: &Self::Context) -> Result<Self, Error>;
    /// Swaps two axes.
    fn swap_axes(&self, left: i32, right: i32, context: &Self::Context) -> Result<Self, Error>;
    /// Reverses the axes of a rank-two tensor.
    fn transpose(&self, context: &Self::Context) -> Result<Self, Error>;
    /// Inserts one unit dimension.
    fn expand_dims(&self, axis: i32, context: &Self::Context) -> Result<Self, Error>;
    /// Removes unit dimensions.
    fn squeeze_axes(&self, axes: &[i32], context: &Self::Context) -> Result<Self, Error>;
    /// Creates a tensor view using backend-neutral axis indexes.
    fn index(&self, indexes: &[Index], context: &Self::Context) -> Result<Self, Error>;
    /// Reverses the order of elements along the final axis of a nonscalar tensor.
    fn reverse_last_axis(&self, context: &Self::Context) -> Result<Self, Error> {
        let &length = self
            .shape()
            .last()
            .ok_or_else(|| Error::backend("cannot reverse a scalar"))?;
        if length <= 1 {
            return Ok(self.clone());
        }
        let mut indices = Vec::new();
        indices.try_reserve_exact(length as usize)?;
        indices.extend((0..length).rev());
        self.take_axis(
            &Self::from_i32_slice(&indices, &[length], context)?,
            -1,
            context,
        )
    }
    /// Bounds retained storage by this tensor's logical payload plus bounded
    /// backend allocation overhead, preserving shape, dtype and values. Unlike
    /// a view or clone, it cannot retain storage proportional to a larger source.
    /// Evaluation may remain deferred; the execution owner completes retained
    /// state at publication boundaries.
    fn compact(&self, context: &Self::Context) -> Result<Self, Error>;
    /// Takes rows along one axis using a backend index tensor.
    /// Indices outside the supported axis domain must fail; deferred validation must prevent the
    /// native gather from reading outside its source while work is pending.
    fn take_axis(&self, indexes: &Self, axis: i32, context: &Self::Context) -> Result<Self, Error>;
    /// Selects rows from paired tables with a common leading extent. For pair
    /// `i`, both tables gather on axis zero using `indexes[i]`. The result
    /// retains each table's trailing dimensions and the usual gather bounds.
    fn gather_paired_rows(
        tables: &[(&Self, &Self)],
        indexes: &Self,
        context: &Self::Context,
    ) -> Result<Vec<(Self, Self)>, Error> {
        codebooks::paired_row_extent(tables, indexes)?;
        tables
            .iter()
            .enumerate()
            .map(|(i, (left, right))| {
                let ids = indexes.index(&[Index::At(i as i32)], context)?;
                Ok((
                    left.take_axis(&ids, 0, context)?,
                    right.take_axis(&ids, 0, context)?,
                ))
            })
            .collect()
    }
    /// Extracts complete windows from each row of a nonempty `[batch,samples]`
    /// matrix. Frame `f` starts at `f * step`. The output is
    /// `[batch,frames,width]` and retains the input element type.
    fn frame_1d(&self, width: i32, step: i32, context: &Self::Context) -> Result<Self, Error> {
        let [_, frames, _] = operation_geometry::frame_shape_1d(self.shape(), width, step)?;
        let mut starts = Vec::new();
        starts.try_reserve_exact(frames as usize)?;
        starts.extend((0..frames).map(|frame| frame * step));
        let mut taps = Vec::new();
        taps.try_reserve_exact(width as usize)?;
        taps.extend(0..width);
        let indices = Self::from_i32_slice(&starts, &[frames, 1], context)?
            .add(&Self::from_i32_slice(&taps, &[1, width], context)?, context)?;
        self.take_axis(&indices, 1, context)
    }
    /// Selects `count` entries along the final axis, ordered by descending score
    /// and then ascending original index. Inputs must be finite floating values;
    /// returns selected values and I32 indices with the same leading dimensions.
    fn ranked_topk(&self, count: i32, context: &Self::Context) -> Result<(Self, Self), Error> {
        let _ = (count, context);
        Err(Error::backend(
            "ranked final-axis selection is not implemented by this backend",
        ))
    }
    /// Writes values at unique, nonnegative final-axis indices. Leading shapes
    /// must match; indices and values have the same shape. I32/I64 indices are
    /// validated before narrowing or native access. Duplicate or out-of-range
    /// indices fail, possibly at completion, without unchecked native indexing.
    /// Values are converted to the destination's physical representation.
    fn scatter_last_axis(
        &self,
        indices: &Self,
        values: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (indices, values, context);
        Err(Error::backend(
            "strict final-axis scatter is not implemented by this backend",
        ))
    }
    /// Whether both optional row ranking and validated index compaction are
    /// available in this execution context. This query does not evaluate tensors.
    fn supports_row_selection(context: &Self::Context) -> bool {
        let _ = context;
        false
    }
    /// Optional bounded device selection: this rank-one F32 score tensor ranks
    /// the rows of an I32 matrix. Returns up to `count` scores/rows in descending
    /// score order, breaking ties by original row index. Nonfinite scores fail,
    /// possibly at submission completion. `None` requests a portable fallback.
    fn topk_rows(
        &self,
        rows: &Self,
        count: i32,
        context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        let _ = (rows, count, context);
        Ok(None)
    }
    /// Optional device compaction of an I32 matrix of ascending index rows.
    /// Every row must be strictly increasing with values in `[0, upper)`;
    /// values must also be globally unique. Returns a sorted rank-one tensor.
    /// Validation may be deferred until submission completion. `None` requests
    /// a portable fallback; invalid values must never cause an unchecked gather.
    fn sorted_unique_indices(
        &self,
        upper: i32,
        context: &Self::Context,
    ) -> Result<Option<Self>, Error> {
        let _ = (upper, context);
        Ok(None)
    }
    /// Creates a zero tensor with the same shape and physical dtype.
    fn zeros_like(&self, context: &Self::Context) -> Result<Self, Error> {
        let _ = context;
        Err(Error::backend(
            "dtype-preserving zero allocation is not implemented by this tensor backend",
        ))
    }
    /// Boolean matrix with one row per length and one column per key.
    /// Entry (row, column) is true exactly when the column is below that row's length.
    fn prefix_mask(lengths: &[i32], keys: i32, context: &Self::Context) -> Result<Self, Error> {
        let rows = i32::try_from(lengths.len()).map_err(Error::backend)?;
        let width = usize::try_from(keys).map_err(Error::backend)?;
        let count = lengths
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::backend("prefix mask extent overflows"))?;
        let mut values = Vec::new();
        values.try_reserve_exact(count)?;
        for &length in lengths {
            let start = values.len();
            values.resize(start + length.clamp(0, keys) as usize, 1);
            values.resize(start + width, 0);
        }
        Self::from_i32_slice(&values, &[rows, keys], context)?.equal_i32(1, context)
    }

    /// Compares every element with one signed integer scalar.
    fn equal_i32(&self, value: i32, context: &Self::Context) -> Result<Self, Error> {
        let _ = (value, context);
        Err(Error::backend(
            "integer scalar comparison is not implemented by this tensor backend",
        ))
    }
    /// Elementwise logical disjunction over two boolean tensors.
    fn logical_or(&self, rhs: &Self, context: &Self::Context) -> Result<Self, Error> {
        let _ = (rhs, context);
        Err(Error::backend(
            "logical disjunction is not implemented by this tensor backend",
        ))
    }
    /// Selects elements from two broadcast-compatible tensors using a boolean condition.
    fn where_condition(
        condition: &Self,
        when_true: &Self,
        when_false: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (condition, when_true, when_false, context);
        Err(Error::backend(
            "conditional selection is not implemented by this tensor backend",
        ))
    }
    /// Scatters source rows into the true entries of a boolean mask.
    fn masked_scatter(
        &self,
        mask: &Self,
        source: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (mask, source, context);
        Err(Error::backend(
            "masked scatter is not implemented by this tensor backend",
        ))
    }

    /// Applies rotary positions using caller-supplied reciprocal frequencies.
    fn rope_with_frequencies(
        &self,
        dimensions: i32,
        traditional: bool,
        offset: i32,
        frequencies: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (dimensions, traditional, offset, frequencies, context);
        Err(Error::backend(
            "explicit-frequency rotary positions are not implemented by this tensor backend",
        ))
    }

    /// Concatenates tensors along an axis.
    fn concatenate(values: &[Self], axis: i32, context: &Self::Context) -> Result<Self, Error>;
    /// Stacks tensors along a new axis.
    fn stack(values: &[Self], axis: i32, context: &Self::Context) -> Result<Self, Error>;
    /// Resamples an F32 [height, width, channels] table with a half-pixel
    /// antialiased bilinear filter and normalized weights at the borders.
    fn resize_bilinear_antialiased(
        &self,
        height: i32,
        width: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        multimodal::resize_bilinear_antialiased(self, height, width, context)
    }

    /// Matrix multiplication.
    fn matmul(lhs: &Self, rhs: &Self, context: &Self::Context) -> Result<Self, Error>;

    /// Projects inputs through a weight matrix. Transposed weights have one
    /// row per output. Backends can preserve the reduction of the declared
    /// weight orientation independently of the number of input rows.
    fn linear_projection(
        input: &Self,
        weight: &Self,
        transpose_weights: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        if transpose_weights {
            Self::matmul(input, &weight.transpose(context)?, context)
        } else {
            Self::matmul(input, weight, context)
        }
    }

    /// Multiplies floating operands in the declared compute type and casts the result
    /// before returning it to the requested execution context.
    fn matmul_cast(
        lhs: &Self,
        rhs: &Self,
        compute: TensorElementType,
        output: TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let lhs = lhs.cast_float(compute, context)?;
        let rhs = rhs.cast_float(compute, context)?;
        Self::matmul(&lhs, &rhs, context)?.cast_float(output, context)
    }
    /// Attends with shared F32 queries and position-specific keys and values.
    /// Queries have shape `[1, 1, queries, width]` and the key/value bank has
    /// shape `[batch, positions, entries, width]`. Scores apply the supplied
    /// scale before four-lane FP32 softmax. Backends can keep all three
    /// reductions in one execution context.
    fn shared_query_f32_attention(
        queries: &Self,
        key_values: &Self,
        scale: f32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let scores = Self::matmul(queries, &key_values.swap_axes(-1, -2, context)?, context)?;
        arithmetic::apply_shared_query_f32_attention(&scores, key_values, scale, context)
    }

    /// Certifies that the selected row-mixing arithmetic stays lazy on-device.
    /// Used when the surrounding span binds the query and live bank explicitly.
    fn supports_row_mix_replay(
        _arithmetic: arithmetic::RowMixArithmetic,
        _query_count: i32,
        _entries: i32,
        _width: i32,
        _context: &Self::Context,
    ) -> bool {
        false
    }

    /// Mixes a position-local F32 bank with the ordered row products and softmax.
    fn ordered_f32_row_mix(
        values: &Self,
        queries: &Self,
        query_count: i32,
        scale: f32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::ordered_f32::mix_rows(values, queries, query_count, scale, context)
    }

    /// Evaluates the selected scalar FP32 activation with explicit rounding.
    fn scalar_f32_activation(
        input: &Self,
        activation: arithmetic::ScalarF32Activation,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        activation.apply(input, context)
    }

    /// Multiplies FP32 values by the separate, rounded FP32 sigmoid of logits.
    fn ordered_f32_sigmoid_product(
        logits: &Self,
        values: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::ordered_f32::sigmoid_product(logits, values, context)
    }

    /// Applies validated FP32 SwiGLU softcaps using rounded reciprocal scales.
    fn ordered_f32_softcapped_silu(
        gate: &Self,
        up: &Self,
        gate_cap: f32,
        up_cap: f32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::ordered_f32::softcapped_silu(gate, up, gate_cap, up_cap, context)
    }

    /// Sums FP32 rows using the ordered block and tail reduction.
    fn ordered_f32_sum_last(input: &Self, context: &Self::Context) -> Result<Self, Error> {
        arithmetic::ordered_f32::sum_last(input, context)
    }

    /// Widens inputs and optional broadcast gain to FP32, clips the gained row
    /// using the declared reduction order, then rounds once to the output type.
    fn ordered_f32_l2_clip(
        input: &Self,
        gain: Option<&Self>,
        threshold: f32,
        epsilon: f32,
        arithmetic: L2ClipArithmetic,
        output: TensorElementType,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::ordered_f32::l2_clip(
            input, gain, threshold, epsilon, arithmetic, output, context,
        )
    }

    /// Reduction sum.
    fn sum_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Reduction mean.
    fn mean_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let width = value
            .shape()
            .get(if axis < 0 {
                usize::try_from(value.shape().len() as i32 + axis).unwrap_or(usize::MAX)
            } else {
                usize::try_from(axis).unwrap_or(usize::MAX)
            })
            .copied()
            .ok_or_else(|| Error::backend(format!("mean axis {axis} is out of range")))?;
        Self::sum_axis(value, axis, keep_dims, context)?
            .multiply_scalar(1.0 / width as f32, context)
    }
    /// Reduction argmin with exact nonnegative I32 indices. Axis extents use
    /// I32 geometry, so every selected index is representable without a
    /// floating-point conversion.
    fn argmin_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Forward real FFT of a nonempty F32 tensor, returning separate F32 real
    /// and imaginary components. The selected axis must have exactly `length`
    /// samples; each output has `length / 2 + 1` bins along that axis.
    /// Uses backward normalization (the forward transform is unnormalized).
    fn rfft(&self, length: i32, axis: i32, context: &Self::Context) -> Result<(Self, Self), Error> {
        let _ = (length, axis, context);
        Err(Error::backend(
            "forward real FFT is not implemented by this tensor backend",
        ))
    }
    /// The same unnormalized one-sided F32 real FFT, explicitly executed using
    /// host F32 arithmetic. Inputs and Cartesian outputs may cross devices;
    /// backends retain transfers and host work through native completion.
    /// This is a distinct mechanism, not a claim that accelerator FFT rounding
    /// matches the host implementation.
    fn host_rfft(
        &self,
        length: i32,
        axis: i32,
        context: &Self::Context,
    ) -> Result<(Self, Self), Error> {
        let _ = (length, axis, context);
        Err(Error::backend(
            "host F32 real FFT is not implemented by this tensor backend",
        ))
    }
    /// Inverse real FFT of a one-sided Hermitian spectrum represented by
    /// matching F32 real and imaginary tensors. The selected axis has exactly
    /// `length / 2 + 1` bins; the F32 output has `length` samples there.
    /// Uses backward normalization (division by `length`). Imaginary DC and,
    /// for even lengths, imaginary Nyquist values do not contribute.
    fn irfft(
        real: &Self,
        imaginary: &Self,
        length: i32,
        axis: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (real, imaginary, length, axis, context);
        Err(Error::backend(
            "inverse real FFT is not implemented by this tensor backend",
        ))
    }
    /// Optional F32 windowed overlap-add of `[batch, taps, frames]` samples
    /// with a `[1, taps, 1]` window. For each output sample, sum the rounded
    /// frame/window products in increasing frame order, with zero padding.
    /// When constrained, first bound the frame value below by `-window` and
    /// then above by `window` at that tap.
    /// Return the untrimmed sums `[batch, samples, 1]` and the corresponding
    /// squared-window sums `[1, samples, 1]`, where `samples = (frames-1)*hop+taps`.
    fn try_windowed_overlap_add(
        &self,
        _window: &Self,
        _hop: i32,
        _constrain: bool,
        _context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        Ok(None)
    }

    /// Elementwise sine and cosine of F32 radians, preserving shape and F32 dtype.
    fn sin_cos(&self, context: &Self::Context) -> Result<(Self, Self), Error> {
        let _ = context;
        Err(Error::backend(
            "sine/cosine is not implemented by this tensor backend",
        ))
    }
    /// Pads a tensor.
    fn pad(
        value: &Self,
        widths: &[(i32, i32)],
        mode: PadMode,
        context: &Self::Context,
    ) -> Result<Self, Error>;

    /// Optional native depthwise FP32 reduction for validated padded input and taps.
    fn try_depthwise_f32_sum(
        _input: &Self,
        _weight: &Self,
        _tokens: i32,
        _dilation: i32,
        _reduction: arithmetic::DepthwiseTapReduction,
        _context: &Self::Context,
    ) -> Result<Option<Self>, Error> {
        Ok(None)
    }

    /// Optional single-row residual depthwise filter with a validated FP32 history.
    /// Both results are fresh logical values. The previous history remains readable.
    fn try_residual_depthwise_step(
        input: &Self,
        history: &Self,
        filter: &arithmetic::ResidualDepthwiseFilter<'_, Self>,
        context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        Self::try_residual_depthwise_block(input, Some(history), filter, context)
    }

    /// Optional residual depthwise filter over a validated nonempty input block.
    /// Missing history supplies zero rows. The replacement history contains the
    /// last `taps - 1` FP32 input rows, prefixed with older history if needed.
    fn try_residual_depthwise_block(
        _input: &Self,
        _history: Option<&Self>,
        _filter: &arithmetic::ResidualDepthwiseFilter<'_, Self>,
        _context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        Ok(None)
    }

    /// Optional single-token gated causal depthwise convolution with existing
    /// history, unit dilation, no bias, and identity activation.
    ///
    /// `projected` contains three equal, component-major segments in the order
    /// input gate, output gate, value. Multiply the input gate by the value in
    /// input precision, append it to the history, and apply the checkpoint
    /// kernel using [`ConvolutionArithmetic::FourLaneFloat32Affine`]. Round the
    /// convolution to input precision before multiplying by the output gate.
    /// The kernel shape is `[channels, 1, taps]` and the history shape is
    /// `[batch, taps - 1, channels]`. Return the output shaped
    /// `[batch, 1, channels]` and replacement history without mutating
    /// the input history. `None` requests the portable fallback.
    fn gated_causal_depthwise_step(
        _projected: &Self,
        _history: &Self,
        _weight: &Self,
        _context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        Ok(None)
    }

    /// Optional multi-token version of [`Self::gated_causal_depthwise_step`].
    ///
    /// Accepts `[batch, rows, 3 * channels]` with at least two rows and returns
    /// `[batch, rows, channels]` and replacement history. Absent history is
    /// treated as `taps - 1` zero rows. The replacement is the last `taps - 1`
    /// rows of the prior history followed by the rounded input-gated values.
    /// Arithmetic, layout and fallback follow the single-token contract.
    fn gated_causal_depthwise_block(
        _projected: &Self,
        _history: Option<&Self>,
        _weight: &Self,
        _context: &Self::Context,
    ) -> Result<Option<(Self, Self)>, Error> {
        Ok(None)
    }

    /// One-dimensional convolution.
    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Two-dimensional convolution over canonical NHWC inputs and OHWI weights.
    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        input: &Self,
        weight: &Self,
        stride: (i32, i32),
        padding: (i32, i32),
        dilation: (i32, i32),
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (input, weight, stride, padding, dilation, groups, context);
        Err(Error::backend(
            "two-dimensional convolution is not implemented by this backend",
        ))
    }
    /// One-dimensional transposed convolution.
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        output_padding: i32,
        groups: i32,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Affine linear projection. Backends may use fused or quantized paths.
    fn linear(
        input: &Self,
        weight: &Self,
        bias: Option<&Self>,
        context: &Self::Context,
    ) -> Result<Self, Error>;

    /// Rounds both operands to binary16 and returns the dot products in FP32.
    fn linear_f16_operands(
        input: &Self,
        weight: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let round = |tensor: &Self| {
            tensor
                .cast_float(TensorElementType::F16, context)?
                .cast_float(TensorElementType::F32, context)
        };
        Self::linear(&round(input)?, &round(weight)?, None, context)
    }

    /// Projects with eight FP16 lanes, computing each update in FP32 before
    /// rounding the lane to binary16.
    fn linear_f16_accumulation(
        input: &Self,
        weight: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        arithmetic::linear_binary16_lanes(input, weight, context, |x, y, lanes, context| {
            lanes
                .add(&x.multiply(y, context)?, context)?
                .cast_float(TensorElementType::F16, context)?
                .cast_float(TensorElementType::F32, context)
        })
    }

    /// Projects with eight FP16 lanes using one fused FP16 rounding per
    /// update. The final lane reduction uses pairwise FP32 additions.
    fn linear_f16_fused_accumulation(
        input: &Self,
        weight: &Self,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (input, weight, context);
        Err(Error::backend("fused binary16 projection is unsupported"))
    }

    /// Layer normalization.
    fn layer_norm(
        input: &Self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        epsilon: f32,
        arithmetic: LayerNormalizationArithmetic,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Gaussian error linear unit.
    fn gelu(input: &Self, context: &Self::Context) -> Result<Self, Error>;
    /// Exponential linear unit.
    fn elu(input: &Self, alpha: f32, context: &Self::Context) -> Result<Self, Error>;
    /// Rotary positional encoding.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        input: &Self,
        dimensions: i32,
        traditional: bool,
        base: f32,
        scale: f32,
        offset: i32,
        context: &Self::Context,
    ) -> Result<Self, Error>;
    /// Builds F32 cosine and sine tensors for explicit multi-axis positions.
    /// Outputs preserve the position shape prefix and replace the axis count
    /// with the validated specification's total rotary width.
    fn multi_axis_rotary_embeddings(
        position_ids: &Self,
        spec: &multimodal::MultiAxisRotarySpec,
        context: &Self::Context,
    ) -> Result<(Self, Self), Error> {
        let _ = (position_ids, spec, context);
        Err(Error::backend(
            "multi-axis rotary embeddings are not implemented by this backend",
        ))
    }
    /// Projects selected output rows and scatters them into vocabulary order.
    fn masked_output_projection(
        input: multimodal::MaskedOutputProjectionInput<'_, Self>,
        context: &Self::Context,
    ) -> Result<Self, Error> {
        let _ = (input, context);
        Err(Error::backend(
            "masked output projection is not implemented by this backend",
        ))
    }
    /// Scaled dot-product attention. Backends retain control over fusion.
    fn scaled_dot_product_attention(
        queries: &Self,
        keys: &Self,
        values: &Self,
        scale: f32,
        mask: AttentionMask<'_, Self>,
        context: &Self::Context,
    ) -> Result<Self, Error>;
}

/// One trainable parameter owned by a generic architecture module.
#[derive(Debug, Clone)]
pub struct Parameter<T> {
    spec: ParameterSpec,
    trainable: bool,
    value: T,
}

impl<T> Parameter<T> {
    /// Wraps a backend tensor as an authoritative parameter slot.
    pub fn new(spec: ParameterSpec, value: T) -> Self {
        let trainable = spec.trainable;
        Self {
            spec,
            trainable,
            value,
        }
    }
    /// Borrows the backend tensor.
    pub const fn as_ref(&self) -> &T {
        &self.value
    }
    /// Replaces the backend tensor.
    pub fn replace(&mut self, value: T) {
        self.value = value;
    }
}

impl<T: Tensor> Parameter<T> {
    /// Creates an unloaded floating-point parameter.
    pub fn unloaded(
        spec: ParameterSpec,
        shape: &[i32],
        context: &T::Context,
    ) -> Result<Self, Error> {
        Ok(Self::new(spec, T::unloaded_f32(shape, context)?))
    }

    /// Creates an unloaded signed 32-bit integer parameter.
    pub fn unloaded_i32(
        spec: ParameterSpec,
        shape: &[i32],
        context: &T::Context,
    ) -> Result<Self, Error> {
        Ok(Self::new(spec, T::unloaded_i32(shape, context)?))
    }
    /// Creates an unloaded signed 64-bit buffer without a lossy floating cast.
    pub fn unloaded_i64(
        spec: ParameterSpec,
        shape: &[i32],
        context: &T::Context,
    ) -> Result<Self, Error> {
        Ok(Self::new(spec, T::unloaded_i64(shape, context)?))
    }
}

impl<T: 'static> Parameterized<T> for Parameter<T> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>,
    {
        visitor.visit(
            ParameterMetadata::from_spec(&self.spec, self.trainable),
            &self.value,
        );
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>,
    {
        visitor.visit_mut(
            ParameterMetadata::from_spec(&self.spec, self.trainable),
            &mut self.value,
        );
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.trainable = trainable;
    }
}

impl<T: 'static, M: Parameterized<T>> Parameterized<T> for Vec<M> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>,
    {
        for module in self {
            module.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>,
    {
        for module in self {
            module.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        for module in self {
            module.set_trainable(trainable);
        }
    }
}

impl<T: 'static, M: Parameterized<T>> Parameterized<T> for Option<M> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>,
    {
        if let Some(module) = self {
            module.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>,
    {
        if let Some(module) = self {
            module.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        if let Some(module) = self {
            module.set_trainable(trainable);
        }
    }
}

/// Post-convolution activation selected by architecture policy.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ConvolutionActivation {
    /// Preserve the affine convolution output.
    Identity,
    /// Apply the sigmoid linear unit.
    Silu,
}

/// Accumulation and bias precision before a convolution's output is rounded.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ConvolutionArithmetic {
    /// Backend convolution output followed by bias in that output precision.
    Native,
    /// Four independent FP32 tap sums, leftovers added to the first sum,
    /// merged left to right before bias and one cast to input precision.
    /// The optional activation follows that cast; histories retain input precision.
    FourLaneFloat32Affine,
}

/// Activation applied after learned grouped RMS normalization.
///
/// Normalization, scaling and gating use float32 arithmetic before converting
/// the result back to the input dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGateActivation {
    /// Multiply by `gate * sigmoid(gate)`.
    Silu,
    /// Multiply by `sigmoid(gate)`.
    Sigmoid,
}

/// Explicit arithmetic boundaries for learned, output-gated RMS normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGatedNormArithmetic {
    /// Keep the normalized value and learned-scale product in FP32 until gating.
    Float32,
    /// Cast the normalized value to the input dtype before learned scaling.
    /// Scaling uses ordinary input/weight promotion, then gating promotes to FP32.
    RoundedNormalization,
}

/// Geometry and parameter identity for a causal depthwise convolution.
#[derive(Debug, Clone)]
pub struct CausalDepthwiseConvolutionSpec {
    /// Convolution and additive-bias rounding boundary.
    pub arithmetic: ConvolutionArithmetic,
    /// Spacing between consecutive kernel taps in token positions.
    pub dilation: i32,
    /// Number of independent channels.
    pub channels: i32,
    /// Causal kernel width, including the current token.
    pub kernel_size: i32,
    /// Checkpoint-facing kernel stored as `[channels, 1, kernel]`.
    pub weight: ParameterSpec,
    /// Optional per-channel affine bias.
    pub bias: Option<ParameterSpec>,
    /// Activation applied after convolution and bias.
    pub activation: ConvolutionActivation,
}

impl CausalDepthwiseConvolutionSpec {
    /// Validates positive geometry before allocating backend parameters.
    pub fn validate(&self) -> Result<(), Error> {
        if self.channels <= 0 {
            return Err(Error::backend(format!(
                "causal depthwise convolution channels must be positive, got {}",
                self.channels
            )));
        }
        if self.kernel_size <= 0 {
            return Err(Error::backend(format!(
                "causal depthwise convolution kernel size must be positive, got {}",
                self.kernel_size
            )));
        }
        self.history_len()?;
        Ok(())
    }

    /// Exact retained input history, checked before allocating parameters.
    pub fn history_len(&self) -> Result<i32, Error> {
        if self.kernel_size <= 0 || self.dilation <= 0 {
            return Err(Error::backend(
                "convolution kernel and dilation must be positive",
            ));
        }
        (self.kernel_size - 1)
            .checked_mul(self.dilation)
            // A tensor holding the history must also fit at least one input token.
            .filter(|length| *length < i32::MAX)
            .ok_or_else(|| Error::backend("causal convolution receptive field exceeds i32"))
    }
}

/// Output and exact bounded history produced by one causal convolution call.
#[derive(Debug, Clone)]
pub struct CausalDepthwiseConvolutionOutput<T> {
    /// Activated convolution output shaped like the input.
    pub output: T,
    /// Last `(kernel_size - 1) * dilation` inputs, or `None` for a width-one kernel.
    pub history: Option<T>,
}

/// Backend-neutral causal depthwise convolution.
///
/// The layer owns only parameters and equations. Callers keep the returned
/// bounded history in their runtime state realization.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct CausalDepthwiseConvolution<B: NeuralBackend> {
    #[parameter(skip)]
    arithmetic: ConvolutionArithmetic,
    /// Checkpoint-layout kernel shaped `[channels, 1, kernel]`.
    pub weight: Parameter<B::Tensor>,
    /// Optional per-channel bias.
    pub bias: Option<Parameter<B::Tensor>>,
    #[parameter(skip)]
    channels: i32,
    #[parameter(skip)]
    history_len: i32,
    #[parameter(skip)]
    dilation: i32,
    #[parameter(skip)]
    activation: ConvolutionActivation,
}

impl<B: NeuralBackend> CausalDepthwiseConvolution<B> {
    /// Creates unloaded convolution parameters.
    pub fn new(
        spec: CausalDepthwiseConvolutionSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        let history_len = spec.history_len()?;
        Ok(Self {
            arithmetic: spec.arithmetic,
            weight: Parameter::unloaded(
                spec.weight,
                &[spec.channels, 1, spec.kernel_size],
                context,
            )?,
            bias: spec
                .bias
                .map(|bias| Parameter::unloaded(bias, &[spec.channels], context))
                .transpose()?,
            channels: spec.channels,
            history_len,
            dilation: spec.dilation,
            activation: spec.activation,
        })
    }

    /// Returns the exact retained causal-history length.
    pub const fn history_len(&self) -> i32 {
        self.history_len
    }

    /// Applies the convolution and returns the replacement bounded history.
    pub fn forward(
        &self,
        input: &B::Tensor,
        history: Option<&B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<CausalDepthwiseConvolutionOutput<B::Tensor>, Error> {
        let arithmetic = self.arithmetic;
        let shape = input.shape();
        if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] != self.channels {
            return Err(Error::backend(format!(
                "causal depthwise convolution expects [batch, sequence, {}], got {shape:?}",
                self.channels
            )));
        }
        let history_len = self.history_len();
        let padded_len = shape[1]
            .checked_add(history_len)
            .ok_or_else(|| Error::backend("causal convolution padded length exceeds i32"))?;
        let padded = if history_len == 0 {
            if history.is_some() {
                return Err(Error::backend(
                    "width-one causal convolution does not accept history",
                ));
            }
            input.clone()
        } else if let Some(history) = history {
            let expected = [shape[0], history_len, self.channels];
            if history.shape() != expected {
                return Err(Error::backend(format!(
                    "causal depthwise convolution history must have shape {expected:?}, got {:?}",
                    history.shape()
                )));
            }
            B::Tensor::concatenate(&[history.clone(), input.clone()], 1, context)?
        } else {
            B::Tensor::pad(
                input,
                &[(0, 0), (history_len, 0), (0, 0)],
                PadMode::Constant,
                context,
            )?
        };
        let execution_weight = self.weight.as_ref().swap_axes(1, 2, context)?;
        let element = input.element_type();
        let (work, execution_weight) = match arithmetic {
            ConvolutionArithmetic::Native => (padded.clone(), execution_weight),
            ConvolutionArithmetic::FourLaneFloat32Affine => (
                padded.cast_float(TensorElementType::F32, context)?,
                execution_weight.cast_float(TensorElementType::F32, context)?,
            ),
        };
        let mut output = match arithmetic {
            ConvolutionArithmetic::Native => B::Tensor::conv1d(
                &work,
                &execution_weight,
                1,
                0,
                self.dilation,
                self.channels,
                context,
            )?,
            ConvolutionArithmetic::FourLaneFloat32Affine => arithmetic::depthwise_f32_sum(
                &work,
                &execution_weight,
                self.dilation,
                arithmetic::DepthwiseTapReduction::FourLane,
                context,
            )?,
        };
        if output.shape() != shape {
            return Err(Error::backend(format!(
                "causal depthwise convolution backend returned shape {:?}, expected {shape:?}",
                output.shape()
            )));
        }
        if let Some(bias) = &self.bias {
            let bias = match arithmetic {
                ConvolutionArithmetic::Native => bias.as_ref().clone(),
                ConvolutionArithmetic::FourLaneFloat32Affine => {
                    bias.as_ref().cast_float(TensorElementType::F32, context)?
                }
            };
            let bias = bias
                .reshape(&[1, 1, self.channels], context)?
                .broadcast_to(shape, context)?;
            output = output.add(&bias, context)?;
        }
        if arithmetic == ConvolutionArithmetic::FourLaneFloat32Affine {
            output = output.cast_float(
                element.ok_or_else(|| {
                    Error::backend(
                        "explicit convolution arithmetic requires a known floating input type",
                    )
                })?,
                context,
            )?;
        }
        if self.activation == ConvolutionActivation::Silu {
            output = B::silu(output, context)?;
        }
        let history = (history_len > 0)
            .then(|| {
                padded
                    .index(
                        &[Index::Full, Index::Range(shape[1], padded_len), Index::Full],
                        context,
                    )?
                    .compact(context)
            })
            .transpose()?;
        Ok(CausalDepthwiseConvolutionOutput { output, history })
    }
}

/// Construction policy for a gated causal short convolution.
#[derive(Debug, Clone)]
pub struct GatedShortConvolutionSpec {
    /// Hidden width accepted by the fused input projection.
    pub input_dimensions: i32,
    /// Rank-local convolution channel count.
    pub channels: i32,
    /// Hidden width returned by the output projection.
    pub output_dimensions: i32,
    /// Fused B/C/x projection with output width `3 * channels`.
    pub input_projection: LinearSpec,
    /// Projection from convolution channels to the output width.
    pub output_projection: LinearSpec,
    /// Shared causal depthwise convolution parameters.
    pub convolution: CausalDepthwiseConvolutionSpec,
}

impl GatedShortConvolutionSpec {
    /// Declares the component-major B, C and x rows for one channel domain.
    pub fn input_layout(channels: i32) -> Result<FusedProjectionLayout, Error> {
        FusedProjectionLayout::new([
            FusedProjectionSegment::new("B", channels)?,
            FusedProjectionSegment::new("C", channels)?,
            FusedProjectionSegment::new("x", channels)?,
        ])
    }

    /// Validates the fused segment and convolution geometry.
    pub fn validate(&self) -> Result<(), Error> {
        self.logical_parameters().map(|_| ())
    }

    pub(crate) fn validate_geometry(&self) -> Result<(), Error> {
        self.convolution.validate()?;
        let fused = Self::input_layout(self.channels)?.output_width();
        if self.input_dimensions <= 0
            || self.channels <= 0
            || self.output_dimensions <= 0
            || self.convolution.channels != self.channels
            || self.input_projection.input != self.input_dimensions
            || self.input_projection.output != fused
            || self.output_projection.input != self.channels
            || self.output_projection.output != self.output_dimensions
        {
            return Err(Error::backend(format!(
                "invalid gated short-convolution geometry input={} channels={} output={} fused_projection={}x{} output_projection={}x{} convolution_channels={}",
                self.input_dimensions,
                self.channels,
                self.output_dimensions,
                self.input_projection.input,
                self.input_projection.output,
                self.output_projection.input,
                self.output_projection.output,
                self.convolution.channels,
            )));
        }
        Ok(())
    }
}

/// Output and replacement bounded state from a gated short convolution.
#[derive(Debug, Clone)]
pub struct GatedShortConvolutionOutput<T> {
    /// Projected hidden states.
    pub output: T,
    /// Last causal input values retained by the depthwise convolution.
    pub history: Option<T>,
}

/// Fused gated short-convolution layer shared by hybrid decoders.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct GatedShortConvolution<B: NeuralBackend> {
    /// Fused B/C/x input projection.
    pub input_projection: B::Linear,
    /// Shared causal depthwise convolution.
    pub convolution: CausalDepthwiseConvolution<B>,
    /// Output projection.
    pub output_projection: B::Linear,
    #[parameter(skip)]
    input_layout: FusedProjectionLayout,
}

impl<B: NeuralBackend> GatedShortConvolution<B> {
    /// Builds one unloaded gated short convolution.
    pub fn new(
        spec: GatedShortConvolutionSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        let input_layout = GatedShortConvolutionSpec::input_layout(spec.channels)?;
        Ok(Self {
            input_projection: B::linear(spec.input_projection, context)?,
            convolution: CausalDepthwiseConvolution::new(spec.convolution, context)?,
            output_projection: B::linear(spec.output_projection, context)?,
            input_layout,
        })
    }

    fn hidden(
        &mut self,
        input: &B::Tensor,
        history: Option<&B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, Option<B::Tensor>), Error> {
        let projected = self.input_projection.forward(input, context)?;
        let convolution = &self.convolution;
        if let &[batch, rows, width] = projected.shape() {
            if convolution.arithmetic == ConvolutionArithmetic::FourLaneFloat32Affine
                && convolution.activation == ConvolutionActivation::Identity
                && convolution.dilation == 1
                && convolution.bias.is_none()
                && batch > 0
                && rows > 0
                && width == self.input_layout.output_width()
                && convolution.history_len > 0
                && rows.checked_add(convolution.history_len).is_some()
                && history.is_none_or(|history| {
                    history.shape() == [batch, convolution.history_len, convolution.channels]
                })
            {
                let weight = convolution.weight.as_ref();
                let fused = match (rows, history) {
                    (1, Some(history)) => B::Tensor::gated_causal_depthwise_step(
                        &projected, history, weight, context,
                    )?,
                    (1, None) => None,
                    _ => B::Tensor::gated_causal_depthwise_block(
                        &projected, history, weight, context,
                    )?,
                };
                if let Some((output, history)) = fused {
                    return Ok((output, Some(history)));
                }
            }
        }
        let [b, c, x]: [B::Tensor; 3] = self
            .input_layout
            .split(&projected, context)?
            .try_into()
            .map_err(|_| Error::backend("short-convolution requires three declared components"))?;
        let convolution = convolution.forward(&b.multiply(&x, context)?, history, context)?;
        Ok((
            c.multiply(&convolution.output, context)?,
            convolution.history,
        ))
    }

    /// Executes the replicated layer and returns replacement bounded state.
    pub fn forward(
        &mut self,
        input: &B::Tensor,
        history: Option<&B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<GatedShortConvolutionOutput<B::Tensor>, Error> {
        let (hidden, history) = self.hidden(input, history, context)?;
        Ok(GatedShortConvolutionOutput {
            output: self.output_projection.forward(&hidden, context)?,
            history,
        })
    }

    /// Executes the same layer with a row-parallel output projection.
    pub fn forward_parallel(
        &mut self,
        input: &B::Tensor,
        history: Option<&B::Tensor>,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<GatedShortConvolutionOutput<B::Tensor>, Error> {
        let (hidden, history) = self.hidden(input, history, context)?;
        Ok(GatedShortConvolutionOutput {
            output: B::row_parallel_linear(
                &mut self.output_projection,
                &hidden,
                parallel,
                context,
            )?,
            history,
        })
    }
}

#[cfg(test)]
mod grouped_contract_tests {
    use super::*;

    fn dense_format() -> LinearFormatSpec {
        LinearFormatSpec::unscaled(LinearFormat::Dense).unwrap()
    }

    fn parameters(prefix: &str) -> GatedProductGroupParameters {
        let projection = |name| {
            GroupedProjectionSpec::new(
                ParameterSpec::trainable(name).unwrap(),
                None,
                dense_format(),
            )
            .unwrap()
        };
        GatedProductGroupParameters::new(
            projection(format!("{prefix}.gate.weight")),
            projection(format!("{prefix}.up.weight")),
            projection(format!("{prefix}.down.weight")),
        )
    }

    #[test]
    fn top_k_selection_policy_rejects_invalid_counts() {
        assert!(TopKGroupSelectionSpec::new(8, 2, GroupScoring::Softmax, true).is_ok());
        assert!(TopKGroupSelectionSpec::new(0, 1, GroupScoring::Softmax, false).is_err());
        assert!(TopKGroupSelectionSpec::new(8, 9, GroupScoring::Softmax, false).is_err());
    }

    #[test]
    fn gated_product_policy_rejects_malformed_scalars() {
        assert!(
            GatedProductPolicy::new(GatedProductActivation::Silu, Some(0.0), None, 1.0, 0.0,)
                .is_err()
        );
        assert!(GatedProductPolicy::new(
            GatedProductActivation::Silu,
            None,
            Some(f32::NAN),
            1.0,
            0.0,
        )
        .is_err());
        assert!(
            GatedProductPolicy::new(GatedProductActivation::Silu, None, None, 0.0, 0.0,).is_err()
        );
        assert!(GatedProductPolicy::new(
            GatedProductActivation::Silu,
            None,
            None,
            1.0,
            f32::INFINITY,
        )
        .is_err());
    }

    #[test]
    fn selector_projection_and_correction_biases_require_distinct_identities() {
        let shared_bias = ParameterSpec::trainable("selector.bias").unwrap();
        let spec = TopKGroupSelectorSpec::new(
            4,
            ParameterSpec::trainable("selector.weight").unwrap(),
            dense_format(),
            TopKGroupSelectionSpec::new(2, 1, GroupScoring::SelectedSoftmax, false).unwrap(),
        )
        .unwrap()
        .with_bias(shared_bias.clone())
        .unwrap();

        assert!(spec.with_correction_bias(shared_bias).is_err());
    }

    #[test]
    fn independent_group_layout_requires_exact_cardinality() {
        assert!(GroupedGatedProductSpec::new(
            2,
            16,
            8,
            16,
            oi_kit_inference_nn::GatedProductPolicy::ordinary_silu(),
            GatedProductGroupLayout::Independent(vec![parameters("e0"), parameters("e1")]),
        )
        .is_ok());
        assert!(GroupedGatedProductSpec::new(
            2,
            16,
            8,
            16,
            oi_kit_inference_nn::GatedProductPolicy::ordinary_silu(),
            GatedProductGroupLayout::Independent(vec![parameters("e0")]),
        )
        .is_err());
    }

    #[test]
    fn gated_product_bank_rejects_reused_projection_bias_identity() {
        let shared = ParameterSpec::trainable("groups.gate_up").unwrap();
        let gate_up = GroupedProjectionSpec::new(shared.clone(), Some(shared), dense_format());
        assert!(gate_up.is_err());
    }

    #[test]
    fn quantized_group_projection_requires_explicit_companion_identities() {
        let format = LinearFormat::Affine(
            oi_kit_inference_checkpoint::AffineQuantization::new(32, 4).unwrap(),
        );
        let projection = |format| {
            GroupedProjectionSpec::new(
                ParameterSpec::trainable("arbitrary.group.matrix").unwrap(),
                None,
                format,
            )
        };
        assert!(LinearFormatSpec::unscaled(format).is_err());
        assert!(projection(
            LinearFormatSpec::affine(
                format,
                ParameterSpec::trainable("unrelated.scale.identity").unwrap(),
                ParameterSpec::trainable("unrelated.affine.identity").unwrap(),
            )
            .unwrap()
        )
        .is_ok());
    }
}

/// Generic affine projection.
#[derive(Debug, Clone)]
pub struct Linear<T> {
    /// Projection weights shaped `[output, input]`.
    pub weight: Parameter<T>,
    /// Optional output bias.
    pub bias: Option<Parameter<T>>,
}

impl<T: Tensor> Linear<T> {
    /// Creates unloaded projection parameters.
    pub fn unloaded(spec: LinearSpec, context: &T::Context) -> Result<Self, Error> {
        Ok(Self {
            weight: Parameter::unloaded(spec.weight, &[spec.output, spec.input], context)?,
            bias: spec
                .bias
                .map(|bias| Parameter::unloaded(bias, &[spec.output], context))
                .transpose()?,
        })
    }

    /// Applies the projection without materializing backend tensors.
    pub fn forward(&self, input: &T, context: &T::Context) -> Result<T, Error> {
        T::linear(
            input,
            self.weight.as_ref(),
            self.bias.as_ref().map(Parameter::as_ref),
            context,
        )
    }
}

impl<T: 'static> Parameterized<T> for Linear<T> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>,
    {
        self.weight.visit_parameters(visitor);
        if let Some(bias) = &self.bias {
            bias.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>,
    {
        self.weight.visit_parameters_mut(visitor);
        if let Some(bias) = &mut self.bias {
            bias.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.weight.set_trainable(trainable);
        if let Some(bias) = &mut self.bias {
            bias.set_trainable(trainable);
        }
    }
}

/// Generic affine layer normalization.
#[derive(Debug, Clone)]
pub struct LayerNorm<T> {
    /// Numerical stability epsilon.
    pub epsilon: f32,
    /// Moment and affine arithmetic required by the construction declaration.
    pub arithmetic: LayerNormalizationArithmetic,
    /// Optional trainable scale.
    pub weight: Option<Parameter<T>>,
    /// Optional trainable bias.
    pub bias: Option<Parameter<T>>,
}

impl<T: Tensor> LayerNorm<T> {
    /// Constructs an unloaded affine normalization from its typed declaration.
    pub fn new(
        spec: LayerNormalizationConstructionSpec,
        context: &T::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        Ok(Self {
            epsilon: spec.epsilon,
            arithmetic: spec.arithmetic,
            weight: spec
                .weight
                .map(|weight| Parameter::unloaded(weight, &[spec.dimensions], context))
                .transpose()?,
            bias: spec
                .bias
                .map(|bias| Parameter::unloaded(bias, &[spec.dimensions], context))
                .transpose()?,
        })
    }

    /// Applies layer normalization through the selected backend.
    pub fn forward(&self, input: &T, context: &T::Context) -> Result<T, Error> {
        T::layer_norm(
            input,
            self.weight.as_ref().map(Parameter::as_ref),
            self.bias.as_ref().map(Parameter::as_ref),
            self.epsilon,
            self.arithmetic,
            context,
        )
    }
}

impl<T: 'static> Parameterized<T> for LayerNorm<T> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, T>,
    {
        if let Some(weight) = &self.weight {
            weight.visit_parameters(visitor);
        }
        if let Some(bias) = &self.bias {
            bias.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, T>,
    {
        if let Some(weight) = &mut self.weight {
            weight.visit_parameters_mut(visitor);
        }
        if let Some(bias) = &mut self.bias {
            bias.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        if let Some(weight) = &mut self.weight {
            weight.set_trainable(trainable);
        }
        if let Some(bias) = &mut self.bias {
            bias.set_trainable(trainable);
        }
    }
}

#[cfg(test)]
mod parameter_topology_tests {
    use super::*;

    #[derive(Parameterized)]
    #[parameterized(tensor = "i32")]
    struct DerivedModule {
        first: Parameter<i32>,
        second: Option<Parameter<i32>>,
        #[parameter(skip)]
        label: &'static str,
    }

    #[derive(Parameterized)]
    #[parameterized(tensor = "i32")]
    enum DerivedChoice {
        Present(Parameter<i32>),
        Empty,
    }

    fn parameter(id: &str, value: i32) -> Parameter<i32> {
        Parameter::new(ParameterSpec::trainable(id).unwrap(), value)
    }

    #[test]
    fn derive_recurses_through_structs_options_and_enums() {
        let mut module = DerivedModule {
            first: parameter("first.weight", 1),
            second: Some(parameter("second.weight", 2)),
            label: "not a parameter",
        };
        assert_eq!(module.label, "not a parameter");
        let metadata = validate_parameter_topology::<i32, _>(&module).unwrap();
        assert_eq!(
            metadata
                .iter()
                .map(|entry| entry.id.as_str())
                .collect::<Vec<_>>(),
            ["first.weight", "second.weight"]
        );

        module.set_trainable(false);
        assert!(validate_parameter_topology::<i32, _>(&module)
            .unwrap()
            .iter()
            .all(|entry| !entry.trainable));

        let choice = DerivedChoice::Present(parameter("choice.weight", 3));
        assert_eq!(
            validate_parameter_topology::<i32, _>(&choice).unwrap()[0]
                .id
                .as_str(),
            "choice.weight"
        );
        assert!(validate_parameter_topology::<i32, _>(&DerivedChoice::Empty)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn validation_rejects_duplicates_and_invalid_aliases() {
        let duplicate = vec![parameter("same.weight", 1), parameter("same.weight", 2)];
        assert!(matches!(
            validate_parameter_topology::<i32, _>(&duplicate),
            Err(ParameterTopologyError::DuplicateId(id)) if id.as_str() == "same.weight"
        ));

        let alias = Parameter::new(
            ParameterSpec {
                id: ParameterId::new("alias.weight").unwrap(),
                trainable: true,
                alias_of: Some(ParameterId::new("missing.weight").unwrap()),
                group: None,
                linear_companion: None,
                linear_companion_of: None,
                linear_row_layout: LinearRowLayout::Contiguous,
                nvfp4_outer_factor: false,
                storage_layout: ParameterStorageLayout::Canonical,
            },
            1,
        );
        assert!(matches!(
            validate_parameter_topology::<i32, _>(&alias),
            Err(ParameterTopologyError::MissingAliasDestination { .. })
        ));
    }
}

#[cfg(test)]
mod fused_projection_layout_tests {
    use super::*;

    #[test]
    fn component_major_layout_is_checked_and_stable() {
        let layout = FusedProjectionLayout::new([
            FusedProjectionSegment::new("query", 8).unwrap(),
            FusedProjectionSegment::new("key", 4).unwrap(),
            FusedProjectionSegment::new("value", 4).unwrap(),
        ])
        .unwrap();
        assert_eq!(layout.output_width(), 16);
        assert_eq!(
            layout
                .segments()
                .iter()
                .map(|segment| (segment.name(), segment.width()))
                .collect::<Vec<_>>(),
            [("query", 8), ("key", 4), ("value", 4)]
        );
        assert!(FusedProjectionLayout::new(Vec::new()).is_err());
        assert!(FusedProjectionLayout::new([
            FusedProjectionSegment::new("same", 1).unwrap(),
            FusedProjectionSegment::new("same", 1).unwrap(),
        ])
        .is_err());
        assert!(FusedProjectionSegment::new("", 1).is_err());
        assert!(FusedProjectionSegment::new("bad", 0).is_err());
    }

    #[test]
    fn zero_sentinel_cannot_alias_an_embedding_row() {
        EmbeddingLookupPolicy::Strict.validate().unwrap();
        EmbeddingLookupPolicy::ZeroSentinel(-1).validate().unwrap();
        assert!(EmbeddingLookupPolicy::ZeroSentinel(0).validate().is_err());
    }

    #[test]
    fn vocabulary_parallel_ownership_requires_exact_global_rows() {
        let range = VocabularyParallelRange {
            global_vocabulary: 5,
            local: 0..3,
        };
        range.validate_global_rows(5).unwrap();
        assert!(range.validate_global_rows(4).is_err());
        assert!(range.validate_global_rows(-1).is_err());
    }
}

/// Generic rotary positional encoding configuration.
#[derive(Debug, Clone, Copy)]
pub struct Rope {
    dimensions: i32,
    traditional: bool,
    base: f32,
    scale: f32,
}

impl Rope {
    /// Creates a rotary positional encoding.
    pub const fn new(dimensions: i32, traditional: bool, base: f32, scale: f32) -> Self {
        Self {
            dimensions,
            traditional,
            base,
            scale,
        }
    }

    /// Applies rotary positional encoding through the selected backend.
    pub fn forward<T: Tensor>(
        &self,
        input: &T,
        offset: i32,
        context: &T::Context,
    ) -> Result<T, Error> {
        T::rope(
            input,
            self.dimensions,
            self.traditional,
            self.base,
            self.scale,
            offset,
            context,
        )
    }
}
