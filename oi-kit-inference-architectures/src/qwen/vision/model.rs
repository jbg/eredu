//! Shared backend-neutral Qwen vision equations.

use oi_kit_inference_nn::{
    multimodal::{
        multi_axis_rotary_embeddings, project_flattened_patches, FlattenedPatchSpec,
        MultiAxisRotaryLayout, MultiAxisRotarySpec, RotaryAxisSpec,
    },
    sequence_layout::{
        attention_chunk_lengths, bilinear_interpolation_samples, inverse_permutation,
        patch_positions, validate_patch_grid, window_partition, InterpolationMode, PatchTraversal,
    },
    DeclareLogicalParameters, EmbeddingOperator, Error, Index, LinearOperator, NeuralBackend,
    Parameter, Parameterized, SegmentedAttentionInput, Tensor,
};

use super::{VisionAttentionPolicy, VisionConfig, VisionMode};

/// Prepared flattened patches and their `(time, height, width)` grids.
pub struct VisionInput<'a, T> {
    /// Patches shaped `[patches, channels * temporal * patch_size²]`.
    pub pixels: &'a T,
    /// Ordered media grids.
    pub grid: &'a [(i32, i32, i32)],
}

/// Parameter-free state retained between streamable vision blocks.
#[derive(Debug, Clone)]
pub struct VisionState<T> {
    full_chunks: Vec<i32>,
    window_chunks: Vec<i32>,
    permutation: Vec<i32>,
    cosine: T,
    sine: T,
    deepstack: Vec<T>,
}

/// Semantic roots retained between shared vision execution units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionStateTensorRole {
    /// Rotary cosine products.
    RotaryCosine,
    /// Rotary sine products.
    RotarySine,
    /// Captured features in retained capture order, not merger-bank identity.
    DeepStack(usize),
}

/// Semantic roots returned by the shared vision tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionOutputTensorRole {
    /// Final decoder-width embeddings.
    Embeddings,
    /// Captured features in retained capture order, not merger-bank identity.
    DeepStack(usize),
}

impl<T> VisionState<T> {
    /// Full-attention contiguous segment lengths.
    pub fn full_chunks(&self) -> &[i32] {
        &self.full_chunks
    }
    /// Window-attention contiguous segment lengths.
    pub fn window_chunks(&self) -> &[i32] {
        &self.window_chunks
    }
    /// Merge-group execution permutation.
    pub fn permutation(&self) -> &[i32] {
        &self.permutation
    }
    /// Captured DeepStack features.
    pub fn deepstack_features(&self) -> &[T] {
        &self.deepstack
    }
    /// Backend tensors that must remain live while streamable blocks execute.
    pub fn retained_values(&self) -> impl Iterator<Item = &T> {
        self.storage_values().map(|(_, value)| value)
    }
    /// Named borrowed roots; combine with request/output roots before surveying
    /// to observe aliases across categories in the same index namespace.
    pub fn storage_values(&self) -> impl Iterator<Item = (VisionStateTensorRole, &T)> {
        [
            (VisionStateTensorRole::RotaryCosine, &self.cosine),
            (VisionStateTensorRole::RotarySine, &self.sine),
        ]
        .into_iter()
        .chain(
            self.deepstack
                .iter()
                .enumerate()
                .map(|(index, value)| (VisionStateTensorRole::DeepStack(index), value)),
        )
    }
    /// Replaces the backend tensors transported between component owners.
    pub fn replace_retained_values(&mut self, values: Vec<T>) -> Result<(), Error> {
        if values.len() < 2 {
            return Err(Error::backend(
                "vision continuation requires rotary cosine and sine tensors",
            ));
        }
        let mut values = values.into_iter();
        self.cosine = values.next().expect("validated cosine");
        self.sine = values.next().expect("validated sine");
        self.deepstack = values.collect();
        Ok(())
    }
    fn chunks(&self, policy: VisionAttentionPolicy) -> &[i32] {
        match policy {
            VisionAttentionPolicy::Full => &self.full_chunks,
            VisionAttentionPolicy::Windowed => &self.window_chunks,
        }
    }
}

/// Final media embeddings and selected intermediate features.
#[derive(Debug, Clone)]
pub struct VisionOutput<T> {
    /// Final `[1, media_tokens, text_hidden]` embeddings.
    pub embeddings: T,
    /// DeepStack features in retained capture order.
    pub deepstack_features: Vec<T>,
}

impl<T> VisionOutput<T> {
    /// Named output roots, borrowed without evaluating or cloning tensors.
    pub fn storage_values(&self) -> impl Iterator<Item = (VisionOutputTensorRole, &T)> {
        std::iter::once((VisionOutputTensorRole::Embeddings, &self.embeddings)).chain(
            self.deepstack_features
                .iter()
                .enumerate()
                .map(|(index, value)| (VisionOutputTensorRole::DeepStack(index), value)),
        )
    }
}

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(super) struct PatchEmbed<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    weight: Parameter<B::Tensor>,
    bias: Parameter<B::Tensor>,
    #[parameter(skip)]
    spec: FlattenedPatchSpec,
    #[parameter(skip)]
    split_temporal: bool,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> PatchEmbed<B> {
    fn new(
        spec: super::specs::PatchSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let shape = spec.weight_shape();
        Ok(Self {
            weight: Parameter::unloaded(spec.weight, &shape, context)?,
            bias: Parameter::unloaded(spec.bias, &[spec.geometry.output], context)?,
            spec: spec.geometry,
            split_temporal: spec.split_temporal,
        })
    }
    fn forward(
        &self,
        input: &B::Tensor,
        fp16: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if self.split_temporal {
            let channels = self.spec.channels;
            let temporal = self.spec.temporal;
            let area = self.spec.height * self.spec.width;
            let width = channels * area;
            let input = input.reshape(&[-1, channels, temporal, area], context)?;
            let weight = self
                .weight
                .as_ref()
                .reshape(&[self.spec.output, channels, temporal, area], context)?;
            let project = |frame| {
                let slice = [Index::Full, Index::Full, Index::At(frame), Index::Full];
                let input = input
                    .index(&slice, context)?
                    .reshape(&[-1, width], context)?;
                let weight = weight
                    .index(&slice, context)?
                    .reshape(&[self.spec.output, width], context)?;
                if fp16 {
                    B::Tensor::linear_f16_fused_accumulation(&input, &weight, context)
                } else {
                    B::Tensor::linear(&input, &weight, None, context)
                }
            };
            let mut hidden = project(0)?;
            for frame in 1..temporal {
                hidden = hidden.add(&project(frame)?, context)?;
            }
            return hidden.add(self.bias.as_ref(), context);
        }
        project_flattened_patches(
            input,
            self.weight.as_ref(),
            Some(self.bias.as_ref()),
            self.spec,
            context,
        )
    }
}

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(super) struct Attention<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    pub(super) qkv: B::Linear,
    pub(super) output: B::Linear,
    rotary: B::Rotary,
    #[parameter(skip)]
    heads: i32,
    #[parameter(skip)]
    head_dim: i32,
    #[parameter(skip)]
    scale: f32,
    #[parameter(skip)]
    layout: oi_kit_inference_nn::FusedProjectionLayout,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> Attention<B> {
    fn from_spec(
        spec: super::specs::AttentionSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.logical_parameters()?;
        let geometry = spec.geometry;
        Ok(Self {
            qkv: B::linear(spec.qkv, context)?,
            output: B::linear(spec.output, context)?,
            rotary: B::rotary(
                oi_kit_inference_nn::PreparedRotarySpec {
                    arithmetic: oi_kit_inference_nn::RotaryArithmetic::Native,
                    dimensions: geometry.key_dimensions(),
                    base: SPATIAL_ROTARY_BASE,
                    traditional: false,
                    algorithm: oi_kit_inference_nn::PreparedRotaryAlgorithm::Standard {
                        factor: 1.0,
                    },
                },
                context,
            )?,
            heads: geometry.query_heads(),
            head_dim: geometry.key_dimensions(),
            scale: (geometry.key_dimensions() as f32).sqrt().recip(),
            layout: spec.layout,
        })
    }
    fn forward_impl(
        &mut self,
        hidden: &B::Tensor,
        chunks: &[i32],
        cos: &B::Tensor,
        sin: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let sequence = hidden.dim(0);

        let qkv = self.qkv.forward(hidden, context)?.reshape(
            &[
                sequence,
                self.layout.segments().len() as i32,
                self.heads,
                self.head_dim,
            ],
            context,
        )?;
        let select = |n| {
            qkv.index(
                &[
                    Index::Full,
                    Index::Range(n, n + 1),
                    Index::Full,
                    Index::Full,
                ],
                context,
            )?
            .squeeze_axes(&[1], context)
        };
        use oi_kit_inference_nn::RotaryOperator;
        let mut rotate = |value: &B::Tensor| {
            let heads = value
                .transpose_axes(&[1, 0, 2], context)?
                .expand_dims(0, context)?;
            self.rotary
                .forward(
                    &heads,
                    oi_kit_inference_nn::RotaryPosition::Embeddings {
                        cosine: cos,
                        sine: sin,
                    },
                    context,
                )?
                .squeeze_axes(&[0], context)?
                .transpose_axes(&[1, 0, 2], context)
        };
        let query = rotate(&select(0)?)?;
        let key = rotate(&select(1)?)?;
        let value = select(2)?;
        let attention = SegmentedAttentionInput {
            queries: &query,
            keys: &key,
            values: &value,
            segment_lengths: chunks,
            scale: self.scale,
        };

        let attended = B::segmented_attention(attention, context)?;
        let attended = attended.reshape(&[sequence, self.heads * self.head_dim], context)?;

        match parallel {
            Some(parallel) => {
                B::row_parallel_linear(&mut self.output, &attended, parallel, context)
            }
            None => self.output.forward(&attended, context),
        }
    }
}

/// One shared, independently streamable vision transformer block.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct VisionBlock<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    pub(super) norm1: oi_kit_inference_nn::LayerNorm<B::Tensor>,
    pub(super) attention: Attention<B>,
    pub(super) norm2: oi_kit_inference_nn::LayerNorm<B::Tensor>,
    pub(super) fc1: B::Linear,
    pub(super) fc2: B::Linear,
    #[parameter(skip)]
    activation: oi_kit_inference_nn::UnaryActivation,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> VisionBlock<B> {
    /// Binds one retained global block.
    pub fn new(
        declaration: &super::Declaration,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::from_spec(declaration.block(layer)?.clone(), context)
    }
    /// Projects rank-local heads and channels from retained global slots.
    pub fn new_parallel(
        declaration: &super::Declaration,
        layer: usize,
        heads: i32,
        intermediate: i32,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::from_spec(
            declaration.local_block(layer, heads, intermediate)?,
            context,
        )
    }
    pub(crate) fn from_spec(
        spec: super::specs::BlockSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let [norm1, norm2] = spec.norms;
        Ok(Self {
            norm1: oi_kit_inference_nn::LayerNorm::new(norm1, context)?,
            attention: Attention::from_spec(spec.attention, context)?,
            norm2: oi_kit_inference_nn::LayerNorm::new(norm2, context)?,
            fc1: B::linear(spec.feed_forward.up, context)?,
            fc2: B::linear(spec.feed_forward.down, context)?,
            activation: spec.feed_forward.activation,
        })
    }
    /// Executes the shared attention/MLP residual equations.
    pub fn forward(
        &mut self,
        hidden: &B::Tensor,
        chunks: &[i32],
        cos: &B::Tensor,
        sin: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_impl(hidden, chunks, cos, sin, None, context)
    }

    /// Executes the shared block with local heads/channels and row reductions.
    pub fn forward_parallel(
        &mut self,
        hidden: &B::Tensor,
        chunks: &[i32],
        cos: &B::Tensor,
        sin: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_impl(hidden, chunks, cos, sin, Some(parallel), context)
    }

    fn forward_impl(
        &mut self,
        hidden: &B::Tensor,
        chunks: &[i32],
        cos: &B::Tensor,
        sin: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let normed = self.norm1.forward(hidden, context)?;
        let hidden = hidden.add(
            &self
                .attention
                .forward_impl(&normed, chunks, cos, sin, parallel, context)?,
            context,
        )?;
        let normed = self.norm2.forward(&hidden, context)?;

        let projected = self.fc1.forward(&normed, context)?;
        let activated = self.activation.apply::<B>(projected, context)?;

        let projected = match parallel {
            Some(parallel) => B::row_parallel_linear(&mut self.fc2, &activated, parallel, context)?,
            None => self.fc2.forward(&activated, context)?,
        };
        hidden.add(&projected, context)
    }
}

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(super) struct Merger<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    pub(super) norm: oi_kit_inference_nn::LayerNorm<B::Tensor>,
    pub(super) fc1: B::Linear,
    pub(super) fc2: B::Linear,
    #[parameter(skip)]
    unit: i32,
    #[parameter(skip)]
    width: i32,
    #[parameter(skip)]
    postshuffle: bool,
    #[parameter(skip)]
    activation: oi_kit_inference_nn::UnaryActivation,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> Merger<B> {
    fn from_declared(
        declaration: &super::Declaration,
        index: usize,
        intermediate: i32,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let (normalization, [fc1, fc2]) = declaration.local_merger(index, intermediate)?;
        let width = fc1.input;
        let unit = width / declaration.config().hidden_size;
        let postshuffle = index > 0;
        let activation = if declaration.config().fp16_gelu {
            oi_kit_inference_nn::UnaryActivation::GeluApproximateF16
        } else if index == 0 && declaration.config().mode == VisionMode::WindowScheduled {
            oi_kit_inference_nn::UnaryActivation::GeluApproximate
        } else {
            oi_kit_inference_nn::UnaryActivation::Gelu
        };
        Ok(Self {
            norm: oi_kit_inference_nn::LayerNorm::new(normalization.clone(), context)?,
            fc1: B::linear(fc1, context)?,
            fc2: B::linear(fc2, context)?,
            unit,
            width,
            postshuffle,
            activation,
        })
    }
    fn forward_impl(
        &mut self,
        hidden: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if hidden.dim(0) % self.unit != 0 {
            return Err(Error::backend(
                "vision merge geometry does not divide sequence",
            ));
        }
        let hidden = if self.postshuffle {
            self.norm
                .forward(&hidden.reshape(&[-1, self.width], context)?, context)?
        } else {
            self.norm
                .forward(hidden, context)?
                .reshape(&[-1, self.width], context)?
        };
        let hidden = self.fc1.forward(&hidden, context)?;
        let hidden = self.activation.apply::<B>(hidden, context)?;

        match parallel {
            Some(parallel) => B::row_parallel_linear(&mut self.fc2, &hidden, parallel, context),
            None => self.fc2.forward(&hidden, context),
        }
    }
}

/// Pinned patch/position/merger modules used by resident and bounded execution.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct VisionStatic<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    pub(super) position: Option<B::Embedding>,
    pub(super) patch: Option<PatchEmbed<B>>,
    pub(super) merger: Option<Merger<B>>,
    pub(super) deepstack_mergers: Vec<Option<Merger<B>>>,
    #[parameter(skip)]
    config: VisionConfig,
    #[parameter(skip)]
    root: String,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> VisionStatic<B> {
    /// Binds complete pinned resources from one retained source declaration.
    pub fn new(
        declaration: std::sync::Arc<super::Declaration>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let selection =
            super::VisionStaticSelection::all(declaration).map_err(Error::invalid_input_source)?;
        let widths = selection
            .unsharded_merger_intermediates()
            .map_err(Error::invalid_input_source)?;
        Self::from_selection(selection, &widths, context)
    }
    /// Binds pinned resources with selected merger widths.
    pub fn new_parallel(
        declaration: std::sync::Arc<super::Declaration>,
        widths: &[i32],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let selection =
            super::VisionStaticSelection::all(declaration).map_err(Error::invalid_input_source)?;
        Self::from_selection(selection, widths, context)
    }

    /// Materializes exactly the pinned resources selected from the canonical declaration.
    pub fn from_selection(
        selection: super::VisionStaticSelection,
        merger_intermediates: &[i32],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let super::VisionStaticSelection {
            declaration,
            ingress,
            merger,
            deepstack,
        } = selection;
        let config = declaration.config().clone();
        let root = declaration.root().to_owned();
        if merger_intermediates.len() != config.deepstack_layer_count() + 1
            || merger_intermediates.iter().any(|width| *width <= 0)
        {
            return Err(Error::backend(
                "vision merger local-width plan is incomplete",
            ));
        }
        // Validate selected local encodings before allocating even ingress resources.
        for (index, &width) in merger_intermediates.iter().enumerate() {
            if if index == 0 {
                merger
            } else {
                deepstack[index - 1]
            } {
                declaration.local_merger(index, width)?;
            }
        }
        let position = ingress
            .then(|| B::embedding(declaration.position().clone(), context))
            .transpose()?;
        let patch = ingress
            .then(|| PatchEmbed::new(declaration.patch().clone(), context))
            .transpose()?;
        let merger = merger
            .then(|| Merger::from_declared(&declaration, 0, merger_intermediates[0], context))
            .transpose()?;
        let deepstack_mergers = deepstack
            .into_iter()
            .enumerate()
            .map(|(i, selected)| {
                selected
                    .then(|| {
                        Merger::from_declared(
                            &declaration,
                            i + 1,
                            merger_intermediates[i + 1],
                            context,
                        )
                    })
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            position,
            patch,
            merger,
            deepstack_mergers,
            config,
            root,
        })
    }

    /// Consumes pinned resources into an exact subset without rebuilding parameters.
    /// Geometry, identity and all requested resources must match the retained modules.
    pub fn select(mut self, selection: super::VisionStaticSelection) -> Result<Self, Error> {
        if &self.config != selection.declaration.config()
            || self.root != selection.declaration.root()
            || self.deepstack_mergers.len() != selection.deepstack.len()
            || (selection.ingress && !self.owns_ingress())
            || (selection.merger && self.merger.is_none())
            || selection
                .deepstack
                .iter()
                .zip(&self.deepstack_mergers)
                .any(|(selected, module)| *selected && module.is_none())
        {
            return Err(Error::backend(format!(
                "vision {:?}: selection differs from retained configuration, root or resources",
                self.root
            )));
        }
        if !selection.ingress {
            self.position = None;
            self.patch = None;
        }
        if !selection.merger {
            self.merger = None;
        }
        for (selected, module) in selection
            .deepstack
            .into_iter()
            .zip(&mut self.deepstack_mergers)
        {
            if !selected {
                *module = None;
            }
        }
        Ok(self)
    }

    /// Whether this rank owns the complete patch and position ingress equation.
    pub fn owns_ingress(&self) -> bool {
        self.patch.is_some() && self.position.is_some()
    }

    /// Whether this rank physically retains any pinned vision parameter.
    pub fn has_parameters(&self) -> bool {
        self.patch.is_some()
            || self.position.is_some()
            || self.merger.is_some()
            || self.deepstack_mergers.iter().any(Option::is_some)
    }

    /// Embeds patches and constructs reusable continuation state.
    pub fn begin(
        &mut self,
        input: VisionInput<'_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, VisionState<B::Tensor>), Error> {
        self.begin_with_fp16_patch_ranges(input, &[], context)
    }

    pub(in crate::qwen) fn begin_with_fp16_patch_ranges(
        &mut self,
        input: VisionInput<'_, B::Tensor>,
        fp16_ranges: &[std::ops::Range<i32>],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, VisionState<B::Tensor>), Error> {
        validate_patch_grid(
            input.grid,
            self.config.spatial_merge_size,
            Some(input.pixels.dim(0)),
        )
        .map_err(Error::backend)?;
        let position = self
            .position
            .as_mut()
            .ok_or_else(|| Error::backend("vision ingress does not own position parameters"))?;
        let patch = self
            .patch
            .as_mut()
            .ok_or_else(|| Error::backend("vision ingress does not own patch parameters"))?;
        let mut hidden = if fp16_ranges.is_empty() {
            patch.forward(input.pixels, false, context)?
        } else {
            let mut chunks = Vec::new();
            let mut previous = 0;
            let end = input.pixels.dim(0);
            for range in fp16_ranges {
                if range.start < previous || range.end <= range.start || range.end > end {
                    return Err(Error::backend("invalid FP16 vision patch span"));
                }
                if previous < range.start {
                    let span = input
                        .pixels
                        .index(&[Index::Range(previous, range.start)], context)?;
                    chunks.push(patch.forward(&span, false, context)?);
                }
                let span = input
                    .pixels
                    .index(&[Index::Range(range.start, range.end)], context)?;
                chunks.push(patch.forward(&span, true, context)?);
                previous = range.end;
            }
            if previous < end {
                let span = input
                    .pixels
                    .index(&[Index::Range(previous, end)], context)?;
                chunks.push(patch.forward(&span, false, context)?);
            }
            if chunks.len() == 1 {
                chunks.pop().expect("one projected span")
            } else {
                B::Tensor::concatenate(&chunks, 0, context)?
            }
        };
        let positions = match self.config.mode {
            VisionMode::DeepStack if self.config.antialias_positions => {
                antialiased_positions::<B>(position, input.grid, &self.config, context)?
            }
            VisionMode::DeepStack => interpolated_positions::<B>(
                position,
                input.grid,
                self.config.num_position_embeddings,
                self.config.spatial_merge_size,
                context,
            )?,
            VisionMode::WindowScheduled => gathered_positions::<B>(
                position,
                input.grid,
                self.config.num_position_embeddings,
                context,
            )?,
        };
        hidden = hidden.add(&positions, context)?;
        let state = self.prepare_state(input.grid, context)?;
        let unit = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let indexes = B::Tensor::from_i32_slice(
            &state.permutation,
            &[state.permutation.len() as i32],
            context,
        )?;
        let sequence = hidden.dim(0);
        hidden = hidden
            .reshape(&[-1, unit, hidden.dim(1)], context)?
            .take_axis(&indexes, 0, context)?
            .reshape(&[sequence, -1], context)?;
        Ok((hidden, state))
    }

    /// Builds rotary products and attention geometry without reading any model
    /// parameters. Receiving pipeline owners pair this with the upstream activation.
    pub fn prepare_state(
        &self,
        grid: &[(i32, i32, i32)],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionState<B::Tensor>, Error> {
        validate_patch_grid(grid, self.config.spatial_merge_size, None).map_err(Error::backend)?;
        let full_chunks = attention_chunk_lengths(grid).map_err(Error::backend)?;
        let sequence = full_chunks
            .iter()
            .try_fold(0_i32, |total, length| total.checked_add(*length))
            .ok_or_else(|| Error::backend("vision continuation sequence exceeds i32"))?;
        let unit = self.config.spatial_merge_size * self.config.spatial_merge_size;
        let (permutation, window_chunks) = match self.config.mode {
            VisionMode::DeepStack => ((0..sequence / unit).collect(), full_chunks.clone()),
            VisionMode::WindowScheduled => {
                let p = window_partition(
                    grid,
                    self.config.spatial_merge_size,
                    self.config.window_size,
                    self.config.patch_size,
                )
                .map_err(Error::backend)?;
                (p.permutation, p.chunk_lengths)
            }
        };
        let indexes =
            B::Tensor::from_i32_slice(&permutation, &[permutation.len() as i32], context)?;
        let reorder = |value: B::Tensor| {
            value
                .reshape(&[-1, unit, value.dim(1)], context)?
                .take_axis(&indexes, 0, context)?
                .reshape(&[sequence, -1], context)
        };
        let (cosine, sine) = rotary_embeddings::<B::Tensor>(grid, &self.config, context)?;
        Ok(VisionState {
            full_chunks,
            window_chunks,
            permutation,
            cosine: reorder(cosine)?,
            sine: reorder(sine)?,
            deepstack: Vec::new(),
        })
    }

    /// Executes one scheduled block and captures selected DeepStack output.
    pub fn forward_block(
        &mut self,
        block: &mut VisionBlock<B>,
        layer: usize,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_block_impl(block, layer, hidden, state, None, context)
    }

    /// Executes one scheduled rank-local block and captures selected DeepStack output.
    pub fn forward_block_parallel(
        &mut self,
        block: &mut VisionBlock<B>,
        layer: usize,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_block_impl(block, layer, hidden, state, Some(parallel), context)
    }

    fn forward_block_impl(
        &mut self,
        block: &mut VisionBlock<B>,
        layer: usize,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let policy = *self
            .config
            .layer_policy(layer)
            .ok_or_else(|| Error::backend(format!("vision schedule has no block {layer}")))?;
        let merger = policy
            .deepstack_merger
            .map(|index| {
                self.deepstack_mergers
                    .get_mut(index as usize)
                    .and_then(Option::as_mut)
                    .ok_or_else(|| {
                        Error::backend(format!(
                            "vision block {layer} does not own DeepStack merger {index}"
                        ))
                    })
            })
            .transpose()?;
        let hidden = block.forward_impl(
            hidden,
            state.chunks(policy.attention),
            &state.cosine,
            &state.sine,
            parallel,
            context,
        )?;
        if let Some(merger) = merger {
            let feature = merger
                .forward_impl(&hidden, parallel, context)?
                .expand_dims(0, context)?;
            state.deepstack.push(feature);
        }
        Ok(hidden)
    }

    /// Restores original media order and returns all language-space features.
    pub fn finish(
        &mut self,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionOutput<B::Tensor>, Error> {
        self.finish_impl(hidden, state, None, context)
    }
    /// Completes a rank-local tower and reduces the final merger exactly once.
    pub fn finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionOutput<B::Tensor>, Error> {
        self.finish_impl(hidden, state, Some(parallel), context)
    }

    fn finish_impl(
        &mut self,
        hidden: &B::Tensor,
        state: &mut VisionState<B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionOutput<B::Tensor>, Error> {
        let merged = self
            .merger
            .as_mut()
            .ok_or_else(|| Error::backend("vision output does not own final merger parameters"))?
            .forward_impl(hidden, parallel, context)?;
        let inverse = inverse_permutation(&state.permutation).map_err(Error::backend)?;
        let inverse = B::Tensor::from_i32_slice(&inverse, &[inverse.len() as i32], context)?;
        let embeddings = merged
            .take_axis(&inverse, 0, context)?
            .expand_dims(0, context)?;
        Ok(VisionOutput {
            embeddings,
            deepstack_features: std::mem::take(&mut state.deepstack),
        })
    }
}

/// Resident tower executing the same streamable block lifecycle.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct VisionTower<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    /// Pinned vision modules.
    pub static_modules: VisionStatic<B>,
    /// Independently streamable blocks.
    pub blocks: Vec<VisionBlock<B>>,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> VisionTower<B> {
    /// Binds a complete tower from retained parameter declarations.
    pub fn new(
        declaration: std::sync::Arc<super::Declaration>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let blocks = (0..declaration.config().layer_count())
            .map(|i| VisionBlock::new(&declaration, i, context))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            blocks,
            static_modules: VisionStatic::new(declaration, context)?,
        })
    }

    /// Runs the complete resident tower.
    pub fn forward(
        &mut self,
        input: VisionInput<'_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionOutput<B::Tensor>, Error> {
        let (mut hidden, mut state) = self.static_modules.begin(input, context)?;
        for i in 0..self.blocks.len() {
            hidden = self.static_modules.forward_block(
                &mut self.blocks[i],
                i,
                &hidden,
                &mut state,
                context,
            )?;
        }
        self.static_modules.finish(&hidden, &mut state, context)
    }
}

fn gathered_positions<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>(
    embedding: &mut B::Embedding,
    grid: &[(i32, i32, i32)],
    count: i32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let side = (count as f64).sqrt() as i32;
    if side * side != count {
        return Err(Error::backend("vision position table is not square"));
    }
    let mut ids = Vec::new();
    for &(time, height, width) in grid {
        if height > side || width > side {
            return Err(Error::backend("vision grid exceeds position table"));
        }
        for _ in 0..time {
            for y in 0..height {
                for x in 0..width {
                    ids.push(y * side + x);
                }
            }
        }
    }
    embedding.forward(
        &B::Tensor::from_i32_slice(&ids, &[ids.len() as i32], context)?,
        context,
    )
}

fn antialiased_positions<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>(
    embedding: &mut B::Embedding,
    grids: &[(i32, i32, i32)],
    config: &VisionConfig,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let count = config.num_position_embeddings;
    let side = (count as f64).sqrt() as i32;
    if side * side != count {
        return Err(Error::backend("vision position table is not square"));
    }
    let ids = B::Tensor::from_i32_slice(&(0..count).collect::<Vec<_>>(), &[count], context)?;
    let table = embedding.forward(&ids, context)?;
    let channels = table.dim(1);
    let mut outputs = Vec::with_capacity(grids.len());
    for &(time, height, width) in grids {
        let resized = if height == side && width == side {
            table.clone()
        } else {
            let table = table.cast_float(oi_kit_inference_nn::TensorElementType::F32, context)?;
            table
                .reshape(&[side, side, channels], context)?
                .resize_bilinear_antialiased(height, width, context)?
                .reshape(&[-1, channels], context)?
        };
        let order = patch_positions(
            &[(time, height, width)],
            PatchTraversal::MergeMajor(config.spatial_merge_size),
        )
        .map_err(Error::backend)?
        .into_iter()
        .map(|[_, y, x]| y * width + x)
        .collect::<Vec<_>>();
        let ids = B::Tensor::from_i32_slice(&order, &[order.len() as i32], context)?;
        outputs.push(resized.take_axis(&ids, 0, context)?);
    }
    B::Tensor::concatenate(&outputs, 0, context)
}

fn interpolated_positions<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>(
    embedding: &mut B::Embedding,
    grid: &[(i32, i32, i32)],
    count: i32,
    merge: i32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let side = (count as f64).sqrt() as i32;
    if side * side != count {
        return Err(Error::backend("vision position table is not square"));
    }
    let samples = bilinear_interpolation_samples(
        grid,
        side,
        side,
        InterpolationMode::AlignCorners,
        PatchTraversal::MergeMajor(merge),
    )
    .map_err(Error::backend)?;
    let length = samples.len() as i32;
    let mut output: Option<B::Tensor> = None;
    for corner in 0..4 {
        let ids = samples
            .iter()
            .map(|s| s.indices[corner] as i32)
            .collect::<Vec<_>>();
        let weights = samples
            .iter()
            .map(|s| s.weights[corner])
            .collect::<Vec<_>>();
        let ids = B::Tensor::from_i32_slice(&ids, &[length], context)?;
        let weights = B::Tensor::from_f32_slice(&weights, &[length, 1], context)?;
        let part = embedding
            .forward(&ids, context)?
            .multiply(&weights, context)?;
        output = Some(match output {
            Some(current) => current.add(&part, context)?,
            None => part,
        });
    }
    output.ok_or_else(|| Error::backend("vision grid is empty"))
}

fn rotary_embeddings<T: Tensor>(
    grid: &[(i32, i32, i32)],
    config: &VisionConfig,
    context: &T::Context,
) -> Result<(T, T), Error> {
    let spec = config.rotary_spec()?;
    let patches =
        validate_patch_grid(grid, config.spatial_merge_size, None).map_err(Error::backend)?;
    let rows = patches;
    let positions = patch_positions(grid, PatchTraversal::MergeMajor(config.spatial_merge_size))
        .map_err(Error::backend)?
        .into_iter()
        .flat_map(|[_, y, x]| [y, x])
        .collect::<Vec<_>>();
    let ids = T::from_i32_slice(&positions, &[rows, 2], context)?;
    multi_axis_rotary_embeddings(&ids, &spec, context)
}

const SPATIAL_ROTARY_BASE: f32 = 10_000.0;

impl VisionConfig {
    /// Exact spatial rotary policy shared by execution and resource descriptions.
    pub fn rotary_spec(&self) -> Result<MultiAxisRotarySpec, Error> {
        let geometry = super::specs::attention_geometry(self, self.num_heads)?;
        let dimensions = geometry.key_dimensions() / 2;
        let spec = MultiAxisRotarySpec {
            axes: vec![
                RotaryAxisSpec {
                    dimensions,
                    position_offset: 0,
                },
                RotaryAxisSpec {
                    dimensions,
                    position_offset: 0,
                },
            ],
            base: SPATIAL_ROTARY_BASE,
            minimum_position: 0,
            layout: MultiAxisRotaryLayout::SplitHalves,
        };
        if spec.dimensions()? != geometry.key_dimensions() {
            return Err(Error::backend(
                "vision rotary axes do not cover the head width",
            ));
        }
        Ok(spec)
    }
}
