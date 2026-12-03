//! Portable Inkling 2 vision tower over normalized image tiles.

use oi_kit_inference_checkpoint::store::{
    CheckpointSource, ReadPolicy, TensorReadRequest, TensorSelection,
};
use oi_kit_inference_core::checkpoint_mechanisms::CheckpointParameterBackend;
use oi_kit_inference_nn::arithmetic::{ordered_f32, recurrent_rotary_tables};
use oi_kit_inference_nn::{
    publish_parameter_replacements, AttentionArithmetic, AttentionRequest, Error, Index,
    LayerNormalizationArithmetic, LinearArithmetic, LinearOperator, LinearSpec, NeuralBackend,
    ParameterSpec, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::vision_traversal::{VisionAdvance, VisionContinuation};

use super::{PreparedGguf, PreparedSafetensors, Vision};

impl PreparedSafetensors {
    /// Replaces each image placeholder in a text batch with its projected image feature.
    /// Feature rows follow the placeholder order across batch elements.
    pub fn embed_with_image_features<B>(
        &self,
        tokens: &[u32],
        batch: i32,
        features: &B::Tensor,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        let mask = tokens
            .iter()
            .map(|&token| i32::from(token == self.image_token_id))
            .collect::<Vec<_>>();
        let selected = mask.iter().filter(|&&value| value == 1).count();
        let invalid = || Error::backend("Inkling 2 image features do not match the placeholders");
        let count = i32::try_from(selected).map_err(Error::from)?;
        let width = i32::try_from(self.vision.text_hidden_size).map_err(Error::from)?;
        if count == 0 || features.shape() != [count, width] {
            return Err(invalid());
        }
        let embedded = self
            .decoder()
            .embed::<B>(tokens, batch, materialization, context)?;
        let mask = B::Tensor::from_i32_slice(&mask, &[batch, embedded.dim(1)], context)?
            .equal_i32(1, context)?;
        let dtype = embedded.element_type().ok_or_else(invalid)?;
        embedded.masked_scatter(&mask, &features.cast_float(dtype, context)?, context)
    }

    /// Encodes a single preprocessed image. The normalized NHWC tiles have shape
    /// `[grid_height * grid_width, tile_size, tile_size, 3]` in raster order.
    /// Returns one decoder-width feature per tile in that same order.
    pub fn encode_image<B>(
        &self,
        tiles: &B::Tensor,
        grid_height: usize,
        grid_width: usize,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        encode_image::<B>(
            &self.vision,
            self.vision_source().as_ref(),
            VisionLayout::Safetensors,
            tiles,
            [grid_height, grid_width],
            materialization,
            context,
        )
    }
}

impl PreparedGguf {
    /// Encodes normalized NHWC tiles with the admitted GGUF vision projector.
    pub fn encode_image<B>(
        &self,
        tiles: &B::Tensor,
        grid_height: usize,
        grid_width: usize,
        materialization: &B::MaterializationContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
    {
        let (source, vision) = self
            .projector()
            .zip(self.vision.as_ref())
            .ok_or_else(|| Error::backend("Inkling 2 GGUF has no admitted vision projector"))?;
        encode_image::<B>(
            vision,
            source.as_ref(),
            VisionLayout::Gguf,
            tiles,
            [grid_height, grid_width],
            materialization,
            context,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum VisionLayout {
    Safetensors,
    Gguf,
}

impl VisionLayout {
    pub(super) fn parameter_unit(self, key: &str, layers: usize) -> Result<VisionUnit, Error> {
        let (block, projector) = match self {
            Self::Safetensors => (
                key.strip_prefix("model.visual.backbone.layers."),
                key.starts_with("model.visual.proj_"),
            ),
            Self::Gguf => (key.strip_prefix("v.blk."), key.starts_with("mm.")),
        };
        if projector {
            return Ok(VisionUnit::Projector);
        }
        match block {
            Some(block) => block
                .split_once('.')
                .and_then(|(index, _)| index.parse::<usize>().ok())
                .filter(|&index| index < layers)
                .map(VisionUnit::Block)
                .ok_or_else(|| {
                    Error::backend(format!("invalid Inkling 2 vision block parameter {key}"))
                }),
            None => Ok(VisionUnit::Stem),
        }
    }
}

pub(super) fn projector_normalization(
    patch_dtype: Option<TensorElementType>,
    patch_shape: &[i32],
) -> LayerNormalizationArithmetic {
    match patch_dtype {
        Some(TensorElementType::Bf16) => LayerNormalizationArithmetic::CascadedMoments,
        Some(TensorElementType::F32)
            if matches!(patch_shape, [width, 3, height, columns]
                if *width > 0 && width % 32 == 0 && *height > 0 && height == columns) =>
        {
            LayerNormalizationArithmetic::BlockedFloat32
        }
        _ => LayerNormalizationArithmetic::Native,
    }
}

fn encode_image<B>(
    vision: &Vision,
    source: &dyn CheckpointSource,
    layout: VisionLayout,
    tiles: &B::Tensor,
    grid: [usize; 2],
    materialization: &B::MaterializationContext,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error>
where
    B: CheckpointParameterBackend<MaterializedWeight = <B as NeuralBackend>::Tensor>,
{
    encode_bound_image::<B>(
        vision,
        layout,
        tiles,
        grid,
        |key| {
            let lease = source
                .acquire_lease(TensorReadRequest {
                    key: key.into(),
                    selection: TensorSelection::Full,
                    policy: ReadPolicy::RequireBounded,
                })
                .map_err(Error::from)?;
            let pending = B::materialize(lease, materialization)
                .map_err(oi_kit_inference_nn::Error::classified)?;
            B::finish_materialization(pending).map_err(oi_kit_inference_nn::Error::classified)
        },
        context,
    )
}

fn vision_key(layout: VisionLayout, name: &str) -> Result<String, Error> {
    match layout {
        VisionLayout::Safetensors => Ok(format!("model.visual.{name}")),
        VisionLayout::Gguf => gguf_key(name),
    }
}

pub(super) trait VisionWeights<T> {
    fn weight(&self, key: &str) -> Result<T, Error>;
}

struct Lookup<F>(F);

impl<T, F: Fn(&str) -> Result<T, Error>> VisionWeights<T> for Lookup<F> {
    fn weight(&self, key: &str) -> Result<T, Error> {
        (self.0)(key)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VisionUnit {
    Stem,
    Block(usize),
    Projector,
}

impl VisionUnit {
    pub(super) fn ordinal(self, layers: usize) -> usize {
        match self {
            Self::Stem => 0,
            Self::Block(index) => index + 1,
            Self::Projector => layers + 1,
        }
    }
}

pub(super) struct VisionExecution<'a, T> {
    vision: &'a Vision,
    layout: VisionLayout,
    grid: [usize; 2],
    activation: T,
    tower: Option<std::sync::Arc<Tower<T>>>,
    next: VisionUnit,
}

impl<'a, T: Tensor> VisionExecution<'a, T> {
    pub(super) fn new(
        vision: &'a Vision,
        layout: VisionLayout,
        tiles: &T,
        grid: [usize; 2],
    ) -> Self {
        Self {
            vision,
            layout,
            grid,
            activation: tiles.clone(),
            tower: None,
            next: VisionUnit::Stem,
        }
    }

    fn step<B: NeuralBackend<Tensor = T>>(
        &self,
        load_weight: &dyn Fn(&str) -> Result<T, Error>,
        context: &T::Context,
    ) -> Result<VisionAdvance<Self, T>, Error> {
        let Some(tower) = &self.tower else {
            let (activation, tower) = prepare_tower::<B>(
                self.vision,
                self.layout,
                &self.activation,
                self.grid,
                load_weight,
                context,
            )?;
            return Ok(VisionAdvance::Continue(Self {
                vision: self.vision,
                layout: self.layout,
                grid: self.grid,
                activation,
                tower: Some(std::sync::Arc::new(tower)),
                next: if self.vision.num_hidden_layers == 0 {
                    VisionUnit::Projector
                } else {
                    VisionUnit::Block(0)
                },
            }));
        };
        let ops = VisionOperators::<B>::new(
            self.vision,
            self.layout,
            tower.dtype,
            tower.normalization,
            load_weight,
            context,
        );
        match self.next {
            VisionUnit::Block(index) => {
                let activation = tower_block(tower, index, &self.activation, &ops)?;
                let next = if index + 1 == self.vision.num_hidden_layers {
                    VisionUnit::Projector
                } else {
                    VisionUnit::Block(index + 1)
                };
                Ok(VisionAdvance::Continue(Self {
                    vision: self.vision,
                    layout: self.layout,
                    grid: self.grid,
                    activation,
                    tower: self.tower.clone(),
                    next,
                }))
            }
            VisionUnit::Projector => {
                tower_projector(tower, &self.activation, &ops).map(VisionAdvance::Projected)
            }
            VisionUnit::Stem => Err(Error::backend(
                "Inkling 2 vision already completed its stem",
            )),
        }
    }
}

impl<B, U> VisionContinuation<B, U> for VisionExecution<'_, B::Tensor>
where
    B: NeuralBackend,
    U: VisionWeights<B::Tensor>,
{
    type Unit = VisionUnit;

    fn next_unit(&self) -> Self::Unit {
        self.next
    }

    fn activation(&self) -> &B::Tensor {
        &self.activation
    }

    fn retained(&self) -> impl Iterator<Item = &B::Tensor> {
        self.tower.iter().flat_map(|tower| {
            tower
                .merge_rows
                .iter()
                .chain(tower.native_rotary.iter().flat_map(|(cos, sin)| [cos, sin]))
        })
    }

    fn submit(
        &self,
        unit: &mut U,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionAdvance<Self, B::Tensor>, Error> {
        self.step::<B>(&|key| unit.weight(key), context)
    }
}

pub(super) fn encode_bound_image<B: NeuralBackend>(
    vision: &Vision,
    layout: VisionLayout,
    tiles: &B::Tensor,
    [grid_height, grid_width]: [usize; 2],
    load_weight: impl Fn(&str) -> Result<B::Tensor, Error>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let mut current = VisionExecution::new(vision, layout, tiles, [grid_height, grid_width]);
    let mut weights = Lookup(load_weight);
    loop {
        match <VisionExecution<'_, B::Tensor> as VisionContinuation<B, _>>::submit(
            &current,
            &mut weights,
            context,
        )? {
            VisionAdvance::Continue(next) => current = next,
            VisionAdvance::Projected(rows) => return Ok(rows),
        }
    }
}

struct Tower<T> {
    dtype: TensorElementType,
    normalization: LayerNormalizationArithmetic,
    tile_count: i32,
    patches_per_tile: i32,
    sequence: i32,
    width: i32,
    heads: i32,
    dim: i32,
    merge_rows: Option<T>,
    cosines: Vec<f32>,
    sines: Vec<f32>,
    native_rotary: Option<(T, T)>,
}

struct VisionOperators<'a, B: NeuralBackend> {
    vision: &'a Vision,
    layout: VisionLayout,
    dtype: TensorElementType,
    normalization: LayerNormalizationArithmetic,
    load_weight: &'a dyn Fn(&str) -> Result<B::Tensor, Error>,
    context: &'a <B::Tensor as Tensor>::Context,
}

impl<'a, B: NeuralBackend> VisionOperators<'a, B> {
    fn new(
        vision: &'a Vision,
        layout: VisionLayout,
        dtype: TensorElementType,
        normalization: LayerNormalizationArithmetic,
        load_weight: &'a dyn Fn(&str) -> Result<B::Tensor, Error>,
        context: &'a <B::Tensor as Tensor>::Context,
    ) -> Self {
        Self {
            vision,
            layout,
            dtype,
            normalization,
            load_weight,
            context,
        }
    }

    fn load(&self, name: &str) -> Result<B::Tensor, Error> {
        (self.load_weight)(&vision_key(self.layout, name)?)?.cast_float(self.dtype, self.context)
    }

    fn linear(&self, input: &B::Tensor, path: &str, biased: bool) -> Result<B::Tensor, Error> {
        let Self {
            vision,
            layout,
            dtype,
            load_weight,
            context,
            ..
        } = *self;
        let rounded_bf16 = dtype == TensorElementType::Bf16;
        let key = vision_key(layout, &format!("{path}.weight"))?;
        let bias_key = biased
            .then(|| vision_key(layout, &format!("{path}.bias")))
            .transpose()?;
        let packed = super::gguf::packed_projector_spec(
            &vision.packed_projections,
            &key,
            bias_key.as_deref(),
            Some(input.dim(0)),
        )?;
        let weight = load_weight(&key)?;
        let bias = bias_key
            .as_deref()
            .map(|key| load_weight(key)?.cast_float(dtype, context))
            .transpose()?;
        let (spec, weight, input) = if let Some(spec) = packed {
            (
                spec,
                weight,
                input.cast_float(TensorElementType::F32, context)?,
            )
        } else {
            let weight = weight.cast_float(dtype, context)?;
            let input = if vision.q8_input_projections.contains(&key) {
                oi_kit_inference_nn::arithmetic::gguf_q8_dot_input(input, context)?
            } else {
                input.clone()
            };
            let Some(bias_name) = bias_key.as_deref().filter(|_| rounded_bf16) else {
                return B::Tensor::linear(&input, &weight, bias.as_ref(), context);
            };
            let spec = LinearSpec {
                input: weight.dim(1),
                output: weight.dim(0),
                weight: ParameterSpec::trainable(&key).map_err(Error::invalid_input_source)?,
                bias: Some(
                    ParameterSpec::trainable(bias_name).map_err(Error::invalid_input_source)?,
                ),
                format: oi_kit_inference_nn::LinearFormatSpec::unscaled(
                    oi_kit_inference_checkpoint::LinearFormat::Dense,
                )?
                .with_arithmetic(LinearArithmetic::RowMajorAffine)?,
            };
            (spec, weight, input)
        };
        let mut projection = B::linear(spec, context)?;
        let mut parameters = std::collections::BTreeMap::from([(key, weight)]);
        parameters.extend(bias_key.zip(bias));
        publish_parameter_replacements(&mut projection, &parameters);
        projection
            .forward(&input, context)?
            .cast_float(dtype, context)
    }

    fn norm(&self, input: &B::Tensor, path: &str) -> Result<B::Tensor, Error> {
        B::Tensor::layer_norm(
            input,
            Some(&self.load(&format!("{path}.weight"))?),
            Some(&self.load(&format!("{path}.bias"))?),
            self.vision.layer_norm_eps,
            self.normalization,
            self.context,
        )
    }

    fn gelu(&self, input: &B::Tensor) -> Result<B::Tensor, Error> {
        if self.normalization == LayerNormalizationArithmetic::BlockedFloat32 {
            B::ordered_f32_gelu(input, self.context)
        } else {
            B::Tensor::gelu(input, self.context)
        }
    }
}

fn prepare_tower<B: NeuralBackend>(
    vision: &Vision,
    layout: VisionLayout,
    tiles: &B::Tensor,
    [grid_height, grid_width]: [usize; 2],
    load_weight: &dyn Fn(&str) -> Result<B::Tensor, Error>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<(B::Tensor, Tower<B::Tensor>), Error> {
    let malformed = || Error::backend("Inkling 2 image grid and normalized tile shape disagree");
    let tile_count = grid_height
        .checked_mul(grid_width)
        .filter(|&n| n != 0)
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(malformed)?;
    let dimension = |size| i32::try_from(size).map_err(Error::from);
    let patch = dimension(vision.native_patch_size)?;
    let merge = dimension(vision.adapter_merge_size)?;
    let width = dimension(vision.hidden_size)?;
    let heads = dimension(vision.num_attention_heads)?;
    let patch_width = patch
        .checked_mul(patch)
        .and_then(|area| area.checked_mul(3))
        .ok_or_else(malformed)?;
    let dim = width / heads;
    let tile_size = patch.checked_mul(merge).ok_or_else(malformed)?;
    let patches_per_tile = merge.checked_mul(merge).ok_or_else(malformed)?;
    let patch_count = tile_count
        .checked_mul(patches_per_tile)
        .ok_or_else(malformed)?;
    let sequence = patch_count.checked_add(1).ok_or_else(malformed)?;
    if tiles.shape() != [tile_count, tile_size, tile_size, 3] {
        return Err(malformed());
    }
    const PATCH: &str = "backbone.embeddings.patch_embedding.weight";
    let patch_weight = load_weight(&vision_key(layout, PATCH)?)?;
    let patch_dtype = patch_weight.element_type();
    let normalization = projector_normalization(patch_dtype, patch_weight.shape());
    let ordered = normalization == LayerNormalizationArithmetic::BlockedFloat32;
    let dtype = match patch_dtype {
        Some(TensorElementType::Bf16) => TensorElementType::Bf16,
        Some(TensorElementType::F16 | TensorElementType::F32) => TensorElementType::F32,
        _ => {
            return Err(Error::backend(
                "Inkling 2 image patch weights require floating values",
            ));
        }
    };
    let planar_patches = patch_weight.shape() == [width, 3, patch, patch];
    let ordered_planar = planar_patches && patch_dtype == Some(TensorElementType::F32);
    let patch_weight = patch_weight.cast_float(dtype, context)?;
    let patch_weight = if ordered_planar {
        patch_weight.reshape(&[width, patch_width], context)?
    } else if planar_patches {
        patch_weight
            .transpose_axes(&[0, 2, 3, 1], context)?
            .reshape(&[width, patch_width], context)?
    } else if patch_weight.shape() == [width, patch_width] {
        patch_weight
    } else {
        return Err(malformed());
    };
    let rounded_bf16 = dtype == TensorElementType::Bf16;
    let ops = VisionOperators::<B>::new(vision, layout, dtype, normalization, load_weight, context);
    let patches = tiles
        .cast_float(dtype, context)?
        .reshape(&[tile_count, merge, patch, merge, patch, 3], context)?
        .swap_axes(2, 3, context)?
        .reshape(&[patch_count, patch, patch, 3], context)?;
    let patches = if ordered_planar {
        patches.transpose_axes(&[0, 3, 1, 2], context)?
    } else {
        patches
    }
    .reshape(&[patch_count, patch_width], context)?;
    let patches = if planar_patches && !rounded_bf16 {
        // Planar convolution uses binary16 samples in its explicitly lowered patch matrix.
        patches
            .cast_float(TensorElementType::F16, context)?
            .cast_float(dtype, context)?
    } else {
        patches
    };
    let patches = if ordered_planar {
        ordered_f32::project_half_rounded_rows(&patches, &patch_weight, context)?
    } else {
        B::Tensor::linear(&patches, &patch_weight, None, context)?
    };
    let merge_size = vision.adapter_merge_size;
    let mut positions = (0..grid_height)
        .flat_map(move |row| {
            (0..grid_width).flat_map(move |col| {
                (0..merge_size).flat_map(move |y| {
                    (0..merge_size).map(move |x| (row * merge_size + y, col * merge_size + x))
                })
            })
        })
        .collect::<Vec<_>>();
    let side = vision.posemb_grid_size;
    let table = ops.load("backbone.embeddings.position_embedding")?;
    let target = [grid_height * merge_size, grid_width * merge_size];
    let positions_embed = if ordered {
        ordered_f32::bilinear_table(&table, [side, side], target, &positions, context)?
    } else {
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for &(row, col) in &positions {
            let ys = interpolation_taps(row, target[0], side);
            let xs = interpolation_taps(col, target[1], side);
            for (y, yw) in ys {
                for (x, xw) in xs {
                    indices.push(dimension(y * side + x)?);
                    weights.push(yw * xw);
                }
            }
        }
        let indices = B::Tensor::from_i32_slice(&indices, &[patch_count, 4], context)?;
        let weights = B::Tensor::from_f32_slice(&weights, &[patch_count, 4, 1], context)?;
        let corners = table
            .take_axis(&indices, 0, context)?
            .cast_float(TensorElementType::F32, context)?
            .multiply(&weights, context)?;
        B::Tensor::sum_axis(&corners, 1, false, context)?.cast_float(dtype, context)?
    };
    let class = ops
        .load("backbone.embeddings.class_embedding")?
        .add(
            &ops.load("backbone.embeddings.cls_position_embedding")?,
            context,
        )?
        .reshape(&[1, width], context)?;
    let input = B::Tensor::concatenate(
        &[class, patches.add(&positions_embed, context)?],
        0,
        context,
    )?;
    let mut hidden = ops.norm(&input, "backbone.ln_pre")?;
    let merge_rows = if ordered {
        // The transformer reduces across raster-ordered patches. The final
        // projector concatenates features in tile order and excludes CLS.
        let merge_rows = positions
            .iter()
            .map(|&(y, x)| dimension(1 + y * grid_width * merge_size + x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut raster_rows = vec![0; sequence as usize];
        for (index, &row) in (1..sequence).zip(&merge_rows) {
            raster_rows[row as usize] = index;
        }
        let raster_rows = B::Tensor::from_i32_slice(&raster_rows, &[sequence], context)?;
        hidden = hidden.take_axis(&raster_rows, 0, context)?;
        positions.sort_unstable();
        Some(B::Tensor::from_i32_slice(
            &merge_rows,
            &[patch_count],
            context,
        )?)
    } else {
        None
    };

    let base = vision
        .rope_parameters
        .as_ref()
        .map_or(10_000.0, |rope| rope.rope_theta);
    let mut cosines = Vec::new();
    let mut sines = Vec::new();
    let class_and_patches =
        std::iter::once((0, 0)).chain(positions.into_iter().map(|(row, col)| (row + 1, col + 1)));
    let quarter = dim / 4;
    let ordered_rotary = ordered.then(|| {
        let coordinates = grid_height.max(grid_width) * merge_size + 1;
        recurrent_rotary_tables(coordinates, (dim / 2) as usize, base, 1.0, 0)
    });
    let frequencies = (0..quarter)
        .map(|index| {
            let exponent = index as f32 / quarter as f32;
            if rounded_bf16 {
                base.powf(exponent).recip()
            } else {
                base.powf(-exponent)
            }
        })
        .collect::<Vec<_>>();
    for (row, col) in class_and_patches {
        for axis in [col, row] {
            if let Some(tables) = &ordered_rotary {
                let row = axis * quarter as usize;
                for &(sine, cosine) in &tables[row..][..quarter as usize] {
                    sines.push(sine);
                    cosines.push(cosine);
                }
                continue;
            }
            for frequency in &frequencies {
                let (sine, cosine) = (axis as f32 * frequency).sin_cos();
                cosines.push(cosine);
                sines.push(sine);
            }
        }
    }
    let native_rotary = if ordered {
        None
    } else {
        let shape = [sequence, 1, dim / 2];
        Some((
            B::Tensor::from_f32_slice(&cosines, &shape, context)?,
            B::Tensor::from_f32_slice(&sines, &shape, context)?,
        ))
    };
    Ok((
        hidden,
        Tower {
            dtype,
            normalization,
            tile_count,
            patches_per_tile,
            sequence,
            width,
            heads,
            dim,
            merge_rows,
            cosines,
            sines,
            native_rotary,
        },
    ))
}

fn tower_block<B: NeuralBackend>(
    tower: &Tower<B::Tensor>,
    index: usize,
    hidden: &B::Tensor,
    ops: &VisionOperators<'_, B>,
) -> Result<B::Tensor, Error> {
    let Tower {
        dtype,
        normalization,
        sequence,
        width,
        heads,
        dim,
        native_rotary,
        cosines,
        sines,
        ..
    } = tower;
    let (dtype, sequence, width, heads, dim) = (*dtype, *sequence, *width, *heads, *dim);
    let rounded_bf16 = dtype == TensorElementType::Bf16;
    let ordered = *normalization == LayerNormalizationArithmetic::BlockedFloat32;
    let attention_scale = (dim as f32).sqrt().recip();
    let context = ops.context;
    let root = format!("backbone.layers.{index}");
    let input = ops.norm(hidden, &format!("{root}.ln_1"))?;
    let project = |name, rotary| {
        let projected = ops
            .linear(&input, &format!("{root}.self_attn.{name}"), true)?
            .reshape(&[sequence, heads, dim], context)?;
        let projected = if rotary {
            if let Some((cosines, sines)) = native_rotary {
                rotate(&projected, cosines, sines, context)?.cast_float(dtype, context)?
            } else {
                ordered_f32::rotate_interleaved(&projected, cosines, sines, context)?
            }
        } else {
            projected
        };
        projected
            .transpose_axes(&[1, 0, 2], context)?
            .expand_dims(0, context)
    };
    let q = project("q_proj", true)?;
    let k = project("k_proj", true)?;
    let v = project("v_proj", false)?;
    let attended = if ordered {
        ordered_f32::unmasked_self_attention(&q, &k, &v, attention_scale, context)?
    } else {
        B::attention_with_sinks(
            AttentionRequest {
                arithmetic: if rounded_bf16 {
                    AttentionArithmetic::InputScores
                } else {
                    AttentionArithmetic::Fused
                },
                queries: q,
                keys: k,
                values: v,
                scale: attention_scale,
                softcap: None,
                mask: None,
                sinks: None,
            },
            context,
        )?
    }
    .transpose_axes(&[0, 2, 1, 3], context)?
    .reshape(&[sequence, width], context)?;
    let attended = ops
        .linear(&attended, &format!("{root}.self_attn.out_proj"), true)?
        .multiply(&ops.load(&format!("{root}.ls_1.gamma"))?, context)?;
    let hidden = hidden.add(&attended, context)?;

    let input = ops.norm(&hidden, &format!("{root}.ln_2"))?;
    let expanded = ops.linear(&input, &format!("{root}.mlp.c_fc"), true)?;
    let activated = ops.gelu(&expanded)?;
    let mlp = ops
        .linear(&activated, &format!("{root}.mlp.c_proj"), true)?
        .multiply(&ops.load(&format!("{root}.ls_2.gamma"))?, context)?;
    hidden.add(&mlp, context)
}

fn tower_projector<B: NeuralBackend>(
    tower: &Tower<B::Tensor>,
    hidden: &B::Tensor,
    ops: &VisionOperators<'_, B>,
) -> Result<B::Tensor, Error> {
    let (width, patches_per_tile, sequence, tile_count) = (
        tower.width,
        tower.patches_per_tile,
        tower.sequence,
        tower.tile_count,
    );
    let vision = ops.vision;
    let context = ops.context;
    let malformed = || Error::backend("Inkling 2 projector merge width overflowed");
    let merged_width = width.checked_mul(patches_per_tile).ok_or_else(malformed)?;
    let patches = if let Some(rows) = &tower.merge_rows {
        hidden.take_axis(rows, 0, context)?
    } else {
        hidden.index(&[Index::Range(1, sequence)], context)?
    };
    let grouped = patches.reshape(&[tile_count, merged_width], context)?;
    let projected = ops.linear(&grouped, "proj_in", vision.projector_bias)?;
    let activated = ops.gelu(&projected)?;
    ops.linear(&activated, "proj_out", vision.projector_bias)
}

fn gguf_key(name: &str) -> Result<String, Error> {
    let pinned = match name {
        "backbone.embeddings.class_embedding" => "v.class_embd",
        "backbone.embeddings.cls_position_embedding" => "v.class_position_embd.weight",
        "backbone.embeddings.patch_embedding.weight" => "v.patch_embd.weight",
        "backbone.embeddings.position_embedding" => "v.position_embd.weight",
        "backbone.ln_pre.weight" => "v.pre_ln.weight",
        "backbone.ln_pre.bias" => "v.pre_ln.bias",
        "proj_in.weight" => "mm.1.weight",
        "proj_out.weight" => "mm.2.weight",
        _ => "",
    };
    if !pinned.is_empty() {
        return Ok(pinned.into());
    }
    let missing = || Error::backend(format!("no GGUF vision parameter for {name}"));
    let (layer, parameter) = name
        .strip_prefix("backbone.layers.")
        .and_then(|rest| rest.split_once('.'))
        .ok_or_else(missing)?;
    let (component, suffix) = parameter.rsplit_once('.').ok_or_else(missing)?;
    let translated = match component {
        "ln_1" => "ln1",
        "ln_2" => "ln2",
        "ls_1" => return Ok(format!("v.blk.{layer}.ls1.weight")),
        "ls_2" => return Ok(format!("v.blk.{layer}.ls2.weight")),
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.out_proj" => "attn_out",
        "mlp.c_fc" => "ffn_up",
        "mlp.c_proj" => "ffn_down",
        _ => return Err(missing()),
    };
    Ok(format!("v.blk.{layer}.{translated}.{suffix}"))
}

fn interpolation_taps(index: usize, size: usize, side: usize) -> [(usize, f32); 2] {
    let position = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let lower = position.floor();
    let fraction = position - lower;
    let clamp = |index: f32| index.clamp(0.0, (side - 1) as f32) as usize;
    [
        (clamp(lower), 1.0 - fraction),
        (clamp(lower + 1.0), fraction),
    ]
}

fn rotate<T: Tensor>(input: &T, cosines: &T, sines: &T, context: &T::Context) -> Result<T, Error> {
    let [sequence, heads, dim] = <[i32; 3]>::try_from(input.shape())
        .map_err(|_| Error::backend("expected packed query or key vision heads"))?;
    let input = input
        .cast_float(TensorElementType::F32, context)?
        .reshape(&[sequence, heads, dim / 2, 2], context)?;
    let left = input.index(
        &[Index::Full, Index::Full, Index::Full, Index::At(0)],
        context,
    )?;
    let right = input.index(
        &[Index::Full, Index::Full, Index::Full, Index::At(1)],
        context,
    )?;
    let real = left
        .multiply(cosines, context)?
        .subtract(&right.multiply(sines, context)?, context)?;
    let imaginary = right
        .multiply(cosines, context)?
        .add(&left.multiply(sines, context)?, context)?;
    T::stack(&[real, imaginary], 3, context)?.reshape(&[sequence, heads, dim], context)
}
