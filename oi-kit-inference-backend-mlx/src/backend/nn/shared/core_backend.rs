use super::*;
use super::{operators::*, parameters::*};

/// MLX failure while lowering a neutral checkpoint lease or recipe.
#[derive(Debug, thiserror::Error)]
pub enum MlxParameterError {
    /// Neutral lease conversion or MLX checkpoint submission failed.
    #[error(transparent)]
    CheckpointMaterialization(
        #[from] crate::backend::runtime::checkpoint::store::CheckpointMaterializationError,
    ),
    /// A neutral derived-weight recipe could not be lowered.
    #[error(transparent)]
    Recipe(#[from] crate::backend::runtime::checkpoint::recipe::WeightRecipeError),
    /// Final stream-to-stream weight copy failed.
    #[error(transparent)]
    Mlx(#[from] safemlx::error::Exception),
}

impl oi_kit_inference_nn::ClassifiedError for MlxParameterError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::CheckpointMaterialization(e) => e.failure_kind(),
            Self::Recipe(e) => e.failure_kind(),
            Self::Mlx(_) => BackendFailureKind::Other,
        }
    }
}

impl CheckpointParameterBackend for MlxNeuralBackend {
    type Parameter = MlxTensor;
    type MaterializedWeight = MlxTensor;
    type MaterializationContext =
        crate::backend::runtime::checkpoint::store::MlxParameterMaterializationContext;
    type Materialization = crate::backend::runtime::checkpoint::store::WeightMaterialization;
    type ParameterError = MlxParameterError;

    fn preflight_recipe(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<(), Self::ParameterError> {
        crate::backend::runtime::checkpoint::recipe::preflight_mlx_recipe(recipe, source)?;
        Ok(())
    }

    fn materialize(
        lease: oi_kit_inference_checkpoint::store::CheckpointLease,
        context: &Self::MaterializationContext,
    ) -> Result<Self::Materialization, Self::ParameterError> {
        Ok(context
            .weight_lease(lease)?
            .materialize(context.source_stream(), context.execution_stream())?)
    }

    fn materialize_recipe(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
        context: &Self::MaterializationContext,
    ) -> Result<Self::Materialization, Self::ParameterError> {
        use crate::backend::runtime::checkpoint::recipe::MlxWeightRecipeExt;

        let pending = recipe.prepare_materialization(source, context)?;
        let (output, sources) = pending.into_parts();
        let prepared =
            crate::backend::runtime::checkpoint::store::WeightMaterialization::prepare_retained(
                vec![output],
                sources,
            )?;
        let output = if context.source_stream() == context.execution_stream() {
            prepared.inputs()[0].clone()
        } else {
            prepared.inputs()[0].ensure_device_storage(context.execution_stream())?
        };
        Ok(prepared.submit_outputs(vec![output])?)
    }

    fn materialize_recipe_with_layout(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
        layout: oi_kit_inference_nn::ParameterStorageLayout,
        context: &Self::MaterializationContext,
    ) -> Result<Self::Materialization, Self::ParameterError> {
        use crate::backend::runtime::checkpoint::{
            recipe::{copy_parameter_storage, DirectRecipeRead},
            store::WeightMaterialization,
        };
        let Some(read) = DirectRecipeRead::prepare_with_layout(recipe, source, layout)? else {
            return Self::materialize_recipe(recipe, source, context);
        };
        let inputs = DirectRecipeRead::materialize_many(vec![read], context.source_stream())?;
        let prepared = WeightMaterialization::prepare_retained(inputs, Vec::new())?;
        let output = if context.source_stream() == context.execution_stream() {
            prepared.inputs()[0].clone()
        } else {
            copy_parameter_storage(&prepared.inputs()[0], layout, context.execution_stream())?
        };
        Ok(prepared.submit_outputs(vec![output])?)
    }

    fn materialized_weight(materialization: &Self::Materialization) -> &Self::MaterializedWeight {
        MlxTensor::ref_cast(materialization.output())
    }

    fn finish_materialization(
        materialization: Self::Materialization,
    ) -> Result<Self::MaterializedWeight, Self::ParameterError> {
        Ok(MlxTensor::from_array(materialization.synchronize()?))
    }

    fn share_materialized_weight(
        weight: &Self::MaterializedWeight,
    ) -> Result<Self::MaterializedWeight, Self::ParameterError> {
        Ok(weight.clone())
    }

    fn validate_bind(
        parameter: &Self::Parameter,
        weight: &Self::MaterializedWeight,
    ) -> Result<(), Self::ParameterError> {
        if parameter.as_array().shape() != weight.as_array().shape() {
            return Err(MlxParameterError::Mlx(safemlx::error::Exception::custom(
                format!(
                    "parameter shape {:?} does not match materialized weight {:?}",
                    parameter.as_array().shape(),
                    weight.as_array().shape()
                ),
            )));
        }
        Ok(())
    }

    fn bind(parameter: &mut Self::Parameter, weight: Self::MaterializedWeight) {
        *parameter = weight;
    }
}

impl NeuralBackend for MlxNeuralBackend {
    fn mechanism_memory_in_context(
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
        context: &Stream,
    ) -> Result<oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract, ComputeError> {
        let device = context
            .get_device()
            .and_then(|device| device.get_type())
            .map_err(ComputeError::backend)?;
        crate::backend::nn::memory::describe_for_device(invocation, device)
    }

    fn segmented_attention_memory(
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
        context: &Stream,
    ) -> Result<oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract, ComputeError> {
        // The ordinary MLX segmented primitive invokes native SDPA for each
        // segment. Slicing and final concatenation are outside this contract.
        let device = context
            .get_device()
            .and_then(|d| d.get_type())
            .map_err(ComputeError::classified)?;
        crate::backend::nn::memory::describe_unmasked_segment(invocation, device)
    }

    fn mechanism_memory(
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
    ) -> Result<oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract, ComputeError> {
        crate::backend::nn::memory::describe(invocation)
    }

    const OPERATOR_CAPABILITIES: oi_kit_inference_nn::NeuralOperatorCapabilities =
        oi_kit_inference_nn::NeuralOperatorCapabilities::ALL;

    type Tensor = MlxTensor;
    type Linear = MlxLinear;
    type Embedding = MlxEmbedding;
    type Normalization = MlxRmsNorm;
    type Rotary = MlxRotary;
    type ParallelContext = Group;

    fn linear(spec: LinearSpec, context: &Stream) -> Result<MlxLinear, ComputeError> {
        let mut module = compute(common::linear::PhysicalLinear::unloaded(
            spec.input,
            spec.output,
            spec.bias.is_some(),
            spec.format.encoding(),
            context,
        ))?;
        if spec.format.global_scale().is_some() && module.global_scale.as_ref().is_none() {
            module.global_scale = crate::backend::nn::module::PhysicalParam::unloaded_some(
                &[],
                safemlx::Dtype::Float32,
                context,
            )
            .map_err(ComputeError::classified)?;
        }
        module.exact_zero_inputs = spec.format.exact_zero_inputs()
            && spec
                .format
                .compute_element()
                .is_none_or(|element| element == oi_kit_inference_nn::TensorElementType::F32);
        module.q8_reduction = spec.format.arithmetic().q8_reduction();
        module.nvfp4_outer_factor = spec.format.nvfp4_outer_factor();
        let mut topology = parameter_topology(&module, spec.weight, spec.bias, &spec.format)?;
        if spec.format.encoding() == oi_kit_inference_checkpoint::LinearFormat::Dense
            && spec.format.compute_element() == Some(oi_kit_inference_nn::TensorElementType::Bf16)
        {
            if let Some(weight) = topology.get_mut("weight").filter(|weight| {
                weight.storage_layout == oi_kit_inference_nn::ParameterStorageLayout::Canonical
            }) {
                weight.storage_layout = oi_kit_inference_nn::ParameterStorageLayout::ProjectionRows;
            }
        }
        if module.prefers_transposed_storage()
            && context
                .get_device()
                .and_then(|d| d.get_type())
                .map_err(ComputeError::classified)?
                == safemlx::DeviceType::Gpu
        {
            for (local, parameter) in &mut topology {
                if matches!(local.as_str(), "weight" | "scales" | "biases") {
                    parameter.storage_layout =
                        oi_kit_inference_nn::ParameterStorageLayout::TransposedMatrix;
                }
            }
        }
        Ok(MlxLinear {
            arithmetic: spec.format.arithmetic(),
            module,
            topology,
            vocabulary_range: None,
        })
    }

    fn embedding(spec: EmbeddingSpec, context: &Stream) -> Result<MlxEmbedding, ComputeError> {
        let module = compute(common::linear::unloaded_embedding(
            spec.vocabulary,
            spec.dimensions,
            spec.format.encoding().weight_quantization(),
            context,
        ))?;
        let topology = parameter_topology(&module, spec.weight, None, &spec.format)?;
        Ok(MlxEmbedding {
            module,
            topology,
            vocabulary: spec.vocabulary,
            vocabulary_range: None,
        })
    }

    fn normalization(
        spec: NormalizationConstructionSpec,
        context: &Stream,
    ) -> Result<MlxRmsNorm, ComputeError> {
        spec.validate()?;
        let (weight, offset) = match spec.scale {
            NormalizationScale::Learned(weight) => (Some(weight), None),
            NormalizationScale::LearnedOffset { weight, offset } => (Some(weight), Some(offset)),
            NormalizationScale::Unit => (None, None),
        };
        let (module, topology) = match weight {
            Some(weight) => {
                let module = compute(nn::RmsNorm::unloaded(
                    spec.dimensions,
                    spec.epsilon,
                    Dtype::Float32,
                    context,
                ))?;
                let topology = exact_parameter_topology(&module, [("weight", weight)])?;
                (Some(module), topology)
            }
            None => (None, BTreeMap::new()),
        };
        Ok(MlxRmsNorm {
            reduction: spec.reduction,
            groups: spec.groups,
            module,
            topology,
            offset,
            dimensions: spec.dimensions,
            epsilon: spec.epsilon,
        })
    }

    fn rotary(
        spec: oi_kit_inference_nn::PreparedRotarySpec,
        context: &Stream,
    ) -> Result<MlxRotary, ComputeError> {
        let native = compute(rope::initialize_rope(&spec, context))?;
        let explicit = if spec.arithmetic != oi_kit_inference_nn::RotaryArithmetic::Native {
            Some(compute(rope::ElementwiseRotary::new(
                &spec, &native, context,
            ))?)
        } else {
            None
        };
        Ok(MlxRotary {
            arithmetic: spec.arithmetic,
            native,
            explicit,
            dimensions: spec.dimensions,
            traditional: spec.traditional,
        })
    }

    fn ordered_codebook_lookup_sum(
        table: &MlxTensor,
        codes: &MlxTensor,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        common::codebooks::ordered_lookup_sum(table, codes, context)
    }

    fn silu(input: MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        compute_tensor(common::layers::silu(input.into_array(), context))
    }

    #[cfg(unix)]
    fn ordered_f32_gelu(input: &MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        oi_kit_inference_nn::arithmetic::ordered_f32::gelu_with_erf(
            input,
            context,
            safemlx::ops::scalar_erf_f32,
        )
    }

    fn gelu_approximate(input: MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        compute_tensor(nn::gelu_approximate(input.into_array(), context))
    }

    fn gelu_approximate_f16(input: MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        compute_tensor(common::layers::gelu_approximate_f16(
            input.into_array(),
            context,
        ))
    }

    fn sigmoid(input: MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        compute_tensor(common::layers::sigmoid(input.into_array(), context))
    }

    fn softplus(input: MlxTensor, beta: f32, context: &Stream) -> Result<MlxTensor, ComputeError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ComputeError::backend(
                "softplus beta must be positive and finite",
            ));
        }
        let input = input.into_array();
        let dtype = input.dtype();
        let wide = compute(input.as_dtype(Dtype::Float32, context))?;
        let scaled = compute(wide.multiply(Array::from_f32(beta), context))?;
        let output = compute(scaled.exp(context))?;
        let output = compute(output.log1p(context))?;
        let output = compute(output.divide(Array::from_f32(beta), context))?;
        let output = compute(safemlx::ops::r#where(
            scaled
                .gt(Array::from_f32(20.0), context)
                .map_err(ComputeError::backend)?,
            &wide,
            output,
            context,
        ))?;
        compute_tensor(output.as_dtype(dtype, context))
    }

    fn exp(input: MlxTensor, context: &Stream) -> Result<MlxTensor, ComputeError> {
        compute_tensor(safemlx::ops::exp(input.into_array(), context))
    }

    fn gated_group_rms_norm(
        input: &MlxTensor,
        gate: &MlxTensor,
        weight: &MlxTensor,
        groups: i32,
        epsilon: f32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let input = input.as_array();
        let gate = gate.as_array();
        let weight = weight.as_array();
        let dtype = input.dtype();
        let shape = input.shape().to_vec();
        let geometry = oi_kit_inference_nn::operation_geometry::GroupedNormalizationGeometry::new(
            &shape,
            gate.shape(),
            groups,
            epsilon,
        )?;
        let width = geometry.width();
        if weight.shape() != [width] {
            return Err(ComputeError::backend(
                "invalid gated grouped RMS normalization geometry",
            ));
        }
        if let Some(output) = compute(super::super::gated_arithmetic::grouped_rms(
            input, gate, weight, groups, epsilon, context,
        ))? {
            return Ok(MlxTensor::from_array(output));
        }
        let input = compute(input.as_dtype(Dtype::Float32, context))?;
        let gate = compute(gate.as_dtype(Dtype::Float32, context))?;
        let gate =
            compute(gate.multiply(compute(safemlx::ops::sigmoid(&gate, context))?, context))?;
        let gated = compute(input.multiply(&gate, context))?;
        let grouped = compute(gated.reshape(&[-1, groups, width / groups], context))?;
        let variance = compute(safemlx::ops::mean_axis(
            compute(grouped.square(context))?,
            -1,
            true,
            context,
        ))?;
        let scale = compute(safemlx::ops::rsqrt(
            compute(variance.add(Array::from_f32(epsilon), context))?,
            context,
        ))?;
        let normalized = compute(grouped.multiply(&scale, context))?;
        let normalized = compute(normalized.reshape(&shape, context))?;
        let normalized = compute(normalized.as_dtype(dtype, context))?;
        compute_tensor(normalized.multiply(weight, context))
    }

    fn l2_normalize(
        input: &MlxTensor,
        epsilon: f32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let input = input.as_array();
        oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(
            input.shape(),
            epsilon,
        )?;
        let squared = compute(input.square(context))?;
        let sum = compute(safemlx::ops::sum_axis(&squared, -1, true, context))?;
        let denominator = compute(sum.add(Array::from_f32(epsilon), context))?;
        compute_tensor(input.multiply(compute(denominator.rsqrt(context))?, context))
    }

    fn output_gated_group_rms_norm(
        input: &MlxTensor,
        gate: &MlxTensor,
        weight: &MlxTensor,
        groups: i32,
        epsilon: f32,
        activation: oi_kit_inference_nn::OutputGateActivation,
        arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let input = input.as_array();
        let gate = gate.as_array();
        let weight = weight.as_array();
        let dtype = input.dtype();
        let shape = input.shape().to_vec();
        let geometry = oi_kit_inference_nn::operation_geometry::GroupedNormalizationGeometry::new(
            &shape,
            gate.shape(),
            groups,
            epsilon,
        )?;
        let width = geometry.width();
        if weight.shape() != [width] {
            return Err(ComputeError::backend(
                "invalid output-gated grouped RMS normalization geometry",
            ));
        }
        let input = compute(input.as_dtype(Dtype::Float32, context))?;
        let grouped = compute(input.reshape(&[-1, groups, width / groups], context))?;
        let variance = compute(safemlx::ops::mean_axis(
            compute(grouped.square(context))?,
            -1,
            true,
            context,
        ))?;
        let scale = compute(safemlx::ops::rsqrt(
            compute(variance.add(Array::from_f32(epsilon), context))?,
            context,
        ))?;
        let normalized = compute(grouped.multiply(&scale, context))?;
        let normalized = compute(normalized.reshape(&shape, context))?;
        let normalized = match arithmetic {
            oi_kit_inference_nn::OutputGatedNormArithmetic::Float32 => normalized,
            oi_kit_inference_nn::OutputGatedNormArithmetic::RoundedNormalization => {
                compute(normalized.as_dtype(dtype, context))?
            }
        };
        let normalized = compute(normalized.multiply(weight, context))?;
        let gate = compute(gate.as_dtype(Dtype::Float32, context))?;
        let activated = compute(safemlx::ops::sigmoid(&gate, context))?;
        let gate = match activation {
            oi_kit_inference_nn::OutputGateActivation::Silu => {
                compute(gate.multiply(activated, context))?
            }
            oi_kit_inference_nn::OutputGateActivation::Sigmoid => activated,
        };
        compute(normalized.multiply(&gate, context))?
            .as_dtype(dtype, context)
            .map(MlxTensor::from_array)
            .map_err(ComputeError::backend)
    }

    fn segmented_attention(
        input: SegmentedAttentionInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        input.validate()?;
        let heads = input.queries.dim(1);
        let query_dimensions = input.queries.dim(2);
        let value_dimensions = input.values.dim(2);
        let mut outputs = Vec::with_capacity(input.segment_lengths.len());
        let mut start = 0i32;
        for &length in input.segment_lengths {
            let end = start + length;
            let prepare = |value: &Array, dimensions: i32| -> Result<Array, ComputeError> {
                let value = compute(value.try_index_device((start..end, .., ..), context))?;
                let value = compute(value.transpose_axes(&[1, 0, 2], context))?;
                compute(value.reshape(&[1, heads, length, dimensions], context))
            };
            let queries = prepare(input.queries.as_array(), query_dimensions)?;
            let keys = prepare(input.keys.as_array(), query_dimensions)?;
            let values = prepare(input.values.as_array(), value_dimensions)?;
            let output = compute(safemlx::fast::scaled_dot_product_attention(
                &queries,
                &keys,
                &values,
                input.scale,
                Option::<ScaledDotProductAttentionMask<'_>>::None,
                Option::<&Array>::None,
                context,
            ))?;
            let output = compute(output.reshape(&[heads, length, value_dimensions], context))?;
            outputs.push(compute(output.transpose_axes(&[1, 0, 2], context))?);
            start = end;
        }
        compute_tensor(concatenate_axis(&outputs, 0, context))
    }

    fn add_residual(
        residual: &MlxTensor,
        branch: &MlxTensor,
        fp32: bool,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let residual = residual.as_array();
        let branch = branch.as_array();
        if fp32 {
            let residual = compute(residual.as_dtype(Dtype::Float32, context))?;
            let branch = compute(branch.as_dtype(Dtype::Float32, context))?;
            compute_tensor(residual.add(branch, context))
        } else {
            compute_tensor(residual.add(branch, context))
        }
    }

    fn gated_delta_scan(
        input: GatedDeltaScanInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<GatedDeltaScanOutput<MlxTensor>, ComputeError> {
        let (state, output) = compute(crate::backend::nn::gated_delta::gated_delta_scan(
            input.query.as_array(),
            input.key.as_array(),
            input.value.as_array(),
            input.log_decay.as_array(),
            input.beta.as_array(),
            input.initial_state.map(|state| state.as_array().clone()),
            context,
        ))?;
        Ok(GatedDeltaScanOutput {
            state: MlxTensor::from_array(state),
            output: MlxTensor::from_array(output),
        })
    }

    fn selective_state_space_scan(
        input: SelectiveStateSpaceScanInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<SelectiveStateSpaceScanOutput<MlxTensor>, ComputeError> {
        let shape = input.values.shape();
        if shape.len() != 4 || input.chunk_size == 0 {
            return Err(ComputeError::backend(
                "selective state-space scan expects rank-four values and nonzero chunks",
            ));
        }
        let [batch, sequence, heads, head_dimensions] =
            <[i32; 4]>::try_from(shape).expect("validated rank-four shape");
        // Validate all strides-independent geometry before native indexing.
        input.memory_invocation(
            input
                .values
                .element_type()
                .ok_or_else(|| ComputeError::backend("unknown selective scan element type"))?,
        )?;
        if let Some(output) = super::super::selective_scan::single_step(&input, context)? {
            return Ok(output);
        }
        let state_dimensions = input.input_state.dim(3);
        let mut state = match input.initial_state {
            Some(state) => compute(state.as_array().as_dtype(Dtype::Float32, context))?,
            None => compute(safemlx::ops::zeros::<f32>(
                &[batch, heads, head_dimensions, state_dimensions],
                context,
            ))?,
        };
        let values = compute(input.values.as_array().as_dtype(Dtype::Float32, context))?;
        let input_state = compute(
            input
                .input_state
                .as_array()
                .as_dtype(Dtype::Float32, context),
        )?;
        let output_state = compute(
            input
                .output_state
                .as_array()
                .as_dtype(Dtype::Float32, context),
        )?;
        let transition = compute(safemlx::ops::exp(
            compute(
                input
                    .transition_log
                    .as_array()
                    .as_dtype(Dtype::Float32, context),
            )?,
            context,
        ))?;
        let transition = compute(transition.multiply(Array::from_f32(-1.0), context))?
            .reshape(&[1, heads, 1, 1], context)
            .map_err(ComputeError::backend)?;
        let skip = compute(input.skip.as_array().as_dtype(Dtype::Float32, context))?
            .reshape(&[1, heads, 1], context)
            .map_err(ComputeError::backend)?;
        let bias = compute(
            input
                .time_step_bias
                .as_array()
                .as_dtype(Dtype::Float32, context),
        )?
        .reshape(&[1, 1, heads], context)
        .map_err(ComputeError::backend)?;
        let mut outputs = Vec::with_capacity(sequence as usize);
        let chunk = i32::try_from(input.chunk_size).unwrap_or(i32::MAX).max(1);
        let evaluate_chunks = sequence > chunk;
        let mut chunk_start = 0;
        while chunk_start < sequence {
            let chunk_end = (chunk_start + chunk).min(sequence);
            for token in chunk_start..chunk_end {
                let value = compute(values.try_index_device((.., token, .., ..), context))?;
                let b = compute(input_state.try_index_device((.., token, .., ..), context))?;
                let c = compute(output_state.try_index_device((.., token, .., ..), context))?;
                let dt = compute(
                    input
                        .time_step
                        .as_array()
                        .try_index_device((.., token..token + 1, ..), context),
                )?;
                let dt = compute(dt.add(&bias, context))?;
                let dt = compute(nn::softplus(dt, context))?;
                let floor = Array::from_f32(input.time_step_floor);
                let dt = compute(maximum(dt, floor, context))?;
                let dt = compute(dt.as_dtype(Dtype::Float32, context))?
                    .reshape(&[batch, heads], context)
                    .map_err(ComputeError::backend)?;
                let dt_transition = compute(dt.reshape(&[batch, heads, 1, 1], context))?;
                let decay = compute(safemlx::ops::exp(
                    compute(dt_transition.multiply(&transition, context))?,
                    context,
                ))?;
                let dt_input = compute(dt.reshape(&[batch, heads, 1], context))?;
                let discretized_b = compute(dt_input.multiply(&b, context))?;
                let value_column = compute(value.try_index_device((.., .., .., NewAxis), context))?;
                let input_row =
                    compute(discretized_b.try_index_device((.., .., NewAxis, ..), context))?;
                let update = compute(value_column.multiply(&input_row, context))?;
                state = compute(compute(state.multiply(&decay, context))?.add(&update, context))?;
                let output_row = compute(c.try_index_device((.., .., NewAxis, ..), context))?;
                let projected = compute(safemlx::ops::sum_axis(
                    compute(state.multiply(&output_row, context))?,
                    -1,
                    false,
                    context,
                ))?;
                let output =
                    compute(projected.add(&compute(value.multiply(&skip, context))?, context))?;
                outputs.push(compute(
                    output.try_index_device((.., NewAxis, .., ..), context),
                )?);
            }
            if evaluate_chunks {
                // Complete both the recurrent carry and emitted outputs before
                // building another chunk. Unevaluated outputs otherwise retain
                // every intermediate recurrent state across the whole prefill.
                compute(safemlx::transforms::eval(
                    std::iter::once(&state).chain(outputs[chunk_start as usize..].iter()),
                ))?;
            }
            chunk_start = chunk_end;
        }
        let output = compute(safemlx::ops::concatenate_axis(&outputs, 1, context))?;
        let output = compute(output.as_dtype(input.values.as_array().dtype(), context))?;
        Ok(SelectiveStateSpaceScanOutput {
            state: MlxTensor::from_array(state),
            output: MlxTensor::from_array(output),
        })
    }

    fn project_gated_product(
        gate: &mut MlxLinear,
        up: &mut MlxLinear,
        input: &MlxTensor,
        policy: GatedProductPolicy,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        if policy == GatedProductPolicy::ordinary_silu()
            && gate.arithmetic == oi_kit_inference_nn::LinearArithmetic::Native
            && up.arithmetic == oi_kit_inference_nn::LinearArithmetic::Native
        {
            if let Some(value) = compute(common::native_quantization::try_packed_gated_decode(
                &gate.module,
                &up.module,
                input.as_array(),
                context,
            ))? {
                return Ok(MlxTensor::from_array(value));
            }
        }
        let gate = gate.forward(input, context)?;
        let up = up.forward(input, context)?;
        Self::gated_product(gate, up, policy, context)
    }

    fn gated_product(
        gate: MlxTensor,
        up: MlxTensor,
        policy: GatedProductPolicy,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        policy.validate()?;
        compute_tensor(common::layers::gated_product(
            gate.into_array(),
            up.into_array(),
            policy,
            context,
        ))
    }

    fn attention(
        queries: MlxTensor,
        keys: MlxTensor,
        values: MlxTensor,
        scale: f32,
        mask: Option<&MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        // MLX requires additive masks to promote to the Q/K/V output dtype.
        // Keep boolean masks boolean: casting them would change their meaning.
        let mask = mask
            .map(|mask| {
                let mask = mask.as_array();
                if mask.dtype() == Dtype::Bool {
                    Ok(mask.clone())
                } else {
                    let dtype = Dtype::from_promoting_types(
                        Dtype::from_promoting_types(
                            queries.as_array().dtype(),
                            keys.as_array().dtype(),
                        ),
                        values.as_array().dtype(),
                    );
                    compute(mask.as_dtype(dtype, context))
                }
            })
            .transpose()?;
        compute_tensor(safemlx::fast::scaled_dot_product_attention(
            queries.into_array(),
            keys.into_array(),
            values.into_array(),
            scale,
            mask.as_ref().map(ScaledDotProductAttentionMask::Array),
            None,
            context,
        ))
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn try_tanh_gated_rms(
        input: &MlxTensor,
        message: &MlxTensor,
        gates: &MlxTensor,
        gain: &MlxTensor,
        epsilon: f32,
        profile: oi_kit_inference_nn::arithmetic::GatedRmsArithmetic,
        context: &Stream,
    ) -> Result<Option<MlxTensor>, ComputeError> {
        compute(super::super::normalization::tanh_gated_rms(
            input.as_array(),
            message.as_array(),
            gates.as_array(),
            gain.as_array(),
            epsilon,
            profile,
            context,
        ))
        .map(|out| out.map(MlxTensor::from_array))
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn try_project_banks(
        input: &MlxTensor,
        weights: &[&MlxTensor],
        arithmetic: oi_kit_inference_nn::arithmetic::ProjectionArithmetic,
        context: &Stream,
    ) -> Result<Option<MlxTensor>, ComputeError> {
        let weights = weights.iter().map(|w| w.as_array()).collect::<Vec<_>>();
        compute(super::super::matrix::project_banks(
            input.as_array(),
            &weights,
            arithmetic,
            context,
        ))
        .map(|output| output.map(MlxTensor::from_array))
    }

    fn ordered_f32_projection(
        input: &MlxTensor,
        weights: &MlxTensor,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        use crate::backend::nn::ordered_f32;
        use oi_kit_inference_nn::arithmetic::ordered_f32 as portable;
        let shape = oi_kit_inference_nn::arithmetic::f32_projection_shape(input, weights)?;
        if portable::uses_matrix_dot(input.shape(), weights.dim(0)) {
            return match compute(ordered_f32::matrix_projection(
                input.as_array(),
                weights.as_array(),
                context,
            ))? {
                Some(output) => Ok(MlxTensor::from_array(output)),
                None => portable::project_rows(input, weights, context),
            };
        }
        if !compute(ordered_f32::supported(context))? {
            return portable::project_rows(input, weights, context);
        }
        let width = weights.shape()[1];
        let rows = compute(input.as_array().reshape(&[1, 1, -1, width], context))?;
        let weights = compute(weights.as_array().reshape(&[1, 1, -1, width], context))?;
        let output = compute(ordered_f32::attention_product(
            &rows, &weights, false, 16, context,
        ))?;
        compute_tensor(output.reshape(&shape, context))
    }

    fn independent_f32_projection(
        input: &MlxTensor,
        weights: &MlxTensor,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        oi_kit_inference_nn::arithmetic::independent_f32_projection_shape(input, weights)?;
        if let Some(output) = compute(super::super::matrix::independent_f32_projection(
            input.as_array(),
            weights.as_array(),
            context,
        ))? {
            return Ok(MlxTensor::from_array(output));
        }
        oi_kit_inference_nn::arithmetic::independent_f32_projection(input, weights, context)
    }

    fn relative_attention(
        input: RelativeAttentionInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        input.validate()?;
        let query_shape = input.queries.shape();
        let key_shape = input.keys.shape();
        let batch = query_shape[0];
        let heads = query_shape[1];
        let query_len = query_shape[2];
        let dimensions = query_shape[3];
        let kv_heads = key_shape[1];
        let key_len = key_shape[2];
        let repeats = heads / kv_heads;
        let repeat_kv = |value: &Array| -> Result<Array, ComputeError> {
            if repeats == 1 {
                return Ok(value.clone());
            }
            let expanded =
                compute(value.reshape(&[batch, kv_heads, 1, key_len, dimensions], context))?;
            let expanded = compute(broadcast_to(
                &expanded,
                &[batch, kv_heads, repeats, key_len, dimensions],
                context,
            ))?;
            compute(expanded.reshape(&[batch, heads, key_len, dimensions], context))
        };
        let relative = compute(
            crate::backend::nn::relative_attention::RelativeAttentionKernel::new(&input, context),
        )?;
        let dtype = input.queries.as_array().dtype();
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(values) = compute(relative.attend_bf16_metal(&input, context))? {
            return Ok(MlxTensor::from_array(values));
        }
        let ordered_sink = input.sinks.filter(|_| {
            input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
                && dtype == Dtype::Float32
                && input.keys.as_array().dtype() == dtype
                && input.values.as_array().dtype() == dtype
        });
        if let Some(sinks) = ordered_sink {
            if let Some(output) =
                relative.attend_ordered_metal(&input, sinks.as_array(), context)?
            {
                return Ok(output);
            }
        }
        let query_positions = compute(arange::<i32, i32>(
            input.query_offset,
            input.query_offset + query_len,
            1,
            context,
        ))?;
        let query_positions = compute(query_positions.try_index_device((.., NewAxis), context))?;
        let key_positions = compute(arange::<i32, i32>(
            input.key_offset,
            input.key_offset + key_len,
            1,
            context,
        ))?;
        let key_positions = compute(key_positions.try_index_device((NewAxis, ..), context))?;
        let distances = compute(query_positions.subtract(key_positions, context))?;
        let mut valid = compute(distances.ge(Array::from_int(0), context))?;
        if let Some(window) = input.window {
            valid = compute(valid.logical_and(
                &compute(distances.lt(Array::from_int(window), context))?,
                context,
            ))?;
        }
        let bias = compute(relative.bias(
            i64::from(input.key_offset),
            i64::from(input.key_offset) + i64::from(key_len),
            context,
        ))?;
        if let Some(sinks) = ordered_sink {
            if compute(crate::backend::nn::ordered_f32::supported(context))? {
                let values = compute_tensor(relative.attend_ordered(
                    &input,
                    &bias,
                    sinks.as_array(),
                    &valid,
                    context,
                ))?;
                return input.apply_output_gate(values, context);
            }
        }
        let keys = repeat_kv(input.keys.as_array())?;
        let values = repeat_kv(input.values.as_array())?;
        let transposed = compute(keys.swap_axes(-1, -2, context))?;
        let scale = Array::from_f32(input.scale);
        let input_scores_product = |lhs: &Array, rhs: &Array, columns: bool| {
            use super::super::matrix::{BatchedDotReduction, PreparedBf16BatchedProduct};
            if input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
                && lhs.dtype() == Dtype::Bfloat16
                && rhs.dtype() == Dtype::Bfloat16
            {
                // Queries dot with contiguous key rows. The value product
                // instead reduces the original strided columns in four lanes.
                let reduction = if columns {
                    BatchedDotReduction::Native
                } else {
                    BatchedDotReduction::Row32
                };
                if let Some(product) = compute(PreparedBf16BatchedProduct::new(
                    rhs, columns, reduction, query_len, context,
                ))? {
                    if let Some(output) = compute(product.apply(lhs, context))? {
                        return Ok(output);
                    }
                }
            }
            compute(matmul(lhs, rhs, context))
        };
        let scores = match input.arithmetic {
            oi_kit_inference_nn::AttentionArithmetic::Fused => {
                let scaled = compute(relative.queries.multiply(scale, context))?;
                compute(matmul(&scaled, &transposed, context))?
            }
            oi_kit_inference_nn::AttentionArithmetic::Float32 => {
                let queries = compute(relative.queries.as_dtype(Dtype::Float32, context))?;
                let keys = compute(transposed.as_dtype(Dtype::Float32, context))?;
                compute(compute(matmul(&queries, &keys, context))?.multiply(scale, context))?
            }
            oi_kit_inference_nn::AttentionArithmetic::InputScores => {
                let scores = input_scores_product(&relative.queries, &transposed, false)?;
                let scores = compute(scores.as_dtype(dtype, context))?;
                compute(compute(scores.multiply(scale, context))?.as_dtype(dtype, context))?
            }
        };
        let bias = if input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::Fused {
            bias
        } else {
            compute(bias.as_dtype(scores.dtype(), context))?
        };
        let scores = compute(scores.add(bias, context))?;
        let scores = compute(r#where(
            &valid,
            scores,
            Array::from_f32(f32::NEG_INFINITY),
            context,
        ))?;
        let scores = if let Some(sinks) = input.sinks {
            let sink = compute(sinks.as_array().as_dtype(scores.dtype(), context))?;
            compute(concatenate_axis(&[scores, sink], -1, context))?
        } else {
            scores
        };
        let probabilities =
            if input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores {
                let scores = compute(scores.as_dtype(Dtype::Float32, context))?;
                let stable = if dtype == Dtype::Bfloat16 {
                    compute(super::super::arithmetic::softmax_last(
                        &scores, true, context,
                    ))?
                } else {
                    None
                };
                let probabilities = match stable {
                    Some(probabilities) => probabilities,
                    None => compute(softmax_axis(scores, -1, true, context))?,
                };
                compute(probabilities.as_dtype(dtype, context))?
            } else {
                compute(softmax_axis(scores, -1, true, context))?
            };
        let probabilities = if input.sinks.is_some() {
            compute(probabilities.try_index_device((.., .., .., ..key_len), context))?
        } else {
            probabilities
        };
        if input.arithmetic == oi_kit_inference_nn::AttentionArithmetic::Float32 {
            let values = compute(values.as_dtype(Dtype::Float32, context))?;
            let result = compute(matmul(probabilities, values, context))?;
            let values = compute_tensor(result.as_dtype(dtype, context))?;
            return input.apply_output_gate(values, context);
        }
        let values = input_scores_product(&probabilities, &values, true)?;
        input.apply_output_gate(MlxTensor::from_array(values), context)
    }

    fn indexed_attention(
        input: IndexedAttentionInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        input.validate()?;
        compute_tensor(common::attention::indexed_sparse_attention(&input, context))
    }

    fn pooled_attention(
        input: PooledAttentionInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let query_tokens = input.queries.dim(2);
        let local_tokens = input.local.dim(1);
        let pooled_tokens = input.pooled.dim(1);
        let local = compute(input.local.as_array().expand_dims(1, context))?;
        let pooled = compute(input.pooled.as_array().expand_dims(1, context))?;
        let keys = compute(safemlx::ops::concatenate_axis(&[local, pooled], 2, context))?;
        let mask = if input.local_mask.is_none() && input.pooled_mask.is_none() {
            None
        } else {
            let local = match input.local_mask {
                Some(mask) => mask.as_array().clone(),
                None => compute(Array::ones::<bool>(&[query_tokens, local_tokens], context))?,
            };
            let pooled = match input.pooled_mask {
                Some(mask) => mask.as_array().clone(),
                None => compute(Array::ones::<bool>(&[query_tokens, pooled_tokens], context))?,
            };
            Some(compute(safemlx::ops::concatenate_axis(
                &[local, pooled],
                -1,
                context,
            ))?)
        };
        compute_tensor(safemlx::fast::scaled_dot_product_attention(
            input.queries.as_array(),
            &keys,
            &keys,
            input.scale,
            mask.as_ref().map(ScaledDotProductAttentionMask::Array),
            input.sinks.map(MlxTensor::as_array),
            context,
        ))
    }

    fn select_pooled_positions(
        input: PooledPositionInput<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let query_shape = input.queries.shape();
        let pooled_shape = input.pooled_keys.shape();
        let weight_shape = input.head_weights.shape();
        if query_shape.len() != 4
            || pooled_shape.len() != 3
            || weight_shape.len() != 3
            || query_shape[0] != pooled_shape[0]
            || query_shape[0] != weight_shape[0]
            || query_shape[1] != weight_shape[2]
            || query_shape[2] != weight_shape[1]
            || query_shape[3] != pooled_shape[2]
            || input.top_k <= 0
            || !input.scale.is_finite()
            || input.scale <= 0.0
            || !input.head_scale.is_finite()
            || input.head_scale <= 0.0
        {
            return Err(ComputeError::backend(format!(
                "invalid pooled-position geometry: queries={query_shape:?} pooled={pooled_shape:?} weights={weight_shape:?} top_k={}",
                input.top_k
            )));
        }
        let scores = compute(einsum(
            "bhld,bpd->bhlp",
            [
                &compute(input.queries.as_array().as_dtype(Dtype::Float32, context))?,
                &compute(
                    input
                        .pooled_keys
                        .as_array()
                        .as_dtype(Dtype::Float32, context),
                )?,
            ],
            context,
        ))?;
        let scores = compute(maximum(scores, Array::from_f32(0.0), context))?;
        let scores = compute(scores.multiply(Array::from_f32(input.scale), context))?;
        let weights = compute(
            input
                .head_weights
                .as_array()
                .as_dtype(Dtype::Float32, context),
        )?;
        let weights = compute(weights.multiply(Array::from_f32(input.head_scale), context))?;
        let weights = compute(weights.transpose_axes(&[0, 2, 1], context))?;
        let weights = compute(weights.expand_dims(-1, context))?;
        let mut scores = compute(scores.multiply(weights, context))?;
        scores = compute(scores.sum_axis(1, false, context))?;
        if let Some(mask) = input.mask {
            scores = compute(safemlx::ops::r#where(
                mask.as_array(),
                scores,
                Array::from_f32(f32::NEG_INFINITY),
                context,
            ))?;
        }
        let top_k = input.top_k.min(pooled_shape[1]);
        let indices = compute(argpartition_axis(&scores, -top_k, -1, context))?;
        let start = indices.dim(-1) - top_k;
        compute_tensor(indices.try_index_device((.., .., start..), context))
    }

    fn gather_pooled_mask(
        mask: &MlxTensor,
        selected_positions: &MlxTensor,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let mask = mask.as_array();
        let selected_positions = selected_positions.as_array();
        if mask.ndim() != 2 || selected_positions.ndim() != 3 {
            return Err(ComputeError::backend(format!(
                "pooled mask gathering expects [query, pool] and [batch, query, selected], got {:?} and {:?}",
                mask.shape(),
                selected_positions.shape()
            )));
        }
        let expanded = compute(mask.expand_dims(0, context))?;
        let expanded = compute(broadcast_to(
            &expanded,
            &[
                selected_positions.dim(0),
                selected_positions.dim(1),
                mask.dim(1),
            ],
            context,
        ))?;
        let selected = compute(take_along_axis(&expanded, selected_positions, 2, context))?;
        compute_tensor(selected.expand_dims(1, context))
    }

    fn attention_with_sinks(
        request: AttentionRequest<'_, MlxTensor>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        request.validate()?;
        compute_tensor(common::attention::attention_with_softcap(
            request.queries.as_array(),
            request.keys.as_array(),
            request.values.as_array(),
            request.scale,
            request.mask.map(MlxTensor::as_array),
            request.sinks.map(MlxTensor::as_array),
            request.softcap,
            request.arithmetic,
            context,
        ))
    }

    fn sliding_window_attention_with_sinks(
        request: AttentionRequest<'_, MlxTensor>,
        window: i32,
        position_offset: i32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        request.validate()?;
        let batch = request.queries.dim(0);
        let sequence = request.queries.dim(2);
        compute_tensor(
            common::attention::sliding_window_prefill_attention_with_softcap(
                request.queries.as_array().clone(),
                request.keys.as_array().clone(),
                request.values.as_array().clone(),
                request.scale,
                window,
                position_offset,
                batch,
                sequence,
                request.sinks.map(MlxTensor::as_array),
                request.softcap,
                request.arithmetic,
                context,
            ),
        )
    }

    fn rms_norm_without_weight(
        input: &MlxTensor,
        epsilon: f32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        mlx_weightless_rms_norm(input.as_array(), epsilon, context).map(MlxTensor::from_array)
    }

    fn rms_norm_with_weight(
        input: &MlxTensor,
        weight: &MlxTensor,
        epsilon: f32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(
            input.shape(),
            epsilon,
        )?;
        let output = compute(super::super::normalization::input_precision_rms(
            input.as_array(),
            weight.as_array(),
            epsilon,
            context,
        ))?;
        compute_tensor(output.as_dtype(input.as_array().dtype(), context))
    }

    fn rms_norm_f32_with_weight(
        input: &MlxTensor,
        weight: &MlxTensor,
        epsilon: f32,
        output: oi_kit_inference_nn::TensorElementType,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(
            input.shape(),
            epsilon,
        )?;
        if let Some(dtype) = crate::tensor::floating_dtype(output) {
            if let Some(result) = compute(super::super::normalization::f32_cascade_rms(
                input.as_array(),
                Some(weight.as_array()),
                epsilon,
                4,
                dtype,
                context,
            ))? {
                return Ok(MlxTensor::from_array(result));
            }
        }
        oi_kit_inference_nn::arithmetic::rms_norm_f32_with_weight::<Self>(
            input, weight, epsilon, output, context,
        )
    }

    fn ordered_f32_unit_rms(
        input: &MlxTensor,
        epsilon: f32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(
            input.shape(),
            epsilon,
        )?;
        if input.as_array().dtype() == Dtype::Float32
            && input.as_array().size() != 0
            && compute(crate::backend::nn::ordered_f32::supported(context))?
        {
            return compute_tensor(super::super::normalization::wide_square_rms(
                input.as_array(),
                None,
                epsilon,
                context,
            ));
        }
        oi_kit_inference_nn::arithmetic::ordered_f32::unit_rms::<Self>(input, epsilon, context)
    }

    fn sliding_window_attention(
        queries: MlxTensor,
        keys: MlxTensor,
        values: MlxTensor,
        scale: f32,
        window: i32,
        position_offset: i32,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        let batch = queries.dim(0);
        let sequence = queries.dim(2);
        compute_tensor(common::attention::sliding_window_prefill_attention(
            queries.as_array().clone(),
            keys.as_array().clone(),
            values.as_array().clone(),
            scale,
            window,
            position_offset,
            batch,
            sequence,
            None,
            context,
        ))
    }

    fn causal_mask(
        sequence: i32,
        offset: i32,
        window: Option<i32>,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        compute_tensor(crate::backend::nn::tensor::create_causal_mask(
            sequence,
            Some(offset),
            window,
            None,
            context,
        ))
    }

    fn prepare_row_parallel_linear(
        linear: &mut MlxLinear,
        input: &MlxTensor,
        context: &Stream,
        observer: Option<&mut dyn oi_kit_inference_nn::ProjectionInputObserver<MlxTensor>>,
    ) -> Result<oi_kit_inference_nn::RowParallelProjection<MlxTensor>, ComputeError> {
        linear.prepare_row_parallel(input, context, observer)
    }

    fn coordinates_parallel_readiness(parallel: &Group) -> bool {
        parallel.readiness_authority().is_some()
    }

    fn complete_parallel_readiness(
        parallel: &Group,
        descriptor: [u64; 8],
        ready: bool,
        context: &Stream,
    ) -> Result<bool, ComputeError> {
        use oi_kit_inference_core::communication::{
            CommunicationOperation, FailureAgreementBackend,
        };
        let operation = CommunicationOperation::FailureAgreement;
        let authority = parallel
            .readiness_authority()
            .ok_or_else(|| ComputeError::backend("parallel context has no readiness authority"))?;
        authority.ensure_active().map_err(ComputeError::from)?;
        let submitted = Self::agree_success(ready, Some(descriptor), parallel, context)
            .map_err(|error| authority.submission_failure(error, operation, None))
            .map_err(ComputeError::from)?;
        let output = authority
            .wait(submitted, operation, None)
            .map_err(ComputeError::from)?;
        Self::resolve_failure_agreement(output)
            .map_err(|error| authority.completion_failure(error, operation, None))
            .map_err(ComputeError::from)
    }

    fn validate_parallel_sum(value: &MlxTensor, parallel: &Group) -> Result<(), ComputeError> {
        use oi_kit_inference_core::communication::CommunicationOperation::AllReduceSum;
        let value = value.as_array();
        compute(parallel.validate_tensor(AllReduceSum, value, false))?;
        compute(parallel.validate_expected_output(
            AllReduceSum,
            value.dtype(),
            value.ndim(),
            value.size(),
        ))
    }

    fn reduce_parallel_sum(
        value: MlxTensor,
        parallel: &Group,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        use oi_kit_inference_core::communication::CommunicationOperation::AllReduceSum;
        compute_tensor(
            crate::backend::runtime::distributed::all_sum(value.as_array(), parallel, context)
                .map_err(|error| parallel.record_data_failure(AllReduceSum, error)),
        )
    }

    fn parallel_size(parallel: &Group) -> usize {
        parallel.size()
    }
}

impl oi_kit_inference_nn::DistributedNeuralBackend for MlxNeuralBackend {
    fn parallel_rank(parallel: &Group) -> usize {
        parallel.rank()
    }

    fn vocabulary_parallel_embedding(
        spec: EmbeddingSpec,
        range: VocabularyParallelRange,
        context: &Stream,
    ) -> Result<MlxEmbedding, ComputeError> {
        range.validate_global_rows(spec.vocabulary)?;
        let global = i32::try_from(range.global_vocabulary).map_err(ComputeError::backend)?;
        let local = i32::try_from(range.local.len()).map_err(ComputeError::backend)?;
        let module = compute(common::linear::unloaded_embedding(
            local,
            spec.dimensions,
            spec.format.encoding().weight_quantization(),
            context,
        ))?;
        let topology = parameter_topology(&module, spec.weight, None, &spec.format)?;
        Ok(MlxEmbedding {
            module,
            topology,
            vocabulary: global,
            vocabulary_range: Some(range),
        })
    }

    fn vocabulary_parallel_linear(
        spec: LinearSpec,
        range: VocabularyParallelRange,
        context: &Stream,
    ) -> Result<MlxLinear, ComputeError> {
        range.validate_global_rows(spec.output)?;
        let local = i32::try_from(range.local.len()).map_err(ComputeError::backend)?;
        let mut module = compute(common::linear::PhysicalLinear::unloaded(
            spec.input,
            local,
            spec.bias.is_some(),
            spec.format.encoding(),
            context,
        ))?;
        module.exact_zero_inputs = spec.format.exact_zero_inputs()
            && spec
                .format
                .compute_element()
                .is_none_or(|element| element == oi_kit_inference_nn::TensorElementType::F32);
        let mut topology = parameter_topology(&module, spec.weight, spec.bias, &spec.format)?;
        if module.prefers_transposed_storage()
            && context
                .get_device()
                .and_then(|d| d.get_type())
                .map_err(ComputeError::classified)?
                == safemlx::DeviceType::Gpu
        {
            for (local, parameter) in &mut topology {
                if matches!(local.as_str(), "weight" | "scales" | "biases") {
                    parameter.storage_layout =
                        oi_kit_inference_nn::ParameterStorageLayout::TransposedMatrix;
                }
            }
        }
        Ok(MlxLinear {
            arithmetic: spec.format.arithmetic(),
            module,
            topology,
            vocabulary_range: Some(range),
        })
    }

    fn vocabulary_linear_range(linear: &MlxLinear) -> Option<&VocabularyParallelRange> {
        linear.vocabulary_range.as_ref()
    }

    fn vocabulary_embedding_range(embedding: &MlxEmbedding) -> Option<&VocabularyParallelRange> {
        embedding.vocabulary_range.as_ref()
    }

    fn validate_vocabulary_gather(
        local: &MlxTensor,
        widths: &[usize],
        parallel: &Group,
    ) -> Result<(), ComputeError> {
        compute(crate::backend::distributed::validate_uneven_axis(
            local.as_array(),
            -1,
            widths,
            parallel,
        ))
    }

    fn gather_vocabulary(
        local: MlxTensor,
        widths: &[usize],
        parallel: &Group,
        context: &Stream,
    ) -> Result<MlxTensor, ComputeError> {
        use oi_kit_inference_core::communication::CommunicationOperation::AllGatherUneven;
        compute_tensor(
            crate::backend::distributed::all_gather_uneven_axis(
                local.as_array(),
                -1,
                widths,
                parallel,
                context,
            )
            .map_err(|error| parallel.record_data_failure(AllGatherUneven, error)),
        )
    }
}
