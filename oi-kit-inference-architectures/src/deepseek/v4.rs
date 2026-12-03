//! Thin DeepSeek-V4 architecture policy.

use std::{num::NonZeroU32, sync::Arc};

use oi_kit_inference_core::{
    cache::{
        LayerCachePolicy, MutableStateResidency, PoolingStateComponent, StateResidencyClass,
        StateTensorDimension, StateTensorDtype, StateTensorPolicy, StateTensorRole,
    },
    AttentionPolicy, LayerSchedule,
};
use oi_kit_inference_nn::{
    EmbeddingLookupPolicy, EmbeddingOperator, Error, GroupedGatedProductOperator,
    GroupedNeuralBackend, HyperHead, HyperNeuralBackend, Index, LinearOperator,
    NormalizationOperator, Parameterized, PoolingAttentionCache, Tensor,
};
use oi_kit_inference_runtime::{
    ComponentAdapter, ComponentEquations, ComponentKernel, ComponentPartitionContext,
    ComponentPinnedResources, ExecutionUnitAddress, KernelParameterModules, LayerRuntimeState,
    LayeredForwardState, LayeredPartitionInput, LayeredPartitionOutput, ModelStateIdentity,
    ParallelComponentKernel, ParallelRoutedComponentKernel, ParameterProvider,
    PartitionComponentKernel, PipelineComponentKernel, RoutedComponentKernel, StateLayout,
    StateSegmentLifetime, StateSegmentSpec, TextComponentKernel,
};

use oi_kit_inference_checkpoint::LinearFormat;

use crate::decoder::{DecoderStaticResources, PartitionStaticModules, StaticModuleSpec};

use super::{
    block::V4Block,
    config::V4TargetCapturePolicy,
    moe::RoutedSpec,
    mtp::{EmbeddedInput, ForwardMode, RetainedValues, V4PredictionLayer},
    DsparkConfig, V4Args,
};

/// Shared execution adapter over V4 equations and the validated component definition.
pub type Model<B> = ComponentAdapter<
    Arc<oi_kit_inference_runtime::ComponentDefinition>,
    V4Kernel<B>,
    KernelParameterModules,
>;

fn capture_target_layer<T: Tensor>(
    policy: Option<&V4TargetCapturePolicy>,
    layer: usize,
    hidden: &T,
    captures: &mut [Option<T>],
    context: &T::Context,
) -> Result<(), Error> {
    if let Some(position) = policy.and_then(|policy| policy.position(layer)) {
        captures[position] = Some(T::mean_axis(hidden, 2, false, context)?);
    }
    Ok(())
}

fn complete_target_capture<T: Tensor>(
    policy: Option<&V4TargetCapturePolicy>,
    hidden: &T,
    captures: &[Option<T>],
    context: &T::Context,
) -> Result<T, Error> {
    let Some(policy) = policy else {
        return Ok(hidden.clone());
    };
    let ordered = captures
        .iter()
        .cloned()
        .enumerate()
        .map(|(position, capture)| {
            capture.ok_or_else(|| {
                Error::backend(format!(
                    "target layer {} did not produce capture slot {position}",
                    policy.layer_ids()[position]
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    T::concatenate(&ordered, -1, context)
}

/// Declares V4 cache identity independently of concrete state storage.
pub fn state_identity(
    args: &V4Args,
    layout: &StateLayout,
    global_layer_start: usize,
    topology: oi_kit_inference_core::cache::PromptCacheTopology,
) -> Result<ModelStateIdentity, Error> {
    args.validate().map_err(Error::backend)?;
    topology.validate().map_err(Error::backend)?;
    let layer_count = usize::try_from(
        args.num_hidden_layers
            .checked_add(args.num_nextn_predict_layers)
            .ok_or_else(|| Error::backend("V4 state layer count overflowed"))?,
    )
    .map_err(Error::backend)?;
    let global_layer_end = global_layer_start
        .checked_add(layout.len())
        .ok_or_else(|| Error::backend("V4 owned state range overflowed"))?;
    if global_layer_end > layer_count {
        return Err(Error::backend(format!(
            "V4 owns state layers {global_layer_start}..{global_layer_end}, outside {layer_count} layers"
        )));
    }
    oi_kit_inference_runtime::ModelStateIdentity::new(
        "deepseek_v4",
        args.model_type.clone(),
        super::v4_architecture_fingerprint(args),
        layer_count,
        global_layer_start,
        0,
        topology,
    )
    .map_err(Error::backend)
}

/// Pinned DSpark projections and heads shared by its ordinary draft blocks.
#[derive(Debug, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct DsparkStatic<B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    main_projection: B::Linear,
    main_norm: B::Normalization,
    output_norm: B::Normalization,
    hyper_head: HyperHead<B>,
    markov_embedding: B::Embedding,
    markov_output: B::Linear,
    confidence_head: B::Linear,
}

impl<B> Clone for DsparkStatic<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend,
{
    fn clone(&self) -> Self {
        Self {
            main_projection: self.main_projection.clone(),
            main_norm: self.main_norm.clone(),
            output_norm: self.output_norm.clone(),
            hyper_head: self.hyper_head.clone(),
            markov_embedding: self.markov_embedding.clone(),
            markov_output: self.markov_output.clone(),
            confidence_head: self.confidence_head.clone(),
        }
    }
}

/// One target, sequential MTP, or fused DSpark execution unit.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum Unit<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Ordinary target decoder block.
    Target(V4Block<B>),
    /// One sequential embedded prediction layer.
    Prediction(V4PredictionLayer<B>),
    /// One ordinary local-attention block in the fused DSpark chain.
    Dspark(V4Block<B>),
}

impl<B> Unit<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Returns the exact routed bank specification retained by this realized unit.
    pub fn expert_bank_spec(&self) -> &oi_kit_inference_nn::GroupedGatedProductSpec {
        match self {
            Self::Target(block) | Self::Dspark(block) => block.feed_forward.experts.spec(),
            Self::Prediction(prediction) => prediction.decoder.feed_forward.experts.spec(),
        }
    }
}

/// V4 pinned modules shared by resident and bounded layer execution.
#[derive(Debug, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct StaticModules<B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    /// Shared embedding, final normalization, and vocabulary head lifecycle.
    pub text: PartitionStaticModules<B>,
    /// Learned collapse from hyper-connection streams to final hidden state.
    pub hyper_head: Option<HyperHead<B>>,
    /// Optional fused-drafter projections and heads.
    pub dspark: Option<DsparkStatic<B>>,
}

impl<B> Clone for StaticModules<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend,
{
    fn clone(&self) -> Self {
        Self {
            text: self.text.clone(),
            hyper_head: self.hyper_head.clone(),
            dspark: self.dspark.clone(),
        }
    }
}

/// V4 values retained for one target-model forward.
pub struct ForwardContext<T> {
    input_ids: T,
    embedded: T,
    mask: Option<T>,
    mode: ForwardMode,
    target_capture: Option<T>,
    draft_logits: Option<T>,
    draft_hidden: Option<T>,
    captures: Vec<Option<T>>,
}

/// DSpark proposals attend bidirectionally to the complete submitted block and
/// the cache's bounded local history. Its returned extent can exceed the window
/// during a multi-token append, so V4 attention expands this column mask using
/// the actual returned keys rather than guessing their storage geometry here.
fn dspark_bidirectional_mask<T: Tensor>(capacity: usize, context: &T::Context) -> Result<T, Error> {
    T::full_f32(
        0.0,
        &[i32::try_from(capacity).map_err(Error::backend)?, 1],
        context,
    )
}

fn validate_dspark_proposal<T: Tensor>(
    config: &DsparkConfig,
    anchor: &T,
    capacity: usize,
) -> Result<(), Error> {
    let maximum = usize::try_from(config.block_size)
        .map_err(|_| Error::backend("validated DSpark block size is not positive"))?;
    if capacity == 0 || capacity > maximum {
        return Err(Error::backend(format!(
            "DSpark proposal capacity must be between 1 and {maximum}, got {capacity}"
        )));
    }
    if anchor.shape().len() != 2 || anchor.dim(1) != 1 {
        return Err(Error::backend(
            "DSpark proposal anchor must have shape [batch, 1]",
        ));
    }
    Ok(())
}

fn validate_dspark_target_capture<T: Tensor>(args: &V4Args, captures: &T) -> Result<(), Error> {
    crate::prediction_extension::DsparkPredictionStrategy::from_args(args)
        .and_then(|strategy| strategy.validate_target_capture_shape(captures.shape()))
        .map_err(|error| Error::backend(error.to_string()))
}

/// Family-owned schema for immutable V4 target context crossing pipeline ranks.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct TargetBoundarySchema {
    hidden_size: i32,
    activation_hidden_size: i32,
    capture_count: usize,
}

impl TargetBoundarySchema {
    /// Derives the schema for the configured DSpark target captures.
    pub fn from_args(args: &V4Args) -> Result<Self, Error> {
        args.validate().map_err(Error::backend)?;
        let activation_hidden_size = args
            .hidden_size
            .checked_mul(args.hc_mult)
            .ok_or_else(|| Error::backend("V4 transport activation width overflowed"))?;
        Ok(Self {
            hidden_size: args.hidden_size,
            activation_hidden_size,
            capture_count: args
                .target_capture_policy
                .as_ref()
                .map_or(0, V4TargetCapturePolicy::len),
        })
    }

    /// Returns the flattened hyper-stream width transported between partitions.
    pub const fn activation_hidden_size(self) -> i32 {
        self.activation_hidden_size
    }

    /// Returns the number of configured capture tensors.
    pub const fn capture_count(self) -> usize {
        self.capture_count
    }
}

impl oi_kit_inference_runtime::ArchitectureBoundary for TargetBoundarySchema {
    type Boundary<T> = TargetBoundary<T>;

    const IDENTITY: &'static str = "deepseek_v4.target";

    fn primary_tensor_spec(&self) -> oi_kit_inference_runtime::BoundaryTensorSpec {
        oi_kit_inference_runtime::BoundaryTensorSpec::primary_activation(
            self.activation_hidden_size,
        )
    }

    fn auxiliary_tensor_specs(&self) -> Vec<oi_kit_inference_runtime::BoundaryTensorSpec> {
        use oi_kit_inference_core::communication::BoundaryTensorDtype as Dtype;
        use oi_kit_inference_runtime::BoundaryTensorDimension as Dim;
        let mut specs = vec![oi_kit_inference_runtime::BoundaryTensorSpec::new(
            "tokens",
            [Dim::Batch, Dim::Sequence],
            Dtype::Uint32,
        )];
        specs.extend((0..self.capture_count).map(|index| {
            oi_kit_inference_runtime::BoundaryTensorSpec::new(
                format!("capture.{index}"),
                [Dim::Batch, Dim::Sequence, Dim::Fixed(self.hidden_size)],
                Dtype::Activation,
            )
        }));
        specs
    }

    fn decode<T>(
        &self,
        tensors: Vec<T>,
    ) -> Result<Self::Boundary<T>, oi_kit_inference_runtime::ArchitectureBoundaryError> {
        oi_kit_inference_runtime::validate_boundary_tensor_count(self, &tensors)?;
        let mut tensors = tensors.into_iter();
        Ok(TargetBoundary {
            input_ids: tensors.next().expect("validated target token ids"),
            captures: tensors.collect(),
        })
    }

    /// Encodes tokens followed by configured captures after validation.
    fn encode<T>(
        &self,
        boundary: TargetBoundary<T>,
    ) -> Result<
        Vec<oi_kit_inference_runtime::ArchitectureBoundaryValue<T>>,
        oi_kit_inference_runtime::ArchitectureBoundaryError,
    > {
        if boundary.captures.len() != self.capture_count {
            return Err(
                oi_kit_inference_runtime::ArchitectureBoundaryError::TensorCount {
                    boundary: "deepseek_v4.target.captures",
                    expected: self.capture_count,
                    actual: boundary.captures.len(),
                },
            );
        }
        let mut values = Vec::with_capacity(1 + boundary.captures.len());
        values.push(oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
            "tokens",
            boundary.input_ids,
        )?);
        for (index, capture) in boundary.captures.into_iter().enumerate() {
            values.push(oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                format!("capture.{index}"),
                capture,
            )?);
        }
        Ok(values)
    }
}

/// Typed V4 target context transported alongside the evolving activation.
pub struct TargetBoundary<T> {
    /// Original target token identities.
    pub input_ids: T,
    /// Captures selected for DSpark target conditioning.
    pub captures: Vec<T>,
}

impl<T> TargetBoundary<T> {
    /// Creates a target boundary from tokens and configured captures.
    pub const fn new(input_ids: T, captures: Vec<T>) -> Self {
        Self {
            input_ids,
            captures,
        }
    }
}

/// Target input owned by either the first or a downstream V4 partition.
pub enum TargetPartitionInput<'a, T> {
    /// Token identities embedded by the input-owning partition.
    Tokens(&'a T),
    /// Evolving activation plus immutable target context from an upstream rank.
    Hidden {
        /// Flattened transported hyper-stream activation.
        hidden: T,
        /// Original token identities and configured captures.
        boundary: TargetBoundary<T>,
    },
}

/// Architecture-prepared target activation and cross-partition context.
pub struct TargetPartitionForward<T> {
    /// Hyper-stream activation consumed by target blocks.
    pub hidden: T,
    /// Typed immutable/mutable target boundary values.
    pub boundary: TargetBoundary<T>,
}

/// Architecture-owned completion of one routed V4 target partition.
pub enum TargetPartitionOutput<T> {
    /// Final-owner logits and the hidden/capture value consumed by drafting.
    Final {
        /// Complete target logits.
        logits: T,
        /// Target hidden state or concatenated DSpark captures.
        draft_hidden: T,
    },
    /// Transport-visible activation and typed context for the next owner.
    Boundary {
        /// Flattened hyper-stream activation.
        hidden: T,
        /// Original token ids and configured target captures.
        boundary: TargetBoundary<T>,
    },
}

impl<T> ForwardContext<T> {
    /// Borrows the token identity retained on every target pipeline rank.
    pub const fn input_ids(&self) -> &T {
        &self.input_ids
    }

    /// Borrows the final target hidden state or configured DSpark captures.
    pub const fn target_capture(&self) -> Option<&T> {
        self.target_capture.as_ref()
    }

    /// Borrows logits emitted by a sequential or fused draft pass.
    pub const fn draft_logits(&self) -> Option<&T> {
        self.draft_logits.as_ref()
    }

    /// Borrows the hidden state emitted by sequential prediction execution.
    pub const fn draft_hidden(&self) -> Option<&T> {
        self.draft_hidden.as_ref()
    }
}

/// Validated V4 unit and DSpark resource construction without target pinned modules.
pub struct V4UnitFactory {
    args: V4Args,
    definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
    parallel_geometry: Option<Arc<super::parallel::V4LocalGeometry>>,
    expert_realization:
        Option<crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>>,
}
impl V4UnitFactory {
    /// Retains the semantic definition and validates global or selected local geometry.
    /// This step allocates no native modules.
    pub fn from_definition(
        args: V4Args,
        definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
        geometry: Option<super::parallel::V4LocalGeometry>,
    ) -> Result<Self, Error> {
        let definition = select_definition(&args, definition, geometry.as_ref())?;
        Ok(Self {
            args,
            definition,
            parallel_geometry: geometry.map(Arc::new),
            expert_realization: None,
        })
    }
    fn require_operators<B>(&self) -> Result<(), Error>
    where
        B: HyperNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + GroupedNeuralBackend,
    {
        crate::operator_requirements::require::<B>(
            "DeepSeek-V4",
            if self.parallel_geometry.is_some() {
                crate::operator_requirements::DEEPSEEK_V4
                    .union(oi_kit_inference_nn::NeuralOperatorCapabilities::SUM_PARALLEL)
            } else {
                crate::operator_requirements::DEEPSEEK_V4
            },
        )
    }
    /// Constructs the declared fused-drafter projections and heads, when present.
    pub fn construct_dspark<B>(
        &self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<DsparkStatic<B>>, Error>
    where
        B: HyperNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + GroupedNeuralBackend,
    {
        self.require_operators::<B>()?;
        self.args
            .dspark
            .as_ref()
            .map(|_| DsparkStatic::new(&self.args, context))
            .transpose()
    }
    /// Constructs only the addressed target, sequential MTP or DSpark resource.
    pub fn construct_unit<B>(
        &self,
        group: usize,
        index: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Unit<B>, Error>
    where
        B: HyperNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + GroupedNeuralBackend,
    {
        self.require_operators::<B>()?;
        self.definition.unit(group, index)?;
        let args = self
            .parallel_geometry
            .as_ref()
            .map_or(&self.args, |geometry| geometry.args());
        let owner_group = if group == 0 {
            "target".to_owned()
        } else {
            format!("mtp.{}", group - 1)
        };
        let selected_spec = self
            .expert_realization
            .as_ref()
            .and_then(|realization| realization.unit_spec(&owner_group, index))
            .cloned();
        if group == 0 && self.expert_realization.is_some() && selected_spec.is_none() {
            return Err(Error::backend(format!(
                "V4 expert realization has no bank for {owner_group}.{index}"
            )));
        }
        let mut unit = if group == 0 {
            let block = match selected_spec.clone() {
                Some(spec) => V4Block::new_with_expert_spec(args, index, spec, context)?,
                None => V4Block::new(args, index, context)?,
            };
            Unit::Target(block)
        } else if self.args.dspark.is_some() {
            let global =
                usize::try_from(self.args.num_hidden_layers).map_err(Error::backend)? + group - 1;
            Unit::Dspark(V4Block::new_at(
                args,
                global,
                &format!("mtp.{}", group - 1),
                None,
                context,
            )?)
        } else {
            Unit::Prediction(V4PredictionLayer::new(args, group - 1, context)?)
        };
        if group != 0 {
            if let Some(realization) = &self.expert_realization {
                let spec = realization.unit_spec(&owner_group, index).ok_or_else(|| {
                    Error::backend(format!(
                        "V4 expert realization has no bank for {owner_group}.{index}"
                    ))
                })?;
                let feed_forward = match &mut unit {
                    Unit::Target(block) | Unit::Dspark(block) => &mut block.feed_forward,
                    Unit::Prediction(prediction) => &mut prediction.decoder.feed_forward,
                };
                feed_forward.experts = B::grouped_gated_product(spec.clone(), context)?;
            }
        }
        Ok(unit)
    }
}

/// Thin V4 target-model architecture over the shared layered runtime.
pub struct V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    construction: V4UnitFactory,
    static_modules: StaticModules<B>,
    partition_target_start: usize,
}

impl<B> V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Enters a target partition using the canonical layered execution context.
    pub fn begin_routed_target_partition(
        &mut self,
        input: TargetPartitionInput<'_, B::Tensor>,
        mask: Option<&B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error> {
        self.begin_routed_target_partition_instrumented(
            input,
            mask,
            parallel,
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }

    fn begin_routed_target_partition_instrumented(
        &mut self,
        input: TargetPartitionInput<'_, B::Tensor>,
        mask: Option<&B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut crate::decoder::ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error> {
        let prepared =
            self.begin_partition_target_inner(input, parallel, context, instrumentation)?;
        let TargetBoundary {
            input_ids,
            captures,
        } = prepared.boundary;
        Ok(LayeredForwardState {
            hidden: prepared.hidden,
            context: ForwardContext {
                embedded: input_ids.clone(),
                input_ids,
                mask: mask.cloned(),
                mode: ForwardMode::Target,
                target_capture: None,
                draft_logits: None,
                draft_hidden: None,
                captures: captures.into_iter().map(Some).collect(),
            },
        })
    }

    /// Reconstitutes the typed cross-partition target boundary after layered execution.
    pub fn routed_target_boundary(
        &self,
        forward: &ForwardContext<B::Tensor>,
    ) -> Result<TargetBoundary<B::Tensor>, Error> {
        let captures = forward
            .captures
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, capture)| {
                capture.ok_or_else(|| {
                    Error::backend(format!("missing V4 target capture slot {index}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(TargetBoundary::new(forward.input_ids.clone(), captures))
    }

    /// Completes a routed target partition without exposing hyper-stream
    /// flattening or DSpark capture selection to distributed composition.
    pub fn finish_routed_target_partition(
        &mut self,
        hidden: &B::Tensor,
        forward: &ForwardContext<B::Tensor>,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<TargetPartitionOutput<B::Tensor>, Error> {
        self.finish_routed_target_partition_instrumented(
            hidden,
            forward,
            owns_output,
            parallel,
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }

    fn finish_routed_target_partition_instrumented(
        &mut self,
        hidden: &B::Tensor,
        forward: &ForwardContext<B::Tensor>,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut crate::decoder::ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<TargetPartitionOutput<B::Tensor>, Error> {
        let boundary = self.routed_target_boundary(forward)?;
        if owns_output {
            let draft_hidden = complete_target_capture(
                self.construction.args.target_capture_policy.as_ref(),
                hidden,
                &boundary.captures.into_iter().map(Some).collect::<Vec<_>>(),
                context,
            )?;
            let logits =
                self.finish_target_instrumented(hidden, parallel, context, instrumentation)?;
            Ok(TargetPartitionOutput::Final {
                logits,
                draft_hidden,
            })
        } else {
            let hidden = hidden.reshape(
                &[
                    hidden.dim(0),
                    hidden.dim(1),
                    self.construction.args.hc_mult * self.construction.args.hidden_size,
                ],
                context,
            )?;
            Ok(TargetPartitionOutput::Boundary { hidden, boundary })
        }
    }

    fn begin_partition_target_inner(
        &mut self,
        input: TargetPartitionInput<'_, B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut crate::decoder::ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<TargetPartitionForward<B::Tensor>, Error> {
        match input {
            TargetPartitionInput::Tokens(tokens) => {
                let embedded = self.lookup_tokens(tokens, parallel, context)?;
                let embedded = instrumentation.apply("embedding", embedded)?;
                let hidden = broadcast_streams::<B>(&embedded, &self.construction.args, context)?;
                let captures = (0..self
                    .construction
                    .args
                    .target_capture_policy
                    .as_ref()
                    .map_or(0, V4TargetCapturePolicy::len))
                    .map(|_| {
                        B::Tensor::full_f32(
                            0.0,
                            &[
                                tokens.dim(0),
                                tokens.dim(1),
                                self.construction.args.hidden_size,
                            ],
                            context,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(TargetPartitionForward {
                    hidden,
                    boundary: TargetBoundary::new(tokens.clone(), captures),
                })
            }
            TargetPartitionInput::Hidden { hidden, boundary } => {
                let hidden = hidden.reshape(
                    &[
                        hidden.dim(0),
                        hidden.dim(1),
                        self.construction.args.hc_mult,
                        self.construction.args.hidden_size,
                    ],
                    context,
                )?;
                Ok(TargetPartitionForward { hidden, boundary })
            }
        }
    }

    /// Finishes the serial target partition through the architecture output boundary.
    pub fn finish_partition_target(
        &mut self,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.pipeline_finish(hidden, context)
    }

    /// Finishes the tensor-parallel target partition through the architecture output boundary.
    pub fn finish_partition_target_parallel(
        &mut self,
        hidden: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.pipeline_finish_parallel(hidden, parallel, context)
    }

    /// Materializes ordinary modules from the cold retained declaration.
    pub fn from_definition(
        args: V4Args,
        definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::materialize(args, definition, None, |_| Ok(None), context)
    }

    /// Materializes modules using the retained definition and authoritative local geometry.
    pub fn from_parallel_definition(
        args: V4Args,
        definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
        geometry: super::parallel::V4LocalGeometry,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::materialize(args, definition, Some(geometry), |_| Ok(None), context)
    }

    /// Validates selected ownership before allocating its pinned resources.
    pub fn from_partition_definition<G, A>(
        args: V4Args,
        definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
        geometry: super::parallel::V4LocalGeometry,
        partition: &oi_kit_inference_runtime::ArchitecturePartition<G, A>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Model<B>, Error> {
        Self::materialize(
            args,
            definition,
            Some(geometry),
            |definition| {
                definition
                    .select_partition(partition)
                    .map(Some)
                    .map_err(Error::from)
            },
            context,
        )?
        .into_partition_model(partition)
    }

    fn materialize(
        args: V4Args,
        definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
        geometry: Option<super::parallel::V4LocalGeometry>,
        select: impl FnOnce(
            &oi_kit_inference_runtime::ComponentDefinition,
        )
            -> Result<Option<oi_kit_inference_runtime::ComponentSelection>, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let construction = V4UnitFactory::from_definition(args, definition, geometry)?;
        construction.require_operators::<B>()?;
        let selection = select(&construction.definition)?;
        let partition_target_start = selection
            .as_ref()
            .and_then(|selection| selection.state())
            .map_or(0, |state| state.global_layer_offset());
        Ok(Self {
            static_modules: static_modules(&construction, selection.as_ref(), context)?,
            construction,
            partition_target_start,
        })
    }

    fn complete_group_inner(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        forward: &mut ForwardContext<B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if group == 0 && matches!(forward.mode, ForwardMode::Target) {
            forward.target_capture = Some(complete_target_capture(
                self.construction.args.target_capture_policy.as_ref(),
                hidden,
                &forward.captures,
                context,
            )?);
        }
        if group == self.construction.definition.prediction_groups().len()
            && matches!(forward.mode, ForwardMode::DsparkProposal)
        {
            let dspark = self
                .static_modules
                .dspark
                .as_mut()
                .expect("DSpark proposal mode has pinned DSpark modules");
            let collapsed = dspark.hyper_head.forward(hidden, context)?;
            let normalized = dspark.output_norm.forward(&collapsed, context)?;
            let head = self
                .static_modules
                .text
                .lm_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
            let mut logits = match parallel {
                Some(parallel) => {
                    B::vocabulary_parallel_project(head, &normalized, parallel, context)?
                }
                None => head.forward(&normalized, context)?,
            };
            let anchor = forward.input_ids.index(
                &[
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Range(0, 1),
                ],
                context,
            )?;
            let markov = dspark.markov_embedding.forward(&anchor, context)?;
            let adjustment = dspark.markov_output.forward(&markov, context)?;
            let adjustment = adjustment.broadcast_to(logits.shape(), context)?;
            logits = logits.add(&adjustment, context)?;
            forward.draft_logits = Some(logits);
        }
        if group > 0 && matches!(forward.mode, ForwardMode::Draft(_)) {
            forward.draft_hidden = Some(hidden.clone());
        }
        Ok(hidden.clone())
    }

    /// Consumes the complete semantic declaration, equations, and canonical pinned resources.
    pub fn into_model(self) -> Result<Model<B>, Error> {
        ComponentAdapter::with_pinned_resources::<B>(self.construction.definition.clone(), self)
            .map_err(Error::from)
    }

    /// Consumes selected ownership and retains its canonical resources and local state origin.
    pub fn into_partition_model<G, A>(
        mut self,
        partition: &oi_kit_inference_runtime::ArchitecturePartition<G, A>,
    ) -> Result<Model<B>, Error> {
        let selected = self.construction.definition.select_partition(partition)?;
        self.partition_target_start = selected
            .state()
            .map_or(0, |state| state.global_layer_offset());
        let owns = |role: &str| {
            selected.owns_storage(&oi_kit_inference_runtime::ParameterStorageId::StaticRole(
                role.into(),
            ))
        };
        if !owns("embedding") {
            self.static_modules.text.embeddings = None;
        }
        if !owns("norm") {
            self.static_modules.text.norm = None;
        }
        if !owns("output") {
            self.static_modules.text.lm_head = None;
        }
        if !owns("hyper_head") {
            self.static_modules.hyper_head = None;
        }
        if !owns("mtp") {
            self.static_modules.dspark = None;
        }
        ComponentAdapter::with_partition_resources::<B, _, _>(
            self.construction.definition.clone(),
            self,
            partition,
        )
        .map_err(Error::from)
    }

    /// Returns the state layout matching the modules this instance builds.
    fn state_layout_impl(&self) -> Result<StateLayout, Error> {
        Ok(self.construction.definition.state_layout().clone())
    }

    /// Borrows the validated declaration retained before native construction.
    pub fn definition(&self) -> &oi_kit_inference_runtime::ComponentDefinition {
        &self.construction.definition
    }

    /// Borrows rank-local geometry for resident and streamed unit factories.
    pub fn shared_parallel_geometry(&self) -> Option<Arc<super::parallel::V4LocalGeometry>> {
        self.construction.parallel_geometry.clone()
    }

    /// Installs the architecture-derived expert realization used by every unit factory.
    pub fn install_expert_realization(
        &mut self,
        realization: crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
    ) {
        self.construction.expert_realization = Some(realization);
    }

    fn target_state_ordinal(&self, index: usize) -> Result<usize, Error> {
        index
            .checked_sub(self.partition_target_start)
            .ok_or_else(|| {
                Error::backend("V4 target unit precedes the selected partition state slice")
            })
    }

    /// Returns the normalized V4 arguments.
    pub const fn args(&self) -> &V4Args {
        &self.construction.args
    }

    /// Returns the prediction depth count declared by the execution graph.
    pub fn mtp_len(&self) -> usize {
        self.construction.definition.prediction_groups().len()
    }

    /// Returns the maximum number of draft tokens emitted by one proposal.
    ///
    /// Sequential MTP emits one token per prediction layer. A fused DSpark
    /// block instead emits the checkpoint-declared block width, independently
    /// of the number of blocks used to compute it.
    pub fn draft_proposal_capacity(&self) -> usize {
        self.construction.args.dspark.as_ref().map_or_else(
            || self.construction.definition.prediction_groups().len(),
            |config| {
                usize::try_from(config.block_size).expect("validated DSpark block size is positive")
            },
        )
    }

    /// Borrows pinned modules for checkpoint binding.
    pub const fn static_modules(&self) -> &StaticModules<B> {
        &self.static_modules
    }

    /// Mutably borrows pinned modules for checkpoint binding.
    pub fn static_modules_mut(&mut self) -> &mut StaticModules<B> {
        &mut self.static_modules
    }

    /// Constructs one target, sequential MTP, or DSpark unit from this model's
    /// authoritative global or rank-local geometry.
    pub fn construct_unit(
        &self,
        group: usize,
        index: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Unit<B>, Error> {
        self.construction.construct_unit::<B>(group, index, context)
    }

    fn lookup_tokens(
        &mut self,
        tokens: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match parallel {
            Some(parallel) => B::vocabulary_parallel_lookup(
                self.static_modules
                    .text
                    .embeddings
                    .as_mut()
                    .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
                tokens,
                EmbeddingLookupPolicy::Strict,
                parallel,
                context,
            ),
            None => self
                .static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
                .forward(tokens, context),
        }
    }

    fn begin_instrumented<S>(
        &mut self,
        input: EmbeddedInput<'_, B::Tensor>,
        state: &mut S,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut crate::decoder::ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error>
    where
        S: LayerRuntimeState<B>,
    {
        let expected = match parallel {
            Some(_) => self
                .construction
                .parallel_geometry
                .as_ref()
                .ok_or_else(|| Error::backend("V4 model was not built with local geometry"))?
                .state_layout()
                .clone(),
            None => self.state_layout_impl()?,
        };
        if state.layout() != &expected {
            return Err(Error::backend(format!(
                "V4 runtime state layout {:?} does not match architecture layout {expected:?}",
                state.layout()
            )));
        }
        let (input_ids, embedded, hidden, mask, mode) = match input {
            EmbeddedInput::Target { tokens, mask } => {
                let embedded = self.lookup_tokens(tokens, parallel, context)?;
                let embedded = instrumentation.apply("embedding", embedded)?;
                let hidden = broadcast_streams::<B>(&embedded, &self.construction.args, context)?;
                (
                    tokens.clone(),
                    embedded,
                    hidden,
                    mask.cloned(),
                    ForwardMode::Target,
                )
            }
            EmbeddedInput::Draft {
                tokens,
                hidden,
                depth,
            } => {
                if self.construction.args.dspark.is_some()
                    || depth >= self.construction.definition.prediction_groups().len()
                {
                    return Err(Error::backend(format!(
                        "V4 sequential prediction depth {depth} is unavailable"
                    )));
                }
                (
                    tokens.clone(),
                    self.lookup_tokens(tokens, parallel, context)?,
                    hidden.clone(),
                    None,
                    ForwardMode::Draft(depth),
                )
            }
            EmbeddedInput::DsparkContext { captures } => {
                validate_dspark_target_capture(&self.construction.args, captures)?;
                let dspark = self
                    .static_modules
                    .dspark
                    .as_mut()
                    .ok_or_else(|| Error::backend("V4 checkpoint has no DSpark module"))?;
                let main = dspark
                    .main_norm
                    .forward(&dspark.main_projection.forward(captures, context)?, context)?;
                let hidden = broadcast_streams::<B>(&main, &self.construction.args, context)?;
                (
                    captures.clone(),
                    main,
                    hidden,
                    None,
                    ForwardMode::DsparkContext,
                )
            }
            EmbeddedInput::DsparkProposal { anchor, capacity } => {
                let config = self
                    .construction
                    .args
                    .dspark
                    .as_ref()
                    .ok_or_else(|| Error::backend("V4 checkpoint has no DSpark module"))?;
                validate_dspark_proposal(config, anchor, capacity)?;
                let input_ids = if capacity == 1 {
                    anchor.clone()
                } else {
                    let noise = B::Tensor::full_i32(
                        config.noise_token_id,
                        &[
                            anchor.dim(0),
                            i32::try_from(capacity - 1).map_err(Error::backend)?,
                        ],
                        context,
                    )?;
                    B::Tensor::concatenate(&[anchor.clone(), noise], 1, context)?
                };
                let embedded = self.lookup_tokens(&input_ids, parallel, context)?;
                let hidden = broadcast_streams::<B>(&embedded, &self.construction.args, context)?;
                let mask = Some(dspark_bidirectional_mask::<B::Tensor>(capacity, context)?);
                (
                    input_ids,
                    embedded,
                    hidden,
                    mask,
                    ForwardMode::DsparkProposal,
                )
            }
        };
        Ok(LayeredForwardState {
            hidden,
            context: ForwardContext {
                input_ids,
                embedded,
                mask,
                mode,
                target_capture: None,
                draft_logits: None,
                draft_hidden: None,
                captures: self
                    .construction
                    .args
                    .target_capture_policy
                    .as_ref()
                    .map_or_else(Vec::new, |policy| vec![None; policy.len()]),
            },
        })
    }

    /// Embeds tokens and broadcasts them across hyper-connection streams for
    /// a pipeline-partitioned target pass.
    pub fn pipeline_embed(
        &mut self,
        tokens: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let embedded = self
            .static_modules
            .text
            .embeddings
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
            .forward(tokens, context)?;
        broadcast_streams::<B>(&embedded, &self.construction.args, context)
    }

    /// Applies vocabulary-parallel lookup and architecture-owned stream broadcast.
    pub fn pipeline_embed_parallel(
        &mut self,
        tokens: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let embedded = B::vocabulary_parallel_lookup(
            self.static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
            tokens,
            EmbeddingLookupPolicy::Strict,
            parallel,
            context,
        )?;
        broadcast_streams::<B>(&embedded, &self.construction.args, context)
    }

    /// Collapses hyper streams, applies the final norm, and projects logits on
    /// the final pipeline stage.
    pub fn pipeline_finish(
        &mut self,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.finish_target_instrumented(
            hidden,
            None,
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }

    fn finish_target_instrumented(
        &mut self,
        hidden: &B::Tensor,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut crate::decoder::ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let effective = if instrumentation.enabled() {
            Some(instrumentation.apply("streams", hidden.clone())?)
        } else {
            None
        };
        let collapsed = instrumentation.collapse_streams::<B>(
            "stream_coefficients",
            self.static_modules
                .hyper_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own hyper head storage"))?,
            effective.as_ref().unwrap_or(hidden),
            context,
        )?;
        let normalized = instrumentation.normalize_readout(
            &collapsed,
            self.static_modules
                .text
                .norm
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own normalization storage"))?,
            context,
        )?;
        let head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        let logits = match parallel {
            Some(parallel) => instrumentation.project_vocabulary::<B>(
                "projection_input",
                head,
                &normalized,
                parallel,
                context,
            )?,
            None => instrumentation.project::<B>(
                "projection_input",
                head,
                &normalized,
                None,
                context,
            )?,
        };
        instrumentation.apply("linear", logits)
    }

    /// Collapses hyper streams and applies the final target normalization
    /// without projecting vocabulary logits.
    pub fn pipeline_finish_hidden(
        &mut self,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let hidden = self
            .static_modules
            .hyper_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own hyper head storage"))?
            .forward(hidden, context)?;
        self.static_modules
            .text
            .norm
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own normalization storage"))?
            .forward(&hidden, context)
    }

    /// Applies the complete tensor-parallel target output boundary.
    pub fn pipeline_finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.finish_target_instrumented(
            hidden,
            Some(parallel),
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }

    /// Executes one sequential embedded-prediction unit owned by the final
    /// pipeline stage.
    pub fn pipeline_forward_prediction<C>(
        &mut self,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
    {
        let embedded = self
            .static_modules
            .text
            .embeddings
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
            .forward(tokens, context)?;
        let output_head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        match unit {
            Unit::Prediction(unit) => {
                unit.forward(hidden, &embedded, tokens, cache, output_head, context)
            }
            Unit::Target(_) | Unit::Dspark(_) => Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            )),
        }
    }

    /// Executes one sequential embedded-prediction unit with runtime-supplied
    /// routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_forward_prediction_with_provider<C, P>(
        &mut self,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let embedded = self
            .static_modules
            .text
            .embeddings
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
            .forward(tokens, context)?;
        let output_head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        match unit {
            Unit::Prediction(unit) => unit.forward_with_provider(
                hidden,
                &embedded,
                tokens,
                cache,
                output_head,
                pass,
                provider,
                context,
            ),
            Unit::Target(_) | Unit::Dspark(_) => Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            )),
        }
    }

    /// Executes a rank-local sequential predictor using the architecture-owned
    /// vocabulary shards and the backend-neutral collective hooks.
    pub fn pipeline_forward_prediction_neutral_parallel<C>(
        &mut self,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
    {
        let embedded = B::vocabulary_parallel_lookup(
            self.static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
            tokens,
            EmbeddingLookupPolicy::Strict,
            parallel,
            context,
        )?;
        let head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        match unit {
            Unit::Prediction(unit) => unit.forward_parallel(
                hidden,
                &embedded,
                tokens,
                cache,
                context,
                |value, context| B::sum_parallel(value, parallel, context),
                |value, context| B::vocabulary_parallel_project(head, value, parallel, context),
            ),
            Unit::Target(_) | Unit::Dspark(_) => Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            )),
        }
    }

    /// Executes a rank-local sequential predictor with supplied experts and
    /// architecture-owned vocabulary shards.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_forward_prediction_neutral_parallel_with_provider<C, P>(
        &mut self,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let embedded = B::vocabulary_parallel_lookup(
            self.static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
            tokens,
            EmbeddingLookupPolicy::Strict,
            parallel,
            context,
        )?;
        let head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        match unit {
            Unit::Prediction(unit) => unit.forward_parallel_with_provider(
                hidden,
                &embedded,
                tokens,
                cache,
                pass,
                provider,
                context,
                |value, context| B::sum_parallel(value, parallel, context),
                |value, context| B::vocabulary_parallel_project(head, value, parallel, context),
            ),
            Unit::Target(_) | Unit::Dspark(_) => Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            )),
        }
    }

    /// Executes one sequential predictor with its complete component and invocation evidence.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_forward_prediction_observed<C, O>(
        &mut self,
        unit: &mut Unit<B>,
        depth: usize,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: oi_kit_inference_runtime::ExpertPass,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let Unit::Prediction(unit) = unit else {
            return Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            ));
        };
        let embedded = match parallel {
            Some(parallel) => B::vocabulary_parallel_lookup(
                self.static_modules
                    .text
                    .embeddings
                    .as_mut()
                    .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
                tokens,
                EmbeddingLookupPolicy::Strict,
                parallel,
                context,
            )?,
            None => self
                .static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
                .forward(tokens, context)?,
        };
        let head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        let path = format!("mtp.{depth}");
        match parallel {
            Some(parallel) => unit.forward_parallel_observed(
                &path,
                hidden,
                &embedded,
                tokens,
                cache,
                head,
                parallel,
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            ),
            None => unit.forward_observed_with_provider(
                &path,
                hidden,
                &embedded,
                tokens,
                cache,
                head,
                pass,
                &mut oi_kit_inference_runtime::ResidentExpertProvider,
                context,
                observer,
            ),
        }
    }

    /// Provider and tensor-parallel selection retain the same prediction equations.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_forward_prediction_observed_with_provider<C, P, O>(
        &mut self,
        unit: &mut Unit<B>,
        depth: usize,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let Unit::Prediction(unit) = unit else {
            return Err(Error::backend(
                "a non-sequential V4 unit cannot execute as an embedded predictor",
            ));
        };
        let embedded = match parallel {
            Some(parallel) => B::vocabulary_parallel_lookup(
                self.static_modules
                    .text
                    .embeddings
                    .as_mut()
                    .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
                tokens,
                EmbeddingLookupPolicy::Strict,
                parallel,
                context,
            )?,
            None => self
                .static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
                .forward(tokens, context)?,
        };
        let head = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
        let path = format!("mtp.{depth}");
        match parallel {
            Some(parallel) => unit.forward_parallel_observed_with_provider(
                &path,
                hidden,
                &embedded,
                tokens,
                cache,
                head,
                pass,
                provider,
                parallel,
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            ),
            None => unit.forward_observed_with_provider(
                &path, hidden, &embedded, tokens, cache, head, pass, provider, context, observer,
            ),
        }
    }

    /// Converts the transport-visible target capture into the internal
    /// head-expanded activation consumed by one V4 predictor.
    pub fn begin_partition_prediction_hidden(
        &self,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if hidden.shape().len() == 3 {
            hidden.reshape(
                &[
                    hidden.dim(0),
                    hidden.dim(1),
                    self.construction.args.hc_mult,
                    self.construction.args.hidden_size,
                ],
                context,
            )
        } else {
            Ok(hidden.clone())
        }
    }

    /// Converts one completed V4 predictor result back to the canonical
    /// transport-visible hidden width.
    pub fn finish_partition_prediction_output(
        &self,
        output: super::mtp::PredictionOutput<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::mtp::PredictionOutput<B::Tensor>, Error> {
        let hidden = output.hidden.reshape(
            &[
                output.hidden.dim(0),
                output.hidden.dim(1),
                self.construction.args.hc_mult * self.construction.args.hidden_size,
            ],
            context,
        )?;
        Ok(super::mtp::PredictionOutput {
            logits: output.logits,
            hidden,
            tokens: output.tokens,
        })
    }

    /// Selects the shifted prefix used to warm sequential prediction caches.
    pub fn prepare_partition_prediction_replay(
        &self,
        hidden: &B::Tensor,
        tokens: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<(B::Tensor, B::Tensor)>, Error> {
        let sequence = tokens.dim(1);
        if sequence <= 1 {
            return Ok(None);
        }
        let hidden = self.begin_partition_prediction_hidden(hidden, context)?;
        let hidden = hidden.index(
            &[
                Index::Full,
                Index::Range(0, sequence - 1),
                Index::Full,
                Index::Full,
            ],
            context,
        )?;
        let next = tokens.index(&[Index::Full, Index::Range(1, sequence)], context)?;
        Ok(Some((hidden, next)))
    }

    /// Rebuilds the fused DSpark context caches from concatenated target-layer
    /// captures. The caller controls transactionality by choosing the cache
    /// slice supplied here.
    pub fn pipeline_prefill_dspark_context<C, M>(
        &mut self,
        units: &mut [M],
        captures: &B::Tensor,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        if units.len() != caches.len() {
            return Err(Error::backend("DSpark unit/cache count mismatch"));
        }
        validate_dspark_target_capture(&self.construction.args, captures)?;
        let dspark = self
            .static_modules
            .dspark
            .as_mut()
            .ok_or_else(|| Error::backend("V4 checkpoint has no DSpark module"))?;
        let main = dspark
            .main_norm
            .forward(&dspark.main_projection.forward(captures, context)?, context)?;
        let hidden = broadcast_streams::<B>(&main, &self.construction.args, context)?;
        for (unit, cache) in units.iter_mut().zip(caches) {
            let Unit::Dspark(unit) = unit.as_mut() else {
                return Err(Error::backend("DSpark context received a non-DSpark unit"));
            };
            unit.prefill_attention_cache(&hidden, cache, context)?;
        }
        Ok(())
    }

    /// Rebuilds fused DSpark caches for an ordinary target using extension-owned modules.
    pub fn pipeline_prefill_dspark_extension_context<C, M>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [M],
        captures: &B::Tensor,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_prefill_dspark_extension_context_observed(
            strategy, dspark, units, captures, caches, context, None,
        )
    }

    /// Applies admitted cache-input interventions in the same context-preparation driver.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_prefill_dspark_extension_context_observed<C, M>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [M],
        captures: &B::Tensor,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
        observer: Option<&mut dyn oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error>>,
    ) -> Result<(), Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_prefill_dspark_extension_context_observed_with_modules::<C, crate::prediction_extension::invocation::ResidentPredictionModules<M>>(
            strategy, dspark, units, captures, caches, context, observer
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipeline_prefill_dspark_extension_context_observed_with_modules<C, I>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [I::Module],
        captures: &B::Tensor,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
        observer: Option<&mut dyn oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error>>,
    ) -> Result<(), Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        I: crate::prediction_extension::invocation::PredictionModuleInvoker<B, Unit<B>, C>,
    {
        if self
            .construction
            .args
            .target_capture_policy
            .as_ref()
            .map(V4TargetCapturePolicy::layer_ids)
            != Some(strategy.target_layer_ids())
        {
            return Err(Error::backend(
                "ordinary V4 target and DSpark extension capture policies differ",
            ));
        }
        strategy
            .validate_target_capture_shape(captures.shape())
            .map_err(|error| Error::backend(error.to_string()))?;
        if units.len() != caches.len() {
            return Err(Error::backend("DSpark unit/cache count mismatch"));
        }
        let mut instrumentation = match observer {
            Some(observer) => {
                crate::decoder::ComponentInstrumentation::new("dspark.context", observer)
            }
            None => crate::decoder::ComponentInstrumentation::disabled(),
        };
        instrumentation.observe("input", captures)?;
        let main = instrumentation.project::<B>(
            "projection_input",
            &mut dspark.main_projection,
            captures,
            None,
            context,
        )?;
        let main = instrumentation.apply("projected", main)?;
        let main = dspark.main_norm.forward(&main, context)?;
        let main = instrumentation.apply("normalized", main)?;
        let hidden = instrumentation.apply(
            "streams",
            broadcast_streams::<B>(&main, &self.construction.args, context)?,
        )?;
        for (depth, (unit, cache)) in units.iter_mut().zip(caches).enumerate() {
            I::invoke(
                unit,
                cache,
                context,
                |unit, cache| {
                    let Unit::Dspark(unit) = unit else {
                        return Err(Error::backend("DSpark context received a non-DSpark unit"));
                    };
                    match instrumentation.observer() {
                        Some(observer) => unit.prefill_attention_cache_observed(
                            &format!("dspark.context.layers.{depth}"),
                            &hidden,
                            cache,
                            context,
                            observer,
                        )?,
                        None => unit.prefill_attention_cache(&hidden, cache, context)?,
                    }
                    Ok(())
                },
                |_| [],
            )?;
        }
        Ok(())
    }

    /// Executes one fused proposal with extension modules and target vocabulary I/O.
    pub fn pipeline_dspark_extension_proposal<C, M>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_dspark_extension_proposal_observed(
            strategy, dspark, units, anchor, capacity, caches, None, context, None,
        )
    }

    /// Executes a tensor-partitioned fused proposal with target vocabulary shards.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_dspark_extension_proposal_neutral_parallel<C, M>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_dspark_extension_proposal_observed(
            strategy,
            dspark,
            units,
            anchor,
            capacity,
            caches,
            Some(parallel),
            context,
            None,
        )
    }

    /// Shared fused-proposal equation with optional causal component instrumentation.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_dspark_extension_proposal_observed<C, M>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: Option<&mut dyn oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error>>,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_dspark_extension_proposal_observed_with_modules::<C, crate::prediction_extension::invocation::ResidentPredictionModules<M>>(
            strategy, dspark, units, anchor, capacity, caches, parallel, context, observer
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipeline_dspark_extension_proposal_observed_with_modules<C, I>(
        &mut self,
        strategy: &crate::prediction_extension::DsparkPredictionStrategy,
        dspark: &mut DsparkStatic<B>,
        units: &mut [I::Module],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: Option<&mut dyn oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error>>,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        I: crate::prediction_extension::invocation::PredictionModuleInvoker<B, Unit<B>, C>,
    {
        strategy
            .validate_proposal_capacity(capacity)
            .map_err(|error| Error::backend(error.to_string()))?;
        validate_dspark_proposal(strategy.config(), anchor, capacity)?;
        if units.len() != caches.len() {
            return Err(Error::backend("DSpark unit/cache count mismatch"));
        }
        let input_ids = if capacity == 1 {
            anchor.clone()
        } else {
            let noise = B::Tensor::full_i32(
                strategy.config().noise_token_id,
                &[
                    anchor.dim(0),
                    i32::try_from(capacity - 1).map_err(Error::backend)?,
                ],
                context,
            )?;
            B::Tensor::concatenate(&[anchor.clone(), noise], 1, context)?
        };
        let mut instrumentation = match observer {
            Some(observer) => {
                crate::decoder::ComponentInstrumentation::new("dspark.proposal", observer)
            }
            None => crate::decoder::ComponentInstrumentation::disabled(),
        };
        let embedded = match parallel {
            Some(parallel) => B::vocabulary_parallel_lookup(
                self.static_modules
                    .text
                    .embeddings
                    .as_mut()
                    .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
                &input_ids,
                EmbeddingLookupPolicy::Strict,
                parallel,
                context,
            )?,
            None => self
                .static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
                .forward(&input_ids, context)?,
        };
        let embedded = instrumentation.apply("embedding", embedded)?;
        let mut hidden = instrumentation.apply(
            "input",
            broadcast_streams::<B>(&embedded, &self.construction.args, context)?,
        )?;
        for (depth, (unit, cache)) in units.iter_mut().zip(caches).enumerate() {
            hidden = I::invoke(
                unit,
                cache,
                context,
                |unit, cache| {
                    let Unit::Dspark(unit) = unit else {
                        return Err(Error::backend("DSpark proposal received a non-DSpark unit"));
                    };
                    let mask = dspark_bidirectional_mask::<B::Tensor>(capacity, context)?;
                    match (parallel, instrumentation.observer()) {
                        (Some(parallel), Some(observer)) => unit.forward_parallel_observed(
                            &format!("dspark.proposal.layers.{depth}"),
                            &hidden,
                            &input_ids,
                            Some(&mask),
                            Some(cache),
                            context,
                            observer,
                            |value, context| B::sum_parallel(value, parallel, context),
                        ),
                        (Some(parallel), None) => unit.forward_parallel(
                            &hidden,
                            &input_ids,
                            Some(&mask),
                            Some(cache),
                            context,
                            |value, context| B::sum_parallel(value, parallel, context),
                        ),
                        (None, Some(observer)) => unit.forward_observed(
                            &format!("dspark.proposal.layers.{depth}"),
                            &hidden,
                            &input_ids,
                            Some(&mask),
                            Some(cache),
                            context,
                            observer,
                        ),
                        (None, None) => {
                            unit.forward(&hidden, &input_ids, Some(&mask), Some(cache), context)
                        }
                    }
                },
                |output| [output],
            )?;
        }
        let logits = instrumentation.with_scope("readout", |instrumentation| {
            let hidden = instrumentation.apply("streams", hidden)?;
            let collapsed = instrumentation.collapse_streams::<B>(
                "stream_coefficients",
                &mut dspark.hyper_head,
                &hidden,
                context,
            )?;
            let normalized =
                instrumentation.normalize_readout(&collapsed, &mut dspark.output_norm, context)?;
            let head = self
                .static_modules
                .text
                .lm_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
            let logits = match parallel {
                Some(parallel) => instrumentation.project_vocabulary::<B>(
                    "projection_input",
                    head,
                    &normalized,
                    parallel,
                    context,
                )?,
                None => instrumentation.project::<B>(
                    "projection_input",
                    head,
                    &normalized,
                    None,
                    context,
                )?,
            };
            instrumentation.apply("linear", logits)
        })?;
        let adjustment = instrumentation.with_scope("markov", |instrumentation| {
            let input = dspark.markov_embedding.forward(anchor, context)?;
            let input = instrumentation.apply("input", input)?;
            let scores = instrumentation.project::<B>(
                "projection_input",
                &mut dspark.markov_output,
                &input,
                None,
                context,
            )?;
            instrumentation.apply("output", scores)
        })?;
        let logits = logits.add(&adjustment.broadcast_to(logits.shape(), context)?, context)?;
        instrumentation.apply("logits", logits)
    }

    /// Executes one transactional fused DSpark proposal block.
    pub fn pipeline_dspark_proposal<C, M>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_dspark_proposal_inner(
            units,
            anchor,
            capacity,
            caches,
            context,
            |unit, hidden, tokens, mask, cache, context| {
                unit.forward(hidden, tokens, Some(mask), Some(cache), context)
            },
        )
    }

    /// Executes one transactional fused DSpark proposal block with
    /// runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_dspark_proposal_with_provider<C, M, P>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
        P: oi_kit_inference_runtime::ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.pipeline_dspark_proposal_inner(
            units,
            anchor,
            capacity,
            caches,
            context,
            |unit, hidden, tokens, mask, cache, context| {
                unit.forward_with_provider(
                    hidden,
                    tokens,
                    Some(mask),
                    Some(cache),
                    pass,
                    provider,
                    context,
                )
            },
        )
    }

    /// Executes a tensor-partitioned DSpark proposal using the
    /// architecture-owned vocabulary shards.
    pub fn pipeline_dspark_proposal_neutral_parallel<C, M>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
    {
        self.pipeline_dspark_proposal_neutral_parallel_inner(
            units,
            anchor,
            capacity,
            caches,
            parallel,
            context,
            |unit, hidden, tokens, mask, cache, context| {
                unit.forward_parallel(
                    hidden,
                    tokens,
                    Some(mask),
                    Some(cache),
                    context,
                    |value, context| B::sum_parallel(value, parallel, context),
                )
            },
        )
    }

    /// Executes a tensor-partitioned DSpark proposal with supplied experts and
    /// architecture-owned vocabulary shards.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline_dspark_proposal_neutral_parallel_with_provider<C, M, P>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.pipeline_dspark_proposal_neutral_parallel_inner(
            units,
            anchor,
            capacity,
            caches,
            parallel,
            context,
            |unit, hidden, tokens, mask, cache, context| {
                unit.forward_parallel_with_provider(
                    hidden,
                    tokens,
                    Some(mask),
                    Some(cache),
                    pass,
                    provider,
                    context,
                    |value, context| B::sum_parallel(value, parallel, context),
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pipeline_dspark_proposal_neutral_parallel_inner<C, M, F>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        mut forward: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
        F: FnMut(
            &mut V4Block<B>,
            &B::Tensor,
            &B::Tensor,
            &B::Tensor,
            &mut C,
            &<B::Tensor as Tensor>::Context,
        ) -> Result<B::Tensor, Error>,
    {
        let config = self
            .construction
            .args
            .dspark
            .as_ref()
            .ok_or_else(|| Error::backend("V4 checkpoint has no DSpark module"))?;
        validate_dspark_proposal(config, anchor, capacity)?;
        if units.len() != caches.len() {
            return Err(Error::backend("DSpark unit/cache count mismatch"));
        }
        let input_ids = if capacity == 1 {
            anchor.clone()
        } else {
            let noise = B::Tensor::full_i32(
                config.noise_token_id,
                &[
                    anchor.dim(0),
                    i32::try_from(capacity - 1).map_err(Error::backend)?,
                ],
                context,
            )?;
            B::Tensor::concatenate(&[anchor.clone(), noise], 1, context)?
        };
        let embedded = B::vocabulary_parallel_lookup(
            self.static_modules
                .text
                .embeddings
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?,
            &input_ids,
            EmbeddingLookupPolicy::Strict,
            parallel,
            context,
        )?;
        let mut hidden = broadcast_streams::<B>(&embedded, &self.construction.args, context)?;
        for (unit, cache) in units.iter_mut().zip(caches) {
            let Unit::Dspark(unit) = unit.as_mut() else {
                return Err(Error::backend("DSpark proposal received a non-DSpark unit"));
            };
            let mask = dspark_bidirectional_mask::<B::Tensor>(capacity, context)?;
            hidden = forward(unit, &hidden, &input_ids, &mask, cache, context)?;
        }
        let dspark = self
            .static_modules
            .dspark
            .as_mut()
            .expect("validated DSpark static modules");
        let collapsed = dspark.hyper_head.forward(&hidden, context)?;
        let normalized = dspark.output_norm.forward(&collapsed, context)?;
        let mut logits = B::vocabulary_parallel_project(
            self.static_modules
                .text
                .lm_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?,
            &normalized,
            parallel,
            context,
        )?;
        let markov = dspark.markov_embedding.forward(anchor, context)?;
        let adjustment = dspark.markov_output.forward(&markov, context)?;
        logits = logits.add(&adjustment.broadcast_to(logits.shape(), context)?, context)?;
        Ok(logits)
    }

    fn pipeline_dspark_proposal_inner<C, M, F>(
        &mut self,
        units: &mut [M],
        anchor: &B::Tensor,
        capacity: usize,
        caches: &mut [C],
        context: &<B::Tensor as Tensor>::Context,
        mut forward: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        M: AsMut<Unit<B>>,
        F: FnMut(
            &mut V4Block<B>,
            &B::Tensor,
            &B::Tensor,
            &B::Tensor,
            &mut C,
            &<B::Tensor as Tensor>::Context,
        ) -> Result<B::Tensor, Error>,
    {
        let config = self
            .construction
            .args
            .dspark
            .as_ref()
            .ok_or_else(|| Error::backend("V4 checkpoint has no DSpark module"))?;
        validate_dspark_proposal(config, anchor, capacity)?;
        if units.len() != caches.len() {
            return Err(Error::backend("DSpark unit/cache count mismatch"));
        }
        let input_ids = if capacity == 1 {
            anchor.clone()
        } else {
            let noise = B::Tensor::full_i32(
                config.noise_token_id,
                &[
                    anchor.dim(0),
                    i32::try_from(capacity - 1).map_err(Error::backend)?,
                ],
                context,
            )?;
            B::Tensor::concatenate(&[anchor.clone(), noise], 1, context)?
        };
        let embedded = self
            .static_modules
            .text
            .embeddings
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own embedding storage"))?
            .forward(&input_ids, context)?;
        let mut hidden = broadcast_streams::<B>(&embedded, &self.construction.args, context)?;
        for (unit, cache) in units.iter_mut().zip(caches) {
            let Unit::Dspark(unit) = unit.as_mut() else {
                return Err(Error::backend("DSpark proposal received a non-DSpark unit"));
            };
            let mask = dspark_bidirectional_mask::<B::Tensor>(capacity, context)?;
            hidden = forward(unit, &hidden, &input_ids, &mask, cache, context)?;
        }
        let dspark = self
            .static_modules
            .dspark
            .as_mut()
            .expect("validated DSpark static modules");
        let collapsed = dspark.hyper_head.forward(&hidden, context)?;
        let normalized = dspark.output_norm.forward(&collapsed, context)?;
        let mut logits = self
            .static_modules
            .text
            .lm_head
            .as_mut()
            .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?
            .forward(&normalized, context)?;
        let markov = dspark.markov_embedding.forward(anchor, context)?;
        let adjustment = dspark.markov_output.forward(&markov, context)?;
        logits = logits.add(&adjustment.broadcast_to(logits.shape(), context)?, context)?;
        Ok(logits)
    }

    /// Executes one target or prediction unit with runtime-supplied experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_unit_with_provider<S, P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.construction.definition.unit(group, index)?;
        match unit {
            Unit::Target(unit) if group == 0 => {
                let hidden = unit.forward_with_provider(
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    pass,
                    provider,
                    context,
                )?;
                capture_target_layer(
                    self.construction.args.target_capture_policy.as_ref(),
                    index,
                    &hidden,
                    &mut forward.captures,
                    context,
                )?;
                Ok(hidden)
            }
            Unit::Prediction(unit) if group > 0 => {
                let output_head =
                    self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                        Error::backend("V4 does not own vocabulary output storage")
                    })?;
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let output =
                    unit.forward_with_provider(
                        hidden,
                        &forward.embedded,
                        &forward.input_ids,
                        state
                            .layer(layer.checked_sub(self.partition_target_start).ok_or_else(
                                || {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                },
                            )?)
                            .map_err(Error::backend)?,
                        output_head,
                        pass,
                        provider,
                        context,
                    )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let cache = state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?;
                match forward.mode {
                    ForwardMode::DsparkContext => {
                        unit.prefill_attention_cache(hidden, cache, context)?;
                        Ok(hidden.clone())
                    }
                    ForwardMode::DsparkProposal => unit.forward_with_provider(
                        hidden,
                        &forward.input_ids,
                        forward.mask.as_ref(),
                        Some(cache),
                        pass,
                        provider,
                        context,
                    ),
                    _ => Err(Error::backend("DSpark unit selected outside DSpark mode")),
                }
            }
            _ => Err(Error::backend(format!(
                "V4 execution unit does not match group {group}"
            ))),
        }
    }

    /// Executes one tensor-partitioned target, MTP, or DSpark unit while an
    /// external provider owns routed experts. Tensor reductions and
    /// vocabulary collectives remain scoped to `parallel`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_unit_parallel_with_provider<S, P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        pass: oi_kit_inference_runtime::ExpertPass,
        parallel: &B::ParallelContext,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.construction.definition.unit(group, index)?;
        match unit {
            Unit::Target(unit) if group == 0 => {
                let hidden = unit.forward_parallel_with_provider(
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    pass,
                    provider,
                    context,
                    |value, context| B::sum_parallel(value, parallel, context),
                )?;
                capture_target_layer(
                    self.construction.args.target_capture_policy.as_ref(),
                    index,
                    &hidden,
                    &mut forward.captures,
                    context,
                )?;
                Ok(hidden)
            }
            Unit::Prediction(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let head =
                    self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                        Error::backend("V4 does not own vocabulary output storage")
                    })?;
                let output = unit.forward_parallel_with_provider(
                    hidden,
                    &forward.embedded,
                    &forward.input_ids,
                    state
                        .layer(
                            layer
                                .checked_sub(self.partition_target_start)
                                .ok_or_else(|| {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                })?,
                        )
                        .map_err(Error::backend)?,
                    pass,
                    provider,
                    context,
                    |value, context| B::sum_parallel(value, parallel, context),
                    |value, context| B::vocabulary_parallel_project(head, value, parallel, context),
                )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let cache = state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?;
                match forward.mode {
                    ForwardMode::DsparkContext => {
                        unit.prefill_attention_cache(hidden, cache, context)?;
                        Ok(hidden.clone())
                    }
                    ForwardMode::DsparkProposal => unit.forward_parallel_with_provider(
                        hidden,
                        &forward.input_ids,
                        forward.mask.as_ref(),
                        Some(cache),
                        pass,
                        provider,
                        context,
                        |value, context| B::sum_parallel(value, parallel, context),
                    ),
                    _ => Err(Error::backend("DSpark unit selected outside DSpark mode")),
                }
            }
            _ => Err(Error::backend(format!(
                "V4 parallel execution unit does not match group {group}"
            ))),
        }
    }

    /// Executes one graph unit with stable target/MTP/DSpark observation and
    /// intervention points.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_unit_observed<S, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        match unit {
            Unit::Target(unit) if group == 0 => {
                let output = unit.forward_observed(
                    &format!("layers.{index}"),
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    context,
                    observer,
                )?;
                if let Some(position) = self
                    .construction
                    .args
                    .target_capture_policy
                    .as_ref()
                    .and_then(|policy| policy.position(index))
                {
                    let capture = B::Tensor::mean_axis(&output, 2, false, context)?;
                    observer.observe(&format!("dspark.target_captures.{position}"), &capture)?;
                    forward.captures[position] = Some(capture);
                }
                Ok(output)
            }
            Unit::Prediction(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let head =
                    self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                        Error::backend("V4 does not own vocabulary output storage")
                    })?;
                let output =
                    unit.forward_observed(
                        &format!("mtp.{}", group - 1),
                        hidden,
                        &forward.embedded,
                        &forward.input_ids,
                        state
                            .layer(layer.checked_sub(self.partition_target_start).ok_or_else(
                                || {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                },
                            )?)
                            .map_err(Error::backend)?,
                        head,
                        context,
                        observer,
                    )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(_) if group > 0 => {
                observer.observe(&format!("mtp.{}.capture", group - 1), hidden)?;
                let output = <Self as ComponentEquations<B, S>>::execute(
                    self,
                    self.construction.definition.unit_address(group, index)?,
                    unit,
                    hidden,
                    state,
                    forward,
                    context,
                )?;
                oi_kit_inference_runtime::observe_and_intervene(
                    observer,
                    &format!("mtp.{}.output", group - 1),
                    &output,
                )
            }
            _ => Err(Error::backend(format!(
                "V4 observed execution unit does not match group {group}"
            ))),
        }
    }

    /// Executes one observed graph unit with runtime-supplied experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_unit_observed_with_provider<S, O, P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        P: oi_kit_inference_runtime::ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        match unit {
            Unit::Target(unit) if group == 0 => {
                let output = unit.forward_observed_with_provider(
                    &format!("layers.{index}"),
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    pass,
                    provider,
                    context,
                    observer,
                )?;
                if let Some(position) = self
                    .construction
                    .args
                    .target_capture_policy
                    .as_ref()
                    .and_then(|policy| policy.position(index))
                {
                    let capture = B::Tensor::mean_axis(&output, 2, false, context)?;
                    observer.observe(&format!("dspark.target_captures.{position}"), &capture)?;
                    forward.captures[position] = Some(capture);
                }
                Ok(output)
            }
            Unit::Prediction(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let output_head =
                    self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                        Error::backend("V4 does not own vocabulary output storage")
                    })?;
                let output =
                    unit.forward_observed_with_provider(
                        &format!("mtp.{}", group - 1),
                        hidden,
                        &forward.embedded,
                        &forward.input_ids,
                        state
                            .layer(layer.checked_sub(self.partition_target_start).ok_or_else(
                                || {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                },
                            )?)
                            .map_err(Error::backend)?,
                        output_head,
                        pass,
                        provider,
                        context,
                        observer,
                    )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(unit) if group > 0 => {
                observer.observe(&format!("mtp.{}.capture", group - 1), hidden)?;
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let cache = state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?;
                let output = match forward.mode {
                    ForwardMode::DsparkContext => {
                        unit.prefill_attention_cache(hidden, cache, context)?;
                        hidden.clone()
                    }
                    ForwardMode::DsparkProposal => unit.forward_with_provider(
                        hidden,
                        &forward.input_ids,
                        forward.mask.as_ref(),
                        Some(cache),
                        pass,
                        provider,
                        context,
                    )?,
                    _ => return Err(Error::backend("DSpark unit selected outside DSpark mode")),
                };
                oi_kit_inference_runtime::observe_and_intervene(
                    observer,
                    &format!("mtp.{}.output", group - 1),
                    &output,
                )
            }
            _ => Err(Error::backend(format!(
                "V4 observed execution unit does not match group {group}"
            ))),
        }
    }
}

pub(super) fn declare_text_static_spec(args: &V4Args) -> StaticModuleSpec {
    StaticModuleSpec {
        normalization_groups: None,
        embedding_weight: "embed.weight".into(),
        normalization_weight: "norm.weight".into(),
        head_weight: "head.weight".into(),
        vocabulary: args.vocab_size,
        hidden_size: args.hidden_size,
        normalization_epsilon: args.rms_norm_eps,
        normalization_offset: 0.0,
        embedding_format: args.linear_format_for("embed.weight"),
        head_format: args.linear_format_for("head.weight"),
        tied_head: false,
    }
}

fn static_modules<B>(
    construction: &V4UnitFactory,
    selection: Option<&oi_kit_inference_runtime::ComponentSelection>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<StaticModules<B>, Error>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    let args = &construction.args;
    let owns = |role: &str| {
        selection.is_none_or(|selection| {
            selection.owns_storage(&oi_kit_inference_runtime::ParameterStorageId::StaticRole(
                role.into(),
            ))
        })
    };
    let hyper_spec = owns("hyper_head")
        .then(|| super::v4_specs::hyper_head_spec(args, "hc_head"))
        .transpose()?;
    let text = PartitionStaticModules::from_selected_construction(
        args.parameters().statics.clone(),
        construction.parallel_geometry.as_ref().map(|geometry| {
            (
                geometry.embedding_range().clone(),
                Some(geometry.output_range().clone()),
            )
        }),
        owns,
        context,
    )?;
    let hyper_head = hyper_spec
        .map(|spec| HyperHead::new(spec, context))
        .transpose()?;
    let dspark = if owns("mtp") {
        construction.construct_dspark::<B>(context)?
    } else {
        None
    };
    Ok(StaticModules {
        text,
        hyper_head,
        dspark,
    })
}

impl<B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> DsparkStatic<B> {
    fn new(args: &V4Args, context: &<B::Tensor as Tensor>::Context) -> Result<Self, Error> {
        let spec = super::v4_specs::dspark_spec(args)?;
        Ok(Self {
            main_projection: B::linear(spec.main_projection, context)?,
            main_norm: B::normalization(spec.main_norm, context)?,
            output_norm: B::normalization(spec.output_norm, context)?,
            hyper_head: HyperHead::new(spec.hyper_head, context)?,
            markov_embedding: B::embedding(spec.markov_embedding, context)?,
            markov_output: B::linear(spec.markov_output, context)?,
            confidence_head: B::linear(spec.confidence_head, context)?,
        })
    }
}

pub(crate) fn target_group_transport() -> oi_kit_inference_runtime::ArchitectureGroupTransport {
    let mut transport = crate::transport::decoder();
    transport.last_owner_static_roles.push("hyper_head".into());
    transport
}

/// Returns the architecture-owned routed expert specification for a target or MTP layer.
pub fn expert_bank_spec(
    args: &V4Args,
    layer: usize,
) -> Result<oi_kit_inference_nn::GroupedGatedProductSpec, Error> {
    let root = if layer < args.num_hidden_layers as usize {
        format!("layers.{layer}.ffn")
    } else {
        format!("mtp.{}.ffn", layer - args.num_hidden_layers as usize)
    };
    Ok(super::v4_specs::moe_spec(args, layer, &root, None)?
        .routed
        .parameters
        .experts)
}

/// Traverses the validated target and prediction schedule into construction-owned banks.
pub(crate) fn expert_bank_specs(
    args: &V4Args,
) -> Result<std::collections::BTreeMap<usize, oi_kit_inference_nn::GroupedGatedProductSpec>, Error>
{
    args.validate().map_err(Error::backend)?;
    let target = usize::try_from(args.num_hidden_layers).map_err(Error::backend)?;
    let prediction = usize::try_from(args.num_nextn_predict_layers).map_err(Error::backend)?;
    let total = target
        .checked_add(prediction)
        .ok_or_else(|| Error::backend("DeepSeek expert layer count overflowed"))?;
    (0..total)
        .map(|layer| expert_bank_spec(args, layer).map(|bank| (layer, bank)))
        .collect()
}

/// Complete routed/shared declaration; token-table ownership is supplied by `v4_specs`.
pub(super) fn declare_routed_spec_at(
    args: &V4Args,
    layer: usize,
    root: &str,
) -> Result<RoutedSpec, Error> {
    use oi_kit_inference_nn::{
        DeclareLogicalParameters, GatedProductPolicy, GroupScoring, LinearSpec, ParameterSpec,
        TopKGroupSelectionSpec, TopKGroupSelectorSpec,
    };
    let end = usize::try_from(
        args.num_hidden_layers
            .checked_add(args.num_nextn_predict_layers)
            .ok_or_else(|| Error::backend("V4 total layer count overflowed"))?,
    )
    .map_err(Error::backend)?;
    if layer >= end {
        return Err(Error::backend(format!(
            "V4 target or prediction layer {layer} is out of range"
        )));
    }
    let parameter = |name: String| ParameterSpec::trainable(name).map_err(Error::backend);
    let router_name = format!("{root}.gate.weight");
    let router_format = args
        .linear_formats
        .get(&router_name)
        .copied()
        .unwrap_or(LinearFormat::Dense);
    let mut selector = TopKGroupSelectorSpec::new(
        args.hidden_size,
        parameter(router_name.clone())?,
        crate::linear_format::standard_linear_format(&router_name, router_format)?,
        TopKGroupSelectionSpec::new(
            args.n_routed_experts,
            args.num_experts_per_tok,
            GroupScoring::SqrtSoftplus,
            args.norm_topk_prob,
        )?
        .with_groups(1, 1)?
        .with_weight_policy(1e-20, args.routed_scaling_factor)?,
    )?;
    if layer >= args.num_hash_layers as usize {
        selector = selector.with_correction_bias(parameter(format!("{root}.gate.bias"))?)?;
    }
    let experts = {
        let projection = |field: &str, row_layout| {
            let name = format!("{root}.switch_mlp.{field}");
            crate::linear_format::standard_expert_projection(
                &name,
                None,
                args.linear_format_for(&name),
                row_layout,
            )
        };
        oi_kit_inference_nn::GroupedGatedProductSpec::new(
            args.n_routed_experts,
            args.hidden_size,
            args.moe_intermediate_size,
            args.hidden_size,
            args.swiglu_limit.unwrap_or_default(),
            oi_kit_inference_nn::GatedProductGroupLayout::Packed {
                gate_up: projection(
                    "gate_up_proj",
                    oi_kit_inference_nn::LinearRowLayout::equal_partitions(2)?,
                )?,
                down: projection(
                    "down_proj",
                    oi_kit_inference_nn::LinearRowLayout::Contiguous,
                )?,
            },
        )?
    };
    let width = args
        .moe_intermediate_size
        .checked_mul(args.n_shared_experts)
        .ok_or_else(|| Error::backend("V4 shared expert width overflowed"))?;
    let linear = |field: &str, input, output| {
        let name = format!("{root}.shared_experts.{field}.weight");
        Ok::<_, Error>(LinearSpec {
            input,
            output,
            format: crate::linear_format::standard_linear_format(
                &name,
                args.linear_format_for(&name),
            )?,
            weight: parameter(name)?,
            bias: None,
        })
    };
    let spec = RoutedSpec {
        parameters: oi_kit_inference_nn::RoutedGatedProductSpec { selector, experts },
        shared: oi_kit_inference_nn::SplitGatedProductSpec::new(
            linear("w1", args.hidden_size, width)?,
            linear("w3", args.hidden_size, width)?,
            linear("w2", width, args.hidden_size)?,
            GatedProductPolicy::ordinary_silu(),
        )?,
    };
    spec.logical_parameters()?;
    Ok(spec)
}

/// Declares bounded local keys and every append-only pooling component for V4
/// target and prediction layers.
pub fn state_layout(args: &V4Args) -> Result<StateLayout, Error> {
    args.validate().map_err(Error::backend)?;
    let layers = usize::try_from(
        args.num_hidden_layers
            .checked_add(args.num_nextn_predict_layers)
            .ok_or_else(|| Error::backend("V4 total state layer count overflowed"))?,
    )
    .map_err(Error::backend)?;
    let attention =
        AttentionPolicy::sliding(u32::try_from(args.sliding_window).map_err(Error::backend)?)
            .map_err(Error::backend)?;
    let policies = (0..layers)
        .map(|layer| {
            let root = if layer < args.num_hidden_layers as usize {
                format!("layers.{layer}.attn")
            } else {
                format!("mtp.{}.attn", layer - args.num_hidden_layers as usize)
            };
            let spec = super::v4_specs::attention_spec(args, layer, &root)?;
            let mut fixed = Vec::new();
            if let Some(compressor) = &spec.compressor {
                fixed.extend(pooling_stream(0, compressor)?);
            }
            if let Some(indexer) = &spec.indexer {
                let compressor = &indexer.compressor;
                fixed.extend(pooling_stream(1, compressor)?);
            }
            if fixed.is_empty() {
                LayerCachePolicy::key_only(attention, 1, spec.kv.output).map_err(Error::backend)
            } else {
                LayerCachePolicy::key_only_with_state(
                    attention,
                    1,
                    spec.kv.output,
                    fixed,
                    Vec::new(),
                )
                .map_err(Error::backend)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let target_layers = usize::try_from(args.num_hidden_layers).map_err(Error::backend)?;
    let mut segments = vec![StateSegmentSpec::new(
        super::TARGET_STATE_SEGMENT,
        0..target_layers,
        StateSegmentLifetime::Persistent,
        0,
    )
    .map_err(Error::backend)?];
    if layers > target_layers {
        segments.push(
            StateSegmentSpec::new(
                super::PREDICTION_STATE_SEGMENT,
                target_layers..layers,
                StateSegmentLifetime::Persistent,
                if args.dspark.is_some() { 0 } else { -1 },
            )
            .map_err(Error::backend)?,
        );
    }
    StateLayout::segmented(
        LayerSchedule::new(layers, policies).map_err(Error::backend)?,
        segments,
    )
    .map_err(Error::backend)
}

fn pooling_stream(
    stream: u32,
    spec: &super::v4_specs::CompressorSpec,
) -> Result<Vec<StateTensorPolicy>, Error> {
    let ratio = NonZeroU32::new(u32::try_from(spec.ratio).map_err(Error::backend)?)
        .ok_or_else(|| Error::backend("V4 pooling ratio must be positive"))?;
    let pooled_width = spec.head_dimensions();
    let source_width = spec.wkv.output;
    let overlapping = spec.overlapping();
    let role = |component| StateTensorRole::Pooling { stream, component };
    let pending = |component| {
        StateTensorPolicy::new(
            role(component),
            vec![
                StateTensorDimension::Batch,
                StateTensorDimension::PrefixTokensRem(ratio),
                StateTensorDimension::fixed(source_width).map_err(Error::backend)?,
            ],
            StateTensorDtype::Floating,
            MutableStateResidency::AlwaysDeviceMutable,
        )
        .map(|policy| policy.when_prefix_remainder_nonzero(ratio))
        .map_err(Error::backend)
    };
    let mut tensors = vec![
        pending(PoolingStateComponent::PendingValues)?,
        pending(PoolingStateComponent::PendingGates)?,
        StateTensorPolicy::new_with_residency(
            role(PoolingStateComponent::Pooled),
            vec![
                StateTensorDimension::Batch,
                StateTensorDimension::PrefixTokensDiv(ratio),
                StateTensorDimension::fixed(pooled_width).map_err(Error::backend)?,
            ],
            StateTensorDtype::Floating,
            StateResidencyClass::SealablePaged,
        )
        .map(|policy| policy.when_prefix_at_least(ratio))
        .map_err(Error::backend)?,
    ];
    if overlapping {
        for component in [
            PoolingStateComponent::OverlapValues,
            PoolingStateComponent::OverlapGates,
        ] {
            tensors.push(
                StateTensorPolicy::new(
                    role(component),
                    vec![
                        StateTensorDimension::Batch,
                        StateTensorDimension::Fixed(ratio),
                        StateTensorDimension::fixed(pooled_width).map_err(Error::backend)?,
                    ],
                    StateTensorDtype::Floating,
                    MutableStateResidency::AlwaysDeviceMutable,
                )
                .map(|policy| policy.when_prefix_at_least(ratio))
                .map_err(Error::backend)?,
            );
        }
    }
    Ok(tensors)
}

fn broadcast_streams<B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>(
    hidden: &B::Tensor,
    args: &V4Args,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    oi_kit_inference_nn::residual_streams::ResidualStreamGeometry::new(
        args.hc_mult,
        args.hidden_size,
    )?
    .expand(hidden, context)
}

/// Validates source-free V4 invocation, storage, state and transport ownership.
pub fn component_definition(
    args: &V4Args,
    geometry: Option<&super::parallel::V4LocalGeometry>,
) -> Result<oi_kit_inference_runtime::ComponentDefinition, Error> {
    args.validate().map_err(Error::invalid_input_source)?;
    let state = match geometry {
        Some(geometry) => {
            geometry
                .validate_for(args)
                .map_err(Error::invalid_input_source)?;
            geometry.state_layout().clone()
        }
        None => state_layout(args)?,
    };
    let parameters = super::parallel::v4_parameters(args).map_err(Error::invalid_input_source)?;
    let definition = super::component::definition(
        "deepseek_v4",
        parameters,
        state,
        target_group_transport(),
        unit_path,
    )?;
    definition
        .map_unit_observation_boundaries(|address, boundaries| {
            if kernel_observations(args, address) {
                boundaries.clone().with_kernel_ownership()
            } else {
                boundaries.clone()
            }
        })
        .map_err(Error::from)
}

fn unit_path(address: ExecutionUnitAddress, _ordinal: usize) -> String {
    if address.group() == 0 {
        format!("layers.{}", address.index())
    } else {
        format!("mtp.{}", address.group() - 1)
    }
}
fn kernel_observations(args: &V4Args, address: ExecutionUnitAddress) -> bool {
    address.group() == 0 || args.dspark.is_none()
}

/// Selects executable formats while preserving logical consumers and observation seams.
pub fn project_parameters(
    args: &V4Args,
    definition: &Arc<oi_kit_inference_runtime::ComponentDefinition>,
) -> Result<Arc<oi_kit_inference_runtime::ComponentDefinition>, Error> {
    args.validate().map_err(Error::invalid_input_source)?;
    super::component::project_parameters(
        "deepseek_v4",
        super::parallel::v4_parameters(args).map_err(Error::invalid_input_source)?,
        definition,
    )
}
fn invalid_definition(
    definition: &oi_kit_inference_runtime::ComponentDefinition,
    resource: impl Into<String>,
) -> Error {
    oi_kit_inference_runtime::ComponentDefinitionError::Invalid {
        component: definition.id().into(),
        resource: resource.into(),
    }
    .into()
}
fn select_definition(
    args: &V4Args,
    definition: Arc<oi_kit_inference_runtime::ComponentDefinition>,
    geometry: Option<&super::parallel::V4LocalGeometry>,
) -> Result<Arc<oi_kit_inference_runtime::ComponentDefinition>, Error> {
    args.validate().map_err(Error::invalid_input_source)?;
    if definition.id() != "deepseek_v4" {
        return Err(invalid_definition(
            &definition,
            "DeepSeek-V4 component identity",
        ));
    }
    definition.validate_parameter_topology(
        &super::parallel::v4_parameters(args).map_err(Error::invalid_input_source)?,
    )?;
    let global = state_layout(args)?;
    let state = match geometry {
        Some(geometry) => {
            geometry
                .validate_for(args)
                .map_err(Error::invalid_input_source)?;
            geometry.state_layout().clone()
        }
        None => global.clone(),
    };
    if definition.state_layout() != &global && definition.state_layout() != &state {
        return Err(invalid_definition(
            &definition,
            "V4 retained state differs from global or selected geometry",
        ));
    }
    if let Some((_, layout)) = definition.parameters().partition_layout() {
        let retained = super::parallel::v4_local_geometry(args, layout)
            .map_err(Error::invalid_input_source)?;
        let full = oi_kit_inference_nn::VocabularyParallelRange {
            global_vocabulary: args.vocab_size as usize,
            local: 0..args.vocab_size as usize,
        };
        let selected = geometry.map_or(args, super::parallel::V4LocalGeometry::args);
        let actual = retained.args();
        if retained.state_layout() != &state
            || retained.embedding_range()
                != geometry.map_or(&full, super::parallel::V4LocalGeometry::embedding_range)
            || retained.output_range()
                != geometry.map_or(&full, super::parallel::V4LocalGeometry::output_range)
            || actual.num_attention_heads != selected.num_attention_heads
            || actual.o_groups != selected.o_groups
            || actual.moe_intermediate_size != selected.moe_intermediate_size
            || geometry.is_some_and(|geometry| {
                retained.routed_expert_intermediate_range()
                    != geometry.routed_expert_intermediate_range()
                    || retained.shared_expert_intermediate_range()
                        != geometry.shared_expert_intermediate_range()
            })
        {
            return Err(invalid_definition(
                &definition,
                "V4 retained placement differs from selected geometry",
            ));
        }
    }
    super::component::validate(
        &definition,
        target_group_transport(),
        unit_path,
        |address, unit, boundaries| {
            if kernel_observations(args, address) {
                boundaries
                    == &oi_kit_inference_runtime::UnitObservationBoundaries::around(&unit.path)
                        .with_kernel_ownership()
            } else {
                !boundaries.is_kernel_owned()
            }
        },
    )?;
    definition.select_state_layout(&state).map_err(Error::from)
}

impl<B> ComponentKernel<B> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    type Input<'a>
        = EmbeddedInput<'a, B::Tensor>
    where
        Self: 'a;
    type Unit = Unit<B>;
    type ForwardContext = ForwardContext<B::Tensor>;
    type RetainedContextValues<'a>
        = RetainedValues<'a, B::Tensor>
    where
        Self: 'a,
        B::Tensor: 'a;
    type Error = Error;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<ModelStateIdentity, Self::Error> {
        state_identity(
            &self.construction.args,
            state.layout(),
            state.global_layer_offset(),
            topology,
        )
    }
    fn build_unit(
        &self,
        address: ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Unit, Self::Error> {
        let group = address.group();
        let index = address.index();
        self.construct_unit(group, index, context)
    }
    fn executes_group(&self, group: usize, forward: &Self::ForwardContext) -> bool {
        match forward.mode {
            ForwardMode::Target => group == 0,
            ForwardMode::Draft(depth) => group == depth + 1,
            ForwardMode::DsparkContext | ForwardMode::DsparkProposal => group > 0,
        }
    }
    fn prediction_target_capture(context: &Self::ForwardContext) -> Option<&B::Tensor> {
        context.target_capture()
    }
    fn prediction_target_placeholder_shape(
        &self,
        forward: &Self::ForwardContext,
    ) -> Result<Option<Vec<i32>>, Self::Error> {
        let input = forward.input_ids();
        let shape = match &self.construction.args.target_capture_policy {
            Some(policy) => vec![
                input.dim(0),
                input.dim(1),
                i32::try_from(policy.len())
                    .map_err(|_| Error::backend("target capture count exceeds i32"))?
                    .checked_mul(self.construction.args.hidden_size)
                    .ok_or_else(|| Error::backend("target capture width overflowed"))?,
            ],
            None => vec![
                input.dim(0),
                input.dim(1),
                self.construction.args.hidden_size,
            ],
        };
        Ok(Some(shape))
    }
    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _address: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        RetainedValues::new([
            Some(&forward.input_ids),
            Some(&forward.embedded),
            forward.mask.as_ref(),
            forward.target_capture.as_ref(),
            forward.draft_logits.as_ref(),
            forward.draft_hidden.as_ref(),
        ])
        .with_extras(&forward.captures)
    }
}
impl<B> ComponentPinnedResources<B> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    type Modules = StaticModules<B>;
    fn pinned_modules(&self) -> &Self::Modules {
        &self.static_modules
    }
    fn pinned_modules_mut(&mut self) -> &mut Self::Modules {
        &mut self.static_modules
    }
    fn visit_pinned<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: oi_kit_inference_runtime::StaticParameterVisitor<B>,
    {
        self.static_modules
            .text
            .decoder_resources()
            .visit(visitor)?;
        if let Some(head) = &self.static_modules.hyper_head {
            visitor.visit("hyper_head", head)?;
        }
        if let Some(dspark) = &self.static_modules.dspark {
            visitor.visit("mtp", dspark)?;
        }
        Ok(())
    }
    fn visit_pinned_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: oi_kit_inference_runtime::StaticParameterVisitorMut<B>,
    {
        self.static_modules
            .text
            .decoder_resources_mut()
            .visit(visitor)?;
        if let Some(head) = &mut self.static_modules.hyper_head {
            visitor.visit_mut("hyper_head", head)?;
        }
        if let Some(dspark) = &mut self.static_modules.dspark {
            visitor.visit_mut("mtp", dspark)?;
        }
        Ok(())
    }
}
impl<B, S> ComponentEquations<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    fn observation_hooks(&self) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        let complete = self.construction.args.dspark.is_none();
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(
            complete, complete, complete,
        )
    }
    fn begin<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error> {
        self.begin_instrumented(
            input,
            state,
            None,
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }
    fn begin_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.begin_instrumented(
            input,
            state,
            None,
            context,
            &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
        )
    }
    fn begin_group(
        &mut self,
        _group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        _state: &mut S,
        _forward: &mut Self::ForwardContext,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        Ok(dependencies.only().unwrap_or(initial).clone())
    }
    fn execute(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        let group = address.group();
        let index = address.index();
        self.construction.definition.unit(group, index)?;
        match unit {
            Unit::Target(unit) if group == 0 => {
                let hidden = unit.forward(
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    context,
                )?;
                capture_target_layer(
                    self.construction.args.target_capture_policy.as_ref(),
                    index,
                    &hidden,
                    &mut forward.captures,
                    context,
                )?;
                Ok(hidden)
            }
            Unit::Prediction(unit) if group > 0 => {
                let output_head =
                    self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                        Error::backend("V4 does not own vocabulary output storage")
                    })?;
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let output =
                    unit.forward(
                        hidden,
                        &forward.embedded,
                        &forward.input_ids,
                        state
                            .layer(layer.checked_sub(self.partition_target_start).ok_or_else(
                                || {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                },
                            )?)
                            .map_err(Error::backend)?,
                        output_head,
                        context,
                    )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let cache = state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?;
                match forward.mode {
                    ForwardMode::DsparkContext => {
                        unit.prefill_attention_cache(hidden, cache, context)?;
                        Ok(hidden.clone())
                    }
                    ForwardMode::DsparkProposal => unit.forward(
                        hidden,
                        &forward.input_ids,
                        forward.mask.as_ref(),
                        Some(cache),
                        context,
                    ),
                    _ => Err(Error::backend("DSpark unit selected outside DSpark mode")),
                }
            }
            _ => Err(Error::backend(format!(
                "V4 execution unit does not match group {group}"
            ))),
        }
    }
    fn execute_observed<O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let group = address.group();
        let index = address.index();
        V4Kernel::forward_unit_observed(
            self, group, index, unit, hidden, state, forward, context, observer,
        )
    }
    fn complete_group(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.complete_group_inner(group, hidden, forward, None, context)
    }
    fn finish(
        &mut self,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        match forward.mode {
            ForwardMode::Target => self.finish_target_instrumented(
                hidden,
                None,
                context,
                &mut crate::decoder::ComponentInstrumentation::disabled(),
            ),
            ForwardMode::Draft(_) | ForwardMode::DsparkProposal => forward
                .draft_logits
                .clone()
                .ok_or_else(|| Error::backend("V4 draft group produced no logits")),
            ForwardMode::DsparkContext => Ok(hidden.clone()),
        }
    }
    fn finish_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if matches!(forward.mode, ForwardMode::Target) {
            let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
            self.finish_target_instrumented(
                hidden,
                None,
                context,
                &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
            )
        } else {
            self.finish(hidden, state, forward, context)
        }
    }
}
impl<B, S> ParallelComponentKernel<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    fn parallel_observation_hooks(
        &self,
    ) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        let complete = self.construction.args.dspark.is_none();
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(
            complete, complete, complete,
        )
    }
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error> {
        self.begin_instrumented(
            input,
            state,
            Some(parallel),
            context,
            &mut crate::decoder::ComponentInstrumentation::disabled(),
        )
    }
    fn begin_parallel_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.begin_instrumented(
            input,
            state,
            Some(parallel),
            context,
            &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
        )
    }
    fn execute_parallel(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        let group = address.group();
        let index = address.index();
        self.construction.definition.unit(group, index)?;
        match unit {
            Unit::Target(unit) if group == 0 => {
                let hidden = unit.forward_parallel(
                    hidden,
                    &forward.input_ids,
                    forward.mask.as_ref(),
                    Some(
                        state
                            .layer(self.target_state_ordinal(index)?)
                            .map_err(Error::backend)?,
                    ),
                    context,
                    |value, context| B::sum_parallel(value, parallel, context),
                )?;
                capture_target_layer(
                    self.construction.args.target_capture_policy.as_ref(),
                    index,
                    &hidden,
                    &mut forward.captures,
                    context,
                )?;
                Ok(hidden)
            }
            Unit::Prediction(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let output =
                    unit.forward_parallel(
                        hidden,
                        &forward.embedded,
                        &forward.input_ids,
                        state
                            .layer(layer.checked_sub(self.partition_target_start).ok_or_else(
                                || {
                                    Error::backend(
                                        "V4 prediction state precedes selected partition",
                                    )
                                },
                            )?)
                            .map_err(Error::backend)?,
                        context,
                        |value, context| B::sum_parallel(value, parallel, context),
                        |value, context| {
                            B::vocabulary_parallel_project(
                                self.static_modules.text.lm_head.as_mut().ok_or_else(|| {
                                    Error::backend("V4 does not own vocabulary output storage")
                                })?,
                                value,
                                parallel,
                                context,
                            )
                        },
                    )?;
                forward.draft_logits = Some(output.logits);
                Ok(output.hidden)
            }
            Unit::Dspark(unit) if group > 0 => {
                let layer = usize::try_from(self.construction.args.num_hidden_layers)
                    .map_err(Error::backend)?
                    + group
                    - 1;
                let cache = state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?;
                match forward.mode {
                    ForwardMode::DsparkContext => {
                        unit.prefill_attention_cache(hidden, cache, context)?;
                        Ok(hidden.clone())
                    }
                    ForwardMode::DsparkProposal => unit.forward_parallel(
                        hidden,
                        &forward.input_ids,
                        forward.mask.as_ref(),
                        Some(cache),
                        context,
                        |value, context| B::sum_parallel(value, parallel, context),
                    ),
                    _ => Err(Error::backend("DSpark unit selected outside DSpark mode")),
                }
            }
            _ => Err(Error::backend(format!(
                "V4 parallel execution unit does not match group {group}"
            ))),
        }
    }
    fn execute_parallel_observed<O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,

        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let group = address.group();
        let index = address.index();
        self.construction.definition.unit(group, index)?;
        if let Unit::Target(block) = unit {
            if group != 0 {
                return Err(Error::backend(
                    "V4 target unit selected in prediction group",
                ));
            }
            let output = block.forward_parallel_observed(
                &format!("layers.{index}"),
                hidden,
                &forward.input_ids,
                forward.mask.as_ref(),
                Some(
                    state
                        .layer(self.target_state_ordinal(index)?)
                        .map_err(Error::backend)?,
                ),
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            )?;
            if let Some(position) = self
                .construction
                .args
                .target_capture_policy
                .as_ref()
                .and_then(|policy| policy.position(index))
            {
                let capture = B::Tensor::mean_axis(&output, 2, false, context)?;
                observer.observe(&format!("dspark.target_captures.{position}"), &capture)?;
                forward.captures[position] = Some(capture);
            }
            Ok(output)
        } else if let Unit::Prediction(unit) = unit {
            if group == 0 {
                return Err(Error::backend(
                    "V4 prediction unit selected in target group",
                ));
            }
            let layer = usize::try_from(self.construction.args.num_hidden_layers)
                .map_err(Error::backend)?
                + group
                - 1;
            let head = self
                .static_modules
                .text
                .lm_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
            let output = unit.forward_parallel_observed(
                &format!("mtp.{}", group - 1),
                hidden,
                &forward.embedded,
                &forward.input_ids,
                state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?,
                head,
                parallel,
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            )?;
            forward.draft_logits = Some(output.logits);
            Ok(output.hidden)
        } else if group > 0 {
            observer.observe(&format!("mtp.{}.capture", group - 1), hidden)?;
            let output = <Self as ParallelComponentKernel<B, S>>::execute_parallel(
                self,
                self.construction.definition.unit_address(group, index)?,
                unit,
                hidden,
                state,
                forward,
                parallel,
                context,
            )?;
            oi_kit_inference_runtime::observe_and_intervene(
                observer,
                &format!("mtp.{}.output", group - 1),
                &output,
            )
        } else {
            Err(Error::backend(
                "V4 prediction unit selected in target group",
            ))
        }
    }
    fn complete_group_parallel(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.complete_group_inner(group, hidden, forward, Some(parallel), context)
    }
    fn finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        match forward.mode {
            ForwardMode::Target => self.finish_target_instrumented(
                hidden,
                Some(parallel),
                context,
                &mut crate::decoder::ComponentInstrumentation::disabled(),
            ),
            ForwardMode::Draft(_) | ForwardMode::DsparkProposal => forward
                .draft_logits
                .clone()
                .ok_or_else(|| Error::backend("V4 draft group produced no logits")),
            ForwardMode::DsparkContext => Ok(hidden.clone()),
        }
    }
    fn finish_parallel_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if matches!(forward.mode, ForwardMode::Target) {
            let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
            self.finish_target_instrumented(
                hidden,
                Some(parallel),
                context,
                &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
            )
        } else {
            self.finish_parallel(hidden, state, forward, parallel, context)
        }
    }
}
impl<B, S> RoutedComponentKernel<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    fn routed_unit_observations(&self) -> bool {
        self.construction.args.dspark.is_none()
    }
    fn routed_sparse_observations(&self) -> bool {
        self.construction.args.dspark.is_none()
    }
    fn execute_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let group = address.group();
        let index = address.index();
        V4Kernel::forward_unit_with_provider(
            self, group, index, unit, hidden, state, forward, pass, provider, context,
        )
    }
    fn execute_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        let group = address.group();
        let index = address.index();
        V4Kernel::forward_unit_observed_with_provider(
            self, group, index, unit, hidden, state, forward, pass, provider, context, observer,
        )
    }
}
impl<B, S> ParallelRoutedComponentKernel<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    fn parallel_routed_unit_observations(&self) -> bool {
        self.construction.args.dspark.is_none()
    }
    fn parallel_routed_sparse_observations(&self) -> bool {
        self.construction.args.dspark.is_none()
    }
    fn execute_parallel_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let group = address.group();
        let index = address.index();
        V4Kernel::forward_unit_parallel_with_provider(
            self, group, index, unit, hidden, state, forward, pass, parallel, provider, context,
        )
    }
    fn execute_parallel_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let group = address.group();
        let index = address.index();
        self.construction.definition.unit(group, index)?;
        if let Unit::Target(block) = unit {
            if group != 0 {
                return Err(Error::backend(
                    "V4 target unit selected in prediction group",
                ));
            }
            let output = block.forward_parallel_observed_with_provider(
                &format!("layers.{index}"),
                hidden,
                &forward.input_ids,
                forward.mask.as_ref(),
                Some(
                    state
                        .layer(self.target_state_ordinal(index)?)
                        .map_err(Error::backend)?,
                ),
                pass,
                provider,
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            )?;
            if let Some(position) = self
                .construction
                .args
                .target_capture_policy
                .as_ref()
                .and_then(|policy| policy.position(index))
            {
                let capture = B::Tensor::mean_axis(&output, 2, false, context)?;
                observer.observe(&format!("dspark.target_captures.{position}"), &capture)?;
                forward.captures[position] = Some(capture);
            }
            Ok(output)
        } else if let Unit::Prediction(unit) = unit {
            if group == 0 {
                return Err(Error::backend(
                    "V4 prediction unit selected in target group",
                ));
            }
            let layer = usize::try_from(self.construction.args.num_hidden_layers)
                .map_err(Error::backend)?
                + group
                - 1;
            let head = self
                .static_modules
                .text
                .lm_head
                .as_mut()
                .ok_or_else(|| Error::backend("V4 does not own vocabulary output storage"))?;
            let output = unit.forward_parallel_observed_with_provider(
                &format!("mtp.{}", group - 1),
                hidden,
                &forward.embedded,
                &forward.input_ids,
                state
                    .layer(
                        layer
                            .checked_sub(self.partition_target_start)
                            .ok_or_else(|| {
                                Error::backend("V4 prediction state precedes selected partition")
                            })?,
                    )
                    .map_err(Error::backend)?,
                head,
                pass,
                provider,
                parallel,
                context,
                observer,
                |value, context| B::sum_parallel(value, parallel, context),
            )?;
            forward.draft_logits = Some(output.logits);
            Ok(output.hidden)
        } else if group > 0 {
            observer.observe(&format!("mtp.{}.capture", group - 1), hidden)?;
            let output = V4Kernel::forward_unit_parallel_with_provider(
                self, group, index, unit, hidden, state, forward, pass, parallel, provider, context,
            )?;
            oi_kit_inference_runtime::observe_and_intervene(
                observer,
                &format!("mtp.{}.output", group - 1),
                &output,
            )
        } else {
            Err(Error::backend(
                "V4 prediction unit selected in target group",
            ))
        }
    }
}
impl<B, S> PartitionComponentKernel<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    type Boundary = TargetBoundarySchema;
    fn partition_observation_hooks(
        &self,
        _tensor_parallel: bool,
    ) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        let complete = self.construction.args.dspark.is_none();
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(
            complete, complete, complete,
        )
    }
    fn boundary_schema(&self) -> Result<Self::Boundary, Self::Error> {
        TargetBoundarySchema::from_args(self.args())
    }
    fn begin_partition(
        &mut self,
        input: LayeredPartitionInput<'_, B::Tensor, TargetBoundary<B::Tensor>>,
        mask: Option<&B::Tensor>,
        _state: &mut S,
        selected: ComponentPartitionContext<'_, B>,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error> {
        let input = match input {
            LayeredPartitionInput::Tokens(tokens) => TargetPartitionInput::Tokens(tokens),
            LayeredPartitionInput::Hidden { hidden, auxiliary } => TargetPartitionInput::Hidden {
                hidden,
                boundary: auxiliary,
            },
        };
        self.begin_routed_target_partition(input, mask, selected.parallel, selected.native)
    }
    fn begin_partition_observed<O>(
        &mut self,
        input: LayeredPartitionInput<'_, B::Tensor, TargetBoundary<B::Tensor>>,
        mask: Option<&B::Tensor>,
        _state: &mut S,
        selected: ComponentPartitionContext<'_, B>,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let input = match input {
            LayeredPartitionInput::Tokens(tokens) => TargetPartitionInput::Tokens(tokens),
            LayeredPartitionInput::Hidden { hidden, auxiliary } => TargetPartitionInput::Hidden {
                hidden,
                boundary: auxiliary,
            },
        };
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.begin_routed_target_partition_instrumented(
            input,
            mask,
            selected.parallel,
            selected.native,
            &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
        )
    }
    fn finish_partition(
        &mut self,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredPartitionOutput<B::Tensor, TargetBoundary<B::Tensor>>, Self::Error> {
        match self.finish_routed_target_partition(
            hidden,
            forward,
            owns_output,
            parallel,
            context,
        )? {
            TargetPartitionOutput::Final {
                logits,
                draft_hidden,
            } => Ok(LayeredPartitionOutput::Final {
                output: logits,
                retained: Some(draft_hidden),
            }),
            TargetPartitionOutput::Boundary { hidden, boundary } => {
                Ok(LayeredPartitionOutput::Boundary {
                    hidden,
                    auxiliary: boundary,
                })
            }
        }
    }
    fn finish_partition_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredPartitionOutput<B::Tensor, TargetBoundary<B::Tensor>>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        match self.finish_routed_target_partition_instrumented(
            hidden,
            forward,
            owns_output,
            parallel,
            context,
            &mut crate::decoder::ComponentInstrumentation::new("readout", &mut borrowed),
        )? {
            TargetPartitionOutput::Final {
                logits,
                draft_hidden,
            } => Ok(LayeredPartitionOutput::Final {
                output: logits,
                retained: Some(draft_hidden),
            }),
            TargetPartitionOutput::Boundary { hidden, boundary } => {
                Ok(LayeredPartitionOutput::Boundary {
                    hidden,
                    auxiliary: boundary,
                })
            }
        }
    }
    fn enter_partition_group(
        &mut self,
        _group: usize,
        initial: &B::Tensor,
        _state: &mut S,
        _forward: &mut Self::ForwardContext,
        _parallel: Option<&B::ParallelContext>,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        Ok(initial.clone())
    }
}
impl<B, S> PipelineComponentKernel<B, S> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: PoolingAttentionCache<B::Tensor>,
{
    fn input_dimensions(&self, input: &Self::Input<'_>) -> Result<(i32, i32), Self::Error> {
        match input {
            EmbeddedInput::Target { tokens, .. } => Ok((tokens.dim(0), tokens.dim(1))),
            _ => Err(oi_kit_inference_nn::Error::backend(
                "target partition received prediction input",
            )),
        }
    }
    fn output_width(&self) -> i32 {
        self.construction.args.vocab_size
    }
    fn tensor_vocabulary_sharded(&self) -> bool {
        true
    }
    fn begin_pipeline<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        incoming: Option<(
            B::Tensor,
            <Self::Boundary as oi_kit_inference_runtime::ArchitectureBoundary>::Boundary<B::Tensor>,
        )>,
        state: &mut S,
        selected: ComponentPartitionContext<'_, B>,
        observer: &mut O,
    ) -> Result<
        oi_kit_inference_runtime::LayeredForwardState<B::Tensor, Self::ForwardContext>,
        Self::Error,
    >
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        let (tokens, mask) = match input {
            EmbeddedInput::Target { tokens, mask } => (tokens, mask),
            _ => {
                return Err(oi_kit_inference_nn::Error::backend(
                    "target partition received prediction input",
                ));
            }
        };
        let input = match incoming {
            Some((hidden, auxiliary)) => {
                oi_kit_inference_runtime::LayeredPartitionInput::Hidden { hidden, auxiliary }
            }
            None => oi_kit_inference_runtime::LayeredPartitionInput::Tokens(tokens),
        };
        self.begin_partition_observed(input, mask, state, selected, observer)
    }
}
impl<B> TextComponentKernel<B> for V4Kernel<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    fn text_input<'a>(tokens: &'a B::Tensor, mask: Option<&'a B::Tensor>) -> Self::Input<'a> {
        EmbeddedInput::Target { tokens, mask }
    }
}
