//! Portable temporal-plus-depth Moshi-family execution graph.

use crate::decoder::{self, Config as DecoderConfig, MultiTableEmbedding, NamedEmbeddingSpec};
use oi_kit_inference_core::sampling::{SamplingBackend, TokenDomain};
use oi_kit_inference_core::LayerSchedule;
use oi_kit_inference_nn::{
    AttentionCache, EmbeddingLookupPolicy, EmbeddingSpec, Error, LinearOperator, LinearSpec,
    NeuralBackend, NormalizationConstructionSpec, NormalizationOperator, ParameterSpec, Tensor,
    VocabularyParallelRange,
};
use oi_kit_inference_runtime::{
    ComponentAdapter, ComponentDefinition, ComponentEquations, ComponentKernel,
    ComponentPinnedResources, ComponentUnit, ExecutionUnitAddress, KernelParameterModules,
    LayerRuntimeState, LayeredForwardState, LayeredTraversalPoint, ParallelComponentKernel,
    ResettableRuntimeState, SequentialDecisionBoundary, SequentialDecisionError, StateLayout,
    StateSegmentId, StateSegmentLifetime, StateSegmentSpec, VocabularyModulePlacement,
};
use std::sync::Arc;

use super::{block, depth::DepthSlice, MoshiConfig};

/// Shared execution adapter for Moshi temporal and depth equations.
pub type LayeredModel<B> =
    ComponentAdapter<Arc<ComponentDefinition>, MoshiKernel<B>, KernelParameterModules>;

/// Declares canonical storage, invocation state and transport before native construction.
pub fn component_definition(
    config: &MoshiConfig,
    geometry: Option<&super::LocalGeometry>,
) -> Result<ComponentDefinition, Error> {
    let definition = super::parallel::parameter_contract(config)
        .map_err(Error::backend)?
        .into_definition();
    let definition = match geometry {
        None => definition,
        Some(geometry) => {
            geometry.validate_for(config).map_err(Error::backend)?;
            definition.select_state_layout(geometry.state_layout())?
        }
    };
    Ok(Arc::unwrap_or_clone(definition))
}

pub(super) fn definition_with_parameters(
    config: &MoshiConfig,
    parameters: oi_kit_inference_runtime::ArchitectureParameterDescription,
) -> Result<ComponentDefinition, Error> {
    config.temporal().validate_config()?;
    config.depth_template().validate_config()?;
    let state = state_layout(config)?;
    let temporal = config.temporal().num_hidden_layers() as usize;
    let depth = config.depth_template().num_hidden_layers() as usize;
    let units = (0..temporal)
        .map(|index| ComponentUnit {
            path: format!("transformer.layers.{index}"),
            state: index..index + 1,
        })
        .chain(
            (0..config.frame_schedule().depth_audio_codebooks()).map(|index| ComponentUnit {
                path: format!("depformer.slices.{index}"),
                state: temporal..temporal + depth,
            }),
        )
        .collect();
    let ownership = crate::transport::pipeline_with_output_state(0, temporal, &state);
    ComponentDefinition::new(
        "moshi",
        parameters,
        units,
        vec![crate::transport::decoder(), crate::transport::prediction()],
        "temporal_transformer",
        vec!["depth_codebook_slices".into()],
        state,
        ownership,
    )
    .map_err(Error::from)
}

/// Persistent temporal-cache segment identity.
pub const TEMPORAL_STATE_SEGMENT: &str = "temporal";
/// Frame-local reusable depth-cache segment identity.
pub const DEPTH_STATE_SEGMENT: &str = "depth";

/// Stable architecture-owned activation boundary used by parity fixtures.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ObservationPoint {
    /// Sum of text and audio embeddings before the temporal transformer.
    TemporalInput,
    /// Output of one temporal decoder block.
    TemporalLayer {
        /// Zero-based temporal decoder layer index.
        layer: usize,
    },
    /// Complete text-vocabulary logits after temporal normalization.
    TextLogits,
    /// Complete audio-vocabulary logits produced by one ordered depth slice.
    DepthSliceLogits {
        /// Zero-based ordered depth-slice index.
        slice: usize,
    },
}

impl ObservationPoint {
    /// Returns the canonical parameter-aligned observation path.
    pub fn path(self) -> String {
        match self {
            Self::TemporalInput => "temporal.input".into(),
            Self::TemporalLayer { layer } => format!("transformer.layers.{layer}.output"),
            Self::TextLogits => "text_linear.logits".into(),
            Self::DepthSliceLogits { slice } => {
                format!("depformer.slices.{slice}.logits")
            }
        }
    }
}

/// Returns every frozen observation point in production traversal order.
pub fn observation_points(config: &MoshiConfig) -> Vec<ObservationPoint> {
    let temporal_layers = usize::try_from(config.temporal().num_hidden_layers())
        .expect("validated Moshi temporal layer count fits usize");
    std::iter::once(ObservationPoint::TemporalInput)
        .chain((0..temporal_layers).map(|layer| ObservationPoint::TemporalLayer { layer }))
        .chain(std::iter::once(ObservationPoint::TextLogits))
        .chain(
            (0..config.frame_schedule().depth_audio_codebooks())
                .map(|slice| ObservationPoint::DepthSliceLogits { slice }),
        )
        .collect()
}

/// Pinned parameters that are not residency execution units.
#[derive(Debug, Clone, oi_kit_inference_nn::Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct StaticModules<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    /// Text followed by temporal audio-codebook embedding tables.
    pub embeddings: MultiTableEmbedding<B>,
    /// Final temporal normalization.
    pub output_norm: B::Normalization,
    /// Temporal text-vocabulary projection.
    pub text_output: B::Linear,
}

/// Backend-neutral construction inputs shared by parameter planning and allocation.
#[derive(Debug, Clone)]
pub(super) struct StaticConstruction {
    pub(super) embeddings: Vec<NamedEmbeddingSpec>,
    pub(super) output_norm: NormalizationConstructionSpec,
    pub(super) text_output: LinearSpec,
}

impl oi_kit_inference_nn::DeclareLogicalParameters for StaticConstruction {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<oi_kit_inference_nn::LogicalParameterDeclaration<'_>>, Error> {
        let mut parameters = Vec::new();
        for table in &self.embeddings {
            parameters.extend(
                oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(
                    &table.embedding,
                )?,
            );
        }
        parameters.extend(
            oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(&self.output_norm)?,
        );
        parameters.extend(
            oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(&self.text_output)?,
        );
        oi_kit_inference_nn::validate_logical_parameter_topology(&parameters)
            .map_err(Error::backend_source)?;
        Ok(parameters)
    }
}

impl StaticConstruction {
    pub(super) fn new(config: &super::MoshiPolicy) -> Result<Self, Error> {
        let spec = Self {
            embeddings: Self::embedding_specs(config)?,
            output_norm: NormalizationConstructionSpec::learned(
                config.temporal().hidden_size(),
                config.temporal().rms_norm_epsilon(),
                ParameterSpec::trainable("out_norm.weight").map_err(Error::backend)?,
            ),
            text_output: LinearSpec {
                input: config.temporal().hidden_size(),
                output: config.text_vocabulary_size(),
                weight: ParameterSpec::trainable("text_linear.weight").map_err(Error::backend)?,
                bias: None,
                format: crate::linear_format::standard_linear_format(
                    "text_linear.weight",
                    config.native_quantization().into(),
                )?,
            },
        };
        oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(&spec)?;
        Ok(spec)
    }

    fn embedding_specs(config: &super::MoshiPolicy) -> Result<Vec<NamedEmbeddingSpec>, Error> {
        let text_input_vocabulary = config
            .text_vocabulary_size()
            .checked_add(1)
            .ok_or_else(|| Error::backend("Moshi text input vocabulary overflowed"))?;
        let audio_input_vocabulary = config
            .audio_vocabulary_size()
            .checked_add(1)
            .ok_or_else(|| Error::backend("Moshi audio input vocabulary overflowed"))?;
        let mut embeddings = Vec::with_capacity(
            config
                .frame_schedule()
                .total_audio_codebooks()
                .saturating_add(1),
        );
        embeddings.push(NamedEmbeddingSpec {
            name: "text".into(),
            embedding: EmbeddingSpec {
                vocabulary: text_input_vocabulary,
                dimensions: config.temporal().hidden_size(),
                weight: ParameterSpec::trainable("text_emb.weight").map_err(Error::backend)?,
                format: crate::linear_format::standard_linear_format(
                    "text_emb.weight",
                    config.native_quantization().into(),
                )?,
            },
            lookup: EmbeddingLookupPolicy::ZeroSentinel(-1),
        });
        for codebook in 0..config.frame_schedule().total_audio_codebooks() {
            let name = format!("audio_embs.{codebook}.weight");
            embeddings.push(NamedEmbeddingSpec {
                name: format!("audio_{codebook}"),
                embedding: EmbeddingSpec {
                    vocabulary: audio_input_vocabulary,
                    dimensions: config.temporal().hidden_size(),
                    weight: ParameterSpec::trainable(&name).map_err(Error::backend)?,
                    format: crate::linear_format::standard_linear_format(
                        &name,
                        config.native_quantization().into(),
                    )?,
                },
                lookup: EmbeddingLookupPolicy::ZeroSentinel(-1),
            });
        }
        Ok(embeddings)
    }
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> StaticModules<B> {
    fn from_geometry(
        declared: &StaticConstruction,
        geometry: Option<&super::LocalGeometry>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let StaticConstruction {
            embeddings: specs,
            output_norm,
            text_output,
        } = declared.clone();
        let output_placement = match geometry {
            None => VocabularyModulePlacement::Local,
            Some(geometry) => {
                VocabularyModulePlacement::VocabularyParallel(VocabularyParallelRange {
                    global_vocabulary: text_output.output as usize,
                    local: geometry
                        .vocabulary_range(text_output.weight.id.as_str())
                        .cloned()
                        .ok_or_else(|| Error::backend("missing local text output range"))?,
                })
            }
        };
        output_placement.validate_rows(text_output.output)?;
        let embeddings = match geometry {
            None => MultiTableEmbedding::new(specs, context)?,
            Some(geometry) => {
                let ranges = specs
                    .iter()
                    .map(|spec| {
                        let target = spec.embedding.weight.id.as_str();
                        let range = VocabularyParallelRange {
                            global_vocabulary: spec.embedding.vocabulary as usize,
                            local: geometry.vocabulary_range(target).cloned().ok_or_else(|| {
                                Error::backend(format!("missing local range for {target}"))
                            })?,
                        };
                        range.validate_global_rows(spec.embedding.vocabulary)?;
                        Ok(range)
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                MultiTableEmbedding::new_vocabulary_parallel(specs, ranges, context)?
            }
        };
        let output_norm = B::normalization(output_norm, context)?;
        let text_output = output_placement
            .materialize_linear::<B>(text_output, context)?
            .expect("Moshi owns its text output");
        Ok(Self {
            embeddings,
            output_norm,
            text_output,
        })
    }
}

/// One resident or bounded execution unit in the two-group graph.
#[derive(Debug, Clone, oi_kit_inference_nn::Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum Unit<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    /// One temporal shared decoder block.
    Temporal(block::Block<B>),
    /// One complete ordered depth-codebook slice.
    Depth(DepthSlice<B>),
}

/// Prepared text and per-codebook temporal input tokens.
pub struct Input<'a, T> {
    /// Text tokens shaped like each audio-codebook token tensor.
    pub text: &'a T,
    /// One token tensor per temporal audio codebook.
    pub audio: &'a [&'a T],
    /// Optional caller-supplied temporal attention mask.
    pub mask: Option<&'a T>,
}

/// Architecture values retained through one temporal-plus-depth pass.
pub struct ForwardContext<T> {
    temporal_mask: Option<T>,
    allow_sliding_prefill: bool,
    temporal_output: Option<T>,
    text_logits: Option<T>,
    previous_depth_token: Option<T>,
}

impl<T> oi_kit_inference_nn::RetainedTensorRoots<T> for ForwardContext<T> {
    fn visit_retained_tensors<'a>(&'a self, visitor: &mut dyn FnMut(&'a T)) {
        [
            self.temporal_mask.as_ref(),
            self.temporal_output.as_ref(),
            self.text_logits.as_ref(),
            self.previous_depth_token.as_ref(),
        ]
        .into_iter()
        .flatten()
        .for_each(visitor);
    }
}

impl<T> ForwardContext<T> {
    /// Borrows the shared temporal attention mask.
    pub const fn temporal_mask(&self) -> Option<&T> {
        self.temporal_mask.as_ref()
    }

    /// Whether temporal sliding attention may use its optimized prefill path.
    pub const fn allow_sliding_prefill(&self) -> bool {
        self.allow_sliding_prefill
    }

    /// Borrows text logits after the temporal group.
    pub const fn text_logits(&self) -> Option<&T> {
        self.text_logits.as_ref()
    }

    /// Records normalized temporal state and complete text logits.
    pub fn set_temporal_outputs(&mut self, temporal: T, text_logits: T) {
        self.temporal_output = Some(temporal);
        self.text_logits = Some(text_logits);
    }

    /// Replaces complete text logits at the declared decision boundary.
    ///
    /// Realtime observation uses this before the sequential decision driver,
    /// so the intervened value is the one actually consumed by sampling and
    /// retained through completion.
    pub fn replace_text_logits(&mut self, text_logits: T) {
        self.text_logits = Some(text_logits);
    }
}

/// Builds the exact persistent-temporal plus frame-local-depth state layout.
pub fn state_layout(config: &MoshiConfig) -> Result<StateLayout, Error> {
    let temporal = decoder::cache_layout(config.temporal())?;
    let depth = decoder::cache_layout(config.depth_template())?;
    let temporal_count = temporal.len();
    let depth_count = depth.len();
    let policies = temporal
        .iter()
        .cloned()
        .chain(depth.iter().cloned())
        .collect::<Vec<_>>();
    let schedule = LayerSchedule::new(policies.len(), policies).map_err(Error::backend)?;
    StateLayout::segmented(
        schedule,
        [
            StateSegmentSpec::new(
                TEMPORAL_STATE_SEGMENT,
                0..temporal_count,
                StateSegmentLifetime::Persistent,
                0,
            )
            .map_err(Error::backend)?,
            StateSegmentSpec::new(
                DEPTH_STATE_SEGMENT,
                temporal_count..temporal_count + depth_count,
                StateSegmentLifetime::FrameLocal,
                0,
            )
            .map_err(Error::backend)?,
        ],
    )
    .map_err(Error::backend)
}

/// One portable Moshi-family model shared by resident and bounded runtimes.
pub struct MoshiKernel<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> {
    parameters: super::MoshiParameterContract,
    definition: Arc<ComponentDefinition>,
    config: MoshiConfig,
    static_modules: StaticModules<B>,
    parallel_geometry: Option<super::LocalGeometry>,
    parallel_execution_identity: Option<String>,
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>
    oi_kit_inference_runtime::RealtimeArchitectureIdentity for MoshiKernel<B>
{
    fn realtime_construction_identity(
        &self,
    ) -> Result<oi_kit_inference_runtime::RealtimeArchitectureConstructionIdentity, String> {
        let fingerprint = self.config.architecture_fingerprint();
        let identity = |value: String| {
            oi_kit_inference_runtime::RealtimeIdentity::new(value)
                .map_err(|error| error.to_string())
        };
        Ok(
            oi_kit_inference_runtime::RealtimeArchitectureConstructionIdentity::new(
                identity(format!("moshi.realtime:{fingerprint}"))?,
                identity(format!("moshi.schedule:{fingerprint}"))?,
                identity(match &self.parallel_execution_identity {
                    Some(execution) => format!("moshi.state:{execution}"),
                    None if self.parallel_geometry.is_none() => {
                        format!("moshi.state:{fingerprint};replicated")
                    }
                    None => {
                        return Err(
                            "Moshi tensor-parallel architecture has no selected execution identity"
                                .into(),
                        );
                    }
                })?,
            ),
        )
    }
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> MoshiKernel<B> {
    /// Builds unloaded modules from the retained parameter declaration.
    pub fn new(
        parameters: super::MoshiParameterContract,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let definition = parameters.retained_definition();
        Self::from_prepared(parameters, definition, None, None, context)
    }

    /// Builds rank-local modules from the same declaration and selected geometry.
    pub fn new_parallel(
        parameters: super::MoshiParameterContract,
        geometry: super::LocalGeometry,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        geometry
            .validate_for(parameters.configuration())
            .map_err(Error::backend)?;
        let definition = parameters
            .retained_definition()
            .select_state_layout(geometry.state_layout())?;
        Self::from_prepared(parameters, definition, Some(geometry), None, context)
    }

    pub(super) fn from_prepared(
        parameters: super::MoshiParameterContract,
        definition: Arc<ComponentDefinition>,
        parallel_geometry: Option<super::LocalGeometry>,
        parallel_execution_identity: Option<String>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let config = parameters.configuration().clone();
        if let Some(geometry) = &parallel_geometry {
            geometry.validate_for(&config).map_err(Error::backend)?;
        }
        let static_modules = StaticModules::from_geometry(
            &parameters.declarations().statics,
            parallel_geometry.as_ref(),
            context,
        )?;
        Ok(Self {
            parameters,
            definition,
            config,
            static_modules,
            parallel_geometry,
            parallel_execution_identity,
        })
    }

    /// Couples the validated declaration with its typed equations and pinned resources.
    pub fn into_model(self) -> Result<LayeredModel<B>, Error> {
        ComponentAdapter::with_pinned_resources::<B>(self.definition.clone(), self)
            .map_err(Error::from)
    }

    /// Borrows normalized architecture policy.
    pub const fn config(&self) -> &MoshiConfig {
        &self.config
    }

    /// Borrows pinned model parameters.
    pub const fn static_modules(&self) -> &StaticModules<B> {
        &self.static_modules
    }

    /// Mutably borrows pinned model parameters.
    pub fn static_modules_mut(&mut self) -> &mut StaticModules<B> {
        &mut self.static_modules
    }

    /// Ordered text plus audio prediction count.
    pub fn decision_count(&self) -> usize {
        self.config
            .frame_schedule()
            .depth_audio_codebooks()
            .saturating_add(1)
    }

    fn build_unit_impl(
        &self,
        group: usize,
        index: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Unit<B>, Error> {
        if let Some(geometry) = &self.parallel_geometry {
            return geometry.build_unit(&self.parameters, group, index, context);
        }
        match group {
            0 => Ok(Unit::Temporal(block::build(
                self.config.temporal(),
                index,
                self.parameters
                    .declarations()
                    .temporal
                    .get(index)
                    .ok_or_else(|| Error::backend("missing temporal parameter owner"))?,
                context,
            )?)),
            1 => Ok(Unit::Depth(DepthSlice::new(
                &self.parameters,
                index,
                context,
            )?)),
            _ => unreachable!("group was validated"),
        }
    }

    /// Starts a pass from a caller-produced embedding against an explicit
    /// state layout, preserving the canonical depth-reset and mask lifecycle.
    pub fn begin_embedded_with_layout<S>(
        &mut self,
        hidden: B::Tensor,
        supplied_mask: Option<&B::Tensor>,
        state: &mut S,
        expected: &StateLayout,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error>
    where
        S: LayerRuntimeState<B> + ResettableRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor>,
    {
        if state.layout() != expected {
            return Err(Error::backend("Moshi runtime state layout mismatch"));
        }
        let depth = StateSegmentId::new(DEPTH_STATE_SEGMENT).map_err(Error::backend)?;
        state.reset_segment(&depth).map_err(Error::backend)?;
        let temporal_mask = if let Some(mask) = supplied_mask {
            Some(mask.clone())
        } else if hidden.dim(1) > 1 {
            let offset = state.layer(0).map_err(Error::backend)?.offset();
            Some(B::causal_mask(hidden.dim(1), offset, None, context)?)
        } else {
            None
        };
        Ok(LayeredForwardState {
            hidden,
            context: ForwardContext {
                temporal_mask,
                allow_sliding_prefill: supplied_mask.is_none(),
                temporal_output: None,
                text_logits: None,
                previous_depth_token: None,
            },
        })
    }
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> ComponentPinnedResources<B>
    for MoshiKernel<B>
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
        visitor.visit("embedding", &self.static_modules.embeddings)?;
        visitor.visit("norm", &self.static_modules.output_norm)?;
        visitor.visit("output", &self.static_modules.text_output)
    }
    fn visit_pinned_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: oi_kit_inference_runtime::StaticParameterVisitorMut<B>,
    {
        visitor.visit_mut("embedding", &mut self.static_modules.embeddings)?;
        visitor.visit_mut("norm", &mut self.static_modules.output_norm)?;
        visitor.visit_mut("output", &mut self.static_modules.text_output)
    }
}
impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> ComponentKernel<B>
    for MoshiKernel<B>
{
    type Input<'a>
        = Input<'a, B::Tensor>
    where
        Self: 'a;
    type Unit = Unit<B>;
    type ForwardContext = ForwardContext<B::Tensor>;
    type RetainedContextValues<'a>
        = std::iter::Flatten<std::array::IntoIter<Option<&'a B::Tensor>, 3>>
    where
        Self: 'a,
        B::Tensor: 'a;
    type Error = Error;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Self::Error> {
        topology.validate().map_err(Error::backend)?;
        let layer_count = self.definition.state_layout().len();
        let global_layer_end = state
            .global_layer_offset()
            .checked_add(state.layout().len())
            .ok_or_else(|| Error::backend("Moshi owned state range overflowed"))?;
        if global_layer_end > layer_count {
            return Err(Error::backend(format!(
                "Moshi owns state layers {}..{global_layer_end}, outside {layer_count} layers",
                state.global_layer_offset()
            )));
        }
        oi_kit_inference_runtime::ModelStateIdentity::new(
            self.config.family(),
            self.config.effective_model_type().as_str(),
            self.config.architecture_fingerprint(),
            layer_count,
            state.global_layer_offset(),
            0,
            topology,
        )
        .map_err(Error::backend)
    }
    fn static_parameter_recipes(
        &self,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<
        std::collections::BTreeMap<
            String,
            oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        >,
        String,
    > {
        Ok(super::checkpoint::canonical_recipes(&self.parameters, source)?.into_outputs())
    }
    fn build_unit(
        &self,
        address: ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Unit, Error> {
        self.build_unit_impl(address.group(), address.index(), context)
    }
    fn executes_group(&self, _group: usize, _forward: &Self::ForwardContext) -> bool {
        true
    }
    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _address: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        [
            forward.temporal_mask.as_ref(),
            forward.temporal_output.as_ref(),
            forward.previous_depth_token.as_ref(),
        ]
        .into_iter()
        .flatten()
    }
}
impl<B, S> ComponentEquations<B, S> for MoshiKernel<B>
where
    B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend,
    S: LayerRuntimeState<B> + ResettableRuntimeState<B>,
    S::LayerState: AttentionCache<B::Tensor>,
{
    fn begin<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error> {
        if input.audio.len() != self.config.frame_schedule().total_audio_codebooks() {
            return Err(Error::backend(format!(
                "Moshi temporal input has {} audio codebooks, expected {}",
                input.audio.len(),
                self.config.frame_schedule().total_audio_codebooks()
            )));
        }
        let tokens = std::iter::once(input.text)
            .chain(input.audio.iter().copied())
            .collect::<Vec<_>>();
        let hidden = self.static_modules.embeddings.forward(&tokens, context)?;
        let expected = state_layout(&self.config)?;
        self.begin_embedded_with_layout(hidden, input.mask, state, &expected, context)
    }
    fn begin_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        _state: &mut S,
        _forward: &mut Self::ForwardContext,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        match (group, dependencies.only()) {
            (0, None) => Ok(initial.clone()),
            (1, Some(temporal)) => Ok(temporal.clone()),
            _ => Err(Error::backend(format!(
                "Moshi group {group} received {} dependencies",
                dependencies.len()
            ))),
        }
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
        match (group, unit) {
            (0, Unit::Temporal(block)) => block::forward(
                block,
                index,
                hidden,
                forward.temporal_mask.as_ref(),
                forward.allow_sliding_prefill,
                state,
                context,
            ),
            (1, Unit::Depth(slice)) => {
                let temporal = forward
                    .temporal_output
                    .as_ref()
                    .ok_or_else(|| Error::backend("Moshi temporal output is unavailable"))?;
                let previous = forward.previous_depth_token.as_ref().ok_or_else(|| {
                    Error::backend("Moshi depth slice requires an accepted prior decision")
                })?;
                let transformer = self
                    .config
                    .depth_transformer(index)
                    .map_err(Error::backend)?;
                slice.forward(
                    &transformer,
                    temporal,
                    previous,
                    self.config.temporal().num_hidden_layers() as usize,
                    state,
                    context,
                )
            }
            _ => Err(Error::backend(
                "Moshi execution unit does not match its group",
            )),
        }
    }
    fn complete_group(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        _state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        if group == 0 {
            let temporal = self.static_modules.output_norm.forward(hidden, context)?;
            let logits = self
                .static_modules
                .text_output
                .forward(&temporal, context)?;
            forward.temporal_output = Some(temporal.clone());
            forward.text_logits = Some(logits);
            Ok(temporal)
        } else {
            Ok(hidden.clone())
        }
    }
    fn finish(
        &mut self,
        _hidden: &B::Tensor,
        _state: &mut S,
        forward: &Self::ForwardContext,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        forward
            .text_logits
            .clone()
            .ok_or_else(|| Error::backend("Moshi text logits are unavailable"))
    }
}
impl<B, S> ParallelComponentKernel<B, S> for MoshiKernel<B>
where
    B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend,
    S: LayerRuntimeState<B> + ResettableRuntimeState<B>,
    S::LayerState: AttentionCache<B::Tensor>,
{
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error> {
        let geometry = self
            .parallel_geometry
            .as_ref()
            .ok_or_else(|| Error::backend("Moshi model was not built with local geometry"))?;
        if input.audio.len() != self.config.frame_schedule().total_audio_codebooks() {
            return Err(Error::backend("Moshi parallel audio input count drifted"));
        }
        let tokens = std::iter::once(input.text)
            .chain(input.audio.iter().copied())
            .collect::<Vec<_>>();
        let hidden = self
            .static_modules
            .embeddings
            .forward_parallel(&tokens, parallel, context)?;
        let expected = geometry.state_layout().clone();
        self.begin_embedded_with_layout(hidden, input.mask, state, &expected, context)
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
        match (group, unit) {
            (0, Unit::Temporal(block)) => super::forward_temporal_block_parallel(
                block, index, hidden, state, forward, parallel, context,
            ),
            (1, Unit::Depth(slice)) => {
                let temporal = forward
                    .temporal_output
                    .as_ref()
                    .ok_or_else(|| Error::backend("Moshi temporal output is unavailable"))?;
                let previous = forward.previous_depth_token.as_ref().ok_or_else(|| {
                    Error::backend("Moshi depth slice requires an accepted prior decision")
                })?;
                let transformer = self
                    .config
                    .depth_transformer(index)
                    .map_err(Error::backend)?;
                slice.forward_parallel(
                    &transformer,
                    temporal,
                    previous,
                    self.config.temporal().num_hidden_layers() as usize,
                    state,
                    parallel,
                    context,
                )
            }
            _ => Err(Error::backend("Moshi parallel unit/group mismatch")),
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
        if group == 0 {
            let temporal = self.static_modules.output_norm.forward(hidden, context)?;
            let logits = B::vocabulary_parallel_project(
                &mut self.static_modules.text_output,
                &temporal,
                parallel,
                context,
            )?;
            forward.temporal_output = Some(temporal.clone());
            forward.text_logits = Some(logits);
            Ok(temporal)
        } else {
            Ok(hidden.clone())
        }
    }
}
/// Stateless mapping from the two-group graph to ordered runtime decisions.
#[derive(Debug, Clone, Copy)]
pub struct DecisionBoundary {
    text: TokenDomain,
    audio: TokenDomain,
}

impl DecisionBoundary {
    /// Creates target domains including the released padding embedding row.
    pub fn new(config: &MoshiConfig) -> Result<Self, Error> {
        let text = usize::try_from(
            config
                .text_vocabulary_size()
                .checked_add(1)
                .ok_or_else(|| Error::backend("Moshi text decision domain overflowed"))?,
        )
        .map_err(Error::backend)?;
        let audio = usize::try_from(
            config
                .audio_vocabulary_size()
                .checked_add(1)
                .ok_or_else(|| Error::backend("Moshi audio decision domain overflowed"))?,
        )
        .map_err(Error::backend)?;
        Ok(Self {
            text: TokenDomain::new(text),
            audio: TokenDomain::new(audio),
        })
    }

    /// Accepted text target IDs, including the released padding row.
    pub const fn text_token_domain(&self) -> TokenDomain {
        self.text
    }

    /// Accepted audio target IDs, including the released padding row.
    pub const fn audio_token_domain(&self) -> TokenDomain {
        self.audio
    }
}

impl<SB, T, E> SequentialDecisionBoundary<SB, ForwardContext<T>, E> for DecisionBoundary
where
    SB: SamplingBackend<Logits = T, Token = T>,
    T: Clone,
    SB::Error: std::fmt::Display,
    E: From<Error>,
{
    fn prediction_at(
        &self,
        point: LayeredTraversalPoint,
        _forward: &ForwardContext<T>,
    ) -> Option<usize> {
        match point {
            LayeredTraversalPoint::Group { group: 0 } => Some(0),
            LayeredTraversalPoint::Unit { group: 1, index } => Some(index + 1),
            _ => None,
        }
    }

    fn logits(
        &mut self,
        prediction: usize,
        _point: LayeredTraversalPoint,
        value: &T,
        forward: &mut ForwardContext<T>,
        _context: &SB::Context,
    ) -> Result<T, E> {
        if prediction == 0 {
            forward
                .text_logits
                .clone()
                .ok_or_else(|| Error::backend("Moshi text decision has no logits").into())
        } else {
            Ok(value.clone())
        }
    }

    fn token_domain(
        &mut self,
        prediction: usize,
        _point: LayeredTraversalPoint,
        _forward: &ForwardContext<T>,
    ) -> Result<TokenDomain, E> {
        Ok(if prediction == 0 {
            self.text
        } else {
            self.audio
        })
    }

    fn accept(
        &mut self,
        _prediction: usize,
        _point: LayeredTraversalPoint,
        token: &T,
        forward: &mut ForwardContext<T>,
        _context: &SB::Context,
    ) -> Result<(), E> {
        forward.previous_depth_token = Some(token.clone());
        Ok(())
    }

    fn decision_error(&mut self, error: SequentialDecisionError<SB::Error>) -> E {
        Error::backend(error.to_string()).into()
    }
}
