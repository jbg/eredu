//! Independent function-vocabulary projection over shared bounded execution.

use super::channels::{
    agree_parallel_projection, compute_type, validate_logits, ChannelError, DualChannelLogits,
    FunctionHead,
};
use crate::decoder::StaticModules;
use oi_kit_inference_core::BackendFailure;
use oi_kit_inference_core::SubmissionBackend;
use oi_kit_inference_nn::{
    DeclareLogicalParameters, DistributedNeuralBackend, LinearFormatSpec, LinearSpec,
    NeuralBackend, ParameterSpec, Tensor, VocabularyParallelRange,
};
use oi_kit_inference_runtime::{
    ArchitectureGroupKind, ArchitectureGroupPlacement, ArchitectureGroupTransport,
    ArchitectureMergeDestination, ArchitectureParameterDescription, ArchitectureStatePartitionPlan,
    ArchitectureStatePartitionRule, ComponentAdapter, ComponentDefinition, ComponentEquations,
    ComponentKernel, ComponentUnit, ExecutionGraph, ExecutionGroupSpec, ExecutionUnitAddress,
    ExecutionUnitLayout, LayeredForwardState, LayeredInvocation, LayeredTraversalHook,
    LayerwisePolicy, LayerwiseRuntime, LocalModelLayout, MemberSharding, OwnedParameterGroupSpec,
    ParallelComponentKernel, ParallelLayeredInvocation, ParameterGroupOwner, ParameterRole,
    StatelessComponentState, TensorPlacement,
};
use std::marker::PhantomData;

const FUNCTION: &str = "voicechat.function_head";
/// Logical function projection dimensions, independent of storage encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionHeadDimensions {
    /// Normalized Nemotron hidden width.
    pub width: i32,
    /// Complete function token domain.
    pub vocabulary: i32,
}
impl FunctionHeadDimensions {
    /// Validates logical dimensions without native resources.
    pub fn new(width: i32, vocabulary: i32) -> Result<Self, ChannelError> {
        let value = Self { width, vocabulary };
        value.validate()?;
        Ok(value)
    }
    /// Rejects invalid logical dimensions before parameter allocation.
    pub fn validate(self) -> Result<(), ChannelError> {
        if self.width <= 0 || self.vocabulary <= 0 {
            return Err(ChannelError::Configuration(
                "function-head dimensions must be positive",
            ));
        }
        Ok(())
    }
    /// Projects the normalized configuration's shared function-vocabulary domain.
    pub fn from_config(config: &super::config::VoiceChatConfig) -> Result<Self, ChannelError> {
        let width = i32::try_from(config.perception.output_dim).map_err(|_| {
            ChannelError::Configuration("function head width exceeds native indexing")
        })?;
        Self::new(width, super::channels::TEXT_VOCABULARY_SIZE as i32)
    }
    /// Validates normalized hidden rank, width and floating arithmetic before acquisition.
    pub fn validate_hidden<T: Tensor>(self, hidden: &T) -> Result<(), ChannelError> {
        self.validate()?;
        if hidden.shape().len() != 3
            || hidden.dim(2) != self.width
            || hidden.shape().iter().any(|n| *n <= 0)
        {
            return Err(ChannelError::Shape(
                "function head requires normalized [batch, sequence, width] hidden states",
            ));
        }
        compute_type(hidden)?;
        Ok(())
    }
}
/// Authoritative function-head parameter identity, logical geometry and selected encoding.
#[derive(Debug, Clone)]
pub struct FunctionHeadSpec {
    pub(super) projection: LinearSpec,
}
impl FunctionHeadSpec {
    /// Validates the complete function projection before any backend allocation.
    pub fn new(
        dimensions: FunctionHeadDimensions,
        format: LinearFormatSpec,
    ) -> Result<Self, ChannelError> {
        dimensions.validate()?;
        let mut weight = ParameterSpec::trainable("stt_model.function_head.weight")
            .map_err(oi_kit_inference_nn::Error::backend)?;
        weight.group = Some(FUNCTION.into());
        let declaration = Self {
            projection: LinearSpec {
                input: dimensions.width,
                output: dimensions.vocabulary,
                weight,
                bias: None,
                format,
            },
        };
        declaration.validate()?;
        Ok(declaration)
    }
    fn validate(&self) -> Result<(), ChannelError> {
        oi_kit_inference_nn::validate_logical_parameter_topology(&self.logical_parameters()?)
            .map_err(oi_kit_inference_nn::Error::backend_source)?;
        Ok(())
    }
    /// Selects exact storage companions while preserving logical geometry and ownership.
    pub fn with_format(mut self, format: LinearFormatSpec) -> Result<Self, ChannelError> {
        self.projection.format = format;
        self.validate()?;
        Ok(self)
    }
    /// Logical vocabulary projection dimensions, independent of physical encoding.
    pub fn dimensions(&self) -> FunctionHeadDimensions {
        FunctionHeadDimensions {
            width: self.projection.input,
            vocabulary: self.projection.output,
        }
    }
    /// Exact selected matrix encoding and companion identities.
    pub fn format(&self) -> &LinearFormatSpec {
        &self.projection.format
    }
}
impl DeclareLogicalParameters for FunctionHeadSpec {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<oi_kit_inference_nn::LogicalParameterDeclaration<'_>>, oi_kit_inference_nn::Error>
    {
        self.projection.logical_parameters()
    }
}

/// Retained readout slots and their parameter, invocation and placement projection.
#[derive(Debug, Clone)]
pub struct FunctionHeadDeclaration {
    spec: FunctionHeadSpec,
    definition: ComponentDefinition,
}
impl FunctionHeadDeclaration {
    /// Validates logical ownership and exact selected storage companions before allocation.
    pub fn new(spec: FunctionHeadSpec) -> Result<Self, ChannelError> {
        let definition = declared_definition(&spec)?;
        Ok(Self { spec, definition })
    }
    /// Authoritative typed projection used by module construction and source extensions.
    pub fn spec(&self) -> &FunctionHeadSpec {
        &self.spec
    }
    /// Logical geometry retained independently of physical encoding.
    pub fn dimensions(&self) -> FunctionHeadDimensions {
        self.spec.dimensions()
    }
    /// Validated parameter ownership and separately leased execution boundary.
    pub fn definition(&self) -> &ComponentDefinition {
        &self.definition
    }
    /// Selects physical storage companions while preserving declared identities and geometry.
    pub fn with_format(self, format: LinearFormatSpec) -> Result<Self, ChannelError> {
        Self::new(self.spec.with_format(format)?)
    }
    /// Validates vocabulary rows and coherent physical companion placement.
    pub fn parallel_range(
        &self,
        layout: &LocalModelLayout,
    ) -> Result<VocabularyParallelRange, ChannelError> {
        declared_parallel_range(&self.spec, layout)
    }
    fn into_parts(self) -> (FunctionHeadSpec, ComponentDefinition) {
        (self.spec, self.definition)
    }
}
impl oi_kit_inference_runtime::ComponentPreparationDeclaration for FunctionHeadDeclaration {
    fn parameters(&self) -> &ArchitectureParameterDescription {
        self.definition.parameters()
    }
}

/// Every admitted VoiceChat configuration validates against this published profile.
/// The retained source-free scope carries no payloads, backend resources or invocation state.
pub(crate) fn released_declaration() -> Result<&'static FunctionHeadDeclaration, ChannelError> {
    static DECLARATION: std::sync::OnceLock<Result<FunctionHeadDeclaration, String>> =
        std::sync::OnceLock::new();
    DECLARATION
        .get_or_init(|| {
            let config = super::config::released_configuration().map_err(|e| e.to_string())?;
            let dimensions =
                FunctionHeadDimensions::from_config(&config).map_err(|e| e.to_string())?;
            let format =
                LinearFormatSpec::unscaled(oi_kit_inference_checkpoint::LinearFormat::Dense)
                    .map_err(|e| e.to_string())?;
            let spec = FunctionHeadSpec::new(dimensions, format).map_err(|e| e.to_string())?;
            FunctionHeadDeclaration::new(spec).map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|reason| oi_kit_inference_nn::Error::backend(reason.clone()).into())
}

/// Portable independent function readout from an already normalized backbone result.
pub trait FunctionHeadExecution<B: NeuralBackend> {
    /// Logical geometry used by shared dual-head preflight.
    fn dimensions(&self) -> FunctionHeadDimensions;
    /// Projects the normalized hidden state through the independently leased head.
    fn project(
        &mut self,
        normalized: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError>;
    /// Validates replicated projection before either vocabulary head executes.
    fn validate_projection(&self, normalized: &B::Tensor) -> Result<(), ChannelError> {
        self.dimensions().validate_hidden(normalized)
    }
    /// Projects both vocabulary heads from one retained normalized backbone result.
    fn project_channels(
        &mut self,
        normalized: &B::Tensor,
        backbone: &mut StaticModules<B>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DualChannelLogits<B::Tensor>, ChannelError> {
        self.validate_projection(normalized)?;
        let agent = backbone.project_normalized(normalized, context)?;
        let function = self.project(normalized, context)?;
        validate_logits(&agent, &function, self.dimensions().vocabulary)?;
        Ok(DualChannelLogits { agent, function })
    }
}
impl<B: NeuralBackend> FunctionHeadExecution<B> for FunctionHead<B> {
    fn dimensions(&self) -> FunctionHeadDimensions {
        self.dimensions()
    }
    fn project(
        &mut self,
        normalized: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        self.project(normalized, context)
    }
    fn validate_projection(&self, normalized: &B::Tensor) -> Result<(), ChannelError> {
        self.validate_replicated_projection(normalized)
    }
}
/// Collective function readout over an already normalized backbone result.
/// The selected communicator belongs to this head and can differ from the backbone's.
pub trait ParallelFunctionHeadExecution<B: DistributedNeuralBackend>:
    FunctionHeadExecution<B>
{
    /// Validates hidden geometry and selected row ownership before either head executes.
    fn validate_parallel_projection(
        &self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
    ) -> Result<(), ChannelError>;
    /// Projects and gathers the independently selected function vocabulary.
    fn project_parallel(
        &mut self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError>;
    /// Projects both vocabulary heads from one retained normalized backbone result.
    fn project_channels_parallel(
        &mut self,
        normalized: &B::Tensor,
        backbone: &mut StaticModules<B>,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DualChannelLogits<B::Tensor>, ChannelError> {
        self.validate_parallel_projection(normalized, parallel)?;
        let agent = backbone.project_normalized_parallel(normalized, parallel, context)?;
        let function = self.project_parallel(normalized, parallel, context)?;
        validate_logits(&agent, &function, self.dimensions().vocabulary)?;
        Ok(DualChannelLogits { agent, function })
    }
}
impl<B: DistributedNeuralBackend> ParallelFunctionHeadExecution<B> for FunctionHead<B> {
    fn validate_parallel_projection(
        &self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
    ) -> Result<(), ChannelError> {
        FunctionHead::validate_parallel_projection(self, normalized, parallel)
    }
    fn project_parallel(
        &mut self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        FunctionHead::project_parallel(self, normalized, parallel, context)
    }
}

/// Borrowed collective selection consumed by the ordinary coupled execution driver.
/// It preserves the selected head's parameter provider and communicator.
pub struct ParallelFunctionHead<'a, B, F>
where
    B: DistributedNeuralBackend,
    F: ParallelFunctionHeadExecution<B> + ?Sized,
{
    head: &'a mut F,
    parallel: &'a B::ParallelContext,
}
impl<'a, B, F> ParallelFunctionHead<'a, B, F>
where
    B: DistributedNeuralBackend,
    F: ParallelFunctionHeadExecution<B> + ?Sized,
{
    /// Borrows the selected head and its exact communicator for coupled execution.
    pub fn new(head: &'a mut F, parallel: &'a B::ParallelContext) -> Self {
        Self { head, parallel }
    }
}
impl<B, F> FunctionHeadExecution<B> for ParallelFunctionHead<'_, B, F>
where
    B: DistributedNeuralBackend,
    F: ParallelFunctionHeadExecution<B> + ?Sized,
{
    fn dimensions(&self) -> FunctionHeadDimensions {
        self.head.dimensions()
    }
    fn validate_projection(&self, normalized: &B::Tensor) -> Result<(), ChannelError> {
        self.head
            .validate_parallel_projection(normalized, self.parallel)
    }
    fn project(
        &mut self,
        normalized: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        self.head
            .project_parallel(normalized, self.parallel, context)
    }
}

// The callback retains the additive vocabulary mechanism without requiring ordinary
// replicated backends to implement distributed construction.
struct ParallelFunctionHeadDefinition<B: NeuralBackend> {
    range: VocabularyParallelRange,
    layout: LocalModelLayout,
    build: fn(
        FunctionHeadSpec,
        VocabularyParallelRange,
        &<B::Tensor as Tensor>::Context,
    ) -> Result<FunctionHead<B>, ChannelError>,
}

pub(super) fn declared_parallel_range(
    declaration: &FunctionHeadSpec,
    layout: &LocalModelLayout,
) -> Result<VocabularyParallelRange, ChannelError> {
    let dimensions = declaration.dimensions();
    let description = declared_parameters(declaration)?;
    let weight = layout
        .tensor(declaration.projection.weight.id.as_str())
        .ok_or(ChannelError::Configuration(
            "function-head layout lacks its weight",
        ))?;
    let local = match weight.placement() {
        TensorPlacement::Range {
            axis: 0,
            start,
            end,
        } => *start..*end,
        _ => {
            return Err(ChannelError::Configuration(
                "function-head layout requires exact vocabulary row placement",
            ));
        }
    };
    let range = VocabularyParallelRange {
        global_vocabulary: dimensions.vocabulary as usize,
        local,
    };
    range.validate()?;
    oi_kit_inference_runtime::validate_parameter_layout(
        description.groups().iter().map(|owned| owned.group()),
        layout,
        |_| {
            Ok::<_, ChannelError>(
                oi_kit_inference_runtime::ParameterGroupSelection::BalancedAxis {
                    axis: 0,
                    global_extent: range.global_vocabulary,
                    range: range.local.clone(),
                },
            )
        },
    )?;
    Ok(range)
}

/// Architecture-owned independent readout and physical matrix declaration.
pub struct FunctionHeadKernel<B: NeuralBackend> {
    declaration: FunctionHeadSpec,
    definition: ComponentDefinition,
    parallel: Option<ParallelFunctionHeadDefinition<B>>,
    backend: PhantomData<fn() -> B>,
}
impl<B: NeuralBackend> FunctionHeadKernel<B> {
    /// Validates dimensions and exact physical companions without allocating tensors.
    pub fn new(declaration: FunctionHeadDeclaration) -> Result<Self, ChannelError> {
        let (declaration, definition) = declaration.into_parts();
        Ok(Self {
            declaration,
            definition,
            parallel: None,
            backend: PhantomData,
        })
    }
    /// Combines selected semantic equations with the validated component declaration.
    pub fn into_component(
        self,
    ) -> Result<ComponentAdapter<ComponentDefinition, Self>, ChannelError> {
        Ok(ComponentAdapter::new(self.definition.clone(), self)?)
    }
    /// Whether projection requires collective execution.
    pub fn is_parallel(&self) -> bool {
        self.parallel.is_some()
    }
    /// Validates an ordinary invocation before either head or its provider runs.
    pub fn validate_replicated_projection(&self, hidden: &B::Tensor) -> Result<(), ChannelError> {
        self.dimensions().validate_hidden(hidden)?;
        if self.is_parallel() {
            return Err(ChannelError::Configuration(
                "rank-local function head requires collective projection",
            ));
        }
        Ok(())
    }
    /// Logical selected projection geometry.
    pub fn dimensions(&self) -> FunctionHeadDimensions {
        self.declaration.dimensions()
    }
    /// Exact selected physical weight/companion encoding.
    pub fn format(&self) -> &LinearFormatSpec {
        self.declaration.format()
    }
}
impl<B: DistributedNeuralBackend> FunctionHeadKernel<B> {
    /// Admits exact vocabulary rows and their physical companions without allocation.
    pub fn new_parallel(
        declaration: FunctionHeadDeclaration,
        layout: &LocalModelLayout,
    ) -> Result<Self, ChannelError> {
        let range = declaration.parallel_range(layout)?;
        let (declaration, definition) = declaration.into_parts();
        Ok(Self {
            declaration,
            definition,
            parallel: Some(ParallelFunctionHeadDefinition {
                range,
                layout: layout.clone(),
                build: FunctionHead::<B>::new_parallel,
            }),
            backend: PhantomData,
        })
    }
    /// Checks hidden geometry and exact communicator ownership before parameter acquisition.
    pub fn validate_parallel_projection(
        &self,
        hidden: &B::Tensor,
        parallel: &B::ParallelContext,
    ) -> Result<(), ChannelError> {
        self.dimensions().validate_hidden(hidden)?;
        let selected = self.parallel.as_ref().ok_or(ChannelError::Configuration(
            "collective function projection requires rank-local construction",
        ))?;
        selected
            .range
            .balanced_peer_widths(B::parallel_size(parallel), B::parallel_rank(parallel))?;
        let description = self.definition.parameters();
        oi_kit_inference_runtime::validate_tensor_parallel_layout(
            "voicechat.function_head",
            description,
            &selected.layout,
            B::parallel_size(parallel),
            B::parallel_rank(parallel),
        )?;
        Ok(())
    }
    fn validate_parallel_unit(&self, unit: &FunctionHead<B>) -> Result<(), ChannelError> {
        let selected = self.parallel.as_ref().ok_or(ChannelError::Configuration(
            "collective function projection requires rank-local construction",
        ))?;
        if unit.dimensions() != self.dimensions()
            || unit.format() != self.format()
            || unit.parallel_range() != Some(&selected.range)
        {
            return Err(ChannelError::Configuration(
                "leased function head differs from selected geometry, format or ownership",
            ));
        }
        Ok(())
    }
}

pub(super) fn declared_definition(
    declaration: &FunctionHeadSpec,
) -> Result<ComponentDefinition, ChannelError> {
    let parameters = declared_parameters(declaration)?;
    let paths: Vec<String> = vec!["stt_model.function_head".into()];
    let transport = (0..parameters.graph().groups().len())
        .map(|group| {
            let _ = group;
            ArchitectureGroupTransport {
                placement: ArchitectureGroupPlacement::Pipeline,
                kind: ArchitectureGroupKind::Prediction,
                first_owner_static_roles: vec![],
                last_owner_static_roles: vec![],
                merge_destination: ArchitectureMergeDestination::LastOwner,
                parallel_subgroup: None,
                request_optional: false,
            }
        })
        .collect();
    Ok(ComponentDefinition::new(
        "voicechat.function_head",
        parameters,
        paths
            .into_iter()
            .map(|path| ComponentUnit { path, state: 0..0 })
            .collect(),
        transport,
        FUNCTION,
        vec![],
        StatelessComponentState::state_layout()?,
        ArchitectureStatePartitionPlan::new([ArchitectureStatePartitionRule::output_owner(0..1)]),
    )?)
}

fn function_head_graph() -> Result<ExecutionGraph, ChannelError> {
    Ok(ExecutionGraph::new(
        vec![ExecutionGroupSpec::root(FUNCTION)],
        FUNCTION,
    )?)
}
fn declared_parameters(
    declaration: &FunctionHeadSpec,
) -> Result<ArchitectureParameterDescription, ChannelError> {
    let graph = function_head_graph()?;
    let layout = ExecutionUnitLayout::new(&graph, [1])?;
    let group = oi_kit_inference_runtime::logical_parameter_group(
        FUNCTION,
        ParameterRole::Vocabulary,
        None,
        declaration,
        |_| MemberSharding::Balanced { axis: 0 },
    )?;
    let owned = OwnedParameterGroupSpec::new(
        ParameterGroupOwner::execution_unit(layout.group_id(0).expect("function group").clone(), 0),
        group,
    );
    Ok(ArchitectureParameterDescription::from_owned(
        &graph,
        &layout,
        [owned],
    )?)
}

impl<B: NeuralBackend> ComponentKernel<B> for FunctionHeadKernel<B> {
    type Input<'a> = &'a B::Tensor;
    type Unit = FunctionHead<B>;
    type ForwardContext = ();
    type RetainedContextValues<'a>
        = std::iter::Empty<&'a B::Tensor>
    where
        B::Tensor: 'a;
    type Error = ChannelError;

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, ChannelError> {
        if state.global_layer_offset() != 0
            || *state.layout() != StatelessComponentState::state_layout()?
        {
            return Err(ChannelError::Configuration(
                "function-head stateless layout mismatch",
            ));
        }
        Ok(oi_kit_inference_runtime::ModelStateIdentity::new(
            "nemotron_voicechat",
            "function_head",
            format!(
                "{:?}:{:?}:{:?}",
                self.dimensions(),
                self.format(),
                self.parallel.as_ref().map(|selected| &selected.layout)
            ),
            1,
            0,
            0,
            topology,
        )?)
    }
    fn build_unit(
        &self,
        _address: ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<FunctionHead<B>, ChannelError> {
        if let Some(parallel) = &self.parallel {
            return (parallel.build)(self.declaration.clone(), parallel.range.clone(), context);
        }
        FunctionHead::new(self.declaration.clone(), context)
    }

    fn executes_group(&self, _: usize, _: &Self::ForwardContext) -> bool {
        true
    }

    fn retained_values<'a>(
        &'a self,
        _: &'a (),
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}
impl<B: NeuralBackend> ComponentEquations<B, StatelessComponentState> for FunctionHeadKernel<B> {
    fn begin<'a>(
        &mut self,
        hidden: Self::Input<'a>,
        _: &mut StatelessComponentState,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ()>, ChannelError> {
        self.validate_replicated_projection(hidden)?;
        Ok(LayeredForwardState {
            hidden: hidden.clone(),
            context: (),
        })
    }
    fn begin_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        _: &mut StatelessComponentState,
        _: &mut (),
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        if group != 0 || !dependencies.is_empty() {
            return Err(ChannelError::Configuration(
                "function-head graph dependency mismatch",
            ));
        }
        Ok(initial.clone())
    }
    fn execute(
        &mut self,
        _address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        _: &mut StatelessComponentState,
        _: &mut (),
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        if unit.dimensions() != self.dimensions() || unit.format() != self.format() {
            return Err(ChannelError::Configuration(
                "leased function head differs from selected geometry or format",
            ));
        }
        unit.project(hidden, context)
    }
}

impl<B: DistributedNeuralBackend>
    ParallelComponentKernel<B, oi_kit_inference_runtime::StatelessComponentState>
    for FunctionHeadKernel<B>
{
    fn begin_parallel<'a>(
        &mut self,
        hidden: Self::Input<'a>,
        _: &mut StatelessComponentState,
        parallel: &B::ParallelContext,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ()>, ChannelError> {
        self.validate_parallel_projection(hidden, parallel)?;
        Ok(LayeredForwardState {
            hidden: hidden.clone(),
            context: (),
        })
    }
    fn execute_parallel(
        &mut self,
        _address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        _: &mut StatelessComponentState,
        _: &mut (),
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        self.validate_parallel_unit(unit)?;
        unit.project_parallel(hidden, parallel, context)
    }
}

fn runtime_error<P: std::error::Error + Send + Sync + 'static>(
    error: oi_kit_inference_runtime::LayerwiseRuntimeError<ChannelError, P>,
) -> ChannelError {
    match error {
        oi_kit_inference_runtime::LayerwiseRuntimeError::Architecture(error) => error,
        oi_kit_inference_runtime::LayerwiseRuntimeError::State(error) => error.into(),
        oi_kit_inference_runtime::LayerwiseRuntimeError::Layout(error) => error.into(),
        oi_kit_inference_runtime::LayerwiseRuntimeError::Policy(error) => {
            BackendFailure::from_error(error).into()
        }
        error @ oi_kit_inference_runtime::LayerwiseRuntimeError::Submission(_) => {
            BackendFailure::from_error(error).into()
        }
    }
}

impl<B, P> FunctionHeadExecution<B>
    for LayerwiseRuntime<
        ComponentAdapter<ComponentDefinition, FunctionHeadKernel<B>>,
        B,
        StatelessComponentState,
        P,
    >
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, FunctionHead<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    fn dimensions(&self) -> FunctionHeadDimensions {
        self.architecture().kernel().dimensions()
    }
    fn validate_projection(&self, normalized: &B::Tensor) -> Result<(), ChannelError> {
        self.architecture()
            .kernel()
            .validate_replicated_projection(normalized)
    }
    fn project(
        &mut self,
        normalized: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        let mut state = StatelessComponentState::new()?;
        self.invoke(normalized, &mut state, context)
            .map_err(runtime_error)
    }
}

/// Cohort-guarded function readout through ordinary provider and completion hooks.
/// This capability requires explicit agreement in addition to tensor projection.
pub trait GuardedFunctionHeadExecution<B: DistributedNeuralBackend>:
    ParallelFunctionHeadExecution<B>
{
    /// Coordinates input admission, provider lifecycle and leased ownership before
    /// the independently selected function-vocabulary collective.
    fn project_parallel_guarded<H, F>(
        &mut self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        hook: &mut H,
        agree: F,
    ) -> Result<B::Tensor, ChannelError>
    where
        H: LayeredTraversalHook<B, (), ChannelError> + ?Sized,
        F: FnMut([u64; 8], bool, &<B::Tensor as Tensor>::Context) -> Result<bool, ChannelError>;
}

impl<B, P> GuardedFunctionHeadExecution<B>
    for LayerwiseRuntime<
        ComponentAdapter<ComponentDefinition, FunctionHeadKernel<B>>,
        B,
        StatelessComponentState,
        P,
    >
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, FunctionHead<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    /// Coordinates input admission, provider lifecycle and leased ownership before
    /// the independently selected function-vocabulary collective.
    fn project_parallel_guarded<H, F>(
        &mut self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        hook: &mut H,
        mut agree: F,
    ) -> Result<B::Tensor, ChannelError>
    where
        H: LayeredTraversalHook<B, (), ChannelError> + ?Sized,
        F: FnMut([u64; 8], bool, &<B::Tensor as Tensor>::Context) -> Result<bool, ChannelError>,
    {
        let prepared = (|| {
            self.architecture()
                .kernel()
                .validate_parallel_projection(normalized, parallel)?;
            Ok::<_, ChannelError>(StatelessComponentState::new()?)
        })();
        let agreement = agree_parallel_projection::<B, _>(
            self.dimensions(),
            normalized,
            parallel,
            prepared.is_ok(),
            context,
            &mut agree,
        );
        let mut state = prepared?;
        agreement?;
        self.forward_parallel_with_unit_executor_and_traversal_hook(
            normalized,
            &mut state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, _, _, parallel, context| {
                let valid = architecture.kernel().validate_parallel_unit(unit);
                let accepted = agree(
                    [
                        0x46554e4348554e49,
                        group as u64,
                        index as u64,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ],
                    valid.is_ok(),
                    context,
                );
                valid?;
                if !accepted? {
                    return Err(ChannelError::Configuration(
                        "function-head peer rejected leased unit",
                    ));
                }
                unit.project_parallel_guarded(hidden, parallel, context, &mut agree)
            },
            hook,
        )
        .map(|(output, _)| output)
        .map_err(runtime_error)
    }
}

impl<B, P> ParallelFunctionHeadExecution<B>
    for LayerwiseRuntime<
        ComponentAdapter<ComponentDefinition, FunctionHeadKernel<B>>,
        B,
        StatelessComponentState,
        P,
    >
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, FunctionHead<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    fn validate_parallel_projection(
        &self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
    ) -> Result<(), ChannelError> {
        self.architecture()
            .kernel()
            .validate_parallel_projection(normalized, parallel)
    }
    fn project_parallel(
        &mut self,
        normalized: &B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        let mut state = StatelessComponentState::new()?;
        self.invoke_parallel(normalized, &mut state, parallel, context)
            .map_err(runtime_error)
    }
}

/// Bound function vocabulary readout with an optional tensor cohort.
pub type BoundFunctionHead<B, P, C> = oi_kit_inference_runtime::BoundStatelessComponent<
    ComponentAdapter<ComponentDefinition, FunctionHeadKernel<B>>,
    B,
    P,
    C,
>;

impl<B, P, C> FunctionHeadExecution<B> for BoundFunctionHead<B, P, C>
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, FunctionHead<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
    C: oi_kit_inference_runtime::LayeredTensorCohort<B>,
{
    fn dimensions(&self) -> FunctionHeadDimensions {
        self.architecture().kernel().dimensions()
    }

    fn project(
        &mut self,
        normalized: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, ChannelError> {
        let (runtime, cohort) = self.parts_mut();
        if let Some(cohort) = cohort {
            runtime.project_parallel_guarded(
                normalized,
                cohort.parallel_context(),
                context,
                &mut cohort.traversal_hook(),
                |descriptor, ready, context| {
                    cohort.agree(descriptor, ready, context).map_err(Into::into)
                },
            )
        } else {
            runtime.project(normalized, context)
        }
    }
}
