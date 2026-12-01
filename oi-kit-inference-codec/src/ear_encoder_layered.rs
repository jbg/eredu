//! Finite EAR encoder units over the shared resident and bounded traversal.

use crate::ear_specs::EncoderSpec;
use crate::{
    ear_encoder::{invalid, EncoderConfig, EncoderUnit, EncoderUnitSpec},
    Error,
};
use oi_kit_inference_core::BackendFailure;
use oi_kit_inference_core::SubmissionBackend;
use oi_kit_inference_nn::{DistributedNeuralBackend, NeuralBackend, Tensor, TensorElementType};
use oi_kit_inference_runtime::{
    ArchitectureGroupKind, ArchitectureGroupPlacement, ArchitectureGroupTransport,
    ArchitectureMergeDestination, ArchitectureParameterDescription, ArchitectureStatePartitionPlan,
    ComponentAdapter, ComponentDefinition, ComponentEquations, ComponentKernel, ComponentUnit,
    ExecutionGraph, ExecutionGroupSpec, ExecutionUnitAddress, ExecutionUnitLayout,
    LayeredForwardState, LayeredInvocation, LayerwisePolicy, LayerwiseRuntime, LocalModelLayout,
    OwnedParameterGroupSpec, ParallelComponentKernel, ParameterGroupOwner, StatelessComponentState,
};
use std::marker::PhantomData;

/// Stable execution group for independently leased EAR encoder units.
pub const ENCODER_GROUP: &str = "ear.encoder";
/// Exact local range within one unit's declared partition axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderUnitLocalDimensions {
    /// First global partition coordinate.
    pub start: i32,
    /// Locally materialized partition coordinates.
    pub width: i32,
}
/// Independent output or intermediate partitions in encoder execution order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderLocalDimensions {
    /// Input projection output, block intermediate, and downsample per-group output ranges.
    pub units: Vec<EncoderUnitLocalDimensions>,
}
pub(crate) fn declared_local_dimensions(
    declaration: &EncoderSpec,
    layout: &LocalModelLayout,
) -> Result<EncoderLocalDimensions, Error> {
    let description = declared_parameters(declaration)?;
    let mut units = Vec::new();
    oi_kit_inference_runtime::validate_parameter_layout(
        description.groups().iter().map(|owned| owned.group()),
        layout,
        |group| -> Result<_, Error> {
            let range = oi_kit_inference_runtime::logical_parameter_group_range(group, layout)?;
            units.push(EncoderUnitLocalDimensions {
                start: range.start as i32,
                width: range.len() as i32,
            });
            Ok(oi_kit_inference_runtime::ParameterGroupSelection::Logical(
                Some(range),
            ))
        },
    )?;
    Ok(EncoderLocalDimensions { units })
}
/// Portable finite encoder execution without persistent streaming carry.
pub trait EncoderExecution<B: NeuralBackend> {
    /// Exact selected finite encoder geometry.
    fn config(&self) -> &EncoderConfig;
    /// Converts a complete spectrum to frame-major latent vectors.
    fn forward(
        &mut self,
        spectrum: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>;
}
pub(crate) fn declared_component_definition(
    prefix: &str,
    declaration: &EncoderSpec,
) -> Result<ComponentDefinition, Error> {
    let parameters = declared_parameters(declaration)?;
    let units = (0..parameters.unit_layout().len())
        .map(|index| ComponentUnit {
            path: format!("{prefix}.layers.{index}"),
            state: 0..0,
        })
        .collect();
    Ok(ComponentDefinition::new(
        "ear.encoder",
        parameters,
        units,
        vec![ArchitectureGroupTransport {
            placement: ArchitectureGroupPlacement::Pipeline,
            kind: ArchitectureGroupKind::AudioEncoder,
            first_owner_static_roles: vec![],
            last_owner_static_roles: vec![],
            merge_destination: ArchitectureMergeDestination::LastOwner,
            parallel_subgroup: None,
            request_optional: false,
        }],
        ENCODER_GROUP,
        vec![],
        StatelessComponentState::state_layout()?,
        ArchitectureStatePartitionPlan::new([]),
    )?)
}
/// Invocation geometry and progress retained independently of learned parameter leases.
#[derive(Debug, Clone)]
pub struct EncoderForward {
    pub(crate) batch: i32,
    pub(crate) spectral_frames: i32,
    pub(crate) next_unit: usize,
}
/// Codec-owned canonical unit construction and finite execution geometry.
pub struct EncoderKernel<B: NeuralBackend> {
    definition: ComponentDefinition,
    pub(crate) config: EncoderConfig,
    pub(crate) specs: Vec<EncoderUnitSpec>,
    declaration: EncoderSpec,
    pub(crate) prefix: String,
    pub(crate) partition: Option<crate::ear_encoder_partition::EncoderPartition>,
    parallel: Option<(EncoderLocalDimensions, LocalModelLayout)>,
    backend: PhantomData<fn() -> B>,
}
impl<B: NeuralBackend> EncoderKernel<B> {
    /// Validates the complete encoder before constructing native resources.
    pub fn new(declared: crate::declarations::EncoderDeclaration) -> Result<Self, Error> {
        let (config, prefix, declaration, definition) = declared.into_parts();
        let specs = declaration.units.iter().map(|unit| unit.unit).collect();
        Ok(Self {
            config,
            specs,
            declaration,
            definition,
            prefix,
            partition: None,
            parallel: None,
            backend: PhantomData,
        })
    }
    /// Constructs unloaded rank-local units after exact physical layout validation.
    pub fn new_parallel(
        declared: crate::declarations::EncoderDeclaration,
        layout: &LocalModelLayout,
    ) -> Result<Self, Error> {
        let mut value = Self::new(declared)?;
        let local = declared_local_dimensions(&value.declaration, layout)?;
        value.parallel = Some((local, layout.clone()));
        Ok(value)
    }
    /// Retains the validated encoder operations and their shared execution adapter.
    pub fn into_component(self) -> Result<ComponentAdapter<ComponentDefinition, Self>, Error> {
        Ok(ComponentAdapter::new(self.definition.clone(), self)?)
    }

    /// Whether this encoder requires tensor-parallel invocation.
    pub fn is_parallel(&self) -> bool {
        self.parallel.is_some()
    }
    fn local_unit(&self, index: usize) -> Option<EncoderUnitLocalDimensions> {
        self.parallel.as_ref().map(|(local, _)| local.units[index])
    }
    /// Selected encoder geometry.
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }
}
impl<B: NeuralBackend> EncoderKernel<B> {
    pub(crate) fn begin_input(
        &self,
        spectrum: &B::Tensor,
    ) -> Result<LayeredForwardState<B::Tensor, EncoderForward>, Error> {
        if !matches!(spectrum.shape(),[batch,channels,time]if *batch>0&&*channels==self.config.fft_size+2&&*time>=self.config.frame_reduction()?)
        {
            return Err(invalid(
                "EAR encoder spectrum must contain at least one complete latent frame",
            ));
        }
        if spectrum.element_type() != Some(TensorElementType::F32) {
            return Err(invalid(
                "EAR codec neural execution requires F32 input and parameters",
            ));
        }
        Ok(LayeredForwardState {
            hidden: spectrum.clone(),
            context: EncoderForward {
                batch: spectrum.dim(0),
                spectral_frames: spectrum.dim(2),
                next_unit: 0,
            },
        })
    }
}
impl<B: NeuralBackend> EncoderKernel<B> {
    fn finish_unit(
        &self,
        index: usize,
        output: B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if index + 1 == self.specs.len() {
            Ok(output.swap_axes(1, 2, context)?)
        } else {
            Ok(output)
        }
    }
}
fn encoder_graph() -> Result<ExecutionGraph, Error> {
    Ok(ExecutionGraph::new(
        vec![ExecutionGroupSpec::root(ENCODER_GROUP)],
        ENCODER_GROUP,
    )?)
}
pub(crate) fn declared_parameters(
    declaration: &EncoderSpec,
) -> Result<ArchitectureParameterDescription, Error> {
    let graph = encoder_graph()?;
    let layout = ExecutionUnitLayout::new(&graph, [declaration.units.len()])?;
    let mut owned = Vec::with_capacity(declaration.units.len());
    for unit in &declaration.units {
        owned.push(OwnedParameterGroupSpec::new(
            ParameterGroupOwner::execution_unit(
                layout.group_id(0).expect("declared group").clone(),
                unit.unit.layer(),
            ),
            unit.group()?,
        ));
    }
    Ok(ArchitectureParameterDescription::from_owned(
        &graph, &layout, owned,
    )?)
}

impl<B: NeuralBackend> ComponentKernel<B> for EncoderKernel<B> {
    type Input<'a> = &'a B::Tensor;
    type Unit = EncoderUnit<B::Tensor>;
    type ForwardContext = EncoderForward;
    type RetainedContextValues<'a>
        = std::iter::Empty<&'a B::Tensor>
    where
        B::Tensor: 'a;
    type Error = Error;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Error> {
        if state.global_layer_offset() != 0
            || *state.layout() != StatelessComponentState::state_layout()?
        {
            return Err(invalid("EAR finite encoder stateless layout mismatch"));
        }
        Ok(oi_kit_inference_runtime::ModelStateIdentity::new(
            "ear_codec",
            "finite_encoder",
            format!("{:?}:{}", self.config, self.prefix),
            1,
            0,
            0,
            topology,
        )?)
    }
    fn build_unit(
        &self,
        address: ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<EncoderUnit<B::Tensor>, Error> {
        let index = address.index();
        let mut declaration = self.declaration.units[index].clone();
        if let Some(local) = self.local_unit(index) {
            declaration = declaration.local(local)?;
        }
        EncoderUnit::new(declaration, context)
    }
    fn executes_group(&self, _: usize, _: &EncoderForward) -> bool {
        true
    }
    fn retained_values<'a>(
        &'a self,
        _: &'a EncoderForward,
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}
impl<B: NeuralBackend> ComponentEquations<B, StatelessComponentState> for EncoderKernel<B> {
    fn begin<'a>(
        &mut self,
        spectrum: Self::Input<'a>,
        _: &mut StatelessComponentState,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, EncoderForward>, Error> {
        if self.is_parallel() || self.partition.is_some() {
            return Err(invalid(
                "selected encoder requires its parallel or partition execution path",
            ));
        }
        self.begin_input(spectrum)
    }
    fn execute(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        _: &mut StatelessComponentState,
        forward: &mut EncoderForward,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let index = address.index();
        if index != forward.next_unit {
            return Err(invalid(
                "encoder units must execute in canonical invocation order",
            ));
        }
        if unit.spec() != self.specs[index]
            || unit.prefix() != self.prefix
            || unit.local() != self.local_unit(index)
        {
            return Err(invalid(
                "leased EAR encoder unit differs from selected geometry or namespace",
            ));
        }
        let output = unit.forward(hidden, context)?;
        let output = self.finish_unit(index, output, context)?;
        forward.next_unit = index + 1;
        Ok(output)
    }
    fn finish(
        &mut self,
        hidden: &B::Tensor,
        _: &mut StatelessComponentState,
        forward: &EncoderForward,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if forward.next_unit != self.specs.len() {
            return Err(invalid("encoder invocation did not finish every unit"));
        }
        Ok(hidden.clone())
    }
}
impl<B: DistributedNeuralBackend> EncoderKernel<B> {
    /// Checks the actual communicator against all selected unit placements before acquisition.
    pub fn validate_parallel(&self, parallel: &B::ParallelContext) -> Result<(), Error> {
        let (_, selected) = self
            .parallel
            .as_ref()
            .ok_or_else(|| invalid("parallel encoder requires rank-local construction"))?;
        let topology = oi_kit_inference_core::ParallelRankTopology::new(
            oi_kit_inference_core::ParallelTopology::new(B::parallel_size(parallel), 1, 1, 1)
                .map_err(|_| invalid("invalid encoder tensor degree"))?,
            B::parallel_rank(parallel),
        )
        .map_err(|_| invalid("invalid encoder tensor rank"))?;
        let expected = oi_kit_inference_runtime::derive_partitioned_local_layout(
            &declared_parameters(&self.declaration)?,
            topology,
        )
        .map_err(|_| invalid("encoder tensor placement cannot be derived"))?;
        if selected != &expected {
            return Err(invalid(
                "encoder layout differs from its tensor communicator",
            ));
        }
        Ok(())
    }
    fn gather_unit(
        &self,
        index: usize,
        value: B::Tensor,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let local = self
            .local_unit(index)
            .expect("validated parallel construction");
        let (groups, width) = match self.specs[index] {
            EncoderUnitSpec::Downsample { groups, output, .. } => (groups, output / groups),
            EncoderUnitSpec::Input { output, .. } => (1, output),
            _ => return Err(invalid("encoder residual block does not gather channels")),
        };
        let (batch, time) = (value.dim(0), value.dim(2));
        let mut parts = Vec::with_capacity(3);
        if local.start > 0 {
            parts.push(B::Tensor::full_f32(
                0.0,
                &[batch, groups, local.start, time],
                context,
            )?);
        }
        parts.push(value.reshape(&[batch, groups, local.width, time], context)?);
        let end = local.start + local.width;
        if end < width {
            parts.push(B::Tensor::full_f32(
                0.0,
                &[batch, groups, width - end, time],
                context,
            )?);
        }
        let full = B::Tensor::concatenate(&parts, 2, context)?
            .reshape(&[batch, groups * width, time], context)?;
        Ok(B::sum_parallel(full, parallel, context)?)
    }
}
impl<B: DistributedNeuralBackend>
    ParallelComponentKernel<B, oi_kit_inference_runtime::StatelessComponentState>
    for EncoderKernel<B>
{
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut StatelessComponentState,
        parallel: &B::ParallelContext,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, EncoderForward>, Error> {
        if self.partition.is_some() {
            return Err(invalid("partitioned encoder requires pipeline execution"));
        }
        self.validate_parallel(parallel)?;
        self.begin_input(input)
    }
    fn execute_parallel(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        _: &mut StatelessComponentState,
        forward: &mut EncoderForward,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let index = address.index();
        if index != forward.next_unit {
            return Err(invalid(
                "encoder units must execute in canonical invocation order",
            ));
        }
        if unit.spec() != self.specs[index]
            || unit.prefix() != self.prefix
            || unit.local() != self.local_unit(index)
        {
            return Err(invalid(
                "leased EAR encoder unit differs from selected placement",
            ));
        }
        let output = unit.forward_selected(
            hidden,
            context,
            |value| Ok(B::sum_parallel(value, parallel, context)?),
            |value| self.gather_unit(index, value, parallel, context),
        )?;
        let output = self.finish_unit(index, output, context)?;
        forward.next_unit = index + 1;
        Ok(output)
    }
}
fn runtime_error<P: std::error::Error + Send + Sync + 'static>(
    error: oi_kit_inference_runtime::LayerwiseRuntimeError<Error, P>,
) -> Error {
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

impl<B, P> EncoderExecution<B>
    for LayerwiseRuntime<
        ComponentAdapter<ComponentDefinition, EncoderKernel<B>>,
        B,
        StatelessComponentState,
        P,
    >
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, EncoderUnit<B::Tensor>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    fn config(&self) -> &EncoderConfig {
        self.architecture().kernel().config()
    }
    fn forward(
        &mut self,
        spectrum: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let mut state = StatelessComponentState::new()?;
        self.invoke(spectrum, &mut state, context)
            .map_err(runtime_error)
    }
}

/// Bound finite encoder units and their optional tensor cohort.
pub type BoundEarEncoder<B, P, C> = oi_kit_inference_runtime::BoundStatelessComponent<
    ComponentAdapter<ComponentDefinition, EncoderKernel<B>>,
    B,
    P,
    C,
>;

impl<B, P, C> EncoderExecution<B> for BoundEarEncoder<B, P, C>
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, EncoderUnit<B::Tensor>>,
    P::Error: std::error::Error + Send + Sync + 'static,
    C: oi_kit_inference_runtime::LayeredTensorCohort<B>,
{
    fn config(&self) -> &EncoderConfig {
        self.architecture().kernel().config()
    }

    fn forward(
        &mut self,
        spectrum: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if let Some(cohort) = self.cohort() {
            let [batch, channels, frames] = spectrum.shape().try_into().unwrap_or([-1; 3]);
            if !cohort.agree(
                [
                    0x454152454e434f44,
                    batch as u64,
                    channels as u64,
                    frames as u64,
                    0,
                    0,
                    0,
                    0,
                ],
                true,
                context,
            )? {
                return Err(invalid("EAR encoder cohort input geometry differs"));
            }
        }
        self.invoke(spectrum, context)
            .map(|(output, _)| output)
            .map_err(runtime_error)
    }
}
