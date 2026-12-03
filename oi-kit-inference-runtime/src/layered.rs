//! Statically dispatched layered-architecture lifecycle and resident execution.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use oi_kit_inference_core::SubmissionBackend;

use std::collections::BTreeMap;

use oi_kit_inference_checkpoint::{recipe::DerivedWeightRecipe, store::CheckpointSource};
use oi_kit_inference_nn::{NeuralBackend, Parameterized, Tensor};

use crate::{
    observe_and_intervene, ActivationObserver, ExecutionGraph, ExecutionGroupSchedule,
    ExecutionScheduleError, ExecutionUnitLayout, ExpertPass, NoAuxiliaryBoundary,
    ObservedExpertProvider, ParameterProvider, RoutedObservationPoints, RuntimeState, StateLayout,
};

/// Statically dispatched visitor over one immutable pinned parameter module.
pub trait StaticParameterVisitor<B: NeuralBackend> {
    /// Failure returned by the consumer.
    type Error;

    /// Visits the module bound to one architecture-declared static role.
    fn visit<M>(&mut self, role: &str, module: &M) -> Result<(), Self::Error>
    where
        M: Parameterized<B::Tensor>;
}

/// Statically dispatched visitor over one mutable pinned parameter module.
pub trait StaticParameterVisitorMut<B: NeuralBackend> {
    /// Failure returned by the consumer.
    type Error;

    /// Visits the mutable module bound to one architecture-declared static role.
    fn visit_mut<M>(&mut self, role: &str, module: &mut M) -> Result<(), Self::Error>
    where
        M: Parameterized<B::Tensor>;
}

/// Architecture-owned enumeration and binding of pinned parameter modules.
///
/// Parameter descriptions select the roles owned by a partition. This
/// contract resolves those roles to concrete neutral modules without making a
/// backend know family fields or checkpoint roots.
pub trait ArchitectureParameters<B: NeuralBackend> {
    /// Architecture-owned failure while deriving geometry or topology.
    type DefinitionError;

    /// Returns the authoritative mutable-state geometry for this realization.
    fn state_layout(&self) -> Result<StateLayout, Self::DefinitionError>;

    /// Declares cache-relevant architecture identity for one realized state partition.
    ///
    /// The partition supplies the exact rank-local layout and architecture-global
    /// offset. Concrete backends supply only their lowered parallel topology.
    fn state_identity(
        &self,
        state: &crate::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<crate::ModelStateIdentity, Self::DefinitionError>;

    /// Describes every parameter with its canonical graph owner and placement.
    fn parameter_description(
        &self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<crate::ArchitectureParameterDescription, Self::DefinitionError>;

    /// Returns architecture-owned checkpoint rewrites for pinned parameters.
    fn static_parameter_recipes(
        &self,
        _source: &dyn CheckpointSource,
    ) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
        Ok(BTreeMap::new())
    }

    /// Visits every available pinned parameter module exactly once.
    fn visit_static_parameters<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitor<B>;

    /// Mutably visits every available pinned parameter module exactly once.
    fn visit_static_parameters_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitorMut<B>;
}

/// Backend-native activation and architecture-owned forward context.
pub struct LayeredForwardState<T, C> {
    /// Initial activation supplied to the first execution unit.
    pub hidden: T,
    /// Masks, positions, or other architecture-owned forward values.
    pub context: C,
}

/// Architecture-authored semantic kind for one transport-visible execution group.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ArchitectureGroupKind {
    /// A required recurrent stack over supplied dense input, independent of text decoding.
    Recurrent,
    /// Primary text decoding.
    Decoder,
    /// Embedded prediction after the primary decoder output.
    Prediction,
    /// Visual encoding.
    VisionEncoder,
    /// Audio encoding.
    AudioEncoder,
    /// Streaming audio decoding with independently owned codec state.
    AudioDecoder,
    /// Learned modality projection.
    Projector,
    /// Learned or structural modality merge.
    Merger,
    /// Final multimodal assembly.
    ModalityFinalization,
}

/// Backend-neutral lifecycle for the pipeline ingress phase of a layered graph.
///
/// Architectures declare semantic group kinds and request optionality while
/// concrete backends report only whether optional encoder roots have work. The
/// runtime derives all downstream activity, admits dependency-ready compatible
/// batches, and owns completion transitions. Pipeline backends therefore share
/// the same graph lifecycle instead of reconstructing it around native streams
/// and routes.
#[derive(Debug)]
pub struct LayeredPipelineSchedule<'a> {
    graph: &'a ExecutionGraph,
    schedule: ExecutionGroupSchedule<'a>,
    active: Vec<bool>,
    completed: usize,
}

impl<'a> LayeredPipelineSchedule<'a> {
    /// Creates the pipeline ingress lifecycle from canonical architecture contracts.
    ///
    /// Each contract pairs a group's semantic kind with its declared request
    /// optionality. `request_group_active` is called only for optional encoder
    /// roots. Mandatory encoders, recurrent stacks, decoder ingress, and
    /// finalization always run; structural merge activity is derived from
    /// dependency activity; and prediction is a later phase.
    pub fn try_new<E>(
        graph: &'a ExecutionGraph,
        group_contracts: impl IntoIterator<Item = (ArchitectureGroupKind, bool)>,
        mut request_group_active: impl FnMut(usize) -> Result<bool, E>,
    ) -> Result<Self, E>
    where
        E: From<LayeredPipelineScheduleError>,
    {
        let group_contracts = group_contracts.into_iter().collect::<Vec<_>>();
        if group_contracts.len() != graph.groups().len() {
            return Err(LayeredPipelineScheduleError::GroupContractCount {
                graph: graph.groups().len(),
                declared: group_contracts.len(),
            }
            .into());
        }
        let mut active = vec![false; group_contracts.len()];
        for &group in graph.execution_order() {
            let (kind, request_optional) = group_contracts[group];
            if request_optional
                && (!matches!(
                    kind,
                    ArchitectureGroupKind::VisionEncoder | ArchitectureGroupKind::AudioEncoder
                ) || !graph.groups()[group].dependencies().is_empty())
            {
                return Err(LayeredPipelineScheduleError::InvalidRequestOptionalGroup {
                    group,
                    kind,
                }
                .into());
            }
            active[group] = match kind {
                ArchitectureGroupKind::VisionEncoder | ArchitectureGroupKind::AudioEncoder => {
                    !request_optional || request_group_active(group)?
                }
                ArchitectureGroupKind::Projector | ArchitectureGroupKind::Merger => graph
                    .dependencies(group)
                    .expect("validated execution order contains a known group")
                    .iter()
                    .any(|&dependency| active[dependency]),
                ArchitectureGroupKind::ModalityFinalization
                | ArchitectureGroupKind::Decoder
                | ArchitectureGroupKind::AudioDecoder
                | ArchitectureGroupKind::Recurrent => true,
                ArchitectureGroupKind::Prediction => false,
            };
        }
        Ok(Self {
            graph,
            schedule: ExecutionGroupSchedule::new(graph),
            active,
            completed: 0,
        })
    }

    /// Returns whether a group participates in this pipeline ingress pass.
    pub fn is_active(&self, group: usize) -> Option<bool> {
        self.active.get(group).copied()
    }

    /// Returns all group activity in canonical architecture order.
    pub fn activity(&self) -> &[bool] {
        &self.active
    }

    /// Returns dependency-ready groups in stable architecture order.
    pub fn ready_groups(&self) -> impl Iterator<Item = usize> + '_ {
        self.schedule.startable_groups()
    }

    /// Selects a deterministic maximal compatible subset of ready groups.
    pub fn compatible_batch(&self, mut compatible: impl FnMut(usize, usize) -> bool) -> Vec<usize> {
        let mut selected = Vec::new();
        for candidate in self.ready_groups() {
            if selected
                .iter()
                .copied()
                .all(|group| compatible(group, candidate))
            {
                selected.push(candidate);
            }
        }
        selected
    }

    /// Returns dependency slots in architecture declaration order.
    pub fn dependencies(&self, group: usize) -> Option<&[usize]> {
        self.graph.dependencies(group)
    }

    /// Commits architecture setup for a dependency-ready group.
    ///
    /// The returned producer slots no longer need to retain their outputs for
    /// another consumer after this group has captured its dependencies.
    pub fn started(&mut self, group: usize) -> Result<Vec<usize>, LayeredPipelineScheduleError> {
        self.schedule.started(group).map_err(Into::into)
    }

    /// Commits one successfully submitted group and unlocks its dependents.
    pub fn ordered(&mut self, group: usize) -> Result<(), LayeredPipelineScheduleError> {
        self.schedule.ordered(group)?;
        self.completed += 1;
        Ok(())
    }

    /// Returns whether every architecture group has completed this phase.
    pub fn is_complete(&self) -> bool {
        self.completed == self.active.len()
    }
}

/// Invalid backend-neutral pipeline lifecycle declaration or transition.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum LayeredPipelineScheduleError {
    /// The physical realization did not preserve one contract per canonical group.
    #[error(
        "execution graph contains {graph} groups but the pipeline declared {declared} group contracts"
    )]
    GroupContractCount {
        /// Number of canonical graph groups.
        graph: usize,
        /// Number of supplied lifecycle contracts.
        declared: usize,
    },
    /// Request optionality was attached to a group which cannot consume request media directly.
    #[error("execution group {group} of kind {kind:?} cannot be request-optional")]
    InvalidRequestOptionalGroup {
        /// Canonical architecture group slot.
        group: usize,
        /// Declared semantic group kind.
        kind: ArchitectureGroupKind,
    },
    /// An ordinary execution-group lifecycle invariant failed.
    #[error(transparent)]
    Transition(#[from] ExecutionScheduleError),
}

/// Pipeline ownership policy for one architecture execution group.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ArchitectureGroupPlacement {
    /// Balance the group across every pipeline owner.
    Pipeline,
    /// Balance an ordered chain of groups as one sequence of execution units.
    /// Stages may own only stateless media or projector units.
    PipelineSequence,
    /// Place the complete group on the architecture output owner.
    OutputOwner,
}

/// Architecture-level merge destination resolved by a concrete pipeline topology.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ArchitectureMergeDestination {
    /// Use the group's terminal owner.
    LastOwner,
    /// Return the result to the first pipeline owner for dependency assembly.
    FirstPipelineOwner,
    /// Deliver the result to the architecture output owner.
    OutputOwner,
}

/// Cartesian subgroup semantics required while a group executes.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ArchitectureParallelSubgroup {
    /// Tensor sharding without routed expert exchange.
    TensorSharded,
    /// Decoder tensor and routed-expert parallelism.
    Decoder,
}

/// Backend-neutral transport and placement semantics for one execution group.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ArchitectureGroupTransport {
    /// Physical pipeline ownership policy.
    pub placement: ArchitectureGroupPlacement,
    /// Semantic compute kind.
    pub kind: ArchitectureGroupKind,
    /// Static roles owned by the group's first physical owner.
    pub first_owner_static_roles: Vec<String>,
    /// Static roles owned by the group's terminal physical owner.
    pub last_owner_static_roles: Vec<String>,
    /// Dependency merge destination.
    pub merge_destination: ArchitectureMergeDestination,
    /// Optional active Cartesian subgroup contract.
    pub parallel_subgroup: Option<ArchitectureParallelSubgroup>,
    /// Whether request media may omit this root encoder group entirely.
    pub request_optional: bool,
}

/// Stable layered traversal boundary exposed to generic runtime drivers.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LayeredTraversalPoint {
    /// Output of one execution unit before the next unit starts.
    Unit {
        /// Execution-group index.
        group: usize,
        /// Group-local unit index.
        index: usize,
    },
    /// Output of one completed execution group.
    Group {
        /// Execution-group index.
        group: usize,
    },
}

/// Decision returned immediately before one execution unit is acquired.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LayeredUnitAction {
    /// Execute this unit normally.
    Execute,
    /// Omit this unit and every remaining unit in the current group.
    SkipRemainingGroup,
}

/// Local parallel-traversal boundaries that can fail before a later collective.
/// A coordination hook agrees success before traversal enters the next phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayeredLocalPhase {
    /// Graph, executor, ingress and initial submission preparation.
    Initialization,
    /// Parameter-policy transaction admission.
    PolicyBegin,
    /// Dependency ordering and architecture group ingress.
    GroupIngress {
        /// Architecture execution-group index.
        group: usize,
    },
    /// Observation or unit-selection hook before acquisition.
    BeforeUnit {
        /// Architecture execution-group index.
        group: usize,
        /// Group-local learned-unit index.
        index: usize,
    },
    /// Learned-unit construction and parameter acquisition.
    Acquisition {
        /// Architecture execution-group index.
        group: usize,
        /// Group-local learned-unit index.
        index: usize,
    },
    /// Neural unit execution, before observation and lease completion.
    UnitExecution {
        /// Architecture execution-group index.
        group: usize,
        /// Group-local learned-unit index.
        index: usize,
    },
    /// Observation and parameter-lease completion.
    UnitCompletion {
        /// Architecture execution-group index.
        group: usize,
        /// Group-local learned-unit index.
        index: usize,
    },
    /// Architecture group finalization and output submission.
    GroupCompletion {
        /// Architecture execution-group index.
        group: usize,
    },
    /// Final readout, ordering and policy completion.
    Finish,
}

/// Statically dispatched hook shared by resident and bounded layered traversal.
///
/// The hook can observe unit/group outputs and can omit only a complete group
/// tail. Drivers are responsible for proving that an omission preserves their
/// semantics before returning [`LayeredUnitAction::SkipRemainingGroup`].
pub trait LayeredTraversalHook<B, C, E>
where
    B: NeuralBackend,
{
    /// Agrees a local result before parallel traversal continues. Called on both
    /// success and failure; an acquired lease stays owned until this returns.
    /// Collective-bearing architecture/backend operations must separately fence
    /// their own local setup before entering a collective. Serial traversal does
    /// not invoke this hook. The default performs no communication.
    fn local_phase(
        &mut self,
        _phase: LayeredLocalPhase,
        _success: bool,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        Ok(())
    }

    /// Whether architecture-owned input, internal unit and readout observation is enabled.
    fn observes_activations(&self) -> bool {
        false
    }

    /// Borrows an activation at an architecture-owned boundary.
    fn observe_activation(&mut self, _path: &str, _value: &B::Tensor) -> Result<(), E> {
        Ok(())
    }

    /// Defers additional diagnostic work to the observing owner's reservation.
    fn observe_generated_activation(
        &mut self,
        path: &str,
        _prototype: &B::Tensor,
        _source: &oi_kit_inference_core::capture::GeneratedCaptureSource,
        generate: &mut dyn FnMut() -> Result<B::Tensor, E>,
    ) -> Result<(), E> {
        if self.observes_activations() {
            self.observe_activation(path, &generate()?)
        } else {
            Ok(())
        }
    }

    /// Returns an admitted replacement at an architecture-owned boundary.
    fn intervene_activation(
        &mut self,
        _path: &str,
        _value: &B::Tensor,
    ) -> Result<Option<B::Tensor>, E> {
        Ok(None)
    }

    /// Chooses whether to execute the next global unit within its canonical group.
    /// Remaining units counts traversal positions, including the current invocation.
    fn before_unit(
        &mut self,
        _group: usize,
        _index: usize,
        _remaining_units: usize,
        _value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredUnitAction, E> {
        Ok(LayeredUnitAction::Execute)
    }

    /// Observes and may replace the activation selected for one ready group.
    fn after_group_begin(
        &mut self,
        _group: usize,
        _value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        Ok(())
    }

    /// Observes one executed unit output using its canonical group and global unit index.
    fn after_unit(
        &mut self,
        _group: usize,
        _index: usize,
        _value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        Ok(())
    }

    /// Observes one completed execution-group output.
    fn after_group(
        &mut self,
        _group: usize,
        _value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        Ok(())
    }
}

/// Statically combines two traversal hooks over one production forward pass.
///
/// Both hooks observe every reached boundary in left-to-right order. A unit is
/// skipped when either hook proves that the remaining group tail can be
/// omitted; errors stop delegation before any later callback is invoked.
pub struct CompositeLayeredTraversalHook<L, R> {
    left: L,
    right: R,
}

impl<L, R> CompositeLayeredTraversalHook<L, R> {
    /// Creates one ordered pair of traversal hooks.
    pub const fn new(left: L, right: R) -> Self {
        Self { left, right }
    }

    /// Returns both hooks after traversal.
    pub fn into_parts(self) -> (L, R) {
        (self.left, self.right)
    }
}

impl<B, C, E, L, R> LayeredTraversalHook<B, C, E> for CompositeLayeredTraversalHook<L, R>
where
    B: NeuralBackend,
    L: LayeredTraversalHook<B, C, E>,
    R: LayeredTraversalHook<B, C, E>,
{
    fn local_phase(
        &mut self,
        phase: LayeredLocalPhase,
        success: bool,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        let left = self.left.local_phase(phase, success, context);
        let right = self
            .right
            .local_phase(phase, success && left.is_ok(), context);
        left.and(right)
    }
    fn observes_activations(&self) -> bool {
        self.left.observes_activations() || self.right.observes_activations()
    }
    fn observe_activation(&mut self, path: &str, value: &B::Tensor) -> Result<(), E> {
        self.left.observe_activation(path, value)?;
        self.right.observe_activation(path, value)
    }
    fn observe_generated_activation(
        &mut self,
        path: &str,
        prototype: &B::Tensor,
        source: &oi_kit_inference_core::capture::GeneratedCaptureSource,
        generate: &mut dyn FnMut() -> Result<B::Tensor, E>,
    ) -> Result<(), E> {
        self.left
            .observe_generated_activation(path, prototype, source, generate)?;
        self.right
            .observe_generated_activation(path, prototype, source, generate)
    }
    fn intervene_activation(
        &mut self,
        path: &str,
        value: &B::Tensor,
    ) -> Result<Option<B::Tensor>, E> {
        let left = self.left.intervene_activation(path, value)?;
        let right = self
            .right
            .intervene_activation(path, left.as_ref().unwrap_or(value))?;
        Ok(right.or(left))
    }
    fn before_unit(
        &mut self,
        group: usize,
        index: usize,
        remaining_units: usize,
        value: &mut B::Tensor,
        forward: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredUnitAction, E> {
        let left = self
            .left
            .before_unit(group, index, remaining_units, value, forward, context)?;
        let right =
            self.right
                .before_unit(group, index, remaining_units, value, forward, context)?;
        Ok(
            if left == LayeredUnitAction::SkipRemainingGroup
                || right == LayeredUnitAction::SkipRemainingGroup
            {
                LayeredUnitAction::SkipRemainingGroup
            } else {
                LayeredUnitAction::Execute
            },
        )
    }

    fn after_unit(
        &mut self,
        group: usize,
        index: usize,
        value: &mut B::Tensor,
        forward: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        self.left
            .after_unit(group, index, value, forward, context)?;
        self.right.after_unit(group, index, value, forward, context)
    }

    fn after_group_begin(
        &mut self,
        group: usize,
        value: &mut B::Tensor,
        forward: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        self.left
            .after_group_begin(group, value, forward, context)?;
        self.right.after_group_begin(group, value, forward, context)
    }

    fn after_group(
        &mut self,
        group: usize,
        value: &mut B::Tensor,
        forward: &mut C,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        self.left.after_group(group, value, forward, context)?;
        self.right.after_group(group, value, forward, context)
    }
}

fn agree_layered_local<B, C, E, P, T, H>(
    local: Result<T, LayerwiseRuntimeError<E, P>>,
    hook: &mut H,
    phase: LayeredLocalPhase,
    context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
) -> Result<T, LayerwiseRuntimeError<E, P>>
where
    B: NeuralBackend,
    E: std::fmt::Display,
    P: std::fmt::Display,
    H: LayeredTraversalHook<B, C, E> + ?Sized,
{
    let agreement = hook
        .local_phase(phase, local.is_ok(), context)
        .map_err(LayerwiseRuntimeError::Architecture);
    match local {
        Err(error) => Err(error),
        Ok(value) => agreement.map(|()| value),
    }
}

struct NoopLayeredTraversalHook;

struct TraversalActivationObserver<'a, H: ?Sized, B, C, E> {
    hook: &'a mut H,
    types: std::marker::PhantomData<fn() -> (B, C, E)>,
}
impl<B, C, E, H> ActivationObserver<B::Tensor, E> for TraversalActivationObserver<'_, H, B, C, E>
where
    B: NeuralBackend,
    H: LayeredTraversalHook<B, C, E> + ?Sized,
{
    fn observe(&mut self, path: &str, value: &B::Tensor) -> Result<(), E> {
        self.hook.observe_activation(path, value)
    }
    fn observe_generated(
        &mut self,
        path: &str,
        prototype: &B::Tensor,
        source: &oi_kit_inference_core::capture::GeneratedCaptureSource,
        generate: &mut dyn FnMut() -> Result<B::Tensor, E>,
    ) -> Result<(), E> {
        self.hook
            .observe_generated_activation(path, prototype, source, generate)
    }
    fn intervene(&mut self, path: &str, value: &B::Tensor) -> Result<Option<B::Tensor>, E> {
        self.hook.intervene_activation(path, value)
    }
}

impl<B, C, E> LayeredTraversalHook<B, C, E> for NoopLayeredTraversalHook where B: NeuralBackend {}

struct ActivationObserverTraversalHook<'a, O: ?Sized> {
    observer: std::rc::Rc<std::cell::RefCell<&'a mut O>>,
    units: Vec<BTreeMap<usize, crate::UnitObservationBoundaries>>,
    group_inputs: Vec<Option<String>>,
    group_outputs: Vec<Option<String>>,
}

impl<'a, O: ?Sized> ActivationObserverTraversalHook<'a, O> {
    fn new<A, B, S>(
        architecture: &A,
        observer: &'a mut O,
    ) -> Result<Self, crate::ArchitectureExecutionLayoutError<A::Error>>
    where
        B: NeuralBackend,
        S: RuntimeState<B>,
        A: LayeredArchitecture<B, S>,
    {
        use crate::ArchitectureExecutionLayoutError::Architecture;
        let graph = architecture.execution_graph().map_err(Architecture)?;
        let layout = architecture.execution_unit_layout()?;
        let mut units = Vec::with_capacity(graph.groups().len());
        let mut group_inputs = Vec::with_capacity(graph.groups().len());
        let mut group_outputs = Vec::with_capacity(graph.groups().len());
        for group in 0..graph.groups().len() {
            let mut paths = BTreeMap::new();
            for ordinal in layout.group_range(group).expect("declared execution group") {
                let address = layout.address(ordinal).expect("declared invocation");
                let index = address.index();
                let boundaries = architecture
                    .unit_observation_boundaries(group, index)
                    .map_err(Architecture)?;
                if !boundaries.is_kernel_owned() {
                    paths.insert(index, boundaries);
                }
            }
            units.push(paths);
            group_inputs.push(
                architecture
                    .group_input_observation_path(group)
                    .map_err(Architecture)?,
            );
            group_outputs.push(
                architecture
                    .group_output_observation_path(group)
                    .map_err(Architecture)?,
            );
        }
        Ok(Self {
            observer: std::rc::Rc::new(std::cell::RefCell::new(observer)),
            units,
            group_inputs,
            group_outputs,
        })
    }
}

impl<B, C, E, O> LayeredTraversalHook<B, C, E> for ActivationObserverTraversalHook<'_, O>
where
    B: NeuralBackend,
    O: ActivationObserver<B::Tensor, E> + ?Sized,
{
    fn observes_activations(&self) -> bool {
        true
    }
    fn observe_activation(&mut self, path: &str, value: &B::Tensor) -> Result<(), E> {
        self.observer.borrow_mut().observe(path, value)
    }
    fn observe_generated_activation(
        &mut self,
        path: &str,
        prototype: &B::Tensor,
        source: &oi_kit_inference_core::capture::GeneratedCaptureSource,
        generate: &mut dyn FnMut() -> Result<B::Tensor, E>,
    ) -> Result<(), E> {
        self.observer
            .borrow_mut()
            .observe_generated(path, prototype, source, generate)
    }
    fn intervene_activation(
        &mut self,
        path: &str,
        value: &B::Tensor,
    ) -> Result<Option<B::Tensor>, E> {
        self.observer.borrow_mut().intervene(path, value)
    }
    fn before_unit(
        &mut self,
        group: usize,
        index: usize,
        _remaining_units: usize,
        value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredUnitAction, E> {
        let Some(unit) = self.units[group].get(&index) else {
            return Ok(LayeredUnitAction::Execute);
        };
        let mut observer = self.observer.borrow_mut();
        if let Some(input) = unit.observe_input(&mut **observer, value)? {
            *value = input;
        }
        Ok(LayeredUnitAction::Execute)
    }

    fn after_unit(
        &mut self,
        group: usize,
        index: usize,
        value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        let Some(unit) = self.units[group].get(&index) else {
            return Ok(());
        };
        if let Some(path) = unit.output_path() {
            let mut observer = self.observer.borrow_mut();
            *value = observe_and_intervene(&mut **observer, path, value)?;
        }
        Ok(())
    }

    fn after_group_begin(
        &mut self,
        group: usize,
        value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        if let Some(path) = self.group_inputs.get(group).and_then(Option::as_deref) {
            let mut observer = self.observer.borrow_mut();
            *value = observe_and_intervene(&mut **observer, path, value)?;
        }
        Ok(())
    }

    fn after_group(
        &mut self,
        group: usize,
        value: &mut B::Tensor,
        _forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        if let Some(path) = self.group_outputs.get(group).and_then(Option::as_deref) {
            let mut observer = self.observer.borrow_mut();
            *value = observe_and_intervene(&mut **observer, path, value)?;
        }
        Ok(())
    }
}

struct AfterUnitTraversalHook<F> {
    after_unit: F,
}

struct AfterUnitContextTraversalHook<F> {
    after_unit: F,
}

impl<B, C, E, F> LayeredTraversalHook<B, C, E> for AfterUnitTraversalHook<F>
where
    B: NeuralBackend,
    F: FnMut(usize, usize, &B::Tensor, &mut C) -> Result<(), E>,
{
    fn after_unit(
        &mut self,
        group: usize,
        index: usize,
        value: &mut B::Tensor,
        forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        (self.after_unit)(group, index, value, forward)
    }
}

impl<B, C, E, F> LayeredTraversalHook<B, C, E> for AfterUnitContextTraversalHook<F>
where
    B: NeuralBackend,
    F: FnMut(usize, usize, &mut C) -> Result<(), E>,
{
    fn after_unit(
        &mut self,
        group: usize,
        index: usize,
        _value: &mut B::Tensor,
        forward: &mut C,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), E> {
        (self.after_unit)(group, index, forward)
    }
}

/// Declared group input slots in graph order, keyed by producer. An inactive
/// producer retains its slot without contributing a tensor to this invocation.
pub struct GroupDependencies<'a, T> {
    slots: Vec<(usize, Option<&'a T>)>,
}

impl<'a, T> GroupDependencies<'a, T> {
    /// Captures values against the canonical declaration for a consumer.
    pub fn new(producers: &[usize], mut output: impl FnMut(usize) -> Option<&'a T>) -> Self {
        Self {
            slots: producers
                .iter()
                .map(|&producer| (producer, output(producer)))
                .collect(),
        }
    }

    /// Input for a root group.
    pub const fn empty() -> Self {
        Self { slots: Vec::new() }
    }

    /// Looks up the value produced by a graph group for this invocation.
    pub fn get(&self, producer: usize) -> Option<&'a T> {
        self.slots
            .iter()
            .find(|(group, _)| *group == producer)
            .and_then(|(_, value)| *value)
    }

    /// Producer identities, including inactive slots.
    pub fn producers(&self) -> impl Iterator<Item = usize> + '_ {
        self.slots.iter().map(|(group, _)| *group)
    }

    /// Values of active producers in graph order.
    pub fn values(&self) -> impl Iterator<Item = &'a T> + '_ {
        self.slots.iter().filter_map(|(_, value)| *value)
    }

    /// Returns the only active dependency when exactly one is present.
    pub fn only(&self) -> Option<&'a T> {
        let mut values = self.values();
        let first = values.next()?;
        values.next().is_none().then_some(first)
    }

    /// Number of active dependency values.
    pub fn len(&self) -> usize {
        self.values().count()
    }

    /// Whether there are no active dependency values.
    pub fn is_empty(&self) -> bool {
        self.values().next().is_none()
    }
}

/// Backend-neutral lifecycle implemented once by a layered architecture.
///
/// All hot values remain concrete associated types. Resident and bounded
/// runtime policies call these same methods without erasing tensors, units, or
/// mutable layer state.
pub trait LayeredArchitecture<B, S>:
    ArchitectureParameters<B, DefinitionError = Self::Error>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
{
    /// Internal hooks emitted by the ordinary begin/unit/finish observed methods.
    /// Overriding an execution method does not implicitly declare hook coverage.
    fn observation_hooks(&self) -> crate::inspection::ObservationHookSupport {
        Default::default()
    }

    /// Borrowed prepared model input.
    type Input<'a>
    where
        Self: 'a;
    /// Pinned model modules such as embeddings, final normalization, and head.
    type StaticModules: Parameterized<B::Tensor>;
    /// One ordered execution unit.
    type Unit: Parameterized<B::Tensor> + 'static;
    /// Architecture-owned state retained for one complete forward pass.
    type ForwardContext;
    /// Allocation-free iterator over transient tensors retained by a unit submission.
    type RetainedContextValues<'a>: Iterator<Item = &'a B::Tensor>
    where
        Self: 'a,
        B::Tensor: 'a;
    /// Concrete architecture or backend failure.
    type Error: std::error::Error + Send + Sync + 'static + oi_kit_inference_nn::ClassifiedError;

    /// Meaning of the complete output for this invocation. Context-only outputs
    /// return `None` and never enter the model-score observation seam.
    fn output_score_kind(
        _forward: &Self::ForwardContext,
    ) -> Option<oi_kit_inference_core::refinement::PredictionScoreKind> {
        Some(oi_kit_inference_core::refinement::PredictionScoreKind::CausalConditional)
    }

    /// Declares transport and physical placement semantics for one canonical group slot.
    fn group_transport(&self, group: usize) -> ArchitectureGroupTransport;

    /// Returns the stable identifier of the primary pipeline execution group.
    ///
    /// Pipeline composition resolves this identifier against [`Self::execution_graph`]
    /// instead of guessing the primary group from its semantic kind. Architectures may
    /// therefore declare multiple decoder-shaped groups without making composition
    /// dependent on declaration order.
    fn primary_execution_group(&self) -> &str;

    /// Returns stable identifiers for ordered embedded-prediction groups.
    ///
    /// The order is the architecture's prediction-depth order. Semantic group kinds
    /// remain lifecycle metadata and are not used as group addresses.
    fn prediction_execution_groups(&self) -> Vec<String> {
        Vec::new()
    }

    /// Borrows the exact ordinary-target value consumed by an additive prediction extension.
    fn prediction_target_capture(_context: &Self::ForwardContext) -> Option<&B::Tensor> {
        None
    }

    /// Declares the exact capture placeholder submitted by a non-output pipeline rank.
    fn prediction_target_placeholder_shape(
        &self,
        _forward: &Self::ForwardContext,
    ) -> Result<Option<Vec<i32>>, Self::Error> {
        Ok(None)
    }

    /// Declares how the complete mutable-state layout is divided among realized partitions.
    fn state_partition_plan(&self, layout: &StateLayout) -> crate::ArchitectureStatePartitionPlan;

    /// Declares the dependency graph between ordered execution groups.
    fn execution_graph(&self) -> Result<ExecutionGraph, Self::Error>;

    /// Projects exact canonical invocation addresses before resource selection.
    /// Shared component adapters retain this layout with their validated definition.
    fn execution_unit_layout(
        &self,
    ) -> Result<crate::ExecutionUnitLayout, crate::ArchitectureExecutionLayoutError<Self::Error>>
    {
        use crate::ArchitectureExecutionLayoutError::Architecture;
        let graph = self.execution_graph().map_err(Architecture)?;
        let counts = (0..graph.groups().len())
            .map(|group| self.group_unit_count(group).map_err(Architecture))
            .collect::<Result<Vec<_>, _>>()?;
        crate::ExecutionUnitLayout::new(&graph, counts).map_err(Into::into)
    }

    /// Projects canonical physical resources independently of logical invocations.
    /// Every invocation retains its own equation address and mutable-state mapping.
    /// The resident constructor validates this map against the exact logical layout
    /// before building or adopting one module per physical owner.
    fn execution_unit_storage_map(
        &self,
    ) -> Result<crate::ExecutionUnitAddressMap, crate::ArchitectureExecutionLayoutError<Self::Error>>
    {
        let layout = self.execution_unit_layout()?;
        Ok(crate::ExecutionUnitAddressMap::identity(&layout))
    }

    /// Returns the number of ordered execution units in one graph group.
    fn group_unit_count(&self, group: usize) -> Result<usize, Self::Error>;

    /// Returns the stable architecture-owned path of one group-local execution unit.
    fn unit_path(&self, group: usize, index: usize) -> Result<String, Self::Error>;

    /// Exact logical seams around this operation, independent of its execution path.
    /// Kernel-owned boundaries are emitted inside the observed equation itself.
    fn unit_observation_boundaries(
        &self,
        group: usize,
        index: usize,
    ) -> Result<crate::UnitObservationBoundaries, Self::Error> {
        Ok(crate::UnitObservationBoundaries::around(
            &self.unit_path(group, index)?,
        ))
    }

    /// Architecture-owned name for the activation selected at group ingress.
    fn group_input_observation_path(&self, _group: usize) -> Result<Option<String>, Self::Error> {
        Ok(None)
    }

    /// Architecture-owned name for the activation emitted after group completion.
    fn group_output_observation_path(&self, _group: usize) -> Result<Option<String>, Self::Error> {
        Ok(None)
    }

    /// Borrows pinned modules for parameter discovery and binding.
    fn static_modules(&self) -> &Self::StaticModules;

    /// Mutably borrows pinned modules for parameter binding.
    fn static_modules_mut(&mut self) -> &mut Self::StaticModules;

    /// Binds separately invoked parameter units and returns the remaining
    /// ordinary parameter inputs. Both policies must honor the load-wide budget.
    fn bind_auxiliary_units<M: crate::ParameterUnitMechanisms<B>>(
        &mut self,
        _mechanisms: &M,
        weights: crate::OrdinaryParameterInputs,
        _invocations: &crate::ExecutionUnitAddressMap,
        _units: &[Vec<oi_kit_inference_core::residency::parameter_binding::WeightBinding>],
    ) -> Result<crate::OrdinaryParameterInputs, oi_kit_inference_core::BackendFailure> {
        Ok(weights)
    }

    /// Builds one unloaded execution unit using backend-native operators.
    fn build_unit(
        &self,
        group: usize,
        index: usize,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Unit, Self::Error>;

    /// Builds a canonical physical owner independently of logical invocation lookup.
    /// Identity-storage architectures use the ordinary unit constructor; shared
    /// adapters validate storage identity and dispatch the canonical factory directly.
    fn build_storage_unit(
        &self,
        storage: crate::ExecutionUnitStorageLocation,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Unit, Self::Error> {
        let address = storage.address();
        self.build_unit(address.group(), address.index(), context)
    }

    /// Embeds input and prepares architecture-owned forward values.
    fn begin_forward<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>;

    /// Prepares the same forward with architecture-owned input observations.
    fn begin_forward_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.begin_forward(input, state, context)
    }

    /// Selects or merges the activation consumed by one ready execution group.
    fn begin_execution_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &crate::GroupDependencies<'_, B::Tensor>,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Returns whether one ready group is needed for this forward pass.
    fn should_execute_group(&self, _group: usize, _forward: &Self::ForwardContext) -> bool {
        true
    }

    /// Returns the slots retained by one unit in the supplied runtime state.
    ///
    /// A partition returns rank-local slots. Composite units can retain several
    /// slots or an empty range for a parameter-only unit.
    fn retained_state_ordinals(
        &self,
        _group: usize,
        _index: usize,
        ordinal: usize,
    ) -> std::ops::Range<usize> {
        ordinal..ordinal + 1
    }

    /// Executes one ordered unit against its concrete mutable layer state.
    fn forward_unit(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Executes the same unit with architecture-owned internal observation hooks.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_observed<O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.forward_unit(group, index, unit, hidden, state, forward, context)
    }

    /// Converts a completed group's output into its dependency-facing value.
    fn complete_execution_group(
        &mut self,
        _group: usize,
        hidden: &B::Tensor,
        _state: &mut S,
        _forward: &mut Self::ForwardContext,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        Ok(hidden.clone())
    }

    /// Applies final normalization and output projection.
    fn finish_forward(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Whether `finish_text_forward` projects only the final hidden position.
    fn projects_final_text_position() -> bool {
        false
    }

    /// Finishes an unobserved causal-text pass whose consumer needs only the
    /// final position. Architectures with position-independent readout can
    /// narrow hidden activations before vocabulary projection. The default
    /// preserves the full-output implementation for other architectures.
    fn finish_text_forward(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.finish_forward(hidden, state, forward, context)
    }

    /// Applies the same final readout with architecture-owned internal hooks.
    fn finish_forward_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.finish_forward(hidden, state, forward, context)
    }

    /// Borrows transient forward tensors required by one unit's submission.
    fn retained_context_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        group: usize,
        index: usize,
    ) -> Self::RetainedContextValues<'a>;
}

/// Optional statically dispatched parallel lifecycle for a layered architecture.
///
/// The runtime owns traversal and exact unit completion while the architecture
/// owns parallel embedding, block, and output semantics. Backend-native
/// collective contexts cross this boundary unchanged.
pub trait ParallelLayeredArchitecture<B, S>: LayeredArchitecture<B, S>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
{
    /// Internal hooks emitted by the parallel begin/unit/finish observed methods.
    fn parallel_observation_hooks(&self) -> crate::inspection::ObservationHookSupport {
        Default::default()
    }

    /// Embeds input and prepares forward values for rank-local execution.
    fn begin_forward_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>;

    /// Prepares parallel input with architecture-owned internal observations.
    fn begin_forward_parallel_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.begin_forward_parallel(input, state, parallel, context)
    }

    /// Executes one rank-local unit and its required collectives.
    fn forward_unit_parallel(
        &mut self,
        group_index: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Executes rank-local internal boundaries when supplied by the architecture.
    /// The default preserves ordinary parallel execution.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_parallel_observed<O>(
        &mut self,
        group_index: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.forward_unit_parallel(
            group_index,
            index,
            unit,
            hidden,
            state,
            forward,
            parallel,
            context,
        )
    }

    /// Selects or merges a ready group's activation under a parallel context.
    fn begin_execution_group_parallel(
        &mut self,
        group_index: usize,
        initial: &B::Tensor,
        dependencies: &crate::GroupDependencies<'_, B::Tensor>,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        _parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.begin_execution_group(group_index, initial, dependencies, state, forward, context)
    }

    /// Converts a completed group's output under a parallel context.
    fn complete_execution_group_parallel(
        &mut self,
        group_index: usize,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        _parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.complete_execution_group(group_index, hidden, state, forward, context)
    }

    /// Applies the rank-local output projection and returns complete logits.
    fn finish_forward_parallel(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Finishes parallel readout with architecture-owned internal observations.
    fn finish_forward_parallel_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.finish_forward_parallel(hidden, state, forward, parallel, context)
    }
}

/// Input accepted at a rank-local layered partition boundary.
///
/// A partition either embeds borrowed token ids or consumes an owned hidden
/// tensor prepared by architecture ingress or a preceding pipeline owner.
#[derive(Debug)]
pub enum LayeredPartitionInput<'a, T, A = NoAuxiliaryBoundary> {
    /// Token ids supplied to the architecture input owner.
    Tokens(&'a T),
    /// Architecture-prepared or upstream hidden state.
    Hidden {
        /// Evolving activation received from the preceding owner.
        hidden: T,
        /// Architecture-typed context carried across the partition boundary.
        auxiliary: A,
    },
}

/// Architecture-owned result of completing one layered partition.
///
/// The runtime and concrete transports only distinguish a final output from a
/// transport boundary. Families retain ownership of auxiliary boundary values
/// and of any hidden activation required by an embedded predictor.
pub enum LayeredPartitionOutput<T, A = NoAuxiliaryBoundary> {
    /// Complete architecture output produced by the output owner.
    Final {
        /// Projected architecture output, normally vocabulary logits.
        output: T,
        /// Optional pre-projection value consumed by an embedded predictor.
        retained: Option<T>,
    },
    /// Values transported to the next pipeline owner.
    Boundary {
        /// Evolving activation.
        hidden: T,
        /// Architecture-typed auxiliary context.
        auxiliary: A,
    },
}

/// Architecture-owned preparation for rank-local partition execution.
///
/// The neutral partition driver owns validation, group sequencing, and output
/// ownership. Architectures own the semantic conversion of partition inputs,
/// entry into and completion of their selected execution group, and typed
/// partition output.
pub trait PartitionedLayeredArchitecture<B, S>: ParallelLayeredArchitecture<B, S>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
{
    /// Selects the output publication dtype independently of intermediate activations.
    fn partition_publication_dtype(
        &self,
        activation: oi_kit_inference_core::communication::PipelineActivationDtype,
    ) -> oi_kit_inference_core::communication::PipelineActivationDtype {
        activation
    }

    /// Internal hooks emitted by partition begin/finish and ordinary or parallel
    /// unit calls. This describes the global call path, independent of local ownership.
    fn partition_observation_hooks(
        &self,
        _tensor_parallel: bool,
    ) -> crate::inspection::ObservationHookSupport {
        Default::default()
    }

    /// Architecture-owned schema for primary and auxiliary partition transport.
    type Boundary: crate::ArchitectureBoundary;

    /// Derives the complete transport schema from the normalized architecture.
    fn boundary_schema(&self) -> Result<Self::Boundary, Self::Error>;

    /// Prepares a replicated partition from tokens or upstream hidden state.
    fn begin_partition<'a>(
        &mut self,
        input: LayeredPartitionInput<
            'a,
            B::Tensor,
            <Self::Boundary as crate::ArchitectureBoundary>::Boundary<B::Tensor>,
        >,
        mask: Option<&B::Tensor>,
        state: &mut S,
        expected: &crate::StateLayout,
        first_state_ordinal: usize,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>;

    /// Prepares the tensor-parallel form of the same partition.
    #[allow(clippy::too_many_arguments)]
    fn begin_partition_parallel<'a>(
        &mut self,
        input: LayeredPartitionInput<
            'a,
            B::Tensor,
            <Self::Boundary as crate::ArchitectureBoundary>::Boundary<B::Tensor>,
        >,
        mask: Option<&B::Tensor>,
        state: &mut S,
        expected: &crate::StateLayout,
        first_state_ordinal: usize,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>;

    /// Prepares the same partition with architecture-owned internal observations.
    #[allow(clippy::too_many_arguments)]
    fn begin_partition_observed<'a, O>(
        &mut self,
        input: LayeredPartitionInput<
            'a,
            B::Tensor,
            <Self::Boundary as crate::ArchitectureBoundary>::Boundary<B::Tensor>,
        >,
        mask: Option<&B::Tensor>,
        state: &mut S,
        expected: &crate::StateLayout,
        first_state_ordinal: usize,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Self::Error>
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        match parallel {
            Some(parallel) => self.begin_partition_parallel(
                input,
                mask,
                state,
                expected,
                first_state_ordinal,
                parallel,
                context,
            ),
            None => {
                self.begin_partition(input, mask, state, expected, first_state_ordinal, context)
            }
        }
    }

    /// Enters the selected execution group after the partition input has been
    /// prepared. The default is the ordinary layered group entry with no graph
    /// dependencies; graph architectures may override this when their
    /// partition input is already assembled.
    #[allow(clippy::too_many_arguments)]
    fn enter_partition_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        match parallel {
            Some(parallel) => self.begin_execution_group_parallel(
                group,
                initial,
                &GroupDependencies::empty(),
                state,
                forward,
                parallel,
                context,
            ),
            None => self.begin_execution_group(
                group,
                initial,
                &GroupDependencies::empty(),
                state,
                forward,
                context,
            ),
        }
    }

    /// Completes the selected execution group before the architecture emits
    /// its final value or typed pipeline boundary.
    #[allow(clippy::too_many_arguments)]
    fn leave_partition_group(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        match parallel {
            Some(parallel) => self.complete_execution_group_parallel(
                group, hidden, state, forward, parallel, context,
            ),
            None => self.complete_execution_group(group, hidden, state, forward, context),
        }
    }

    /// Emits an architecture partition after its execution group has closed.
    #[allow(clippy::too_many_arguments)]
    fn finish_partition(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<
        LayeredPartitionOutput<
            B::Tensor,
            <Self::Boundary as crate::ArchitectureBoundary>::Boundary<B::Tensor>,
        >,
        Self::Error,
    >;

    /// Emits the selected boundary or observed final readout under the same ownership.
    #[allow(clippy::too_many_arguments)]
    fn finish_partition_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        _observer: &mut O,
    ) -> Result<
        LayeredPartitionOutput<
            B::Tensor,
            <Self::Boundary as crate::ArchitectureBoundary>::Boundary<B::Tensor>,
        >,
        Self::Error,
    >
    where
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        self.finish_partition(hidden, state, forward, owns_output, parallel, context)
    }
}

/// Provider-aware unit execution for architectures with routed feed-forward work.
///
/// Partition drivers retain ownership of expert residency while the neutral
/// architecture retains attention, residual, routing, and unit semantics.
pub trait RoutedLayeredArchitecture<B, S>: LayeredArchitecture<B, S>
where
    B: oi_kit_inference_nn::GroupedNeuralBackend,
    S: RuntimeState<B>,
{
    /// Classifies routed storage access from architecture-visible unit input.
    ///
    /// Architectures with a nonstandard pass contract may override this
    /// method; concrete backends must not derive the semantic pass.
    fn expert_pass_for_unit(
        &self,
        _group: usize,
        _index: usize,
        hidden: &B::Tensor,
        _forward: &Self::ForwardContext,
    ) -> ExpertPass {
        let sequence = hidden
            .shape()
            .get(hidden.shape().len().saturating_sub(2))
            .copied()
            .unwrap_or(1);
        if sequence > 1 {
            ExpertPass::Prefill
        } else {
            ExpertPass::Decode
        }
    }

    /// Returns the architecture-owned routing observation point for one unit.
    ///
    /// Architectures without observable routed work in the selected unit return
    /// `None`. Concrete backends must not reconstruct semantic paths or expert
    /// cardinality.
    fn routed_observation_points(
        &self,
        _group: usize,
        _index: usize,
    ) -> Result<Option<RoutedObservationPoints>, Self::Error> {
        Ok(None)
    }

    /// Whether the ordinary provider-aware unit call emits internal component hooks.
    fn routed_unit_observations(&self) -> bool {
        false
    }

    /// Whether the selected provider-aware call emits sparse routed-unit hooks.
    /// This does not imply coverage of other internal component boundaries.
    fn routed_sparse_observations(&self) -> bool {
        false
    }

    /// Executes one unit through a runtime-supplied routed-expert provider.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_with_provider<P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display;

    /// Executes one unit with architecture-owned pass classification.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_with_inferred_provider<P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        provider: &mut P,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let pass = self.expert_pass_for_unit(group, index, hidden, forward);
        self.forward_unit_with_provider(
            group, index, unit, hidden, state, forward, pass, provider, context,
        )
    }

    /// Executes one provider-backed unit while exposing its architecture-owned
    /// routed/shared/combined observation stages.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_observed_with_provider<P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
        Self::Error: std::fmt::Display,
    {
        match self.routed_observation_points(group, index)? {
            Some(point) => {
                let mut observed = ObservedExpertProvider::new(provider, observer, point);
                self.forward_unit_with_provider(
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    pass,
                    &mut observed,
                    context,
                )
            }
            None => self.forward_unit_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, context,
            ),
        }
    }

    /// Executes one observed provider-backed unit with architecture-owned pass
    /// classification.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_observed_with_inferred_provider<P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        provider: &mut P,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
        Self::Error: std::fmt::Display,
    {
        let pass = self.expert_pass_for_unit(group, index, hidden, forward);
        self.forward_unit_observed_with_provider(
            group, index, unit, hidden, state, forward, pass, provider, context, observer,
        )
    }
}

/// Tensor-parallel provider-aware unit execution.
pub trait ParallelRoutedLayeredArchitecture<B, S>:
    RoutedLayeredArchitecture<B, S> + ParallelLayeredArchitecture<B, S>
where
    B: oi_kit_inference_nn::GroupedNeuralBackend,
    S: RuntimeState<B>,
{
    /// Whether the tensor-parallel provider-aware unit call emits internal component hooks.
    fn parallel_routed_unit_observations(&self) -> bool {
        false
    }

    /// Sparse routed-unit coverage of the tensor-parallel provider-aware call.
    fn parallel_routed_sparse_observations(&self) -> bool {
        false
    }

    /// Executes one tensor-parallel unit through a runtime-supplied provider.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_parallel_with_provider<P>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: crate::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display;

    /// Preserves provider routing observations while allowing genuine component hooks.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_parallel_observed_with_provider<P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: crate::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
        Self::Error: std::fmt::Display,
    {
        match self.routed_observation_points(group, index)? {
            Some(point) => {
                let mut observed = ObservedExpertProvider::new(provider, observer, point);
                self.forward_unit_parallel_with_provider(
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    pass,
                    &mut observed,
                    parallel,
                    context,
                )
            }
            None => self.forward_unit_parallel_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, parallel, context,
            ),
        }
    }

    /// Selects ordinary/observed provider execution without changing the provider or parallel context.
    #[allow(clippy::too_many_arguments)]
    fn forward_unit_with_provider_observation<P, O>(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: Option<&mut O>,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: crate::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Self::Error> + ?Sized,
        Self::Error: std::fmt::Display,
    {
        match (parallel, observer) {
            (Some(parallel), Some(observer)) => self.forward_unit_parallel_observed_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, parallel, context,
                observer,
            ),
            (Some(parallel), None) => self.forward_unit_parallel_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, parallel, context,
            ),
            (None, Some(observer)) => self.forward_unit_observed_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, context, observer,
            ),
            (None, None) => self.forward_unit_with_provider(
                group, index, unit, hidden, state, forward, pass, provider, context,
            ),
        }
    }
}

/// Invalid adoption of already constructed units into a resident runtime.
#[derive(Debug, thiserror::Error)]
pub enum ResidentUnitsError<E> {
    /// Architecture graph or unit declarations failed before adoption.
    #[error("resident architecture declaration failed: {0}")]
    Architecture(#[source] E),
    /// Canonical invocation addresses cannot form a valid layout.
    #[error("resident execution layout failed: {0}")]
    Layout(#[source] crate::ExecutionUnitLayoutError),
    /// Physical references disagree with canonical invocation identities.
    #[error("resident invocation map failed: {0}")]
    InvocationMap(#[source] crate::ExecutionUnitAddressMapError),
    /// Supplied groups differ from the declared execution graph.
    #[error("resident unit group count {actual} differs from declared {expected}")]
    GroupCount {
        /// Declared group count.
        expected: usize,
        /// Supplied group count.
        actual: usize,
    },
    /// One supplied group has the wrong number of units.
    #[error("resident group {group} has {actual} units, expected {expected}")]
    UnitCount {
        /// Architecture group index.
        group: usize,
        /// Declared unit count.
        expected: usize,
        /// Supplied unit count.
        actual: usize,
    },
}

impl<E> From<crate::ArchitectureExecutionLayoutError<E>> for ResidentUnitsError<E> {
    fn from(error: crate::ArchitectureExecutionLayoutError<E>) -> Self {
        match error {
            crate::ArchitectureExecutionLayoutError::Architecture(error) => {
                Self::Architecture(error)
            }
            crate::ArchitectureExecutionLayoutError::Layout(error) => Self::Layout(error),
        }
    }
}

impl<E> ResidentUnitsError<E>
where
    E: std::error::Error + Send + Sync + 'static + From<oi_kit_inference_nn::Error>,
{
    /// Preserves architecture errors and translates adoption/layout failures through
    /// the neutral neural error contract, retaining the complete typed source.
    pub fn into_architecture(self) -> E {
        match self {
            Self::Architecture(error) => error,
            error => oi_kit_inference_nn::Error::other_source(error).into(),
        }
    }
}

/// Fully resident runtime using the same lifecycle as bounded execution.
pub struct ResidentRuntime<A, B, S>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
{
    architecture: A,
    graph: ExecutionGraph,
    layout: ExecutionUnitLayout,
    invocations: crate::ExecutionUnitAddressMap,
    units: Vec<Vec<A::Unit>>,
    backend: std::marker::PhantomData<fn() -> (B, S)>,
}

impl<A, B, S> ResidentRuntime<A, B, S>
where
    B: NeuralBackend,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
{
    fn storage_map(
        architecture: &A,
        layout: &ExecutionUnitLayout,
    ) -> Result<crate::ExecutionUnitAddressMap, ResidentUnitsError<A::Error>> {
        let invocations = architecture.execution_unit_storage_map()?;
        invocations
            .validate_layout(layout)
            .map_err(ResidentUnitsError::InvocationMap)?;
        Ok(invocations)
    }

    /// Adopts exact ordered, already constructed units without allocating replacements.
    /// Physical owners and bindings remain architecture/caller-owned; the invocation
    /// map is validated before the runtime can execute any supplied module.
    pub fn from_units(
        architecture: A,
        units: Vec<Vec<A::Unit>>,
    ) -> Result<Self, ResidentUnitsError<A::Error>> {
        let graph = architecture
            .execution_graph()
            .map_err(ResidentUnitsError::Architecture)?;
        if units.len() != graph.groups().len() {
            return Err(ResidentUnitsError::GroupCount {
                expected: graph.groups().len(),
                actual: units.len(),
            });
        }
        let layout = architecture.execution_unit_layout()?;
        let invocations = Self::storage_map(&architecture, &layout)?;
        for (group, supplied) in units.iter().enumerate() {
            let expected = invocations
                .storage_layout()
                .group_range(group)
                .expect("declared execution group")
                .len();
            if supplied.len() != expected {
                return Err(ResidentUnitsError::UnitCount {
                    group,
                    expected,
                    actual: supplied.len(),
                });
            }
        }
        Ok(Self {
            architecture,
            graph,
            layout,
            invocations,
            units,
            backend: std::marker::PhantomData,
        })
    }

    /// Builds each canonical physical owner once and keeps it resident.
    pub fn new(
        architecture: A,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self, ResidentUnitsError<A::Error>> {
        let graph = architecture
            .execution_graph()
            .map_err(ResidentUnitsError::Architecture)?;
        let layout = architecture.execution_unit_layout()?;
        let invocations = Self::storage_map(&architecture, &layout)?;
        let mut units = Vec::with_capacity(graph.groups().len());
        for group in 0..graph.groups().len() {
            units.push(
                invocations
                    .storage_layout()
                    .group_range(group)
                    .expect("declared execution group")
                    .map(|ordinal| {
                        let storage = invocations
                            .storage_location(ordinal)
                            .expect("declared physical owner");
                        architecture.build_storage_unit(storage, context)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(ResidentUnitsError::Architecture)?,
            );
        }
        Ok(Self {
            architecture,
            graph,
            layout,
            invocations,
            units,
            backend: std::marker::PhantomData,
        })
    }

    /// Runs one complete prefill or decode pass without dynamic dispatch.
    pub fn forward<'a>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, A::Error> {
        self.forward_with_context(input, state, context)
            .map(|(output, _)| output)
    }

    /// Runs one complete pass and returns its architecture-owned context.
    ///
    /// This is the resident counterpart of the bounded runtime's context
    /// result and lets callers retain target captures without storing
    /// request-local tensors on the model object.
    pub fn forward_with_context<'a>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(B::Tensor, A::ForwardContext), A::Error> {
        self.forward_with_traversal_hook(input, state, context, &mut NoopLayeredTraversalHook)
    }

    /// Runs one resident pass through a statically dispatched traversal hook.
    pub fn forward_with_traversal_hook<'a, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: &mut H,
    ) -> Result<(B::Tensor, A::ForwardContext), A::Error>
    where
        H: LayeredTraversalHook<B, A::ForwardContext, A::Error> + ?Sized,
    {
        self.forward_with_traversal_hook_for_state::<S, H>(input, state, context, hook)
    }

    /// Invokes the same resident units with a caller-borrowed compatible state owner.
    /// Parameters and their ownership remain in this runtime even on failure.
    /// Both architecture implementations must declare the same parameter graph
    /// and unit order; only the mutable state realization differs.
    pub fn forward_with_state<'a, S2>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, <A as LayeredArchitecture<B, S>>::Error>
    where
        S2: RuntimeState<B>,
        A: LayeredArchitecture<
            B,
            S2,
            Unit = <A as LayeredArchitecture<B, S>>::Unit,
            Error = <A as LayeredArchitecture<B, S>>::Error,
        >,
    {
        self.forward_with_traversal_hook_for_state(
            input,
            state,
            context,
            &mut NoopLayeredTraversalHook,
        )
        .map(|(output, _)| output)
    }

    fn forward_with_traversal_hook_for_state<'a, S2, H>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: &mut H,
    ) -> Result<
        (B::Tensor, <A as LayeredArchitecture<B, S2>>::ForwardContext),
        <A as LayeredArchitecture<B, S2>>::Error,
    >
    where
        S2: RuntimeState<B>,
        A: LayeredArchitecture<
            B,
            S2,
            Unit = <A as LayeredArchitecture<B, S>>::Unit,
            Error = <A as LayeredArchitecture<B, S>>::Error,
        >,
        H: LayeredTraversalHook<
                B,
                <A as LayeredArchitecture<B, S2>>::ForwardContext,
                <A as LayeredArchitecture<B, S2>>::Error,
            > + ?Sized,
    {
        let forward = if hook.observes_activations() {
            <A as LayeredArchitecture<B, S2>>::begin_forward_observed(
                &mut self.architecture,
                input,
                state,
                context,
                &mut TraversalActivationObserver {
                    hook,
                    types: std::marker::PhantomData,
                },
            )
        } else {
            <A as LayeredArchitecture<B, S2>>::begin_forward(
                &mut self.architecture,
                input,
                state,
                context,
            )
        }?;
        let initial = forward.hidden;
        let mut forward_context = forward.context;
        let mut schedule = ExecutionGroupSchedule::new(&self.graph);
        let mut outputs: Vec<Option<B::Tensor>> = vec![None; self.graph.groups().len()];
        for &group in self.graph.execution_order() {
            let dependency_refs = GroupDependencies::new(
                schedule
                    .dependencies(group)
                    .expect("validated execution group"),
                |producer| outputs[producer].as_ref(),
            );
            let mut hidden = <A as LayeredArchitecture<B, S2>>::begin_execution_group(
                &mut self.architecture,
                group,
                &initial,
                &dependency_refs,
                state,
                &mut forward_context,
                context,
            )?;
            hook.after_group_begin(group, &mut hidden, &mut forward_context, context)?;
            for dependency in schedule
                .started(group)
                .expect("topological execution starts only ready groups")
            {
                outputs[dependency] = None;
            }
            let executes = <A as LayeredArchitecture<B, S2>>::should_execute_group(
                &self.architecture,
                group,
                &forward_context,
            );
            if executes {
                let range = self
                    .layout
                    .group_range(group)
                    .expect("declared execution group");
                let unit_count = range.len();
                let storage_start = self
                    .invocations
                    .storage_layout()
                    .group_range(group)
                    .expect("declared storage group")
                    .start;
                for (position, ordinal) in range.enumerate() {
                    let address = self.layout.address(ordinal).expect("declared invocation");
                    let index = address.index();
                    let storage = self
                        .invocations
                        .local_location(ordinal)
                        .expect("validated invocation storage");
                    let unit = &mut self.units[group][storage.ordinal() - storage_start];
                    if hook.before_unit(
                        group,
                        index,
                        unit_count - position,
                        &mut hidden,
                        &mut forward_context,
                        context,
                    )? == LayeredUnitAction::SkipRemainingGroup
                    {
                        break;
                    }
                    hidden = if hook.observes_activations() {
                        <A as LayeredArchitecture<B, S2>>::forward_unit_observed(
                            &mut self.architecture,
                            group,
                            index,
                            unit,
                            &hidden,
                            state,
                            &mut forward_context,
                            context,
                            &mut TraversalActivationObserver {
                                hook,
                                types: std::marker::PhantomData,
                            },
                        )
                    } else {
                        <A as LayeredArchitecture<B, S2>>::forward_unit(
                            &mut self.architecture,
                            group,
                            index,
                            unit,
                            &hidden,
                            state,
                            &mut forward_context,
                            context,
                        )
                    }?;
                    hook.after_unit(group, index, &mut hidden, &mut forward_context, context)?;
                }
            }
            hidden = <A as LayeredArchitecture<B, S2>>::complete_execution_group(
                &mut self.architecture,
                group,
                &hidden,
                state,
                &mut forward_context,
                context,
            )?;
            hook.after_group(group, &mut hidden, &mut forward_context, context)?;
            outputs[group] = (executes
                || !<A as LayeredArchitecture<B, S2>>::group_transport(&self.architecture, group)
                    .request_optional
                || group == self.graph.output())
            .then_some(hidden);
            schedule
                .ordered(group)
                .expect("started group can be ordered exactly once");
        }
        let hidden = outputs[self.graph.output()]
            .take()
            .expect("validated graph output completed");
        let output = if hook.observes_activations() {
            <A as LayeredArchitecture<B, S2>>::finish_forward_observed(
                &mut self.architecture,
                &hidden,
                state,
                &forward_context,
                context,
                &mut TraversalActivationObserver {
                    hook,
                    types: std::marker::PhantomData,
                },
            )
        } else {
            <A as LayeredArchitecture<B, S2>>::finish_forward(
                &mut self.architecture,
                &hidden,
                state,
                &forward_context,
                context,
            )
        }?;
        Ok((output, forward_context))
    }

    /// Borrows the architecture and its pinned parameter topology.
    pub const fn architecture(&self) -> &A {
        &self.architecture
    }

    /// Mutably borrows the architecture.
    pub fn architecture_mut(&mut self) -> &mut A {
        &mut self.architecture
    }

    /// Borrows physical owners in canonical storage order for loading or inspection.
    pub fn units(&self) -> &[Vec<A::Unit>] {
        &self.units
    }

    /// Mutably borrows physical owners once for parameter binding.
    pub fn units_mut(&mut self) -> &mut [Vec<A::Unit>] {
        &mut self.units
    }

    /// Retained logical-to-physical ownership used by this runtime.
    pub fn invocations(&self) -> &crate::ExecutionUnitAddressMap {
        &self.invocations
    }

    /// Decomposes the physical pool without cloning backend-native values.
    pub fn into_parts(self) -> (A, Vec<A::Unit>) {
        (
            self.architecture,
            self.units.into_iter().flatten().collect(),
        )
    }
}

/// Reporting and retention operations on one installed parameter policy.
pub trait ParameterPolicyTelemetry:
    crate::UnitPolicyResidency + crate::LocalParameterRetention
{
}

impl<T: crate::UnitPolicyResidency + crate::LocalParameterRetention> ParameterPolicyTelemetry
    for T
{
}

/// Policy controlling acquisition and exact release of one execution unit.
pub trait LayerwisePolicy<B, U>
where
    B: NeuralBackend,
{
    /// Concrete lease owning one populated unit and all residency guards.
    type Lease: std::ops::DerefMut<Target = U>;
    /// Concrete acquisition or completion failure with its neural classification.
    type Error: Into<oi_kit_inference_nn::Error> + oi_kit_inference_nn::ClassifiedError;

    /// Allows dependent groups in a serial graph to remain lazy on the caller's
    /// executor. All unit parameters remain owned through the surrounding
    /// forward completion; returning a unit lease does not evict its storage.
    /// The policy preserves ordinary completion and abort retention guarantees.
    fn permits_deferred_serial_groups(&self) -> bool {
        false
    }

    /// Whether every bound unit is idle and can be visited without materialization.
    fn resident_parameters_available(&self) -> bool {
        false
    }

    /// Visits all permanently bound units, with no native work or reloading.
    /// Returns false before invoking the visitor when this mechanism is unavailable.
    fn visit_resident_units(&mut self, _visitor: &mut impl FnMut(&mut U)) -> bool {
        false
    }

    /// Borrows one unit for bounded parameter work independently of forward order.
    /// A true result means the operation ran and completion was established. On
    /// failure, native implementations retain the loan until terminal evidence.
    fn inspect_unit<E, F, V>(
        &mut self,
        _ordinal: usize,
        _address: crate::ExecutionUnitAddress,
        _build: F,
        _operation: V,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<bool, LayerwiseAcquireError<E, Self::Error>>
    where
        F: FnOnce(&<B::Tensor as oi_kit_inference_nn::Tensor>::Context) -> Result<U, E>,
        V: FnOnce(&mut U) -> Result<(), Self::Error>,
    {
        Ok(false)
    }

    /// Publishes completed immutable replacements for resident and future loaded units.
    /// `active` retains overrides on future reloads; false restores prepared sources.
    /// False means no publication occurred. Implementations must validate before
    /// replacing any handles, and must not perform fallible work after publication.
    fn publish_parameter_replacements(
        &mut self,
        _values: &std::collections::BTreeMap<String, B::Tensor>,
        _active: bool,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    /// Borrows telemetry from the installed parameter owner, if exposed.
    fn parameter_telemetry(&self) -> Option<&dyn ParameterPolicyTelemetry> {
        None
    }

    /// Starts one forward after architecture input preparation.
    fn begin(
        &mut self,
        initial: &B::Tensor,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error>;

    /// Aborts an incomplete forward and releases all policy-owned state.
    ///
    /// `active` contains the unit lease when execution stopped after
    /// acquisition but before exact completion. Implementations with no
    /// forward-scoped state may rely on the default, which simply drops it.
    fn abort(
        &mut self,
        active: Option<(usize, crate::ExecutionUnitAddress, Self::Lease)>,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) {
        drop(active);
    }

    /// Acquires one populated unit for exclusive execution.
    ///
    /// The ordinal and address identify an invocation in the driver layout.
    /// A selected policy resolves that pair through its retained invocation/storage
    /// map before admitting or acquiring physical storage.
    fn acquire<E, F>(
        &mut self,
        ordinal: usize,
        address: crate::ExecutionUnitAddress,
        build: F,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Lease, LayerwiseAcquireError<E, Self::Error>>
    where
        F: FnOnce(&<B::Tensor as oi_kit_inference_nn::Tensor>::Context) -> Result<U, E>;

    /// Retains the unit and dependent native values through exact completion.
    fn complete<'a, StateValues, ContextValues>(
        &mut self,
        ordinal: usize,
        address: crate::ExecutionUnitAddress,
        lease: Self::Lease,
        output: &'a B::Tensor,
        state_values: StateValues,
        context_values: ContextValues,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error>
    where
        B::Tensor: 'a,
        StateValues: Iterator<Item = &'a B::Tensor>,
        ContextValues: Iterator<Item = &'a B::Tensor>;

    /// Completes the final output and releases any remaining unit guards.
    fn finish(
        &mut self,
        output: &B::Tensor,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error>;
}

/// Failure-safe ownership of one policy forward and its current unit lease.
pub struct LayerwisePolicyForward<'a, B, U, P>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, U>,
{
    policy: &'a mut P,
    context: &'a <B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    active: Option<(usize, crate::ExecutionUnitAddress, P::Lease)>,
    finished: bool,
    unit: std::marker::PhantomData<fn() -> U>,
}

impl<'a, B, U, P> LayerwisePolicyForward<'a, B, U, P>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, U>,
{
    /// Begins one failure-safe policy transaction.
    pub fn begin(
        policy: &'a mut P,
        initial: &B::Tensor,
        context: &'a <B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self, P::Error> {
        if let Err(error) = policy.begin(initial, context) {
            policy.abort(None, context);
            return Err(error);
        }
        Ok(Self {
            policy,
            context,
            active: None,
            finished: false,
            unit: std::marker::PhantomData,
        })
    }

    /// Acquires one unit and retains its lease until completion or abort.
    pub fn acquire<E, F>(
        &mut self,
        ordinal: usize,
        address: crate::ExecutionUnitAddress,
        build: F,
    ) -> Result<&mut P::Lease, LayerwiseAcquireError<E, P::Error>>
    where
        F: FnOnce(&<B::Tensor as oi_kit_inference_nn::Tensor>::Context) -> Result<U, E>,
    {
        debug_assert!(self.active.is_none());
        let lease = self.policy.acquire(ordinal, address, build, self.context)?;
        self.active = Some((ordinal, address, lease));
        Ok(&mut self
            .active
            .as_mut()
            .expect("acquired policy lease is active")
            .2)
    }

    /// Completes and returns the currently active unit lease.
    pub fn complete<'value, StateValues, ContextValues>(
        &mut self,
        output: &'value B::Tensor,
        state_values: StateValues,
        context_values: ContextValues,
    ) -> Result<(), P::Error>
    where
        B::Tensor: 'value,
        StateValues: Iterator<Item = &'value B::Tensor>,
        ContextValues: Iterator<Item = &'value B::Tensor>,
    {
        let (ordinal, address, lease) = self
            .active
            .take()
            .expect("policy completion follows one acquisition");
        self.policy.complete(
            ordinal,
            address,
            lease,
            output,
            state_values,
            context_values,
            self.context,
        )
    }

    /// Completes the transaction; dropping before this call aborts it.
    pub fn finish(&mut self, output: &B::Tensor) -> Result<(), P::Error> {
        self.policy.finish(output, self.context)?;
        self.finished = true;
        Ok(())
    }
}

impl<B, U, P> Drop for LayerwisePolicyForward<'_, B, U, P>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, U>,
{
    fn drop(&mut self) {
        if !self.finished {
            self.policy.abort(self.active.take(), self.context);
        }
    }
}

/// Failure while a layerwise policy acquires or populates one architecture unit.
#[derive(Debug)]
pub enum LayerwiseAcquireError<A, P> {
    /// The neutral architecture could not construct its unloaded unit.
    Architecture(A),
    /// The execution policy could not acquire residency or populate the unit.
    Policy(P),
}

/// Failure from architecture execution or layerwise residency policy.
#[derive(Debug, thiserror::Error)]
pub enum LayerwiseRuntimeError<A, P>
where
    A: std::fmt::Display,
    P: std::fmt::Display,
{
    /// Architecture construction or forward failure.
    #[error("layered architecture failed: {0}")]
    Architecture(#[source] A),
    /// Invalid access to architecture-declared mutable state.
    #[error(transparent)]
    State(#[from] crate::StateError),
    /// Architecture execution groups did not map to one stable residency-unit order.
    #[error(transparent)]
    Layout(#[from] crate::ExecutionUnitLayoutError),
    /// Unit acquisition or exact-completion failure.
    #[error("layerwise execution policy failed: {0}")]
    Policy(P),
    /// Backend-native graph submission or dependency ordering failed.
    #[error("layerwise backend submission failed: {0}")]
    Submission(String),
}

impl<A, P> oi_kit_inference_nn::ClassifiedError for LayerwiseRuntimeError<A, P>
where
    A: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
    P: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
{
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Architecture(error) => oi_kit_inference_nn::ClassifiedError::failure_kind(error),
            Self::Policy(error) => oi_kit_inference_nn::ClassifiedError::failure_kind(error),
            Self::State(_) | Self::Layout(_) => BackendFailureKind::InvalidInput,
            Self::Submission(_) => BackendFailureKind::Other,
        }
    }
}

impl<A, P> From<LayerwiseRuntimeError<A, P>> for oi_kit_inference_nn::Error
where
    A: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
    P: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
{
    fn from(error: LayerwiseRuntimeError<A, P>) -> Self {
        Self::backend_source(
            oi_kit_inference_nn::ClassifiedError::failure_kind(&error),
            error,
        )
    }
}

impl<A: std::fmt::Display, P: std::fmt::Display> From<crate::ArchitectureExecutionLayoutError<A>>
    for LayerwiseRuntimeError<A, P>
{
    fn from(error: crate::ArchitectureExecutionLayoutError<A>) -> Self {
        match error {
            crate::ArchitectureExecutionLayoutError::Architecture(error) => {
                Self::Architecture(error)
            }
            crate::ArchitectureExecutionLayoutError::Layout(error) => Self::Layout(error),
        }
    }
}

// The traversal is shared across executors. Each executor retains its concrete unit kernel.
type LayerwiseUnitExecutor<'a, A, B, S> = dyn FnMut(
        &mut A,
        usize,
        usize,
        &mut <A as LayeredArchitecture<B, S>>::Unit,
        &<B as NeuralBackend>::Tensor,
        &mut S,
        &mut <A as LayeredArchitecture<B, S>>::ForwardContext,
        &<<B as NeuralBackend>::Tensor as Tensor>::Context,
    ) -> Result<<B as NeuralBackend>::Tensor, <A as LayeredArchitecture<B, S>>::Error>
    + 'a;

/// Bounded-unit runtime invoking the same architecture lifecycle as resident execution.
pub struct LayerwiseRuntime<A, B, S, P>
where
    B: SubmissionBackend<
        Executor = <<B as NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
    >,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    P: LayerwisePolicy<B, A::Unit>,
{
    architecture: A,
    policy: P,
    executors: Option<Vec<B::OwnedExecutor>>,
    last_text_output_only: bool,
    backend: std::marker::PhantomData<fn() -> (B, S)>,
}

impl<A, B, S, P> crate::parameter_operations::LayeredParameterOwner<B, S>
    for LayerwiseRuntime<A, B, S, P>
where
    B: SubmissionBackend<
        Executor = <<B as NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
    >,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    P: LayerwisePolicy<B, A::Unit>,
{
    type Architecture = A;
    type Policy = P;
    fn parameter_policy(&self) -> Option<&Self::Policy> {
        Some(&self.policy)
    }

    fn parameter_parts(&mut self) -> Option<(&mut A, &mut P)> {
        Some((&mut self.architecture, &mut self.policy))
    }
}

impl<A, B, S, P> LayerwiseRuntime<A, B, S, P>
where
    B: SubmissionBackend<
        Executor = <<B as NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
    >,
    S: RuntimeState<B>,
    A: LayeredArchitecture<B, S>,
    P: LayerwisePolicy<B, A::Unit>,
    A::Error: std::fmt::Display,
    P::Error: std::fmt::Display,
{
    /// Creates a layerwise runtime from concrete architecture, state, and policy.
    pub const fn new(architecture: A, policy: P) -> Self {
        Self {
            architecture,
            policy,
            executors: None,
            last_text_output_only: false,
            backend: std::marker::PhantomData,
        }
    }

    /// Creates a layerwise runtime while evaluating the policy before moving
    /// the architecture. This is useful when policy realization needs to
    /// borrow the architecture's canonical unit constructor first.
    pub const fn new_policy_first(policy: P, architecture: A) -> Self {
        Self::new(architecture, policy)
    }

    pub(crate) fn set_last_text_output_only(&mut self, enabled: bool) {
        self.last_text_output_only = enabled;
    }

    /// Borrows the concrete architecture instance.
    pub const fn architecture(&self) -> &A {
        &self.architecture
    }

    /// Mutably borrows the concrete architecture instance.
    pub fn architecture_mut(&mut self) -> &mut A {
        &mut self.architecture
    }

    /// Borrows the concrete execution policy for cold-path diagnostics.
    pub const fn policy(&self) -> &P {
        &self.policy
    }

    /// Mutably borrows the concrete execution policy.
    pub fn policy_mut(&mut self) -> &mut P {
        &mut self.policy
    }

    /// Runs a bounded parameter operation through the architecture's unit owner.
    pub fn inspect_parameter_unit<V>(
        &mut self,
        ordinal: usize,
        address: crate::ExecutionUnitAddress,
        operation: V,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<bool, LayerwiseAcquireError<A::Error, P::Error>>
    where
        V: FnOnce(&mut A::Unit) -> Result<(), P::Error>,
    {
        let architecture = &self.architecture;
        self.policy.inspect_unit(
            ordinal,
            address,
            |context| architecture.build_unit(address.group(), address.index(), context),
            operation,
            context,
        )
    }

    /// Runs one complete prefill or decode pass with exact unit release points.
    pub fn forward<'a>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>> {
        self.forward_with_context_hook(input, state, context, |_, _, _| Ok(()))
            .map(|(output, _)| output)
    }

    /// Runs one pass and exposes mutable architecture context after each unit.
    pub fn forward_with_context_hook<'a, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        H: FnMut(usize, usize, &mut A::ForwardContext) -> Result<(), A::Error>,
    {
        self.forward_with_unit_executor_and_context_hook(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context| {
                architecture.forward_unit(group, index, unit, hidden, state, forward, context)
            },
            hook,
        )
    }

    /// Runs one pass with a statically dispatched architecture-unit executor.
    ///
    /// Composition can use this cold API to inject routed expert execution or
    /// observation while the runtime retains graph traversal, residency, and
    /// exact completion ownership.
    pub fn forward_with_unit_executor<'a, E>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
    {
        self.forward_with_unit_executor_and_context_hook(
            input,
            state,
            context,
            execute,
            |_, _, _| Ok(()),
        )
        .map(|(output, _)| output)
    }

    /// Runs the production sequential traversal with stable unit-boundary observation.
    pub fn forward_with_observer<'a, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_observer_and_context(input, state, context, observer)
            .map(|(output, _)| output)
    }

    /// Runs observed sequential traversal and retains architecture forward resources for the
    /// caller's completion boundary.
    pub fn forward_with_observer_and_context<'a, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_internal_observer_and_context(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context, observer| {
                architecture.forward_unit_observed(
                    group, index, unit, hidden, state, forward, context, observer,
                )
            },
            observer,
        )
    }

    /// Runs a custom production unit executor with stable boundary observation.
    pub fn forward_with_unit_executor_and_observer<'a, E, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_unit_executor_and_observer_and_context(
            input, state, context, execute, observer,
        )
        .map(|(output, _)| output)
    }

    /// Runs a custom observed executor while returning its retained forward resources.
    pub fn forward_with_unit_executor_and_observer_and_context<'a, E, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_internal_observer_and_context(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context, observer| {
                let boundaries = architecture.unit_observation_boundaries(group, index)?;
                let input = if boundaries.is_kernel_owned() {
                    boundaries.observe_input(observer, hidden)?
                } else {
                    None
                };
                let output = execute(
                    architecture,
                    group,
                    index,
                    unit,
                    input.as_ref().unwrap_or(hidden),
                    state,
                    forward,
                    context,
                )?;
                if boundaries.is_kernel_owned() {
                    Ok(boundaries
                        .observe_output(observer, &output)?
                        .unwrap_or(output))
                } else {
                    Ok(output)
                }
            },
            observer,
        )
    }

    /// Runs a caller-selected unit through the shared observed traversal, retaining forward resources.
    pub fn forward_with_internal_observer_and_context<'a, E, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
            &mut Observer,
        ) -> Result<B::Tensor, A::Error>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let mut hook =
            ActivationObserverTraversalHook::new::<A, B, S>(&self.architecture, observer)
                .map_err(LayerwiseRuntimeError::from)?;
        let internal_observer = hook.observer.clone();
        self.forward_with_unit_executor_and_traversal_hook(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context| {
                execute(
                    architecture,
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    context,
                    &mut **internal_observer.borrow_mut(),
                )
            },
            &mut hook as &mut dyn LayeredTraversalHook<_, _, _>,
        )
    }

    /// Runs canonical provider-backed unit execution with unit-boundary and
    /// routed-expert observation.
    ///
    /// Observation wraps [`RoutedLayeredArchitecture::forward_unit_with_provider`]
    /// instead of replacing it. Architecture-owned validation, state lookup,
    /// shape handling, routing, and provider dispatch therefore remain shared
    /// with ordinary execution.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_provider_and_observer<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        provider: &mut Provider,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: RoutedLayeredArchitecture<B, S>,
        A::Error: std::fmt::Display,
        Provider: ParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_provider_and_observer_and_context(
            input, state, pass, provider, context, observer,
        )
        .map(|(output, _)| output)
    }

    /// Runs provider-backed observed execution while retaining architecture forward resources.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_provider_and_observer_and_context<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        provider: &mut Provider,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: RoutedLayeredArchitecture<B, S>,
        A::Error: std::fmt::Display,
        Provider: ParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_internal_observer_and_context(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context, observer| {
                architecture.forward_unit_observed_with_provider(
                    group, index, unit, hidden, state, forward, pass, provider, context, observer,
                )
            },
            observer,
        )
    }

    /// Runs provider-backed observed execution with architecture-owned pass
    /// classification.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_inferred_provider_and_observer<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        provider: &mut Provider,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: RoutedLayeredArchitecture<B, S>,
        A::Error: std::fmt::Display,
        Provider: ParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_with_inferred_provider_and_observer_and_context(
            input, state, provider, context, observer,
        )
        .map(|(output, _)| output)
    }

    /// Runs provider-backed observed execution with architecture-owned pass
    /// classification while retaining forward resources.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_inferred_provider_and_observer_and_context<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        provider: &mut Provider,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: RoutedLayeredArchitecture<B, S>,
        A::Error: std::fmt::Display,
        Provider: ParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let mut hook =
            ActivationObserverTraversalHook::new::<A, B, S>(&self.architecture, observer)
                .map_err(LayerwiseRuntimeError::from)?;
        let routed_observer = hook.observer.clone();
        self.forward_with_unit_executor_and_traversal_hook(
            input,
            state,
            context,
            |architecture, group, index, unit, hidden, state, forward, context| {
                architecture.forward_unit_observed_with_inferred_provider(
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    provider,
                    context,
                    &mut **routed_observer.borrow_mut(),
                )
            },
            &mut hook as &mut dyn LayeredTraversalHook<_, _, _>,
        )
    }

    /// Runs one pass with both a custom unit executor and post-unit context hook.
    pub fn forward_with_unit_executor_and_context_hook<'a, E, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
        mut hook: H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        H: FnMut(usize, usize, &mut A::ForwardContext) -> Result<(), A::Error>,
    {
        self.forward_with_unit_executor_and_activation_hook(
            input,
            state,
            context,
            execute,
            |group, index, _hidden, forward| hook(group, index, forward),
        )
    }

    /// Runs one pass with a custom unit executor and exposes each post-unit
    /// activation together with the mutable architecture context.
    ///
    /// The activation is the ordinary output of the execution unit. Target
    /// state taps and inspection therefore observe the production forward
    /// without requiring a second family-specific model path.
    pub fn forward_with_unit_executor_and_activation_hook<'a, E, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
        hook: H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        H: FnMut(usize, usize, &B::Tensor, &mut A::ForwardContext) -> Result<(), A::Error>,
    {
        self.forward_with_unit_executor_and_traversal_hook(
            input,
            state,
            context,
            execute,
            &mut AfterUnitTraversalHook { after_unit: hook },
        )
    }

    /// Runs one bounded pass through a statically dispatched traversal hook.
    pub fn forward_with_traversal_hook<'a, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: &mut H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        H: LayeredTraversalHook<B, A::ForwardContext, A::Error> + ?Sized,
    {
        self.forward_with_unit_executor_and_traversal_hook_impl(
            input,
            state,
            context,
            &mut |architecture, group, index, unit, hidden, state, forward, context| {
                architecture.forward_unit(group, index, unit, hidden, state, forward, context)
            },
            hook,
            true,
        )
    }

    /// Runs one bounded pass with custom unit execution and a shared traversal hook.
    pub fn forward_with_unit_executor_and_traversal_hook<'a, E, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        hook: &mut H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        H: LayeredTraversalHook<B, A::ForwardContext, A::Error> + ?Sized,
    {
        self.forward_with_unit_executor_and_traversal_hook_impl(
            input,
            state,
            context,
            &mut execute,
            hook,
            false,
        )
    }

    /// Runs the existing bounded traversal against a caller-borrowed compatible
    /// state owner, preserving the same unit provider and completion lifecycle.
    /// Both architecture implementations must declare the same parameter graph
    /// and unit order; only the mutable state realization differs.
    pub fn forward_with_state<'a, S2>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<<A as LayeredArchitecture<B, S>>::Error, P::Error>>
    where
        S2: RuntimeState<B>,
        A: LayeredArchitecture<
            B,
            S2,
            Unit = <A as LayeredArchitecture<B, S>>::Unit,
            Error = <A as LayeredArchitecture<B, S>>::Error,
        >,
    {
        self.forward_with_unit_executor_and_traversal_hook_impl(
            input,
            state,
            context,
            &mut |architecture, group, index, unit, hidden, state, forward, context| {
                <A as LayeredArchitecture<B, S2>>::forward_unit(
                    architecture,
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    context,
                )
            },
            &mut NoopLayeredTraversalHook,
            false,
        )
        .map(|(output, _)| output)
    }

    fn forward_with_unit_executor_and_traversal_hook_impl<'a, S2, H>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: &mut LayerwiseUnitExecutor<'_, A, B, S2>,
        hook: &mut H,
        observe_unit_internals: bool,
    ) -> Result<
        (B::Tensor, <A as LayeredArchitecture<B, S2>>::ForwardContext),
        LayerwiseRuntimeError<<A as LayeredArchitecture<B, S2>>::Error, P::Error>,
    >
    where
        S2: RuntimeState<B>,
        A: LayeredArchitecture<
            B,
            S2,
            Unit = <A as LayeredArchitecture<B, S>>::Unit,
            Error = <A as LayeredArchitecture<B, S>>::Error,
        >,
        H: LayeredTraversalHook<
                B,
                <A as LayeredArchitecture<B, S2>>::ForwardContext,
                <A as LayeredArchitecture<B, S2>>::Error,
            > + ?Sized,
    {
        let graph = <A as LayeredArchitecture<B, S2>>::execution_graph(&self.architecture)
            .map_err(LayerwiseRuntimeError::Architecture)?;
        let deferred_serial =
            self.policy.permits_deferred_serial_groups() && graph.is_serial_chain();
        let layout = <A as LayeredArchitecture<B, S2>>::execution_unit_layout(&self.architecture)
            .map_err(LayerwiseRuntimeError::from)?;
        if !deferred_serial && self.executors.as_ref().map(Vec::len) != Some(graph.groups().len()) {
            self.executors = Some(
                B::fork_executors(context, graph.groups().len())
                    .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?,
            );
        }
        let executors = self.executors.as_ref();
        let forward = if hook.observes_activations() {
            <A as LayeredArchitecture<B, S2>>::begin_forward_observed(
                &mut self.architecture,
                input,
                state,
                context,
                &mut TraversalActivationObserver {
                    hook,
                    types: std::marker::PhantomData,
                },
            )
        } else {
            <A as LayeredArchitecture<B, S2>>::begin_forward(
                &mut self.architecture,
                input,
                state,
                context,
            )
        }
        .map_err(LayerwiseRuntimeError::Architecture)?;
        let initial_completion = (!deferred_serial && graph.groups().len() > 1)
            .then(|| B::submit(context, [&forward.hidden]))
            .transpose()
            .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
        let mut policy = LayerwisePolicyForward::begin(&mut self.policy, &forward.hidden, context)
            .map_err(LayerwiseRuntimeError::Policy)?;
        let initial = forward.hidden;
        let mut forward_context = forward.context;
        let mut schedule = ExecutionGroupSchedule::new(&graph);
        let mut outputs: Vec<Option<B::Tensor>> = vec![None; graph.groups().len()];
        let mut completions: Vec<Option<B::Completion>> =
            (0..graph.groups().len()).map(|_| None).collect();
        for &group in graph.execution_order() {
            let executor = if deferred_serial {
                context
            } else {
                std::borrow::Borrow::borrow(&executors.expect("initialized graph executors")[group])
            };
            let group_dependencies = schedule
                .dependencies(group)
                .expect("validated execution order contains a known group");
            if group_dependencies.is_empty() {
                if let Some(completion) = &initial_completion {
                    B::order_after(completion, executor)
                        .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
                }
            }
            for &dependency in group_dependencies.iter().filter(|_| !deferred_serial) {
                B::order_after(
                    completions[dependency]
                        .as_ref()
                        .expect("topological dependency has a completion"),
                    executor,
                )
                .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
            }
            let dependency_refs = GroupDependencies::new(
                schedule
                    .dependencies(group)
                    .expect("validated execution group"),
                |producer| outputs[producer].as_ref(),
            );
            let mut hidden = <A as LayeredArchitecture<B, S2>>::begin_execution_group(
                &mut self.architecture,
                group,
                &initial,
                &dependency_refs,
                state,
                &mut forward_context,
                executor,
            )
            .map_err(LayerwiseRuntimeError::Architecture)?;
            hook.after_group_begin(group, &mut hidden, &mut forward_context, executor)
                .map_err(LayerwiseRuntimeError::Architecture)?;
            for dependency in schedule
                .started(group)
                .expect("topological execution starts only ready groups")
            {
                outputs[dependency] = None;
            }
            let executes = <A as LayeredArchitecture<B, S2>>::should_execute_group(
                &self.architecture,
                group,
                &forward_context,
            );
            if executes {
                let range = layout
                    .group_range(group)
                    .expect("layout covers every graph group");
                let unit_count = range.len();
                for (position, ordinal) in range.enumerate() {
                    let address = layout.address(ordinal).expect("declared invocation");
                    let index = address.index();
                    if hook
                        .before_unit(
                            group,
                            index,
                            unit_count - position,
                            &mut hidden,
                            &mut forward_context,
                            executor,
                        )
                        .map_err(LayerwiseRuntimeError::Architecture)?
                        == LayeredUnitAction::SkipRemainingGroup
                    {
                        break;
                    }
                    let lease = policy
                        .acquire(ordinal, address, |executor| {
                            <A as LayeredArchitecture<B, S2>>::build_unit(
                                &self.architecture,
                                group,
                                index,
                                executor,
                            )
                        })
                        .map_err(|error| match error {
                            LayerwiseAcquireError::Architecture(error) => {
                                LayerwiseRuntimeError::Architecture(error)
                            }
                            LayerwiseAcquireError::Policy(error) => {
                                LayerwiseRuntimeError::Policy(error)
                            }
                        })?;
                    hidden = if observe_unit_internals && hook.observes_activations() {
                        <A as LayeredArchitecture<B, S2>>::forward_unit_observed(
                            &mut self.architecture,
                            group,
                            index,
                            lease,
                            &hidden,
                            state,
                            &mut forward_context,
                            executor,
                            &mut TraversalActivationObserver {
                                hook,
                                types: std::marker::PhantomData,
                            },
                        )
                    } else {
                        execute(
                            &mut self.architecture,
                            group,
                            index,
                            lease,
                            &hidden,
                            state,
                            &mut forward_context,
                            executor,
                        )
                    }
                    .map_err(LayerwiseRuntimeError::Architecture)?;
                    hook.after_unit(group, index, &mut hidden, &mut forward_context, executor)
                        .map_err(LayerwiseRuntimeError::Architecture)?;
                    let mut state_values = Vec::new();
                    for state_ordinal in <A as LayeredArchitecture<B, S2>>::retained_state_ordinals(
                        &self.architecture,
                        group,
                        index,
                        ordinal,
                    ) {
                        state_values.extend(
                            state
                                .retained_values(state_ordinal, address.with_index(state_ordinal))
                                .map_err(LayerwiseRuntimeError::State)?,
                        );
                    }
                    let context_values = <A as LayeredArchitecture<B, S2>>::retained_context_values(
                        &self.architecture,
                        &forward_context,
                        group,
                        index,
                    );
                    policy
                        .complete(&hidden, state_values.into_iter(), context_values)
                        .map_err(LayerwiseRuntimeError::Policy)?;
                }
            }
            hidden = <A as LayeredArchitecture<B, S2>>::complete_execution_group(
                &mut self.architecture,
                group,
                &hidden,
                state,
                &mut forward_context,
                executor,
            )
            .map_err(LayerwiseRuntimeError::Architecture)?;
            hook.after_group(group, &mut hidden, &mut forward_context, executor)
                .map_err(LayerwiseRuntimeError::Architecture)?;

            if !deferred_serial && graph.groups().len() > 1 {
                completions[group] = Some(
                    B::submit(executor, [&hidden])
                        .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?,
                );
            }
            outputs[group] = (executes
                || !<A as LayeredArchitecture<B, S2>>::group_transport(&self.architecture, group)
                    .request_optional
                || group == graph.output())
            .then_some(hidden);
            schedule
                .ordered(group)
                .expect("started group can be ordered exactly once");
        }
        let hidden = outputs[graph.output()]
            .take()
            .expect("validated graph output completed");
        if let Some(completion) = &completions[graph.output()] {
            B::order_after(completion, context)
                .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
        }
        let output = if self.last_text_output_only {
            <A as LayeredArchitecture<B, S2>>::finish_text_forward(
                &mut self.architecture,
                &hidden,
                state,
                &forward_context,
                context,
            )
        } else if hook.observes_activations() {
            <A as LayeredArchitecture<B, S2>>::finish_forward_observed(
                &mut self.architecture,
                &hidden,
                state,
                &forward_context,
                context,
                &mut TraversalActivationObserver {
                    hook,
                    types: std::marker::PhantomData,
                },
            )
        } else {
            <A as LayeredArchitecture<B, S2>>::finish_forward(
                &mut self.architecture,
                &hidden,
                state,
                &forward_context,
                context,
            )
        }
        .map_err(LayerwiseRuntimeError::Architecture)?;
        policy
            .finish(&output)
            .map_err(LayerwiseRuntimeError::Policy)?;
        Ok((output, forward_context))
    }

    /// Runs one complete rank-local pass through the neutral parallel lifecycle.
    pub fn forward_parallel<'a>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
    {
        self.forward_parallel_with_context_hook(input, state, parallel, context, |_, _, _| Ok(()))
            .map(|(output, _)| output)
    }

    /// Runs one rank-local pass and exposes mutable context after each unit.
    pub fn forward_parallel_with_context_hook<'a, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        H: FnMut(usize, usize, &mut A::ForwardContext) -> Result<(), A::Error>,
    {
        self.forward_parallel_with_unit_executor_and_traversal_hook(
            input,
            state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, state, forward, parallel, context| {
                architecture.forward_unit_parallel(
                    group, index, unit, hidden, state, forward, parallel, context,
                )
            },
            &mut AfterUnitContextTraversalHook { after_unit: hook },
        )
    }

    /// Runs one parallel pass with a custom statically dispatched unit executor.
    pub fn forward_parallel_with_unit_executor<'a, E>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
    {
        self.forward_parallel_with_unit_executor_and_context_hook(
            input,
            state,
            parallel,
            context,
            execute,
            |_, _, _| Ok(()),
        )
        .map(|(output, _)| output)
    }

    /// Runs the production parallel traversal with stable unit-boundary observation.
    pub fn forward_parallel_with_observer<'a, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_parallel_with_observer_and_context(input, state, parallel, context, observer)
            .map(|(output, _)| output)
    }

    /// Observes parallel unit internals through the ordinary residency traversal,
    /// retaining its forward resources for the caller's completion boundary.
    pub fn forward_parallel_with_observer_and_context<'a, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_parallel_with_internal_observer_and_context(
            input,
            state,
            parallel,
            context,
            |architecture,
             group,
             index,
             unit,
             hidden,
             state,
             forward,
             parallel,
             context,
             observer| {
                architecture.forward_unit_parallel_observed(
                    group, index, unit, hidden, state, forward, parallel, context, observer,
                )
            },
            observer,
        )
    }

    /// Runs a caller-selected parallel unit through shared input, group, unit and readout hooks.
    pub fn forward_parallel_with_internal_observer_and_context<'a, E, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        observer: &mut Observer,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
            &mut Observer,
        ) -> Result<B::Tensor, A::Error>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        let mut hook =
            ActivationObserverTraversalHook::new::<A, B, S>(&self.architecture, observer)
                .map_err(LayerwiseRuntimeError::from)?;
        let internal_observer = hook.observer.clone();
        self.forward_parallel_with_unit_executor_and_traversal_hook(
            input,
            state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, state, forward, parallel, context| {
                execute(
                    architecture,
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    parallel,
                    context,
                    &mut **internal_observer.borrow_mut(),
                )
            },
            &mut hook,
        )
    }

    /// Runs a custom parallel unit executor with stable boundary observation.
    pub fn forward_parallel_with_unit_executor_and_observer<'a, E, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_parallel_with_unit_executor(
            input,
            state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, state, forward, parallel, context| {
                let boundaries = architecture.unit_observation_boundaries(group, index)?;
                let input = boundaries.observe_input(observer, hidden)?;
                let output = execute(
                    architecture,
                    group,
                    index,
                    unit,
                    input.as_ref().unwrap_or(hidden),
                    state,
                    forward,
                    parallel,
                    context,
                )?;
                Ok(boundaries
                    .observe_output(observer, &output)?
                    .unwrap_or(output))
            },
        )
    }

    /// Runs provider-backed parallel execution with boundary and routing observation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_with_provider_and_observer<'a, Provider, Observer>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        pass: ExpertPass,
        provider: &mut Provider,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        observer: &mut Observer,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<A::Error, P::Error>>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend,
        A: ParallelRoutedLayeredArchitecture<B, S>,
        A::Error: std::fmt::Display,
        Provider: crate::TensorParallelParameterProvider<B>,
        Provider::Error: std::fmt::Display,
        Observer: ActivationObserver<B::Tensor, A::Error> + ?Sized,
    {
        self.forward_parallel_with_internal_observer_and_context(
            input,
            state,
            parallel,
            context,
            |architecture,
             group,
             index,
             unit,
             hidden,
             state,
             forward,
             parallel,
             context,
             observer| {
                architecture.forward_unit_parallel_observed_with_provider(
                    group, index, unit, hidden, state, forward, pass, provider, parallel, context,
                    observer,
                )
            },
            observer,
        )
        .map(|(output, _)| output)
    }

    /// Runs one parallel pass with custom unit execution and a post-unit hook.
    pub fn forward_parallel_with_unit_executor_and_context_hook<'a, E, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
        hook: H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        H: FnMut(usize, usize, &mut A::ForwardContext) -> Result<(), A::Error>,
    {
        self.forward_parallel_with_unit_executor_and_traversal_hook(
            input,
            state,
            parallel,
            context,
            execute,
            &mut AfterUnitContextTraversalHook { after_unit: hook },
        )
    }

    /// Runs one parallel pass through a statically dispatched traversal hook.
    pub fn forward_parallel_with_traversal_hook<'a, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: &mut H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        H: LayeredTraversalHook<B, A::ForwardContext, A::Error> + ?Sized,
    {
        self.forward_parallel_with_unit_executor_and_traversal_hook_impl(
            input,
            state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, state, forward, parallel, context| {
                architecture.forward_unit_parallel(
                    group, index, unit, hidden, state, forward, parallel, context,
                )
            },
            hook,
            true,
        )
    }

    /// Runs one parallel pass with custom unit execution and a shared traversal hook.
    pub fn forward_parallel_with_unit_executor_and_traversal_hook<'a, E, H>(
        &mut self,
        input: A::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        execute: E,
        hook: &mut H,
    ) -> Result<(B::Tensor, A::ForwardContext), LayerwiseRuntimeError<A::Error, P::Error>>
    where
        A: ParallelLayeredArchitecture<B, S>,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut A::Unit,
            &B::Tensor,
            &mut S,
            &mut A::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, A::Error>,
        H: LayeredTraversalHook<B, A::ForwardContext, A::Error> + ?Sized,
    {
        self.forward_parallel_with_unit_executor_and_traversal_hook_impl(
            input, state, parallel, context, execute, hook, false,
        )
    }

    /// Runs with a caller-borrowed state and explicit cohort traversal agreement.
    pub(crate) fn forward_parallel_with_state_hook<'a, S2, H>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        hook: &mut H,
    ) -> Result<B::Tensor, LayerwiseRuntimeError<<A as LayeredArchitecture<B, S>>::Error, P::Error>>
    where
        S2: RuntimeState<B>,
        A: ParallelLayeredArchitecture<B, S2>
            + LayeredArchitecture<
                B,
                S2,
                Unit = <A as LayeredArchitecture<B, S>>::Unit,
                Error = <A as LayeredArchitecture<B, S>>::Error,
            >,
        H: LayeredTraversalHook<
                B,
                <A as LayeredArchitecture<B, S2>>::ForwardContext,
                <A as LayeredArchitecture<B, S2>>::Error,
            > + ?Sized,
    {
        self.forward_parallel_with_unit_executor_and_traversal_hook_impl(
            input,
            state,
            parallel,
            context,
            |architecture, group, index, unit, hidden, state, forward, parallel, context| {
                <A as ParallelLayeredArchitecture<B, S2>>::forward_unit_parallel(
                    architecture,
                    group,
                    index,
                    unit,
                    hidden,
                    state,
                    forward,
                    parallel,
                    context,
                )
            },
            hook,
            false,
        )
        .map(|(output, _)| output)
    }

    fn forward_parallel_with_unit_executor_and_traversal_hook_impl<'a, S2, E, H>(
        &mut self,
        input: <A as LayeredArchitecture<B, S2>>::Input<'a>,
        state: &mut S2,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        mut execute: E,
        hook: &mut H,
        observe_unit_internals: bool,
    ) -> Result<
        (B::Tensor, <A as LayeredArchitecture<B, S2>>::ForwardContext),
        LayerwiseRuntimeError<<A as LayeredArchitecture<B, S2>>::Error, P::Error>,
    >
    where
        S2: RuntimeState<B>,
        A: ParallelLayeredArchitecture<B, S2>
            + LayeredArchitecture<
                B,
                S2,
                Unit = <A as LayeredArchitecture<B, S>>::Unit,
                Error = <A as LayeredArchitecture<B, S>>::Error,
            >,
        E: FnMut(
            &mut A,
            usize,
            usize,
            &mut <A as LayeredArchitecture<B, S2>>::Unit,
            &B::Tensor,
            &mut S2,
            &mut <A as LayeredArchitecture<B, S2>>::ForwardContext,
            &B::ParallelContext,
            &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        ) -> Result<B::Tensor, <A as LayeredArchitecture<B, S2>>::Error>,
        H: LayeredTraversalHook<
                B,
                <A as LayeredArchitecture<B, S2>>::ForwardContext,
                <A as LayeredArchitecture<B, S2>>::Error,
            > + ?Sized,
    {
        let initialized = (|| {
            let graph = <A as LayeredArchitecture<B, S2>>::execution_graph(&self.architecture)
                .map_err(LayerwiseRuntimeError::Architecture)?;
            let layout =
                <A as LayeredArchitecture<B, S2>>::execution_unit_layout(&self.architecture)
                    .map_err(LayerwiseRuntimeError::from)?;
            if self.executors.as_ref().map(Vec::len) != Some(graph.groups().len()) {
                self.executors = Some(
                    B::fork_executors(context, graph.groups().len())
                        .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?,
                );
            }
            let forward = if hook.observes_activations() {
                <A as ParallelLayeredArchitecture<B, S2>>::begin_forward_parallel_observed(
                    &mut self.architecture,
                    input,
                    state,
                    parallel,
                    context,
                    &mut TraversalActivationObserver {
                        hook,
                        types: std::marker::PhantomData,
                    },
                )
            } else {
                <A as ParallelLayeredArchitecture<B, S2>>::begin_forward_parallel(
                    &mut self.architecture,
                    input,
                    state,
                    parallel,
                    context,
                )
            }
            .map_err(LayerwiseRuntimeError::Architecture)?;
            let initial_completion = (graph.groups().len() > 1)
                .then(|| B::submit(context, [&forward.hidden]))
                .transpose()
                .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
            Ok((graph, layout, forward, initial_completion))
        })();
        let (graph, layout, forward, initial_completion) = agree_layered_local(
            initialized,
            hook,
            LayeredLocalPhase::Initialization,
            context,
        )?;
        let executors = self
            .executors
            .as_ref()
            .expect("layered runtime initialized its executor cache");
        let begun = LayerwisePolicyForward::begin(&mut self.policy, &forward.hidden, context)
            .map_err(LayerwiseRuntimeError::Policy);
        let mut policy = agree_layered_local(begun, hook, LayeredLocalPhase::PolicyBegin, context)?;
        let initial = forward.hidden;
        let mut forward_context = forward.context;
        let mut schedule = ExecutionGroupSchedule::new(&graph);
        let mut outputs: Vec<Option<B::Tensor>> = vec![None; graph.groups().len()];
        let mut completions: Vec<Option<B::Completion>> =
            (0..graph.groups().len()).map(|_| None).collect();
        for &group in graph.execution_order() {
            let executor = std::borrow::Borrow::borrow(&executors[group]);
            let ingress = (|| {
                let group_dependencies = schedule
                    .dependencies(group)
                    .expect("validated execution order contains a known group");
                if group_dependencies.is_empty() {
                    if let Some(completion) = &initial_completion {
                        B::order_after(completion, executor).map_err(|error| {
                            LayerwiseRuntimeError::Submission(error.to_string())
                        })?;
                    }
                }
                for &dependency in group_dependencies {
                    B::order_after(
                        completions[dependency]
                            .as_ref()
                            .expect("topological dependency has a completion"),
                        executor,
                    )
                    .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
                }
                let dependency_refs = GroupDependencies::new(
                    schedule
                        .dependencies(group)
                        .expect("validated execution group"),
                    |producer| outputs[producer].as_ref(),
                );
                let mut hidden =
                    <A as ParallelLayeredArchitecture<B, S2>>::begin_execution_group_parallel(
                        &mut self.architecture,
                        group,
                        &initial,
                        &dependency_refs,
                        state,
                        &mut forward_context,
                        parallel,
                        executor,
                    )
                    .map_err(LayerwiseRuntimeError::Architecture)?;
                hook.after_group_begin(group, &mut hidden, &mut forward_context, executor)
                    .map_err(LayerwiseRuntimeError::Architecture)?;
                Ok(hidden)
            })();
            let mut hidden = agree_layered_local(
                ingress,
                hook,
                LayeredLocalPhase::GroupIngress { group },
                executor,
            )?;
            for dependency in schedule
                .started(group)
                .expect("topological execution starts only ready groups")
            {
                outputs[dependency] = None;
            }
            let executes = <A as LayeredArchitecture<B, S2>>::should_execute_group(
                &self.architecture,
                group,
                &forward_context,
            );
            if executes {
                let range = layout
                    .group_range(group)
                    .expect("layout covers every graph group");
                let unit_count = range.len();
                for (position, ordinal) in range.enumerate() {
                    let address = layout.address(ordinal).expect("declared invocation");
                    let index = address.index();
                    let action = hook
                        .before_unit(
                            group,
                            index,
                            unit_count - position,
                            &mut hidden,
                            &mut forward_context,
                            executor,
                        )
                        .map_err(LayerwiseRuntimeError::Architecture);
                    if agree_layered_local(
                        action,
                        hook,
                        LayeredLocalPhase::BeforeUnit { group, index },
                        executor,
                    )? == LayeredUnitAction::SkipRemainingGroup
                    {
                        break;
                    }
                    let acquired = policy
                        .acquire(ordinal, address, |executor| {
                            <A as LayeredArchitecture<B, S2>>::build_unit(
                                &self.architecture,
                                group,
                                index,
                                executor,
                            )
                        })
                        .map_err(|error| match error {
                            LayerwiseAcquireError::Architecture(error) => {
                                LayerwiseRuntimeError::Architecture(error)
                            }
                            LayerwiseAcquireError::Policy(error) => {
                                LayerwiseRuntimeError::Policy(error)
                            }
                        });
                    let lease = agree_layered_local(
                        acquired,
                        hook,
                        LayeredLocalPhase::Acquisition { group, index },
                        executor,
                    )?;
                    let computed = if observe_unit_internals && hook.observes_activations() {
                        <A as ParallelLayeredArchitecture<B, S2>>::forward_unit_parallel_observed(
                            &mut self.architecture,
                            group,
                            index,
                            lease,
                            &hidden,
                            state,
                            &mut forward_context,
                            parallel,
                            executor,
                            &mut TraversalActivationObserver {
                                hook,
                                types: std::marker::PhantomData,
                            },
                        )
                    } else {
                        execute(
                            &mut self.architecture,
                            group,
                            index,
                            lease,
                            &hidden,
                            state,
                            &mut forward_context,
                            parallel,
                            executor,
                        )
                    }
                    .map_err(LayerwiseRuntimeError::Architecture);
                    hidden = agree_layered_local(
                        computed,
                        hook,
                        LayeredLocalPhase::UnitExecution { group, index },
                        executor,
                    )?;
                    let executed = (|| {
                        hook.after_unit(group, index, &mut hidden, &mut forward_context, executor)
                            .map_err(LayerwiseRuntimeError::Architecture)?;
                        let mut state_values = Vec::new();
                        for state_ordinal in
                            <A as LayeredArchitecture<B, S2>>::retained_state_ordinals(
                                &self.architecture,
                                group,
                                index,
                                ordinal,
                            )
                        {
                            state_values.extend(
                                state
                                    .retained_values(
                                        state_ordinal,
                                        address.with_index(state_ordinal),
                                    )
                                    .map_err(LayerwiseRuntimeError::State)?,
                            );
                        }
                        let context_values =
                            <A as LayeredArchitecture<B, S2>>::retained_context_values(
                                &self.architecture,
                                &forward_context,
                                group,
                                index,
                            );
                        policy
                            .complete(&hidden, state_values.into_iter(), context_values)
                            .map_err(LayerwiseRuntimeError::Policy)?;
                        Ok(())
                    })();
                    agree_layered_local(
                        executed,
                        hook,
                        LayeredLocalPhase::UnitCompletion { group, index },
                        executor,
                    )?;
                }
            }
            let completed = (|| {
                hidden =
                    <A as ParallelLayeredArchitecture<B, S2>>::complete_execution_group_parallel(
                        &mut self.architecture,
                        group,
                        &hidden,
                        state,
                        &mut forward_context,
                        parallel,
                        executor,
                    )
                    .map_err(LayerwiseRuntimeError::Architecture)?;
                hook.after_group(group, &mut hidden, &mut forward_context, executor)
                    .map_err(LayerwiseRuntimeError::Architecture)?;

                if graph.groups().len() > 1 {
                    completions[group] =
                        Some(B::submit(executor, [&hidden]).map_err(|error| {
                            LayerwiseRuntimeError::Submission(error.to_string())
                        })?);
                }
                outputs[group] = (executes
                    || !<A as LayeredArchitecture<B, S2>>::group_transport(
                        &self.architecture,
                        group,
                    )
                    .request_optional
                    || group == graph.output())
                .then_some(hidden);
                Ok(())
            })();
            agree_layered_local(
                completed,
                hook,
                LayeredLocalPhase::GroupCompletion { group },
                executor,
            )?;
            schedule
                .ordered(group)
                .expect("started group can be ordered exactly once");
        }
        let finished = (|| {
            let hidden = outputs[graph.output()]
                .take()
                .expect("validated graph output completed");
            if let Some(completion) = &completions[graph.output()] {
                B::order_after(completion, context)
                    .map_err(|error| LayerwiseRuntimeError::Submission(error.to_string()))?;
            }
            let output = if hook.observes_activations() {
                <A as ParallelLayeredArchitecture<B, S2>>::finish_forward_parallel_observed(
                    &mut self.architecture,
                    &hidden,
                    state,
                    &forward_context,
                    parallel,
                    context,
                    &mut TraversalActivationObserver {
                        hook,
                        types: std::marker::PhantomData,
                    },
                )
            } else {
                <A as ParallelLayeredArchitecture<B, S2>>::finish_forward_parallel(
                    &mut self.architecture,
                    &hidden,
                    state,
                    &forward_context,
                    parallel,
                    context,
                )
            }
            .map_err(LayerwiseRuntimeError::Architecture)?;
            policy
                .finish(&output)
                .map_err(LayerwiseRuntimeError::Policy)?;
            Ok(output)
        })();
        let output = agree_layered_local(finished, hook, LayeredLocalPhase::Finish, context)?;
        Ok((output, forward_context))
    }
}

/// Indexed owned unit used by [`ResidentUnitWindow`].
pub struct ResidentUnitLease<U> {
    index: usize,
    unit: U,
}

impl<U> std::ops::Deref for ResidentUnitLease<U> {
    type Target = U;

    fn deref(&self) -> &Self::Target {
        &self.unit
    }
}

impl<U> std::ops::DerefMut for ResidentUnitLease<U> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.unit
    }
}

/// Minimal one-at-a-time unit window useful for conformance and resident storage.
/// Parameter traversal and cloning require all exclusive loans to have returned.
#[derive(Debug)]
pub struct ResidentUnitWindow<U> {
    units: Vec<Option<U>>,
}

impl<U: Clone> Clone for ResidentUnitWindow<U> {
    fn clone(&self) -> Self {
        assert!(
            self.units.iter().all(Option::is_some),
            "resident window cloning requires returned loans"
        );
        Self {
            units: self.units.clone(),
        }
    }
}

impl<T: 'static, U: Parameterized<T>> Parameterized<T> for ResidentUnitWindow<U> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: oi_kit_inference_nn::ParameterVisitor<'a, T>,
    {
        for unit in &self.units {
            unit.as_ref()
                .expect("resident parameter traversal requires returned loans")
                .visit_parameters(visitor);
        }
    }
    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: oi_kit_inference_nn::ParameterVisitorMut<'a, T>,
    {
        for unit in &mut self.units {
            unit.as_mut()
                .expect("resident parameter traversal requires returned loans")
                .visit_parameters_mut(visitor);
        }
    }
    fn set_trainable(&mut self, trainable: bool) {
        for unit in &mut self.units {
            unit.as_mut()
                .expect("resident parameter traversal requires returned loans")
                .set_trainable(trainable);
        }
    }
}

impl<U> ResidentUnitWindow<U> {
    /// Creates a window over an ordered set of already populated units.
    pub fn new(units: Vec<U>) -> Self {
        Self {
            units: units.into_iter().map(Some).collect(),
        }
    }

    /// Recovers the original units after all exclusive loans have returned.
    pub fn into_units(self) -> Result<Vec<U>, ResidentUnitWindowError> {
        self.units
            .into_iter()
            .enumerate()
            .map(|(index, unit)| unit.ok_or(ResidentUnitWindowError::AlreadyAcquired { index }))
            .collect()
    }
}

impl<B, U> LayerwisePolicy<B, U> for ResidentUnitWindow<U>
where
    B: NeuralBackend,
{
    type Lease = ResidentUnitLease<U>;
    type Error = ResidentUnitWindowError;

    fn permits_deferred_serial_groups(&self) -> bool {
        true
    }

    fn begin(
        &mut self,
        _initial: &B::Tensor,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn abort(
        &mut self,
        active: Option<(usize, crate::ExecutionUnitAddress, Self::Lease)>,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) {
        let Some((ordinal, _, lease)) = active else {
            return;
        };
        debug_assert_eq!(lease.index, ordinal);
        if let Some(slot) = self.units.get_mut(lease.index) {
            debug_assert!(slot.is_none());
            if slot.is_none() {
                *slot = Some(lease.unit);
            }
        }
    }

    fn acquire<E, F>(
        &mut self,
        index: usize,
        _address: crate::ExecutionUnitAddress,
        _build: F,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Lease, LayerwiseAcquireError<E, Self::Error>>
    where
        F: FnOnce(&<B::Tensor as oi_kit_inference_nn::Tensor>::Context) -> Result<U, E>,
    {
        let count = self.units.len();
        let unit = self
            .units
            .get_mut(index)
            .ok_or(ResidentUnitWindowError::UnknownUnit { index, count })
            .map_err(LayerwiseAcquireError::Policy)?
            .take()
            .ok_or(ResidentUnitWindowError::AlreadyAcquired { index })
            .map_err(LayerwiseAcquireError::Policy)?;
        Ok(ResidentUnitLease { index, unit })
    }

    fn complete<'a, StateValues, ContextValues>(
        &mut self,
        index: usize,
        _address: crate::ExecutionUnitAddress,
        lease: Self::Lease,
        _output: &'a B::Tensor,
        _state_values: StateValues,
        _context_values: ContextValues,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error>
    where
        B::Tensor: 'a,
        StateValues: Iterator<Item = &'a B::Tensor>,
        ContextValues: Iterator<Item = &'a B::Tensor>,
    {
        if lease.index != index {
            return Err(ResidentUnitWindowError::MismatchedUnit {
                expected: index,
                actual: lease.index,
            });
        }
        let slot = self
            .units
            .get_mut(index)
            .expect("acquired unit index remains in the window");
        if slot.replace(lease.unit).is_some() {
            return Err(ResidentUnitWindowError::AlreadyResident { index });
        }
        Ok(())
    }

    fn finish(
        &mut self,
        _output: &B::Tensor,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Invalid access to an owned resident-unit window.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum ResidentUnitWindowError {
    /// The requested unit is outside the ordered window.
    #[error("unit {index} is outside the {count}-unit window")]
    UnknownUnit {
        /// Requested index.
        index: usize,
        /// Window size.
        count: usize,
    },
    /// A unit was acquired twice without an intervening completion.
    #[error("unit {index} is already acquired")]
    AlreadyAcquired {
        /// Requested index.
        index: usize,
    },
    /// Completion returned a lease for the wrong unit.
    #[error("unit completion expected {expected}, received {actual}")]
    MismatchedUnit {
        /// Expected unit.
        expected: usize,
        /// Lease unit.
        actual: usize,
    },
    /// A completion attempted to overwrite a resident unit.
    #[error("unit {index} is already resident")]
    AlreadyResident {
        /// Conflicting index.
        index: usize,
    },
}
impl oi_kit_inference_nn::ClassifiedError for ResidentUnitWindowError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::AlreadyAcquired { .. } => BackendFailureKind::Busy,
            _ => BackendFailureKind::InvalidInput,
        }
    }
}

impl From<ResidentUnitWindowError> for oi_kit_inference_nn::Error {
    fn from(error: ResidentUnitWindowError) -> Self {
        Self::invalid_input_source(error)
    }
}

#[cfg(test)]
mod tests {
    use super::{ArchitectureGroupKind, LayeredPipelineSchedule, LayeredPipelineScheduleError};
    use crate::{ExecutionGraph, ExecutionGroupSpec, ExecutionScheduleError};

    fn pipeline_graph() -> ExecutionGraph {
        ExecutionGraph::new(
            vec![
                ExecutionGroupSpec::root("vision"),
                ExecutionGroupSpec::root("audio"),
                ExecutionGroupSpec::with_dependencies("projector", ["vision"]),
                ExecutionGroupSpec::with_dependencies("merge", ["projector", "audio"]),
                ExecutionGroupSpec::with_dependencies("decoder", ["merge"]),
                ExecutionGroupSpec::with_dependencies("prediction", ["decoder"]),
            ],
            "prediction",
        )
        .unwrap()
    }

    #[test]
    fn pipeline_schedule_owns_activity_propagation_and_ready_batches() {
        let graph = pipeline_graph();
        let contracts = [
            (ArchitectureGroupKind::VisionEncoder, true),
            (ArchitectureGroupKind::AudioEncoder, true),
            (ArchitectureGroupKind::Projector, false),
            (ArchitectureGroupKind::Merger, false),
            (ArchitectureGroupKind::Decoder, false),
            (ArchitectureGroupKind::Prediction, false),
        ];
        let mut queried = Vec::new();
        let mut schedule = LayeredPipelineSchedule::try_new(&graph, contracts, |group| {
            queried.push(group);
            Ok::<_, LayeredPipelineScheduleError>(group == 0)
        })
        .unwrap();

        assert_eq!(queried, [0, 1]);
        assert_eq!(schedule.activity(), [true, false, true, true, true, false]);
        assert_eq!(schedule.compatible_batch(|_, _| true), [0, 1]);
        schedule.started(0).unwrap();
        schedule.started(1).unwrap();
        schedule.ordered(0).unwrap();
        schedule.ordered(1).unwrap();
        assert_eq!(schedule.ready_groups().collect::<Vec<_>>(), [2]);
        for group in [2, 3, 4, 5] {
            schedule.started(group).unwrap();
            schedule.ordered(group).unwrap();
        }
        assert!(schedule.is_complete());
    }

    #[test]
    fn pipeline_schedule_rejects_kind_and_transition_drift() {
        let graph = pipeline_graph();
        let error = LayeredPipelineSchedule::try_new(
            &graph,
            [(ArchitectureGroupKind::Decoder, false)],
            |_| Ok::<_, LayeredPipelineScheduleError>(true),
        )
        .unwrap_err();
        assert_eq!(
            error,
            LayeredPipelineScheduleError::GroupContractCount {
                graph: 6,
                declared: 1,
            }
        );

        let contracts = [
            (ArchitectureGroupKind::VisionEncoder, true),
            (ArchitectureGroupKind::AudioEncoder, true),
            (ArchitectureGroupKind::Projector, false),
            (ArchitectureGroupKind::Merger, false),
            (ArchitectureGroupKind::Decoder, false),
            (ArchitectureGroupKind::Prediction, false),
        ];
        let mut schedule = LayeredPipelineSchedule::try_new(&graph, contracts, |_| {
            Ok::<_, LayeredPipelineScheduleError>(true)
        })
        .unwrap();
        assert_eq!(
            schedule.started(2),
            Err(LayeredPipelineScheduleError::Transition(
                ExecutionScheduleError::DependenciesPending { group: 2 }
            ))
        );
    }

    #[test]
    fn pipeline_schedule_consumes_declared_request_optionality() {
        let graph = ExecutionGraph::new(
            vec![
                ExecutionGroupSpec::root("mandatory_vision"),
                ExecutionGroupSpec::root("optional_audio"),
                ExecutionGroupSpec::with_dependencies(
                    "decoder",
                    ["mandatory_vision", "optional_audio"],
                ),
            ],
            "decoder",
        )
        .unwrap();
        let contracts = [
            (ArchitectureGroupKind::VisionEncoder, false),
            (ArchitectureGroupKind::AudioEncoder, true),
            (ArchitectureGroupKind::Decoder, false),
        ];
        let mut queried = Vec::new();
        let schedule = LayeredPipelineSchedule::try_new(&graph, contracts, |group| {
            queried.push(group);
            Ok::<_, LayeredPipelineScheduleError>(false)
        })
        .unwrap();

        assert_eq!(queried, [1]);
        assert_eq!(schedule.activity(), [true, false, true]);

        let invalid = [
            (ArchitectureGroupKind::VisionEncoder, false),
            (ArchitectureGroupKind::AudioEncoder, false),
            (ArchitectureGroupKind::Decoder, true),
        ];
        assert_eq!(
            LayeredPipelineSchedule::try_new(&graph, invalid, |_| {
                Ok::<_, LayeredPipelineScheduleError>(true)
            })
            .unwrap_err(),
            LayeredPipelineScheduleError::InvalidRequestOptionalGroup {
                group: 2,
                kind: ArchitectureGroupKind::Decoder,
            }
        );
    }
}
