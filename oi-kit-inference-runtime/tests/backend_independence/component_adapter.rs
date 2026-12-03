use super::*;
use oi_kit_inference_runtime::LayerRuntimeState;
use oi_kit_inference_runtime::{
    ArchitectureStatePartitionPlan, ComponentAdapter, ComponentDefinition,
    ComponentDefinitionError, ComponentEquations, ComponentKernel, ComponentUnit,
    StatelessComponentState,
};

#[derive(Debug, thiserror::Error)]
enum Failure {
    #[error(transparent)]
    Neural(#[from] oi_kit_inference_nn::Error),
    #[error(transparent)]
    Preparation(#[from] oi_kit_inference_runtime::ComponentPreparationError),
    #[error(transparent)]
    Definition(#[from] ComponentDefinitionError),
    #[error("injected equation failure")]
    Equation,
}

impl oi_kit_inference_nn::ClassifiedError for Failure {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Neural(e) => e.kind(),
            Self::Preparation(e) => e.failure_kind(),
            Self::Definition(_) => BackendFailureKind::InvalidInput,
            Self::Equation => BackendFailureKind::Other,
        }
    }
}

struct Kernel {
    pinned: Option<FakeModule>,
}
impl ComponentKernel<FakeBackend> for Kernel {
    type Input<'a> = (&'a FakeTensor, bool);
    type Unit = FakeUnit;
    type ForwardContext = bool;
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Failure;

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Failure> {
        Ok(oi_kit_inference_runtime::ModelStateIdentity::new(
            "component-fixture",
            "component",
            "fixed",
            1,
            state.global_layer_offset(),
            0,
            topology,
        )
        .unwrap())
    }
    fn build_unit(&self, address: ExecutionUnitAddress, _: &()) -> Result<FakeUnit, Failure> {
        Ok(FakeUnit {
            marker: (address.group() * 10 + address.index()) as i32,
        })
    }

    fn executes_group(&self, group: usize, extended: &bool) -> bool {
        group == 0 || *extended
    }

    fn retained_values<'a>(
        &'a self,
        _: &'a bool,
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}
impl oi_kit_inference_runtime::ComponentPinnedResources<FakeBackend> for Kernel {
    type Modules = Option<FakeModule>;
    fn pinned_modules(&self) -> &Self::Modules {
        &self.pinned
    }
    fn pinned_modules_mut(&mut self) -> &mut Self::Modules {
        &mut self.pinned
    }
    fn visit_pinned<V: StaticParameterVisitor<FakeBackend>>(
        &self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if let Some(module) = &self.pinned {
            visitor.visit("readout", module)?;
        }
        Ok(())
    }
    fn visit_pinned_mut<V: StaticParameterVisitorMut<FakeBackend>>(
        &mut self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if let Some(module) = &mut self.pinned {
            visitor.visit_mut("readout", module)?;
        }
        Ok(())
    }
}
impl ComponentEquations<FakeBackend, StatelessComponentState> for Kernel {
    fn observation_hooks(&self) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(true, true, true)
    }
    fn begin_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut StatelessComponentState,
        context: &(),
        observer: &mut O,
    ) -> Result<LayeredForwardState<FakeTensor, bool>, Failure>
    where
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> + ?Sized,
    {
        let mut forward = self.begin(input, state, context)?;
        forward.hidden = oi_kit_inference_runtime::observe_and_intervene(
            observer,
            "fixture.input",
            &forward.hidden,
        )?;
        Ok(forward)
    }
    fn execute_observed<O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut FakeUnit,
        hidden: &FakeTensor,
        state: &mut StatelessComponentState,
        forward: &mut bool,
        context: &(),
        observer: &mut O,
    ) -> Result<FakeTensor, Failure>
    where
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> + ?Sized,
    {
        let output = self.execute(address, unit, hidden, state, forward, context)?;
        oi_kit_inference_runtime::observe_and_intervene(observer, "fixture.internal", &output)
    }
    fn finish_observed<O>(
        &mut self,
        hidden: &FakeTensor,
        state: &mut StatelessComponentState,
        forward: &bool,
        context: &(),
        observer: &mut O,
    ) -> Result<FakeTensor, Failure>
    where
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> + ?Sized,
    {
        let output = self.finish(hidden, state, forward, context)?;
        oi_kit_inference_runtime::observe_and_intervene(observer, "fixture.readout", &output)
    }
    fn begin<'a>(
        &mut self,
        (input, extended): Self::Input<'a>,
        _: &mut StatelessComponentState,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, bool>, Failure> {
        Ok(LayeredForwardState {
            hidden: input.clone(),
            context: extended,
        })
    }
    fn begin_group(
        &mut self,
        _: usize,
        initial: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut StatelessComponentState,
        _: &mut bool,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        Ok(dependencies.only().unwrap_or(initial).clone())
    }
    fn execute(
        &mut self,
        _address: ExecutionUnitAddress,
        unit: &mut FakeUnit,
        hidden: &FakeTensor,
        _: &mut StatelessComponentState,
        _: &mut bool,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        let mut output = hidden.clone();
        output.0.push(unit.marker);
        Ok(output)
    }
    fn finish(
        &mut self,
        hidden: &FakeTensor,
        _: &mut StatelessComponentState,
        _: &bool,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        let mut output = hidden.clone();
        if let Some(module) = &self.pinned {
            output.0.extend_from_slice(&module.weight.0);
        }
        Ok(output)
    }
}

impl oi_kit_inference_runtime::ParallelComponentKernel<FakeBackend, StatelessComponentState>
    for Kernel
{
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut StatelessComponentState,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, bool>, Failure> {
        self.begin(input, state, context)
    }
    fn execute_parallel(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut FakeUnit,
        hidden: &FakeTensor,
        state: &mut StatelessComponentState,
        forward: &mut bool,
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Failure> {
        self.execute(address, unit, hidden, state, forward, context)
    }
}

fn definition(pinned: bool) -> ComponentDefinition {
    let graph = ExecutionGraph::new(
        vec![
            ExecutionGroupSpec::root("first"),
            ExecutionGroupSpec::with_dependencies("second", ["first"]),
        ],
        "second",
    )
    .unwrap();
    let layout = ExecutionUnitLayout::new(&graph, [1, 1]).unwrap();
    let groups = if pinned {
        vec![oi_kit_inference_runtime::ParameterGroupSpec::new(
            "readout",
            oi_kit_inference_runtime::ParameterRole::Replicated,
            [oi_kit_inference_runtime::ParameterMemberSpec::new(
                "weight",
                [1],
                oi_kit_inference_runtime::MemberSharding::Replicated,
            )],
        )
        .unwrap()]
    } else {
        vec![]
    };
    let owned = groups.iter().cloned().map(|group| {
        oi_kit_inference_runtime::OwnedParameterGroupSpec::new(
            oi_kit_inference_runtime::ParameterGroupOwner::static_any_of(["readout", "embedding"]),
            group,
        )
    });
    let parameters = ArchitectureParameterDescription::from_owned(&graph, &layout, owned).unwrap();
    let transport = ArchitectureGroupTransport {
        placement: ArchitectureGroupPlacement::Pipeline,
        kind: ArchitectureGroupKind::Projector,
        first_owner_static_roles: vec![],
        last_owner_static_roles: vec![],
        merge_destination: oi_kit_inference_runtime::ArchitectureMergeDestination::LastOwner,
        parallel_subgroup: None,
        request_optional: false,
    };

    ComponentDefinition::new(
        "fixture",
        parameters,
        vec![
            ComponentUnit {
                path: "first".into(),
                state: 0..0,
            },
            ComponentUnit {
                path: "second".into(),
                state: 0..0,
            },
        ],
        vec![transport.clone(), transport],
        "first",
        vec![],
        StatelessComponentState::state_layout().unwrap(),
        ArchitectureStatePartitionPlan::new([]),
    )
    .unwrap()
}
fn adapter() -> ComponentAdapter<ComponentDefinition, Kernel> {
    ComponentAdapter::new(definition(false), Kernel { pinned: None }).unwrap()
}

#[test]
fn component_adapter_uses_ordinary_residency_and_operation_activity() {
    let mut resident = ResidentRuntime::new(adapter(), &()).unwrap();
    let mut bounded = LayerwiseRuntime::new(adapter(), RecordingPolicy::bounded(2));
    let input = FakeTensor(vec![7]);
    let mut state = StatelessComponentState::new().unwrap();
    for extended in [false, true, false] {
        let actual = bounded
            .forward((&input, extended), &mut state, &())
            .unwrap();
        let expected = resident
            .forward((&input, extended), &mut state, &())
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.0, if extended { vec![7, 0, 10] } else { vec![7, 0] });
    }
    let prototype = definition(false);
    let graph = prototype.parameters().graph();
    let shared_layout = ExecutionUnitLayout::new(graph, [1, 2]).unwrap();
    let weights = oi_kit_inference_runtime::ParameterGroupSpec::new(
        "shared",
        oi_kit_inference_runtime::ParameterRole::Replicated,
        [oi_kit_inference_runtime::ParameterMemberSpec::new(
            "shared.weight",
            [1, 64],
            oi_kit_inference_runtime::MemberSharding::Replicated,
        )],
    )
    .unwrap();
    let parameters = ArchitectureParameterDescription::new(
        graph,
        &shared_layout,
        [weights.clone()],
        [oi_kit_inference_runtime::OwnedParameterGroupSpec::new(
            oi_kit_inference_runtime::ParameterGroupOwner::execution_unit_consumers(
                shared_layout.group_id(1).unwrap().clone(),
                1,
                [0, 1],
            ),
            weights,
        )],
    )
    .unwrap();
    let shared_definition = ComponentDefinition::new(
        "shared-fixture",
        parameters,
        ["first", "second.0", "shared"]
            .map(|path| ComponentUnit {
                path: path.into(),
                state: 0..0,
            })
            .to_vec(),
        vec![
            prototype.group_transport(0).unwrap().clone(),
            prototype.group_transport(1).unwrap().clone(),
        ],
        "first",
        vec![],
        prototype.state_layout().clone(),
        ArchitectureStatePartitionPlan::new([]),
    )
    .unwrap();
    let shared_definition = shared_definition
        .with_unit_parameter_paths()
        .unwrap()
        .map_unit_observation_boundaries(|address, original| {
            if address.group() != 1 {
                return original.clone();
            }
            if address.index() == 0 {
                oi_kit_inference_runtime::UnitObservationBoundaries::new(
                    Some("shared.input".into()),
                    None,
                )
            } else {
                oi_kit_inference_runtime::UnitObservationBoundaries::new(
                    None,
                    Some("shared.output".into()),
                )
            }
        })
        .unwrap();
    let shared_definition = std::sync::Arc::new(shared_definition);
    struct SharedObservation(Vec<String>);
    impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> for SharedObservation {
        fn observe(&mut self, path: &str, _: &FakeTensor) -> Result<(), Failure> {
            self.0.push(path.into());
            Ok(())
        }
    }
    let mut observed = LayerwiseRuntime::new(
        ComponentAdapter::new(shared_definition.clone(), Kernel { pinned: None }).unwrap(),
        RecordingPolicy::bounded(shared_layout.len()),
    );
    let mut observer = SharedObservation(vec![]);
    assert_eq!(
        observed
            .forward_with_observer((&input, true), &mut state, &(), &mut observer)
            .unwrap()
            .0,
        [7, 0, 11, 11]
    );
    assert_eq!(
        observer
            .0
            .iter()
            .filter(|path| path.starts_with("shared."))
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["shared.input", "shared.output"]
    );
    let mut shared = ResidentRuntime::new(
        ComponentAdapter::new(shared_definition, Kernel { pinned: None }).unwrap(),
        &(),
    )
    .unwrap();
    for extended in [true, false, true] {
        let output = shared.forward((&input, extended), &mut state, &()).unwrap();
        assert_eq!(
            output.0,
            if extended {
                vec![7, 0, 11, 11]
            } else {
                vec![7, 0]
            }
        );
    }
    shared.units_mut()[1][0].marker = 29;
    assert_eq!(
        shared.forward((&input, true), &mut state, &()).unwrap().0,
        [7, 0, 29, 29]
    );
    let declaration = shared.architecture().definition().clone();
    let child = declaration
        .project_groups(
            "shared-child",
            ExecutionGraph::chain(["second"]).unwrap(),
            std::iter::empty::<String>(),
        )
        .unwrap();
    let mut resident_child = ResidentRuntime::new(
        ComponentAdapter::new(child.clone(), Kernel { pinned: None }).unwrap(),
        &(),
    )
    .unwrap();
    assert_eq!(
        resident_child
            .forward((&input, true), &mut state, &())
            .unwrap()
            .0,
        [7, 1, 1]
    );
    let mut child = LayerwiseRuntime::new(
        ComponentAdapter::new(child, Kernel { pinned: None }).unwrap(),
        RecordingPolicy::bounded(2),
    );
    let mut child_observer = SharedObservation(vec![]);
    assert_eq!(
        child
            .forward_with_observer((&input, true), &mut state, &(), &mut child_observer)
            .unwrap()
            .0,
        [7, 1, 1]
    );
    assert_eq!(
        child_observer
            .0
            .iter()
            .filter(|path| path.starts_with("shared."))
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["shared.input", "shared.output"]
    );
    // Topology admission and low-level construction retain sparse global IDs.
    let prototype = definition(false);
    let graph = prototype.parameters().graph();
    let complete = ExecutionUnitLayout::new(graph, [4, 8]).unwrap();
    let addresses = [complete.address(3).unwrap(), complete.address(11).unwrap()];
    let sparse = complete.select(addresses).unwrap();
    let parameters = ArchitectureParameterDescription::new(graph, &sparse, [], []).unwrap();
    let declaration = ComponentDefinition::new(
        "sparse-fixture",
        parameters,
        vec![
            prototype.unit(0, 0).unwrap().clone(),
            prototype.unit(1, 0).unwrap().clone(),
        ],
        vec![
            prototype.group_transport(0).unwrap().clone(),
            prototype.group_transport(1).unwrap().clone(),
        ],
        "first",
        vec![],
        prototype.state_layout().clone(),
        ArchitectureStatePartitionPlan::new([]),
    )
    .unwrap();
    let hidden = FakeTensor(vec![7, 3, 17]);
    let mut resident = ResidentRuntime::new(
        ComponentAdapter::new(declaration.clone(), Kernel { pinned: None }).unwrap(),
        &(),
    )
    .unwrap();
    let mut sparse_runtime = LayerwiseRuntime::new(
        ComponentAdapter::new(declaration, Kernel { pinned: None }).unwrap(),
        RecordingPolicy::bounded(2),
    );
    for _ in 0..2 {
        assert_eq!(
            resident.forward((&input, true), &mut state, &()).unwrap(),
            hidden
        );
        assert_eq!(
            sparse_runtime
                .forward((&input, true), &mut state, &())
                .unwrap(),
            hidden
        );
        assert_eq!(
            sparse_runtime
                .forward_parallel((&input, true), &mut state, &(), &())
                .unwrap(),
            hidden
        );
    }
}

#[test]
fn component_logical_observation_boundaries_span_independently_leased_operations() {
    use oi_kit_inference_runtime::UnitObservationBoundaries;
    struct Observer {
        seen: Vec<(String, FakeTensor)>,
        fail: Option<&'static str>,
    }
    impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> for Observer {
        fn observe(&mut self, path: &str, value: &FakeTensor) -> Result<(), Failure> {
            self.seen.push((path.into(), value.clone()));
            if self.fail == Some(path) {
                Err(Failure::Equation)
            } else {
                Ok(())
            }
        }
        fn intervene(&mut self, path: &str, _: &FakeTensor) -> Result<Option<FakeTensor>, Failure> {
            Ok(match path {
                "logical.input" => Some(FakeTensor(vec![9])),
                "logical.output" => Some(FakeTensor(vec![99])),
                _ => None,
            })
        }
    }
    let split = |kernel_owned| {
        definition(false)
            .map_unit_observation_boundaries(|address, _| {
                let paths = if address.group() == 0 {
                    UnitObservationBoundaries::new(Some("logical.input".into()), None)
                } else {
                    UnitObservationBoundaries::new(None, Some("logical.output".into()))
                };
                if kernel_owned {
                    paths.with_kernel_ownership()
                } else {
                    paths
                }
            })
            .and_then(|definition| {
                let state = definition.state_layout().clone();
                definition.with_state_layout(state)
            })
            .unwrap()
    };
    let check = |seen: &[(String, FakeTensor)]| {
        let logical = seen
            .iter()
            .filter(|(path, _)| path.starts_with("logical."))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            logical,
            [
                ("logical.input".into(), FakeTensor(vec![1])),
                ("logical.output".into(), FakeTensor(vec![9, 0, 10]))
            ]
        );
        assert!(!seen.iter().any(|(path, _)| matches!(
            path.as_str(),
            "first.input" | "first.output" | "second.input" | "second.output"
        )));
    };
    let component =
        |kernel_owned| ComponentAdapter::new(split(kernel_owned), Kernel { pinned: None }).unwrap();
    let architecture = component(false);
    let units = [(0, 0), (1, 0)]
        .into_iter()
        .map(|(group, index)| architecture.build_unit(group, index, &()).unwrap())
        .collect();
    let mut resident = LayerwiseRuntime::new(
        architecture,
        oi_kit_inference_runtime::ResidentUnitWindow::new(units),
    );
    let mut state = StatelessComponentState::new().unwrap();
    let mut observer = Observer {
        seen: vec![],
        fail: None,
    };
    assert_eq!(
        resident
            .forward_with_observer((&FakeTensor(vec![1]), true), &mut state, &(), &mut observer)
            .unwrap(),
        FakeTensor(vec![99])
    );
    check(&observer.seen);
    for parallel in [false, true] {
        let mut runtime = LayerwiseRuntime::new(component(parallel), RecordingPolicy::bounded(2));
        let mut observer = Observer {
            seen: vec![],
            fail: None,
        };
        let input = FakeTensor(vec![1]);
        let output = if parallel {
            runtime.forward_parallel_with_unit_executor_and_observer(
                (&input, true),
                &mut state,
                &(),
                &(),
                |a, g, i, u, h, s, f, p, c| a.forward_unit_parallel(g, i, u, h, s, f, p, c),
                &mut observer,
            )
        } else {
            runtime.forward_with_observer((&input, true), &mut state, &(), &mut observer)
        }
        .unwrap();
        assert_eq!(output, FakeTensor(vec![99]));
        check(&observer.seen);
        assert!(!runtime.policy().forward_active);
    }
    let mut runtime = LayerwiseRuntime::new(component(false), RecordingPolicy::bounded(2));
    for path in ["logical.input", "logical.output"] {
        let mut observer = Observer {
            seen: vec![],
            fail: Some(path),
        };
        assert!(runtime
            .forward_with_observer((&FakeTensor(vec![1]), true), &mut state, &(), &mut observer)
            .is_err());
        assert!(!runtime.policy().forward_active);
    }
    assert_eq!(runtime.policy().aborts, 2);
    let mut observer = Observer {
        seen: vec![],
        fail: None,
    };
    assert_eq!(
        runtime
            .forward_with_observer((&FakeTensor(vec![1]), true), &mut state, &(), &mut observer)
            .unwrap(),
        FakeTensor(vec![99])
    );
    check(&observer.seen);
}

#[test]
fn component_pinned_resources_follow_canonical_roles_and_parameter_replacement() {
    struct Replace;
    impl StaticParameterVisitorMut<FakeBackend> for Replace {
        type Error = Infallible;
        fn visit_mut<M: Parameterized<FakeTensor>>(
            &mut self,
            _role: &str,
            module: &mut M,
        ) -> Result<(), Infallible> {
            struct Slot;
            impl<'a> ParameterVisitorMut<'a, FakeTensor> for Slot {
                fn visit_mut(
                    &mut self,
                    _: oi_kit_inference_nn::ParameterMetadata,
                    value: &'a mut FakeTensor,
                ) {
                    *value = FakeTensor(vec![42]);
                }
            }
            module.visit_parameters_mut(&mut Slot);
            Ok(())
        }
    }
    let declaration = definition(true);
    let kernel = || Kernel {
        pinned: Some(FakeModule {
            weight: FakeTensor(vec![5]),
        }),
    };
    let mut component =
        ComponentAdapter::with_pinned_resources::<FakeBackend>(declaration, kernel()).unwrap();
    component.visit_static_parameters_mut(&mut Replace).unwrap();
    let input = FakeTensor(vec![7]);
    let mut state = StatelessComponentState::new().unwrap();
    let mut bounded = LayerwiseRuntime::new(component, RecordingPolicy::bounded(2));
    assert_eq!(
        bounded.forward((&input, true), &mut state, &()).unwrap().0,
        [7, 0, 10, 42]
    );
}

// A mutable fixture uses global invocation addresses and independently sliced carry.
struct CarryKernel {
    offset: usize,
    has_ingress: bool,
    slots: Option<std::collections::BTreeMap<usize, Option<usize>>>,
}
impl CarryKernel {
    fn new(offset: usize, has_ingress: bool) -> Self {
        Self {
            offset,
            has_ingress,
            slots: None,
        }
    }
}
type CarryState = DeviceState<FakeBackend, RetainedOrdinalLayerState>;
impl ComponentKernel<FakeBackend> for CarryKernel {
    type Input<'a> = &'a FakeTensor;
    type Unit = FakeUnit;
    type ForwardContext = ();
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Failure;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Failure> {
        Kernel { pinned: None }.state_identity(state, topology)
    }
    fn prediction_target_placeholder_shape(&self, _: &()) -> Result<Option<Vec<i32>>, Failure> {
        Ok(Some(vec![1]))
    }
    fn build_unit(&self, address: ExecutionUnitAddress, _: &()) -> Result<FakeUnit, Failure> {
        Ok(FakeUnit {
            marker: address.index() as i32,
        })
    }

    fn executes_group(&self, _: usize, _: &()) -> bool {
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
impl ComponentEquations<FakeBackend, CarryState> for CarryKernel {
    fn begin(
        &mut self,
        input: &FakeTensor,
        _: &mut CarryState,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, ()>, Failure> {
        Ok(LayeredForwardState {
            hidden: input.clone(),
            context: (),
        })
    }
    fn begin_group(
        &mut self,
        _: usize,
        input: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut CarryState,
        _: &mut (),
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        Ok(dependencies.only().unwrap_or(input).clone())
    }
    fn execute(
        &mut self,
        address: ExecutionUnitAddress,
        _: &mut FakeUnit,
        hidden: &FakeTensor,
        state: &mut CarryState,
        _: &mut (),
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        if self.has_ingress && address.group() == 0 {
            return Ok(hidden.clone());
        }
        let slot = self
            .slots
            .as_ref()
            .map_or(Some(address.index()), |slots| slots[&address.index()]);
        let Some(slot) = slot else {
            return Ok(hidden.clone());
        };
        let carry = state.layer(slot - self.offset).unwrap();
        carry.0 .0[0] += 1;
        let mut output = hidden.clone();
        output.0.push(carry.0 .0[0]);
        Ok(output)
    }
}

impl oi_kit_inference_runtime::ParallelComponentKernel<FakeBackend, CarryState> for CarryKernel {
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut CarryState,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, ()>, Failure> {
        self.begin(input, state, context)
    }
    fn begin_group_parallel(
        &mut self,
        group: usize,
        input: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        state: &mut CarryState,
        forward: &mut (),
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Failure> {
        // A collective-wave ingress advances carry only after graph validation.
        state.layer(0).unwrap().0 .0[0] += 1;
        self.begin_group(group, input, dependencies, state, forward, context)
    }
    fn execute_parallel(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut FakeUnit,
        hidden: &FakeTensor,
        state: &mut CarryState,
        forward: &mut (),
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Failure> {
        self.execute(address, unit, hidden, state, forward, context)
    }
}
impl oi_kit_inference_runtime::PartitionComponentKernel<FakeBackend, CarryState> for CarryKernel {
    type Boundary = NoAuxiliaryBoundarySchema;
    fn boundary_schema(&self) -> Result<Self::Boundary, Failure> {
        Ok(NoAuxiliaryBoundarySchema::new(1))
    }
    fn begin_partition(
        &mut self,
        input: LayeredPartitionInput<'_, FakeTensor, NoAuxiliaryBoundary>,
        _: Option<&FakeTensor>,
        state: &mut CarryState,
        selected: oi_kit_inference_runtime::ComponentPartitionContext<'_, FakeBackend>,
    ) -> Result<LayeredForwardState<FakeTensor, ()>, Failure> {
        let hidden = match input {
            LayeredPartitionInput::Tokens(input) => input.clone(),
            LayeredPartitionInput::Hidden { hidden, .. } => hidden,
        };
        self.begin(&hidden, state, selected.native)
    }
    fn finish_partition(
        &mut self,
        hidden: &FakeTensor,
        _: &mut CarryState,
        _: &(),
        owns_output: bool,
        _: Option<&()>,
        _: &(),
    ) -> Result<LayeredPartitionOutput<FakeTensor, NoAuxiliaryBoundary>, Failure> {
        Ok(if owns_output {
            LayeredPartitionOutput::Final {
                output: hidden.clone(),
                retained: None,
            }
        } else {
            LayeredPartitionOutput::Boundary {
                hidden: hidden.clone(),
                auxiliary: NoAuxiliaryBoundary,
            }
        })
    }
}

fn carry_definition(indices: &[usize]) -> ComponentDefinition {
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root("carry")], "carry").unwrap();
    let complete = ExecutionUnitLayout::new(&graph, [indices.last().unwrap() + 1]).unwrap();
    let units = complete
        .select(
            indices
                .iter()
                .map(|&index| complete.address(index).unwrap()),
        )
        .unwrap();
    let parameters = ArchitectureParameterDescription::new(&graph, &units, [], []).unwrap();
    let policy = LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 8).unwrap();
    let state =
        StateLayout::new(LayerSchedule::new(indices.len(), vec![policy; indices.len()]).unwrap())
            .unwrap();
    ComponentDefinition::new(
        "carry",
        parameters,
        indices
            .iter()
            .enumerate()
            .map(|(position, index)| ComponentUnit {
                path: format!("carry.{index}"),
                state: position..position + 1,
            })
            .collect(),
        vec![ArchitectureGroupTransport {
            placement: ArchitectureGroupPlacement::Pipeline,
            kind: ArchitectureGroupKind::Recurrent,
            first_owner_static_roles: vec![],
            last_owner_static_roles: vec![],
            merge_destination: ArchitectureMergeDestination::LastOwner,
            parallel_subgroup: None,
            request_optional: false,
        }],
        "carry",
        vec![],
        state,
        ArchitectureStatePartitionPlan::new([
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::group_units(
                0,
                0..indices.len(),
            ),
        ]),
    )
    .unwrap()
}
fn carry_state(layout: StateLayout) -> CarryState {
    DeviceState::create(layout, |_, _| {
        Ok::<_, Infallible>(RetainedOrdinalLayerState(FakeTensor(vec![0])))
    })
    .unwrap()
}

impl oi_kit_inference_runtime::PipelineComponentKernel<FakeBackend, CarryState> for CarryKernel {
    fn input_dimensions(&self, _: &Self::Input<'_>) -> Result<(i32, i32), Failure> {
        Ok((1, 1))
    }
    fn begin_pipeline<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        incoming: Option<(FakeTensor, NoAuxiliaryBoundary)>,
        state: &mut CarryState,
        selected: oi_kit_inference_runtime::ComponentPartitionContext<'_, FakeBackend>,
        _: &mut O,
    ) -> Result<LayeredForwardState<FakeTensor, ()>, Failure>
    where
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Failure> + ?Sized,
    {
        let input = match incoming {
            Some((hidden, auxiliary)) => LayeredPartitionInput::Hidden { hidden, auxiliary },
            None => LayeredPartitionInput::Tokens(input),
        };
        oi_kit_inference_runtime::PartitionComponentKernel::begin_partition(
            self, input, None, state, selected,
        )
    }
    fn output_width(&self) -> i32 {
        1
    }
    fn tensor_vocabulary_sharded(&self) -> bool {
        false
    }
}

#[test]
fn component_invocation_state_ownership_skips_interleaved_stateless_units() {
    {
        let offset = 7;
        let base = carry_definition(&[0, 1]);
        let graph = base.parameters().graph();
        let complete = ExecutionUnitLayout::new(graph, [offset + 7]).unwrap();
        let layout = complete
            .select((offset..offset + 7).map(|index| complete.address(index).unwrap()))
            .unwrap();
        let units = (0..7)
            .map(|index| ComponentUnit {
                path: format!("operation.{}", offset + index),
                state: match index {
                    1 => 0..1,
                    4 => 1..2,
                    _ => 0..0,
                },
            })
            .collect::<Vec<_>>();
        let make = |units: Vec<ComponentUnit>, state: StateLayout, plan| {
            ComponentDefinition::new(
                "interleaved",
                ArchitectureParameterDescription::new(graph, &layout, [], []).unwrap(),
                units,
                vec![base.group_transport(0).unwrap().clone()],
                "carry",
                vec![],
                state,
                plan,
            )
        };
        let owners = |shared: bool| {
            ArchitectureStatePartitionPlan::new(
                std::iter::once(
                    oi_kit_inference_runtime::ArchitectureStatePartitionRule::invocation(
                        layout.address(1).unwrap(),
                        0..1,
                    ),
                )
                .chain((!shared).then(|| {
                    oi_kit_inference_runtime::ArchitectureStatePartitionRule::invocation(
                        layout.address(4).unwrap(),
                        1..2,
                    )
                })),
            )
        };
        let definition = make(units.clone(), base.state_layout().clone(), owners(false))
            .unwrap()
            .project_groups("interleaved", graph.clone(), std::iter::empty::<String>())
            .unwrap();
        let kernel = |start, shared| {
            let mut kernel = CarryKernel::new(start, false);
            kernel.slots = Some(
                (0..7)
                    .map(|index| {
                        (
                            offset + index,
                            match index {
                                1 => Some(0),
                                4 => Some(if shared { 0 } else { 1 }),
                                _ => None,
                            },
                        )
                    })
                    .collect(),
            );
            kernel
        };
        let adapter = || ComponentAdapter::new(definition.clone(), kernel(0, false)).unwrap();
        let mut resident = ResidentRuntime::new(adapter(), &()).unwrap();
        let mut full_state = carry_state(definition.state_layout().clone());
        let mut stages = [
            offset..offset + 3,
            offset + 3..offset + 6,
            offset + 6..offset + 7,
        ]
        .map(|range| {
            let partition = ArchitecturePartition::from_description(
                definition.parameters(),
                [("carry", range.clone())],
                PartitionOwnership::new(
                    range.start == offset,
                    range.end == offset + 7,
                    std::iter::empty::<String>(),
                )
                .unwrap(),
                definition.state_layout(),
                definition.state_partition_plan(),
                (),
                NoAuxiliaryBoundarySchema::new(1),
            )
            .unwrap();
            let start = partition
                .state()
                .map_or(0, |state| state.global_layer_offset());
            let state = partition
                .state()
                .map_or_else(CarryState::stateless, |state| {
                    carry_state(state.layout().clone())
                });
            if range.start == offset + 6 {
                assert!(state.optional_layout().is_none());
            }
            let component =
                ComponentAdapter::new(definition.clone(), kernel(start, false)).unwrap();
            let policy = oi_kit_inference_runtime::ResidentUnitWindow::new(
                partition
                    .units()
                    .map(|address| {
                        component
                            .build_unit(address.group(), address.index(), &())
                            .unwrap()
                    })
                    .collect(),
            );
            let runtime = component
                .into_partition_runtime::<FakeBackend, CarryState, _, _, _>(policy, &partition)
                .unwrap();
            (runtime, state, range.start == offset)
        });
        for step in 1..=6 {
            let input = FakeTensor(vec![9]);
            let expected = resident.forward(&input, &mut full_state, &()).unwrap();
            let mut hidden = input.clone();
            for (runtime, state, input_owner) in &mut stages {
                let ingress = if *input_owner {
                    LayeredPartitionInput::Tokens(&input)
                } else {
                    LayeredPartitionInput::Hidden {
                        hidden,
                        auxiliary: NoAuxiliaryBoundary,
                    }
                };
                let parallel = (step % 2 == 0).then_some(&());
                let output = runtime
                    .forward_with_preparation(state, parallel, &(), |adapter, state, expected| {
                        adapter.begin_prepared_partition(
                            ingress,
                            None,
                            state,
                            expected,
                            parallel,
                            &(),
                        )
                    })
                    .unwrap();
                hidden = match output {
                    LayeredPartitionOutput::Boundary { hidden, .. } => hidden,
                    LayeredPartitionOutput::Final { output, .. } => output,
                };
            }
            assert_eq!(hidden, expected);
            assert_eq!(hidden, FakeTensor(vec![9, step, step]));
        }
        let mut shared_units = units.clone();
        shared_units[4].state = 0..1;
        let shared = make(
            shared_units,
            base.state_layout().slice(0..1).unwrap(),
            owners(true),
        )
        .unwrap();
        let mut runtime = ResidentRuntime::new(
            ComponentAdapter::new(shared.clone(), kernel(0, true)).unwrap(),
            &(),
        )
        .unwrap();
        let mut state = carry_state(shared.state_layout().clone());
        for step in 1..=3 {
            assert_eq!(
                runtime
                    .forward(&FakeTensor(vec![9]), &mut state, &())
                    .unwrap(),
                FakeTensor(vec![9, step * 2 - 1, step * 2])
            );
        }
    }
}

#[test]
fn component_stage_accepts_stateless_ingress_and_retains_later_group_carry() {
    let offset = 7;
    let base = carry_definition(&[0, 1, 2]);
    let source = ComponentAdapter::new(base.clone(), CarryKernel::new(0, false)).unwrap();
    let graph = ExecutionGraph::new(
        vec![
            ExecutionGroupSpec::root("ingress"),
            ExecutionGroupSpec::with_dependencies("carry", ["ingress"]),
        ],
        "carry",
    )
    .unwrap();
    let complete = ExecutionUnitLayout::new(&graph, [offset + 1, offset + 3]).unwrap();
    let layout = complete
        .select(
            std::iter::once(complete.address(offset).unwrap())
                .chain((0..3).map(|index| complete.address(offset + 1 + offset + index).unwrap())),
        )
        .unwrap();
    let parameters = ArchitectureParameterDescription::new(&graph, &layout, [], []).unwrap();
    let mut units = vec![ComponentUnit {
        path: "ingress".into(),
        state: 0..0,
    }];
    units.extend((0..3).map(|index| base.unit(0, index).unwrap().clone()));
    let definition = ComponentDefinition::new(
        "staged-carry",
        parameters,
        units,
        vec![source.group_transport(0), source.group_transport(0)],
        "carry",
        vec![],
        base.state_layout().clone(),
        ArchitectureStatePartitionPlan::new([
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::group_units(1, 0..3),
        ]),
    )
    .unwrap();
    let adapter =
        ComponentAdapter::new(definition.clone(), CarryKernel::new(offset, true)).unwrap();
    let partition = ArchitecturePartition::from_architecture::<FakeBackend, CarryState, _, _>(
        &adapter,
        [
            ("ingress", offset..offset + 1),
            ("carry", offset..offset + 3),
        ],
        PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        definition.parameters(),
    )
    .unwrap();
    let mut state = carry_state(partition.state().unwrap().layout().clone());
    let mut runtime = adapter
        .into_partition_runtime(RecordingPolicy::bounded(4), &partition)
        .unwrap();
    for step in 1..=6 {
        let input = FakeTensor(vec![9]);
        let output = runtime
            .forward_with_preparation(&mut state, None, &(), |adapter, state, expected| {
                if step % 2 == 0 {
                    // A boundary resumes the stateful group even when this rank
                    // also owns an earlier stateless ingress group.
                    let local = RuntimeState::<FakeBackend>::layout(state).clone();
                    oi_kit_inference_runtime::PartitionedLayeredArchitecture::begin_partition(
                        adapter,
                        LayeredPartitionInput::Hidden {
                            hidden: input.clone(),
                            auxiliary: NoAuxiliaryBoundary,
                        },
                        None,
                        state,
                        &local,
                        0,
                        &(),
                    )
                } else {
                    oi_kit_inference_runtime::PipelinePartitionArchitecture::begin_pipeline_partition(
                        adapter,
                        &input,
                        None,
                        state,
                        expected,
                        0,
                        None,
                        &(),
                        &mut oi_kit_inference_runtime::inspection::NoopObserver,
                    )
                }
            })
            .unwrap();
        let LayeredPartitionOutput::Final { output, .. } = output else {
            panic!("stage owns output")
        };
        assert_eq!(output, FakeTensor(vec![9, step, step, step]));
    }
}

// Group closure contributes to dependencies while its captured target remains a
// separate retained value for a later readout. A failed closure aborts the pass.
struct CaptureKernel {
    fail_completion: bool,
}
impl ComponentKernel<FakeBackend> for CaptureKernel {
    type Input<'a> = &'a FakeTensor;
    type Unit = FakeUnit;
    type ForwardContext = Option<FakeTensor>;
    type RetainedContextValues<'a> = std::option::Iter<'a, FakeTensor>;
    type Error = Failure;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Failure> {
        Kernel { pinned: None }.state_identity(state, topology)
    }
    fn build_unit(&self, address: ExecutionUnitAddress, _: &()) -> Result<FakeUnit, Failure> {
        Ok(FakeUnit {
            marker: (address.group() * 10 + address.index()) as i32,
        })
    }
    fn executes_group(&self, _: usize, _: &Self::ForwardContext) -> bool {
        true
    }
    fn prediction_target_capture(forward: &Self::ForwardContext) -> Option<&FakeTensor> {
        forward.as_ref()
    }
    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        forward.iter()
    }
}
impl ComponentEquations<FakeBackend, StatelessComponentState> for CaptureKernel {
    fn begin(
        &mut self,
        input: &FakeTensor,
        _: &mut StatelessComponentState,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Failure> {
        Ok(LayeredForwardState {
            hidden: input.clone(),
            context: None,
        })
    }
    fn begin_group(
        &mut self,
        _: usize,
        initial: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut StatelessComponentState,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        Ok(dependencies.only().unwrap_or(initial).clone())
    }
    fn execute(
        &mut self,
        _: ExecutionUnitAddress,
        unit: &mut FakeUnit,
        hidden: &FakeTensor,
        _: &mut StatelessComponentState,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        let mut output = hidden.clone();
        output.0.push(unit.marker);
        Ok(output)
    }
    fn complete_group(
        &mut self,
        group: usize,
        hidden: &FakeTensor,
        _: &mut StatelessComponentState,
        forward: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        if group == 0 {
            *forward = Some(hidden.clone());
        }
        if self.fail_completion && group == 1 {
            return Err(Failure::Equation);
        }
        let mut output = hidden.clone();
        output.0.push(100 + group as i32);
        Ok(output)
    }
    fn finish(
        &mut self,
        hidden: &FakeTensor,
        _: &mut StatelessComponentState,
        forward: &Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Failure> {
        let mut output = hidden.clone();
        output.0.extend_from_slice(
            &Self::prediction_target_capture(forward)
                .ok_or(Failure::Equation)?
                .0,
        );
        Ok(output)
    }
}

#[test]
fn component_group_completion_preserves_dependencies_capture_and_retry() {
    let component = |fail_completion| {
        ComponentAdapter::new(definition(false), CaptureKernel { fail_completion }).unwrap()
    };
    let input = FakeTensor(vec![7]);
    let mut state = StatelessComponentState::new().unwrap();
    let mut resident = ResidentRuntime::new(component(false), &()).unwrap();
    let mut bounded = LayerwiseRuntime::new(component(true), RecordingPolicy::bounded(2));
    assert!(bounded.forward(&input, &mut state, &()).is_err());
    assert_eq!(bounded.policy().aborts, 1);
    assert!(!bounded.policy().forward_active);
    bounded.architecture_mut().kernel_mut().fail_completion = false;
    let expected = resident.forward(&input, &mut state, &()).unwrap();
    assert_eq!(expected.0, [7, 0, 100, 10, 101, 7, 0]);
    assert_eq!(bounded.forward(&input, &mut state, &()).unwrap(), expected);
}
