//! Joint vision/target ownership and selection over the shared routed session driver.
use super::requirements::ParameterRequirements;
use super::*;
use crate::qwen4_exp::{
    conditional::{self, ConditionalKernel, ConditionalModel},
    media::MediaIngress,
};
use oi_kit_inference_runtime::{ReplicatedTextParameterOwner as Owner, ReplicatedTextRequirements};
fn invalid(e: impl std::fmt::Display) -> PreparationError {
    PreparationError::Contract(e.to_string())
}

/// Exact joint graph requirements, retaining the original target and projector sources.
#[derive(Clone)]
pub struct ConditionalExecutionPlan {
    plan: TargetExecutionPlan,
    ingress: MediaIngress,
}
/// Selected joint execution, without an alternate source or family dispatch in a backend.
#[derive(Clone)]
pub struct SelectedConditionalExecution {
    selected: SelectedTargetExecution,
    processor: crate::qwen4_exp::media::processor::SelectedMediaProcessor,
    ingress: MediaIngress,
}
impl ConditionalExecutionPlan {
    pub(super) fn into_parts(self) -> (TargetExecutionPlan, MediaIngress) {
        (self.plan, self.ingress)
    }
}
impl TargetExecutionPlan {
    /// Adds a retained optional vision group. Target unit identities, state slots,
    /// expert banks and row ownership are preserved; graph dependencies run vision first.
    pub fn with_vision(
        mut self,
        vision: PreparedVision,
    ) -> Result<ConditionalExecutionPlan, PreparationError> {
        let ingress = self.target.media_ingress(vision.clone()).map_err(invalid)?;
        let target_source: SharedCheckpointSource = Arc::new(PreparedCheckpointSource::retain(
            self.target.artifact.clone(),
            "qwen4_exp prepared owner",
            self.target
                .artifact
                .source_keys()
                .into_iter()
                .filter(|key| !key.starts_with("model.visual."))
                .collect(),
        )?);
        let source: SharedCheckpointSource = Arc::new(
            oi_kit_inference_checkpoint::store::CompositeCheckpointSource::new([
                target_source,
                vision.artifact().clone(),
            ])?,
        );
        let physical = super::requirements::physical_sources(source.as_ref())?;
        let blocks = (0..vision.config().layer_count())
            .map(|index| vision.block(index).map(|block| block.recipes().clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let requirements = joint_requirements(
            &self.requirements,
            &self.target.spec,
            vision.scopes(),
            vision.static_parameters().recipes(),
            &blocks,
            source.as_ref(),
            &physical,
            ingress.identity(),
        )?;
        self.requirements = requirements;
        self.target.artifact = source;
        self.capability = crate::capability::qwen4_exp_conditional(
            &self.target.spec,
            self.prediction
                .as_ref()
                .map(|(prediction, _)| &prediction.spec),
        )
        .map_err(invalid)?;
        Ok(ConditionalExecutionPlan {
            plan: self,
            ingress,
        })
    }
}
/// Shared header/bound graph authoring. This accepts metadata, never payload authority.
#[allow(clippy::too_many_arguments)]
pub(super) fn joint_requirements<C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized>(
    target: &crate::routed_text::RoutedTextRequirements,
    spec: &TargetSpec,
    vision_scope: &crate::qwen::vision::Declaration,
    vision_static: &BTreeMap<String, DerivedWeightRecipe>,
    vision_blocks: &[BTreeMap<String, DerivedWeightRecipe>],
    source: &C,
    physical: &BTreeMap<String, oi_kit_inference_runtime::ReplicatedTextPhysicalSource>,
    media_identity: &str,
) -> Result<crate::routed_text::RoutedTextRequirements, PreparationError> {
    let definition = conditional::definition(&spec.definition()?, vision_scope)?;
    let parameters = vision_scope;
    let mut declared = ParameterRequirements::new(source, physical);
    declared.declare(parameters, None, |name| {
        let owner = definition
            .parameters()
            .groups()
            .iter()
            .find(|group| group.members().iter().any(|member| member.target() == name))
            .ok_or_else(|| invalid(format!("vision slot {name} has no declared owner")))?
            .owner();
        match owner {
            oi_kit_inference_runtime::ParameterGroupOwner::StaticRole(role) => {
                Ok(Owner::StaticRole(role.clone()))
            }
            oi_kit_inference_runtime::ParameterGroupOwner::ExecutionUnit {
                group,
                global_unit,
                ..
            } => Ok(Owner::ExecutionUnit {
                group: group.as_str().into(),
                unit: *global_unit,
            }),
            _ => Err(invalid(format!(
                "vision slot {name} has incompatible ownership"
            ))),
        }
    })?;
    if vision_blocks.len() != vision_scope.layer_count() {
        return Err(invalid(
            "vision recipes do not match declared execution owners",
        ));
    }
    for (name, recipe) in vision_static
        .iter()
        .chain(vision_blocks.iter().flat_map(|block| block.iter()))
    {
        declared.add(name, recipe)?;
    }
    declared.validate_complete()?;
    let old = target.text();
    let graph = definition.parameters().graph().clone();
    let layout = definition.parameters().unit_layout().clone();
    let transport = (0..graph.groups().len())
        .map(|group| definition.group_transport(group).cloned().map_err(invalid))
        .collect::<Result<Vec<_>, _>>()?;
    let auxiliary_names = old
        .auxiliary_parameters()
        .iter()
        .map(|p| p.name())
        .collect::<BTreeSet<_>>();
    let mut recipes = old
        .derived_recipes()
        .iter()
        .filter(|(n, _)| !auxiliary_names.contains(n.as_str()))
        .map(|(n, r)| (n.clone(), r.clone()))
        .collect::<BTreeMap<_, _>>();
    let mut outputs = old
        .derived_recipe_outputs()
        .iter()
        .filter(|(n, _)| !auxiliary_names.contains(n.as_str()))
        .map(|(n, r)| (n.clone(), r.clone()))
        .collect::<BTreeMap<_, _>>();
    recipes.extend(declared.derived);
    outputs.extend(declared.outputs);
    let mut parameters = old.parameters().to_vec();
    parameters.extend(declared.parameters);
    let identity = oi_kit_inference_core::cache::derive_prompt_cache_architecture_fingerprint(
        "qwen4_exp.conditional.v2",
        [
            ("target", old.architecture_identity().to_owned()),
            ("media", media_identity.to_owned()),
        ],
    );
    let mut text = ReplicatedTextRequirements::new(
        identity,
        old.operators()
            .union(crate::operator_requirements::QWEN_VISION)
            .union(vision_scope.config().arithmetic_capabilities()),
        graph,
        layout,
        transport,
        definition.state_layout().clone(),
        old.state_access(),
        parameters,
    )
    .map_err(invalid)?
    .with_chunked_prefill(old.supports_chunked_prefill())
    .with_execution_topology(old.execution_topology().cloned())
    .with_grouped_operations(old.grouped_operations().to_vec())
    .with_derived_recipes_and_shared_sources(recipes, outputs, old.shared_source_keys().clone())
    .map_err(invalid)?
    .with_append_streams(old.append_streams().to_vec())
    .map_err(invalid)?;
    if let Some(dtype) = old.floating_state_source() {
        text = text.with_floating_state_source(dtype.clone());
    }
    if !old.auxiliary_parameters().is_empty() {
        text = text
            .with_auxiliary_parameters(
                old.auxiliary_parameters().to_vec(),
                old.derived_recipes()
                    .iter()
                    .filter(|(n, _)| auxiliary_names.contains(n.as_str()))
                    .map(|(n, r)| (n.clone(), r.clone()))
                    .collect(),
                old.derived_recipe_outputs()
                    .iter()
                    .filter(|(n, _)| auxiliary_names.contains(n.as_str()))
                    .map(|(n, r)| (n.clone(), r.clone()))
                    .collect(),
            )
            .map_err(invalid)?;
    }
    text = text
        .with_replicated_static_roles(old.replicated_static_roles().to_vec())
        .map_err(invalid)?
        .with_nonparameter_sources(old.nonparameter_sources().clone())
        .map_err(invalid)?;
    let mut requirements =
        crate::routed_text::RoutedTextRequirements::new(text, target.banks().clone(), source)
            .map_err(invalid)?;
    if let Some(rows) = target.row_lookups() {
        requirements = requirements
            .with_row_lookups(rows.clone())
            .map_err(invalid)?;
    }
    Ok(requirements)
}
impl ConditionalExecutionPlan {
    pub(super) fn bind_selected(
        self,
        selected: crate::routed_text::SelectedRoutedTextRealization,
        processor: crate::qwen4_exp::media::processor::SelectedMediaProcessor,
        prediction_state: Option<oi_kit_inference_runtime::SelectedStateRealization>,
    ) -> Result<SelectedConditionalExecution, TargetSelectionError> {
        Ok(SelectedConditionalExecution {
            selected: self.plan.bind_selected(selected, prediction_state)?,
            processor,
            ingress: self.ingress,
        })
    }

    /// Exact joint ordinary and bank requirements, including each encoder block.
    pub fn requirements(&self) -> &crate::routed_text::RoutedTextRequirements {
        self.plan.requirements()
    }
    /// Retained original-ID and media geometry policy.
    pub fn ingress(&self) -> &MediaIngress {
        &self.ingress
    }
    /// Exact independent prediction-state facts, when a prediction role was prepared.
    pub fn prediction_state_requirements(
        &self,
    ) -> Option<&oi_kit_inference_runtime::StateRealizationRequirements> {
        self.plan.prediction_state_requirements()
    }
    /// Processor requirements from retained visual artifacts and prepared-input policy.
    pub fn processor_requirements(
        &self,
    ) -> Result<
        oi_kit_inference_runtime::ProcessorExecutionRequirements,
        oi_kit_inference_runtime::ProcessorSelectionError,
    > {
        self.ingress.processor_requirements()
    }
    /// Selects every ordinary vision/target parameter using the same bounded policy.
    pub fn select(
        self,
        request: &crate::routed_text::RoutedTextSelectionRequest,
        mechanisms: &oi_kit_inference_runtime::BackendMechanismCapabilities,
        prediction: Option<&oi_kit_inference_runtime::StateMechanismCapabilities>,
        inputs: &oi_kit_inference_runtime::ProcessorSelectionRequest,
        media: &oi_kit_inference_runtime::MediaPrimitiveCapabilities,
    ) -> Result<SelectedConditionalExecution, TargetSelectionError> {
        let processor = self.ingress.select_processor(inputs, media)?;
        Ok(SelectedConditionalExecution {
            processor,
            selected: self.plan.select(request, mechanisms, prediction)?,
            ingress: self.ingress,
        })
    }
}
impl SelectedConditionalExecution {
    /// Independent predictor state retained by the joint conditional selection.
    pub fn prediction_state(&self) -> Option<&oi_kit_inference_runtime::SelectedStateRealization> {
        self.selected.prediction_state()
    }

    fn selected_vision_scopes(
        &self,
    ) -> Result<Arc<crate::qwen::vision::Declaration>, oi_kit_inference_nn::Error> {
        let mut vision = self.ingress.vision().config().clone();
        vision.linear_formats.clear();
        let text = self.selected.selected.text();
        for (name, format) in text.matrix_formats_for(text.requirements()) {
            if name.starts_with("model.visual.") {
                vision.linear_formats.insert(name, format);
            }
        }
        self.ingress
            .vision()
            .scopes()
            .with_formats(vision)
            .map(Arc::new)
    }

    /// Reports the admitted request's shared vision invocations using the retained
    /// checkpoint formats and actual execution-context mechanism facts. The explicit
    /// activation representation is a conditional assumption, not inferred binding
    /// state. Missing promotion/storage/retirement facts prevent physical admission.
    pub fn encoder_memory<B: oi_kit_inference_nn::NeuralBackend>(
        &self,
        input: &crate::qwen4_exp::media::AdmittedMediaInput<'_, B::Tensor>,
        element: oi_kit_inference_nn::TensorElementType,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<crate::qwen::vision::VisionMemoryReport, crate::qwen4_exp::media::MediaInputError>
    {
        input.validate_policy(self.ingress.admission_config())?;
        let grids = input
            .admission()
            .parts()
            .iter()
            .flat_map(|part| match part {
                crate::media_plan::QwenInputPartPlan::Media { ingress, .. } => {
                    ingress.patch_grid.as_slice()
                }
                _ => &[],
            })
            .copied()
            .collect::<Vec<_>>();
        Ok(self.selected_vision_scopes()?.memory_report(
            &grids,
            element,
            |invocation| B::mechanism_memory_in_context(invocation, context),
            |invocation| B::segmented_attention_memory(invocation, context),
        )?)
    }

    /// Describes whole-request rotary preparation using retained position geometry
    /// and selected native context facts, independently from optional encoder work.
    /// Logical payload descriptions do not admit native scratch or physical pools.
    pub fn request_rotary_memory<B: oi_kit_inference_nn::NeuralBackend>(
        &self,
        input: &crate::qwen4_exp::media::AdmittedMediaInput<'_, B::Tensor>,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<
        oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract,
        crate::qwen4_exp::media::MediaInputError,
    > {
        input.validate_policy(self.ingress.admission_config())?;
        let memory = B::mechanism_memory_in_context(&input.rotary_invocation()?, context)?;
        memory.validate()?;
        Ok(memory)
    }

    /// Retained source-independent processor and selected representation readiness.
    pub fn processor(&self) -> &crate::qwen4_exp::media::processor::SelectedMediaProcessor {
        &self.processor
    }
    /// Recipe/native materialization bounds for the combined ordinary graph.
    pub fn parameter_materialization_workspace(
        &self,
        mechanisms: &impl crate::PreparationMechanismProvider,
    ) -> Result<oi_kit_inference_core::ParameterMaterializationWorkspace, String> {
        self.selected
            .parameter_materialization_workspace(mechanisms)
    }
    /// Persistent state estimate; image/video transient workspaces are separate.
    pub fn capability_estimate(&self) -> &crate::capability::CapabilityEstimate {
        self.selected.capability_estimate()
    }
    /// Selected state, weights, grouped experts and exact row mechanisms.
    pub fn realization(&self) -> &crate::routed_text::SelectedRoutedTextRealization {
        self.selected.realization()
    }
    /// Constructs the joint architecture through the ordinary prepared routed handoff.
    pub fn prepare<B, S>(
        self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<
        (
            crate::routed_text::PreparedRoutedTextArchitecture<ConditionalModel<B>>,
            SharedCheckpointSource,
        ),
        PreparationError,
    >
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
        S: oi_kit_inference_runtime::LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>
            + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
    {
        self.prepare_with::<B, S, _>(context, |architecture| architecture)
    }

    /// Constructs the shared prepared-input adapter over the same selected modules,
    /// providers, source authority and retained processor selection.
    pub fn prepare_composite<B, S>(
        self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<
        (
            crate::routed_text::PreparedRoutedTextArchitecture<ConditionalModel<B>>,
            SharedCheckpointSource,
            crate::qwen4_exp::media::processor::SelectedMediaProcessor,
        ),
        PreparationError,
    >
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
        S: oi_kit_inference_runtime::LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>
            + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
    {
        let processor = self.processor.clone();
        let (prepared, source) = self.prepare_with::<B, S, _>(context, std::convert::identity)?;
        Ok((prepared, source, processor))
    }

    /// Constructs the shared routed composite handoff and invokes the ordinary
    /// family-neutral visitor. No artifact inspection or source reopening is needed.
    /// A retained prediction role requires the joint prediction driver and is
    /// rejected before construction starts by this target-only visitor.
    pub fn visit_composite<B, S, V>(
        self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        visitor: V,
    ) -> Result<V::Output, crate::prepared_execution::PreparedExecutionError<V::Error>>
    where
        B: oi_kit_inference_core::SubmissionBackend<
                Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
            > + oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone
            + 'static,
        S: oi_kit_inference_runtime::LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>
            + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
        V: crate::replicated_text::CompositeTextArchitectureVisitor<
            B,
            S,
            crate::SelectedRoutedBank,
            crate::replicated_text::CompositeTextRequirements,
            crate::replicated_text::RoutedCompositeRequirements,
        >,
{
        use crate::prepared_execution::PreparedExecutionError;
        if self.selected.prediction_state().is_some() {
            return Err(PreparedExecutionError::UnavailablePrediction);
        }
        let requirements = self.selected.plan.requirements.clone();
        let selected = self.selected.realization().clone();
        let processor_requirements = self
            .ingress
            .processor_requirements()
            .map_err(|error| PreparedExecutionError::Architecture(error.to_string()))?;
        let admission = self.ingress.admission_config().clone();
        let (prepared, source, processor) = self
            .prepare_composite::<B, S>(context)
            .map_err(|error| PreparedExecutionError::Architecture(error.to_string()))?;
        let prepared = crate::replicated_text::prepare_routed_composite_handoff(
            prepared,
            requirements,
            &selected,
            processor.realization().clone(),
            processor_requirements,
            admission,
        )
        .map_err(PreparedExecutionError::Architecture)?;
        let mechanisms = visitor.session_mechanisms(source.clone());
        let (session, facts) =
            oi_kit_inference_runtime::executable_binding::routed_session::construct_selected_routed_composite_session(
                &visitor, prepared, mechanisms, Default::default(), source, &[],
            )?;
        let executable =
            oi_kit_inference_runtime::executable_binding::routed_session::bind_routed_composite(
                &visitor, session, facts,
            );
        Ok(
            oi_kit_inference_runtime::executable_binding::install_text_route::<
                V::BoundCompositeRouted<_>,
                _,
                _,
            >(executable),
        )
    }

    /// Constructs the conditional target and independent predictor from one retained
    /// joint selection. The target receives primary authority while its shared bank
    /// provider retains the complete declared target/prediction parameter view.
    pub fn visit_composite_prediction<B, S, V>(
        self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        visitor: V,
        binding: crate::prepared_execution::RetainedPredictionBinding,
    ) -> Result<V::Output, crate::prepared_execution::PreparedExecutionError<V::Error>>
    where
        B: oi_kit_inference_core::SubmissionBackend<
                Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
            > + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + oi_kit_inference_nn::BlockwiseAttentionBackend
            + oi_kit_inference_nn::HyperNeuralBackend
            + Clone
            + 'static,
        S: oi_kit_inference_runtime::LayerRuntimeState<B>
            + oi_kit_inference_runtime::PredictionModelState<
                B,
                LayerState: oi_kit_inference_runtime::RuntimeAppendStreams<B>,
            >,
        <S as oi_kit_inference_runtime::LayerRuntimeState<B>>::LayerState:
            oi_kit_inference_nn::AttentionCache<B::Tensor>
                + oi_kit_inference_runtime::RuntimeStateComponents<B>
                + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
        V: crate::replicated_text::CompositeTextArchitectureVisitor<
                B,
                S,
                crate::SelectedRoutedBank,
                crate::replicated_text::CompositeTextRequirements,
                crate::replicated_text::RoutedCompositeRequirements,
            > + oi_kit_inference_runtime::executable_binding::routed_session::RetainedCompositePrediction<
                B,
                S,
                crate::SelectedRoutedBank,
                Published = V::Output,
            >,
{
        use crate::prepared_execution::PreparedExecutionError;
        if self.selected.prediction_state().is_none() {
            return Err(PreparedExecutionError::PredictionSourceMismatch);
        }
        let requirements = self.selected.plan.requirements.clone();
        let selected = self.selected.realization().clone();
        let processor_requirements = self
            .ingress
            .processor_requirements()
            .map_err(|error| PreparedExecutionError::Architecture(error.to_string()))?;
        let admission = self.ingress.admission_config().clone();
        let provider_source = oi_kit_inference_runtime::restrict_checkpoint_handoff(
            requirements.text(),
            self.selected.plan.target.artifact.clone(),
            oi_kit_inference_runtime::SourceHandoffScope::Complete,
        )
        .map_err(|handoff| PreparedExecutionError::Architecture(handoff.to_string()))?;
        let prediction = self
            .selected
            .prepare_prediction_weights::<B>(context)
            .and_then(|weights| weights.with_discovery_binding(&binding).map_err(invalid))
            .map_err(|error| PreparedExecutionError::Architecture(error.to_string()))?;
        let (prepared, target_source, processor) = self
            .prepare_composite::<B, S>(context)
            .map_err(|error| PreparedExecutionError::Architecture(error.to_string()))?;
        let prepared = crate::replicated_text::prepare_routed_composite_handoff(
            prepared,
            requirements,
            &selected,
            processor.realization().clone(),
            processor_requirements,
            admission,
        )
        .map_err(PreparedExecutionError::Architecture)?;
        oi_kit_inference_runtime::executable_binding::routed_session::construct_retained_composite_prediction(
            visitor,
            prepared,
            prediction,
            target_source,
            provider_source,
            binding.into_facts(),
        )
    }

    fn prepare_with<B, S, A>(
        self,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
        adapt: impl Fn(ConditionalModel<B>) -> A,
    ) -> Result<
        (
            crate::routed_text::PreparedRoutedTextArchitecture<A>,
            SharedCheckpointSource,
        ),
        PreparationError,
    >
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
        S: oi_kit_inference_runtime::LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>
            + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
        A: oi_kit_inference_runtime::LayeredArchitecture<B, S, Error = oi_kit_inference_nn::Error>
            + oi_kit_inference_runtime::RoutedLayeredArchitecture<B, S>,
        A::StaticModules: Clone,
    {
        let vision = self.selected_vision_scopes()?;
        let SelectedTargetExecution { plan, selected, .. } = self.selected;
        crate::routed_text::validate_selected_routed_handoff(&plan.requirements, &selected)
            .map_err(invalid)?;
        let execution_source = oi_kit_inference_runtime::restrict_checkpoint_handoff(
            plan.requirements.text(),
            plan.target.artifact.clone(),
            oi_kit_inference_runtime::SourceHandoffScope::Primary,
        )
        .map_err(|handoff| invalid(handoff.to_string()))?;
        let source_vision = self.ingress.vision().scopes().clone();
        let spec = plan
            .target
            .bind_spec(plan.target.selected_spec(&selected)?)?;
        let source_architecture = selected
            .text()
            .uses_weight_transform()
            .then(|| {
                ConditionalKernel::<B>::new(
                    plan.target.bound_spec()?,
                    self.ingress.clone(),
                    source_vision,
                    context,
                )?
                .into_model()
            })
            .transpose()?;
        let architecture =
            ConditionalKernel::<B>::new(spec, self.ingress, vision, context)?.into_model()?;
        let identity = architecture.kernel().state_fingerprint();
        let prepared = crate::routed_text::prepare_routed_architecture_handoff::<B, S, _>(
            adapt(architecture),
            source_architecture.map(adapt),
            plan.requirements,
            selected,
            (!plan.row_sources.entries().is_empty()).then_some(plan.row_sources),
            plan.capability,
            "qwen4_exp".into(),
            identity,
            context,
        )
        .map_err(invalid)?;
        Ok((prepared, execution_source))
    }
}
