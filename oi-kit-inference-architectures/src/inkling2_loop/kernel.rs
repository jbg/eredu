//! Looped text equations over shared component-owned resources.

use std::{collections::BTreeMap, sync::Arc};

use oi_kit_inference_checkpoint::store::TensorSelection;
use oi_kit_inference_core::{
    cache::PromptCacheTopology, residency::parameter_binding::WeightBinding,
};
use oi_kit_inference_nn::{
    publish_parameter_replacements, Error, GroupSelection, GroupSelectionOperator,
    GroupedGatedProductOperator, GroupedNeuralBackend, Index, LinearSpec, NeuralBackend, Parameter,
    ParameterMetadata, ParameterSpec, ParameterVisitor, ParameterVisitorMut, Parameterized, Tensor,
};
use oi_kit_inference_runtime::{
    ComponentAdapter, ComponentDefinition, ComponentEquations, ComponentKernel,
    ComponentPinnedResources, ExecutionUnitAddress, ExpertPass, KernelParameterModules,
    LayerRuntimeState, LayeredForwardState, LocalComponentPolicy, ModelStateIdentity,
    ParameterMemberSpec, ParameterProvider, ParameterStorageId, PartitionState, PreparedComponent,
    PreparedLocalComponent, PreparedParameterUnit, RoutedBankId, RoutedComponentKernel,
    RoutedExpertRequest, StaticParameterVisitor, StaticParameterVisitorMut, TextComponentKernel,
};

use crate::decoder::LayeredInput;

use super::{artifact::DecoderLayout, DecoderChunk, PreparedDecoder, PreparedExpertBank, Text};

#[path = "image_session.rs"]
mod image;
pub(super) use image::{image_config, vision_normalization};
#[path = "pipeline_kernel.rs"]
mod pipeline;
pub(crate) use image::{composite_requirements, prepare_composite};
pub(crate) use pipeline::prepare_selected_partition;
pub use pipeline::PreparedInkling2PipelineStage;

/// Text component executed by the shared layerwise driver.
pub type TextComponent<T> =
    ComponentAdapter<Arc<ComponentDefinition>, TextKernel<T>, KernelParameterModules>;

/// Portable Inkling 2 equations and their prepared parameter slots.
pub struct TextKernel<T: Tensor> {
    text: Text,
    layout: DecoderLayout,
    independent_experts: bool,
    fingerprint: String,
    layers: usize,
    partition_state: PartitionState,
    tensor_rank: usize,
    tensor_size: usize,
    pub(super) local_experts: usize,
    pipeline: Option<pipeline::Stage>,
    pinned: Pinned<T>,
    image: Option<image::ImageConfig>,
    vision_slots: Vec<Slot>,
    image_encoder: Option<image::ImageEncoder<T>>,
    units: BTreeMap<usize, Vec<Slot>>,
}

#[derive(Clone, Parameterized)]
#[parameterized(tensor = "T")]
/// Pinned ingress and readout parameters.
pub struct Pinned<T: 'static> {
    embedding: Option<BoundParameters<T>>,
    output: Option<BoundParameters<T>>,
    loop_messages: Option<BoundParameters<T>>,
    vision: Option<BoundParameters<T>>,
}

/// Visit operators bound to one physical set of decoder parameters.
pub struct DecoderOperators<B: GroupedNeuralBackend> {
    attention: super::DecoderAttention<B>,
    router: B::Selector,
    routing: oi_kit_inference_runtime::FixedShapeRegion<B::Tensor>,
    resident_bank: Option<B::GatedProductGroups>,
}

struct Slot {
    key: String,
    shape: Vec<i32>,
    packed: Option<LinearSpec>,
    storage_layout: oi_kit_inference_nn::ParameterStorageLayout,
}

/// One separately leased set of immutable decoder parameters.
#[derive(Clone)]
pub struct BoundParameters<T> {
    parameters: BTreeMap<String, Parameter<T>>,
    layout: DecoderLayout,
}

impl<T: Tensor> BoundParameters<T> {
    fn new<B: NeuralBackend<Tensor = T>>(
        slots: &[Slot],
        layout: DecoderLayout,
        context: &T::Context,
    ) -> Result<Self, Error> {
        let placeholder = T::unloaded_f32(&[1], context)?;
        let parameters = slots
            .iter()
            .map(|slot| {
                if let Some(spec) = &slot.packed {
                    let operator = B::linear(spec.clone(), context)?;
                    let mut weight = LinearParameter {
                        key: &slot.key,
                        value: None,
                    };
                    operator.visit_parameters(&mut weight);
                    let value = weight.value.ok_or_else(|| {
                        Error::backend(format!("packed parameter slot {} is absent", slot.key))
                    })?;
                    let scalar = value
                        .reshape(&[-1], context)?
                        .index(&[Index::Range(0, 1)], context)?;
                    let value = scalar.broadcast_to(&slot.shape, context)?;
                    let binding = if slot.key == spec.weight.id.as_str() {
                        let mut weight = spec.weight.clone();
                        weight.linear_row_layout = spec.format.row_layout();
                        weight.nvfp4_outer_factor = spec.format.nvfp4_outer_factor();
                        weight
                    } else {
                        let mut companion = spec
                            .format
                            .scale()
                            .into_iter()
                            .chain(spec.format.global_scale())
                            .find(|p| p.id.as_str() == slot.key)
                            .cloned()
                            .ok_or_else(|| Error::backend("missing packed companion"))?;
                        companion.linear_companion_of = Some(spec.weight.id.clone());
                        companion
                    };
                    return Ok((slot.key.clone(), Parameter::new(binding, value)));
                }
                let mut spec =
                    ParameterSpec::trainable(slot.key.clone()).map_err(Error::backend_source)?;
                spec.storage_layout = slot.storage_layout;
                let value = placeholder.broadcast_to(&slot.shape, context)?;
                Ok((slot.key.clone(), Parameter::new(spec, value)))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self { parameters, layout })
    }

    fn get(&self, name: &str) -> Result<&T, Error> {
        let key = self.layout.parameter_key(name)?;
        self.get_target(key.as_ref())
    }

    fn get_target(&self, key: &str) -> Result<&T, Error> {
        self.parameters
            .get(key)
            .map(Parameter::as_ref)
            .ok_or_else(|| {
                Error::backend(format!("Inkling 2 decoder parameter {key} is not bound"))
            })
    }

    fn select(
        &self,
        name: &str,
        selection: TensorSelection,
        context: &T::Context,
    ) -> Result<T, Error> {
        let tensor = self.get(name)?;
        match selection {
            TensorSelection::Full => Ok(tensor.clone()),
            TensorSelection::Range {
                axis: 0,
                start,
                end,
            } => {
                let start = i32::try_from(start).map_err(Error::backend_source)?;
                let end = i32::try_from(end).map_err(Error::backend_source)?;
                tensor.index(&[Index::Range(start, end)], context)
            }
            _ => Err(Error::backend(
                "invalid Inkling 2 bound parameter selection",
            )),
        }
    }
}

struct LinearParameter<'a, T> {
    key: &'a str,
    value: Option<T>,
}

impl<'a, T: Tensor> ParameterVisitor<'a, T> for LinearParameter<'_, T> {
    fn visit(&mut self, metadata: ParameterMetadata, value: &'a T) {
        if metadata.id.as_str() == self.key {
            self.value = Some(value.clone());
        }
    }
}

impl<T: 'static> Parameterized<T> for BoundParameters<T> {
    fn visit_parameters<'a, V: ParameterVisitor<'a, T>>(&'a self, visitor: &mut V) {
        for parameter in self.parameters.values() {
            parameter.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V: ParameterVisitorMut<'a, T>>(&'a mut self, visitor: &mut V) {
        for parameter in self.parameters.values_mut() {
            parameter.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        for parameter in self.parameters.values_mut() {
            parameter.set_trainable(trainable);
        }
    }
}

impl PreparedDecoder {
    /// Prepares the local text adapter with complete expert banks.
    pub fn prepare_resident_text<B: GroupedNeuralBackend>(
        &self,
        architecture_fingerprint: String,
        policy: LocalComponentPolicy,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PreparedLocalComponent<TextComponent<B::Tensor>>, Error> {
        let component = self.prepare_component()?;
        self.build_local_text::<B>(component, false, architecture_fingerprint, policy, context)
    }
}

impl PreparedDecoder {
    /// Prepares ordinary weights and an independent bank for the provider-backed local driver.
    pub fn prepare_cached_text<B: GroupedNeuralBackend>(
        &self,
        architecture_fingerprint: String,
        policy: LocalComponentPolicy,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        (
            PreparedLocalComponent<TextComponent<B::Tensor>>,
            PreparedExpertBank,
        ),
        Error,
    > {
        let component = self.prepare_non_expert_component()?;
        let bank = self.prepare_expert_bank()?;
        let local =
            self.build_local_text::<B>(component, true, architecture_fingerprint, policy, context)?;
        Ok((local, bank))
    }

    fn build_local_text<B: GroupedNeuralBackend>(
        &self,
        component: PreparedComponent<Arc<ComponentDefinition>>,
        independent_experts: bool,
        architecture_fingerprint: String,
        policy: LocalComponentPolicy,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PreparedLocalComponent<TextComponent<B::Tensor>>, Error> {
        let kernel = TextKernel::from_component::<B>(
            &self.text,
            self.layout,
            &component,
            independent_experts,
            architecture_fingerprint,
            context,
        )?;
        let adapter =
            ComponentAdapter::with_pinned_resources::<B>(component.declaration().clone(), kernel)?;
        PreparedLocalComponent::new(adapter, component, policy)
    }
}

impl<T: Tensor> TextKernel<T> {
    fn from_component<B: NeuralBackend<Tensor = T>>(
        text: &Text,
        layout: DecoderLayout,
        component: &PreparedComponent<Arc<ComponentDefinition>>,
        independent_experts: bool,
        architecture_fingerprint: String,
        context: &T::Context,
    ) -> Result<TextKernel<T>, Error> {
        let definition = component.declaration().clone();
        let members = definition.parameters().members_by_target();
        let pinned = |name: &str| {
            component
                .pinned_bindings()
                .get(&ParameterStorageId::StaticRole(name.into()))
                .map(|bindings| {
                    BoundParameters::new::<B>(
                        &slots(bindings, &members, component.local_layout())?,
                        layout,
                        context,
                    )
                })
                .transpose()
        };
        let vision_slots = component
            .pinned_bindings()
            .get(&ParameterStorageId::StaticRole("vision".into()))
            .map(|bindings| slots(bindings, &members, component.local_layout()))
            .transpose()?
            .unwrap_or_default();
        let mut projection_rows = std::collections::BTreeSet::new();
        if text.arithmetic == super::DecoderArithmetic::Bfloat16 {
            for block in 0..text.num_hidden_layers {
                for suffix in super::attention::ROW_PROJECTIONS {
                    let name = format!("model.llm.layers.{block}.{suffix}");
                    projection_rows.insert(layout.parameter_key(&name)?.into_owned());
                }
            }
        }
        let units = component
            .addressed_unit_bindings()
            .map(|(address, bindings)| {
                let mut slots = slots(bindings, &members, component.local_layout())?;
                for slot in &mut slots {
                    if slot.packed.is_none() && projection_rows.contains(&slot.key) {
                        slot.storage_layout =
                            oi_kit_inference_nn::ParameterStorageLayout::ProjectionRows;
                    }
                }
                Ok((address.index(), slots))
            })
            .collect::<Result<_, Error>>()?;
        Ok(TextKernel {
            text: text.clone(),
            layout,
            independent_experts,
            fingerprint: architecture_fingerprint,
            layers: definition.parameters().unit_layout().len(),
            partition_state: PartitionState::new(definition.state_layout().clone(), 0)
                .map_err(Error::backend_source)?,
            pipeline: None,
            tensor_rank: 0,
            tensor_size: 1,
            local_experts: text.n_routed_experts,
            pinned: Pinned {
                embedding: pinned("embedding")?,
                output: pinned("output")?,
                loop_messages: pinned("loop_messages")?,
                vision: pinned("vision")?,
            },
            units,
            image: None,
            image_encoder: None,
            vision_slots,
        })
    }
}

pub(crate) fn prepare_routed_text<B, S>(
    inspection: &oi_kit_inference_core::ArtifactInspection<
        crate::processor_plan::ArtifactArchitecturePlan,
    >,
    selected: crate::SelectedRoutedTextRealization,
    source: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<crate::routed_text::PreparedRoutedTextArchitecture<TextComponent<B::Tensor>>, String>
where
    B: GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    let (text, layout) = inspection
        .architecture_plan()
        .inkling2_decoder_geometry()
        .ok_or("missing admitted Inkling 2 decoder geometry")?;
    let expected =
        crate::routed_text_requirements(inspection).map_err(|error| error.to_string())?;
    oi_kit_inference_runtime::validate_checkpoint_handoff(
        expected.text(),
        source.as_ref(),
        oi_kit_inference_runtime::SourceHandoffScope::Primary,
    )
    .map_err(|error| error.to_string())?;
    let definition = crate::replicated_text::executable_component(selected.text())?;
    let independent = matches!(
        selected.bank_residency(),
        oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(_)
    );
    let component = super::component::prepare_decoder_component(definition, source)
        .map_err(|error| error.to_string())?;
    let identity = crate::inkling2_loop::prompt_cache_fingerprint(text);
    let kernel = TextKernel::from_component::<B>(
        text,
        layout,
        &component,
        independent,
        identity.clone(),
        context,
    )
    .map_err(|error| error.to_string())?;
    let adapter =
        ComponentAdapter::with_pinned_resources::<B>(component.declaration().clone(), kernel)
            .map_err(|error| error.to_string())?;
    let capability = crate::capability::inkling2_loop(text).map_err(|error| error.to_string())?;
    crate::routed_text::prepare_routed_architecture_handoff::<B, S, _>(
        adapter,
        None,
        expected,
        selected,
        None,
        capability,
        inspection.configuration().effective_model_type().to_owned(),
        identity,
        context,
    )
}

fn slots(
    bindings: &[WeightBinding],
    members: &BTreeMap<&str, &ParameterMemberSpec>,
    local: Option<&oi_kit_inference_runtime::LocalModelLayout>,
) -> Result<Vec<Slot>, Error> {
    bindings
        .iter()
        .map(|binding| {
            let key = binding.logical_target().unwrap_or(binding.name());
            let member = members.get(key).ok_or_else(|| {
                Error::backend(format!("Inkling 2 has no parameter declaration for {key}"))
            })?;
            let shape = local
                .and_then(|local| local.tensor(key))
                .map_or_else(|| member.global_shape(), |tensor| tensor.local_shape())
                .iter()
                .map(|&dimension| i32::try_from(dimension).map_err(Error::backend_source))
                .collect::<Result<Vec<_>, _>>()?;
            let primary = member
                .linear_companion_of()
                .and_then(|owner| members.get(owner.as_str()))
                .copied()
                .unwrap_or(member);
            let packed = primary
                .logical_linear_format()
                .map(|format| {
                    let (block, bytes) = match format.encoding() {
                        oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                            ggml_type, ..
                        } => ggml_type.block_and_bytes().map_err(Error::backend_source)?,
                        oi_kit_inference_checkpoint::LinearFormat::NvFp4 => {
                            return Ok(LinearSpec {
                                input: 16,
                                output: format.row_layout().partitions() as i32,
                                weight: ParameterSpec::trainable(primary.target())
                                    .map_err(Error::backend_source)?,
                                bias: None,
                                format: format.clone(),
                            });
                        }
                        _ => {
                            return Err(Error::backend(format!(
                                "unsupported encoded parameter slot {key}"
                            )))
                        }
                    };
                    let width = u64::try_from(*shape.last().ok_or_else(|| {
                        Error::backend(format!("packed parameter slot {key} has no encoded axis"))
                    })?)
                    .map_err(Error::backend_source)?;
                    if !width.is_multiple_of(bytes) {
                        return Err(Error::backend(format!(
                            "packed parameter slot {key} cuts a block"
                        )));
                    }
                    Ok(LinearSpec {
                        input: i32::try_from(width / bytes * block)
                            .map_err(Error::backend_source)?,
                        output: 1,
                        weight: ParameterSpec::trainable(key).map_err(Error::backend_source)?,
                        bias: None,
                        format: format.clone(),
                    })
                })
                .transpose()?;
            Ok(Slot {
                key: key.to_owned(),
                shape,
                packed,
                storage_layout: oi_kit_inference_nn::ParameterStorageLayout::Canonical,
            })
        })
        .collect()
}

impl<B: GroupedNeuralBackend> ComponentKernel<B> for TextKernel<B::Tensor> {
    type Input<'a> = image::ModelInput<'a, B::Tensor>;
    type Unit = PreparedParameterUnit<BoundParameters<B::Tensor>, DecoderOperators<B>>;
    type ForwardContext = DecoderChunk<B::Tensor>;
    type RetainedContextValues<'a> = super::forward::DecoderRetainedValues<'a, B::Tensor>;
    type Error = Error;

    fn state_identity(
        &self,
        state: &PartitionState,
        topology: PromptCacheTopology,
    ) -> Result<ModelStateIdentity, Error> {
        ModelStateIdentity::new(
            "inkling2_loop",
            "inkling2_loop",
            &self.fingerprint,
            self.layers,
            state.global_layer_offset(),
            0,
            topology,
        )
        .map_err(Error::backend_source)
    }

    fn build_unit(
        &self,
        address: ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Unit, Error> {
        let slots = self
            .units
            .get(&address.index())
            .filter(|_| address.group() == 0)
            .ok_or_else(|| Error::backend("Inkling 2 has no physical resource for this unit"))?;
        BoundParameters::new::<B>(slots, self.layout, context).map(PreparedParameterUnit::new)
    }

    fn bind_auxiliary_units<M: oi_kit_inference_runtime::ParameterUnitMechanisms<B>>(
        &mut self,
        mechanisms: &M,
        weights: oi_kit_inference_runtime::OrdinaryParameterInputs,
        invocations: &oi_kit_inference_runtime::ExecutionUnitAddressMap,
        units: &[Vec<WeightBinding>],
    ) -> Result<
        oi_kit_inference_runtime::OrdinaryParameterInputs,
        oi_kit_inference_core::BackendFailure,
    > {
        self.bind_image_encoder::<B, M>(mechanisms, weights, invocations, units)
    }

    fn executes_group(&self, group: usize, _: &Self::ForwardContext) -> bool {
        group == 0
    }

    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        forward.retained_values()
    }
}

impl<B: GroupedNeuralBackend> ComponentPinnedResources<B> for TextKernel<B::Tensor> {
    type Modules = Pinned<B::Tensor>;
    fn pinned_modules(&self) -> &Self::Modules {
        &self.pinned
    }
    fn pinned_modules_mut(&mut self) -> &mut Self::Modules {
        &mut self.pinned
    }

    fn visit_pinned<V: StaticParameterVisitor<B>>(&self, visitor: &mut V) -> Result<(), V::Error> {
        if let Some(embedding) = &self.pinned.embedding {
            visitor.visit("embedding", embedding)?;
        }
        if let Some(output) = &self.pinned.output {
            visitor.visit("output", output)?;
        }
        if let Some(vision) = &self.pinned.vision {
            visitor.visit("vision", vision)?;
        }
        if let Some(messages) = &self.pinned.loop_messages {
            visitor.visit("loop_messages", messages)?;
        }
        Ok(())
    }

    fn visit_pinned_mut<V: StaticParameterVisitorMut<B>>(
        &mut self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if let Some(embedding) = &mut self.pinned.embedding {
            visitor.visit_mut("embedding", embedding)?;
        }
        if let Some(output) = &mut self.pinned.output {
            visitor.visit_mut("output", output)?;
        }
        if let Some(vision) = &mut self.pinned.vision {
            visitor.visit_mut("vision", vision)?;
        }
        if let Some(messages) = &mut self.pinned.loop_messages {
            visitor.visit_mut("loop_messages", messages)?;
        }
        Ok(())
    }
}

impl<B: GroupedNeuralBackend> TextComponentKernel<B> for TextKernel<B::Tensor> {
    fn supports_chunked_prefill() -> bool {
        true
    }

    fn text_input<'a>(tokens: &'a B::Tensor, mask: Option<&'a B::Tensor>) -> Self::Input<'a> {
        LayeredInput { tokens, mask }.into()
    }
}

impl<B, S> ComponentEquations<B, S> for TextKernel<B::Tensor>
where
    B: GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn begin<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        let hidden = match input {
            image::ModelInput::Prepared(input) => self.image_embeddings::<B>(input, context)?,
            image::ModelInput::Native(input) => {
                if input.mask.is_some() {
                    return Err(Error::backend(
                        "Inkling 2 text binding accepts an implicit causal mask",
                    ));
                }
                self.normalized_embeddings::<B>(input.tokens, context)?
            }
        };
        let forward = self.text.begin_chunk(hidden.clone())?;
        Ok(LayeredForwardState {
            hidden,
            context: forward,
        })
    }

    fn execute(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.execute_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn execute_observed<O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        _: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if self.independent_experts {
            return Err(Error::backend(
                "Inkling 2 requires its selected independent expert provider",
            ));
        }
        self.run_grouped_block::<B, S>(
            address,
            unit,
            state,
            forward,
            false,
            context,
            |visit, input| observer.observe(&super::assistant::decoder_input_capture(visit), input),
            |value, _| value,
            |_, bank, rows, routes| bank.forward_grouped(rows, routes, context),
        )
    }

    fn finish(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.finish_observed(
            hidden,
            state,
            forward,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn projects_final_text_position() -> bool {
        true
    }

    fn finish_text(
        &mut self,
        _: &B::Tensor,
        _: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        forward.scores_observed::<B>(&mut self.readout::<B>(context)?, true, context, |_| Ok(()))
    }

    fn finish_observed<O>(
        &mut self,
        _: &B::Tensor,
        _: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        forward.scores_observed::<B>(&mut self.readout::<B>(context)?, false, context, |hidden| {
            observer.observe(super::assistant::FINAL_NORMALIZED_CAPTURE, hidden)
        })
    }
}

impl<T: Tensor> TextKernel<T> {
    fn readout<B: NeuralBackend<Tensor = T>>(
        &self,
        context: &T::Context,
    ) -> Result<super::forward::DecoderReadout<B>, Error> {
        let output = self.output()?;
        self.text.bind_readout::<B>(
            self.layout,
            |name, selection| output.select(name, selection, context),
            context,
        )
    }

    fn output(&self) -> Result<&BoundParameters<T>, Error> {
        self.pinned
            .output
            .as_ref()
            .ok_or_else(|| Error::backend("Inkling 2 rank does not own the readout"))
    }

    /// Retains the validated visit-state placement for a partition.
    /// Logical unit and physical parameter identities keep their original coordinates.
    pub fn set_partition_state(&mut self, state: &PartitionState) -> Result<(), Error> {
        let full = self.text.tensor_state_layout(self.tensor_size)?;
        if state.layout().is_empty()
            || state
                .selected_layout(&full)
                .map_err(Error::backend_source)?
                != *state.layout()
        {
            return Err(Error::backend(
                "Inkling 2 selected state differs from the visit layout",
            ));
        }
        self.partition_state = state.clone();
        Ok(())
    }

    pub(super) fn normalized_embeddings<B: GroupedNeuralBackend<Tensor = T>>(
        &self,
        ids: &T,
        context: &T::Context,
    ) -> Result<T, Error> {
        let [batch, tokens] = *ids.shape() else {
            return Err(Error::backend(
                "Inkling 2 token IDs must have batch and sequence axes",
            ));
        };
        let embedding = self
            .pinned
            .embedding
            .as_ref()
            .ok_or_else(|| Error::backend("Inkling 2 rank does not own token embedding"))?;
        let table = embedding.get("model.llm.embed.weight")?;
        let gain = embedding.get("model.llm.embed_norm.weight")?;
        let ids = ids.reshape(&[-1], context)?;
        let embedded = table
            .take_axis(&ids, 0, context)?
            .reshape(&[batch, tokens, table.dim(1)], context)?;
        let dtype = self.text.arithmetic.activation();
        let embedded = embedded.cast_float(dtype, context)?;
        super::forward::norm::<B>(&embedded, gain, self.text.rms_norm_eps, dtype, context)
    }

    fn build_expert_bank<B: GroupedNeuralBackend<Tensor = T>>(
        &self,
        physical: usize,
        context: &T::Context,
    ) -> Result<B::GatedProductGroups, Error> {
        B::grouped_gated_product(
            Text::local_expert_spec(
                self.text.grouped_expert_spec(self.layout, physical)?,
                self.local_experts,
                self.text.expert_tensor_partitions(self.tensor_size),
            )?,
            context,
        )
    }

    fn bind_decoder_operators<B: GroupedNeuralBackend<Tensor = T>>(
        &self,
        physical: usize,
        parameters: &BoundParameters<T>,
        context: &T::Context,
    ) -> Result<DecoderOperators<B>, Error> {
        let root = format!("model.llm.layers.{physical}");
        let attention = self.text.bind_attention::<B>(
            physical,
            self.layout,
            self.tensor_size,
            |suffix| parameters.get(&format!("{root}.{suffix}")).cloned(),
            context,
        )?;
        let router =
            self.text
                .bind_router::<B>(physical, |key| parameters.get(&key).cloned(), context)?;
        let resident_bank = if self.independent_experts {
            None
        } else {
            let mut bank = self.build_expert_bank::<B>(physical, context)?;
            let weights =
                Text::expert_bindings(&self.text.grouped_expert_spec(self.layout, physical)?)?
                    .into_iter()
                    .map(|(_, key)| {
                        let value = parameters.get_target(&key)?.clone();
                        Ok((key, value))
                    })
                    .collect::<Result<BTreeMap<_, _>, Error>>()?;
            publish_parameter_replacements(&mut bank, &weights);
            Some(bank)
        };
        Ok(DecoderOperators {
            attention,
            router,
            routing: oi_kit_inference_runtime::FixedShapeRegion::Unrecorded,
            resident_bank,
        })
    }

    fn run_grouped_block<B, S>(
        &self,
        address: ExecutionUnitAddress,
        unit: &mut PreparedParameterUnit<BoundParameters<T>, DecoderOperators<B>>,
        state: &mut S,
        forward: &mut DecoderChunk<T>,
        cached_decode: bool,
        context: &T::Context,
        observe_input: impl FnOnce(usize, &T) -> Result<(), Error>,
        complete_channels: impl FnOnce(Result<T, Error>, usize) -> Result<T, Error>,
        grouped: impl FnOnce(
            super::DecoderStep,
            &mut B::GatedProductGroups,
            &T,
            &GroupSelection<T>,
        ) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        B: GroupedNeuralBackend<Tensor = T>,
        S: LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<T>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    {
        let step = forward
            .next_step()
            .filter(|step| address.group() == 0 && step.logical == address.index())
            .ok_or_else(|| Error::backend("Inkling 2 logical visit is out of order"))?;
        let residual = self.text.bind_residual_block(
            step.physical,
            self.layout,
            |key, selection| {
                if key.starts_with("model.llm.middle_cycle_") {
                    let messages = self.pinned.loop_messages.as_ref().ok_or_else(|| {
                        Error::backend("Inkling 2 loop message weights are absent")
                    })?;
                    messages.select(&key, selection, context)
                } else {
                    unit.parameters().select(&key, selection, context)
                }
            },
            context,
        )?;
        let ordinal = self
            .partition_state
            .local_layer(step.logical)
            .ok_or_else(|| Error::backend("Inkling 2 visit does not own rank-local state"))?;
        let layer = state.layer(ordinal).map_err(Error::backend_source)?;
        unit.with_prepared::<T, _>(
            context,
            |parameters| self.bind_decoder_operators::<B>(step.physical, parameters, context),
            |DecoderOperators {
                 attention,
                 router,
                 routing,
                 resident_bank,
             }| {
                forward.advance_block_with_channels::<B, _>(
                    &residual,
                    attention,
                    layer,
                    complete_channels,
                    |hidden| {
                        let rows = hidden.reshape(&[-1, hidden.dim(2)], context)?;
                        let routes = if cached_decode
                            && self.text.arithmetic == super::DecoderArithmetic::Bfloat16
                            && rows.dim(0) > 1
                        {
                            router.select_independent_rows(&rows, context)?
                        } else {
                            oi_kit_inference_runtime::select_with_replay(
                                routing, router, &rows, context,
                            )?
                        };
                        let mut transient;
                        let bank = if let Some(bank) = resident_bank {
                            bank
                        } else {
                            transient = self.build_expert_bank::<B>(step.physical, context)?;
                            &mut transient
                        };
                        let rows =
                            if self
                                .text
                                .expert_linear_format(self.layout, step.physical, "w13")?
                                == oi_kit_inference_checkpoint::LinearFormat::Dense
                                && self.text.uses_q8_input(
                                    self.layout,
                                    &self.text.expert_projection_name(step.physical, "w13"),
                                )?
                            {
                                oi_kit_inference_nn::arithmetic::gguf_q8_dot_input(&rows, context)?
                            } else {
                                rows
                            };
                        let dtype = hidden
                            .element_type()
                            .ok_or_else(|| Error::backend("expert activation dtype unavailable"))?;
                        grouped(step, bank, &rows, &routes)?
                            .reshape(hidden.shape(), context)?
                            .cast_float(dtype, context)
                    },
                    context,
                    observe_input,
                )
            },
        )?;
        Ok(forward.hidden().clone())
    }
}

impl<B, S> RoutedComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn execute_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.execute_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            pass,
            provider,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn execute_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        _: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.run_grouped_block::<B, S>(
            address,
            unit,
            state,
            forward,
            pass == ExpertPass::Decode,
            context,
            |visit, input| observer.observe(&super::assistant::decoder_input_capture(visit), input),
            |value, _| value,
            |step, bank, rows, routes| {
                let request = RoutedExpertRequest {
                    bank: RoutedBankId::new(0),
                    layer: step.parameter_owner,
                    input: rows,
                    routes,
                    pass,
                    unit_observer: None,
                };
                if self.independent_experts {
                    let outputs = provider.forward_grouped_uncombined(bank, request, context)?;
                    bank.combine_outputs(&outputs, routes, context)
                } else {
                    provider
                        .forward_grouped(bank, request, context)
                        .map_err(Error::backend_source)
                }
            },
        )
    }
}
