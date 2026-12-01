//! Canonical text parameter ownership and invocation state for the looped decoder.

use std::sync::Arc;

use oi_kit_inference_checkpoint::{
    recipe::{ArtifactCatalog, DerivedWeightRecipe},
    store::{CompositeCheckpointSource, SharedCheckpointSource, TensorSelection},
};
use oi_kit_inference_nn::{DeclareLogicalParameters, Error};
use oi_kit_inference_runtime::{
    ArchitectureGroupKind, ArchitectureGroupPlacement, ArchitectureGroupTransport,
    ArchitectureMergeDestination, ArchitectureParameterDescription, ComponentDefinition,
    ComponentUnit, ExecutionGraph, ExecutionGroupSpec, ExecutionUnitLayout, MemberSharding,
    OwnedParameterGroupSpec, ParameterGroupOwner, ParameterGroupSpec, ParameterMemberSpec,
    ParameterRole, PreparedComponent,
};

use super::{artifact::DecoderLayout, PreparedDecoder, Text};
use crate::configuration::{GgufModelConfig, SafetensorsModelConfig};
use crate::processor_plan::ArtifactArchitecturePlan;

const GROUP: &str = "decoder";

impl PreparedDecoder {
    /// Prepares ordinary parameters and canonical expert banks.
    /// Repeated invocations share the same bank bindings.
    pub fn prepare_component(&self) -> Result<PreparedComponent<Arc<ComponentDefinition>>, Error> {
        let source = self.prepare_expert_source()?;
        self.prepare_component_with(Some(source))
    }

    pub(super) fn prepare_non_expert_component(
        &self,
    ) -> Result<PreparedComponent<Arc<ComponentDefinition>>, Error> {
        self.prepare_component_with(None)
    }

    fn prepare_component_with(
        &self,
        experts: Option<SharedCheckpointSource>,
    ) -> Result<PreparedComponent<Arc<ComponentDefinition>>, Error> {
        let definition = Arc::new(self.definition().clone());
        let definition = if experts.is_some() {
            definition
        } else {
            without_experts(&definition)?
        };
        let source = match experts {
            Some(experts) => Arc::new(
                CompositeCheckpointSource::new([self.source().clone(), experts])
                    .map_err(Error::backend_source)?,
            ),
            None => self.source().clone(),
        };
        prepare_decoder_component(definition, source)
    }
}

fn without_experts(
    definition: &Arc<ComponentDefinition>,
) -> Result<Arc<ComponentDefinition>, Error> {
    let parameters = definition.parameters();
    let groups = parameters
        .groups()
        .iter()
        .filter(|owned| owned.role() != ParameterRole::ExpertIntermediate)
        .cloned()
        .collect::<Vec<_>>();
    let projected = ArchitectureParameterDescription::from_owned(
        parameters.graph(),
        parameters.unit_layout(),
        groups,
    )
    .map_err(Error::backend_source)?;
    Ok(definition.project_owned_parameters(projected)?)
}

pub(super) fn prepare_decoder_component(
    definition: Arc<ComponentDefinition>,
    source: SharedCheckpointSource,
) -> Result<PreparedComponent<Arc<ComponentDefinition>>, Error> {
    PreparedComponent::prepare(definition.id(), definition.clone(), source, |member| {
        Ok::<_, Error>(DerivedWeightRecipe::source(
            member.target(),
            TensorSelection::Full,
        ))
    })
}

impl ArtifactArchitecturePlan {
    /// Returns exact Inkling 2 decoder ownership, with distinct state for each
    /// logical invocation and one physical owner per checkpoint block.
    ///
    /// SafeTensors inspection must resolve the quantization manifest before
    /// projecting physical parameter ownership.
    pub fn inkling2_decoder_definition(&self) -> Result<Option<ComponentDefinition>, Error> {
        self.inkling2_definition_with_vision(Vec::new())
    }

    fn inkling2_definition_with_vision(
        &self,
        vision: Vec<ParameterMemberSpec>,
    ) -> Result<Option<ComponentDefinition>, Error> {
        if let Some(plan) = self.safetensors_architecture() {
            if let SafetensorsModelConfig::Inkling2Loop(config) = plan.model() {
                if plan.checkpoint_resolution().is_none() {
                    return Err(Error::backend(
                        "Inkling 2 SafeTensors parameters require a resolved catalog",
                    ));
                }
                return definition(
                    config.text(),
                    DecoderLayout::Safetensors,
                    plan.checkpoint()
                        .common_tensors
                        .iter()
                        .filter(|tensor| tensor.key.starts_with("model.llm."))
                        .map(|tensor| (tensor.key.as_str(), tensor.shape.as_slice())),
                    vision,
                )
                .map(Some);
            }
        }
        if let Some(plan) = self.gguf_plan() {
            if let GgufModelConfig::Inkling2Loop(config) = plan.model() {
                return definition(
                    config.text(),
                    DecoderLayout::Gguf,
                    plan.checkpoint()
                        .common_tensors
                        .iter()
                        .map(|tensor| (tensor.key.as_str(), tensor.shape.as_slice())),
                    vision,
                )
                .map(Some);
            }
        }
        Ok(None)
    }
}

fn packed_weight_member(
    spec: &oi_kit_inference_nn::LinearSpec,
    sharding: MemberSharding,
) -> Result<ParameterMemberSpec, Error> {
    let declarations = spec.logical_parameters()?;
    let primary = ParameterMemberSpec::from_logical_declaration(&declarations[0], sharding);
    Ok(
        oi_kit_inference_runtime::expand_linear_format_parameter(&primary, &spec.format)
            .map_err(Error::backend_source)?
            .into_iter()
            .next()
            .expect("unscaled format has one physical member"),
    )
}

pub(crate) fn routed_requirements(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
    image: bool,
) -> Result<
    crate::routed_text::RoutedTextRequirements,
    crate::routed_text::RoutedTextRequirementsError,
> {
    use crate::artifact_preparation::{source_declarations, ArtifactSourceRole};
    use crate::routed_text::RoutedTextRequirementsError as Failure;
    use oi_kit_inference_runtime::{
        ParameterTransformConstraint, ReplicatedTextParameterOwner,
        ReplicatedTextParameterPresence, ReplicatedTextParameterRequirement,
        ReplicatedTextParameterRole as Role, ReplicatedTextPhysicalSource,
        ReplicatedTextRequirements, ReplicatedTextStateAccess,
    };
    let invalid = |error: &dyn std::fmt::Display| Failure::Invalid(error.to_string());
    let architecture = inspection.architecture_plan();
    let (text, layout) = architecture
        .inkling2_decoder_geometry()
        .ok_or(Failure::Ineligible)?;
    let declarations = source_declarations(inspection).map_err(|error| invalid(&error))?;
    let experts = declarations
        .projected_catalog(ArtifactSourceRole::Component(super::EXPERT_SOURCE_ROLE))
        .ok_or_else(|| Failure::Invalid("missing expert source declaration".into()))?;
    let raw = crate::replicated_text::artifact::target_catalog(inspection)
        .map_err(|error| invalid(&error))?;
    let vision = if image {
        let packed = inspection
            .validated_gguf()
            .and_then(|gguf| {
                gguf.companion(&oi_kit_inference_core::ArtifactCompanionRole::MediaProjector)
            })
            .map(|projector| super::gguf::packed_projector_projections(projector.checkpoint()))
            .unwrap_or_default();
        let vision = raw
            .source_keys()
            .into_iter()
            .filter(|key| match layout {
                DecoderLayout::Safetensors => key.starts_with("model.visual."),
                DecoderLayout::Gguf => key.starts_with("v.") || key.starts_with("mm."),
            })
            .map(|key| {
                if let Some(spec) = super::gguf::packed_projector_spec(&packed, &key, None, None)
                    .map_err(|error| invalid(&error))?
                {
                    return packed_weight_member(&spec, MemberSharding::Replicated)
                        .map_err(|error| invalid(&error));
                }
                let metadata = raw.source_metadata(&key).map_err(|error| invalid(&error))?;
                Ok(ParameterMemberSpec::new(
                    key,
                    metadata.logical_shape,
                    MemberSharding::Replicated,
                ))
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        vision
    } else {
        Vec::new()
    };
    let image_config = if vision.is_empty() {
        None
    } else {
        Some(
            super::kernel::image_config(inspection)
                .map_err(Failure::Invalid)?
                .ok_or_else(|| {
                    Failure::Invalid(
                        "Inkling 2 vision weights require an image configuration".into(),
                    )
                })?,
        )
    };
    let component = architecture
        .inkling2_definition_with_vision(vision)
        .map_err(|error| invalid(&error))?
        .ok_or(Failure::Ineligible)?;
    let description = component.parameters();
    let mut parameters = Vec::new();
    let expert_keys = experts
        .source_keys()
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    for group in description.groups() {
        let owner = ReplicatedTextParameterOwner::from_parameter_group_owner(group.owner())
            .map_err(|error| invalid(&error))?;
        for member in group.members() {
            let key = member.target();
            let expert = expert_keys.contains(key);
            let catalog: &dyn ArtifactCatalog = if expert { experts } else { raw.as_ref() };
            let metadata = catalog
                .source_metadata(key)
                .map_err(|error| invalid(&error))?;
            let logical_shape = member
                .logical_shape()
                .unwrap_or_else(|| member.global_shape());
            let format = member
                .logical_linear_format()
                .map(|format| format.encoding());
            // GGUF catalog outputs count packed bytes, while tensor descriptors count values.
            if metadata.logical_shape != member.global_shape()
                || (matches!(
                    format,
                    Some(oi_kit_inference_checkpoint::LinearFormat::GgufIQuant { .. })
                ) && metadata.physical_shape != logical_shape)
            {
                return Err(Failure::Invalid(format!(
                    "decoder parameter {key:?} differs from its declared shape"
                )));
            }
            let provenance = catalog
                .source_provenance(key)
                .map_err(|error| invalid(&error))?;
            let shard = provenance.backing_shard.ok_or_else(|| {
                Failure::Invalid(format!("decoder parameter {key:?} has no admitted shard"))
            })?;
            let encoding = provenance.source_encoding;
            let source = ReplicatedTextPhysicalSource::new(
                provenance.catalog_key,
                provenance.physical_tensor,
                shard,
                provenance.output,
                encoding.clone(),
                metadata.encoded_byte_len,
            )
            .map_err(|error| invalid(&error))?;
            let role = match key {
                "model.llm.embed.weight" | "token_embd.weight" => Role::Embedding,
                _ if member.linear_companion().is_some() => Role::FormatCompanion,
                _ if expert || format.is_some() => Role::LinearWeight,
                _ => Role::Other,
            };
            let parameter = ReplicatedTextParameterRequirement::new(
                key,
                vec![key.to_owned()],
                vec![source],
                Vec::new(),
                Some(encoding),
                Some(metadata.physical_shape),
                logical_shape.to_vec(),
                format.unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense),
                role,
                owner.clone(),
                ReplicatedTextParameterPresence::Required,
                ParameterTransformConstraint::None,
            )
            .map_err(|error| invalid(&error))?;
            let parameter = if let Some((role, primary)) =
                member.linear_companion().zip(member.linear_companion_of())
            {
                parameter
                    .with_linear_companion(role, primary.as_str())
                    .map_err(|e| invalid(&e))?
            } else {
                parameter
            };
            let parameter = if let Some(config) = image_config.as_ref().filter(|_| {
                matches!(group.owner(), ParameterGroupOwner::StaticRole(role) if role == "vision")
            }) {
                let ordinal = config.weight_ordinal(key).map_err(|error| invalid(&error))?;
                parameter.with_auxiliary_residency(
                    oi_kit_inference_runtime::AuxiliaryModuleResidency::independent_sequence("inkling2.vision", ordinal)
                        .map_err(|error| invalid(&error))?
                )
            } else {
                parameter
            };
            parameters.push(parameter);
        }
    }
    let state = component.state_layout().clone();
    let state_access =
        ReplicatedTextStateAccess::from_layout(&state).map_err(|error| invalid(&error))?;
    let topology = crate::preparation::prepared_floating_state_dtype_source(inspection)
        .map_err(|error| invalid(&error))?;
    let transports = (0..description.graph().groups().len())
        .map(|group| {
            component
                .group_transport(group)
                .expect("declared transport")
                .clone()
        })
        .collect();
    use oi_kit_inference_nn::NeuralOperatorCapabilities as Operators;
    let mut operators = Operators::RELATIVE_ATTENTION
        .union(Operators::TO_I32_VEC)
        .union(Operators::CAST_FLOAT)
        .union(Operators::RMS_NORM_WITHOUT_WEIGHT)
        .union(Operators::SIGMOID)
        .union(Operators::SOFTMAX_AXIS)
        .union(Operators::TANH);
    operators = operators.union(Operators::TO_F32_VEC);
    if image {
        operators = operators.union(
            super::kernel::vision_normalization(inspection).required_operator_capabilities(),
        );
    }
    let requirements = ReplicatedTextRequirements::new(
        "inkling2_loop",
        operators,
        description.graph().clone(),
        description.unit_layout().clone(),
        transports,
        state,
        state_access,
        parameters,
    )
    .and_then(|requirements| {
        requirements
            .with_chunked_prefill(text.arithmetic() == super::DecoderArithmetic::OrderedFloat32)
            .with_floating_state_source(topology.dtype().clone())
            .with_component_definition(component.clone())
    })
    .map_err(|error| invalid(&error))?;
    let group = description
        .unit_layout()
        .group_id(0)
        .expect("declared decoder");
    let (plan, catalog) = text
        .expert_requirements(layout, experts, group, |_| true)
        .map_err(|error| invalid(&error))?;
    crate::routed_text::gated_routed_text_requirements(
        requirements,
        group.clone(),
        plan,
        catalog,
        text.num_experts_per_tok,
        experts,
    )
}

pub(super) fn safetensors_definition(
    text: &Text,
    plan: &oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
) -> Result<ComponentDefinition, Error> {
    definition(
        text,
        DecoderLayout::Safetensors,
        plan.common_tensors
            .iter()
            .filter(|tensor| tensor.key.starts_with("model.llm."))
            .map(|tensor| (tensor.key.as_str(), tensor.shape.as_slice())),
        Vec::new(),
    )
}

pub(super) fn gguf_definition(
    text: &Text,
    plan: &oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
) -> Result<ComponentDefinition, Error> {
    definition(
        text,
        DecoderLayout::Gguf,
        plan.common_tensors
            .iter()
            .map(|tensor| (tensor.key.as_str(), tensor.shape.as_slice())),
        Vec::new(),
    )
}

fn definition<'a>(
    text: &Text,
    checkpoint: DecoderLayout,
    tensors: impl IntoIterator<Item = (&'a str, &'a [usize])>,
    vision: Vec<ParameterMemberSpec>,
) -> Result<ComponentDefinition, Error> {
    let schedule = text.schedule().map_err(Error::backend_source)?;
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root(GROUP)], GROUP)
        .map_err(Error::backend_source)?;
    let layout = ExecutionUnitLayout::new(&graph, [schedule.logical_count()])
        .map_err(Error::backend_source)?;
    let id = layout.group_id(0).expect("declared decoder group");
    let mut consumers = vec![Vec::new(); schedule.physical_count()];
    let units = schedule
        .visits()
        .map(|visit| {
            consumers[visit.physical_block].push(visit.logical_block);
            ComponentUnit {
                path: format!("decoder.{}", visit.logical_block),
                state: visit.logical_block..visit.logical_block + 1,
            }
        })
        .collect();
    let (mut ingress, mut output, mut messages) = (Vec::new(), Vec::new(), Vec::new());
    let mut blocks = vec![Vec::new(); schedule.physical_count()];
    for (name, shape) in tensors {
        let raw_expert = match checkpoint {
            DecoderLayout::Safetensors => name.contains(".mlp.experts."),
            DecoderLayout::Gguf => {
                name.ends_with(".ffn_gate_up_exps.weight")
                    || name.ends_with(".ffn_down_exps.weight")
            }
        };
        if raw_expert {
            continue;
        }
        let owner = owner(checkpoint, name)?;
        let sharding = match owner {
            Owner::Block(_) => attention_sharding(checkpoint, name),
            _ => MemberSharding::Replicated,
        };
        let member = if text.packed_projections.contains_key(name) {
            let [output, input] = shape else {
                return Err(Error::backend(format!(
                    "packed projection {name} is not a matrix"
                )));
            };
            let spec = text
                .packed_projection_spec(
                    name,
                    i32::try_from(*input).map_err(Error::backend_source)?,
                    i32::try_from(*output).map_err(Error::backend_source)?,
                )?
                .expect("declared packed projection");
            packed_weight_member(&spec, sharding)?
        } else {
            ParameterMemberSpec::new(name, shape, sharding)
        };
        match owner {
            Owner::Ingress => ingress.push(member),
            Owner::Output => output.push(member),
            Owner::LoopMessages => messages.push(member),
            Owner::Block(index) => blocks
                .get_mut(index)
                .ok_or_else(|| {
                    Error::backend(format!("Inkling 2 block index outside decoder: {name}"))
                })?
                .push(member),
        }
    }

    let group = |owner, path, members| {
        Ok::<_, Error>(OwnedParameterGroupSpec::new(
            owner,
            ParameterGroupSpec::new(path, ParameterRole::Replicated, members)
                .map_err(Error::backend_source)?,
        ))
    };
    let mut groups = vec![
        group(
            ParameterGroupOwner::static_role("embedding"),
            "embedding".into(),
            ingress,
        )?,
        group(
            ParameterGroupOwner::static_role("output"),
            "output".into(),
            output,
        )?,
    ];
    let has_vision = !vision.is_empty();
    if has_vision {
        groups.push(group(
            ParameterGroupOwner::static_role("vision"),
            "vision".into(),
            vision,
        )?);
    }
    if !messages.is_empty() {
        let repeated = schedule.repeated_range();
        let uses = schedule
            .visits()
            .filter(|visit| repeated.contains(&visit.physical_block))
            .map(|visit| (id.clone(), visit.logical_block));
        groups.push(group(
            ParameterGroupOwner::static_unit_consumers("loop_messages", uses),
            "loop_messages".into(),
            messages,
        )?);
    }
    let expert_shapes = text.expert_shapes()?;
    let partition_experts = text.partitions_expert_intermediate();
    for (block, (members, visits)) in blocks.into_iter().zip(consumers).enumerate() {
        let owner = ParameterGroupOwner::execution_unit_consumers(id.clone(), visits[0], visits);
        let expert_spec = text.grouped_expert_spec(checkpoint, block)?;
        let declared = expert_spec.packed_parameters()?;
        // The same intermediate cut selects whole gate/up rows and whole
        // packed down-projection blocks, whose physical axis is byte-sized.
        let down_format = declared
            .down()
            .linear_format
            .expect("grouped down projection format");
        let block_values = match down_format.encoding() {
            oi_kit_inference_checkpoint::LinearFormat::GgufIQuant { ggml_type, .. } => {
                let (values, _) = ggml_type.block_and_bytes().map_err(Error::backend_source)?;
                usize::try_from(values).map_err(Error::backend_source)?
            }
            _ => 1,
        };
        if !text.intermediate_size.is_multiple_of(block_values) {
            return Err(Error::backend(
                "Inkling 2 expert width splits an encoded down block",
            ));
        }
        let expert_members = [declared.gate_up(), declared.down()];
        let mut experts = Vec::new();
        for ((part, _, shape), declaration) in expert_shapes.iter().zip(expert_members) {
            let sharding = if !partition_experts {
                MemberSharding::Replicated
            } else if *part == "gate_up_proj" {
                MemberSharding::PartitionedSegments {
                    axis: 1,
                    segments: vec![0..text.intermediate_size, text.intermediate_size..shape[1]],
                }
            } else {
                MemberSharding::Partitioned { axis: 2 }
            };
            let format = declaration
                .linear_format
                .expect("grouped projection format");
            if format.encoding() == oi_kit_inference_checkpoint::LinearFormat::Dense {
                experts.push(ParameterMemberSpec::new(
                    text.expert_cache_name(block, part),
                    *shape,
                    sharding,
                ));
            } else {
                let member = ParameterMemberSpec::from_logical_declaration(declaration, sharding);
                experts.extend(
                    oi_kit_inference_runtime::expand_linear_format_parameter(&member, format)
                        .map_err(Error::backend_source)?,
                );
            }
        }
        let path = format!("decoder.block.{block}.experts");
        let role = ParameterRole::ExpertIntermediate;
        let expert_group = if partition_experts {
            ParameterGroupSpec::partitioned(
                path,
                role,
                text.intermediate_size / block_values,
                experts,
            )
            .and_then(|group| {
                group.with_partition_unit_assignment(
                    oi_kit_inference_runtime::PartitionUnitAssignment::Even,
                )
            })
        } else {
            ParameterGroupSpec::new(path, role, experts)
        }
        .map_err(Error::backend_source)?;
        groups.push(group(
            owner.clone(),
            format!("decoder.block.{block}"),
            members,
        )?);
        groups.push(OwnedParameterGroupSpec::new(owner, expert_group));
    }
    let parameters = ArchitectureParameterDescription::from_owned(&graph, &layout, groups)
        .map_err(Error::backend_source)?;
    let state = text.state_layout()?;
    let partition = crate::transport::pipeline_state(0, &state);
    ComponentDefinition::new(
        "inkling2_loop.decoder",
        parameters,
        units,
        vec![ArchitectureGroupTransport {
            placement: ArchitectureGroupPlacement::Pipeline,
            kind: ArchitectureGroupKind::Decoder,
            first_owner_static_roles: std::iter::once("embedding".into())
                .chain(has_vision.then(|| "vision".into()))
                .collect(),
            last_owner_static_roles: vec!["output".into()],
            merge_destination: ArchitectureMergeDestination::LastOwner,
            parallel_subgroup: None,
            request_optional: false,
        }],
        GROUP,
        Vec::new(),
        state,
        partition,
    )
    .map_err(Error::from)
}

enum Owner {
    Ingress,
    Output,
    LoopMessages,
    Block(usize),
}

fn attention_sharding(layout: DecoderLayout, name: &str) -> MemberSharding {
    let axis = match layout {
        DecoderLayout::Safetensors => {
            let suffix = name.splitn(5, '.').nth(4);
            match suffix {
                Some(
                    "attn.wq_du.weight"
                    | "attn.wk_dv.weight"
                    | "attn.wv_dv.weight"
                    | "attn.wr_du.weight"
                    | "attn.gate_attn.weight"
                    | "attn.attn_sink_proj.weight"
                    | "attn.q_l2_clip.scale"
                    | "attn.rel_l2_clip.scale"
                    | "attn.k_sconv.weight"
                    | "attn.v_sconv.weight"
                    | "attn.k_sconv.weight_proj"
                    | "attn.v_sconv.weight_proj",
                ) => 0,
                Some("attn.k_sconv.static_w" | "attn.v_sconv.static_w") => 1,
                _ => return MemberSharding::Replicated,
            }
        }
        DecoderLayout::Gguf => {
            let suffix = name.splitn(3, '.').nth(2);
            match suffix {
                Some(
                    "attn_q.weight"
                    | "attn_k.weight"
                    | "attn_v.weight"
                    | "attn_rel.weight"
                    | "attn_gate.weight"
                    | "attn_sink_proj.weight"
                    | "attn_q_clip.weight"
                    | "attn_rel_clip.weight"
                    | "attn_k_conv_proj.weight"
                    | "attn_v_conv_proj.weight"
                    | "attn_k_conv.weight"
                    | "attn_v_conv.weight",
                ) => 0,
                _ => return MemberSharding::Replicated,
            }
        }
    };
    MemberSharding::Equal { axis }
}

fn owner(layout: DecoderLayout, name: &str) -> Result<Owner, Error> {
    let indexed = |name: &str, prefix: &str| {
        name.strip_prefix(prefix)?
            .split('.')
            .next()?
            .parse::<usize>()
            .ok()
    };
    let result = match (layout, name) {
        (DecoderLayout::Safetensors, "model.llm.embed.weight" | "model.llm.embed_norm.weight")
        | (DecoderLayout::Gguf, "token_embd.weight" | "token_embd_norm.weight") => {
            Some(Owner::Ingress)
        }
        (
            DecoderLayout::Safetensors,
            "model.llm.unembed.weight"
            | "model.llm.norm.weight"
            | "model.llm.attn_res.output_query",
        )
        | (
            DecoderLayout::Gguf,
            "output.weight" | "output_norm.weight" | "output_res_query.weight",
        ) => Some(Owner::Output),
        (
            DecoderLayout::Safetensors,
            "model.llm.middle_cycle_cross_pass_queries"
            | "model.llm.middle_cycle_cross_pass_kv_queries",
        ) => Some(Owner::LoopMessages),
        (DecoderLayout::Safetensors, _) => indexed(name, "model.llm.layers.")
            .or_else(|| {
                indexed(name, "model.llm.attn_res.attn_queries.")
                    .and_then(|index| index.checked_add(1))
            })
            .or_else(|| indexed(name, "model.llm.attn_res.mlp_queries."))
            .map(Owner::Block),
        (DecoderLayout::Gguf, _) => indexed(name, "blk.").map(Owner::Block),
    };
    result
        .ok_or_else(|| Error::backend(format!("Inkling 2 decoder parameter has no owner: {name}")))
}
