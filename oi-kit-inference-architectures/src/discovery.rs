//! Logical architecture projection from the same normalized plans used for construction.

use crate::configuration::{GgufModelConfig, SafetensorsModelConfig};
use crate::processor_plan::ArtifactArchitecturePlan;
use oi_kit_inference_core::*;

mod components;
mod families;
mod nemotron_labs_diffusion;
mod routed_components;
mod voicechat;

pub(crate) const OPAQUE_PREDICTION_DESCRIPTION: &str =
    "Embedded prediction is represented as an opaque component";
pub(crate) const UNENUMERATED_PREDICTION_CAPTURES: &str =
    "Embedded prediction capture paths are not enumerated";

impl ArtifactArchitecturePlan {
    /// Describes admitted family semantics and implemented observation points.
    /// This only reads the retained plan; it never opens weights or creates a device.
    pub fn architecture_descriptor(&self) -> ArchitectureDescriptor {
        self.discovery_builder().finish()
    }

    /// Genuine mutable hooks declared alongside their instrumentation geometry.
    /// This catalog is separate from read-only observations and graph nodes.
    pub fn intervention_points(
        &self,
    ) -> Vec<oi_kit_inference_core::intervention::InterventionPoint> {
        let mut graph = self.discovery_builder();
        routed_components::declare_captures(&mut graph);
        graph.scope_requirements();
        graph
            .interventions
            .into_iter()
            .filter(|point| {
                graph
                    .descriptor
                    .observations
                    .get(&if point.routing.is_some() {
                        RoutingObservationField::SelectedExperts.path(&point.path)
                    } else {
                        point.path.clone()
                    })
                    .is_some()
            })
            .collect()
    }

    fn discovery_builder(&self) -> Builder {
        let mut graph = Builder::new();
        if let (Some(projector), Some(primary)) = (self.gguf_media_projector(), self.gguf_plan()) {
            families::gguf_composite(
                &mut graph,
                projector.model(),
                primary.model(),
                projector.qwen_text_declaration().map(|d| d.as_ref()),
            );
            return graph;
        }
        if let Some(plan) = self.safetensors_architecture() {
            match plan.model() {
                SafetensorsModelConfig::Llama(c) => families::dense(
                    &mut graph,
                    c,
                    None,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                SafetensorsModelConfig::Gemma2(c) => families::dense(
                    &mut graph,
                    c,
                    None,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                SafetensorsModelConfig::Nanbeige(c) => families::nanbeige(
                    &mut graph,
                    c,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                SafetensorsModelConfig::K2Horizon(c) => families::k2_horizon(
                    &mut graph,
                    self.k2_declaration(c)
                        .expect("admitted K2 declaration")
                        .as_ref(),
                ),
                SafetensorsModelConfig::Qwen(c) => families::qwen(
                    &mut graph,
                    self.qwen_declaration(c)
                        .expect("admitted Qwen declaration")
                        .as_ref(),
                ),
                SafetensorsModelConfig::GptOss(c) => families::gpt_oss(
                    &mut graph,
                    self.gpt_oss_declaration(c)
                        .expect("admitted GPT-OSS declaration")
                        .as_ref(),
                ),
                SafetensorsModelConfig::QwenHybrid(c) => families::qwen_hybrid(&mut graph, c),
                SafetensorsModelConfig::Lfm2(args) => families::lfm2(
                    &mut graph,
                    &self
                        .lfm2_declaration(args)
                        .expect("admitted LFM2 declaration"),
                ),
                SafetensorsModelConfig::Lfm3(args) => families::lfm3(
                    &mut graph,
                    &self
                        .lfm3_declaration(args)
                        .expect("admitted LFM3 declaration"),
                ),
                SafetensorsModelConfig::KimiLinear(args) => families::kimi(
                    &mut graph,
                    &self
                        .kimi_declaration(args)
                        .expect("admitted Kimi declaration"),
                ),
                SafetensorsModelConfig::NemotronH(args) => families::nemotron(
                    &mut graph,
                    &self
                        .nemotron_declaration(args)
                        .expect("admitted Nemotron declaration"),
                ),
                other => families::remaining_safetensors(&mut graph, other, self),
            }
        } else if let Some(plan) = self.gguf_plan() {
            match plan.model() {
                GgufModelConfig::Llama(c) => families::dense(
                    &mut graph,
                    c,
                    None,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                GgufModelConfig::Gemma2(c) => families::dense(
                    &mut graph,
                    c,
                    None,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                GgufModelConfig::Nanbeige(c) => families::nanbeige(
                    &mut graph,
                    c,
                    self.dense_declaration().expect("admitted dense scopes"),
                ),
                GgufModelConfig::K2Horizon(c) => families::k2_horizon(
                    &mut graph,
                    self.k2_declaration(c)
                        .expect("admitted K2 declaration")
                        .as_ref(),
                ),
                GgufModelConfig::Qwen(c) => families::qwen(
                    &mut graph,
                    self.qwen_declaration(c)
                        .expect("admitted Qwen declaration")
                        .as_ref(),
                ),
                GgufModelConfig::GptOss(c) => families::gpt_oss(
                    &mut graph,
                    self.gpt_oss_declaration(c)
                        .expect("admitted GPT-OSS declaration")
                        .as_ref(),
                ),
                GgufModelConfig::QwenHybrid(c) => families::qwen_hybrid(&mut graph, c),
                GgufModelConfig::Lfm2(args) => families::lfm2(
                    &mut graph,
                    &self
                        .lfm2_declaration(args)
                        .expect("admitted LFM2 declaration"),
                ),
                GgufModelConfig::Lfm3(args) => families::lfm3(
                    &mut graph,
                    &self
                        .lfm3_declaration(args)
                        .expect("admitted LFM3 declaration"),
                ),
                GgufModelConfig::KimiLinear(args) => families::kimi(
                    &mut graph,
                    &self
                        .kimi_declaration(args)
                        .expect("admitted Kimi declaration"),
                ),
                GgufModelConfig::NemotronH(args) => families::nemotron(
                    &mut graph,
                    &self
                        .nemotron_declaration(args)
                        .expect("admitted Nemotron declaration"),
                ),
                other => families::remaining_gguf(&mut graph, other),
            }
        }
        graph
    }
}

fn axes(width: usize) -> Vec<TensorAxis> {
    vec![
        TensorAxis {
            name: "batch".into(),
            dimension: SymbolicDimension::Batch,
        },
        TensorAxis {
            name: "sequence".into(),
            dimension: SymbolicDimension::Sequence,
        },
        TensorAxis {
            name: "hidden".into(),
            dimension: SymbolicDimension::Known(width),
        },
    ]
}

pub(crate) fn routing_intervention_point(
    node: &str,
    path: &str,
    spec: oi_kit_inference_nn::TopKGroupSelectionSpec,
    shared_experts: u32,
    learned_coefficient_scale: bool,
) -> Option<oi_kit_inference_core::intervention::InterventionPoint> {
    use oi_kit_inference_core::intervention::*;
    use oi_kit_inference_nn::GroupScoring as S;
    let scoring = match spec.scoring() {
        S::Softmax => RoutingScoring::Softmax,
        S::SelectedSoftmax => RoutingScoring::SelectedSoftmax,
        S::Sigmoid => RoutingScoring::Sigmoid,
        S::SqrtSoftplus => RoutingScoring::SqrtSoftplus,
        _ => return None,
    };
    Some(InterventionPoint {
            path: path.into(), node_id: node.into(), stage: InterventionStage::RoutingBeforeDispatch,
            axes: vec![TensorAxis { name: "token".into(), dimension: SymbolicDimension::TokenRows }, TensorAxis { name: "selected_expert".into(), dimension: SymbolicDimension::Known(spec.top_k() as usize) }],
            dtypes: vec![], operations: vec![InterventionKind::ExcludeExperts, InterventionKind::ZeroExpertContribution, InterventionKind::BiasRoutingScores, InterventionKind::ForceExperts],
            score_stages: vec![RoutingScoreStage::RawLogits, RoutingScoreStage::TransformedScores, RoutingScoreStage::RankingScores],
            prefill: ObservationSupportStatus::Unverified("requires loaded-session routing mechanisms".into()),
            decode: ObservationSupportStatus::Unverified("requires loaded-session routing mechanisms".into()),
            conditions: vec!["Global routed-expert IDs; shared experts are unchanged".into(),
                "Force selects exactly top-k distinct IDs per selected token row and uses architecture weights".into(),
                "Zero contribution preserves IDs and other coefficient magnitudes; expert computation may still occur".into()],
            routed_units: None,
            routing: Some(InterventionRoutingPolicy {
                expert_count: spec.group_count() as u32, top_k: spec.top_k() as u32, scoring,
                selection_order: match spec.order() {
                    oi_kit_inference_nn::GroupSelectionOrder::Ranked => RoutingSelectionOrder::Ranked,
                    oi_kit_inference_nn::GroupSelectionOrder::Partition => RoutingSelectionOrder::Partition,
                },
                normalize_selected: spec.normalize_selected(), normalization_epsilon: spec.normalization_epsilon(),
                coefficient_scale: spec.coefficient_scale(), groups: spec.selection_partitions() as u32,
                selected_groups: spec.selected_groups() as u32, learned_coefficient_scale, shared_experts,
            }),
        })
}

struct Builder {
    descriptor: ArchitectureDescriptor,
    interventions: Vec<oi_kit_inference_core::intervention::InterventionPoint>,
}

impl Builder {
    fn routing_control(
        &mut self,
        node: &str,
        path: &str,
        spec: oi_kit_inference_nn::TopKGroupSelectionSpec,
        shared_experts: u32,
        learned_coefficient_scale: bool,
    ) {
        if let Some(point) =
            routing_intervention_point(node, path, spec, shared_experts, learned_coefficient_scale)
        {
            self.interventions.push(point);
        }
    }

    fn new() -> Self {
        Self {
            interventions: vec![],
            descriptor: ArchitectureDescriptor {
                schema_version: ARCHITECTURE_DESCRIPTOR_SCHEMA_VERSION,
                nodes: vec![],
                edges: vec![],
                parameter_groups: vec![],
                layer_groups: vec![],
                components: vec![],
                component_transforms: vec![],
                routed_components: vec![],
                component_readout: None,
                component_scopes: vec![],
                speculative_invocations: vec![],
                observations: ObservationCatalog {
                    schema_version: DISCOVERY_SCHEMA_VERSION,
                    points: vec![],
                    completeness: DescriptionCompleteness::Complete,
                },
                completeness: DescriptionCompleteness::Complete,
            },
        }
    }

    fn partial(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        match &mut self.descriptor.completeness {
            DescriptionCompleteness::Partial(reasons) => reasons.push(reason),
            status => *status = DescriptionCompleteness::Partial(vec![reason]),
        }
    }

    fn catalog_partial(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        match &mut self.descriptor.observations.completeness {
            DescriptionCompleteness::Partial(reasons) => reasons.push(reason),
            status => *status = DescriptionCompleteness::Partial(vec![reason]),
        }
    }

    fn node(
        &mut self,
        id: &str,
        kind: ArchitectureNodeKind,
        parent: Option<&str>,
        parameter: Option<&str>,
        width: Option<usize>,
    ) {
        let mut groups = vec![];
        if let Some(prefix) = parameter {
            groups.push(self.parameter_group(prefix));
        }
        self.descriptor.nodes.push(ArchitectureNode {
            id: id.into(),
            label: id.into(),
            kind,
            parent: parent.map(str::to_owned),
            layer_index: None,
            parameter_groups: groups,
            observation_paths: vec![],
            output_axes: width.map(axes),
            attention: None,
            mixer: None,
            moe: None,
            completeness: DescriptionCompleteness::Complete,
        });
    }

    fn parameter_group(&mut self, prefix: &str) -> String {
        let group = format!("parameters:{prefix}");
        if !self
            .descriptor
            .parameter_groups
            .iter()
            .any(|candidate| candidate.id == group)
        {
            self.descriptor
                .parameter_groups
                .push(ArchitectureParameterGroup {
                    id: group.clone(),
                    canonical_prefix: prefix.into(),
                    shared_with: None,
                });
        }
        group
    }

    fn attach_parameters(&mut self, node: &str, prefix: &str) {
        let group = self.parameter_group(prefix);
        let node = self.get_mut(node);
        if !node.parameter_groups.contains(&group) {
            node.parameter_groups.push(group);
        }
    }

    fn get_mut(&mut self, id: &str) -> &mut ArchitectureNode {
        self.descriptor
            .nodes
            .iter_mut()
            .find(|n| n.id == id)
            .expect("declared node")
    }

    fn edge(&mut self, from: &str, to: &str, kind: ArchitectureEdgeKind) {
        self.descriptor.edges.push(ArchitectureEdge {
            from: from.into(),
            to: to.into(),
            kind,
        });
    }

    fn observation(
        &mut self,
        node: &str,
        path: String,
        meaning: &str,
        dtype: ObservationDtype,
        shape: Option<Vec<TensorAxis>>,
        routing: bool,
    ) {
        // The activation-hook declaration registers both surfaces. Read-only
        // routing events deliberately create no mutable intervention target.
        if !routing {
            use oi_kit_inference_core::intervention::*;
            let logits = path == MODEL_LOGITS_OBSERVATION_PATH;
            let mut operations = vec![
                InterventionKind::Zero,
                InterventionKind::Scale,
                InterventionKind::Mask,
                InterventionKind::Replace,
                InterventionKind::Add,
            ];
            if shape
                .as_ref()
                .and_then(|s| s.last())
                .is_some_and(|a| a.name == "component")
            {
                operations.push(InterventionKind::MaskComponents);
            }
            if logits {
                operations.push(InterventionKind::MaskLogits);
            }
            self.interventions.push(InterventionPoint {
                path: path.clone(), node_id: node.into(),
                stage: if logits { InterventionStage::LogitsBeforeSampling } else { InterventionStage::Activation },
                axes: shape.clone().unwrap_or_default(),
                dtypes: vec![InterventionDtype::Float32, InterventionDtype::Float16, InterventionDtype::Bfloat16],
                operations, score_stages: vec![],
                prefill: ObservationSupportStatus::Unverified("requires loaded-session support".into()),
                decode: ObservationSupportStatus::Unverified("requires loaded-session support".into()),
                conditions: vec!["Runtime dtype must exactly match the plan; no payload broadcasting or dtype conversion".into()],
                routed_units: None,
                routing: None,
            });
        }
        self.get_mut(node).observation_paths.push(path.clone());
        self.descriptor.observations.points.push(ObservationPoint {
            path,
            node_id: node.into(),
            meaning: meaning.into(),
            value_type: ObservationValueType::Tensor,
            dtype,
            axes: shape,
            prefill: true,
            decode: true,
            requirements: vec![if routing {
                ObservationRequirement::RoutingEvents
            } else {
                ObservationRequirement::ActivationHooks
            }],
            position: if routing {
                ObservationPosition::ReadOnly
            } else {
                ObservationPosition::BeforeIntervention
            },
            retained_bytes: None,
            host_bytes: None,
        });
    }

    /// Declares both sides of a real component hook. Effective values are read-only
    /// and never acquire a second intervention target.
    fn component_observation(
        &mut self,
        node: &str,
        path: String,
        meaning: &str,
        shape: Vec<TensorAxis>,
    ) {
        self.observation(
            node,
            path.clone(),
            meaning,
            ObservationDtype::Floating,
            Some(shape),
            false,
        );
        let mut effective = self
            .descriptor
            .observations
            .points
            .last()
            .expect("inserted observation")
            .clone();
        effective.path = format!("{path}.effective");
        effective.meaning =
            format!("Effective {meaning}; consumed after all interventions at this boundary");
        effective.position = ObservationPosition::AfterIntervention;
        self.get_mut(node)
            .observation_paths
            .push(effective.path.clone());
        self.descriptor.observations.points.push(effective);
    }

    fn start(&mut self, embedding: &str, width: usize) -> String {
        self.node(
            "embedding",
            ArchitectureNodeKind::Embedding,
            None,
            Some(embedding),
            Some(width),
        );
        "embedding".into()
    }

    fn output(&mut self, previous: &str, norm: &str, head: &str, width: usize, vocabulary: usize) {
        self.node(
            "output.norm",
            ArchitectureNodeKind::Normalization,
            None,
            Some(norm),
            Some(width),
        );
        self.node(
            "output",
            ArchitectureNodeKind::OutputHead,
            None,
            Some(head),
            None,
        );
        let mut shape = axes(vocabulary);
        shape[2].name = "vocabulary".into();
        self.get_mut("output").output_axes = Some(shape.clone());
        self.edge(previous, "output.norm", ArchitectureEdgeKind::Data);
        self.edge("output.norm", "output", ArchitectureEdgeKind::Data);
        self.observation(
            "output",
            MODEL_LOGITS_OBSERVATION_PATH.into(),
            "Final vocabulary logits",
            ObservationDtype::Floating,
            Some(shape),
            false,
        );
    }

    fn block(&mut self, previous: &str, index: usize, path: &str, width: usize) -> String {
        let id = format!("decoder.layers.{index}");
        self.node(
            &id,
            ArchitectureNodeKind::DecoderBlock,
            None,
            Some(path),
            Some(width),
        );
        self.get_mut(&id).layer_index = Some(index);
        self.decoder_execution(&id, index);
        self.edge(previous, &id, ArchitectureEdgeKind::Data);
        self.observation(
            &id,
            UnitObservation::Input.path(path),
            "Block input",
            ObservationDtype::Floating,
            Some(axes(width)),
            false,
        );
        self.observation(
            &id,
            UnitObservation::Output.path(path),
            "Block output including residual contributions",
            ObservationDtype::Floating,
            Some(axes(width)),
            false,
        );
        id
    }

    /// Ordinary stacks have one physical layer for each logical invocation.
    fn decoder_execution(&mut self, node: &str, physical_layer_index: usize) {
        if self.descriptor.layer_groups.is_empty() {
            self.descriptor.layer_groups.push(ArchitectureLayerGroup {
                id: "decoder".into(),
                label: "Decoder".into(),
                physical_layer_count: 0,
                passes: vec![ArchitectureExecutionPass {
                    index: 0,
                    executions: vec![],
                }],
                weight_sharing: LayerWeightSharing::None,
            });
        }
        let group = &mut self.descriptor.layer_groups[0];
        group.physical_layer_count += 1;
        group.passes[0].executions.push(ArchitectureLayerExecution {
            node_id: node.into(),
            physical_layer_index,
        });
    }

    /// Retains invocation identities while projecting a shared stack's lowering.
    fn repeated_decoder(&mut self, schedule: &crate::decoder::repeated::RepeatedDecoderSchedule) {
        let mut decoder = self.descriptor.layer_groups.remove(0);
        let executions = std::mem::take(&mut decoder.passes[0].executions);
        assert_eq!(executions.len(), schedule.logical_count());
        let repeated = schedule.repeated_range();
        let mut executions = schedule.visits().zip(executions);
        let repeat_depth = repeated.len();
        let segments = [
            ("decoder.prefix", "Decoder prefix", 0, repeated.start, 1),
            (
                "decoder",
                "Decoder",
                repeated.start,
                repeat_depth,
                schedule.pass_count(),
            ),
            (
                "decoder.suffix",
                "Decoder suffix",
                repeated.end,
                schedule.physical_count() - repeated.end,
                1,
            ),
        ];
        let groups = segments
            .into_iter()
            .filter(|&(_, _, _, depth, _)| depth > 0)
            .map(
                |(id, label, start, depth, pass_count)| ArchitectureLayerGroup {
                    id: id.into(),
                    label: label.into(),
                    physical_layer_count: depth,
                    weight_sharing: if pass_count > 1 {
                        LayerWeightSharing::SharedAcrossPasses
                    } else {
                        LayerWeightSharing::None
                    },
                    passes: (0..pass_count)
                        .map(|index| ArchitectureExecutionPass {
                            index,
                            executions: executions
                                .by_ref()
                                .take(depth)
                                .map(|(visit, mut execution)| {
                                    debug_assert_eq!(visit.pass.unwrap_or(0), index);
                                    execution.physical_layer_index = visit.physical_block - start;
                                    execution
                                })
                                .collect(),
                        })
                        .collect(),
                },
            );
        self.descriptor.layer_groups.splice(0..0, groups);
    }

    /// Projects module sharing from declared owners and relative identities.
    /// Explicit child groups retain independently owned boundaries.
    fn declared_parameter_sharing(
        &mut self,
        declarations: &[oi_kit_inference_nn::LogicalParameterDeclaration<'_>],
    ) -> Result<(), String> {
        oi_kit_inference_nn::validate_logical_parameter_topology(declarations)
            .map_err(|error| error.to_string())?;
        let groups = &self.descriptor.parameter_groups;
        let sharing = groups
            .iter()
            .map(|group| {
                let prefix = &group.canonical_prefix;
                let mut owner = None;
                for parameter in declarations {
                    let Some(suffix) = parameter.parameter.id.as_str().strip_prefix(prefix) else {
                        continue;
                    };
                    if !suffix.is_empty() && !suffix.starts_with('.') {
                        continue;
                    }
                    let source = parameter
                        .parameter
                        .alias_of
                        .as_ref()
                        .unwrap_or(&parameter.parameter.id)
                        .as_str();
                    let target = match source.strip_suffix(suffix) {
                        Some(target) => target,
                        None if groups.iter().any(|child| {
                            child.canonical_prefix.len() > prefix.len()
                                && child
                                    .canonical_prefix
                                    .strip_prefix(prefix)
                                    .is_some_and(|rest| rest.starts_with('.'))
                                && parameter
                                    .parameter
                                    .id
                                    .as_str()
                                    .strip_prefix(&child.canonical_prefix)
                                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
                        }) =>
                        {
                            // Explicit child groups retain their own sharing boundary,
                            // such as normalization between repeated passes.
                            continue;
                        }
                        None => {
                            return Err(format!(
                                "discovery group {prefix} has incompatible declared sharing for {}",
                                parameter.parameter.id,
                            ));
                        }
                    };
                    if owner.is_some_and(|owner| owner != target) {
                        return Err(format!(
                            "discovery group {prefix} has conflicting declared owners"
                        ));
                    }
                    owner = Some(target);
                }
                let owner = owner.ok_or_else(|| {
                    format!("discovery group {prefix} has no declared sharing members")
                })?;
                if owner == prefix {
                    return Ok(None);
                }
                let target = groups
                    .iter()
                    .find(|candidate| candidate.canonical_prefix == owner)
                    .ok_or_else(|| {
                        format!("discovery group {prefix} has unresolved owner {owner}")
                    })?;
                Ok(Some(target.id.clone()))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for (group, owner) in self.descriptor.parameter_groups.iter_mut().zip(sharing) {
            group.shared_with = owner;
        }
        Ok(())
    }

    /// One pre-normalized residual sublayer. The bypass is a distinct data-flow edge.
    fn sublayer(
        &mut self,
        block: &str,
        input: &str,
        name: &str,
        norm: &str,
        parameter: &str,
        width: usize,
        kind: ArchitectureNodeKind,
    ) -> (String, String) {
        let normalizer = format!("{block}.{name}.norm");
        let op = format!("{block}.{name}");
        let join = format!("{block}.{name}.residual");
        self.node(
            &normalizer,
            ArchitectureNodeKind::Normalization,
            Some(block),
            Some(norm),
            Some(width),
        );
        self.node(&op, kind, Some(block), Some(parameter), Some(width));
        self.node(
            &join,
            ArchitectureNodeKind::ResidualAdd,
            Some(block),
            None,
            Some(width),
        );
        self.edge(input, &normalizer, ArchitectureEdgeKind::Data);
        self.edge(&normalizer, &op, ArchitectureEdgeKind::Data);
        self.edge(&op, &join, ArchitectureEdgeKind::Data);
        self.edge(input, &join, ArchitectureEdgeKind::Residual);
        (op, join)
    }

    fn moe(
        &mut self,
        node: &str,
        parameter: &str,
        attributes: MoeAttributes,
        routing_path: Option<&str>,
        width: usize,
    ) {
        self.get_mut(node).kind = ArchitectureNodeKind::MixtureOfExperts;
        self.get_mut(node).moe = Some(attributes.clone());
        let router = format!("{node}.router");
        let routed = format!("{node}.routed");
        let sum = format!("{node}.sum");
        self.node(
            &router,
            ArchitectureNodeKind::Router,
            Some(node),
            None,
            None,
        );
        self.node(
            &routed,
            ArchitectureNodeKind::RoutedExperts,
            Some(node),
            None,
            Some(width),
        );
        self.node(
            &sum,
            ArchitectureNodeKind::Sum,
            Some(node),
            None,
            Some(width),
        );
        // Group ownership is inherited from the enclosing MoE node; individual
        // checkpoint field names differ by family and are not guessed here.
        let _ = parameter;
        self.edge(node, &router, ArchitectureEdgeKind::Data);
        self.edge(node, &routed, ArchitectureEdgeKind::Data);
        self.edge(&router, &routed, ArchitectureEdgeKind::Routing);
        self.edge(&routed, &sum, ArchitectureEdgeKind::Data);
        if attributes.shared_experts.is_some_and(|n| n > 0) {
            let shared = format!("{node}.shared");
            self.node(
                &shared,
                ArchitectureNodeKind::SharedExperts,
                Some(node),
                None,
                Some(width),
            );
            self.edge(node, &shared, ArchitectureEdgeKind::Data);
            self.edge(&shared, &sum, ArchitectureEdgeKind::Data);
        }
        // The enclosing sublayer's output is the branch sum.
        for edge in &mut self.descriptor.edges {
            if edge.from == node && edge.to.ends_with(".residual") {
                edge.from = sum.clone();
            }
        }
        if let Some(path) = routing_path {
            use RoutingObservationField as F;
            let mut fields = vec![
                F::SelectedExperts,
                F::SelectedScores,
                F::Coefficients,
                F::RoutedOutput,
            ];
            if attributes.shared_experts.is_some_and(|n| n > 0) {
                fields.extend([F::SharedOutput, F::CombinedOutput]);
            }
            for field in fields {
                let (dtype, shape) = match field {
                    F::SelectedExperts | F::SelectedScores | F::Coefficients => {
                        let shape = vec![
                            TensorAxis {
                                name: "token".into(),
                                dimension: SymbolicDimension::TokenRows,
                            },
                            TensorAxis {
                                name: "selected_expert".into(),
                                dimension: SymbolicDimension::Known(attributes.selected_experts),
                            },
                        ];
                        (
                            if field == F::SelectedExperts {
                                ObservationDtype::Integer
                            } else {
                                ObservationDtype::Floating
                            },
                            shape,
                        )
                    }
                    _ => (ObservationDtype::Floating, axes(width)),
                };
                self.observation(
                    node,
                    field.path(path),
                    &format!("{field:?}; reported after expert dispatch"),
                    dtype,
                    Some(shape),
                    true,
                );
            }
            self.observation(
                node,
                UnitObservation::Output.path(path),
                "Expert contribution before its output intervention",
                ObservationDtype::Floating,
                Some(axes(width)),
                false,
            );
        }
    }

    fn projection_input_observation(&mut self, node: &str, path: String, shape: Vec<TensorAxis>) {
        self.read_only_observation(
            node,
            path,
            "Actual multiplication input after the selected projection input transform; read-only evidence",
            shape,
        );
    }

    fn read_only_observation(
        &mut self,
        node: &str,
        path: String,
        meaning: &str,
        shape: Vec<TensorAxis>,
    ) {
        self.get_mut(node).observation_paths.push(path.clone());
        self.descriptor.observations.points.push(ObservationPoint {
            path,
            node_id: node.into(),
            meaning: meaning.into(),
            value_type: ObservationValueType::Tensor,
            dtype: ObservationDtype::Floating,
            axes: Some(shape),
            prefill: true,
            decode: true,
            requirements: vec![ObservationRequirement::ActivationHooks],
            position: ObservationPosition::ReadOnly,
            retained_bytes: None,
            host_bytes: None,
        });
    }

    fn finish(mut self) -> ArchitectureDescriptor {
        routed_components::declare_captures(&mut self);
        let inputs: Vec<_> = self
            .descriptor
            .components
            .iter()
            .chain(
                self.descriptor
                    .component_scopes
                    .iter()
                    .flat_map(|scope| &scope.components),
            )
            .filter_map(|group| {
                group.write_input.as_ref().map(|path| {
                    let mut shape = axes(group.count);
                    shape[2].name = "component".into();
                    (group.node_id.clone(), path.clone(), shape)
                })
            })
            .collect();
        for (node, path, shape) in inputs {
            self.projection_input_observation(&node, path, shape);
        }
        let grouped: Vec<_> = self
            .descriptor
            .components
            .iter()
            .chain(
                self.descriptor
                    .component_scopes
                    .iter()
                    .flat_map(|scope| &scope.components),
            )
            .filter_map(|group| {
                group
                    .write_input_projection
                    .as_ref()
                    .map(|stage| (group.node_id.clone(), group.count, stage.clone()))
            })
            .collect();
        for (node, count, stage) in grouped {
            let Some(width) = stage.groups.checked_mul(stage.rank).filter(|n| *n > 0) else {
                self.catalog_partial("invalid grouped write extent");
                continue;
            };
            if count == 0 || !count.is_multiple_of(stage.groups) {
                self.catalog_partial("invalid grouped component extent");
                continue;
            }
            let mut input = axes(count / stage.groups);
            input[2].name = "channel".into();
            input.insert(
                1,
                TensorAxis {
                    name: "group".into(),
                    dimension: SymbolicDimension::Known(stage.groups),
                },
            );
            self.projection_input_observation(&node, stage.input, input);
            let mut output = axes(width);
            output[2].name = "projection".into();
            self.read_only_observation(
                &node,
                stage.output,
                "Actual concatenated grouped projection output before final input transformation",
                output.clone(),
            );
            self.projection_input_observation(&node, stage.final_input, output);
        }
        if let Some(readout) = &self.descriptor.component_readout {
            if let Some(path) = readout.projection_input.clone() {
                let shape = self
                    .descriptor
                    .observations
                    .get(&readout.normalized)
                    .and_then(|point| point.axes.clone())
                    .expect("declared readout geometry");
                self.projection_input_observation("output", path, shape);
            }
        }
        let mut scope_inputs = Vec::new();
        for scope in &self.descriptor.component_scopes {
            if let Some(path) = &scope.readout.projection_input {
                let point = self
                    .descriptor
                    .observations
                    .get(&scope.readout.linear_scores)
                    .expect("declared scoped head");
                let shape = self
                    .descriptor
                    .observations
                    .get(&scope.readout.normalized)
                    .and_then(|point| point.axes.clone())
                    .expect("declared scoped normalization");
                scope_inputs.push((point.node_id.clone(), path.clone(), shape));
            }
            match &scope.residual_base {
                oi_kit_inference_core::component::ComponentResidualBase::Source { .. } => {}
                oi_kit_inference_core::component::ComponentResidualBase::LinearFusion {
                    inputs,
                    projection_input,
                    output,
                    ..
                } => {
                    let point = self
                        .descriptor
                        .observations
                        .get(output)
                        .expect("declared fusion output");
                    let width = inputs
                        .iter()
                        .map(|input| input.columns.end)
                        .max()
                        .expect("fusion inputs");
                    scope_inputs.push((
                        point.node_id.clone(),
                        projection_input.clone(),
                        axes(width),
                    ));
                }
                oi_kit_inference_core::component::ComponentResidualBase::ProjectedSum {
                    inputs,
                    ..
                } => {
                    for input in inputs {
                        let point = self
                            .descriptor
                            .observations
                            .get(&input.output)
                            .expect("declared projected fusion output");
                        let shape = self
                            .descriptor
                            .observations
                            .get(&input.normalized)
                            .and_then(|point| point.axes.clone())
                            .expect("declared projected fusion input geometry");
                        scope_inputs.push((
                            point.node_id.clone(),
                            input.projection_input.clone(),
                            shape,
                        ));
                    }
                }
            }
        }
        for (node, path, shape) in scope_inputs {
            self.projection_input_observation(&node, path, shape);
        }
        self.scope_requirements();
        self.descriptor
            .observations
            .points
            .sort_by(|a, b| a.path.cmp(&b.path));
        self.descriptor
    }

    fn scope_requirements(&mut self) {
        let scoped: std::collections::BTreeSet<_> = self
            .descriptor
            .nodes
            .iter()
            .filter(|node| {
                let mut current = Some(*node);
                while let Some(node) = current {
                    if let Some(binding) = self
                        .descriptor
                        .speculative_invocations
                        .iter()
                        .find(|binding| binding.node_id == node.id)
                    {
                        return binding.scope
                            != oi_kit_inference_core::speculative::SpeculativeCaptureScope::Target;
                    }
                    if self
                        .descriptor
                        .component_scopes
                        .iter()
                        .any(|scope| scope.node_id == node.id)
                    {
                        return true;
                    }
                    current = node
                        .parent
                        .as_ref()
                        .and_then(|parent| self.descriptor.node(parent));
                }
                false
            })
            .map(|node| node.id.clone())
            .collect();
        for point in &mut self.descriptor.observations.points {
            if scoped.contains(&point.node_id)
                && !point
                    .requirements
                    .contains(&ObservationRequirement::PredictionExecution)
            {
                point
                    .requirements
                    .push(ObservationRequirement::PredictionExecution);
            }
        }
    }
}

fn attention(heads: i32, kv: i32, dim: i32, policy: AttentionPolicy) -> AttentionAttributes {
    AttentionAttributes {
        head_sharing: Some(if heads == kv {
            HeadSharing::MultiHead
        } else if kv == 1 {
            HeadSharing::MultiQuery
        } else {
            HeadSharing::GroupedQuery
        }),
        query_heads: Some(heads as usize),
        key_value_heads: Some(kv as usize),
        key_head_dimension: Some(dim as usize),
        value_head_dimension: Some(dim as usize),
        receptive_field: Some(match policy {
            AttentionPolicy::Full => ReceptiveField::Full,
            AttentionPolicy::Sliding { window } => ReceptiveField::Sliding {
                window: window.get() as usize,
            },
        }),
        mechanism: Some(AttentionMechanism::Softmax),
        recurrent: Some(false),
        causal: Some(true),
        positional_encoding: Some(PositionalEncoding::Rotary),
        sink_logits: None,
    }
}

/// Projects the retained neural routing equation without establishing hook support.
fn declared_routing(
    selection: oi_kit_inference_nn::TopKGroupSelectionSpec,
    shared: i32,
) -> Option<MoeAttributes> {
    let score = match selection.scoring() {
        oi_kit_inference_nn::GroupScoring::Softmax => RoutingScoreTransform::Softmax,
        oi_kit_inference_nn::GroupScoring::SelectedSoftmax => {
            RoutingScoreTransform::SelectedSoftmax
        }
        oi_kit_inference_nn::GroupScoring::Sigmoid => RoutingScoreTransform::Sigmoid,
        oi_kit_inference_nn::GroupScoring::SqrtSoftplus => RoutingScoreTransform::SqrtSoftplus,
        _ => return None,
    };
    Some(moe(
        selection.group_count(),
        selection.top_k(),
        shared,
        selection.normalize_selected(),
        score,
    ))
}

fn moe(
    experts: i32,
    selected: i32,
    shared: i32,
    normalize: bool,
    score: RoutingScoreTransform,
) -> MoeAttributes {
    MoeAttributes {
        routed_experts: experts as usize,
        selected_experts: selected as usize,
        shared_experts: Some(shared as usize),
        shared_expert_width: None,
        shared_expert_gated: Some(false),
        granularity: Some(RoutingGranularity::Token),
        score_transform: Some(score),
        normalization: Some(if normalize {
            RoutingNormalization::SelectedSum
        } else {
            RoutingNormalization::None
        }),
    }
}
