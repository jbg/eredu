//! Separately leased character conditioning, speaker ingress and gated fusion.

use super::tts_conditioning_specs::{ConditioningDeclaration, Declaration};
use super::{
    config::TtsConfig,
    tts_conditioning::{CharacterBatch, CharacterDimensions, CharacterEmbedding, GatedFusion},
    tts_ingress::{
        shift_prompt_codes, validate_decode, validate_embedded, validate_prefill,
        ConditioningLanes, PromptLayout, SpeakerPrompt, TtsIngress,
    },
    tts_mog::{f32_shape, TtsError},
    tts_rvq_layered::RvqExecution,
};
use oi_kit_inference_core::BackendFailure;
use oi_kit_inference_core::SubmissionBackend;
use oi_kit_inference_nn::{
    DeclareLogicalParameters, DistributedNeuralBackend, NeuralBackend, Parameterized, Tensor,
};
use oi_kit_inference_runtime::{
    ArchitectureGroupKind, ArchitectureGroupPlacement, ArchitectureGroupTransport,
    ArchitectureMergeDestination, ArchitectureParameterDescription, ArchitectureStatePartitionPlan,
    ArchitectureStatePartitionRule, ComponentAdapter, ComponentDefinition, ComponentEquations,
    ComponentKernel, ComponentUnit, ExecutionGraph, ExecutionGroupSpec, ExecutionUnitAddress,
    ExecutionUnitLayout, LayeredForwardState, LayeredInvocation, LayerwisePolicy, LayerwiseRuntime,
    LocalModelLayout, MemberSharding, OwnedParameterGroupSpec, ParallelComponentKernel,
    ParameterGroupOwner, ParameterRole, ResidentRuntime, StatelessComponentState,
};
use std::marker::PhantomData;

pub(super) const CHARACTER: &str = "voicechat.tts.conditioning.character";
pub(super) const INGRESS: &str = "voicechat.tts.conditioning.ingress";
pub(super) const FUSION: &str = "voicechat.tts.conditioning.fusion";
/// Exact geometry of the three independent learned conditioning units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditioningDimensions {
    /// Character table, projection and optional flag geometry.
    pub character: CharacterDimensions,
    /// Fixed Aria prompt length.
    pub speaker_frames: i32,
}
impl ConditioningDimensions {
    /// Validates geometry without constructing native resources.
    pub fn new(character: CharacterDimensions, speaker_frames: i32) -> Result<Self, TtsError> {
        character.validate()?;
        if speaker_frames <= 0 {
            return Err(TtsError::Configuration("invalid speaker prompt length"));
        }
        Ok(Self {
            character,
            speaker_frames,
        })
    }
    /// Resolves normalized policy and admitted character/speaker dimensions.
    pub fn from_config(
        config: &TtsConfig,
        characters: i32,
        speaker_frames: i32,
    ) -> Result<Self, TtsError> {
        let size = |n| {
            i32::try_from(n).map_err(|_| {
                TtsError::Configuration("conditioning dimension exceeds tensor indexing")
            })
        };
        Self::new(
            CharacterDimensions {
                characters,
                width: size(config.character_encoder.hidden_size)?,
                output_width: size(config.backbone.hidden_size)?,
                use_continuation: config.use_subword_flag_emb,
                use_special: config.use_bos_eos_emb,
            },
            speaker_frames,
        )
    }
}
/// Exact tensor-parallel character and speech feature slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditioningLocalDimensions {
    /// First character feature on this rank.
    pub character_start: i32,
    /// Number of character features on this rank.
    pub character: i32,
    /// First speech feature on this rank.
    pub output_start: i32,
    /// Number of speech features on this rank.
    pub output: i32,
}
pub(crate) fn declared_local_dimensions(
    declaration: &Declaration,
    layout: &LocalModelLayout,
) -> Result<ConditioningLocalDimensions, TtsError> {
    let description = declared_parameters(declaration)?;
    let range = |name, width| {
        layout
            .tensor(name)
            .ok_or(TtsError::Configuration(
                "conditioning layout omits partition",
            ))?
            .expanded_logical_range(width)
            .map_err(TtsError::from)
    };
    let character = range(
        declaration.character.tokens.weight.id.as_str(),
        declaration.character.tokens.dimensions as usize,
    )?;
    let output = range(
        declaration.character.projection.weight.id.as_str(),
        declaration.character.projection.output as usize,
    )?;
    if character.is_empty() || output.is_empty() {
        return Err(TtsError::Configuration(
            "empty conditioning feature partition",
        ));
    }
    oi_kit_inference_runtime::validate_parameter_layout(
        description.groups().iter().map(|owned| owned.group()),
        layout,
        |group| {
            Ok::<_, TtsError>(oi_kit_inference_runtime::ParameterGroupSelection::Logical(
                group.partition_units().map(|_| {
                    if group.logical_name() == format!("{CHARACTER}.tokens") {
                        character.clone()
                    } else {
                        output.clone()
                    }
                }),
            ))
        },
    )?;
    Ok(ConditioningLocalDimensions {
        character_start: character.start as i32,
        character: character.len() as i32,
        output_start: output.start as i32,
        output: output.len() as i32,
    })
}

/// Shared conditioning choreography; phase invocations complete before another provider runs.
pub trait ConditioningExecution<B: NeuralBackend> {
    /// Identity certifying immutable parameters and deterministic encoder results.
    /// Replacing parameters, equations or execution resources changes the identity.
    /// Mutable and collective providers return `None`; cache hits skip their calls.
    fn immutable_parameters_identity(
        &self,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Option<&oi_kit_inference_core::resources::ResourceIdentity> {
        None
    }

    /// Exact selected geometry.
    fn dimensions(&self) -> ConditioningDimensions;
    /// Looks up packed character embeddings.
    fn character_embed(
        &mut self,
        batch: &CharacterBatch,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError>;
    /// Pools, projects, scatters and adds saved character flags.
    fn character_finish(
        &mut self,
        batch: &CharacterBatch,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError>;
    /// Applies prompt substitutions to previously projected feedback.
    #[allow(clippy::too_many_arguments)]
    fn prefill_embedded(
        &mut self,
        embedded: &B::Tensor,
        layout: &PromptLayout,
        speaker: SpeakerPrompt,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError>;
    /// Builds guidance lanes from previously projected feedback.
    fn decode_embedded(
        &mut self,
        embedded: &B::Tensor,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError>;
    /// Executes the released projected audio/text gate.
    fn fuse(
        &mut self,
        audio: &B::Tensor,
        text: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError>;
    /// Runs separate character phases around the caller's transformer; empty masks skip all phases.
    fn character_forward<F>(
        &mut self,
        batch: &CharacterBatch,
        backbone: F,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<B::Tensor>, TtsError>
    where
        F: FnOnce(&B::Tensor, &B::Tensor) -> Result<B::Tensor, TtsError>,
    {
        if batch.is_empty() {
            return Ok(None);
        }
        batch.validate_dimensions(self.dimensions().character)?;
        let embeddings = self.character_embed(batch, context)?;
        let mask = batch.attention_mask::<B::Tensor>(context)?;
        let hidden = backbone(&embeddings, &mask)?;
        self.character_finish(batch, &hidden, context).map(Some)
    }
    /// Shifts source codes, completes feedback execution, then acquires ingress.
    #[allow(clippy::too_many_arguments)]
    fn prefill<Z: RvqExecution<B>>(
        &mut self,
        feedback: &mut Z,
        codes: &B::Tensor,
        layout: &PromptLayout,
        speaker: SpeakerPrompt,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
        let d = self.dimensions();
        validate_prefill(
            codes,
            layout,
            speaker,
            d.speaker_frames,
            d.character.output_width,
            conditioning,
        )?;
        let shifted = shift_prompt_codes(codes, layout, context)?;
        let embedded = feedback.embed_codes(&shifted, context)?;
        self.prefill_embedded(&embedded, layout, speaker, conditioning, guidance, context)
    }
    /// Completes feedback execution before acquiring cached-decode ingress.
    fn decode<Z: RvqExecution<B>>(
        &mut self,
        feedback: &mut Z,
        codes: &B::Tensor,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
        validate_decode(
            codes,
            self.dimensions().character.output_width,
            conditioning,
        )?;
        let embedded = feedback.embed_codes(codes, context)?;
        self.decode_embedded(&embedded, conditioning, guidance, context)
    }
}
/// Independent learned conditioning units.
#[derive(Debug, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum ConditioningUnit<B: NeuralBackend> {
    /// Character embedding, pooling projection and saved flags.
    Character(CharacterEmbedding<B>),
    /// Speaker, BOS and null conditioning.
    Ingress(TtsIngress<B>),
    /// Final audio/text gated fusion.
    Fusion(GatedFusion<B>),
}

/// One conditioning phase, with immutable inputs retained until completion.
pub enum ConditioningInput<T> {
    /// Packed character lookup.
    CharacterEmbed(CharacterBatch),
    /// Character pooling and scatter.
    CharacterFinish(CharacterBatch, T),
    /// Speaker/BOS substitutions.
    Prefill {
        /// Projected, shifted prompt-code feedback.
        embedded: T,
        /// Validated host BOS and speaker-substitution positions.
        layout: PromptLayout,
        /// Fixed Aria or projected-code speaker conditioning.
        speaker: SpeakerPrompt,
        /// Optional character output for the conditional lane.
        conditioning: Option<T>,

        /// Whether to append the unconditional guidance lane.
        guidance: bool,
    },
    /// Cached guidance lanes.
    Decode {
        /// Projected previous-frame feedback.
        embedded: T,
        /// Optional character output for the conditional lane.
        conditioning: Option<T>,
        /// Whether to append the unconditional guidance lane.
        guidance: bool,
    },
    /// Learned audio/text gate.
    Fuse(T, T),
}
impl<T> ConditioningInput<T> {
    fn group(&self) -> usize {
        match self {
            Self::CharacterEmbed(_) | Self::CharacterFinish(..) => 0,
            Self::Prefill { .. } | Self::Decode { .. } => 1,
            Self::Fuse(..) => 2,
        }
    }
}
/// Exact immutable inputs and both candidate guidance lanes.
pub struct ConditioningForward<T> {
    input: ConditioningInput<T>,
    lanes: Option<ConditioningLanes<T>>,
}
impl<T> ConditioningForward<T> {
    /// Takes both lanes only after successful exact completion.
    pub fn into_lanes(self) -> Result<ConditioningLanes<T>, TtsError> {
        self.lanes.ok_or(TtsError::Configuration(
            "conditioning traversal omitted ingress",
        ))
    }
}
/// Shared graph for resident and bounded conditioning phases.
pub struct ConditioningKernel<B: NeuralBackend> {
    dimensions: ConditioningDimensions,
    declaration: Declaration,
    definition: ComponentDefinition,
    parallel: Option<(ConditioningLocalDimensions, LocalModelLayout)>,
    backend: PhantomData<fn() -> B>,
}
impl<B: NeuralBackend> ConditioningKernel<B> {
    /// Combines selected semantic equations with the validated component declaration.
    pub fn into_component(self) -> Result<ComponentAdapter<ComponentDefinition, Self>, TtsError> {
        Ok(ComponentAdapter::new(self.definition.clone(), self)?)
    }

    /// Retains validated scopes without learned parameter allocation.
    pub fn new(declaration: ConditioningDeclaration) -> Result<Self, TtsError> {
        let dimensions = declaration.dimensions();
        let (declaration, definition) = declaration.into_parts();
        Ok(Self {
            dimensions,
            declaration,
            definition,
            parallel: None,
            backend: PhantomData,
        })
    }
    /// Selects an exact retained rank-local parameter layout before materialization.
    pub fn new_parallel(
        declaration: ConditioningDeclaration,
        layout: &LocalModelLayout,
    ) -> Result<Self, TtsError> {
        let mut architecture = Self::new(declaration)?;
        let local = declared_local_dimensions(&architecture.declaration, layout)?;
        architecture.parallel = Some((local, layout.clone()));
        Ok(architecture)
    }
    /// Whether construction selected tensor-parallel parameters.
    pub fn is_parallel(&self) -> bool {
        self.parallel.is_some()
    }
    fn local(&self) -> ConditioningLocalDimensions {
        self.parallel
            .as_ref()
            .map(|(local, _)| *local)
            .unwrap_or(ConditioningLocalDimensions {
                character_start: 0,
                character: self.dimensions.character.width,
                output_start: 0,
                output: self.dimensions.character.output_width,
            })
    }
    /// Selected geometry.
    pub fn dimensions(&self) -> ConditioningDimensions {
        self.dimensions
    }
}
impl<B: NeuralBackend> ConditioningKernel<B> {
    fn begin_input(
        &mut self,
        input: ConditioningInput<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ConditioningForward<B::Tensor>>, TtsError> {
        let d = self.dimensions;
        let hidden = match &input {
            ConditioningInput::CharacterEmbed(batch) => {
                batch.validate_dimensions(d.character)?;
                B::Tensor::full_f32(0.0, &[], context)?
            }
            ConditioningInput::CharacterFinish(batch, hidden) => {
                batch.validate_dimensions(d.character)?;
                f32_shape(hidden, d.character.width)?;
                if hidden.shape()[..2] != batch.shape() {
                    return Err(TtsError::Shape("character hidden geometry mismatch"));
                }
                hidden.clone()
            }
            ConditioningInput::Prefill {
                embedded,
                layout,
                speaker,
                conditioning,
                ..
            } => {
                validate_embedded(embedded, d.character.output_width, conditioning.as_ref())?;
                if embedded.shape()[..2] != [layout.batch(), layout.frames()]
                    || (matches!(speaker, SpeakerPrompt::Aria)
                        && layout.frames() != d.speaker_frames)
                {
                    return Err(TtsError::Shape(
                        "speaker prompt and embedded feedback geometry disagree",
                    ));
                }
                embedded.clone()
            }
            ConditioningInput::Decode {
                embedded,
                conditioning,
                ..
            } => {
                validate_embedded(embedded, d.character.output_width, conditioning.as_ref())?;
                embedded.clone()
            }
            ConditioningInput::Fuse(audio, text) => {
                f32_shape(audio, d.character.output_width)?;
                f32_shape(text, d.character.output_width)?;
                if audio.shape() != text.shape() {
                    return Err(TtsError::Shape("audio/text fusion shape mismatch"));
                }
                audio.clone()
            }
        };
        Ok(LayeredForwardState {
            hidden,
            context: ConditioningForward { input, lanes: None },
        })
    }
}
pub(crate) fn declared_component_definition(
    declaration: &Declaration,
) -> Result<ComponentDefinition, TtsError> {
    let parameters = declared_parameters(declaration)?;
    let paths: Vec<String> = [CHARACTER, INGRESS, FUSION].map(str::to_owned).to_vec();
    let transport = (0..parameters.graph().groups().len())
        .map(|group| {
            let _ = group;
            ArchitectureGroupTransport {
                placement: ArchitectureGroupPlacement::Pipeline,
                kind: ArchitectureGroupKind::Projector,
                first_owner_static_roles: vec![],
                last_owner_static_roles: vec![],
                merge_destination: ArchitectureMergeDestination::LastOwner,
                parallel_subgroup: None,
                request_optional: false,
            }
        })
        .collect();
    Ok(ComponentDefinition::new(
        "voicechat.tts_conditioning",
        parameters,
        paths
            .into_iter()
            .map(|path| ComponentUnit { path, state: 0..0 })
            .collect(),
        transport,
        CHARACTER,
        vec![],
        StatelessComponentState::state_layout()?,
        ArchitectureStatePartitionPlan::new([ArchitectureStatePartitionRule::output_owner(0..1)]),
    )?)
}

fn conditioning_graph() -> Result<ExecutionGraph, TtsError> {
    Ok(ExecutionGraph::new(
        vec![
            ExecutionGroupSpec::root(CHARACTER),
            ExecutionGroupSpec::with_dependencies(INGRESS, [CHARACTER]),
            ExecutionGroupSpec::with_dependencies(FUSION, [INGRESS]),
        ],
        FUSION,
    )?)
}
pub(super) fn declared_parameters(
    d: &Declaration,
) -> Result<ArchitectureParameterDescription, TtsError> {
    let graph = conditioning_graph()?;
    let layout = ExecutionUnitLayout::new(&graph, [1, 1, 1])?;
    let mut owned = Vec::new();
    let mut push = |unit, spec| {
        owned.push(OwnedParameterGroupSpec::new(
            ParameterGroupOwner::execution_unit(
                layout.group_id(unit).expect("declared group").clone(),
                0,
            ),
            spec,
        ))
    };
    let c = &d.character;
    let i = &d.ingress;
    let f = &d.fusion;
    push(
        0,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{CHARACTER}.tokens"),
            ParameterRole::Channels,
            Some(c.tokens.dimensions as usize),
            &c.tokens,
            |_| MemberSharding::Partitioned { axis: 1 },
        )?,
    );
    push(
        0,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{CHARACTER}.projection"),
            ParameterRole::ColumnProjection,
            Some(c.projection.output as usize),
            &c.projection,
            |_| MemberSharding::Partitioned { axis: 0 },
        )?,
    );
    let mut flags = Vec::new();
    for spec in [&c.continuation, &c.special].into_iter().flatten() {
        flags.extend(spec.logical_parameters()?);
    }
    if !flags.is_empty() {
        push(
            0,
            oi_kit_inference_runtime::logical_parameter_group(
                format!("{CHARACTER}.flags"),
                ParameterRole::Replicated,
                None,
                &flags,
                |_| MemberSharding::Replicated,
            )?,
        );
    }
    push(
        1,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{INGRESS}.projection"),
            ParameterRole::ColumnProjection,
            Some(i.projection.shape[1] as usize),
            &i.projection,
            |_| MemberSharding::Partitioned { axis: 1 },
        )?,
    );
    let mut controls = Vec::new();
    for spec in [&i.bos, &i.null, &i.aria] {
        controls.extend(spec.logical_parameters()?);
    }
    push(
        1,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{INGRESS}.controls"),
            ParameterRole::Replicated,
            None,
            &controls,
            |_| MemberSharding::Replicated,
        )?,
    );
    let mut projections = f.audio.logical_parameters()?;
    projections.extend(f.text.logical_parameters()?);
    push(
        2,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{FUSION}.projections"),
            ParameterRole::ColumnProjection,
            Some(f.audio.output as usize),
            &projections,
            |_| MemberSharding::Partitioned { axis: 0 },
        )?,
    );
    let mut controls = f.gate.logical_parameters()?;
    controls.extend(f.residual_scale.logical_parameters()?);
    controls.extend(f.norm.logical_parameters()?);
    push(
        2,
        oi_kit_inference_runtime::logical_parameter_group(
            format!("{FUSION}.controls"),
            ParameterRole::Replicated,
            None,
            &controls,
            |_| MemberSharding::Replicated,
        )?,
    );
    Ok(ArchitectureParameterDescription::from_owned(
        &graph, &layout, owned,
    )?)
}

impl<B: NeuralBackend> ComponentKernel<B> for ConditioningKernel<B> {
    type Input<'a> = ConditioningInput<B::Tensor>;
    type Unit = ConditioningUnit<B>;
    type ForwardContext = ConditioningForward<B::Tensor>;
    type RetainedContextValues<'a>
        = std::vec::IntoIter<&'a B::Tensor>
    where
        B::Tensor: 'a;
    type Error = TtsError;

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, TtsError> {
        if state.global_layer_offset() != 0
            || *state.layout() != StatelessComponentState::state_layout()?
        {
            return Err(TtsError::Configuration(
                "conditioning stateless layout differs from selected identity",
            ));
        }
        Ok(oi_kit_inference_runtime::ModelStateIdentity::new(
            "nemotron_voicechat",
            "voicechat_conditioning",
            format!("{:?}", self.dimensions),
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
    ) -> Result<ConditioningUnit<B>, TtsError> {
        let group = address.group();

        Ok(match group {
            0 => ConditioningUnit::Character(CharacterEmbedding::new(
                self.declaration
                    .character
                    .clone()
                    .local(self.local().character, self.local().output)?,
                context,
            )?),
            1 => ConditioningUnit::Ingress(TtsIngress::new(
                self.declaration
                    .ingress
                    .clone()
                    .local(self.local().output)?,
                context,
            )?),
            _ => ConditioningUnit::Fusion(GatedFusion::new(
                self.declaration.fusion.clone().local(self.local().output)?,
                context,
            )?),
        })
    }

    fn executes_group(&self, group: usize, forward: &Self::ForwardContext) -> bool {
        group == forward.input.group()
    }

    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _: ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        let mut roots = Vec::with_capacity(4);
        match &forward.input {
            ConditioningInput::CharacterEmbed(_) => {}
            ConditioningInput::CharacterFinish(_, hidden) => roots.push(hidden),
            ConditioningInput::Prefill {
                embedded,
                conditioning,
                ..
            }
            | ConditioningInput::Decode {
                embedded,
                conditioning,
                ..
            } => {
                roots.push(embedded);
                roots.extend(conditioning.as_ref());
            }
            ConditioningInput::Fuse(audio, text) => {
                roots.push(audio);
                roots.push(text);
            }
        }
        if let Some(lanes) = &forward.lanes {
            roots.push(&lanes.audio);
            roots.push(&lanes.text);
        }
        roots.into_iter()
    }
}
impl<B: NeuralBackend> ComponentEquations<B, StatelessComponentState> for ConditioningKernel<B> {
    fn begin<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut StatelessComponentState,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, TtsError> {
        if self.is_parallel() {
            return Err(TtsError::Configuration(
                "sharded conditioning requires parallel execution",
            ));
        }
        self.begin_input(input, context)
    }
    fn begin_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        _: &mut StatelessComponentState,
        _: &mut Self::ForwardContext,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        match (group, dependencies.only()) {
            (0, None) => Ok(initial.clone()),
            (1 | 2, Some(one)) => Ok(one.clone()),
            _ => Err(TtsError::Configuration(
                "conditioning graph dependency mismatch",
            )),
        }
    }
    fn execute(
        &mut self,
        _address: ExecutionUnitAddress,
        unit: &mut ConditioningUnit<B>,
        _: &B::Tensor,
        _: &mut StatelessComponentState,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        if self.is_parallel() {
            return Err(TtsError::Configuration(
                "sharded conditioning requires parallel execution",
            ));
        }
        match (&forward.input, unit) {
            (ConditioningInput::CharacterEmbed(batch), ConditioningUnit::Character(character)) => {
                character.embed(batch, context)
            }
            (
                ConditioningInput::CharacterFinish(batch, hidden),
                ConditioningUnit::Character(character),
            ) => character.finish(batch, hidden, context),
            (
                ConditioningInput::Prefill {
                    embedded,
                    layout,
                    speaker,
                    conditioning,
                    guidance,
                },
                ConditioningUnit::Ingress(ingress),
            ) => {
                let lanes = ingress.prefill_embedded(
                    embedded,
                    layout,
                    *speaker,
                    conditioning.as_ref(),
                    *guidance,
                    context,
                )?;
                let audio = lanes.audio.clone();
                forward.lanes = Some(lanes);
                Ok(audio)
            }
            (
                ConditioningInput::Decode {
                    embedded,
                    conditioning,
                    guidance,
                },
                ConditioningUnit::Ingress(ingress),
            ) => {
                let lanes = ingress.decode_embedded(
                    embedded.clone(),
                    conditioning.as_ref(),
                    *guidance,
                    context,
                )?;
                let audio = lanes.audio.clone();
                forward.lanes = Some(lanes);
                Ok(audio)
            }
            (ConditioningInput::Fuse(audio, text), ConditioningUnit::Fusion(fusion)) => {
                fusion.forward(audio, text, context)
            }
            _ => Err(TtsError::Configuration(
                "leased conditioning unit differs from selected phase",
            )),
        }
    }
}

fn runtime_error<P: std::error::Error + Send + Sync + 'static>(
    error: oi_kit_inference_runtime::LayerwiseRuntimeError<TtsError, P>,
) -> TtsError {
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

/// Resident owner of the same three phase units and graph.
pub struct ResidentConditioning<B: NeuralBackend> {
    runtime: ResidentRuntime<
        ComponentAdapter<ComponentDefinition, ConditioningKernel<B>>,
        B,
        StatelessComponentState,
    >,
}
impl<B: NeuralBackend> ResidentConditioning<B> {
    /// Constructs the three unloaded learned units exactly once.
    pub fn new(
        dimensions: ConditioningDimensions,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, TtsError> {
        let declaration = ConditioningDeclaration::new(dimensions)?;
        let spec = declaration.spec();
        let character = CharacterEmbedding::new(spec.character.clone(), context)?;
        let ingress = TtsIngress::new(spec.ingress.clone(), context)?;
        let fusion = GatedFusion::new(spec.fusion.clone(), context)?;
        Self::from_parts(declaration, character, ingress, fusion)
    }
    /// Adopts previously materialized modules into ordinary resident traversal.
    pub fn from_parts(
        declaration: ConditioningDeclaration,
        character: CharacterEmbedding<B>,
        ingress: TtsIngress<B>,
        fusion: GatedFusion<B>,
    ) -> Result<Self, TtsError> {
        let dimensions = declaration.dimensions();
        let c = dimensions.character;
        if character.geometry() != (c, c.width, c.output_width)
            || ingress.geometry() != (c.output_width, dimensions.speaker_frames, c.output_width)
            || fusion.geometry() != (c.output_width, c.output_width)
        {
            return Err(TtsError::Configuration(
                "resident conditioning units differ from complete geometry",
            ));
        }
        let architecture = ConditioningKernel::new(declaration)?.into_component()?;
        let runtime = ResidentRuntime::from_units(
            architecture,
            vec![
                vec![ConditioningUnit::Character(character)],
                vec![ConditioningUnit::Ingress(ingress)],
                vec![ConditioningUnit::Fusion(fusion)],
            ],
        )
        .map_err(oi_kit_inference_runtime::ResidentUnitsError::into_architecture)?;
        Ok(Self { runtime })
    }
}
impl<B: NeuralBackend> std::fmt::Debug for ResidentConditioning<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentConditioning")
            .field(
                "dimensions",
                &self.runtime.architecture().kernel().dimensions(),
            )
            .finish()
    }
}
impl<B: NeuralBackend> Parameterized<B::Tensor> for ResidentConditioning<B> {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: oi_kit_inference_nn::ParameterVisitor<'a, B::Tensor>,
    {
        for group in self.runtime.units() {
            for unit in group {
                unit.visit_parameters(visitor);
            }
        }
    }
    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: oi_kit_inference_nn::ParameterVisitorMut<'a, B::Tensor>,
    {
        for group in self.runtime.units_mut() {
            for unit in group {
                unit.visit_parameters_mut(visitor);
            }
        }
    }
    fn set_trainable(&mut self, value: bool) {
        for group in self.runtime.units_mut() {
            for unit in group {
                unit.set_trainable(value);
            }
        }
    }
}

macro_rules! conditioning_methods {
    ($map:expr $(, $field:ident)?) => {
        fn dimensions(&self) -> ConditioningDimensions {
            self $(.$field)?.architecture().kernel().dimensions()
        }
        fn character_embed(
            &mut self,
            batch: &CharacterBatch,
            context: &<B::Tensor as Tensor>::Context,
        ) -> Result<B::Tensor, TtsError> {
            let mut state = StatelessComponentState::new()?;
            self $(.$field)?
                .invoke(
                    ConditioningInput::CharacterEmbed(batch.clone()),
                    &mut state,
                    context,
                )
                .map_err($map)
        }
        fn character_finish(
            &mut self,
            batch: &CharacterBatch,
            hidden: &B::Tensor,
            context: &<B::Tensor as Tensor>::Context,
        ) -> Result<B::Tensor, TtsError> {
            let mut state = StatelessComponentState::new()?;
            self $(.$field)?
                .invoke(
                    ConditioningInput::CharacterFinish(batch.clone(), hidden.clone()),
                    &mut state,
                    context,
                )
                .map_err($map)
        }
        fn prefill_embedded(
            &mut self,
            embedded: &B::Tensor,
            layout: &PromptLayout,
            speaker: SpeakerPrompt,
            conditioning: Option<&B::Tensor>,
            guidance: bool,
            context: &<B::Tensor as Tensor>::Context,
        ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
            let mut state = StatelessComponentState::new()?;
            self $(.$field)?
                .invoke_with_context(
                    ConditioningInput::Prefill {
                        embedded: embedded.clone(),
                        layout: layout.clone(),
                        speaker,
                        conditioning: conditioning.cloned(),
                        guidance,
                    },
                    &mut state,
                    context,
                )
                .map_err($map)?
                .1
                .into_lanes()
        }
        fn decode_embedded(
            &mut self,
            embedded: &B::Tensor,
            conditioning: Option<&B::Tensor>,
            guidance: bool,
            context: &<B::Tensor as Tensor>::Context,
        ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
            let mut state = StatelessComponentState::new()?;
            self $(.$field)?
                .invoke_with_context(
                    ConditioningInput::Decode {
                        embedded: embedded.clone(),
                        conditioning: conditioning.cloned(),
                        guidance,
                    },
                    &mut state,
                    context,
                )
                .map_err($map)?
                .1
                .into_lanes()
        }
        fn fuse(
            &mut self,
            audio: &B::Tensor,
            text: &B::Tensor,
            context: &<B::Tensor as Tensor>::Context,
        ) -> Result<B::Tensor, TtsError> {
            let mut state = StatelessComponentState::new()?;
            self $(.$field)?
                .invoke(
                    ConditioningInput::Fuse(audio.clone(), text.clone()),
                    &mut state,
                    context,
                )
                .map_err($map)
        }
    };
}
impl<B: NeuralBackend> ConditioningExecution<B> for ResidentConditioning<B> {
    conditioning_methods!(std::convert::identity, runtime);
}
impl<B, P> ConditioningExecution<B>
    for LayerwiseRuntime<
        ComponentAdapter<ComponentDefinition, ConditioningKernel<B>>,
        B,
        StatelessComponentState,
        P,
    >
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    conditioning_methods!(runtime_error);
}

impl<B: DistributedNeuralBackend> ConditioningKernel<B> {
    /// Checks the retained physical layout against the actual communicator before acquisition.
    pub fn validate_parallel(&self, parallel: &B::ParallelContext) -> Result<(), TtsError> {
        let (_, selected) = self.parallel.as_ref().ok_or(TtsError::Configuration(
            "parallel conditioning requires rank-local construction",
        ))?;
        let description = self.definition.parameters();
        oi_kit_inference_runtime::validate_tensor_parallel_layout(
            "voicechat.tts.conditioning",
            description,
            selected,
            B::parallel_size(parallel),
            B::parallel_rank(parallel),
        )?;
        Ok(())
    }
}

fn gather_features<B: DistributedNeuralBackend>(
    local: Result<B::Tensor, TtsError>,
    start: i32,
    width: i32,
    parallel: &B::ParallelContext,
    context: &<B::Tensor as Tensor>::Context,
    agree: impl FnOnce(bool) -> Result<bool, TtsError>,
) -> Result<B::Tensor, TtsError> {
    let padded = (|| {
        let local = local?;
        let mut shape = local.shape().to_vec();
        let axis = shape.len().checked_sub(1).ok_or(TtsError::Shape(
            "conditioning projection must have feature axis",
        ))?;
        let end = start + shape[axis];
        if start < 0 || end > width {
            return Err(TtsError::Shape(
                "conditioning projection exceeds feature partition",
            ));
        }
        let mut pieces = Vec::with_capacity(3);
        if start > 0 {
            shape[axis] = start;
            pieces.push(B::Tensor::full_f32(0.0, &shape, context)?);
        }
        pieces.push(local);
        if end < width {
            shape[axis] = width - end;
            pieces.push(B::Tensor::full_f32(0.0, &shape, context)?);
        }
        Ok::<_, TtsError>(B::Tensor::concatenate(&pieces, -1, context)?)
    })();
    let accepted = agree(padded.is_ok());
    let padded = padded?;
    if !accepted? {
        return Err(TtsError::Configuration(
            "conditioning peer rejected collective preparation",
        ));
    }
    Ok(B::sum_parallel(padded, parallel, context)?)
}

impl<B: DistributedNeuralBackend>
    ParallelComponentKernel<B, oi_kit_inference_runtime::StatelessComponentState>
    for ConditioningKernel<B>
{
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut StatelessComponentState,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, TtsError> {
        self.validate_parallel(parallel)?;
        self.begin_input(input, context)
    }
    fn execute_parallel(
        &mut self,
        _address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        _: &B::Tensor,
        _: &mut StatelessComponentState,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        self.execute_coordinated(unit, forward, parallel, context, |_, ready| Ok(ready))
    }
}

impl<B: DistributedNeuralBackend> ConditioningKernel<B> {
    fn execute_coordinated(
        &mut self,
        unit: &mut ConditioningUnit<B>,
        forward: &mut ConditioningForward<B::Tensor>,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        mut agree: impl FnMut([u64; 8], bool) -> Result<bool, TtsError>,
    ) -> Result<B::Tensor, TtsError> {
        let local = self.local();
        let mut ordinal = 0;
        let mut agree_next = |ready| {
            let current = ordinal;
            ordinal += 1;
            agree([0x434f4e4447415448, current, 0, 0, 0, 0, 0, 0], ready)
        };
        let gather = |value| {
            gather_features::<B>(
                value,
                local.output_start,
                self.dimensions.character.output_width,
                parallel,
                context,
                &mut agree_next,
            )
        };
        match (&forward.input, unit) {
            (ConditioningInput::CharacterEmbed(batch), ConditioningUnit::Character(character)) => {
                gather_features::<B>(
                    character.embed(batch, context),
                    local.character_start,
                    self.dimensions.character.width,
                    parallel,
                    context,
                    &mut agree_next,
                )
            }
            (
                ConditioningInput::CharacterFinish(batch, hidden),
                ConditioningUnit::Character(character),
            ) => character.finish_with_projection(batch, hidden, context, gather),
            (
                ConditioningInput::Prefill {
                    embedded,
                    layout,
                    speaker,
                    conditioning,
                    guidance,
                },
                ConditioningUnit::Ingress(ingress),
            ) => {
                let lanes = ingress.prefill_with_projection(
                    embedded,
                    layout,
                    *speaker,
                    conditioning.as_ref(),
                    *guidance,
                    context,
                    gather,
                )?;
                let audio = lanes.audio.clone();
                forward.lanes = Some(lanes);
                Ok(audio)
            }
            (
                ConditioningInput::Decode {
                    embedded,
                    conditioning,
                    guidance,
                },
                ConditioningUnit::Ingress(ingress),
            ) => {
                let lanes = ingress.decode_embedded(
                    embedded.clone(),
                    conditioning.as_ref(),
                    *guidance,
                    context,
                )?;
                let audio = lanes.audio.clone();
                forward.lanes = Some(lanes);
                Ok(audio)
            }
            (ConditioningInput::Fuse(audio, text), ConditioningUnit::Fusion(fusion)) => {
                fusion.forward_with_projection(audio, text, context, gather)
            }
            _ => Err(TtsError::Configuration(
                "leased conditioning unit differs from selected phase",
            )),
        }
    }
}

/// Bound character, ingress and fusion units with an optional tensor cohort.
pub struct BoundConditioning<B, P, C>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>>,
{
    units: oi_kit_inference_runtime::BoundStatelessComponent<
        ComponentAdapter<ComponentDefinition, ConditioningKernel<B>>,
        B,
        P,
        C,
    >,
}

impl<B, P, C> BoundConditioning<B, P, C>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>>,
{
    pub(super) fn new(
        units: oi_kit_inference_runtime::BoundStatelessComponent<
            ComponentAdapter<ComponentDefinition, ConditioningKernel<B>>,
            B,
            P,
            C,
        >,
    ) -> Self {
        Self { units }
    }
}

impl<B, P, C> oi_kit_inference_runtime::UnitPolicyResidency for BoundConditioning<B, P, C>
where
    B: SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>> + oi_kit_inference_runtime::UnitPolicyResidency,
    P::Error: std::fmt::Display,
{
    fn residency(&self) -> Result<oi_kit_inference_runtime::ResidencyReport, BackendFailure> {
        self.units.residency()
    }

    fn dense_stream_report(
        &self,
    ) -> Result<Option<oi_kit_inference_runtime::DenseDiskStreamReport>, BackendFailure> {
        self.units.dense_stream_report()
    }
}

impl<B, P, C> BoundConditioning<B, P, C>
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
    C: oi_kit_inference_runtime::LayeredTensorCohort<B>,
{
    fn execute(
        &mut self,
        input: ConditioningInput<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, ConditioningForward<B::Tensor>), TtsError> {
        let (runtime, cohort) = self.units.parts_mut();
        let mut state = StatelessComponentState::new()?;
        if let Some(cohort) = cohort {
            let (phase, shape, guidance) = match &input {
                ConditioningInput::CharacterEmbed(batch) => {
                    (0, [batch.shape()[0], batch.shape()[1], 0], false)
                }
                ConditioningInput::CharacterFinish(_, hidden) => {
                    (1, agreement_shape(hidden), false)
                }
                ConditioningInput::Prefill {
                    embedded,
                    speaker,
                    guidance,
                    ..
                } => {
                    let phase = match speaker {
                        SpeakerPrompt::Aria => 2,
                        SpeakerPrompt::ProjectedCodes => 3,
                    };
                    (phase, agreement_shape(embedded), *guidance)
                }
                ConditioningInput::Decode {
                    embedded, guidance, ..
                } => (4, agreement_shape(embedded), *guidance),
                ConditioningInput::Fuse(audio, _) => (5, agreement_shape(audio), false),
            };
            if !cohort.agree(
                [
                    0x434f4e44494e5054,
                    phase,
                    shape[0] as u64,
                    shape[1] as u64,
                    shape[2] as u64,
                    u64::from(guidance),
                    0,
                    0,
                ],
                true,
                context,
            )? {
                return Err(TtsError::Configuration(
                    "conditioning cohort invocation differs",
                ));
            }
            runtime
                .forward_parallel_with_unit_executor_and_traversal_hook(
                    input,
                    &mut state,
                    cohort.parallel_context(),
                    context,
                    |architecture, _, _, unit, _, _, forward, parallel, context| {
                        architecture.kernel_mut().execute_coordinated(
                            unit,
                            forward,
                            parallel,
                            context,
                            |descriptor, ready| {
                                cohort.agree(descriptor, ready, context).map_err(Into::into)
                            },
                        )
                    },
                    &mut cohort.traversal_hook(),
                )
                .map_err(runtime_error)
        } else {
            runtime
                .invoke_with_context(input, &mut state, context)
                .map_err(runtime_error)
        }
    }
}

fn agreement_shape<T: Tensor>(tensor: &T) -> [i32; 3] {
    tensor.shape().try_into().unwrap_or([-1; 3])
}

impl<B, P, C> ConditioningExecution<B> for BoundConditioning<B, P, C>
where
    B: DistributedNeuralBackend
        + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>,
    P: LayerwisePolicy<B, ConditioningUnit<B>>
        + oi_kit_inference_runtime::ImmutableParameterPolicy<B>,
    P::Error: std::error::Error + Send + Sync + 'static,
    C: oi_kit_inference_runtime::LayeredTensorCohort<B>,
{
    fn immutable_parameters_identity(
        &self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Option<&oi_kit_inference_core::resources::ResourceIdentity> {
        self.units.immutable_parameters_identity(context)
    }

    fn dimensions(&self) -> ConditioningDimensions {
        self.units.architecture().kernel().dimensions()
    }

    fn character_embed(
        &mut self,
        batch: &CharacterBatch,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        self.execute(ConditioningInput::CharacterEmbed(batch.clone()), context)
            .map(|(output, _)| output)
    }

    fn character_finish(
        &mut self,
        batch: &CharacterBatch,
        hidden: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        self.execute(
            ConditioningInput::CharacterFinish(batch.clone(), hidden.clone()),
            context,
        )
        .map(|(output, _)| output)
    }

    fn prefill_embedded(
        &mut self,
        embedded: &B::Tensor,
        layout: &PromptLayout,
        speaker: SpeakerPrompt,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
        self.execute(
            ConditioningInput::Prefill {
                embedded: embedded.clone(),
                layout: layout.clone(),
                speaker,
                conditioning: conditioning.cloned(),
                guidance,
            },
            context,
        )?
        .1
        .into_lanes()
    }

    fn decode_embedded(
        &mut self,
        embedded: &B::Tensor,
        conditioning: Option<&B::Tensor>,
        guidance: bool,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<ConditioningLanes<B::Tensor>, TtsError> {
        self.execute(
            ConditioningInput::Decode {
                embedded: embedded.clone(),
                conditioning: conditioning.cloned(),
                guidance,
            },
            context,
        )?
        .1
        .into_lanes()
    }

    fn fuse(
        &mut self,
        audio: &B::Tensor,
        text: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, TtsError> {
        self.execute(
            ConditioningInput::Fuse(audio.clone(), text.clone()),
            context,
        )
        .map(|(output, _)| output)
    }
}
