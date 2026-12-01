//! Architecture-owned inspection and preparation of external draft assistants.

use oi_kit_inference_core::speculative::assistant::ExternalAssistantBinder;
mod parameters;
use oi_kit_inference_runtime::speculative::{
    ConditionedAssistantExecutor, ExternalAssistantTarget,
};
pub use parameters::AssistantParameterDeclarations;
mod capture_placement;
mod construction;
use construction::NormalizedExternalAssistant;
use oi_kit_inference_runtime::speculative::{AssistantDispatch, TypedAssistant};
use oi_kit_inference_runtime::speculative::{
    ExternalAssistantConstruction, PreparedAssistantBinding, SelectedAssistantExecutor,
};
mod static_placement;
pub use capture_placement::PreparedTargetCapturePlacement;
pub use oi_kit_inference_runtime::speculative::{
    ExternalAssistantExecutionMechanisms, ExternalAssistantExecutorVisitor, ExternalAssistantModel,
    ExternalAssistantTensorPlacement, ExternalAssistantTransfer, PreparedExternalTargetOperation,
};
pub use static_placement::PreparedTargetStaticPlacement;
pub(crate) use static_placement::TargetStaticDescription;
mod execution_plan;
pub use execution_plan::{prepare_execution_plan_assistant, PreparedExternalAssistantExecution};

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    marker::PhantomData,
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
};

use oi_kit_inference_checkpoint::{
    recipe::RecipeCatalog,
    schema::{SafetensorsCheckpointPlan, TensorRequirement},
    store::{CheckpointSource, StoreError, TensorMetadata, TensorSourceProvenance},
    validation::{resolve_gguf_plan, resolve_safetensors_plan, ResolvedCheckpointPlan},
    LinearFormat, WeightQuantization,
};
use oi_kit_inference_core::{
    artifact::{ArtifactError, ArtifactIdentity, DeferredArtifactIdentity},
    checkpoint::TensorCatalog,
    ArtifactFormat, LoadingProtocol, ModelConfiguration, ModelConfigurationResolver,
    ParallelRankTopology, ResolvedModelConfiguration, TokenizerCompatibilityProof,
};
use oi_kit_inference_gguf::{Checkpoint, MetadataValue};
use serde_json::Value;

use crate::{gemma4, inkling2_loop, muse};
use inkling2_loop::{DsparkAssistantGeometry, Inkling2DsparkAssistant};
use muse::assistant::integration::{
    MuseAssistantConfig, MuseAssistantConstruction, MuseAssistantModule,
    MuseAssistantParameterDefinition,
};

use oi_kit_inference_runtime::{
    local_parameter_acquisition_units, order_parameter_acquisition_units,
    parameter_acquisition_units, ParameterAcquisitionUnit, ReplicatedTextMaterializationTask,
    ReplicatedTextOutputCompanion, ReplicatedTextParameterRole, ReplicatedTextPhysicalSource,
    SpeculativeArchitectureCompatibilityProof, SpeculativeCaptureEntry, SpeculativeCaptureSchema,
    SpeculativeIdentity, SpeculativeMechanism, SpeculativeMechanismRequirements,
    SpeculativePlacementRequest, SpeculativeRealizationRequirements, SpeculativeSelectionRequest,
    SpeculativeStateCacheIdentityIngredients, SpeculativeStrategyRequirements,
    WeightLoweringDescriptor, WeightLoweringKind,
};

pub use oi_kit_inference_runtime::speculative::{
    ExternalAssistantCache, ExternalAssistantCacheCheckpoint, ExternalAssistantObservers,
    EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH,
    EXTERNAL_ASSISTANT_VERIFICATION_LOGITS_OBSERVATION_PATH,
};

/// Architecture-owned ordinary-target facts needed to admit an external assistant.
#[derive(Debug, Clone)]
pub enum ExternalAssistantTargetProfile {
    /// Gemma text target configuration.
    Gemma4(gemma4::FamilyConfig),
    /// Normalized Muse target configuration, retaining its distinct released identity.
    Muse(muse::DecoderConfig),
    /// Inkling 2 target with its published DSpark declaration.
    Inkling2(inkling2_loop::DsparkTargetProfile),
}

impl ExternalAssistantTargetProfile {
    /// Returns the architecture-owned stable target profile and geometry identity.
    pub fn speculative_identity(&self) -> Result<SpeculativeIdentity, ArtifactError> {
        let identity = match self {
            Self::Gemma4(config) => format!(
                "gemma4-target/profile={};geometry={}",
                config.model_type,
                config.architecture_fingerprint()
            ),
            Self::Muse(config) => format!(
                "{}-target/profile={};geometry={}",
                match config.identity {
                    muse::MuseIdentity::Glimmer => "muse-glimmer",
                    muse::MuseIdentity::Spark => "muse-spark",
                },
                config.identity.text_model_type(),
                config.architecture_fingerprint()
            ),
            Self::Inkling2(config) => format!(
                "inkling2-dspark-target/geometry={}",
                inkling2_loop::prompt_cache_fingerprint(&config.text),
            ),
        };
        external_contract_identity(identity)
    }

    /// Returns the architecture-declared upper bound for capture sequence geometry.
    pub fn maximum_capture_sequence_length(&self) -> Result<NonZeroUsize, ArtifactError> {
        let maximum = match self {
            Self::Gemma4(config) => config.text.max_position_embeddings,
            Self::Muse(config) => config.max_position_embeddings,
            Self::Inkling2(config) => {
                return config
                    .maximum_sequence()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| {
                        invalid_assistant("Inkling 2 target has no capture sequence bound")
                    });
            }
        };
        usize::try_from(maximum)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| invalid_assistant("external target maximum sequence length is invalid"))
    }
}

/// Inspected checkpoint source consumed by a concrete assistant materializer.
#[derive(Debug, Clone)]
pub enum ExternalAssistantCheckpoint {
    /// Header-inspected Hugging Face SafeTensors directory.
    SafeTensors {
        /// Submitted artifact directory containing the admitted payload members.
        source: PathBuf,
        /// Independently admitted SafeTensors member sets.
        members: Vec<AssistantSafetensorsMember>,
        /// Target root required by a companion that borrows target weights.
        target_root: Option<PathBuf>,
    },
    /// Header-inspected and architecture-admitted GGUF checkpoint.
    Gguf {
        /// Portable checkpoint handle retained from inspection.
        checkpoint: Checkpoint,
        /// Exact architecture layout selected during admission.
        resolution: ResolvedCheckpointPlan,
        /// Canonical physical-to-logical tensor mapping resolved during admission.
        tensor_mapping: Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
    },
}

/// One schema-scoped SafeTensors member set in an assistant checkpoint.
#[derive(Debug, Clone)]
pub struct AssistantSafetensorsMember {
    role: &'static str,
    shards: oi_kit_inference_checkpoint::safetensors::SafetensorsShards,
    catalog: TensorCatalog,
    plan: SafetensorsCheckpointPlan,
    resolution: ResolvedCheckpointPlan,
}

impl AssistantSafetensorsMember {
    fn admit(
        role: &'static str,
        shards: oi_kit_inference_checkpoint::safetensors::SafetensorsShards,
        catalog: TensorCatalog,
        plan: SafetensorsCheckpointPlan,
    ) -> Result<Self, ArtifactError> {
        let resolution = resolve_safetensors_plan(
            &crate::configuration::PortableSafetensorsCatalog(&catalog),
            &plan,
        )
        .map_err(|failure| {
            invalid_assistant(format!(
                "external assistant {role} checkpoint contract did not resolve: {failure:?}"
            ))
        })?;
        Ok(Self {
            role,
            shards,
            catalog,
            plan,
            resolution,
        })
    }

    fn open(
        self,
        readers: usize,
    ) -> Result<oi_kit_inference_checkpoint::store::SharedCheckpointSource, ArtifactError> {
        oi_kit_inference_core::artifact::open_prepared_safetensors_artifact(
            &self.catalog,
            self.shards,
            self.resolution,
            readers,
        )
    }
}

impl ExternalAssistantCheckpoint {
    fn speculative_identities(
        &self,
        assistant_profile: &SpeculativeIdentity,
    ) -> Result<(SpeculativeIdentity, SpeculativeIdentity), ArtifactError> {
        match self {
            Self::SafeTensors { members, .. } => {
                let contracts = members
                    .iter()
                    .map(|member| {
                        format!(
                            "{}:plan={:?};resolution={:?}",
                            member.role, member.plan, member.resolution
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(";");
                let artifact = external_contract_identity(format!(
                    "admission/safetensors/profile={};{contracts}",
                    assistant_profile.as_str(),
                ))?;
                let format = external_contract_identity(format!(
                    "safetensors/profile={};{contracts}",
                    assistant_profile.as_str(),
                ))?;
                Ok((artifact, format))
            }
            Self::Gguf {
                checkpoint: _,
                resolution,
                tensor_mapping,
            } => {
                let mapping = tensor_mapping
                    .iter()
                    .map(|tensor| {
                        format!(
                            "{}:{}:{}:{:?}:{:?}",
                            tensor.physical_name,
                            tensor.original_name,
                            tensor.layout.name,
                            tensor.layout.shape,
                            tensor.layout.dtype
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(";");
                let artifact = external_contract_identity(format!(
                    "admission/gguf/profile={};resolution={resolution:?};mapping={mapping}",
                    assistant_profile.as_str(),
                ))?;
                let format = external_contract_identity(format!(
                    "gguf/profile={};resolution={resolution:?};mapping={mapping}",
                    assistant_profile.as_str(),
                ))?;
                Ok((artifact, format))
            }
        }
    }
}

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// Architecture-owned type identity for one prepared external assistant.
///
/// This trait is sealed so exhaustive family dispatch remains internal to this
/// crate. Materializers receive its associated configuration through one
/// generic visitor method and never match an assistant-family enum.
#[allow(private_bounds)]
pub trait ExternalAssistantArchitecture:
    sealed::Sealed + ExternalAssistantConstruction<Geometry = PreparedAssistantModule<Self>>
{
    /// Retained family construction authority, independent of target invocation state.
    type ParameterDefinition: Clone + std::fmt::Debug;
    /// Complete neural construction geometry after target compatibility is proven.
    type ModuleConfig: Clone + std::fmt::Debug;

    /// Retained resource equations, absent when the assistant projection is unimplemented.
    fn memory_topology(
        _config: &Self::ModuleConfig,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::ConditionedPredictionTopology>,
        oi_kit_inference_nn::Error,
    > {
        Ok(None)
    }

    /// Normalizes construction without opening payloads or binding native resources.
    fn module_config(
        config: &Self::Config,
        definition: &Self::ParameterDefinition,
        target: Option<&ExternalAssistantTargetProfile>,
    ) -> Result<Self::ModuleConfig, String>;

    /// Canonical unit construction, or a separately constructed resident module.
    fn execution_unit_layout(
        config: &Self::ModuleConfig,
    ) -> Result<Option<oi_kit_inference_runtime::ExecutionUnitLayout>, oi_kit_inference_nn::Error>;

    /// Architecture identity whose tokenizer contract the assistant shares.
    fn tokenizer_model_type(config: &Self::Config) -> &'static str;

    /// Tokenizer ownership declared by the trained architecture before native construction.
    fn tokenizer_source(
        config: &Self::Config,
    ) -> crate::external_draft::ExternalDraftTokenizerSource {
        crate::external_draft::ExternalDraftTokenizerSource::Artifact {
            model_type: Self::tokenizer_model_type(config),
        }
    }

    /// Stable artifact identity carried by the normalized configuration.
    fn configuration_model_type(config: &Self::Config) -> &str;

    /// Checkpoint-declared weight encoding before optional load-time conversion.
    fn quantization(
        config: &Self::Config,
    ) -> Option<oi_kit_inference_checkpoint::WeightQuantization>;

    /// Derives the module configuration for explicit load-time quantization.
    fn load_time_quantization(
        config: &Self::Config,
        definition: &Self::ParameterDefinition,
        quantization: oi_kit_inference_checkpoint::WeightQuantization,
    ) -> Result<Self::Config, String>;

    /// Applies exact per-parameter formats discovered in a GGUF container.
    fn with_checkpoint_formats(
        config: &Self::Config,
        definition: &Self::ParameterDefinition,
        formats: HashMap<String, oi_kit_inference_checkpoint::WeightQuantization>,
    ) -> Result<Self::Config, String>;

    /// Retains the family's typed neural construction scopes before payload access.
    fn parameter_definition(config: &Self::Config) -> Result<Self::ParameterDefinition, String>;
    /// Prepares selected construction authority from the admitted source definition.
    fn selected_parameter_definition(
        source: &Self::ParameterDefinition,
        config: &Self::Config,
    ) -> Result<Self::ParameterDefinition, String>;

    /// Borrows logical slots and acquisition owners projected from that definition.
    fn parameter_declarations(
        definition: &Self::ParameterDefinition,
    ) -> &AssistantParameterDeclarations;

    /// Physical layout extensions reference retained logical identities.
    fn source_recipes(
        _definition: &Self::ParameterDefinition,
        _catalog: &dyn RecipeCatalog,
    ) -> Result<BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>, String>
    {
        Ok(BTreeMap::new())
    }
}

#[derive(Debug, Clone, Copy)]
/// Gemma 4 external-assistant architecture marker used by typed dispatch.
pub struct Gemma4AssistantArchitecture;

impl sealed::Sealed for Gemma4AssistantArchitecture {}

impl ExternalAssistantModel for Gemma4AssistantArchitecture {
    type Config = gemma4::AssistantConfig;
    type Unit<B>
        = gemma4::DenseBlock<B>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    type Execution<B, P>
        = gemma4::Assistant<B>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    fn parameter_policy<B, P>(_execution: &Self::Execution<B, P>) -> Option<&P>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        None
    }
}

impl ExternalAssistantConstruction for Gemma4AssistantArchitecture {
    type Geometry = PreparedAssistantModule<Self>;
    type Module<B>
        = gemma4::Assistant<B>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    fn build_execution_unit<B>(
        construction: &Self::Geometry,
        ordinal: usize,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Unit<B>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        construction.definition.build_unit::<B>(ordinal, context)
    }
    fn into_execution<B, P>(
        module: Self::Module<B>,
        _policy: impl FnOnce(Vec<Self::Unit<B>>) -> P,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Execution<B, P>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        Ok(module)
    }
    fn module<B>(
        construction: Self::Geometry,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Module<B>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        gemma4::Assistant::new(&construction.definition, context)
    }
}

impl ExternalAssistantArchitecture for Gemma4AssistantArchitecture {
    type ParameterDefinition = gemma4::AssistantDefinition;
    type ModuleConfig = gemma4::AssistantConfig;
    fn module_config(
        config: &Self::Config,
        _definition: &Self::ParameterDefinition,
        _target: Option<&ExternalAssistantTargetProfile>,
    ) -> Result<Self::ModuleConfig, String> {
        Ok(config.clone())
    }
    fn execution_unit_layout(
        _config: &Self::ModuleConfig,
    ) -> Result<Option<oi_kit_inference_runtime::ExecutionUnitLayout>, oi_kit_inference_nn::Error>
    {
        Ok(None)
    }

    fn tokenizer_source(_: &Self::Config) -> crate::external_draft::ExternalDraftTokenizerSource {
        crate::external_draft::ExternalDraftTokenizerSource::Target
    }

    fn tokenizer_model_type(_config: &Self::Config) -> &'static str {
        "gemma4"
    }

    fn configuration_model_type(config: &Self::Config) -> &str {
        &config.model_type
    }

    fn quantization(
        config: &Self::Config,
    ) -> Option<oi_kit_inference_checkpoint::WeightQuantization> {
        config.quantization
    }

    fn load_time_quantization(
        config: &Self::Config,
        _definition: &Self::ParameterDefinition,
        quantization: oi_kit_inference_checkpoint::WeightQuantization,
    ) -> Result<Self::Config, String> {
        config
            .load_time_quantization(quantization)
            .map_err(|error| error.to_string())
    }

    fn with_checkpoint_formats(
        _config: &Self::Config,
        definition: &Self::ParameterDefinition,
        formats: HashMap<String, oi_kit_inference_checkpoint::WeightQuantization>,
    ) -> Result<Self::Config, String> {
        definition
            .with_checkpoint_formats(formats)
            .map_err(|error| error.to_string())
    }

    fn parameter_definition(config: &Self::Config) -> Result<Self::ParameterDefinition, String> {
        gemma4::AssistantDefinition::new(config.clone()).map_err(|error| error.to_string())
    }

    fn selected_parameter_definition(
        source: &Self::ParameterDefinition,
        config: &Self::Config,
    ) -> Result<Self::ParameterDefinition, String> {
        source
            .project_formats(config.clone())
            .map_err(|error| error.to_string())
    }

    fn parameter_declarations(
        definition: &Self::ParameterDefinition,
    ) -> &AssistantParameterDeclarations {
        definition.parameter_declarations()
    }

    fn source_recipes(
        definition: &Self::ParameterDefinition,
        catalog: &dyn RecipeCatalog,
    ) -> Result<BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>, String>
    {
        definition.source_recipes(catalog)
    }
}

#[derive(Debug, Clone, Copy)]
/// Shared Muse assistant architecture marker preserving distinct checkpoint identities.
pub struct MuseAssistantArchitecture;

impl sealed::Sealed for MuseAssistantArchitecture {}

impl ExternalAssistantModel for MuseAssistantArchitecture {
    type Config = MuseAssistantConfig;
    type Unit<B>
        = muse::assistant::execution::MuseAssistantUnit<B>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    type Execution<B, P>
        = MuseAssistantModule<B, P>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    fn parameter_policy<B, P>(execution: &Self::Execution<B, P>) -> Option<&P>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        Some(execution.policy())
    }
}

impl ExternalAssistantConstruction for MuseAssistantArchitecture {
    type Geometry = PreparedAssistantModule<Self>;
    type Module<B>
        = MuseAssistantModule<B>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone;
    fn build_execution_unit<B>(
        construction: &Self::Geometry,
        ordinal: usize,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Unit<B>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        construction
            .config()
            .execution_definition()
            .build_unit::<B>(ordinal, context)
    }
    fn into_execution<B, P>(
        module: Self::Module<B>,
        policy: impl FnOnce(Vec<Self::Unit<B>>) -> P,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Execution<B, P>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        let (definition, units) = module.into_parts();
        Ok(MuseAssistantModule::new(
            definition,
            policy(
                units
                    .into_units()
                    .map_err(oi_kit_inference_nn::Error::backend_source)?,
            ),
        ))
    }
    fn module<B>(
        construction: Self::Geometry,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Self::Module<B>, oi_kit_inference_nn::Error>
    where
        B: oi_kit_inference_nn::GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + Clone,
    {
        construction.parameter_declarations().validate()?;
        construction.config.module(context)
    }
}

impl ExternalAssistantArchitecture for MuseAssistantArchitecture {
    fn memory_topology(
        config: &Self::ModuleConfig,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::ConditionedPredictionTopology>,
        oi_kit_inference_nn::Error,
    > {
        config.execution_definition().memory_topology().map(Some)
    }
    type ParameterDefinition = MuseAssistantParameterDefinition;
    type ModuleConfig = MuseAssistantConstruction;
    fn module_config(
        _config: &Self::Config,
        definition: &Self::ParameterDefinition,
        target: Option<&ExternalAssistantTargetProfile>,
    ) -> Result<Self::ModuleConfig, String> {
        definition.construction(match target {
            Some(ExternalAssistantTargetProfile::Muse(target)) => Some(target),
            _ => None,
        })
    }
    fn execution_unit_layout(
        config: &Self::ModuleConfig,
    ) -> Result<Option<oi_kit_inference_runtime::ExecutionUnitLayout>, oi_kit_inference_nn::Error>
    {
        Ok(Some(config.execution_definition().unit_layout().clone()))
    }

    fn tokenizer_model_type(config: &Self::Config) -> &'static str {
        config.tokenizer_model_type()
    }

    fn tokenizer_source(
        config: &Self::Config,
    ) -> crate::external_draft::ExternalDraftTokenizerSource {
        use crate::external_draft::ExternalDraftTokenizerSource;
        match config {
            MuseAssistantConfig::Spark(_) => ExternalDraftTokenizerSource::Target,
            MuseAssistantConfig::Glimmer(_) => ExternalDraftTokenizerSource::Artifact {
                model_type: config.tokenizer_model_type(),
            },
        }
    }

    fn configuration_model_type(config: &Self::Config) -> &str {
        config.model_type()
    }

    fn quantization(
        config: &Self::Config,
    ) -> Option<oi_kit_inference_checkpoint::WeightQuantization> {
        match config {
            MuseAssistantConfig::Glimmer(c) => c.quantization,
            MuseAssistantConfig::Spark(_) => None,
        }
    }

    fn load_time_quantization(
        _config: &Self::Config,
        definition: &Self::ParameterDefinition,
        quantization: oi_kit_inference_checkpoint::WeightQuantization,
    ) -> Result<Self::Config, String> {
        definition
            .load_time_quantization(quantization)
            .map_err(|error| error.to_string())
    }

    fn with_checkpoint_formats(
        _config: &Self::Config,
        definition: &Self::ParameterDefinition,
        formats: HashMap<String, oi_kit_inference_checkpoint::WeightQuantization>,
    ) -> Result<Self::Config, String> {
        definition
            .with_checkpoint_formats(formats)
            .map_err(|error| error.to_string())
    }

    fn parameter_definition(config: &Self::Config) -> Result<Self::ParameterDefinition, String> {
        MuseAssistantParameterDefinition::new(config)
    }

    fn selected_parameter_definition(
        source: &Self::ParameterDefinition,
        config: &Self::Config,
    ) -> Result<Self::ParameterDefinition, String> {
        source.project_formats(config)
    }

    fn parameter_declarations(
        definition: &Self::ParameterDefinition,
    ) -> &AssistantParameterDeclarations {
        definition.parameter_declarations()
    }
}

/// Fully inspected, architecture-typed assistant materialization input.
#[derive(Debug, Clone)]
pub(crate) struct PreparedExternalAssistant<A: ExternalAssistantArchitecture> {
    checkpoint: ExternalAssistantCheckpoint,
    config: A::Config,
    definition: Arc<A::ParameterDefinition>,
    _architecture: PhantomData<fn() -> A>,
}

/// Cold-selected physical materialization for one typed external assistant.
#[derive(Clone)]
pub(crate) struct SelectedExternalAssistant<A: ExternalAssistantArchitecture> {
    checkpoint: ExternalAssistantCheckpoint,
    prepared_source: Option<oi_kit_inference_checkpoint::store::SharedCheckpointSource>,
    source_config: A::Config,
    config: A::Config,
    tasks: Vec<ReplicatedTextMaterializationTask>,
    source_definition: Arc<A::ParameterDefinition>,
    definition: Arc<A::ParameterDefinition>,
    _architecture: PhantomData<fn() -> A>,
}

/// Cold-validated construction geometry and its retained logical parameter declaration.
/// Backend callers cannot substitute an independently reconstructed configuration.
pub struct PreparedAssistantModule<A: ExternalAssistantArchitecture> {
    config: A::ModuleConfig,
    definition: Arc<A::ParameterDefinition>,
}
impl<A: ExternalAssistantArchitecture> Clone for PreparedAssistantModule<A> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            definition: Arc::clone(&self.definition),
        }
    }
}
impl<A: ExternalAssistantArchitecture> PreparedAssistantModule<A> {
    /// Target-proven construction and execution geometry.
    pub fn config(&self) -> &A::ModuleConfig {
        &self.config
    }
    /// Global logical geometry, sharing, formats and physical parameter owners.
    pub fn parameter_declarations(&self) -> &AssistantParameterDeclarations {
        A::parameter_declarations(&self.definition)
    }
    /// Shared typed construction authority retained by cold selection.
    pub fn parameter_definition(&self) -> &Arc<A::ParameterDefinition> {
        &self.definition
    }
}

/// Exact neutral source role paired with one selected external assistant.
pub struct PreparedExternalAssistantSource<A: ExternalAssistantArchitecture> {
    checkpoint: ExternalAssistantCheckpoint,
    artifact_identity: DeferredArtifactIdentity,
    source: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    source_module_config: PreparedAssistantModule<A>,
    module_config: PreparedAssistantModule<A>,
    config: A::Config,
    tasks: Vec<ReplicatedTextMaterializationTask>,
    parameter_units: Vec<ParameterAcquisitionUnit>,
    residency: oi_kit_inference_runtime::LayerWeightResidency,
    execution_layout: Option<oi_kit_inference_runtime::ExecutionUnitLayout>,
    parameter_layout: Option<oi_kit_inference_runtime::LocalModelLayout>,
    conversion_retention:
        Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>,
}

impl<A: ExternalAssistantArchitecture> PreparedExternalAssistantSource<A> {
    /// Cold immutable-parameter payload for the selected policy. This excludes
    /// conversion retention, loading, operator workspace, state and source caches.
    pub fn parameter_residency_requirement(
        &self,
    ) -> Result<
        oi_kit_inference_core::BoundedResidencyRequirement,
        oi_kit_inference_runtime::BoundedResidencySizingError,
    > {
        let bytes = self
            .parameter_units
            .iter()
            .map(|unit| unit.parameter_bytes())
            .collect::<Vec<_>>();
        let (static_bytes, window_bytes, depth) = match &self.execution_layout {
            Some(layout) => {
                let invocations =
                    oi_kit_inference_runtime::ExecutionUnitAddressMap::identity(layout);
                (
                    0,
                    oi_kit_inference_runtime::execution_unit_parameter_window_bytes(
                        &invocations,
                        &bytes,
                        self.residency,
                    )?,
                    self.residency.device_depth(layout.len()),
                )
            }
            None => {
                let total = bytes
                    .iter()
                    .try_fold(0u64, |total, bytes| total.checked_add(*bytes))
                    .ok_or(
                        oi_kit_inference_runtime::BoundedResidencySizingError::ArithmeticOverflow(
                            "resident assistant parameter bytes",
                        ),
                    )?;
                (total, 0, 0)
            }
        };
        let static_bytes = A::derived_parameter_bytes(&self.module_config)
            .and_then(|derived| static_bytes.checked_add(derived))
            .ok_or(
                oi_kit_inference_runtime::BoundedResidencySizingError::ArithmeticOverflow(
                    "assistant static parameter bytes",
                ),
            )?;
        Ok(oi_kit_inference_core::BoundedResidencyRequirement {
            static_bytes,
            window_bytes,
            required_bytes: static_bytes.checked_add(window_bytes).ok_or(
                oi_kit_inference_runtime::BoundedResidencySizingError::ArithmeticOverflow(
                    "assistant parameter requirement",
                ),
            )?,
            depth,
        })
    }

    /// Requested per-execution retention policy; absence selects the managed default.
    pub const fn parameter_conversion_retention(
        &self,
    ) -> Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy> {
        self.conversion_retention
    }

    /// Retains conversion policy without allocating caches or changing source admission.
    pub fn with_parameter_conversion_retention(
        mut self,
        policy: Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>,
    ) -> Self {
        self.conversion_retention = policy;
        self
    }

    /// Canonical execution addresses frozen together with exact source owners.
    pub fn execution_unit_layout(&self) -> Option<&oi_kit_inference_runtime::ExecutionUnitLayout> {
        self.execution_layout.as_ref()
    }

    /// Complete assistant policy retained independently of target residency.
    pub const fn residency(&self) -> oi_kit_inference_runtime::LayerWeightResidency {
        self.residency
    }

    /// Freezes an explicitly selected parameter policy before native construction.
    pub fn with_residency(
        mut self,
        residency: oi_kit_inference_runtime::LayerWeightResidency,
    ) -> Result<Self, ArtifactError> {
        if self.execution_layout.is_none() && !residency.is_fully_resident() {
            return Err(ArtifactError::UnsupportedResidencyPolicy("selected assistant uses resident module construction; a bounded parameter-unit driver is not implemented".into()));
        }
        self.residency = residency;
        Ok(self)
    }

    /// Exact rank-local parameter selections retained independently of the source catalog.
    pub fn parameter_layout(&self) -> Option<&oi_kit_inference_runtime::LocalModelLayout> {
        self.parameter_layout.as_ref()
    }

    /// Complete disjoint physical acquisition units, validated before opening payloads.
    pub fn parameter_units(&self) -> &[ParameterAcquisitionUnit] {
        &self.parameter_units
    }

    /// Exact admitted checkpoint provenance paired with this source.
    pub const fn checkpoint(&self) -> &ExternalAssistantCheckpoint {
        &self.checkpoint
    }

    /// Resolves the content-exact identity only when a caller needs it.
    pub fn artifact_identity(&self) -> Result<ArtifactIdentity, std::sync::Arc<ArtifactError>> {
        self.artifact_identity.resolve()
    }

    /// Selected executable configuration paired with this source.
    pub const fn config(&self) -> &A::Config {
        &self.config
    }

    /// Selected, target-bound neural geometry; no artifact needs reopening.
    pub fn module_config(&self) -> &A::ModuleConfig {
        self.module_config.config()
    }

    /// Selected global parameter facts retained through source and native preparation.
    pub fn parameter_declarations(&self) -> &AssistantParameterDeclarations {
        self.module_config.parameter_declarations()
    }

    /// Projects the selected source into the contract used by parameter binders.
    fn into_binding(self) -> Result<PreparedAssistantBinding<A>, oi_kit_inference_nn::Error> {
        let memory_topology = A::memory_topology(self.module_config.config())?;
        Ok(PreparedAssistantBinding {
            source: self.source,
            source_geometry: self.source_module_config,
            geometry: self.module_config,
            config: self.config,
            tasks: self.tasks,
            parameter_units: self.parameter_units,
            residency: self.residency,
            execution_layout: self.execution_layout,
            parameter_layout: self.parameter_layout,
            conversion_retention: self.conversion_retention,
            memory_topology,
        })
    }

    /// Consumes the exact source, source/selected neural geometry, selected config and tasks.
    pub fn into_parts(
        self,
    ) -> (
        oi_kit_inference_checkpoint::store::SharedCheckpointSource,
        ExternalAssistantCheckpoint,
        DeferredArtifactIdentity,
        PreparedAssistantModule<A>,
        A::Config,
        PreparedAssistantModule<A>,
        Vec<ReplicatedTextMaterializationTask>,
    ) {
        (
            self.source,
            self.checkpoint,
            self.artifact_identity,
            self.source_module_config,
            self.config,
            self.module_config,
            self.tasks,
        )
    }
}

impl PreparedExternalAssistantSource<MuseAssistantArchitecture> {
    /// Selects local DSpark construction and binding from this exact already-open source.
    /// This does not admit a distributed speculative session.
    pub fn partition_tensor_parallel(
        mut self,
        rank: ParallelRankTopology,
    ) -> Result<Self, ArtifactError> {
        let (source, selected, layout) = construction::partition_muse_construction(
            self.source_module_config.config(),
            self.module_config.config(),
            &self.tasks,
            rank,
        )?;
        let units = local_parameter_acquisition_units(&self.tasks, &layout, self.source.as_ref())?;
        self.parameter_units = order_parameter_acquisition_units(
            units,
            selected.execution_definition().unit_layout(),
        )?;
        self.execution_layout = Some(selected.execution_definition().unit_layout().clone());
        self.source_module_config.config = source;
        self.module_config.config = selected;
        self.parameter_layout = Some(layout);
        Ok(self)
    }
}

impl<A: ExternalAssistantArchitecture> SelectedExternalAssistant<A> {
    /// Prepares the admitted physical source once before backend materialization.
    fn prepare_source(
        self,
        max_cached_sources: usize,
        source_module_config: A::ModuleConfig,
        module_config: A::ModuleConfig,
        parameter_layout: Option<oi_kit_inference_runtime::LocalModelLayout>,
    ) -> Result<PreparedExternalAssistantSource<A>, ArtifactError> {
        let Self {
            checkpoint,
            prepared_source,
            source_config: _,
            config,
            tasks,
            source_definition,
            definition,
            _architecture: _,
        } = self;
        let execution_layout =
            A::execution_unit_layout(&module_config).map_err(invalid_assistant)?;
        let retained_checkpoint = checkpoint.clone();
        let artifact_identity = match &checkpoint {
            ExternalAssistantCheckpoint::SafeTensors { members, .. } => {
                DeferredArtifactIdentity::filesystem(
                    "oi-kit-inference.external-assistant.safetensors.v2",
                    members.iter().flat_map(|member| {
                        member
                            .shards
                            .logical_payload_paths()
                            .iter()
                            .map(|(name, path)| {
                                oi_kit_inference_core::artifact::ArtifactFile::new(
                                    format!("{}/{name}", member.role),
                                    path,
                                )
                            })
                    }),
                )?
            }
            ExternalAssistantCheckpoint::Gguf { checkpoint, .. } => DeferredArtifactIdentity::gguf(
                "oi-kit-inference.external-assistant.gguf.v1",
                checkpoint,
            )?,
        };
        let source = match checkpoint {
            ExternalAssistantCheckpoint::SafeTensors { members, .. } => {
                let mut sources = members
                    .into_iter()
                    .map(|member| member.open(max_cached_sources))
                    .collect::<Result<Vec<_>, _>>()?;
                if sources.len() == 1 {
                    sources.pop().expect("one assistant source")
                } else {
                    Arc::new(
                        oi_kit_inference_checkpoint::store::CompositeCheckpointSource::new(
                            sources,
                        )?,
                    )
                }
            }
            ExternalAssistantCheckpoint::Gguf {
                checkpoint: _,
                resolution: _,
                tensor_mapping: _,
            } => prepared_source.ok_or_else(|| {
                ArtifactError::InvalidArtifact(
                    "selected GGUF assistant omitted its singular prepared source".into(),
                )
            })?,
        };
        let parameter_units = match &parameter_layout {
            Some(layout) => local_parameter_acquisition_units(&tasks, layout, source.as_ref()),
            None => parameter_acquisition_units(&tasks),
        }?;
        let parameter_units = if let Some(layout) = &execution_layout {
            order_parameter_acquisition_units(parameter_units, layout)?
        } else {
            parameter_units
        };
        Ok(PreparedExternalAssistantSource {
            source,
            checkpoint: retained_checkpoint,
            artifact_identity,
            source_module_config: PreparedAssistantModule {
                config: source_module_config,
                definition: source_definition,
            },
            module_config: PreparedAssistantModule {
                config: module_config,
                definition,
            },
            config,
            tasks,
            parameter_units,
            residency: oi_kit_inference_runtime::LayerWeightResidency::FullyResident,
            execution_layout,
            parameter_layout,
            conversion_retention: None,
        })
    }

    /// Borrows the exact selected module configuration.
    const fn config(&self) -> &A::Config {
        &self.config
    }

    /// Borrows the admitted checkpoint behind this selection.
    const fn checkpoint(&self) -> &ExternalAssistantCheckpoint {
        &self.checkpoint
    }
}

impl<A: ExternalAssistantArchitecture> PreparedExternalAssistant<A> {
    /// Consumes admission into its checkpoint, normalized policy and retained definition.
    fn into_parts(
        self,
    ) -> (
        ExternalAssistantCheckpoint,
        A::Config,
        Arc<A::ParameterDefinition>,
    ) {
        (self.checkpoint, self.config, self.definition)
    }
}

/// Family-blind inspection of one architecture-typed prepared source.
pub trait ExternalAssistantPreparationVisitor {
    /// Inspection result shared across assistant architectures.
    type Output;
    /// Inspection failure.
    type Error;

    /// Visits any sealed assistant architecture through one static-dispatch path.
    fn visit<A: ExternalAssistantArchitecture>(
        self,
        prepared: PreparedExternalAssistantSource<A>,
    ) -> Result<Self::Output, Self::Error>;
}

fn bind_prepared_assistant<B: ExternalAssistantBinder, A: ExternalAssistantArchitecture>(
    prepared: PreparedExternalAssistantSource<A>,
    binder: B,
) -> Result<BoundArchitectureAssistant<B, A>, B::Error>
where
    ArchitectureAssistantExecutor<A>: SelectedAssistantExecutor<A>,
{
    let assistant = oi_kit_inference_runtime::speculative::bind_external_assistant(
        prepared
            .into_binding()
            .map_err(oi_kit_inference_core::BackendFailure::from_error)?,
        binder,
    )?;
    Ok(TypedAssistant::new(
        assistant,
        ArchitectureAssistantExecutor(PhantomData),
    ))
}

/// Executor authority for a family chosen by portable assistant preparation.
#[derive(Clone, Copy)]
pub struct ArchitectureAssistantExecutor<A>(PhantomData<A>);

type BoundArchitectureAssistant<B, A> = TypedAssistant<B, A, ArchitectureAssistantExecutor<A>>;

/// Typed dispatcher produced by portable assistant preparation.
pub type BoundExternalAssistantDispatch<B> = AssistantDispatch<
    BoundArchitectureAssistant<B, Gemma4AssistantArchitecture>,
    AssistantDispatch<
        BoundArchitectureAssistant<B, MuseAssistantArchitecture>,
        BoundArchitectureAssistant<B, Inkling2DsparkAssistant>,
    >,
>;

macro_rules! conditioned_assistant_executor {
    ($($architecture:ty),+ $(,)?) => {$(
        impl SelectedAssistantExecutor<$architecture>
            for ArchitectureAssistantExecutor<$architecture>
        {
            fn execute<M, V>(
                self,
                target: &mut ExternalAssistantTarget<M>,
                assistant: &mut oi_kit_inference_runtime::speculative::InstalledAssistantFor<M, $architecture>,
                capture: crate::composite_execution::ExternalPredictionCaptureRequest,
                visitor: V,
            ) -> V::Output
            where
                M: ExternalAssistantExecutionMechanisms,
                V: ExternalAssistantExecutorVisitor<$architecture, M>,
            {
                visitor.execute(&mut ConditionedAssistantExecutor::new(target, assistant, capture))
            }
        }
    )+};
}

conditioned_assistant_executor!(
    Gemma4AssistantArchitecture,
    MuseAssistantArchitecture,
    Inkling2DsparkAssistant,
);

#[derive(Debug, Clone)]
enum DispatchedExternalAssistantPreparation {
    Gemma4(PreparedExternalAssistant<Gemma4AssistantArchitecture>),
    Muse(PreparedExternalAssistant<MuseAssistantArchitecture>),
    Inkling2(PreparedExternalAssistant<Inkling2DsparkAssistant>),
}

#[derive(Clone)]
enum DispatchedSelectedExternalAssistant {
    Gemma4(SelectedExternalAssistant<Gemma4AssistantArchitecture>),
    Muse(SelectedExternalAssistant<MuseAssistantArchitecture>),
    Inkling2(SelectedExternalAssistant<Inkling2DsparkAssistant>),
}

/// Opaque architecture-dispatched external assistant preparation.
#[derive(Debug, Clone)]
pub struct ExternalAssistantPreparation {
    dispatched: DispatchedExternalAssistantPreparation,
}

/// Opaque architecture-dispatched materialization selected before native resources exist.
#[derive(Clone)]
pub struct SelectedExternalAssistantPreparation {
    dispatched: DispatchedSelectedExternalAssistant,
}

/// Construction-time neutral identities and invocation bounds for an external assistant.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExternalSpeculativeContractRequest {
    topology: ParallelRankTopology,
    processor: SpeculativeIdentity,
    tokenizer_proof: TokenizerCompatibilityProof,
    tokenizer_fingerprint: [u8; 32],
    maximum_draft_tokens: NonZeroUsize,
    maximum_capture_sequence_length: NonZeroUsize,
}

impl ExternalSpeculativeContractRequest {
    /// Creates exact construction-time inputs for architecture-owned external selection.
    /// The capture sequence bound describes one decoder invocation, independently
    /// of cumulative committed context and media-tower sequence geometry.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        topology: ParallelRankTopology,
        processor: SpeculativeIdentity,
        tokenizer_proof: TokenizerCompatibilityProof,
        tokenizer_fingerprint: [u8; 32],
        maximum_draft_tokens: NonZeroUsize,
        maximum_capture_sequence_length: NonZeroUsize,
    ) -> Self {
        Self {
            topology,
            processor,
            tokenizer_proof,
            tokenizer_fingerprint,
            maximum_draft_tokens,
            maximum_capture_sequence_length,
        }
    }
}

/// Exact architecture-owned requirements and proofs for one external assistant.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExternalSpeculativeContract {
    requirements: SpeculativeRealizationRequirements,
    architecture_proof: SpeculativeArchitectureCompatibilityProof,
    tokenizer_proof: TokenizerCompatibilityProof,
    target_capture: SpeculativeCaptureSchema,
}

impl ExternalSpeculativeContract {
    /// Returns complete requirements consumed by neutral speculative selection.
    pub const fn requirements(&self) -> &SpeculativeRealizationRequirements {
        &self.requirements
    }

    /// Returns the architecture proof paired with the target and capture schema.
    pub const fn architecture_proof(&self) -> &SpeculativeArchitectureCompatibilityProof {
        &self.architecture_proof
    }

    /// Returns the facade-owned tokenizer proof retained before construction.
    pub const fn tokenizer_proof(&self) -> TokenizerCompatibilityProof {
        self.tokenizer_proof
    }

    /// Returns the exact ordered capture schema advertised by the ordinary target.
    pub const fn target_capture(&self) -> &SpeculativeCaptureSchema {
        &self.target_capture
    }

    /// Creates the exact neutral selection request without reconstructing either proof.
    pub fn selection_request(
        &self,
        placement: SpeculativePlacementRequest,
    ) -> SpeculativeSelectionRequest {
        SpeculativeSelectionRequest::new(placement, self.target_capture.clone())
            .with_architecture_proof(self.architecture_proof.clone())
            .with_tokenizer_proof(self.tokenizer_proof)
    }

    /// Consumes the contract into neutral selection inputs.
    pub fn into_parts(
        self,
    ) -> (
        SpeculativeRealizationRequirements,
        SpeculativeArchitectureCompatibilityProof,
        TokenizerCompatibilityProof,
        SpeculativeCaptureSchema,
    ) {
        (
            self.requirements,
            self.architecture_proof,
            self.tokenizer_proof,
            self.target_capture,
        )
    }
}

/// Target/assistant compatibility proven before any assistant payload is opened.
pub struct CompatibleExternalAssistantPreparation {
    preparation: DispatchedNormalizedExternalAssistant,
    target: ExternalAssistantTargetProfile,
    capture: crate::composite_execution::ExternalPredictionCaptureRequest,
    placement: Option<ExternalAssistantSourcePlacement>,
    target_selection: Option<construction::AssistantTargetSelection>,
}

enum DispatchedNormalizedExternalAssistant {
    Gemma4(NormalizedExternalAssistant<Gemma4AssistantArchitecture>),
    Muse(NormalizedExternalAssistant<MuseAssistantArchitecture>),
    Inkling2(NormalizedExternalAssistant<Inkling2DsparkAssistant>),
}

enum DispatchedPreparedExternalAssistant {
    Gemma4(PreparedExternalAssistantSource<Gemma4AssistantArchitecture>),
    Muse(PreparedExternalAssistantSource<MuseAssistantArchitecture>),
    Inkling2(PreparedExternalAssistantSource<Inkling2DsparkAssistant>),
}

/// Compatibility-proven assistant whose exact neutral source is already open.
///
/// Concrete backends receive this value only after all artifact policy and
/// source construction has completed, so native resources cannot precede it.
pub struct PreparedCompatibleExternalAssistant {
    preparation: DispatchedPreparedExternalAssistant,
    capture: crate::composite_execution::ExternalPredictionCaptureRequest,
    placement: Option<ExternalAssistantSourcePlacement>,
}

/// Immutable parameter placement selected against an ordinary target rank.
/// It describes source construction, not admission of a speculative session.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ExternalAssistantSourcePlacement {
    /// Complete assistant parameters on each participating target rank.
    Replicated(ParallelRankTopology),
    /// Sharded body projections and complete replicated scoring parameters.
    TensorParallel(ParallelRankTopology),
}

impl CompatibleExternalAssistantPreparation {
    /// Returns the exact architecture-owned target capture request.
    pub const fn capture(&self) -> &crate::composite_execution::ExternalPredictionCaptureRequest {
        &self.capture
    }

    /// Derives exact architecture requirements before any assistant payload is opened.
    /// Selected placement requires successful target invocation admission.
    /// Profile-only singleton contracts describe requirements without a bound target.
    pub fn speculative_contract(
        &self,
        request: ExternalSpeculativeContractRequest,
    ) -> Result<ExternalSpeculativeContract, ArtifactError> {
        external_speculative_contract(self, request)
    }

    /// Opens the exact admitted assistant source before native materialization.
    pub fn prepare_source(
        self,
        max_cached_sources: usize,
    ) -> Result<PreparedCompatibleExternalAssistant, ArtifactError> {
        let preparation = match self.preparation {
            DispatchedNormalizedExternalAssistant::Gemma4(selected) => {
                DispatchedPreparedExternalAssistant::Gemma4(
                    selected.prepare_source(max_cached_sources)?,
                )
            }
            DispatchedNormalizedExternalAssistant::Muse(selected) => {
                DispatchedPreparedExternalAssistant::Muse(
                    selected.prepare_source(max_cached_sources)?,
                )
            }
            DispatchedNormalizedExternalAssistant::Inkling2(selected) => {
                DispatchedPreparedExternalAssistant::Inkling2(
                    selected.prepare_source(max_cached_sources)?,
                )
            }
        };
        Ok(PreparedCompatibleExternalAssistant {
            preparation,
            capture: self.capture,
            placement: self.placement,
        })
    }
}

impl PreparedCompatibleExternalAssistant {
    /// Selected local source policy. Explicit unplaced preparation has no policy.
    pub const fn source_placement(&self) -> Option<ExternalAssistantSourcePlacement> {
        self.placement
    }

    /// Retains exact assistant TP selections without reopening or reselecting its source.
    /// Complete public distributed assistant admission remains a separate contract.
    pub fn partition_tensor_parallel(
        mut self,
        rank: ParallelRankTopology,
    ) -> Result<Self, ArtifactError> {
        if self.placement.is_some() {
            return Err(invalid_assistant(
                "assistant source placement is already selected",
            ));
        }
        self.preparation = match self.preparation {
            DispatchedPreparedExternalAssistant::Muse(source) => {
                DispatchedPreparedExternalAssistant::Muse(source.partition_tensor_parallel(rank)?)
            }
            DispatchedPreparedExternalAssistant::Gemma4(_)
            | DispatchedPreparedExternalAssistant::Inkling2(_) => {
                return Err(invalid_assistant(
                    "tensor-parallel assistant source construction is implemented for Muse DSpark",
                ));
            }
        };
        self.placement = Some(ExternalAssistantSourcePlacement::TensorParallel(rank));
        Ok(self)
    }

    /// Exact selected immutable device-parameter payload, excluding other resources.
    pub fn parameter_residency_requirement(
        &self,
    ) -> Result<
        oi_kit_inference_core::BoundedResidencyRequirement,
        oi_kit_inference_runtime::BoundedResidencySizingError,
    > {
        match &self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(source) => {
                source.parameter_residency_requirement()
            }
            DispatchedPreparedExternalAssistant::Muse(source) => {
                source.parameter_residency_requirement()
            }
            DispatchedPreparedExternalAssistant::Inkling2(source) => {
                source.parameter_residency_requirement()
            }
        }
    }

    /// Applies the load plan's independent per-execution conversion allowance.
    pub fn with_parameter_conversion_retention(
        mut self,
        policy: Option<oi_kit_inference_core::residency::ParameterConversionRetentionPolicy>,
    ) -> Self {
        self.preparation = match self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(source) => {
                DispatchedPreparedExternalAssistant::Gemma4(
                    source.with_parameter_conversion_retention(policy),
                )
            }
            DispatchedPreparedExternalAssistant::Muse(source) => {
                DispatchedPreparedExternalAssistant::Muse(
                    source.with_parameter_conversion_retention(policy),
                )
            }
            DispatchedPreparedExternalAssistant::Inkling2(source) => {
                DispatchedPreparedExternalAssistant::Inkling2(
                    source.with_parameter_conversion_retention(policy),
                )
            }
        };
        self
    }

    /// Assistant parameter policy retained on the prepared source.
    pub fn residency(&self) -> oi_kit_inference_runtime::LayerWeightResidency {
        match &self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(source) => source.residency(),
            DispatchedPreparedExternalAssistant::Muse(source) => source.residency(),
            DispatchedPreparedExternalAssistant::Inkling2(source) => source.residency(),
        }
    }
    /// Retains one explicit assistant policy on the exact already-prepared source.
    pub fn with_residency(
        mut self,
        residency: oi_kit_inference_runtime::LayerWeightResidency,
    ) -> Result<Self, ArtifactError> {
        self.preparation = match self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(source) => {
                DispatchedPreparedExternalAssistant::Gemma4(source.with_residency(residency)?)
            }
            DispatchedPreparedExternalAssistant::Muse(source) => {
                DispatchedPreparedExternalAssistant::Muse(source.with_residency(residency)?)
            }
            DispatchedPreparedExternalAssistant::Inkling2(source) => {
                DispatchedPreparedExternalAssistant::Inkling2(source.with_residency(residency)?)
            }
        };
        Ok(self)
    }
    /// Exact architecture-owned target capture request.
    pub const fn capture(&self) -> &crate::composite_execution::ExternalPredictionCaptureRequest {
        &self.capture
    }

    fn bind<B: ExternalAssistantBinder>(
        self,
        binder: B,
    ) -> Result<BoundExternalAssistantDispatch<B>, B::Error> {
        match self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(prepared) => {
                bind_prepared_assistant(prepared, binder).map(AssistantDispatch::First)
            }
            DispatchedPreparedExternalAssistant::Muse(prepared) => {
                bind_prepared_assistant(prepared, binder)
                    .map(|assistant| AssistantDispatch::Second(AssistantDispatch::First(assistant)))
            }
            DispatchedPreparedExternalAssistant::Inkling2(prepared) => {
                bind_prepared_assistant(prepared, binder).map(|assistant| {
                    AssistantDispatch::Second(AssistantDispatch::Second(assistant))
                })
            }
        }
    }

    /// Inspects the exact prepared source through its typed declaration.
    pub fn visit<V: ExternalAssistantPreparationVisitor>(
        self,
        visitor: V,
    ) -> Result<V::Output, V::Error> {
        match self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(prepared) => visitor.visit(prepared),
            DispatchedPreparedExternalAssistant::Muse(prepared) => visitor.visit(prepared),
            DispatchedPreparedExternalAssistant::Inkling2(prepared) => visitor.visit(prepared),
        }
    }
}

impl ExternalAssistantPreparation {
    /// Returns the exact tokenizer ownership declared by the selected assistant architecture.
    pub fn tokenizer_source(&self) -> crate::external_draft::ExternalDraftTokenizerSource {
        match &self.dispatched {
            DispatchedExternalAssistantPreparation::Gemma4(p) => {
                Gemma4AssistantArchitecture::tokenizer_source(&p.config)
            }
            DispatchedExternalAssistantPreparation::Muse(p) => {
                MuseAssistantArchitecture::tokenizer_source(&p.config)
            }
            DispatchedExternalAssistantPreparation::Inkling2(p) => {
                Inkling2DsparkAssistant::tokenizer_source(&p.config)
            }
        }
    }

    /// Returns the exact checkpoint admitted for this assistant.
    pub fn checkpoint(&self) -> &ExternalAssistantCheckpoint {
        match &self.dispatched {
            DispatchedExternalAssistantPreparation::Gemma4(p) => &p.checkpoint,
            DispatchedExternalAssistantPreparation::Muse(p) => &p.checkpoint,
            DispatchedExternalAssistantPreparation::Inkling2(p) => &p.checkpoint,
        }
    }

    pub(crate) fn validate_target_artifact(
        &self,
        target: &oi_kit_inference_core::ArtifactInspection<
            crate::processor_plan::ArtifactArchitecturePlan,
        >,
    ) -> Result<(), ArtifactError> {
        if let ExternalAssistantCheckpoint::SafeTensors {
            target_root: Some(root),
            ..
        } = self.checkpoint()
        {
            if target.format() == ArtifactFormat::Gguf
                && target.architecture_plan().model_kind() == crate::ModelKind::Inkling2Loop
            {
                return Ok(());
            }
            if target.path().canonicalize()? != *root {
                return Err(invalid_assistant(
                    "assistant sidecar belongs to a different target artifact",
                ));
            }
        }
        Ok(())
    }

    /// Proves exact target compatibility without opening assistant weight payloads.
    pub fn select_materialization<F>(
        self,
        quantization: Option<oi_kit_inference_core::QuantizationRequest>,
        max_cached_sources: usize,
        lowering: F,
    ) -> Result<SelectedExternalAssistantPreparation, String>
    where
        F: Fn(&WeightLoweringDescriptor, bool) -> Option<WeightLoweringKind>,
    {
        let dispatched = match self.dispatched {
            DispatchedExternalAssistantPreparation::Gemma4(prepared) => {
                DispatchedSelectedExternalAssistant::Gemma4(select_external_materialization(
                    prepared,
                    quantization,
                    max_cached_sources,
                    &lowering,
                )?)
            }
            DispatchedExternalAssistantPreparation::Muse(prepared) => {
                DispatchedSelectedExternalAssistant::Muse(select_external_materialization(
                    prepared,
                    quantization,
                    max_cached_sources,
                    &lowering,
                )?)
            }
            DispatchedExternalAssistantPreparation::Inkling2(prepared) => {
                DispatchedSelectedExternalAssistant::Inkling2(select_external_materialization(
                    prepared,
                    quantization,
                    max_cached_sources,
                    &lowering,
                )?)
            }
        };
        Ok(SelectedExternalAssistantPreparation { dispatched })
    }
}

impl SelectedExternalAssistantPreparation {
    /// Proves exact target compatibility without opening assistant weight payloads.
    pub fn prove_target_compatibility(
        self,
        target: &ExternalAssistantTargetProfile,
    ) -> Result<CompatibleExternalAssistantPreparation, String> {
        let capture = match (&self.dispatched, target) {
            (
                DispatchedSelectedExternalAssistant::Gemma4(prepared),
                ExternalAssistantTargetProfile::Gemma4(target),
            ) => {
                crate::gemma4::model::external_assistant_capture_request(target, prepared.config())
            }
            (
                DispatchedSelectedExternalAssistant::Muse(prepared),
                ExternalAssistantTargetProfile::Muse(target),
            ) => prepared.config().capture_request(target),
            (
                DispatchedSelectedExternalAssistant::Inkling2(prepared),
                ExternalAssistantTargetProfile::Inkling2(target),
            ) => prepared
                .config()
                .capture_request(target)
                .map_err(|error| error.to_string()),
            _ => Err("external assistant family does not match the selected target".into()),
        }?;
        let preparation = match self.dispatched {
            DispatchedSelectedExternalAssistant::Gemma4(selected) => {
                DispatchedNormalizedExternalAssistant::Gemma4(NormalizedExternalAssistant::new(
                    selected,
                    Some(target),
                )?)
            }
            DispatchedSelectedExternalAssistant::Muse(selected) => {
                DispatchedNormalizedExternalAssistant::Muse(NormalizedExternalAssistant::new(
                    selected,
                    Some(target),
                )?)
            }
            DispatchedSelectedExternalAssistant::Inkling2(selected) => {
                DispatchedNormalizedExternalAssistant::Inkling2(NormalizedExternalAssistant::new(
                    selected,
                    Some(target),
                )?)
            }
        };
        Ok(CompatibleExternalAssistantPreparation {
            preparation,
            target: target.clone(),
            capture,
            placement: None,
            target_selection: None,
        })
    }
}

enum SelectedCheckpointCatalog<'a> {
    SafeTensors(&'a [AssistantSafetensorsMember]),
    Source(Arc<dyn CheckpointSource>),
}

trait SelectedCatalogMetadata {
    fn source_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError>;
}

impl<T: CheckpointSource + ?Sized> SelectedCatalogMetadata for T {
    fn source_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        CheckpointSource::source_metadata(self, key)
    }
}

impl SelectedCatalogMetadata for SelectedCheckpointCatalog<'_> {
    fn source_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        match self {
            Self::SafeTensors(members) => {
                let matching = members
                    .iter()
                    .filter(|member| member.resolution.source_keys().contains(key));
                let mut members = matching;
                let Some(member) = members.next() else {
                    return Err(StoreError::UnknownTensor {
                        key: key.to_owned(),
                    });
                };
                if members.next().is_some() {
                    return Err(StoreError::UnknownTensor {
                        key: key.to_owned(),
                    });
                }
                crate::configuration::PortableSafetensorsCatalog(&member.catalog)
                    .tensor_metadata(key)
            }
            Self::Source(source) => source.source_metadata(key),
        }
    }
}

impl SelectedCheckpointCatalog<'_> {
    fn source_provenance(&self, key: &str) -> Result<TensorSourceProvenance, StoreError> {
        match self {
            Self::SafeTensors(_) => {
                let metadata = self.source_metadata(key)?;
                Ok(TensorSourceProvenance {
                    catalog_key: key.to_owned(),
                    physical_tensor: key.to_owned(),
                    output: key.to_owned(),
                    backing_shard: metadata.backing_shard,
                    source_encoding: oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(
                        metadata.stored_dtype,
                    ),
                })
            }
            Self::Source(source) => source.source_provenance(key),
        }
    }
}

fn selected_checkpoint_catalog(
    checkpoint: &ExternalAssistantCheckpoint,
    max_cached_sources: usize,
) -> Result<SelectedCheckpointCatalog<'_>, String> {
    match checkpoint {
        ExternalAssistantCheckpoint::SafeTensors { members, .. } => {
            Ok(SelectedCheckpointCatalog::SafeTensors(members))
        }
        ExternalAssistantCheckpoint::Gguf {
            checkpoint,
            resolution,
            tensor_mapping,
        } => Ok(SelectedCheckpointCatalog::Source(Arc::new(
            oi_kit_inference_checkpoint::gguf_store::GgufWeightStore::builder()
                .max_cached_readers(max_cached_sources)
                .map_err(|error| error.to_string())?
                .add_resolved_checkpoint(checkpoint.clone(), resolution, tensor_mapping)
                .map_err(|error| error.to_string())?
                .build()
                .map_err(|error| error.to_string())?,
        ))),
    }
}

fn gguf_checkpoint_formats(
    checkpoint: &ExternalAssistantCheckpoint,
) -> Result<HashMap<String, WeightQuantization>, String> {
    let ExternalAssistantCheckpoint::Gguf {
        checkpoint,
        tensor_mapping,
        ..
    } = checkpoint
    else {
        return Ok(HashMap::new());
    };
    let mapped = tensor_mapping
        .iter()
        .map(|mapping| {
            (
                (
                    mapping.physical_name.as_str(),
                    mapping.original_name.as_str(),
                ),
                mapping.layout.name.as_str(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut formats = HashMap::new();
    for shard in checkpoint.shards() {
        for tensor in shard.tensors() {
            let descriptor = tensor.descriptor();
            let Some(name) = tensor
                .outputs()
                .first()
                .and_then(|output| mapped.get(&(descriptor.name.as_str(), output.name.as_str())))
            else {
                continue;
            };
            let format = if let Some((bits, group_size)) = tensor.affine() {
                let group_size = i32::try_from(group_size)
                    .map_err(|_| "GGUF affine group size exceeds i32".to_owned())?;
                Some(WeightQuantization::Affine(
                    oi_kit_inference_checkpoint::AffineQuantization::new(
                        group_size,
                        i32::from(bits),
                    )
                    .map_err(|error| error.to_string())?,
                ))
            } else if tensor.is_mxfp4() {
                Some(WeightQuantization::MxFp4)
            } else if !matches!(
                descriptor.ggml_type,
                oi_kit_inference_gguf::GgmlType::F32
                    | oi_kit_inference_gguf::GgmlType::F16
                    | oi_kit_inference_gguf::GgmlType::Bf16
                    | oi_kit_inference_gguf::GgmlType::I32
            ) {
                Some(WeightQuantization::GgufIQuant {
                    ggml_type: descriptor.ggml_type,
                    endian: shard.endian(),
                })
            } else {
                None
            };
            if let Some(format) = format {
                if formats.insert((*name).to_owned(), format).is_some() {
                    return Err(format!(
                        "external assistant GGUF formats collide at {name:?}"
                    ));
                }
            }
        }
    }
    Ok(formats)
}

fn selected_source_constraints(
    checkpoint: &ExternalAssistantCheckpoint,
) -> Result<
    BTreeMap<String, &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint>,
    String,
> {
    let ExternalAssistantCheckpoint::SafeTensors { members, .. } = checkpoint else {
        return Ok(BTreeMap::new());
    };
    let mut selected = Vec::new();
    for AssistantSafetensorsMember {
        plan, resolution, ..
    } in members
    {
        selected.extend(&plan.common_tensors);
        for group in &plan.layout_groups {
            match resolution.layout_variant(&group.id) {
                Some(id) => {
                    let variant = group
                        .variants
                        .iter()
                        .find(|variant| variant.id == id)
                        .ok_or_else(|| format!("admitted assistant layout {id:?} is unresolved"))?;
                    selected.extend(&variant.tensors);
                }
                None if !group.required => {}
                None => {
                    return Err(format!(
                        "admitted assistant layout {:?} is missing",
                        group.id
                    ))
                }
            }
        }
    }
    Ok(selected
        .into_iter()
        .map(|constraint| (constraint.key.clone(), constraint))
        .collect())
}

struct AdmittedAssistantCatalog<'a> {
    store: &'a SelectedCheckpointCatalog<'a>,
    aliases: Option<BTreeMap<String, String>>,
    extensions:
        BTreeMap<String, &'a oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint>,
}
impl<'a> AdmittedAssistantCatalog<'a> {
    fn new(
        store: &'a SelectedCheckpointCatalog<'a>,
        checkpoint: &'a ExternalAssistantCheckpoint,
    ) -> Result<Self, String> {
        let selected = selected_source_constraints(checkpoint)?;
        let mut aliases = BTreeMap::new();
        let mut extensions = BTreeMap::new();
        for constraint in selected.values() {
            let names = std::iter::once(&constraint.key)
                .chain(constraint.aliases.iter())
                .collect::<std::collections::BTreeSet<_>>();
            for name in &names {
                if extensions
                    .insert((*name).clone(), *constraint)
                    .is_some_and(|previous| previous.key != constraint.key)
                {
                    return Err(format!(
                        "assistant source alias {name:?} references conflicting extensions"
                    ));
                }
            }
            let present = names
                .iter()
                .filter(|key| store.source_metadata(key).is_ok())
                .collect::<Vec<_>>();
            let actual = match present.as_slice() {
                [key] => (*key).to_string(),
                [] if constraint.requirement == TensorRequirement::Optional => continue,
                [] => {
                    return Err(format!(
                        "admitted assistant source {:?} disappeared",
                        constraint.key
                    ));
                }
                _ => {
                    return Err(format!(
                        "admitted assistant source {:?} has conflicting aliases",
                        constraint.key
                    ));
                }
            };
            for name in names {
                if aliases
                    .insert(name.clone(), actual.clone())
                    .is_some_and(|previous| previous != actual)
                {
                    return Err(format!(
                        "assistant source alias {name:?} has conflicting identities"
                    ));
                }
            }
        }
        Ok(Self {
            store,
            aliases: matches!(checkpoint, ExternalAssistantCheckpoint::SafeTensors { .. })
                .then_some(aliases),
            extensions,
        })
    }
    fn resolve(&self, name: &str) -> Option<String> {
        match &self.aliases {
            Some(aliases) => aliases.get(name).cloned(),
            None => self
                .store
                .source_metadata(name)
                .ok()
                .map(|_| name.to_owned()),
        }
    }
}
impl RecipeCatalog for AdmittedAssistantCatalog<'_> {
    fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        let key = self
            .resolve(key)
            .ok_or_else(|| StoreError::UnknownTensor { key: key.into() })?;
        let mut metadata = self.store.source_metadata(&key)?;
        metadata.name = key;
        Ok(metadata)
    }
}

fn exact_physical_source(
    store: &SelectedCheckpointCatalog<'_>,
    key: &str,
) -> Result<ReplicatedTextPhysicalSource, String> {
    let provenance = store
        .source_provenance(key)
        .map_err(|error| error.to_string())?;
    let metadata = store
        .source_metadata(key)
        .map_err(|error| error.to_string())?;
    ReplicatedTextPhysicalSource::new(
        provenance.catalog_key,
        provenance.physical_tensor,
        provenance
            .backing_shard
            .ok_or_else(|| format!("external assistant source {key:?} has no backing shard"))?,
        provenance.output,
        provenance.source_encoding,
        metadata.encoded_byte_len,
    )
    .map_err(|error| error.to_string())
}

fn select_external_materialization<A, F>(
    prepared: PreparedExternalAssistant<A>,
    quantization: Option<oi_kit_inference_core::QuantizationRequest>,
    max_cached_sources: usize,
    lowering: &F,
) -> Result<SelectedExternalAssistant<A>, String>
where
    A: ExternalAssistantArchitecture,
    F: Fn(&WeightLoweringDescriptor, bool) -> Option<WeightLoweringKind>,
{
    let (checkpoint, source_config, admitted_definition) = prepared.into_parts();
    let store = selected_checkpoint_catalog(&checkpoint, max_cached_sources)?;
    let prepared_source = match &store {
        SelectedCheckpointCatalog::Source(source) => Some(Arc::clone(source)),
        SelectedCheckpointCatalog::SafeTensors(_) => None,
    };
    let source_config = if matches!(checkpoint, ExternalAssistantCheckpoint::Gguf { .. }) {
        A::with_checkpoint_formats(
            &source_config,
            &admitted_definition,
            gguf_checkpoint_formats(&checkpoint)?,
        )?
    } else {
        source_config
    };
    let source_definition = if matches!(checkpoint, ExternalAssistantCheckpoint::Gguf { .. }) {
        let projected = Arc::new(A::selected_parameter_definition(
            &admitted_definition,
            &source_config,
        )?);
        A::parameter_declarations(&admitted_definition)
            .validate_projection(A::parameter_declarations(&projected))
            .map_err(|e| e.to_string())?;
        projected
    } else {
        admitted_definition
    };
    let target_config = match quantization {
        Some(oi_kit_inference_core::QuantizationRequest::Affine { group_size, bits }) => {
            let group_size = i32::try_from(group_size)
                .map_err(|_| "assistant affine group size exceeds i32".to_owned())?;
            A::load_time_quantization(
                &source_config,
                &source_definition,
                WeightQuantization::Affine(
                    oi_kit_inference_checkpoint::AffineQuantization::new(
                        group_size,
                        i32::from(bits),
                    )
                    .map_err(|error| error.to_string())?,
                ),
            )?
        }
        Some(oi_kit_inference_core::QuantizationRequest::MxFp4) => A::load_time_quantization(
            &source_config,
            &source_definition,
            WeightQuantization::MxFp4,
        )?,
        Some(_) => return Err("unsupported external assistant transform request".into()),
        None => source_config.clone(),
    };
    let definition = if quantization.is_none() {
        Arc::clone(&source_definition)
    } else {
        Arc::new(A::selected_parameter_definition(
            &source_definition,
            &target_config,
        )?)
    };
    let source_declarations = A::parameter_declarations(&source_definition);
    let declarationss = A::parameter_declarations(&definition);
    source_declarations
        .validate_projection(declarationss)
        .map_err(|e| e.to_string())?;
    let source_physical = source_declarations
        .physical_parameters()
        .map_err(|error| error.to_string())?;
    let physical = declarationss
        .physical_parameters()
        .map_err(|e| e.to_string())?;
    let admitted = AdmittedAssistantCatalog::new(&store, &checkpoint)?;
    let recipes = A::source_recipes(&source_definition, &admitted)?;
    for target in recipes.keys() {
        if !source_physical.contains_key(target) {
            return Err(format!(
                "assistant recipe references undeclared parameter {target:?}"
            ));
        }
    }
    let mut tasks = Vec::new();
    for (name, declared) in &declarationss.parameters {
        let source_extension = admitted.extensions.get(name);
        let (sources, source_shape, encoding, derived) = if let Some(key) = admitted.resolve(name) {
            let source = store
                .source_metadata(&key)
                .map_err(|error| error.to_string())?;
            let physical = exact_physical_source(&store, &key)?;
            let encoding = physical.source_encoding().clone();
            (vec![physical], source.physical_shape, encoding, None)
        } else if let Some(recipe) = recipes.get(name) {
            let output = recipe.infer(&admitted).map_err(|error| error.to_string())?;
            if output.shape != source_physical[name].global_shape() {
                return Err(format!(
                    "assistant recipe output geometry differs from declaration {name:?}"
                ));
            }
            let sources = recipe
                .source_keys()
                .into_iter()
                .map(|key| exact_physical_source(&store, key))
                .collect::<Result<Vec<_>, _>>()?;
            let dtype = admitted
                .tensor_metadata(recipe.source_keys()[0])
                .map_err(|error| error.to_string())?
                .stored_dtype;
            if output.dtype != dtype.clone().into() {
                return Err(format!(
                    "assistant recipe {name:?} changes source scalar representation"
                ));
            }
            (
                sources,
                output.shape.clone(),
                oi_kit_inference_checkpoint::SourceTensorEncoding::RecipeOutput(dtype),
                Some((recipe.clone(), output)),
            )
        } else if source_extension
            .is_some_and(|extension| extension.requirement == TensorRequirement::Optional)
        {
            continue;
        } else {
            return Err(format!(
                "assistant source {name:?} has no admitted physical tensor or recipe"
            ));
        };
        let role = match declared.role {
            oi_kit_inference_nn::LogicalParameterRole::LinearWeight => {
                ReplicatedTextParameterRole::LinearWeight
            }
            oi_kit_inference_nn::LogicalParameterRole::LinearBias => {
                ReplicatedTextParameterRole::LinearBias
            }
            oi_kit_inference_nn::LogicalParameterRole::Embedding
            | oi_kit_inference_nn::LogicalParameterRole::PositionEmbedding => {
                ReplicatedTextParameterRole::LookupTable
            }
            oi_kit_inference_nn::LogicalParameterRole::Normalization
            | oi_kit_inference_nn::LogicalParameterRole::NormalizationBias => {
                ReplicatedTextParameterRole::Normalization
            }
            _ => ReplicatedTextParameterRole::Other,
        };
        let companions = physical
            .values()
            .filter(|member| {
                member
                    .linear_companion_of()
                    .is_some_and(|primary| primary.as_str() == name)
            })
            .collect::<Vec<_>>();
        let executable = declared
            .format
            .as_ref()
            .map_or(LinearFormat::Dense, |format| format.encoding());
        let transforms = quantization.is_some() && !companions.is_empty();
        let descriptor = WeightLoweringDescriptor::new(
            encoding,
            executable,
            source_shape.clone(),
            declared.shape.clone(),
            (declared.format.is_some() && executable != LinearFormat::Dense)
                .then(|| declared.shape.len() - 1),
        )
        .map_err(|error| error.to_string())?;
        let kind = lowering(&descriptor, transforms).ok_or_else(|| {
            format!("backend has no exact external assistant lowering for {name:?}")
        })?;
        let kind = if derived.is_some() {
            if kind.transforms_payload() {
                WeightLoweringKind::DerivedTransform
            } else {
                WeightLoweringKind::Derived
            }
        } else {
            kind
        };
        let owner = declared.owner.clone();
        let companion_owner = owner
            .parameter_group_owner()
            .map_err(|error| error.to_string())?;
        let mut task = ReplicatedTextMaterializationTask::from_exact_sources(
            name.clone(),
            sources,
            source_extension.map_or_else(Vec::new, |extension| extension.aliases.clone()),
            source_shape,
            declared.shape.clone(),
            role,
            owner,
            executable,
            kind,
            descriptor,
            derived,
        )
        .map_err(|error| error.to_string())?;
        let outputs = companions
            .into_iter()
            .map(|companion| {
                let mut output = ReplicatedTextOutputCompanion::new(
                    companion.target(),
                    companion
                        .linear_companion()
                        .expect("expanded companion has a role"),
                    companion.global_shape().to_vec(),
                    companion_owner.clone(),
                )
                .map_err(|error| error.to_string())?;
                if let Some(key) = admitted.resolve(companion.target()) {
                    output = output.with_catalog_source(exact_physical_source(&store, &key)?);
                } else if let Some(recipe) = recipes.get(companion.target()) {
                    let inferred = recipe.infer(&admitted).map_err(|error| error.to_string())?;
                    if inferred.shape != source_physical[companion.target()].global_shape() {
                        return Err(format!(
                            "assistant companion recipe geometry differs for {:?}",
                            companion.target()
                        ));
                    }
                    let dtype = admitted
                        .tensor_metadata(recipe.source_keys()[0])
                        .map_err(|error| error.to_string())?
                        .stored_dtype;
                    if inferred.dtype != dtype.clone().into() {
                        return Err(
                            "assistant companion recipe changes source scalar representation"
                                .into(),
                        );
                    }
                    let descriptor = WeightLoweringDescriptor::new(
                        oi_kit_inference_checkpoint::SourceTensorEncoding::RecipeOutput(dtype),
                        LinearFormat::Dense,
                        inferred.shape.clone(),
                        inferred.shape.clone(),
                        None,
                    )
                    .map_err(|error| error.to_string())?;
                    let sources = recipe
                        .source_keys()
                        .into_iter()
                        .map(|key| exact_physical_source(&store, key))
                        .collect::<Result<Vec<_>, _>>()?;
                    let task = ReplicatedTextMaterializationTask::from_exact_sources(
                        companion.target(),
                        sources,
                        Vec::new(),
                        inferred.shape.clone(),
                        inferred.shape.clone(),
                        ReplicatedTextParameterRole::FormatCompanion,
                        declared.owner.clone(),
                        LinearFormat::Dense,
                        WeightLoweringKind::Derived,
                        descriptor,
                        Some((recipe.clone(), inferred)),
                    )
                    .map_err(|error| error.to_string())?;
                    output = output
                        .with_materialization_task(task)
                        .map_err(|error| error.to_string())?;
                }
                Ok(output)
            })
            .collect::<Result<Vec<_>, String>>()?;
        task = task
            .with_output_companions(outputs)
            .map_err(|error| error.to_string())?;
        tasks.push(task);
    }
    if tasks.is_empty() {
        return Err("external assistant selection produced no exact materialization tasks".into());
    }
    Ok(SelectedExternalAssistant {
        checkpoint,
        prepared_source,
        source_config,
        config: target_config,
        tasks,
        source_definition,
        definition,
        _architecture: PhantomData,
    })
}

fn external_contract_identity(
    value: impl Into<String>,
) -> Result<SpeculativeIdentity, ArtifactError> {
    SpeculativeIdentity::new(value).map_err(invalid_assistant)
}

fn external_topology_identity(
    topology: ParallelRankTopology,
) -> Result<SpeculativeIdentity, ArtifactError> {
    external_contract_identity(format!(
        "tp={}:{};pp={}:{};ep={}:{};dp={}:{}",
        topology.tensor_parallel_size(),
        topology.tensor_parallel_rank(),
        topology.pipeline_parallel_size(),
        topology.pipeline_parallel_rank(),
        topology.expert_parallel_size(),
        topology.expert_parallel_rank(),
        topology.data_parallel_size(),
        topology.data_parallel_rank(),
    ))
}

fn external_positive(value: i32, field: &str) -> Result<usize, ArtifactError> {
    usize::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| invalid_assistant(format!("external assistant {field} must be positive")))
}

fn external_speculative_contract(
    compatible: &CompatibleExternalAssistantPreparation,
    request: ExternalSpeculativeContractRequest,
) -> Result<ExternalSpeculativeContract, ArtifactError> {
    if let Some(placement) = compatible.placement {
        let retained_rank = match placement {
            ExternalAssistantSourcePlacement::Replicated(rank)
            | ExternalAssistantSourcePlacement::TensorParallel(rank) => rank,
        };
        if retained_rank != request.topology {
            return Err(invalid_assistant(
                "external speculative topology differs from retained source placement",
            ));
        }
    }
    if let Some(selected) = &compatible.target_selection {
        selected.validate_request(&request, &compatible.target)?;
    } else if request.topology.world_size() != 1 {
        return Err(invalid_assistant(
            "partitioned external speculation requires retained target invocation admission",
        ));
    }
    request
        .tokenizer_proof
        .validate_target(request.tokenizer_fingerprint)
        .map_err(invalid_assistant)?;
    // Public speculative lanes are batch-one. Capture cannot exceed either the
    // architecture context or the selected decoder invocation.
    let batch = 1;
    let sequence = compatible
        .target
        .maximum_capture_sequence_length()?
        .get()
        .min(request.maximum_capture_sequence_length.get());
    let target_identity = compatible.target.speculative_identity()?;
    let topology = external_topology_identity(request.topology)?;
    let owner = external_contract_identity(format!(
        "{}/owner/rank/{}",
        topology.as_str(),
        request.topology.global_rank()
    ))?;

    let (
        family,
        architecture_capacity,
        assistant_identity,
        artifact_identity,
        format_identity,
        strategy_detail,
        capture,
        mut state,
        grouped,
    ) = match (
        &compatible.preparation,
        &compatible.target,
        &compatible.capture,
    ) {
        (
            DispatchedNormalizedExternalAssistant::Gemma4(prepared),
            ExternalAssistantTargetProfile::Gemma4(target),
            crate::composite_execution::ExternalPredictionCaptureRequest::SharedAttention {
                final_hidden_path,
                ..
            },
        ) => {
            let assistant = prepared.selected.config();
            let proof = assistant
                .prove_compatibility(&target.text)
                .map_err(invalid_assistant)?;
            let capacity = NonZeroUsize::new(assistant.block_size.saturating_sub(1))
                .ok_or_else(|| invalid_assistant("Gemma 4 assistant proposal capacity is zero"))?;
            let hidden = external_positive(target.text.hidden_size, "Gemma target hidden size")?;
            let mut entries = vec![SpeculativeCaptureEntry::new(
                external_contract_identity(final_hidden_path.clone())?,
                vec![batch, sequence, hidden],
                owner.clone(),
                external_contract_identity("gemma4.target.final_hidden")?,
            )
            .and_then(|entry| entry.with_bounded_dimension(1))
            .map_err(invalid_assistant)?];
            let mut state = vec![
                "target.verification_checkpoint".to_owned(),
                "assistant.target_hidden".to_owned(),
            ];
            let mut publishers = BTreeSet::new();
            for &layer in proof.target_publisher_layers() {
                if !publishers.insert(layer) {
                    continue;
                }
                let policy = target.text.layer_schedule.get(layer).ok_or_else(|| {
                    invalid_assistant("Gemma assistant publisher layer is outside target")
                })?;
                let heads =
                    usize::try_from(policy.num_key_value_heads.get()).map_err(invalid_assistant)?;
                let head_dim = usize::try_from(policy.head_dim.get()).map_err(invalid_assistant)?;
                for (component, ordinal) in [("keys", 0usize), ("values", 1usize)] {
                    entries.push(
                        SpeculativeCaptureEntry::new(
                            external_contract_identity(format!(
                                "model.language_model.layers.{layer}.shared_attention.{component}"
                            ))?,
                            vec![batch, heads, sequence, head_dim],
                            owner.clone(),
                            external_contract_identity(format!(
                                "gemma4.target.shared_attention.{layer}.{ordinal}"
                            ))?,
                        )
                        .and_then(|entry| entry.with_bounded_dimension(2))
                        .map_err(invalid_assistant)?,
                    );
                    state.push(format!("assistant.shared_attention.{layer}.{component}"));
                }
            }
            for layer in 0..assistant.text_config.num_hidden_layers() {
                state.push(format!("assistant.private_kv.{layer}.keys"));
                state.push(format!("assistant.private_kv.{layer}.values"));
            }
            let capture = SpeculativeCaptureSchema::new(
                    external_contract_identity(format!(
                        "gemma4-external/capture/batch={batch};sequence={sequence};publishers={publishers:?}"
                    ))?,
                    entries,
                )
                .map_err(invalid_assistant)?;
            let assistant_identity = external_contract_identity(format!(
                "gemma4-assistant/model={};block={};layers={};hidden={};backbone={}",
                assistant.model_type,
                assistant.block_size,
                assistant.text_config.num_hidden_layers(),
                assistant.text_config.hidden_size,
                assistant.backbone_hidden_size,
            ))?;
            let (artifact_identity, format_identity) = prepared
                .selected
                .checkpoint()
                .speculative_identities(&assistant_identity)?;
            (
                "gemma4-external",
                capacity,
                assistant_identity,
                artifact_identity,
                format_identity,
                format!(
                    "block={};publishers={publishers:?};hidden={hidden}",
                    assistant.block_size
                ),
                capture,
                state,
                target.text.num_experts.is_some(),
            )
        }
        (
            DispatchedNormalizedExternalAssistant::Muse(prepared),
            ExternalAssistantTargetProfile::Muse(target),
            crate::composite_execution::ExternalPredictionCaptureRequest::OrderedLayerOutputs {
                target_layers,
                target_paths,
            },
        ) => {
            let assistant = prepared.selected.config();
            assistant
                .capture_request(target)
                .map_err(invalid_assistant)?;
            let family = assistant.strategy_name();
            let capacity = NonZeroUsize::new(assistant.proposal_capacity()).ok_or_else(|| {
                invalid_assistant("Muse-Glimmer assistant proposal capacity is zero")
            })?;
            let hidden = external_positive(target.hidden_size, "Muse-Glimmer target hidden size")?;
            if target_layers.len() != target_paths.len() {
                return Err(invalid_assistant(
                    "Muse-Glimmer target capture layer/path counts disagree",
                ));
            }
            let entries = target_layers
                .iter()
                .zip(target_paths.iter())
                .enumerate()
                .map(|(position, (layer, path))| {
                    SpeculativeCaptureEntry::new(
                        external_contract_identity(path.clone())?,
                        vec![batch, sequence, hidden],
                        owner.clone(),
                        external_contract_identity(format!(
                            "{family}.target_layers.{position}.layer.{layer}"
                        ))?,
                    )
                    .and_then(|entry| entry.with_bounded_dimension(1))
                    .map_err(invalid_assistant)
                })
                .collect::<Result<Vec<_>, ArtifactError>>()?;
            let capture = SpeculativeCaptureSchema::new(
                external_contract_identity(format!(
                    "{family}/capture/batch={batch};sequence={sequence};layers={target_layers:?}"
                ))?,
                entries,
            )
            .map_err(invalid_assistant)?;
            let mut state = vec![
                "target.verification_checkpoint".to_owned(),
                "assistant.pending_target_context".to_owned(),
                "assistant.encoded_context".to_owned(),
                "assistant.proposal_logits".to_owned(),
                "assistant.proposal_cursor".to_owned(),
            ];
            for layer in
                0..usize::try_from(assistant.num_hidden_layers()).map_err(invalid_assistant)?
            {
                state.push(format!("assistant.projected_context.{layer}.keys"));
                state.push(format!("assistant.projected_context.{layer}.values"));
            }
            match assistant {
                MuseAssistantConfig::Spark(c) => match c.released().identity() {
                    muse::assistant::spark::SparkAssistantIdentity::DSpark => state.extend(
                        [
                            "assistant.proposal_hidden",
                            "assistant.markov_logits",
                            "assistant.target_columns",
                            "assistant.confidence",
                        ]
                        .map(str::to_owned),
                    ),
                    muse::assistant::spark::SparkAssistantIdentity::DFlash2 => state.extend(
                        [
                            "assistant.proposal_hidden",
                            "assistant.candidate_ids",
                            "assistant.unary_logits",
                        ]
                        .map(str::to_owned),
                    ),
                },
                MuseAssistantConfig::Glimmer(_) => {}
            }
            let assistant_identity = external_contract_identity(format!(
                "{family}/model={};block={};layers={};hidden={};targets={target_layers:?}",
                assistant.model_type(),
                assistant.block_size(),
                assistant.num_hidden_layers(),
                assistant.hidden_size(),
            ))?;
            let (artifact_identity, format_identity) = prepared
                .selected
                .checkpoint()
                .speculative_identities(&assistant_identity)?;
            (
                family,
                capacity,
                assistant_identity,
                artifact_identity,
                format_identity,
                format!(
                    "block={};sliding={};mask={};layers={target_layers:?}",
                    assistant.block_size(),
                    assistant.sliding_window(),
                    assistant.mask_token_id()
                ),
                capture,
                state,
                target.num_experts > 0,
            )
        }
        (
            DispatchedNormalizedExternalAssistant::Inkling2(prepared),
            ExternalAssistantTargetProfile::Inkling2(_),
            crate::composite_execution::ExternalPredictionCaptureRequest::OrderedLayerOutputs {
                target_paths,
                ..
            },
        ) => {
            let assistant = prepared.selected.config();
            let capacity = NonZeroUsize::new(assistant.capacity())
                .ok_or_else(|| invalid_assistant("Inkling 2 DSpark proposal capacity is zero"))?;
            let entries = target_paths
                .iter()
                .map(|path| {
                    let path = external_contract_identity(path.clone())?;
                    SpeculativeCaptureEntry::new(
                        path.clone(),
                        vec![batch, sequence, assistant.hidden_size()],
                        owner.clone(),
                        path,
                    )
                    .and_then(|entry| entry.with_bounded_dimension(1))
                    .map_err(invalid_assistant)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let capture = SpeculativeCaptureSchema::new(
                external_contract_identity("inkling2-dspark/ordered-target-taps")?,
                entries,
            )
            .map_err(invalid_assistant)?;
            let assistant_identity = external_contract_identity(format!(
                "inkling2-dspark/width={};capacity={capacity};capture={target_paths:?}",
                assistant.hidden_size(),
            ))?;
            let (artifact_identity, format_identity) = prepared
                .selected
                .checkpoint()
                .speculative_identities(&assistant_identity)?;
            (
                "inkling2-dspark",
                capacity,
                assistant_identity,
                artifact_identity,
                format_identity,
                format!("capacity={capacity};taps={target_paths:?}"),
                capture,
                vec![
                    "target.verification_checkpoint".to_owned(),
                    "assistant.committed_context".to_owned(),
                    "assistant.proposal_recurrence".to_owned(),
                    "assistant.proposal_logits".to_owned(),
                ],
                true,
            )
        }
        _ => {
            return Err(invalid_assistant(
                "compatible external assistant contract family or capture mismatch",
            ));
        }
    };

    if request.maximum_draft_tokens > architecture_capacity {
        return Err(invalid_assistant(format!(
            "requested external draft capacity {} exceeds architecture capacity {}",
            request.maximum_draft_tokens, architecture_capacity
        )));
    }
    let strategy_identity = external_contract_identity(format!(
        "{family}/{strategy_detail};batch={batch};sequence={sequence}"
    ))?;
    let strategy = SpeculativeStrategyRequirements::external(
        strategy_identity.clone(),
        request.maximum_draft_tokens,
        request.tokenizer_fingerprint,
    );
    state.push("assistant.materialized_parameters".to_owned());
    let state_components = state
        .into_iter()
        .map(|component| external_contract_identity(format!("{family}/{component}")))
        .collect::<Result<Vec<_>, _>>()?;
    let identity = SpeculativeStateCacheIdentityIngredients::new(
        target_identity.clone(),
        strategy_identity.clone(),
        Some(assistant_identity),
        Some(request.tokenizer_fingerprint),
        artifact_identity,
        format_identity,
        topology,
        request.topology.global_rank(),
        request.processor,
        state_components,
    )
    .map_err(invalid_assistant)?;
    let mechanisms = SpeculativeMechanismRequirements::new(
        grouped.then_some(SpeculativeMechanism::GroupedNeuralOperations),
    );
    let requirements = SpeculativeRealizationRequirements::new(
        target_identity.clone(),
        strategy,
        capture.clone(),
        mechanisms,
        identity,
    )
    .map_err(invalid_assistant)?;
    let architecture_proof = SpeculativeArchitectureCompatibilityProof::new(
        target_identity,
        strategy_identity,
        capture.identity().clone(),
    );
    Ok(ExternalSpeculativeContract {
        requirements,
        architecture_proof,
        tokenizer_proof: request.tokenizer_proof,
        target_capture: capture,
    })
}

/// Inspects and admits an external draft assistant without selecting a backend.
///
/// Configuration, container format, family dispatch, GGUF metadata, and the
/// strict tensor contract and resolved layout are fixed here. Concrete
/// backends receive only this plan and may open or map the selected weight
/// payloads during materialization after revalidating that admission.
pub fn prepare_external_assistant(
    source: impl AsRef<std::path::Path>,
) -> Result<ExternalAssistantPreparation, ArtifactError> {
    let source = source.as_ref();
    if source
        .file_name()
        .is_some_and(|name| name == "mtp.safetensors")
    {
        let root = source
            .parent()
            .ok_or_else(|| invalid_assistant("assistant sidecar has no target root"))?;
        let config = oi_kit_inference_checkpoint::safetensors::checkpoint_member_path(
            root,
            std::path::Path::new("config.json"),
        )
        .map_err(invalid_assistant)?;
        let config_json: Value =
            serde_json::from_slice(&std::fs::read(config)?).map_err(invalid_assistant)?;
        if config_json.get("model_type").and_then(Value::as_str) == Some("inkling2_loop") {
            return prepare_inkling2_sidecar(root, &config_json);
        }
    }
    let inspection = oi_kit_inference_core::inspect_artifact(source, &AssistantConfigurations)?;
    let family = inspection.configuration().family();
    let config_json = inspection.configuration().json();
    let metadata = inspection.gguf_checkpoint().map(gguf_metadata);

    match family {
        "gemma4_assistant" => {
            let config = match inspection.format() {
                ArtifactFormat::SafeTensors => gemma4::AssistantConfig::from_json(
                    &serde_json::to_vec(config_json.expect("SafeTensors inspection has JSON"))?,
                )
                .map_err(invalid_assistant)?,
                ArtifactFormat::Gguf => gemma4::AssistantConfig::from_gguf_metadata(
                    inspection
                        .gguf_checkpoint()
                        .expect("GGUF inspection has checkpoint"),
                    metadata.as_ref().expect("GGUF inspection has metadata"),
                )
                .map_err(invalid_assistant)?,
                _ => {
                    return Err(ArtifactError::InvalidArtifact(
                        "unsupported Gemma assistant artifact format".into(),
                    ));
                }
            };
            let definition =
                gemma4::AssistantDefinition::new(config.clone()).map_err(invalid_assistant)?;
            let names = definition.gguf_names().map_err(invalid_assistant)?;
            let checkpoint = prepared_checkpoint(
                &inspection,
                || gemma4::assistant_safetensors_plan(&definition),
                || gemma4::assistant_gguf_plan(&definition),
                |name| names.translate(name),
            )?;
            Ok(ExternalAssistantPreparation {
                dispatched: DispatchedExternalAssistantPreparation::Gemma4(
                    PreparedExternalAssistant {
                        checkpoint,
                        config,
                        definition: Arc::new(definition),
                        _architecture: PhantomData,
                    },
                ),
            })
        }
        "muse_glimmer_assistant" => {
            let config = match inspection.format() {
                ArtifactFormat::SafeTensors => muse::DFlashConfig::from_hf_json(
                    &serde_json::to_vec(config_json.expect("SafeTensors inspection has JSON"))?,
                )
                .map_err(invalid_assistant)?,
                ArtifactFormat::Gguf => muse::DFlashConfig::from_gguf_metadata(
                    metadata.as_ref().expect("GGUF inspection has metadata"),
                )
                .map_err(invalid_assistant)?,
                _ => {
                    return Err(ArtifactError::InvalidArtifact(
                        "unsupported Muse/Glimmer assistant artifact format".into(),
                    ));
                }
            };
            let config = MuseAssistantConfig::Glimmer(config);
            let definition = MuseAssistantArchitecture::parameter_definition(&config)
                .map_err(invalid_assistant)?;
            let checkpoint = prepared_checkpoint(
                &inspection,
                || definition.safetensors_plan(),
                || definition.gguf_plan(),
                muse::translate_dflash_gguf_weight_name,
            )?;
            Ok(ExternalAssistantPreparation {
                dispatched: DispatchedExternalAssistantPreparation::Muse(
                    PreparedExternalAssistant {
                        checkpoint,
                        definition: Arc::new(definition),
                        config,
                        _architecture: PhantomData,
                    },
                ),
            })
        }
        "muse_spark_assistant" => {
            let released = muse::assistant::spark::SparkAssistantConfig::from_hf_value(
                config_json.ok_or_else(|| {
                    invalid_assistant(
                        "Spark assistants require their released SafeTensors configuration",
                    )
                })?,
            )
            .map_err(invalid_assistant)?;
            let config = MuseAssistantConfig::Spark(
                muse::assistant::spark::SparkAssistantLoadConfig::new(released),
            );
            let definition = MuseAssistantArchitecture::parameter_definition(&config)
                .map_err(invalid_assistant)?;
            let checkpoint = prepared_checkpoint(
                &inspection,
                || definition.safetensors_plan(),
                || definition.gguf_plan(),
                str::to_owned,
            )?;
            Ok(ExternalAssistantPreparation {
                dispatched: DispatchedExternalAssistantPreparation::Muse(
                    PreparedExternalAssistant {
                        checkpoint,
                        definition: Arc::new(definition),
                        config,
                        _architecture: PhantomData,
                    },
                ),
            })
        }
        other => Err(ArtifactError::UnsupportedModelType(other.into())),
    }
}

fn prepared_checkpoint(
    inspection: &oi_kit_inference_core::ArtifactInspection,
    safetensors_plan: impl FnOnce() -> Result<SafetensorsCheckpointPlan, String>,
    gguf_plan: impl FnOnce() -> Result<oi_kit_inference_checkpoint::schema::GgufCheckpointPlan, String>,
    gguf_translate: impl FnMut(&str) -> String,
) -> Result<ExternalAssistantCheckpoint, ArtifactError> {
    match inspection.format() {
        ArtifactFormat::SafeTensors => {
            let plan = safetensors_plan().map_err(ArtifactError::InvalidArtifact)?;
            let member = AssistantSafetensorsMember::admit(
                "assistant",
                inspection
                    .safetensors_shards()
                    .expect("admitted shards")
                    .clone(),
                inspection.tensors().clone(),
                plan,
            )?;
            Ok(ExternalAssistantCheckpoint::SafeTensors {
                source: inspection.path().to_owned(),
                members: vec![member],
                target_root: None,
            })
        }
        ArtifactFormat::Gguf => {
            let checkpoint = inspection
                .gguf_checkpoint()
                .expect("GGUF inspection has checkpoint");
            let plan = gguf_plan().map_err(ArtifactError::InvalidArtifact)?;
            let resolution = resolve_gguf_plan(checkpoint, &plan).map_err(|validation| {
                ArtifactError::InvalidArtifact(format!(
                    "external assistant checkpoint contract did not resolve: {validation:?}"
                ))
            })?;
            let tensor_mapping = checkpoint
                .translated_outputs(gguf_translate)
                .map_err(|error| ArtifactError::InvalidArtifact(error.to_string()))?;
            Ok(ExternalAssistantCheckpoint::Gguf {
                checkpoint: checkpoint.clone(),
                resolution,
                tensor_mapping,
            })
        }
        _ => Err(ArtifactError::InvalidArtifact(
            "unsupported external-assistant artifact format".into(),
        )),
    }
}

fn prepare_inkling2_sidecar(
    root: &std::path::Path,
    json: &Value,
) -> Result<ExternalAssistantPreparation, ArtifactError> {
    use oi_kit_inference_checkpoint::{
        safetensors::{checkpoint_member_path, SafetensorsMetadataCatalog},
        schema::{CatalogPolicy, SafetensorsTensorConstraint, StoredDtypeConstraint},
        StoredDtype,
    };
    let config = inkling2_loop::Config::from_value(json).map_err(invalid_assistant)?;
    let geometry = DsparkAssistantGeometry::from_config(&config).map_err(invalid_assistant)?;
    let draft_plan = inkling2_loop::draft_plan(&config)
        .map_err(invalid_assistant)?
        .ok_or_else(|| invalid_assistant("target did not declare the DSpark sidecar"))?;
    let head_plan = SafetensorsCheckpointPlan::new(
        "inkling2_loop.dspark.shared_target_readout",
        vec![SafetensorsTensorConstraint::required(
            inkling2_loop::TARGET_HEAD,
            geometry.head_shape(),
            StoredDtypeConstraint::Exact(StoredDtype::BF16),
        )],
        Vec::new(),
        CatalogPolicy::non_strict(),
    )
    .map_err(invalid_assistant)?;
    let sidecar = checkpoint_member_path(root, std::path::Path::new("mtp.safetensors"))
        .map_err(invalid_assistant)?;
    let members = [
        ("assistant", sidecar, draft_plan),
        ("target_readout", root.to_owned(), head_plan),
    ]
    .into_iter()
    .map(|(role, path, plan)| {
        let headers = if role == "target_readout" {
            SafetensorsMetadataCatalog::discover_members_matching(&path, |name| {
                name == inkling2_loop::TARGET_HEAD
            })
        } else {
            SafetensorsMetadataCatalog::discover(&path)
        }
        .map_err(invalid_assistant)?;
        let catalog = oi_kit_inference_core::artifact::safetensors_tensor_catalog(
            headers.tensors(),
            |key| headers.tensor_offset(key),
        )?;
        AssistantSafetensorsMember::admit(role, headers.into_admitted_shards(), catalog, plan)
    })
    .collect::<Result<Vec<_>, _>>()?;
    let definition =
        Inkling2DsparkAssistant::parameter_definition(&geometry).map_err(invalid_assistant)?;
    Ok(ExternalAssistantPreparation {
        dispatched: DispatchedExternalAssistantPreparation::Inkling2(PreparedExternalAssistant {
            checkpoint: ExternalAssistantCheckpoint::SafeTensors {
                source: root.to_owned(),
                members,
                target_root: Some(root.canonicalize()?),
            },
            config: geometry,
            definition: Arc::new(definition),
            _architecture: PhantomData,
        }),
    })
}

fn invalid_assistant(error: impl std::fmt::Display) -> ArtifactError {
    ArtifactError::InvalidArtifact(error.to_string())
}

fn gguf_metadata(checkpoint: &Checkpoint) -> HashMap<String, MetadataValue> {
    checkpoint
        .metadata()
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

struct AssistantConfigurations;

impl ModelConfigurationResolver for AssistantConfigurations {
    type ArtifactPlan = ();

    fn resolve_safetensors(
        &self,
        json: &Value,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
        let bytes = serde_json::to_vec(json)?;
        let model_type = json
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ArtifactError::InvalidArtifact("assistant config is missing model_type".into())
            })?;
        let family = if muse::assistant::spark::SparkAssistantConfig::declared_by(json) {
            muse::assistant::spark::SparkAssistantConfig::from_hf_value(json)
                .map_err(invalid_assistant)?;
            "muse_spark_assistant"
        } else {
            match model_type {
                "gemma4_assistant" => {
                    gemma4::AssistantConfig::from_json(&bytes).map_err(invalid_assistant)?;
                    "gemma4_assistant"
                }
                "muse_glimmer_assistant" => {
                    muse::DFlashConfig::from_hf_json(&bytes).map_err(invalid_assistant)?;
                    "muse_glimmer_assistant"
                }
                other => return Err(ArtifactError::UnsupportedModelType(other.into())),
            }
        };
        Ok(ResolvedModelConfiguration::new(
            ModelConfiguration::new(
                model_type,
                model_type,
                family,
                LoadingProtocol::Model,
                Some(json.clone()),
            )?,
            (),
        ))
    }

    fn resolve_gguf(
        &self,
        architecture: &str,
        checkpoint: &Checkpoint,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
        let metadata = gguf_metadata(checkpoint);
        let family = match architecture {
            "gemma4_assistant" | "gemma4-assistant" => {
                gemma4::AssistantConfig::from_gguf_metadata(checkpoint, &metadata)
                    .map_err(invalid_assistant)?;
                "gemma4_assistant"
            }
            "dflash" => {
                muse::DFlashConfig::from_gguf_metadata(&metadata).map_err(invalid_assistant)?;
                "muse_glimmer_assistant"
            }
            other => return Err(ArtifactError::UnsupportedGgufArchitecture(other.into())),
        };
        Ok(ResolvedModelConfiguration::new(
            ModelConfiguration::new(architecture, family, family, LoadingProtocol::Model, None)?,
            (),
        ))
    }

    fn gguf_companion_requirements(
        &self,
        _architecture: &str,
        _checkpoint: &Checkpoint,
    ) -> Result<Vec<oi_kit_inference_core::GgufCompanionRequirement>, ArtifactError> {
        Ok(Vec::new())
    }
}
