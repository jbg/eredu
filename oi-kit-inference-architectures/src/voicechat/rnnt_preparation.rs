//! Exact cold recipes for independently leased RNNT prediction and joint units.

use oi_kit_inference_core::SubmissionBackend;

use std::collections::BTreeMap;

use super::{
    rnnt_layered::{RnntKernel, RnntUnit},
    rnnt_projection_layered::BoundRnnt,
};
use oi_kit_inference_core::BackendFailure;
use oi_kit_inference_nn::{DistributedNeuralBackend, NeuralBackend, Tensor};
use oi_kit_inference_runtime::{LayeredTensorCohort, ParameterUnitMechanisms};

use oi_kit_inference_checkpoint::{
    recipe::{DerivedWeightRecipe, RecipeDtype},
    store::SharedCheckpointSource,
};
use oi_kit_inference_core::residency::parameter_binding::WeightBinding;
use oi_kit_inference_runtime::{
    ComponentPreparationError, ComponentRecipeConversion, LocalModelLayout, PreparedComponent,
};

use super::{
    artifact::{ParameterAdmission, RetainedVoiceChatArtifacts},
    checkpoint::Component,
    parameters::{admitted_member, SpeechParameterError},
    rnnt::{RnntDimensions, RnntError},
    rnnt_specs::released_declaration,
};

pub use super::rnnt_specs::RnntDeclaration;

/// Invalid RNNT geometry, retained source authority, or execution recipe.
#[derive(Debug, thiserror::Error)]
pub enum RnntPreparationError {
    /// Shared exact preparation failed.
    #[error(transparent)]
    Preparation(#[from] ComponentPreparationError),
    /// Architecture geometry cannot be constructed.
    #[error(transparent)]
    Rnnt(#[from] RnntError),
    /// A required retained component or parameter is absent.
    #[error(transparent)]
    Parameters(#[from] SpeechParameterError),
    /// Tensor topology or a repeated placement selection is inconsistent.
    #[error("invalid RNNT tensor partition: {0}")]
    Parallel(String),
    /// The selected communication group cannot cover an exact neural operation.
    #[error(transparent)]
    Communication(#[from] oi_kit_inference_core::communication::CommunicationCapabilityError),
    /// A communication requirement or descriptor is malformed.
    #[error(transparent)]
    Manifest(#[from] oi_kit_inference_core::communication::CommunicationManifestError),
    /// A required canonical parameter has no recipe.
    #[error("VoiceChat RNNT parameter {0} is missing")]
    MissingParameter(String),
}

/// Restricted checkpoint authority and F32 recipes in architecture unit order.
///
/// Preparation reads metadata only. Learned parameters are distinct from recurrent
/// state and can be materialized independently through shared residency providers.
pub struct PreparedRnntBindings {
    pub(super) prepared: PreparedComponent<RnntDeclaration>,
}
impl PreparedRnntBindings {
    /// Projects the admitted component without resolving or reopening artifacts.
    pub fn from_retained(
        artifacts: &RetainedVoiceChatArtifacts,
    ) -> Result<Self, RnntPreparationError> {
        let source = artifacts
            .component_source(Component::Rnnt)
            .ok_or(SpeechParameterError::MissingComponent(Component::Rnnt))?;
        Self::from_parameters(
            released_declaration()?.clone(),
            source.clone(),
            artifacts.plan().parameters(),
        )
    }

    /// Checks admitted component metadata before normalizing execution recipes.
    pub fn from_parameters(
        declaration: RnntDeclaration,
        source: SharedCheckpointSource,
        parameters: &BTreeMap<String, ParameterAdmission>,
    ) -> Result<Self, RnntPreparationError> {
        for owned in declaration.definition().parameters().groups() {
            for member in owned.members() {
                admitted_member(parameters, &source, Component::Rnnt, member)?;
            }
        }
        Self::from_declaration(declaration, source, |name| {
            parameters.get(name).map(|parameter| &parameter.recipe)
        })
    }

    /// Selects exact component recipes from a low-level retained source.
    /// F16/BF16 recipes use bounded F32 casts; integer execution weights fail cold.
    pub fn from_recipes(
        declaration: RnntDeclaration,
        source: SharedCheckpointSource,
        parameters: &BTreeMap<String, DerivedWeightRecipe>,
    ) -> Result<Self, RnntPreparationError> {
        Self::from_declaration(declaration, source, |name| parameters.get(name))
    }

    fn from_declaration<'a>(
        declaration: RnntDeclaration,
        source: SharedCheckpointSource,
        parameters: impl FnMut(&str) -> Option<&'a DerivedWeightRecipe>,
    ) -> Result<Self, RnntPreparationError> {
        let prepared = PreparedComponent::prepare_physical_recipes(
            "voicechat/rnnt/leased-units",
            declaration,
            source,
            parameters,
            Some(ComponentRecipeConversion {
                dtype: RecipeDtype::F32,
                from: &[RecipeDtype::F16, RecipeDtype::BF16],
            }),
            |name| RnntPreparationError::MissingParameter(name.into()),
        )?;
        Ok(Self { prepared })
    }

    /// Binds prepared units locally or to an explicitly selected tensor cohort.
    pub fn bind<B, H, C>(
        self,
        residency: oi_kit_inference_runtime::LayerWeightResidency,
        context: &<B::Tensor as Tensor>::Context,
        mechanisms: &H,
        cohort: Option<C>,
    ) -> Result<
        (
            BoundRnnt<B, H::UnitPolicy<RnntUnit<B>>, C>,
            oi_kit_inference_runtime::LayerwiseModelMetadata,
        ),
        BackendFailure,
    >
    where
        B: DistributedNeuralBackend
            + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>
            + 'static,
        H: ParameterUnitMechanisms<B>,
        C: LayeredTensorCohort<B>,
    {
        let selected = if let Some(cohort) = &cohort {
            let (manifest, group) = cohort.selection();
            validate_parallel_communication(self.dimensions(), manifest, group)
                .map_err(BackendFailure::from_error)?;
            self.select_parallel(cohort.tensor_topology()?)
                .map_err(BackendFailure::from_error)?
                .0
        } else {
            if self.local_layout().is_some() {
                return Err(BackendFailure::from_error(RnntError::InvalidConfiguration(
                    "tensor-local parameter placement requires its selected cohort",
                )));
            }
            self
        };
        let (declaration, local, invocations, source, units) = selected.into_parts();
        let definition = declaration.definition().clone();
        let kernel = match local.as_ref() {
            Some(layout) => RnntKernel::<B>::new_parallel(declaration, layout),
            None => RnntKernel::<B>::new(declaration),
        }
        .map_err(BackendFailure::from_error)?;
        let architecture = oi_kit_inference_runtime::ComponentAdapter::new(definition, kernel)
            .map_err(BackendFailure::from_error)?;
        BoundRnnt::bind(
            architecture,
            source,
            invocations,
            units,
            residency,
            context,
            mechanisms,
            cohort,
        )
    }

    /// Selects vocabulary rows while retaining replicated recurrent and joint
    /// parameters. Repeated selection validates the exact retained topology.
    pub fn select_parallel(
        self,
        topology: oi_kit_inference_core::ParallelRankTopology,
    ) -> Result<(Self, LocalModelLayout), RnntPreparationError> {
        let layout = self.prepared.tensor_parallel_layout(topology)?;
        Ok((self.into_parallel(&layout)?, layout))
    }

    /// Applies exact rank-local recipes without expanding retained source authority.
    pub fn into_parallel(
        mut self,
        layout: &LocalModelLayout,
    ) -> Result<Self, RnntPreparationError> {
        self.declaration().local_dimensions(layout)?;
        self.prepared = self.prepared.select(layout)?;
        Ok(self)
    }

    /// Exact retained vocabulary placement, if tensor parallelism was selected.
    pub fn local_layout(&self) -> Option<&LocalModelLayout> {
        self.prepared.local_layout()
    }

    /// Typed ownership retained through exact source and vocabulary placement selection.
    pub fn declaration(&self) -> &RnntDeclaration {
        self.prepared.declaration()
    }
    /// Exact prediction and joint geometry retained during preparation.
    pub fn dimensions(&self) -> RnntDimensions {
        self.declaration().dimensions()
    }
    /// Canonical unit bindings for selected-task resource accounting.
    pub fn unit_bindings(&self) -> &[Vec<WeightBinding>] {
        self.prepared.unit_bindings()
    }
    /// Restricted retained source used by every execution recipe.
    pub fn source(&self) -> &SharedCheckpointSource {
        self.prepared.source()
    }
    /// Complete semantic declaration retained through recipe and placement selection.
    pub fn definition(&self) -> &oi_kit_inference_runtime::ComponentDefinition {
        self.prepared.declaration().definition()
    }
    /// Transfers source authority and architecture-ordered unit bindings.
    fn into_parts(
        self,
    ) -> (
        RnntDeclaration,
        Option<LocalModelLayout>,
        oi_kit_inference_runtime::ExecutionUnitAddressMap,
        SharedCheckpointSource,
        Vec<Vec<WeightBinding>>,
    ) {
        let (declaration, local, layout, source, units) = self
            .prepared
            .into_declared_unit_parts()
            .expect("component declares only independently leased units");
        (declaration, local, layout, source, units)
    }
}

/// Validates RNNT's exact logical tensor and decision communication before any
/// parameter materialization. Backend-private gather padding is not a second
/// architecture operation; its storage is owned by the selected gather mechanism.
pub fn validate_parallel_communication(
    dimensions: RnntDimensions,
    manifest: &oi_kit_inference_core::communication::CommunicationManifest,
    group: oi_kit_inference_core::CollectiveGroupId,
) -> Result<(), RnntPreparationError> {
    validate_neural_communication(dimensions, manifest, group, true)
}

/// Shared exact neural admission; projection-only owners omit greedy decisions.
pub(crate) fn validate_neural_communication(
    dimensions: RnntDimensions,
    manifest: &oi_kit_inference_core::communication::CommunicationManifest,
    group: oi_kit_inference_core::CollectiveGroupId,
    include_decisions: bool,
) -> Result<(), RnntPreparationError> {
    use oi_kit_inference_core::checkpoint::TensorDtype;
    use oi_kit_inference_core::communication::CommunicationOperation as Op;
    use oi_kit_inference_core::communication::{
        CommunicationCapabilities, CommunicationOperationRequirement as Requirement,
        CommunicationTensorLimits,
    };
    dimensions.validate()?;
    let selected = manifest
        .groups()
        .iter()
        .find(|item| item.id() == group)
        .ok_or_else(|| {
            RnntPreparationError::Parallel("RNNT communication group is absent".into())
        })?;
    if selected.local_index().is_none() {
        return Err(RnntPreparationError::Parallel(
            "local rank is not an RNNT communication member".into(),
        ));
    }
    if manifest.completion_policy().is_none() {
        return Err(RnntPreparationError::Parallel(
            "RNNT communication requires bounded completion".into(),
        ));
    }
    let vocabulary = (dimensions.vocab_size + 1) as usize;
    let degree = selected.members().len();
    if degree > vocabulary {
        return Err(RnntPreparationError::Parallel(
            "RNNT tensor degree exceeds vocabulary rows".into(),
        ));
    }
    let rows = vocabulary.div_ceil(degree);
    let width = dimensions.predictor_width as usize;
    let admitted =
        CommunicationCapabilities::new(selected.requirements().operations().iter().cloned())?;
    if include_decisions {
        admitted.validate_requirement(&Requirement::failure_agreement(true))?;
        admitted.validate_requirement(&Requirement::tensors(
            Op::Broadcast,
            [TensorDtype::I32],
            CommunicationTensorLimits::new(1, 1, 1, None)?,
            true,
        )?)?;
    }
    for requirement in [
        Requirement::tensors(
            Op::AllReduceSum,
            [TensorDtype::F32],
            CommunicationTensorLimits::new(1, 2, width, None)?,
            true,
        )?,
        Requirement::tensors(
            Op::AllGatherUneven,
            [TensorDtype::F32],
            CommunicationTensorLimits::new(1, 2, rows, None)?
                .with_output_tensor_elements(vocabulary)?,
            true,
        )?,
    ] {
        admitted.validate_requirement(&requirement)?;
    }
    Ok(())
}
