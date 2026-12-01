//! Cold exact binding plans for independently leased EAR neural decoder units.

use oi_kit_inference_core::SubmissionBackend;

use crate::{
    ear_decoder::DecoderUnit,
    ear_decoder_layered::{BoundEarDecoder, DecoderKernel},
};
use oi_kit_inference_checkpoint::{recipe::RecipeDtype, store::SharedCheckpointSource};
use oi_kit_inference_core::residency::parameter_binding::WeightBinding;
use oi_kit_inference_core::BackendFailure;
use oi_kit_inference_nn::{DistributedNeuralBackend, NeuralBackend, Tensor};
use oi_kit_inference_runtime::{
    ComponentPreparationError, ComponentRecipeConversion, LocalModelLayout, PreparedComponent,
};
use oi_kit_inference_runtime::{LayeredTensorCohort, ParameterUnitMechanisms};

use crate::ear_decoder::DecoderConfig;

type LeasedDecoder<B, H, C> = BoundEarDecoder<
    B,
    <H as ParameterUnitMechanisms<B>>::UnitPolicy<DecoderUnit<<B as NeuralBackend>::Tensor>>,
    C,
>;

/// Invalid component geometry or exact retained parameter contract.
#[derive(Debug, thiserror::Error)]
pub enum DecoderPreparationError {
    /// Shared exact preparation failed.
    #[error(transparent)]
    Preparation(#[from] ComponentPreparationError),
    /// Decoder geometry cannot be constructed.
    #[error(transparent)]
    Decoder(#[from] crate::Error),
    /// A required parameter is missing from the selected component.
    #[error("EAR decoder parameter {0} is missing")]
    MissingParameter(String),
}

/// Cold bindings for each upsampling, ConvNeXt and output-projection unit.
///
/// This reads no payload and constructs no native module. Only the admitted
/// physical inputs used by these units remain visible. Execution F32 casts and
/// conversion bounds use the shared checkpoint recipe machinery. This component
/// contract declares no waveform or conversational execution capability.
pub struct PreparedDecoderBindings {
    prepared: PreparedComponent<crate::declarations::DecoderDeclaration>,
}

impl PreparedDecoderBindings {
    /// Projects explicit low-level admitted component recipes without artifact
    /// discovery or native allocation. Shapes follow the symbolic architecture;
    /// neighboring component payloads are excluded.
    pub fn from_recipes<'a>(
        declaration: crate::declarations::DecoderDeclaration,
        source: SharedCheckpointSource,
        parameters: impl FnMut(
            &str,
        )
            -> Option<&'a oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    ) -> Result<Self, DecoderPreparationError> {
        let prepared = PreparedComponent::prepare_physical_recipes(
            "ear/decoder/leased-units",
            declaration,
            source,
            parameters,
            Some(ComponentRecipeConversion {
                dtype: RecipeDtype::F32,
                from: &[RecipeDtype::F16, RecipeDtype::BF16],
            }),
            |name| DecoderPreparationError::MissingParameter(name.into()),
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
    ) -> crate::ComponentBindingResult<LeasedDecoder<B, H, C>>
    where
        B: DistributedNeuralBackend
            + SubmissionBackend<Executor = <<B as NeuralBackend>::Tensor as Tensor>::Context>
            + 'static,
        H: ParameterUnitMechanisms<B>,
        C: LayeredTensorCohort<B>,
    {
        let selected = if let Some(cohort) = &cohort {
            let (manifest, group) = cohort.selection();
            let width = self
                .config()
                .unit_specs()
                .map_err(BackendFailure::from_error)?
                .iter()
                .map(|spec| match spec {
                    crate::ear_decoder::DecoderUnitSpec::Upsample { output, .. }
                    | crate::ear_decoder::DecoderUnitSpec::Output { output, .. } => *output,
                    crate::ear_decoder::DecoderUnitSpec::Block { width, .. } => *width,
                })
                .max()
                .expect("validated nonempty decoder") as usize;
            let sum =
                oi_kit_inference_core::communication::CommunicationOperationRequirement::tensors(
                    oi_kit_inference_core::communication::CommunicationOperation::AllReduceSum,
                    [oi_kit_inference_core::checkpoint::TensorDtype::F32],
                    oi_kit_inference_core::communication::CommunicationTensorLimits::new(
                        1, 3, width, None,
                    )
                    .map_err(BackendFailure::from_error)?,
                    true,
                )
                .map_err(BackendFailure::from_error)?;
            oi_kit_inference_runtime::replicated_execution::validate_collective_coordination(
                manifest,
                group,
                [sum],
            )
            .map_err(BackendFailure::from_error)?;
            self.select_parallel(cohort.tensor_topology()?)
                .map_err(BackendFailure::from_error)?
                .0
        } else {
            if self.local_layout().is_some() {
                return Err(BackendFailure::from_error(crate::Error::InvalidShape(
                    "tensor-local parameter placement requires its selected cohort".into(),
                )));
            }
            self
        };
        let (declaration, local, invocations, source, units) = selected.into_parts();
        let definition = declaration.definition().clone();
        let kernel = match local.as_ref() {
            Some(layout) => DecoderKernel::<B>::new_parallel(declaration, layout),
            None => DecoderKernel::<B>::new(declaration),
        }
        .map_err(BackendFailure::from_error)?;
        let architecture = oi_kit_inference_runtime::ComponentAdapter::new(definition, kernel)
            .map_err(BackendFailure::from_error)?;
        oi_kit_inference_runtime::BoundLayerwiseComponent::bind(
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

    /// Selects exact tensor placement or validates a retained selection without
    /// applying its recipes a second time. Source authority remains unchanged.
    pub fn select_parallel(
        self,
        topology: oi_kit_inference_core::ParallelRankTopology,
    ) -> Result<(Self, LocalModelLayout), DecoderPreparationError> {
        let layout = self.prepared.tensor_parallel_layout(topology)?;
        Ok((self.into_parallel(&layout)?, layout))
    }

    /// Lowers each canonical binding through the selected shared physical layout.
    pub fn into_parallel(
        mut self,
        layout: &LocalModelLayout,
    ) -> Result<Self, DecoderPreparationError> {
        crate::ear_decoder_layered::declared_local_dimensions(
            self.prepared.declaration().spec(),
            layout,
        )?;
        self.prepared = self.prepared.select(layout)?;
        Ok(self)
    }

    /// Retains only the exact sources and canonical units owned by one pipeline stage.
    pub fn into_partition<G>(
        self,
        partition: &oi_kit_inference_runtime::ArchitecturePartition<
            G,
            crate::ear_decoder_partition::DecoderBoundarySchema,
        >,
    ) -> Result<PreparedDecoderPartitionBindings, DecoderPreparationError> {
        crate::ear_decoder_partition::validate_decoder_partition(
            self.prepared.declaration(),
            self.prepared.local_layout(),
            partition,
        )?;
        let prepared = self.prepared.select_units(partition.units())?;
        Ok(PreparedDecoderPartitionBindings { prepared })
    }

    /// Exact retained tensor placement, when selected.
    pub fn local_layout(&self) -> Option<&LocalModelLayout> {
        self.prepared.local_layout()
    }

    /// Validated neural decoder geometry.
    pub fn config(&self) -> &DecoderConfig {
        self.prepared.declaration().config()
    }

    /// Exact prepared unit bindings for cold resource accounting.
    pub fn unit_bindings(&self) -> &[Vec<WeightBinding>] {
        self.prepared.unit_bindings()
    }

    /// Restricted retained source used by these exact bindings.
    pub fn source(&self) -> &SharedCheckpointSource {
        self.prepared.source()
    }

    /// Consumes exact source authority and the canonical ordered binding plan.
    fn into_parts(
        self,
    ) -> (
        crate::declarations::DecoderDeclaration,
        Option<LocalModelLayout>,
        oi_kit_inference_runtime::ExecutionUnitAddressMap,
        SharedCheckpointSource,
        Vec<Vec<WeightBinding>>,
    ) {
        let (definition, local, layout, source, units) = self
            .prepared
            .into_declared_unit_parts()
            .expect("component declares only independently leased units");
        (definition, local, layout, source, units)
    }
}

/// Canonically addressed streaming decoder units and their restricted retained sources.
/// Mutable convolution state is selected separately by the architecture partition.
pub struct PreparedDecoderPartitionBindings {
    prepared: PreparedComponent<crate::declarations::DecoderDeclaration>,
}
impl PreparedDecoderPartitionBindings {
    /// Retained typed construction and execution declaration.
    pub fn declaration(&self) -> &crate::declarations::DecoderDeclaration {
        self.prepared.declaration()
    }

    /// Global streaming decoder geometry.
    pub fn config(&self) -> &DecoderConfig {
        self.prepared.declaration().config()
    }
    /// Exact canonical parameter namespace.
    pub fn prefix(&self) -> &str {
        self.prepared.declaration().prefix()
    }
    /// Complete definition retained independently of the selected pipeline units.
    pub fn definition(&self) -> &oi_kit_inference_runtime::ComponentDefinition {
        self.prepared.declaration().definition()
    }
    /// Global TP declaration retained independently of selected pipeline units.
    pub fn local_layout(&self) -> Option<&LocalModelLayout> {
        self.prepared.local_layout()
    }
    /// Source authority limited to owned recipes.
    pub fn source(&self) -> &SharedCheckpointSource {
        self.prepared.source()
    }
    /// Global unit addresses and exact materialization recipes.
    pub fn unit_bindings(
        &self,
    ) -> impl ExactSizeIterator<
        Item = (
            oi_kit_inference_runtime::ExecutionUnitAddress,
            &[WeightBinding],
        ),
    > {
        self.prepared.addressed_unit_bindings()
    }
    /// Consumes the retained stage selection without reopening artifacts.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        crate::declarations::DecoderDeclaration,
        Option<LocalModelLayout>,
        oi_kit_inference_runtime::ExecutionUnitAddressMap,
        SharedCheckpointSource,
        Vec<(
            oi_kit_inference_runtime::ExecutionUnitAddress,
            Vec<WeightBinding>,
        )>,
    ) {
        let (definition, local_layout, invocations, source, units) = self
            .prepared
            .into_addressed_unit_parts()
            .expect("partition declares only independently leased units");
        (definition, local_layout, invocations, source, units)
    }
}
