//! Total backend-neutral selections retained between cold admission and materialization.

use oi_kit_inference_core::communication::PipelineActivationDtype;
use std::collections::BTreeSet;
use std::sync::Arc;

use oi_kit_inference_core::communication::CommunicationManifest;
use oi_kit_inference_core::{
    artifact::ArtifactAdmissionToken, CollectiveGroupId, PreparationAdmission, SessionCapabilities,
};
use oi_kit_inference_runtime::{
    ParameterBankResidency, ReplicatedTextRequirements, SelectedReplicatedTextRealization,
    SelectedSpeculativeRealization,
};

use crate::{
    configuration::PredictionExtensionPlan,
    partitioned_execution::SelectedPartitionedAdmission,
    replicated_text::{
        CompositeTextRequirements, SelectedCompositeTextRealization,
        SelectedReplicatedTextExecution, SelectedReplicatedTextExecutionDispatcher,
    },
    RoutedTextRequirements, SelectedRoutedTextRealization,
};

/// Source-free request-specific construction retained beside total selection.
/// It owns only immutable headers and mechanism choices, never its inspection cache.
#[derive(Clone)]
pub(crate) enum SelectedQwen4Construction {
    Partitioned {
        selected: crate::qwen4_exp::prepared::SelectedTargetPartitionExecution,
        prediction: Option<Arc<crate::prepared_sources::prediction::InspectedPredictionSource>>,
    },
    ConditionalPartitioned {
        selected: crate::qwen4_exp::prepared::SelectedConditionalPartitionExecution,
        prediction: Option<Arc<crate::prepared_sources::prediction::InspectedPredictionSource>>,
    },
    Target {
        selected: crate::qwen4_exp::prepared::SelectedTargetPreparation,
        prediction: Option<Arc<crate::prepared_sources::prediction::InspectedPredictionSource>>,
    },
    Conditional {
        selected: crate::qwen4_exp::prepared::SelectedConditionalHeaderExecution,
        prediction: Option<Arc<crate::prepared_sources::prediction::InspectedPredictionSource>>,
    },
}

impl std::fmt::Debug for SelectedQwen4Construction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectedQwen4Construction")
            .field("selection", self.selected())
            .finish()
    }
}

impl SelectedQwen4Construction {
    fn projected_parameter_layout(
        &self,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        rank: oi_kit_inference_core::ParallelRankTopology,
    ) -> Result<oi_kit_inference_runtime::LocalModelLayout, String> {
        let spec = self.selected_target_spec()?;
        let conditional = matches!(self, Self::ConditionalPartitioned { .. });
        let tensor = spec
            .tensor_partition(rank.tensor_parallel_rank(), rank.tensor_parallel_size())
            .map_err(|error| error.to_string())?;
        let mut layout = tensor
            .projected_layout(parameters, rank)
            .map_err(|error| error.to_string())?;
        if conditional {
            // Vision follows the shared head/merger partition rules. Target physical
            // ranges above retain GQA replicas, fused recurrent order and companions.
            let vision = oi_kit_inference_runtime::derive_partitioned_group_layout(
                parameters
                    .groups()
                    .iter()
                    .filter(|group| group.logical_name().starts_with("model.visual.")),
                rank,
            )?;
            for (name, tensor) in vision.tensors() {
                layout.insert(name.to_owned(), tensor.clone());
            }
        }
        if let Some((retained_rank, retained)) = parameters.partition_layout() {
            if retained_rank.topology() != rank.topology() {
                return Err("requested projection differs from retained topology".into());
            }
            if retained_rank == rank && retained != &layout {
                return Err(
                    "projected parameter placement differs from retained construction".into(),
                );
            }
        }
        Ok(layout)
    }

    fn selected_target_spec(&self) -> Result<crate::qwen4_exp::target::TargetSpec, String> {
        match self {
            Self::Partitioned { selected, .. } => selected
                .plan()
                .selected_target_spec(selected.selected().base()),
            Self::ConditionalPartitioned { selected, .. } => selected.selected_target_spec(),
            _ => return Err("retained construction is not partitioned".into()),
        }
        .map_err(|error| error.to_string())
    }

    fn unit_observations(
        &self,
        descriptor: &oi_kit_inference_core::ArchitectureDescriptor,
    ) -> Result<Vec<crate::partitioned_execution::PartitionedUnitObservation>, String> {
        let spec = self.selected_target_spec()?;
        crate::qwen4_exp::target::partition_unit_observations(&spec, descriptor)
    }

    pub(crate) fn selected(&self) -> &SelectedRoutedTextRealization {
        match self {
            Self::Partitioned { selected, .. } => selected.selected().base(),
            Self::ConditionalPartitioned { selected, .. } => match selected.selected().base() {
                SelectedCompositeTextRealization::Routed { execution, .. } => execution,
                SelectedCompositeTextRealization::Direct(_) => {
                    unreachable!("retained routed conditional selection")
                }
            },
            Self::Target { selected, .. } => selected.selected(),
            Self::Conditional { selected, .. } => selected.realization(),
        }
    }

    pub(crate) fn conditional_header_plan(
        &self,
    ) -> Option<&crate::qwen4_exp::prepared::ConditionalHeaderExecutionPlan> {
        match self {
            Self::Conditional { selected, .. } => Some(selected.header_plan()),
            Self::ConditionalPartitioned { selected, .. } => Some(selected.header_plan()),
            _ => None,
        }
    }

    pub(crate) fn target_artifact(
        &self,
    ) -> Option<&crate::qwen4_exp::prepared::TargetArtifactDeclaration> {
        match self {
            Self::Target { selected, .. } => Some(selected.artifact()),
            Self::Partitioned { selected, .. } => Some(selected.target_artifact()),
            _ => None,
        }
    }

    pub(crate) fn prediction_source(
        &self,
    ) -> Option<&crate::prepared_sources::prediction::InspectedPredictionSource> {
        match self {
            Self::Target { prediction, .. }
            | Self::Conditional { prediction, .. }
            | Self::Partitioned { prediction, .. }
            | Self::ConditionalPartitioned { prediction, .. } => prediction.as_deref(),
        }
    }

    pub(crate) fn prediction_discovery(
        &self,
    ) -> Result<
        Option<(
            oi_kit_inference_core::ArchitectureDescriptor,
            &oi_kit_inference_runtime::SelectedStateRealization,
        )>,
        crate::qwen4_exp::prepared::PreparationError,
    > {
        match self {
            Self::Partitioned { selected, .. } => selected
                .prediction_state()
                .map(|state| {
                    selected
                        .prediction_descriptor()
                        .map(|descriptor| (descriptor, state))
                })
                .transpose(),
            Self::ConditionalPartitioned { selected, .. } => selected
                .prediction_state()
                .map(|state| {
                    selected
                        .prediction_descriptor()
                        .map(|descriptor| (descriptor, state))
                })
                .transpose(),
            Self::Target { selected, .. } => selected
                .prediction_state()
                .map(|state| {
                    selected
                        .prediction_descriptor()
                        .map(|descriptor| (descriptor, state))
                })
                .transpose(),
            Self::Conditional { selected, .. } => selected
                .prediction_state()
                .map(|state| {
                    selected
                        .prediction_descriptor()
                        .map(|descriptor| (descriptor, state))
                })
                .transpose(),
        }
    }

    pub(crate) fn parameter_materialization_workspace(
        &self,
        mechanisms: &impl crate::PreparationMechanismProvider,
    ) -> Result<oi_kit_inference_core::ParameterMaterializationWorkspace, String> {
        match self {
            Self::Partitioned { selected, .. } => {
                selected.parameter_materialization_workspace(mechanisms)
            }
            Self::ConditionalPartitioned { selected, .. } => {
                selected.parameter_materialization_workspace(mechanisms)
            }
            Self::Target { selected, .. } => {
                selected.parameter_materialization_workspace(mechanisms)
            }
            Self::Conditional { selected, .. } => {
                selected.parameter_materialization_workspace(mechanisms)
            }
        }
    }
}

/// Selected direct partitioned execution, including admitted communication and ownership.
pub type SelectedDensePartitionedExecution =
    SelectedPartitionedAdmission<SelectedReplicatedTextRealization, ReplicatedTextRequirements>;

/// Selected routed partitioned execution, including admitted communication and ownership.
pub type SelectedRoutedPartitionedExecution =
    SelectedPartitionedAdmission<SelectedRoutedTextRealization, RoutedTextRequirements>;

/// Selected composite partitioned execution, including admitted communication and ownership.
pub type SelectedCompositePartitionedExecution =
    SelectedPartitionedAdmission<SelectedCompositeTextRealization, CompositeTextRequirements>;

type SelectedOrdinaryExecution = SelectedReplicatedTextExecution<
    SelectedReplicatedTextRealization,
    SelectedRoutedTextRealization,
    SelectedCompositeTextRealization,
>;

#[derive(Debug, Clone)]
enum SelectedExecutionKind {
    Replicated(SelectedReplicatedTextRealization),
    Routed(SelectedRoutedTextRealization),
    Composite(SelectedCompositeTextRealization),
    PartitionedDense(SelectedDensePartitionedExecution),
    PartitionedRouted(SelectedRoutedPartitionedExecution),
    PartitionedComposite(SelectedCompositePartitionedExecution),
}

/// An owned adapter for exactly one selected execution branch.
///
/// A backend implements this trait on a concrete materializer. Dispatch is
/// monomorphized and consumes both the authoritative selection and the
/// materializer, so no branch reconstruction or dynamic dispatch is needed.
pub trait SelectedExecutionDispatcher: Sized {
    /// Completed materialization output.
    type Output;
    /// Materialization failure.
    type Error;

    /// Materializes ordinary replicated text execution.
    fn replicated(
        self,
        selected: SelectedReplicatedTextRealization,
    ) -> Result<Self::Output, Self::Error>;

    /// Materializes ordinary routed text execution.
    fn routed(self, selected: SelectedRoutedTextRealization) -> Result<Self::Output, Self::Error>;

    /// Materializes ordinary composite text execution.
    fn composite(
        self,
        selected: SelectedCompositeTextRealization,
    ) -> Result<Self::Output, Self::Error>;

    /// Materializes direct partitioned text execution.
    fn partitioned_dense(
        self,
        selected: SelectedDensePartitionedExecution,
    ) -> Result<Self::Output, Self::Error>;

    /// Materializes routed partitioned text execution.
    fn partitioned_routed(
        self,
        selected: SelectedRoutedPartitionedExecution,
    ) -> Result<Self::Output, Self::Error>;

    /// Materializes composite partitioned text execution.
    fn partitioned_composite(
        self,
        selected: SelectedCompositePartitionedExecution,
    ) -> Result<Self::Output, Self::Error>;
}

/// One authoritative backend-neutral execution selection.
///
/// The semantic branch is private. Backends can only consume it through the
/// typed dispatcher, preventing a materializer from substituting or rebuilding
/// the selection after admission.
#[derive(Debug, Clone)]
pub struct SelectedExecution {
    kind: Box<SelectedExecutionKind>,
    authored_projection: Option<Arc<SelectedQwen4Construction>>,
    pub(crate) vl_rank: Option<crate::lfm3::vision::SelectedVlRankPlacement>,
    pub(crate) prediction_parameters:
        Option<Arc<crate::prediction_extension::SelectedPredictionParameters>>,
    pub(crate) gated_delta_scan: Option<oi_kit_inference_core::recurrent::ChunkedGatedDeltaScan>,
    pub(crate) input_score_attention_workspace:
        Option<oi_kit_inference_runtime::memory_estimation::InputScoreAttentionMechanism>,
}

impl SelectedExecution {
    /// Independently owned executable prediction parameters selected before allocation.
    pub fn prediction_parameters(
        &self,
    ) -> Option<&Arc<crate::prediction_extension::SelectedPredictionParameters>> {
        self.prediction_parameters.as_ref()
    }

    fn authored_layout(
        &self,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        global_rank: usize,
    ) -> Result<Option<oi_kit_inference_runtime::LocalModelLayout>, String> {
        let Some(authority) = &self.authored_projection else {
            return Ok(None);
        };
        let topology = self
            .parallel_topology()
            .ok_or("projection has no retained topology")?;
        let rank =
            oi_kit_inference_core::ParallelRankTopology::new(topology.topology(), global_rank)
                .map_err(|error| error.to_string())?;
        authority
            .projected_parameter_layout(parameters, rank)
            .map(Some)
    }

    /// Retained native workspace facts; no device or tensor observation.
    pub fn input_score_attention_workspace(
        &self,
    ) -> Option<oi_kit_inference_runtime::memory_estimation::InputScoreAttentionMechanism> {
        self.input_score_attention_workspace
    }

    /// Resolves effective parameter coordinates on one rank of this retained
    /// execution. This is bounded descriptive geometry, not loaded authority.
    pub fn parameter_partition_layout_for_rank(
        &self,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        parameter: &str,
        global_rank: usize,
        reservation: &mut (impl oi_kit_inference_core::capture::CaptureReservation + ?Sized),
    ) -> Result<
        Option<oi_kit_inference_runtime::ParameterPartitionLayout>,
        oi_kit_inference_core::parameters::ParameterError,
    > {
        self.parameter_partition_layout_with_index(
            parameters,
            parameter,
            global_rank,
            None,
            reservation,
        )
    }

    fn partitioned_ownership(
        &self,
    ) -> Option<(
        &ReplicatedTextRequirements,
        &oi_kit_inference_runtime::PipelineRankProjection,
    )> {
        Some(match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                selected.requirements().ownership_view()
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                selected.requirements().ownership_view()
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                selected.requirements().ownership_view()
            }
            _ => return None,
        })
    }

    pub(crate) fn parameter_partition_layout_with_index(
        &self,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        parameter: &str,
        global_rank: usize,
        index: Option<&oi_kit_inference_runtime::ParameterMemberIndex>,
        reservation: &mut (impl oi_kit_inference_core::capture::CaptureReservation + ?Sized),
    ) -> Result<
        Option<oi_kit_inference_runtime::ParameterPartitionLayout>,
        oi_kit_inference_core::parameters::ParameterError,
    > {
        let tasks = self.text_realization().materialization_tasks();
        let authored = self
            .authored_layout(parameters, global_rank)
            .map_err(oi_kit_inference_core::parameters::ParameterError::Unsupported)?;
        let Some((execution, rank)) = self.partitioned_ownership() else {
            return Ok(None);
        };
        let topology = oi_kit_inference_core::ParallelRankTopology::new(
            rank.topology().topology(),
            global_rank,
        )
        .map_err(|error| {
            oi_kit_inference_core::parameters::ParameterError::Invalid(error.to_string())
        })?;
        oi_kit_inference_runtime::derive_rank_parameter_member_layout(
            execution,
            topology,
            tasks,
            parameters,
            parameter,
            index,
            authored.as_ref(),
            reservation,
        )
        .map(Some)
    }

    /// Describes global scalar component coordinates for this retained partition.
    /// A nonpartitioned execution returns `None`. This does not enable capture or
    /// interventions: those require their own admitted budgets and delivery policy.
    pub fn component_partition_layout(
        &self,
        descriptor: &oi_kit_inference_core::ArchitectureDescriptor,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
    ) -> Result<
        Option<crate::component_partition::ComponentPartitionLayout>,
        crate::component_partition::ComponentPartitionError,
    > {
        let Some(topology) = self.parallel_topology() else {
            return Ok(None);
        };
        self.component_partition_layout_for_rank(descriptor, parameters, topology.global_rank())
    }

    /// Describes any rank in this same retained execution selection. Ownership is
    /// compiled by the architecture's admission driver, not inferred from rank
    /// adjacency, checkpoint aliases or a backend's local native tensor shapes.
    /// The supplied descriptor/parameters must be those retained with this model.
    pub fn component_partition_layout_for_rank(
        &self,
        descriptor: &oi_kit_inference_core::ArchitectureDescriptor,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        global_rank: usize,
    ) -> Result<
        Option<crate::component_partition::ComponentPartitionLayout>,
        crate::component_partition::ComponentPartitionError,
    > {
        use crate::partitioned_execution::selected_component_layout_for_rank;
        let authored = self
            .authored_layout(parameters, global_rank)
            .map_err(crate::component_partition::ComponentPartitionError::ParameterLayout)?;
        let units = self
            .authored_projection
            .as_ref()
            .map(|authority| authority.unit_observations(descriptor))
            .transpose()
            .map_err(crate::component_partition::ComponentPartitionError::ParameterLayout)?
            .unwrap_or_default();
        let Some(ownership) = self.partitioned_ownership() else {
            return Ok(None);
        };
        selected_component_layout_for_rank(
            ownership,
            descriptor,
            parameters,
            global_rank,
            self.routed_realization(),
            authored.as_ref(),
            &units,
        )
        .map(Some)
    }

    /// Compiles one reusable set of component layouts for the whole retained
    /// topology. The rank bound is checked before allocating or deriving layouts.
    /// Reuse the result across selections and forwards; it contains no native state.
    pub fn component_partition_layouts(
        &self,
        descriptor: &oi_kit_inference_core::ArchitectureDescriptor,
        parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
        max_ranks: usize,
    ) -> Result<
        Option<crate::component_partition::ComponentPartitionLayouts>,
        crate::component_partition::ComponentPartitionError,
    > {
        let Some(topology) = self.parallel_topology() else {
            return Ok(None);
        };
        if topology.world_size() > max_ranks {
            return Err(oi_kit_inference_core::capture::CaptureError::Invalid(
                "component rank count exceeds its bound".into(),
            )
            .into());
        }
        let layouts = (0..topology.world_size())
            .map(|rank| {
                self.component_partition_layout_for_rank(descriptor, parameters, rank)
                    .map(|layout| layout.expect("retained partition selection"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        crate::component_partition::ComponentPartitionLayouts::new(topology.topology(), layouts)
            .map(Some)
    }

    pub(crate) fn partition_groups(
        &self,
    ) -> Option<&[oi_kit_inference_runtime::PipelineGroupOwnership]> {
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                Some(selected.requirements().groups())
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                Some(selected.requirements().groups())
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                Some(selected.requirements().groups())
            }
            _ => None,
        }
    }
    /// Exact portable rank topology of a selected partition, when present.
    pub fn parallel_topology(&self) -> Option<oi_kit_inference_core::ParallelRankTopology> {
        if let Some(rank) = &self.vl_rank {
            return Some(rank.rank());
        }
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                Some(selected.requirements().topology())
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                Some(selected.requirements().topology())
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                Some(selected.requirements().topology())
            }
            _ => None,
        }
    }

    /// Maximum decoder batch and sequence admitted by this retained partition.
    /// Media route shapes have independent limits and do not replace these bounds.
    pub fn partitioned_invocation_limits(&self) -> Option<(i32, i32)> {
        if let Some(rank) = &self.vl_rank {
            return Some((1, rank.prefix().get() as i32));
        }
        let boundary = match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => selected.requirements().boundary(),
            SelectedExecutionKind::PartitionedRouted(selected) => {
                selected.requirements().boundary()
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                selected.requirements().boundary()
            }
            _ => return None,
        };
        let shape = boundary.primary().shape();
        Some((shape[0], shape[1]))
    }

    /// Exact selected processor policy for composite execution.
    pub fn processor(&self) -> Option<&oi_kit_inference_runtime::SelectedProcessorExecution> {
        match self.kind.as_ref() {
            SelectedExecutionKind::Composite(selected) => Some(selected.processor()),
            SelectedExecutionKind::PartitionedRouted(selected) => selected.ingress(),
            SelectedExecutionKind::PartitionedComposite(selected) => {
                Some(selected.base().processor())
            }
            _ => None,
        }
    }

    pub(crate) fn replicated(selected: SelectedReplicatedTextRealization) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::Replicated(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn routed(selected: SelectedRoutedTextRealization) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::Routed(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn composite(selected: SelectedCompositeTextRealization) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::Composite(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn partitioned_dense(selected: SelectedDensePartitionedExecution) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::PartitionedDense(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn partitioned_routed(selected: SelectedRoutedPartitionedExecution) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::PartitionedRouted(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn partitioned_composite(selected: SelectedCompositePartitionedExecution) -> Self {
        Self {
            kind: Box::new(SelectedExecutionKind::PartitionedComposite(selected)),
            gated_delta_scan: None,
            input_score_attention_workspace: None,
            authored_projection: None,
            vl_rank: None,
            prediction_parameters: None,
        }
    }

    pub(crate) fn ordinary(selected: SelectedOrdinaryExecution) -> Self {
        struct IntoTotal;

        impl
            SelectedReplicatedTextExecutionDispatcher<
                SelectedReplicatedTextRealization,
                SelectedRoutedTextRealization,
                SelectedCompositeTextRealization,
            > for IntoTotal
        {
            type Output = SelectedExecution;
            type Error = std::convert::Infallible;

            fn replicated(
                self,
                selected: SelectedReplicatedTextRealization,
            ) -> Result<Self::Output, Self::Error> {
                Ok(SelectedExecution::replicated(selected))
            }

            fn routed(
                self,
                selected: SelectedRoutedTextRealization,
            ) -> Result<Self::Output, Self::Error> {
                Ok(SelectedExecution::routed(selected))
            }

            fn composite(
                self,
                selected: SelectedCompositeTextRealization,
            ) -> Result<Self::Output, Self::Error> {
                Ok(SelectedExecution::composite(selected))
            }
        }

        selected
            .dispatch(IntoTotal)
            .expect("ordinary execution conversion is infallible")
    }

    /// Invokes exactly one backend materializer with the owned selected branch.
    pub fn dispatch<D>(self, dispatcher: D) -> Result<D::Output, D::Error>
    where
        D: SelectedExecutionDispatcher,
    {
        match *self.kind {
            SelectedExecutionKind::Replicated(selected) => dispatcher.replicated(selected),
            SelectedExecutionKind::Routed(selected) => dispatcher.routed(selected),
            SelectedExecutionKind::Composite(selected) => dispatcher.composite(selected),
            SelectedExecutionKind::PartitionedDense(selected) => {
                dispatcher.partitioned_dense(selected)
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                dispatcher.partitioned_routed(selected)
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                dispatcher.partitioned_composite(selected)
            }
        }
    }

    /// Returns the shared text-session realization selected for every execution class.
    pub fn text_realization(&self) -> &SelectedReplicatedTextRealization {
        match self.kind.as_ref() {
            SelectedExecutionKind::Replicated(selected) => selected,
            SelectedExecutionKind::Routed(selected) => selected.text(),
            SelectedExecutionKind::Composite(selected) => selected.execution(),
            SelectedExecutionKind::PartitionedDense(selected) => selected.base(),
            SelectedExecutionKind::PartitionedRouted(selected) => selected.base().text(),
            SelectedExecutionKind::PartitionedComposite(selected) => selected.base().execution(),
        }
    }

    /// Projects ordinary cache bytes from the same selected state used by construction.
    pub(crate) fn rank_attention_cache_bytes_per_position(&self) -> Result<u64, String> {
        let state = self.text_realization().state();
        if let Some(rank) = &self.vl_rank {
            let partition = rank
                .state_partition()
                .ok_or("VL rank omitted its cache geometry")?;
            return state
                .for_partitioned_geometry(partition)
                .and_then(|state| state.attention_cache_bytes_per_position())
                .map_err(|error| error.to_string());
        }
        match self.partitioned_ownership() {
            Some((_, rank)) => match rank.state() {
                Some(partition) => state
                    .for_partitioned_geometry(partition)
                    .map_err(|error| error.to_string())?
                    .attention_cache_bytes_per_position()
                    .map_err(|error| error.to_string()),
                None => Ok(0),
            },
            None => state
                .attention_cache_bytes_per_position()
                .map_err(|error| error.to_string()),
        }
    }

    /// Complete unsharded executable parameter accounting from retained tasks.
    /// The artifact resource profile describes the model before rank replication;
    /// native session reports separately account for the selected local placement.
    pub fn parameter_resources(
        &self,
    ) -> Result<
        oi_kit_inference_runtime::SelectedParameterResources,
        oi_kit_inference_runtime::BoundedResidencySizingError,
    > {
        let (bank_targets, excluded) = self.bank_parameter_targets();
        let text = self.text_realization();
        let tasks = text
            .materialization_tasks()
            .iter()
            .chain(text.auxiliary_materialization_tasks())
            .cloned()
            .collect::<Vec<_>>();
        oi_kit_inference_runtime::selected_parameter_resources(&tasks, &bank_targets, &excluded)
    }

    fn bank_parameter_targets(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        let routed = self.routed_realization();
        let mut bank_targets = routed
            .into_iter()
            .flat_map(|selected| selected.banks().values())
            .flat_map(|bank| bank.addressable_members())
            .flat_map(|member| member.parameters())
            .map(|parameter| parameter.task().name().to_owned())
            .collect::<BTreeSet<_>>();
        let excluded = if routed.is_some_and(|selected| {
            matches!(
                selected.bank_residency(),
                ParameterBankResidency::IndependentCache(_)
            )
        }) {
            bank_targets.clone()
        } else {
            BTreeSet::new()
        };
        if let Some(prediction) = self.prediction_parameters() {
            bank_targets.extend(prediction.routed_parameters());
        }
        (bank_targets, excluded)
    }

    pub(crate) fn routed_realization(&self) -> Option<&SelectedRoutedTextRealization> {
        match self.kind.as_ref() {
            SelectedExecutionKind::Routed(selected) => Some(selected),
            SelectedExecutionKind::PartitionedRouted(selected) => Some(selected.base()),
            SelectedExecutionKind::Composite(SelectedCompositeTextRealization::Routed {
                execution,
                ..
            }) => Some(execution),
            SelectedExecutionKind::PartitionedComposite(selected) => match selected.base() {
                SelectedCompositeTextRealization::Routed { execution, .. } => Some(execution),
                SelectedCompositeTextRealization::Direct(_) => None,
            },
            _ => None,
        }
    }

    /// Source-recipe and compact-bank workspace of the retained rank selection.
    pub fn parameter_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        source: &C,
        mechanisms: &impl crate::PreparationMechanismProvider,
    ) -> Result<oi_kit_inference_core::ParameterMaterializationWorkspace, String> {
        // Component routes retain global parameters and project their rank here.
        // Prepared-source routes already retain rank cuts in their exact recipes.
        let local_layout = self
            .parallel_topology()
            .zip(self.text_realization().executable_component())
            .map(|(rank, definition)| {
                oi_kit_inference_runtime::derive_partitioned_local_layout(
                    definition.parameters(),
                    rank,
                )
            })
            .transpose()?;
        let layout = local_layout.as_ref();
        let (_, independent) = self.bank_parameter_targets();
        let tasks = match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => selected.materialization_tasks(),
            SelectedExecutionKind::PartitionedRouted(selected) => selected.materialization_tasks(),
            SelectedExecutionKind::PartitionedComposite(selected) => {
                selected.materialization_tasks()
            }
            _ => self.text_realization().materialization_tasks(),
        };
        let mut result = oi_kit_inference_core::ParameterMaterializationWorkspace {
            ordinary_recipe_peak_bytes: 0,
            expert_member_recipe_peak_bytes: 0,
            compact_bank_bytes: 0,
            ordinary_native_peak_bytes: 0,
            expert_member_native_peak_bytes: 0,
            conversion_workspace_bytes: 0,
            ordinary_materializations: match self.text_realization().residency() {
                oi_kit_inference_runtime::LayerWeightResidency::DenseDiskStream(options) => options
                    .background_queue_capacity()
                    .checked_add(1)
                    .ok_or("materialization concurrency overflow")?,
                _ => 1,
            },
        };
        let mut conversion_outputs = 0u64;
        let mut conversion_source_peak = 0u64;
        #[derive(PartialEq, Eq)]
        enum WorkspaceOwner {
            Primary(oi_kit_inference_runtime::ReplicatedTextParameterOwner),
            Auxiliary(oi_kit_inference_runtime::AuxiliaryModuleResidency),
        }
        let mut ordinary_groups = Vec::<(WorkspaceOwner, u64)>::new();
        let mut record_group =
            |task: &oi_kit_inference_runtime::ReplicatedTextMaterializationTask,
             bytes: u64|
             -> Result<(), String> {
                let owner = match task.auxiliary_residency() {
                    Some(owner) => WorkspaceOwner::Auxiliary(owner.clone()),
                    None => WorkspaceOwner::Primary(task.owner().clone()),
                };
                if let Some((_, total)) = ordinary_groups
                    .iter_mut()
                    .find(|(previous, _)| previous == &owner)
                {
                    *total = total
                        .checked_add(bytes)
                        .ok_or("native group workspace overflow")?;
                } else {
                    ordinary_groups.push((owner, bytes));
                }
                Ok(())
            };
        let target = |task: &oi_kit_inference_runtime::ReplicatedTextMaterializationTask,
                      task_layout: Option<&oi_kit_inference_runtime::LocalModelLayout>|
         -> Result<String, String> {
            std::iter::once(task.name())
                .chain(task.aliases().iter().map(String::as_str))
                .find(|name| task_layout.is_none_or(|layout| layout.contains(name)))
                .map(str::to_owned)
                .ok_or_else(|| format!("missing local target {}", task.name()))
        };
        if !self
            .text_realization()
            .auxiliary_materialization_tasks()
            .is_empty()
            && self.prediction_parameters().is_none()
        {
            return Err("auxiliary workspace has no retained prediction declaration".into());
        }
        let prediction_tasks = self
            .prediction_parameters()
            .into_iter()
            .flat_map(|prediction| {
                prediction
                    .tasks()
                    .iter()
                    .map(move |task| (task, layout.map(|_| prediction.layout().as_ref())))
            });
        for (task, task_layout) in tasks
            .iter()
            .map(|task| (task, layout))
            .chain(prediction_tasks)
            .filter(|(task, _)| !independent.contains(task.name()))
        {
            let recipe = oi_kit_inference_runtime::placed_source_recipe(
                &task.source_recipe().map_err(|error| error.to_string())?,
                &target(task, task_layout)?,
                source,
                task_layout,
                false,
            )?;
            let native_peak = mechanisms.recipe_materialization_workspace(&recipe, source)?;
            record_group(task, native_peak)?;
            if task.lowering().transforms_payload() {
                let output = recipe.infer(source).map_err(|error| error.to_string())?;
                conversion_outputs = conversion_outputs
                    .checked_add(
                        oi_kit_inference_runtime::selected_addressable_parameter_bytes(
                            task, &output,
                        )
                        .map_err(|error| error.to_string())?,
                    )
                    .ok_or("conversion output size overflow")?;
                conversion_source_peak = conversion_source_peak.max(native_peak);
            }
            result.ordinary_recipe_peak_bytes = result.ordinary_recipe_peak_bytes.max(
                recipe
                    .peak_materialization_bytes(source)
                    .map_err(|error| error.to_string())?,
            );
            for companion in task.output_companions() {
                if let Some(task) = companion.materialization_task() {
                    let recipe = oi_kit_inference_runtime::placed_source_recipe(
                        &task.source_recipe().map_err(|error| error.to_string())?,
                        &target(task, task_layout)?,
                        source,
                        task_layout,
                        false,
                    )?;
                    record_group(
                        task,
                        mechanisms.recipe_materialization_workspace(&recipe, source)?,
                    )?;
                    result.ordinary_recipe_peak_bytes = result.ordinary_recipe_peak_bytes.max(
                        recipe
                            .peak_materialization_bytes(source)
                            .map_err(|error| error.to_string())?,
                    );
                }
            }
        }
        result.ordinary_native_peak_bytes = ordinary_groups
            .iter()
            .map(|(_, bytes)| *bytes)
            .max()
            .unwrap_or(0);
        if let Some(routed) = self.routed_realization() {
            if let ParameterBankResidency::IndependentCache(options) = routed.bank_residency() {
                for bank in routed.banks().values() {
                    let local_banks = self.partition_groups().map(|groups| {
                        bank.invocations().select(
                            groups
                                .iter()
                                .filter(|group| group.group() == bank.owner_group())
                                .flat_map(|group| group.units()),
                        )
                    });
                    let mut units = std::collections::BTreeMap::<usize, u64>::new();
                    for member in bank.addressable_members() {
                        if local_banks
                            .as_ref()
                            .is_some_and(|local| !local.contains(&member.key().unit()))
                        {
                            continue;
                        }
                        let mut retained = 0u64;
                        let mut bytes = 0u64;
                        let mut native_retained = 0u64;
                        for parameter in member.parameters() {
                            let task = parameter.task();
                            let name = target(task, layout)?;
                            if let Some(tensor) = layout.and_then(|layout| layout.tensor(&name)) {
                                if tensor.additional_placements().iter().chain(std::iter::once(tensor.placement())).any(|p| matches!(p, oi_kit_inference_runtime::TensorPlacement::Range { axis: 0, start, end } if !( *start..*end).contains(&member.key().member()))) { continue; }
                            }
                            let recipe = oi_kit_inference_runtime::placed_source_recipe(
                                parameter.recipe(),
                                &name,
                                source,
                                layout,
                                true,
                            )?;
                            let peak = recipe
                                .peak_materialization_bytes(source)
                                .map_err(|e| e.to_string())?;
                            native_retained = native_retained
                                .checked_add(
                                    mechanisms.recipe_materialization_workspace(&recipe, source)?,
                                )
                                .ok_or("expert native workspace overflow")?;
                            result.expert_member_recipe_peak_bytes =
                                result.expert_member_recipe_peak_bytes.max(
                                    retained
                                        .checked_add(peak)
                                        .ok_or("expert recipe workspace overflow")?,
                                );
                            let output = recipe.infer(source).map_err(|e| e.to_string())?;
                            let selected_bytes =
                                oi_kit_inference_runtime::selected_addressable_parameter_bytes(
                                    task, &output,
                                )
                                .map_err(|error| error.to_string())?;
                            if task.lowering().transforms_payload() {
                                native_retained = native_retained
                                    .checked_add(selected_bytes)
                                    .ok_or("expert conversion workspace overflow")?;
                            }
                            retained = retained
                                .checked_add(output.byte_len())
                                .ok_or("expert recipe output overflow")?;
                            bytes = bytes
                                .checked_add(selected_bytes)
                                .ok_or("expert selected bytes overflow")?;
                        }
                        result.expert_member_native_peak_bytes =
                            result.expert_member_native_peak_bytes.max(native_retained);
                        let unit = units.entry(member.key().unit()).or_default();
                        *unit = unit.checked_add(bytes).ok_or("bank unit size overflow")?;
                    }
                    let compact = units
                        .values()
                        .copied()
                        .max()
                        .unwrap_or(0)
                        .min(options.compact_bank_scratch_bytes());
                    result.compact_bank_bytes = result
                        .compact_bank_bytes
                        .checked_add(compact)
                        .ok_or("compact bank workspace overflow")?;
                }
            }
        }
        if conversion_outputs > 0 {
            result.conversion_workspace_bytes = conversion_outputs
                .checked_add(conversion_source_peak)
                .ok_or("conversion workspace overflow")?;
        }
        Ok(result)
    }

    /// Exact cold TP/PP/EP output sizes from the family's complete physical topology.
    /// Prediction parameters use tensor placement and remain replicated over the
    /// target's pipeline and expert axes, independently of target storage ownership.
    pub fn partition_parameter_resources(
        &self,
    ) -> Result<
        Option<(
            oi_kit_inference_runtime::SelectedParameterResources,
            oi_kit_inference_runtime::LocalModelLayout,
        )>,
        String,
    > {
        let Some(rank) = self.parallel_topology() else {
            return Ok(None);
        };
        let definition = crate::replicated_text::executable_component(self.text_realization())?;
        let parameters = definition.parameters();
        let layout = oi_kit_inference_runtime::derive_partitioned_local_layout(parameters, rank)?;
        let (routed, independent) = self.bank_parameter_targets();
        fn size<R, Q>(
            selected: &SelectedPartitionedAdmission<R, Q>,
            parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
            layout: &oi_kit_inference_runtime::LocalModelLayout,
            routed: &BTreeSet<String>,
            independent: &BTreeSet<String>,
        ) -> Result<oi_kit_inference_runtime::SelectedParameterResources, String> {
            let requirements = selected.requirements();
            let owned = parameters
                .stored_groups(requirements.ownership(), |group, unit| {
                    requirements
                        .groups()
                        .iter()
                        .any(|owned| owned.group() == group && owned.units().contains(&unit))
                })
                .flat_map(|group| group.members())
                .map(|member| member.target().to_owned())
                .collect();
            oi_kit_inference_runtime::selected_parameter_resources_for_layout(
                selected.materialization_tasks(),
                layout,
                &owned,
                routed,
                independent,
            )
            .map_err(|e| e.to_string())
        }
        let mut resources = match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                size(selected, parameters, &layout, &routed, &independent)?
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                size(selected, parameters, &layout, &routed, &independent)?
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                size(selected, parameters, &layout, &routed, &independent)?
            }
            _ => unreachable!("partition topology requires a partitioned selection"),
        };
        let auxiliary = self.text_realization().auxiliary_materialization_tasks();
        if !auxiliary.is_empty() {
            let prediction = self
                .prediction_parameters()
                .ok_or("auxiliary tasks have no retained executable prediction declaration")?;
            let owned = prediction
                .definition()
                .parameters()
                .groups()
                .iter()
                .flat_map(|group| group.members())
                .map(|member| member.target().to_owned())
                .collect();
            let auxiliary = oi_kit_inference_runtime::selected_parameter_resources_for_layout(
                prediction.tasks(),
                prediction.layout(),
                &owned,
                &routed,
                &BTreeSet::new(),
            )
            .map_err(|error| error.to_string())?;
            resources.parameter_bytes = resources
                .parameter_bytes
                .checked_add(auxiliary.parameter_bytes)
                .ok_or("rank parameter size overflow")?;
            resources.expert_bytes = resources
                .expert_bytes
                .checked_add(auxiliary.expert_bytes)
                .ok_or("rank expert size overflow")?;
            resources.pinned_bytes = resources
                .pinned_bytes
                .checked_add(auxiliary.pinned_bytes)
                .ok_or("rank pinned size overflow")?;
            resources.largest_unit_bytes = resources
                .largest_unit_bytes
                .max(auxiliary.largest_unit_bytes);
            resources.largest_adjacent_units_bytes = resources
                .largest_adjacent_units_bytes
                .max(auxiliary.largest_adjacent_units_bytes);
        }
        Ok(Some((resources, layout)))
    }

    /// Returns parameter targets moved into independently resident routed banks.
    ///
    /// Partitioned materialization owns exact rank-local tasks, so it does not
    /// use the ordinary whole-model exclusion projection.
    pub fn bounded_residency_exclusions(&self) -> BTreeSet<String> {
        let SelectedExecutionKind::Routed(selected) = self.kind.as_ref() else {
            return BTreeSet::new();
        };
        if !matches!(
            selected.bank_residency(),
            ParameterBankResidency::IndependentCache(_)
        ) {
            return BTreeSet::new();
        }
        selected
            .banks()
            .values()
            .flat_map(|bank| bank.addressable_members())
            .flat_map(|member| member.parameters())
            .map(|parameter| parameter.task().name().to_owned())
            .collect()
    }

    /// Returns the selected text realization and ordinary materialization exclusions.
    pub fn selected_bounded_residency(
        &self,
    ) -> (SelectedReplicatedTextRealization, BTreeSet<String>) {
        (
            self.text_realization().clone(),
            self.bounded_residency_exclusions(),
        )
    }

    /// Returns the admitted communication manifest for partitioned execution.
    pub fn communication_manifest(&self) -> Option<&CommunicationManifest> {
        if let Some(rank) = &self.vl_rank {
            return Some(rank.communication_manifest());
        }
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                Some(selected.requirements().communication())
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                Some(selected.requirements().communication())
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                Some(selected.requirements().communication())
            }
            SelectedExecutionKind::Replicated(_)
            | SelectedExecutionKind::Routed(_)
            | SelectedExecutionKind::Composite(_) => None,
        }
    }

    /// Returns the admitted pipeline activation dtype for partitioned execution.
    pub fn partitioned_activation_dtype(&self) -> Option<PipelineActivationDtype> {
        if self.vl_rank.is_some() {
            return Some(PipelineActivationDtype::Float32);
        }
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                Some(selected.requirements().activation_dtype())
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                Some(selected.requirements().activation_dtype())
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                Some(selected.requirements().activation_dtype())
            }
            SelectedExecutionKind::Replicated(_)
            | SelectedExecutionKind::Routed(_)
            | SelectedExecutionKind::Composite(_) => None,
        }
    }

    /// Opaque tensor communicator declared by the retained rank's manifest.
    pub fn partitioned_tensor_group(&self) -> Option<CollectiveGroupId> {
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                selected.requirements().tensor_group()
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                selected.requirements().tensor_group()
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                selected.requirements().tensor_group()
            }
            _ => None,
        }
    }

    /// Returns the selected session-wide publication group for partitioned execution.
    pub fn partitioned_session_group(&self) -> Option<CollectiveGroupId> {
        if let Some(rank) = &self.vl_rank {
            return rank.session_group();
        }
        match self.kind.as_ref() {
            SelectedExecutionKind::PartitionedDense(selected) => {
                selected.requirements().session_group()
            }
            SelectedExecutionKind::PartitionedRouted(selected) => {
                selected.requirements().session_group()
            }
            SelectedExecutionKind::PartitionedComposite(selected) => {
                selected.requirements().session_group()
            }
            SelectedExecutionKind::Replicated(_)
            | SelectedExecutionKind::Routed(_)
            | SelectedExecutionKind::Composite(_) => None,
        }
    }

    /// Reports whether the selected execution consumes a composite media projector.
    pub fn allows_media_projector(&self) -> bool {
        matches!(
            self.kind.as_ref(),
            SelectedExecutionKind::Composite(_) | SelectedExecutionKind::PartitionedComposite(_)
        ) || self.processor().is_some_and(|processor| {
            processor
                .modalities()
                .contains(&oi_kit_inference_core::InputModality::Image)
        })
    }
}

/// Complete neutral preparation selection retained until backend materialization.
///
/// This value deliberately contains no device, stream, rank binding, native
/// completion object, or backend-private token.
#[derive(Debug, Clone)]
pub struct SelectedPreparation {
    pub(crate) prepared_checkpoint_cache:
        Option<oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
    qwen4_construction: Option<Arc<SelectedQwen4Construction>>,
    retained_architecture: Option<crate::processor_plan::ArtifactArchitecturePlan>,
    admission_token: ArtifactAdmissionToken,
    execution: SelectedExecution,
    admission: PreparationAdmission,
    prediction_extension: Option<PredictionExtensionPlan>,
    prediction_realization: Option<SelectedSpeculativeRealization>,
}

impl SelectedPreparation {
    pub(crate) fn with_retained_architecture(
        mut self,
        architecture: crate::processor_plan::ArtifactArchitecturePlan,
    ) -> Self {
        // Source preparation needs the complete admitted artifact, including
        // its predictor. Retain declarations without the cache that owns this selection.
        self.retained_architecture = Some(architecture.without_validation());
        self
    }
    pub(crate) fn retained_architecture(
        &self,
    ) -> Option<&crate::processor_plan::ArtifactArchitecturePlan> {
        self.retained_architecture.as_ref()
    }

    pub(crate) fn qwen4_construction(&self) -> Option<&SelectedQwen4Construction> {
        self.qwen4_construction.as_deref()
    }

    pub(crate) fn new_qwen4(
        admission_token: ArtifactAdmissionToken,
        target: SelectedQwen4Construction,
        admission: PreparationAdmission,
        input_score_attention_workspace: Option<
            oi_kit_inference_runtime::memory_estimation::InputScoreAttentionMechanism,
        >,
    ) -> Self {
        let mut execution = match &target {
            SelectedQwen4Construction::Partitioned { selected, .. } => {
                SelectedExecution::partitioned_routed(selected.selected().clone())
            }
            SelectedQwen4Construction::ConditionalPartitioned { selected, .. } => {
                SelectedExecution::partitioned_composite(selected.selected().clone())
            }
            SelectedQwen4Construction::Conditional { selected, .. } => {
                SelectedExecution::composite(SelectedCompositeTextRealization::Routed {
                    execution: selected.realization().clone(),
                    processor: selected.processor().realization().clone(),
                })
            }
            _ => SelectedExecution::routed(target.selected().clone()),
        };
        execution.gated_delta_scan = admission.mechanisms().gated_delta_scan;
        execution.input_score_attention_workspace = input_score_attention_workspace;
        let target = Arc::new(target);
        if execution.parallel_topology().is_some() {
            execution.authored_projection = Some(target.clone());
        }
        Self {
            prepared_checkpoint_cache: None,
            qwen4_construction: Some(target),
            retained_architecture: None,
            admission_token,
            execution,
            admission,
            prediction_extension: None,
            prediction_realization: None,
        }
    }

    pub(crate) fn with_retained_prediction(
        mut self,
        realization: SelectedSpeculativeRealization,
    ) -> Self {
        self.prediction_realization = Some(realization);
        self
    }

    /// Reports cold support for ordinary, unobserved plain-text prefix passes.
    /// Prepared media, capture/intervention and external speculation can require
    /// a full pass even when this selected execution supports chunking.
    pub fn prefill_chunking_support(&self) -> Result<(), &'static str> {
        if self.execution.parallel_topology().is_some() {
            return Err("distributed execution retains a complete prefill pass");
        }
        if self.prediction_realization.is_some() {
            return Err("selected prediction extension owns its internal prefill schedule");
        }
        match self.execution.kind.as_ref() {
            SelectedExecutionKind::Replicated(_)
            | SelectedExecutionKind::Routed(_)
            | SelectedExecutionKind::Composite(_) => {
                self.text_realization().prefill_chunking_support()
            }
            _ => Err("selected execution class retains a complete prefill pass"),
        }
    }

    pub(crate) const fn new(
        admission_token: ArtifactAdmissionToken,
        mut execution: SelectedExecution,
        admission: PreparationAdmission,
        prediction_extension: Option<PredictionExtensionPlan>,
        prediction_realization: Option<SelectedSpeculativeRealization>,
    ) -> Self {
        execution.gated_delta_scan = admission.mechanisms().gated_delta_scan;
        Self {
            prepared_checkpoint_cache: None,
            qwen4_construction: None,
            retained_architecture: None,
            admission_token,
            execution,
            admission,
            prediction_extension,
            prediction_realization,
        }
    }

    /// Opaque inspection origin retained by total cold selection.
    pub fn admission_token(&self) -> ArtifactAdmissionToken {
        self.admission_token.clone()
    }

    /// Returns the total execution selected before native work.
    pub const fn execution(&self) -> &SelectedExecution {
        &self.execution
    }

    /// Returns the retained portable admission proof.
    pub const fn admission(&self) -> PreparationAdmission {
        self.admission
    }

    /// Returns session capabilities admitted for the exact selected preparation.
    pub const fn session_capabilities(&self) -> SessionCapabilities {
        self.admission.session_capabilities()
    }

    /// Returns the selected embedded prediction-extension architecture, when present.
    pub const fn prediction_extension(&self) -> Option<&PredictionExtensionPlan> {
        self.prediction_extension.as_ref()
    }

    /// Returns the selected speculative realization for the embedded extension, when present.
    pub const fn prediction_realization(&self) -> Option<&SelectedSpeculativeRealization> {
        self.prediction_realization.as_ref()
    }

    /// Returns the shared text-session realization selected for every execution class.
    pub fn text_realization(&self) -> &SelectedReplicatedTextRealization {
        self.execution.text_realization()
    }

    /// Returns the selected text realization and ordinary materialization exclusions.
    pub fn selected_bounded_residency(
        &self,
    ) -> (SelectedReplicatedTextRealization, BTreeSet<String>) {
        self.execution.selected_bounded_residency()
    }

    /// Returns the admitted communication manifest for partitioned execution.
    pub fn communication_manifest(&self) -> Option<&CommunicationManifest> {
        self.execution.communication_manifest()
    }

    /// Returns the admitted pipeline activation dtype for partitioned execution.
    pub fn partitioned_activation_dtype(&self) -> Option<PipelineActivationDtype> {
        self.execution.partitioned_activation_dtype()
    }

    /// Returns the selected session-wide publication group for partitioned execution.
    pub fn partitioned_session_group(&self) -> Option<CollectiveGroupId> {
        self.execution.partitioned_session_group()
    }

    /// Reports whether the selected execution consumes a composite media projector.
    pub fn allows_media_projector(&self) -> bool {
        self.execution.allows_media_projector()
    }

    /// Consumes the selection into neutral materialization inputs.
    pub(crate) fn into_parts(
        self,
    ) -> (
        SelectedExecution,
        PreparationAdmission,
        Option<PredictionExtensionPlan>,
        Option<SelectedSpeculativeRealization>,
    ) {
        (
            self.execution,
            self.admission,
            self.prediction_extension,
            self.prediction_realization,
        )
    }
}
