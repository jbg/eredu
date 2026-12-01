//! Rank-local decoder construction and equations for the shared pipeline driver.

use std::{collections::BTreeSet, ops::Range, sync::Arc};

use oi_kit_inference_runtime::{
    expert_residency::ExpertBankInvocations, ActivationObserver, ArchitecturePartition,
    ComponentPartitionContext, LayeredPartitionInput, LayeredPartitionOutput,
    ParallelComponentKernel, ParallelRoutedComponentKernel, PartitionBoundaryRoute,
    PartitionComponentKernel, PartitionOwnership, PipelineComponentKernel,
    TensorParallelParameterProvider,
};

use super::{
    ComponentAdapter, ComponentDefinition, ComponentEquations, Error, ExecutionUnitAddress,
    ExpertPass, GroupedNeuralBackend, LayerRuntimeState, LayeredForwardState, LayeredInput,
    PreparedComponent, PreparedDecoder, PreparedExpertBank, RoutedComponentKernel, Tensor,
    TextComponent, TextKernel,
};
use crate::inkling2_loop::{Inkling2PipelineBoundary, Inkling2PipelineBoundarySchema};
use oi_kit_inference_nn::{
    DistributedNeuralBackend, GroupedGatedProductOperator, TensorParallelGroupedNeuralBackend,
};

pub(super) struct Stage {
    rank: usize,
    upstream: Option<usize>,
    downstream: Option<usize>,
}

/// Selected ordinary bindings, local state, and independent expert bank for one pipeline rank.
pub struct PreparedInkling2PipelineStage<T: Tensor> {
    /// Component adapter with exact retained parameters and visit geometry.
    pub component: TextComponent<T>,
    /// Ordinary weights owned by this rank, including shared parameters it consumes.
    pub weights: PreparedComponent<Arc<ComponentDefinition>>,
    /// Physical expert owners used by this rank's logical visits.
    pub experts: PreparedExpertBank,
    /// Selection consumed by the common layerwise partition runtime.
    pub partition: ArchitecturePartition<(), Inkling2PipelineBoundarySchema>,
}

pub(crate) fn prepare_selected_partition<B: GroupedNeuralBackend>(
    inspection: &oi_kit_inference_core::ArtifactInspection<
        crate::processor_plan::ArtifactArchitecturePlan,
    >,
    selected: &crate::partitioned_execution::SelectedPartitionedAdmission<
        crate::SelectedRoutedTextRealization,
        crate::RoutedTextRequirements,
    >,
    local_experts: usize,
    source: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<
    (
        TextComponent<B::Tensor>,
        ArchitecturePartition<(), Inkling2PipelineBoundarySchema>,
        oi_kit_inference_runtime::ArchitectureParameterDescription,
    ),
    String,
> {
    let (text, layout) = inspection
        .architecture_plan()
        .inkling2_decoder_geometry()
        .ok_or("missing admitted Inkling 2 decoder geometry")?;
    let requirements = selected.requirements();
    let rank = requirements.topology();
    let [owned] = requirements.groups() else {
        return Err("Inkling 2 pipeline rank must own one decoder group".into());
    };
    let visits = owned.units();
    let definition = crate::replicated_text::executable_component(selected.base().text())?;
    let cut = match (
        requirements.ownership().owns_input(),
        requirements.ownership().owns_output(),
    ) {
        // The shared partition contract also carries a schema for TP-only runs.
        // No pipeline route consumes it in this case.
        (true, true) => 1,
        (_, true) => visits.start,
        (_, false) => visits.end,
    };
    let boundary = text
        .pipeline_boundary_schema(cut)
        .map_err(|error| error.to_string())?;
    let state = text
        .tensor_state_layout(rank.tensor_parallel_size())
        .map_err(|error| error.to_string())?;
    let definition = definition
        .select_state_layout(&state)
        .map_err(|error| error.to_string())?;
    let local =
        oi_kit_inference_runtime::derive_partitioned_local_layout(definition.parameters(), rank)?;
    let partition = requirements
        .construct_partition(
            definition.parameters(),
            definition.state_layout(),
            definition.state_partition_plan(),
            (),
            boundary,
        )
        .map_err(|error| error.to_string())?;
    let weights = super::super::component::prepare_decoder_component(definition.clone(), source)
        .and_then(|component| component.select(&local).map_err(Error::from))
        .and_then(|component| component.select_partition(&partition).map_err(Error::from))
        .map_err(|error| error.to_string())?;
    let independent = matches!(
        selected.base().bank_residency(),
        oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(_)
    );
    let global_rank = rank.global_rank();
    let stage = Stage {
        rank: global_rank,
        upstream: requirements.boundary_routes().iter().find_map(|route| {
            let route = route.route();
            (route.destination_rank == global_rank).then_some(route.source_rank)
        }),
        downstream: requirements.boundary_routes().iter().find_map(|route| {
            let route = route.route();
            (route.source_rank == global_rank).then_some(route.destination_rank)
        }),
    };
    let image = if selected.ingress().is_some() {
        Some(
            super::image::image_config(inspection)?
                .ok_or("missing admitted Inkling 2 vision tower")?,
        )
    } else {
        None
    };
    let identity = image.as_ref().map_or_else(
        || super::super::prompt_cache_fingerprint(text),
        |image| image.prompt_cache_fingerprint(text),
    );
    let kernel =
        TextKernel::from_component::<B>(text, layout, &weights, independent, identity, context)
            .and_then(|mut kernel| {
                kernel.image = image;
                kernel.tensor_rank = rank.tensor_parallel_rank();
                kernel.tensor_size = rank.tensor_parallel_size();
                kernel.local_experts = local_experts;
                kernel.with_pipeline_stage(&partition, stage)
            })
            .map_err(|error| error.to_string())?;
    let parameters = definition.parameters().clone();
    let component =
        ComponentAdapter::with_partition_resources::<B, _, _>(definition, kernel, &partition)
            .map_err(|error| error.to_string())?;
    Ok((component, partition, parameters))
}

impl PreparedDecoder {
    /// Prepares one pure pipeline rank from contiguous, execution-ordered visit ranges.
    pub fn prepare_pipeline_text<B: GroupedNeuralBackend>(
        &self,
        rank: usize,
        stages: &[(usize, Range<usize>)],
        fingerprint: String,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PreparedInkling2PipelineStage<B::Tensor>, Error> {
        let schedule = self.text.schedule().map_err(Error::backend_source)?;
        let mut end = 0;
        let mut ranks = BTreeSet::new();
        for (rank, visits) in stages {
            if !ranks.insert(*rank) || visits.start != end || visits.is_empty() {
                return Err(Error::backend("invalid Inkling 2 pipeline stage ownership"));
            }
            end = visits.end;
        }
        if stages.len() < 2 || end != schedule.logical_count() {
            return Err(Error::backend(
                "Inkling 2 pipeline stages must cover the decoder",
            ));
        }
        let index = stages
            .iter()
            .position(|(owner, _)| *owner == rank)
            .ok_or_else(|| Error::backend("Inkling 2 pipeline rank owns no visits"))?;
        let visits = stages[index].1.clone();
        let upstream = index.checked_sub(1).map(|previous| stages[previous].0);
        let downstream = stages.get(index + 1).map(|(next, _)| *next);
        let input = upstream.is_none();
        let output = downstream.is_none();
        let roles = input
            .then_some("embedding")
            .into_iter()
            .chain(output.then_some("output"));
        let ownership =
            PartitionOwnership::new(input, output, roles).map_err(Error::backend_source)?;

        let prepared = self.prepare_non_expert_component()?;
        let definition = prepared.declaration().clone();
        let group = definition
            .parameters()
            .unit_layout()
            .group_id(0)
            .expect("declared Inkling 2 text group");
        let expert_invocations = ExpertBankInvocations::new(
            group,
            Some(definition.parameters().invocations()),
            schedule.visits().filter_map(|visit| {
                (visit.logical_block == visit.parameter_owner)
                    .then_some((visit.parameter_owner, visit.parameter_owner))
            }),
        )
        .map_err(Error::backend_source)?;
        let expert_owners = expert_invocations.select(visits.clone());
        let cut = if output { visits.start } else { visits.end };
        let boundary = self.text.pipeline_boundary_schema(cut)?;
        let partition = ArchitecturePartition::from_description(
            definition.parameters(),
            [(group.as_str(), visits)],
            ownership,
            definition.state_layout(),
            definition.state_partition_plan(),
            (),
            boundary,
        )
        .map_err(Error::backend_source)?;
        let weights = prepared
            .select_partition(&partition)
            .map_err(Error::backend_source)?;
        let experts = self.prepare_expert_bank_with(|owner| expert_owners.contains(&owner))?;
        let kernel = TextKernel::from_component::<B>(
            &self.text,
            self.layout,
            &weights,
            true,
            fingerprint,
            context,
        )?
        .with_pipeline_stage(
            &partition,
            Stage {
                rank,
                upstream,
                downstream,
            },
        )?;
        let component =
            ComponentAdapter::with_partition_resources::<B, _, _>(definition, kernel, &partition)?;
        Ok(PreparedInkling2PipelineStage {
            component,
            weights,
            experts,
            partition,
        })
    }
}

impl<T: Tensor> TextKernel<T> {
    fn validate_cohort<B: DistributedNeuralBackend>(
        &self,
        parallel: Option<&B::ParallelContext>,
    ) -> Result<(), Error> {
        let selected = parallel.map_or((0, 1), |group| {
            (B::parallel_rank(group), B::parallel_size(group))
        });
        if selected != (self.tensor_rank, self.tensor_size) {
            return Err(Error::backend(
                "Inkling 2 tensor group differs from its selected rank",
            ));
        }
        Ok(())
    }

    fn with_pipeline_stage(
        mut self,
        partition: &ArchitecturePartition<(), Inkling2PipelineBoundarySchema>,
        stage: Stage,
    ) -> Result<Self, Error> {
        let state = partition
            .state()
            .ok_or_else(|| Error::backend("Inkling 2 pipeline requires visit state"))?;
        self.set_partition_state(state)?;
        self.pipeline = Some(stage);
        Ok(self)
    }

    fn stage(&self) -> Result<&Stage, Error> {
        self.pipeline
            .as_ref()
            .ok_or_else(|| Error::backend("Inkling 2 has no selected pipeline stage"))
    }

    fn validate_partition_entry<B: DistributedNeuralBackend<Tensor = T>>(
        &self,
        selected: &ComponentPartitionContext<'_, B>,
    ) -> Result<(), Error> {
        self.validate_cohort::<B>(selected.parallel)?;
        if selected.expected != Some(self.partition_state.layout())
            || selected.first_state_ordinal != 0
        {
            return Err(Error::backend(
                "Inkling 2 pipeline entry differs from the selected visit state",
            ));
        }
        Ok(())
    }

    fn cut(&self, next: usize) -> Result<Inkling2PipelineBoundarySchema, Error> {
        self.text.pipeline_boundary_schema(next)
    }
}

impl<B, S> ParallelComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: TensorParallelGroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        self.validate_cohort::<B>(Some(parallel))?;
        <Self as ComponentEquations<B, S>>::begin(self, input, state, context)
    }

    fn execute_parallel(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.execute_parallel_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn execute_parallel_observed<O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.validate_cohort::<B>(Some(parallel))?;
        if self.tensor_size == 1 {
            return <Self as ComponentEquations<B, S>>::execute_observed(
                self, address, unit, hidden, state, forward, context, observer,
            );
        }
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
            |visit, input| {
                observer.observe(
                    &super::super::assistant::decoder_input_capture(visit),
                    input,
                )
            },
            |value, width| B::gather_parallel_features(value, width, parallel, context),
            |_, bank, rows, routes| {
                if self.text.expert_tensor_partitions(self.tensor_size) == 1 {
                    return bank.forward_grouped(rows, routes, context);
                }
                let output = B::gated_product_groups_uncombined_tensor_parallel(
                    bank,
                    rows,
                    routes,
                    self.tensor_size,
                    context,
                    None,
                )?;
                let output = oi_kit_inference_runtime::reduce_tensor_parallel_expert_output::<B>(
                    output, parallel, context,
                )?;
                bank.combine_outputs(&output, routes, context)
            },
        )
    }

    fn finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.finish_parallel_observed(
            hidden,
            state,
            forward,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn finish_parallel_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.validate_cohort::<B>(Some(parallel))?;
        <Self as ComponentEquations<B, S>>::finish_observed(
            self, hidden, state, forward, context, observer,
        )
    }
}

impl<B, S> ParallelRoutedComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: TensorParallelGroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn parallel_routed_unit_observations(&self) -> bool {
        true
    }

    fn execute_parallel_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        P: TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.execute_parallel_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            pass,
            provider,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn execute_parallel_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        P: TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.validate_cohort::<B>(Some(parallel))?;
        if self.tensor_size == 1 {
            return <Self as RoutedComponentKernel<B, S>>::execute_routed_observed(
                self, address, unit, hidden, state, forward, pass, provider, context, observer,
            );
        }
        self.run_grouped_block::<B, S>(
            address,
            unit,
            state,
            forward,
            pass == ExpertPass::Decode,
            context,
            |visit, input| {
                observer.observe(
                    &super::super::assistant::decoder_input_capture(visit),
                    input,
                )
            },
            |value, width| B::gather_parallel_features(value, width, parallel, context),
            |step, bank, rows, routes| {
                let request = oi_kit_inference_runtime::RoutedExpertRequest {
                    bank: oi_kit_inference_runtime::RoutedBankId::new(0),
                    layer: step.parameter_owner,
                    input: rows,
                    routes,
                    pass,
                    unit_observer: None,
                };
                if self.text.expert_tensor_partitions(self.tensor_size) == 1 {
                    let output = provider.forward_grouped_uncombined(bank, request, context)?;
                    return bank.combine_outputs(&output, routes, context);
                }
                let output = provider.forward_grouped_uncombined_tensor_parallel(
                    bank,
                    request,
                    self.tensor_size,
                    context,
                )?;
                let output = oi_kit_inference_runtime::reduce_routed_expert_tensor_parallel::<B>(
                    output, parallel, context,
                )?;
                bank.combine_outputs(&output, routes, context)
            },
        )
    }
}

impl<B, S> PartitionComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: TensorParallelGroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    type Boundary = Inkling2PipelineBoundarySchema;

    fn partition_publication_dtype(
        &self,
        _: oi_kit_inference_core::communication::PipelineActivationDtype,
    ) -> oi_kit_inference_core::communication::PipelineActivationDtype {
        oi_kit_inference_core::communication::PipelineActivationDtype::Float32
    }

    fn boundary_schema(&self) -> Result<Self::Boundary, Error> {
        let stage = self.stage()?;
        let visits = self.partition_state.global_layers();
        self.cut(match (stage.upstream, stage.downstream) {
            (_, Some(_)) => visits.end,
            (Some(_), None) => visits.start,
            (None, None) => 1,
        })
    }

    fn begin_partition(
        &mut self,
        input: LayeredPartitionInput<'_, B::Tensor, Inkling2PipelineBoundary<B::Tensor>>,
        mask: Option<&B::Tensor>,
        state: &mut S,
        selected: ComponentPartitionContext<'_, B>,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        self.validate_partition_entry::<B>(&selected)?;
        let stage = self.stage()?;
        if mask.is_some() {
            return Err(Error::backend(
                "Inkling 2 text binding accepts an implicit causal mask",
            ));
        }
        match input {
            LayeredPartitionInput::Tokens(tokens) if stage.upstream.is_none() => {
                <Self as ComponentEquations<B, S>>::begin(
                    self,
                    LayeredInput { tokens, mask }.into(),
                    state,
                    selected.native,
                )
            }
            LayeredPartitionInput::Hidden { hidden, auxiliary } if stage.upstream.is_some() => {
                let cut = self.cut(self.partition_state.global_layer_offset())?;
                let forward = cut.resume(&self.text, hidden.clone(), auxiliary)?;
                Ok(LayeredForwardState {
                    hidden,
                    context: forward,
                })
            }
            _ => Err(Error::backend(
                "Inkling 2 pipeline ingress differs from rank ownership",
            )),
        }
    }

    fn partition_observation_hooks(
        &self,
        _: bool,
    ) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(false, true, true)
    }

    fn finish_partition(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredPartitionOutput<B::Tensor, Inkling2PipelineBoundary<B::Tensor>>, Error> {
        self.finish_partition_observed(
            hidden,
            state,
            forward,
            owns_output,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }

    fn finish_partition_observed<O>(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredPartitionOutput<B::Tensor, Inkling2PipelineBoundary<B::Tensor>>, Error>
    where
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.validate_cohort::<B>(parallel)?;
        if owns_output != self.stage()?.downstream.is_none() {
            return Err(Error::backend(
                "Inkling 2 pipeline output differs from rank ownership",
            ));
        }
        if owns_output {
            let output = <Self as ComponentEquations<B, S>>::finish_observed(
                self, hidden, state, forward, context, observer,
            )?;
            Ok(LayeredPartitionOutput::Final {
                output,
                retained: None,
            })
        } else {
            let cut = self.cut(self.partition_state.global_layers().end)?;
            let (hidden, auxiliary) = forward.clone().into_pipeline_boundary(&cut)?;
            Ok(LayeredPartitionOutput::Boundary { hidden, auxiliary })
        }
    }
}

impl<B, S> PipelineComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: TensorParallelGroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn input_dimensions(&self, input: &Self::Input<'_>) -> Result<(i32, i32), Error> {
        match input {
            super::image::ModelInput::Native(input) => match *input.tokens.shape() {
                [batch, tokens] if batch > 0 && tokens > 0 => Ok((batch, tokens)),
                _ => Err(Error::backend(
                    "Inkling 2 token IDs require positive batch and sequence axes",
                )),
            },
            super::image::ModelInput::Prepared(input) => {
                let [batch, sequence] = input.admitted().decoder_shape();
                Ok((
                    i32::try_from(batch).map_err(Error::backend_source)?,
                    i32::try_from(sequence).map_err(Error::backend_source)?,
                ))
            }
        }
    }

    fn begin_pipeline<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        incoming: Option<(B::Tensor, Inkling2PipelineBoundary<B::Tensor>)>,
        state: &mut S,
        selected: ComponentPartitionContext<'_, B>,
        _: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        if let Some((hidden, auxiliary)) = incoming {
            let (batch, tokens) =
                <Self as PipelineComponentKernel<B, S>>::input_dimensions(self, &input)?;
            if hidden.shape().get(..2) != Some(&[batch, tokens]) {
                return Err(Error::backend(
                    "Inkling 2 pipeline boundary differs from request dimensions",
                ));
            }
            let mask = match input {
                super::image::ModelInput::Native(input) => input.mask,
                super::image::ModelInput::Prepared(_) => None,
            };
            return <Self as PartitionComponentKernel<B, S>>::begin_partition(
                self,
                LayeredPartitionInput::Hidden { hidden, auxiliary },
                mask,
                state,
                selected,
            );
        }

        self.validate_partition_entry::<B>(&selected)?;
        if self.stage()?.upstream.is_some() {
            return Err(Error::backend(
                "Inkling 2 pipeline input has no incoming boundary",
            ));
        }
        <Self as ComponentEquations<B, S>>::begin(self, input, state, selected.native)
    }

    fn route_schema(&self, route: &PartitionBoundaryRoute) -> Result<Self::Boundary, Error> {
        let stage = self.stage()?;
        let visits = self.partition_state.global_layers();
        if route.source_group == 0 && route.destination_group == 0 {
            if route.source_rank == stage.rank && Some(route.destination_rank) == stage.downstream {
                return self.cut(visits.end);
            }
            if route.destination_rank == stage.rank && Some(route.source_rank) == stage.upstream {
                return self.cut(visits.start);
            }
        }
        Err(Error::backend(
            "Inkling 2 pipeline route differs from stage ownership",
        ))
    }

    fn output_width(&self) -> i32 {
        self.text.unpadded_vocab_size as i32
    }

    fn routed_tensor_reductions(
        &self,
        address: ExecutionUnitAddress,
        routed: bool,
    ) -> Result<oi_kit_inference_runtime::RoutedTensorReductions, Error> {
        use oi_kit_inference_nn::TensorElementType;
        use oi_kit_inference_runtime::{
            RoutedTensorDimension as Axis, RoutedTensorReduction as Collective,
        };

        let visit = self
            .text
            .schedule()
            .map_err(Error::backend_source)?
            .visit(address.index())
            .ok_or_else(|| Error::backend("Inkling 2 collective has no decoder visit"))?;
        let width = self
            .text
            .attention_feature_width(visit.physical_block, self.tensor_size)?;
        let dtype = match self.text.arithmetic() {
            super::super::DecoderArithmetic::Bfloat16 => TensorElementType::Bf16,
            super::super::DecoderArithmetic::OrderedFloat32 => TensorElementType::F32,
        };
        let mut after = Vec::new();
        if routed && self.text.expert_tensor_partitions(self.tensor_size) > 1 {
            let dim = |size| i32::try_from(size).map_err(Error::backend_source);
            after.push(Collective::Tensor {
                shape: vec![
                    Axis::Tokens(1),
                    Axis::Fixed(dim(self.text.num_experts_per_tok)?),
                    Axis::Fixed(dim(self.text.hidden_size)?),
                ],
                dtype: TensorElementType::F32,
            });
        }
        Ok(oi_kit_inference_runtime::RoutedTensorReductions {
            before: vec![Collective::FeatureGather { width, dtype }],
            after,
        })
    }

    fn tensor_vocabulary_sharded(&self) -> bool {
        false
    }
}
