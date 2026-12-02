use super::*;

/// Native rank and world placement retained during cold loading.
#[derive(Debug, Clone, Copy)]
pub struct MlxModelPlacement {
    pub(crate) rank_context: Option<crate::backend::MlxRankContext>,
    pub(crate) world_backend: Option<safemlx::distributed::Backend>,
}

impl MlxModelPlacement {
    pub(crate) const fn direct(rank_context: Option<crate::backend::MlxRankContext>) -> Self {
        Self {
            rank_context,
            world_backend: None,
        }
    }
}

/// Validates the exact rank assignment without inspecting the model request.
pub(crate) fn direct_rank(
    topology: Option<oi_kit_inference_core::ParallelRankTopology>,
    device: Option<crate::backend::DeviceAssignment>,
) -> Result<Option<crate::backend::MlxRankContext>, Error> {
    if !cfg!(feature = "distributed") && topology.is_some() {
        return Err(Error::DistributedModelExecutionDisabled);
    }
    match (topology, device) {
        (Some(topology), Some(device)) => crate::backend::MlxRankContext::new(
            topology.world_size(),
            topology.global_rank(),
            device,
        )
        .map(Some),
        (None, None) => Ok(None),
        (Some(_), None) => Err(Error::Parallel(
            "parallel execution has no MLX device assignment".into(),
        )),
        (None, Some(_)) => Err(Error::Parallel(
            "MLX device assignment requires a parallel topology".into(),
        )),
    }
}

/// Side-effect-free MLX facts for portable preparation selection.
#[derive(Default)]
pub struct MlxPreparationMechanisms {
    text: super::super::replicated_text::MlxReplicatedTextSupport,
}

impl MlxPreparationMechanisms {
    pub(crate) fn for_metal(metal: bool) -> Self {
        Self {
            text: super::super::replicated_text::MlxReplicatedTextSupport { metal },
        }
    }
}

impl oi_kit_inference_core::preparation::NativePreparation for MlxPreparationMechanisms {
    fn row_lookup_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::rows::NativeRowLookupSupport> {
        Some(&crate::backend::runtime::residency::parameter_bank::MlxRowLookupSupport)
    }

    fn input_score_attention_workspace(
        &self,
    ) -> Option<oi_kit_inference_core::attention::InputScoreAttentionMechanism> {
        Some(crate::backend::nn::attention::INPUT_SCORE_WORKSPACE)
    }

    fn recipe_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        oi_kit_inference_core::checkpoint_mechanisms::recipe_execution::conservative_workspace_bytes(
            recipe, source,
        )
    }

    fn observation_mechanisms(&self) -> oi_kit_inference_core::ObservationMechanisms {
        oi_kit_inference_core::ObservationMechanisms {
            activation_tensors: cfg!(feature = "tensor-capture"),
            routing_tensors: cfg!(feature = "tensor-capture"),
            routed_unit_tensors: cfg!(feature = "tensor-capture"),
            floating_to_f32: cfg!(feature = "tensor-capture"),
        }
    }

    fn capture_capabilities(&self) -> oi_kit_inference_core::capture::CaptureCapabilities {
        super::super::session::capture_capabilities()
    }

    fn preparation_capabilities(&self) -> oi_kit_inference_core::PreparationMechanismCapabilities {
        let mut facts = super::super::structural::preparation_mechanism_capabilities();
        if self.text.metal && !cfg!(feature = "cuda") {
            facts.gated_delta_scan = Some(crate::backend::nn::gated_delta::CHUNKED_SCAN);
        }
        facts
    }

    fn supports_grouped_operation(
        &self,
        requirement: oi_kit_inference_nn::GroupedOperationRequirement,
    ) -> bool {
        super::super::replicated_text::GROUPED_OPERATION_CAPABILITIES.contains(&requirement)
    }

    fn replicated_text_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::ReplicatedTextMechanismSupport> {
        Some(&self.text)
    }

    fn processor_capabilities(&self) -> oi_kit_inference_core::media::MediaPrimitiveCapabilities {
        super::super::processor::capabilities()
    }

    fn speculative_capabilities(
        &self,
    ) -> oi_kit_inference_core::speculative::SpeculativeMechanismCapabilities {
        super::super::speculative::speculative_mechanism_capabilities()
    }

    fn communication_capabilities(
        &self,
    ) -> oi_kit_inference_core::communication::CommunicationCapabilities {
        crate::backend::runtime::distributed::topology::mlx_communication_capabilities()
    }
}
