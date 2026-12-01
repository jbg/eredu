//! Image ingress for the shared routed composite session.

use oi_kit_inference_core::{
    CapabilityError, InputModality, InputPayloadKind, PreparedInputPayload,
};
use oi_kit_inference_nn::{
    Error, GroupedNeuralBackend, LayerNormalizationArithmetic, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::composite_execution::{
    admit_composite_input, prepared_token_parts, CompositeComponentKernel,
    CompositeGroupInvocation, CompositeGroupUse, CompositeModelInput, CompositePartPlan,
    PreparedCompositeInput, SingleCompositePrefillRequest,
};
use oi_kit_inference_runtime::executable_binding::{
    input_admission::{inspect_part, text_only_input_part},
    retained_session::{MediaShapePlan, PreparedInputPartPlan},
};
use oi_kit_inference_runtime::speculative::{
    ExternalPredictionCaptureRequest, ExternalPredictionTargetCapture,
    ExternalPredictionTargetOperation,
};
use oi_kit_inference_runtime::{
    LayerRuntimeState, ModalityProcessorRequirements, ProcessorExecutionRequirements,
};

use super::super::{
    artifact::DecoderLayout,
    gguf::projector_declaration,
    prompt_cache_fingerprint,
    vision::{projector_normalization, VisionExecution, VisionLayout, VisionUnit, VisionWeights},
    Vision,
};
use super::{BoundParameters, ComponentAdapter, TextComponent, TextKernel};
use crate::{
    configuration::SafetensorsModelConfig,
    decoder::LayeredInput,
    media_plan::AdmittedCompositeInput,
    processor_plan::ArtifactArchitecturePlan,
    replicated_text::{CompositeTextRequirements, ReplicatedTextRequirementsError as Failure},
};

#[derive(Clone)]
pub struct ImageConfig {
    vision: Vision,
    layout: VisionLayout,
    normalization: LayerNormalizationArithmetic,
    separate_media_spans: bool,
    image_token_id: u32,
}

impl ImageConfig {
    pub(in crate::inkling2_loop) fn weight_ordinal(&self, key: &str) -> Result<usize, Error> {
        let layers = self.vision.num_hidden_layers;
        Ok(self.layout.parameter_unit(key, layers)?.ordinal(layers))
    }

    pub(super) fn prompt_cache_fingerprint(&self, text: &super::super::Text) -> String {
        let text_identity = prompt_cache_fingerprint(text);
        let blocked = self.normalization == LayerNormalizationArithmetic::BlockedFloat32;
        let packed = !self.vision.packed_projections.is_empty();
        if !blocked && !packed {
            return text_identity;
        }
        oi_kit_inference_core::cache::derive_prompt_cache_architecture_fingerprint(
            "inkling2_loop",
            [
                ("text", text_identity),
                (
                    "vision_ordered_f32",
                    if blocked { "3" } else { "false" }.into(),
                ),
                ("vision_packed_q8", packed.to_string()),
            ],
        )
    }
}

#[derive(Clone)]
pub enum ImagePart {
    Text(u64),
    Projected {
        positions: u64,
        token: u32,
    },
    Image {
        grid: [usize; 2],
        shape: MediaShapePlan,
        token: u32,
    },
}
pub type ModelInput<'a, T> = CompositeModelInput<'a, T, ImagePart, LayeredInput<'a, T>>;

impl CompositePartPlan for ImagePart {
    fn decoder_positions(&self) -> u64 {
        match self {
            Self::Text(positions) | Self::Projected { positions, .. } => *positions,
            Self::Image { shape, .. } => shape.decoder_positions,
        }
    }
}

impl From<ImagePart> for PreparedInputPartPlan {
    fn from(plan: ImagePart) -> Self {
        match plan {
            ImagePart::Text(positions) => Self::Text { positions },
            ImagePart::Image { shape, .. } => Self::Media { shape },
            ImagePart::Projected { positions, .. } => Self::Projected {
                modality: InputModality::Image,
                positions,
            },
        }
    }
}

pub(crate) const MODALITIES: oi_kit_inference_core::InputModalities =
    oi_kit_inference_core::InputModalities {
        text: true,
        image: true,
        audio: false,
        video: false,
    };

pub(in crate::inkling2_loop) fn vision_normalization(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
) -> LayerNormalizationArithmetic {
    use oi_kit_inference_core::checkpoint::TensorDtype;
    use oi_kit_inference_gguf::GgmlType;
    if let Some(patch) = inspection
        .tensors()
        .get("model.visual.backbone.embeddings.patch_embedding.weight")
    {
        let dtype = match patch.dtype {
            TensorDtype::Bf16 => Some(TensorElementType::Bf16),
            TensorDtype::F32 => Some(TensorElementType::F32),
            _ => None,
        };
        let shape = patch
            .shape
            .iter()
            .map(|&dim| i32::try_from(dim))
            .collect::<Result<Vec<_>, _>>();
        return projector_normalization(dtype, shape.as_deref().unwrap_or(&[]));
    }
    let Some(patch) = inspection
        .validated_gguf()
        .and_then(|gguf| {
            gguf.companion(&oi_kit_inference_core::ArtifactCompanionRole::MediaProjector)
        })
        .and_then(|projector| {
            projector
                .checkpoint()
                .tensors()
                .map(|tensor| tensor.descriptor())
                .find(|patch| patch.name == "v.patch_embd.weight")
        })
    else {
        return LayerNormalizationArithmetic::Native;
    };
    let dtype = match patch.ggml_type {
        GgmlType::Bf16 => Some(TensorElementType::Bf16),
        GgmlType::F32 => Some(TensorElementType::F32),
        _ => None,
    };
    let shape = patch
        .dimensions
        .iter()
        .rev()
        .map(|&dim| i32::try_from(dim))
        .collect::<Result<Vec<_>, _>>();
    projector_normalization(dtype, shape.as_deref().unwrap_or(&[]))
}

pub(in crate::inkling2_loop) fn image_config(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
) -> Result<Option<ImageConfig>, String> {
    let plan = inspection.architecture_plan();
    if let Some(SafetensorsModelConfig::Inkling2Loop(config)) =
        plan.safetensors_architecture().map(|plan| plan.model())
    {
        return Ok(Some(ImageConfig {
            vision: config.vision_config.clone(),
            layout: VisionLayout::Safetensors,
            image_token_id: config.image_token_id,
            normalization: vision_normalization(inspection),
            separate_media_spans: config.text().arithmetic
                == super::super::DecoderArithmetic::OrderedFloat32,
        }));
    }
    let Some((text, DecoderLayout::Gguf)) = plan.inkling2_decoder_geometry() else {
        return Ok(None);
    };
    let Some(projector) = inspection.validated_gguf().and_then(|gguf| {
        gguf.companion(&oi_kit_inference_core::ArtifactCompanionRole::MediaProjector)
    }) else {
        return Ok(None);
    };
    let (_, vision) = projector_declaration(projector.checkpoint().metadata(), text.hidden_size)
        .map_err(|error| error.to_string())?;
    let image_token_id = super::super::default_image_token_id();
    if image_token_id as usize >= text.unpadded_vocab_size {
        return Err("Inkling 2 image token is outside the admitted GGUF vocabulary".into());
    }
    Ok(Some(ImageConfig {
        image_token_id,
        vision: vision.with_gguf_projection_encodings(projector.checkpoint()),
        layout: VisionLayout::Gguf,
        normalization: vision_normalization(inspection),
        separate_media_spans: text.arithmetic == super::super::DecoderArithmetic::OrderedFloat32,
    }))
}

pub(crate) fn composite_requirements(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
) -> Result<CompositeTextRequirements, Failure> {
    let invalid = |error: &dyn std::fmt::Display| Failure::InvalidArchitecture(error.to_string());
    let image = image_config(inspection).map_err(Failure::InvalidArchitecture)?;
    let (text, _) = inspection
        .architecture_plan()
        .inkling2_decoder_geometry()
        .ok_or(crate::replicated_text::ReplicatedTextIneligibility::Unrelated)?;
    let routed = super::super::routed_requirements(inspection, image.is_some())
        .map_err(|error| invalid(&error))?;
    use oi_kit_inference_runtime::ProcessorPrimitive as Primitive;
    let limit = i32::MAX as u64;
    let token = ModalityProcessorRequirements::new(
        InputModality::Text,
        [Primitive::TensorU32],
        true,
        false,
        limit,
    )
    .map_err(|error| invalid(&error))?;
    let image_requirements = ModalityProcessorRequirements::new(
        InputModality::Image,
        [Primitive::RgbNormalize, Primitive::TensorF32],
        true,
        true,
        limit,
    )
    .map_err(|error| invalid(&error))?;
    let processor = ProcessorExecutionRequirements::new(
        std::iter::once(token).chain(image.as_ref().map(|_| image_requirements)),
    )
    .map_err(|error| invalid(&error))?;
    let modalities = if image.is_some() {
        MODALITIES
    } else {
        oi_kit_inference_core::InputModalities::TEXT
    };
    let identity = image.as_ref().map_or_else(
        || prompt_cache_fingerprint(text),
        |image| image.prompt_cache_fingerprint(text),
    );
    CompositeTextRequirements::from_routed(
        inspection,
        identity,
        routed,
        processor,
        modalities,
        Default::default(),
    )
    .map_err(Failure::InvalidArchitecture)
}

pub(crate) fn prepare_composite<B: GroupedNeuralBackend>(
    inspection: &oi_kit_inference_core::ArtifactInspection<ArtifactArchitecturePlan>,
    selected: &crate::SelectedRoutedTextRealization,
    source: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<
    (
        TextComponent<B::Tensor>,
        crate::capability::CapabilityEstimate,
        String,
    ),
    String,
> {
    let (text, layout) = inspection
        .architecture_plan()
        .inkling2_decoder_geometry()
        .ok_or("missing admitted Inkling 2 decoder geometry")?;
    let image = image_config(inspection)?;
    let definition = crate::replicated_text::executable_component(selected.text())?;
    let independent = matches!(
        selected.bank_residency(),
        oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(_)
    );
    let weights = super::super::component::prepare_decoder_component(definition.clone(), source)
        .map_err(|error| error.to_string())?;
    let identity = image.as_ref().map_or_else(
        || prompt_cache_fingerprint(text),
        |image| image.prompt_cache_fingerprint(text),
    );
    let mut kernel = TextKernel::from_component::<B>(
        text,
        layout,
        &weights,
        independent,
        identity.clone(),
        context,
    )
    .map_err(|error| error.to_string())?;
    let modalities = if image.is_some() {
        MODALITIES
    } else {
        oi_kit_inference_core::InputModalities::TEXT
    };
    kernel.image = image;
    let component = ComponentAdapter::with_pinned_resources::<B>(definition, kernel)
        .map_err(|error| error.to_string())?;
    let capability = crate::capability::inkling2_loop_with_modalities(text, modalities)
        .map_err(|error| error.to_string())?;
    Ok((component, capability, identity))
}

impl<T: Tensor> TextKernel<T> {
    pub(super) fn image_embeddings<B: GroupedNeuralBackend<Tensor = T>>(
        &mut self,
        input: PreparedCompositeInput<'_, T, ImagePart>,
        context: &T::Context,
    ) -> Result<T, Error> {
        let dtype = self.text.arithmetic.activation();
        let mut chunks = Vec::with_capacity(input.prepared().len());
        for (part, plan) in input
            .prepared()
            .parts()
            .iter()
            .zip(input.admitted().parts())
        {
            let value = match (part.payload(), plan) {
                (PreparedInputPayload::TokenIds(ids), ImagePart::Text(_)) => {
                    self.normalized_embeddings::<B>(ids, context)?
                }
                (PreparedInputPayload::Tensor(tiles), ImagePart::Image { grid, .. }) => {
                    let config = self.image.as_ref().ok_or_else(|| {
                        Error::backend("Inkling 2 has no selected image component")
                    })?;
                    let encode = self.image_encoder.as_mut().ok_or_else(|| {
                        Error::backend("Inkling 2 vision parameter policy is absent")
                    })?;
                    let image = encode(config, tiles, *grid, context)?;
                    image.cast_float(dtype, context)?.expand_dims(0, context)?
                }
                (PreparedInputPayload::Embeddings(image), ImagePart::Projected { .. }) => {
                    image.cast_float(dtype, context)?
                }
                _ => {
                    return Err(Error::backend(
                        "Inkling 2 image payload differs from its admission",
                    ));
                }
            };
            chunks.push(value);
        }
        T::concatenate(&chunks, 1, context)
    }
}

impl<B, S> CompositeComponentKernel<B, S> for TextKernel<B::Tensor>
where
    B: GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    type InputPartPlan = ImagePart;
    type PrefillRequest = SingleCompositePrefillRequest<B::Tensor, ImagePart>;
    type AdmissionConfig = Option<ImageConfig>;

    fn prepared_input<'a>(
        input: PreparedCompositeInput<'a, B::Tensor, ImagePart>,
    ) -> Self::Input<'a> {
        ModelInput::Prepared(input)
    }

    fn prepared_view<'a>(
        input: &Self::Input<'a>,
    ) -> Option<PreparedCompositeInput<'a, B::Tensor, ImagePart>> {
        match input {
            ModelInput::Prepared(input) => Some(*input),
            ModelInput::Native(_) => None,
        }
    }

    fn prepare_prefill_request(
        prepared: oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        admitted: AdmittedCompositeInput<ImagePart>,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::PrefillRequest, Error> {
        SingleCompositePrefillRequest::new(prepared, admitted)
    }

    fn admission_config(&self) -> Self::AdmissionConfig {
        self.image.clone()
    }

    fn supports_chunked_text_prefill() -> bool {
        true
    }

    fn supports_external_assistant(_: &Self::AdmissionConfig) -> bool {
        true
    }

    fn prepared_prediction_token_ids(
        input: PreparedCompositeInput<'_, B::Tensor, ImagePart>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let parts = prepared_token_parts(input, context, |part| match part {
            ImagePart::Text(_) => None,
            ImagePart::Projected { token, .. } | ImagePart::Image { token, .. } => {
                Some((*token, part.decoder_positions()))
            }
        })?;
        B::Tensor::concatenate(&parts, 1, context)
    }

    fn external_prediction_capture_paths(
        request: &ExternalPredictionCaptureRequest,
    ) -> Result<Option<Vec<String>>, Error> {
        use super::super::assistant::{decoder_input_capture, FINAL_NORMALIZED_CAPTURE};
        let ExternalPredictionCaptureRequest::OrderedLayerOutputs {
            target_layers,
            target_paths,
        } = request
        else {
            return Ok(None);
        };
        if target_layers.is_empty()
            || target_layers.len() != target_paths.len()
            || !target_layers.windows(2).all(|pair| pair[0] < pair[1])
            || !target_layers
                .iter()
                .zip(target_paths.iter())
                .enumerate()
                .all(|(index, (&visit, path))| {
                    *path == decoder_input_capture(visit)
                        || (index + 1 == target_layers.len() && path == FINAL_NORMALIZED_CAPTURE)
                })
        {
            return Err(Error::backend("invalid Inkling 2 ordered target capture"));
        }
        Ok(Some(target_paths.to_vec()))
    }

    fn external_prediction_capture(
        request: &ExternalPredictionCaptureRequest,
        _: &Self::ForwardContext,
        observed: Vec<B::Tensor>,
    ) -> Result<Option<ExternalPredictionTargetCapture<B::Tensor>>, Error> {
        let ExternalPredictionCaptureRequest::OrderedLayerOutputs { target_layers, .. } = request
        else {
            return Ok(None);
        };
        if observed.len() != target_layers.len() {
            return Err(Error::backend(
                "Inkling 2 target capture has the wrong tap count",
            ));
        }
        Ok(Some(ExternalPredictionTargetCapture::OrderedLayerOutputs {
            target_states: observed,
        }))
    }

    fn external_prediction_target_contribution(
        &mut self,
        operation: ExternalPredictionTargetOperation<'_, B::Tensor>,
        _: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<B::Tensor>, Error> {
        match operation {
            ExternalPredictionTargetOperation::TokenEmbeddings(tokens) => {
                self.normalized_embeddings::<B>(tokens, context).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn finish_external_prediction_target_operation(
        &self,
        operation: ExternalPredictionTargetOperation<'_, B::Tensor>,
        normalized: B::Tensor,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<B::Tensor>, Error> {
        // The vocabulary table and its gain are replicated as one input-stage
        // role. The authoritative producer normalizes before publishing.
        Ok(matches!(
            operation,
            ExternalPredictionTargetOperation::TokenEmbeddings(_)
        )
        .then_some(normalized))
    }

    fn resident_prefill_boundaries(
        config: &Self::AdmissionConfig,
        input: PreparedCompositeInput<'_, B::Tensor, ImagePart>,
    ) -> Vec<usize> {
        if config
            .as_ref()
            .is_some_and(|config| config.separate_media_spans)
            && input.prepared().len() > 1
            && input
                .admitted()
                .parts()
                .iter()
                .any(|part| matches!(part, ImagePart::Image { .. } | ImagePart::Projected { .. }))
        {
            // The ordered FP32 profile submits separate text and image spans
            // at the same causal cache frontier.
            (1..=input.prepared().len()).collect()
        } else {
            Vec::new()
        }
    }

    fn admit_prepared_input(
        config: &Self::AdmissionConfig,
        input: &oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        inspector: &impl oi_kit_inference_core::input::PreparedInputInspector<B::Tensor>,
    ) -> Result<AdmittedCompositeInput<ImagePart>, CapabilityError> {
        admit_composite_input(input, inspector, |part| {
            if part.modality() == InputModality::Text {
                let plan = text_only_input_part("inkling2_loop", part, inspector)?;
                return Ok(ImagePart::Text(plan.decoder_positions()));
            }
            let invalid = || {
                CapabilityError::Observation(
                    "Inkling 2 requires image tiles and their raster grid".into(),
                )
            };
            let config = config.as_ref().ok_or_else(invalid)?;
            let input = inspect_part(part, inspector)?;
            if input.modality() != InputModality::Image
                || !part.metadata().is_empty()
                || !matches!(
                    input.descriptor.payload().dtype(),
                    oi_kit_inference_core::checkpoint::TensorDtype::F32
                        | oi_kit_inference_core::checkpoint::TensorDtype::F16
                        | oi_kit_inference_core::checkpoint::TensorDtype::Bf16
                )
            {
                return Err(invalid());
            }
            if input.descriptor.payload_kind() == InputPayloadKind::Embeddings {
                let [1, positions, width] = input.payload_shape.as_slice() else {
                    return Err(invalid());
                };
                if input.descriptor.extents().count() != 0
                    || *positions == 0
                    || *width != config.vision.text_hidden_size as u64
                {
                    return Err(invalid());
                }
                return Ok(ImagePart::Projected {
                    positions: *positions,
                    token: config.image_token_id,
                });
            }
            if input.descriptor.payload_kind() != InputPayloadKind::Tensor
                || input.descriptor.extents().count() != 1
            {
                return Err(invalid());
            }
            let Some([1, height, width]) = input.patch_extent() else {
                return Err(invalid());
            };
            let count = height
                .checked_mul(width)
                .filter(|&n| n > 0)
                .ok_or_else(invalid)?;
            let vision = &config.vision;
            let tile = vision.native_patch_size * vision.adapter_merge_size;
            if input.payload_shape != [count as u64, tile as u64, tile as u64, 3] {
                return Err(invalid());
            }
            let patches = count
                .checked_mul(vision.adapter_merge_size.pow(2))
                .and_then(|n| n.checked_add(1))
                .ok_or_else(invalid)?;
            // Bound the affine workspace for backends that widen biased
            // matrices to FP32 before rounding the output.
            let widening = if config.normalization == LayerNormalizationArithmetic::CascadedMoments
            {
                let width = vision.hidden_size;
                let expanded = (width as f64 * vision.mlp_ratio) as usize;
                width
                    .checked_mul(width)
                    .and_then(|matrix| matrix.checked_mul(4))
                    .and_then(|attention| {
                        width
                            .checked_mul(expanded)
                            .and_then(|matrix| matrix.checked_mul(2))
                            .and_then(|feed_forward| attention.checked_add(feed_forward))
                    })
                    .and_then(|layer| layer.checked_mul(vision.num_hidden_layers))
                    .ok_or_else(invalid)?
            } else {
                0
            };
            let attention = if config.normalization == LayerNormalizationArithmetic::BlockedFloat32
            {
                // Ordered attention retains host copies of Q/K/V and output,
                // one head's value columns, and one probability row.
                vision
                    .hidden_size
                    .checked_mul(4)
                    .and_then(|n| n.checked_add(vision.hidden_size / vision.num_attention_heads))
                    .and_then(|n| n.checked_add(1))
                    .and_then(|n| n.checked_mul(patches))
            } else {
                patches
                    .checked_mul(patches)
                    .and_then(|n| n.checked_mul(vision.num_attention_heads))
            };
            let position_table =
                if config.normalization == LayerNormalizationArithmetic::BlockedFloat32 {
                    vision
                        .posemb_grid_size
                        .checked_mul(vision.posemb_grid_size)
                        .and_then(|rows| rows.checked_mul(vision.hidden_size))
                } else {
                    Some(0)
                };
            let workspace = attention
                .zip(position_table)
                .map(|(attention, positions)| attention.max(positions))
                .and_then(|scores| {
                    patches
                        .checked_mul(vision.hidden_size + vision.projection_hidden_dim)
                        .and_then(|values| values.checked_mul(8))
                        .and_then(|values| values.checked_add(scores))
                })
                .and_then(|workspace| workspace.checked_add(widening))
                .ok_or_else(invalid)?;
            Ok(ImagePart::Image {
                grid: [height, width],
                token: config.image_token_id,
                shape: MediaShapePlan {
                    capture_media: None,
                    decoder_positions: count as u64,
                    execution_workspace_scalars: workspace as u64,
                },
            })
        })
    }

    fn prepared_group_invocation(
        &self,
        group: usize,
        input: PreparedCompositeInput<'_, B::Tensor, ImagePart>,
        _: usize,
        _: &[std::ops::Range<usize>],
    ) -> Result<CompositeGroupInvocation, String> {
        if group != 0 {
            return Err("Inkling 2 image ingress has one decoder group".into());
        }
        Ok(CompositeGroupInvocation {
            mode: CompositeGroupUse::Execute,
            boundary_sequence: input.decoder_sequence()?,
            continuation: None,
            collective_waves: None,
        })
    }
}

pub(super) type ImageEncoder<T> =
    Box<dyn FnMut(&ImageConfig, &T, [usize; 2], &<T as Tensor>::Context) -> Result<T, Error>>;

impl<T: Tensor> VisionWeights<T> for BoundParameters<T> {
    fn weight(&self, key: &str) -> Result<T, Error> {
        self.get_target(key).cloned()
    }
}

impl<T: Tensor> TextKernel<T> {
    pub(super) fn bind_image_encoder<B, M>(
        &mut self,
        mechanisms: &M,
        mut ordinary: oi_kit_inference_runtime::OrdinaryParameterInputs,
        decoder: &oi_kit_inference_runtime::ExecutionUnitAddressMap,
        decoder_bindings: &[Vec<
            oi_kit_inference_core::residency::parameter_binding::WeightBinding,
        >],
    ) -> Result<
        oi_kit_inference_runtime::OrdinaryParameterInputs,
        oi_kit_inference_core::BackendFailure,
    >
    where
        B: GroupedNeuralBackend<Tensor = T>,
        M: oi_kit_inference_runtime::ParameterUnitMechanisms<B>,
    {
        use oi_kit_inference_checkpoint::store::RestrictedCheckpointSource;
        use oi_kit_inference_core::BackendFailure;
        use oi_kit_inference_runtime::{
            bind_parameter_units, component_parameter_budget, split_parameter_budgets,
            vision_traversal::VisionTraversal, ExecutionGraph, ExecutionGroupSpec,
            ExecutionUnitAddressMap, ExecutionUnitLayout,
        };
        use std::{collections::BTreeMap, sync::Arc};

        if self.vision_slots.is_empty() {
            return Ok(ordinary);
        }
        let fail = BackendFailure::from_error;
        let config = self.image.as_ref().ok_or_else(|| {
            BackendFailure::from_error(Error::backend(
                "Inkling 2 vision parameters have no image configuration",
            ))
        })?;
        let layers = config.vision.num_hidden_layers;
        let count = layers + 2;
        let mut slots = (0..count).map(|_| Vec::new()).collect::<Vec<_>>();
        for slot in std::mem::take(&mut self.vision_slots) {
            let ordinal = config.weight_ordinal(&slot.key).map_err(fail)?;
            slots[ordinal].push(slot);
        }
        let owners = slots
            .iter()
            .enumerate()
            .flat_map(|(unit, slots)| slots.iter().map(move |slot| (slot.key.as_str(), unit)))
            .collect::<BTreeMap<_, _>>();
        let mut bindings = vec![Vec::new(); count];
        let mut pinned = Vec::new();
        for binding in ordinary.pinned {
            match owners.get(binding.name()) {
                Some(&unit) => bindings[unit].push(binding),
                None => pinned.push(binding),
            }
        }
        if slots
            .iter()
            .zip(&bindings)
            .any(|(slots, bindings)| slots.is_empty() || slots.len() != bindings.len())
        {
            return Err(fail(Error::backend(
                "Inkling 2 vision bindings differ from their units",
            )));
        }
        ordinary.pinned = pinned;
        let vision_keys: std::collections::BTreeSet<String> = bindings
            .iter()
            .flatten()
            .flat_map(|binding| binding.checkpoint_keys().into_iter().map(str::to_owned))
            .collect();
        let vision_source = Arc::new(
            RestrictedCheckpointSource::including(
                ordinary.source.clone(),
                "Inkling 2 vision units",
                vision_keys.clone(),
            )
            .map_err(BackendFailure::from_error)?,
        );
        let shares_vision_source = ordinary
            .pinned
            .iter()
            .chain(decoder_bindings.iter().flatten())
            .any(|binding| {
                binding
                    .checkpoint_keys()
                    .iter()
                    .any(|key| vision_keys.contains(*key))
            });
        if shares_vision_source {
            return Err(fail(Error::backend(
                "Inkling 2 vision and decoder source inputs overlap",
            )));
        }
        ordinary.source = Arc::new(
            RestrictedCheckpointSource::excluding(
                ordinary.source,
                "Inkling 2 decoder units",
                vision_keys,
            )
            .map_err(BackendFailure::from_error)?,
        );
        self.pinned.vision = None;
        let name = "inkling2.vision";
        let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root(name)], name)
            .map_err(BackendFailure::from_error)?;
        let layout =
            ExecutionUnitLayout::new(&graph, [count]).map_err(BackendFailure::from_error)?;
        let addresses = ExecutionUnitAddressMap::identity(&layout);
        let mut vision_residency = ordinary.residency;
        if !ordinary.residency.is_fully_resident() {
            let decoder_budget = component_parameter_budget(
                mechanisms,
                decoder,
                &ordinary.pinned,
                decoder_bindings,
                ordinary.residency,
            )?;
            let vision_budget = component_parameter_budget(
                mechanisms,
                &addresses,
                &[],
                &bindings,
                ordinary.residency,
            )?;
            (ordinary.residency, vision_residency) =
                split_parameter_budgets(ordinary.residency, decoder_budget, vision_budget)?;
        }
        let layout = self.layout;
        let (mut policy, _) = bind_parameter_units(
            mechanisms,
            vision_source,
            addresses.clone(),
            bindings,
            vision_residency,
            || {
                slots
                    .iter()
                    .map(|slots| {
                        BoundParameters::new::<B>(slots, layout, mechanisms.unit_executor())
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(BackendFailure::from_error)
            },
        )?;
        self.image_encoder = Some(Box::new(move |config, tiles, grid, context| {
            VisionTraversal::<B, _, _, _, _>::begin(
                &addresses,
                &mut policy,
                VisionExecution::new(&config.vision, config.layout, tiles, grid),
                |unit: VisionUnit, context| {
                    BoundParameters::new::<B>(&slots[unit.ordinal(layers)], layout, context)
                },
                context,
            )?
            .finish()
            .map(|(_, projected)| projected)
        }));
        Ok(ordinary)
    }
}
