//! Prepared processor requests enter the same conditional graph and transactions.
use super::*;
use crate::{
    composite_execution::PreparedCompositeInput,
    media_plan::{AdmittedCompositeInput, QwenInputPartPlan},
    qwen4_exp::media::{MediaAdmissionConfig, MediaInputPartPlan},
};
use oi_kit_inference_core::input::PreparedInputInspector;
use oi_kit_inference_core::PreparedModelInput;

impl<B, S> oi_kit_inference_runtime::composite_execution::CompositeComponentKernel<B, S>
    for ConditionalKernel<B>
where
    B: GroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B> + RuntimeAppendStreams<B>,
{
    fn prepared_input<'a>(
        input: crate::composite_execution::PreparedCompositeInput<
            'a,
            B::Tensor,
            Self::InputPartPlan,
        >,
    ) -> Self::Input<'a> {
        ConditionalInput::Prepared(input)
    }
    fn prepared_view<'a>(
        input: &Self::Input<'a>,
    ) -> Option<
        crate::composite_execution::PreparedCompositeInput<'a, B::Tensor, Self::InputPartPlan>,
    > {
        match input {
            ConditionalInput::Prepared(input) => Some(*input),
            _ => None,
        }
    }

    type InputPartPlan = MediaInputPartPlan<B::Tensor>;
    type AdmissionConfig = MediaAdmissionConfig;
    fn supports_retained_prefill() -> bool {
        true
    }

    type PrefillRequest = super::prefill::MediaPrefillRequest<B::Tensor>;

    fn prefill_chunk_limit(
        admitted: &AdmittedCompositeInput<Self::InputPartPlan>,
    ) -> Result<Option<usize>, Error> {
        MediaInputPartPlan::request(admitted.parts())
            .map(|request| Some(request.maximum_chunk_tokens()))
            .map_err(Error::invalid_input_source)
    }

    fn prepare_prefill_request(
        prepared: PreparedModelInput<B::Tensor>,
        admitted: AdmittedCompositeInput<Self::InputPartPlan>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::PrefillRequest, Error> {
        PreparedCompositeInput::new(&prepared, &admitted).map_err(Error::backend)?;
        super::prefill::MediaPrefillRequest::new(admitted, context)
            .map_err(Error::invalid_input_source)
    }

    fn admission_config(&self) -> Self::AdmissionConfig {
        let this = self;
        this.ingress.admission_config().clone()
    }
    fn admit_prepared_input(
        config: &Self::AdmissionConfig,
        input: &PreparedModelInput<B::Tensor>,
        inspector: &impl PreparedInputInspector<B::Tensor>,
    ) -> Result<AdmittedCompositeInput<Self::InputPartPlan>, oi_kit_inference_core::CapabilityError>
    {
        config
            .admit(input, inspector)
            .map(|proof| proof.into_composite())
            .map_err(
                |error| oi_kit_inference_core::CapabilityError::UnsupportedInput {
                    architecture: "qwen4_exp".into(),
                    reason: error.to_string(),
                },
            )
    }
    fn prepared_prediction_token_ids(
        input: PreparedCompositeInput<'_, B::Tensor, Self::InputPartPlan>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        MediaInputPartPlan::request(input.admitted().parts())
            .map_err(Error::invalid_input_source)?
            .token_ids(context)
    }
    fn prepared_group_invocation(
        &self,
        group: usize,
        input: PreparedCompositeInput<'_, B::Tensor, Self::InputPartPlan>,
        tensor_partitions: usize,
        stage_units: &[std::ops::Range<usize>],
    ) -> Result<crate::composite_execution::CompositeGroupInvocation, String> {
        use crate::composite_execution::{
            CompositeContinuationGeometry, CompositeGroupInvocation, CompositeGroupUse,
            CompositeTensorCollective,
        };
        let active = {
            group == TARGET_INDEX
                || (group == VISION_INDEX
                    && MediaInputPartPlan::chunk(input.admitted().parts())
                        .is_none_or(|chunk| chunk.range.start == 0 && chunk.projected.is_none())
                    && input
                        .admitted()
                        .parts()
                        .iter()
                        .any(|part| matches!(part.shared(), QwenInputPartPlan::Media { .. })))
        };
        let mode = if active {
            CompositeGroupUse::Execute
        } else {
            CompositeGroupUse::Bypassed
        };
        let boundary_sequence = (|| -> Result<i32, String> {
            let positions = if group == VISION_INDEX {
                input
                    .admitted()
                    .parts()
                    .iter()
                    .filter_map(|part| match part.shared() {
                        QwenInputPartPlan::Media { shape, .. } => Some(shape.decoder_positions),
                        _ => None,
                    })
                    .try_fold(0u64, |sum, n| sum.checked_add(n))
                    .ok_or("projected media extent overflow")?
            } else {
                MediaInputPartPlan::chunk(input.admitted().parts())
                    .map(|chunk| (chunk.range.end - chunk.range.start) as u64)
                    .unwrap_or_else(|| input.admitted().decoder_positions())
            };
            i32::try_from(positions).map_err(|_| "composite boundary exceeds i32".into())
        })()?;
        let continuation = if active {
            (|| -> Result<Option<CompositeContinuationGeometry>, String> {
                let this = self;
                if group != VISION_INDEX {
                    return Ok(None);
                }
                let patches = input
                    .admitted()
                    .parts()
                    .iter()
                    .filter_map(|part| match part.shared() {
                        QwenInputPartPlan::Media { ingress, .. } => Some(&ingress.patch_grid),
                        _ => None,
                    })
                    .flatten()
                    .try_fold(0_i64, |total, &(time, height, width)| {
                        i64::from(time)
                            .checked_mul(i64::from(height))
                            .and_then(|area| area.checked_mul(i64::from(width)))
                            .and_then(|count| total.checked_add(count))
                            .ok_or("vision patch extent overflow")
                    })?;
                Ok(Some(CompositeContinuationGeometry::Uniform(vec![
                    1,
                    i32::try_from(patches).map_err(|_| "vision patch extent exceeds i32")?,
                    this.vision.hidden_size,
                ])))
            })()?
        } else {
            None
        };
        let collective_waves =
            (|| -> Result<Option<Vec<Vec<CompositeTensorCollective>>>, String> {
                let this = self;
                let pipeline_stages = stage_units.len();
                if group != VISION_INDEX || tensor_partitions <= 1 || pipeline_stages <= 1 {
                    return Ok(None);
                }
                if !active {
                    return Ok(Some(vec![Vec::new(); pipeline_stages]));
                }
                let (patches, width) = continuation
                    .as_ref()
                    .ok_or("missing vision continuation")?
                    .after_unit_end(1)?;
                let projected = boundary_sequence;
                let mut stages = Vec::with_capacity(pipeline_stages);
                for range in &stage_units[..pipeline_stages] {
                    let mut operations = vec![
                        CompositeTensorCollective::Sum {
                            shape: vec![patches, width]
                        };
                        range.len() * 2
                    ];
                    if range.end == this.vision.layer_count() {
                        operations.push(CompositeTensorCollective::Sum {
                            shape: vec![projected, this.vision.out_hidden_size],
                        });
                    }
                    stages.push(operations);
                }
                Ok(Some(stages))
            })()?;
        Ok(CompositeGroupInvocation {
            mode,
            boundary_sequence,
            continuation,
            collective_waves,
        })
    }

    fn prepared_primary_ingress_collectives(
        &self,
        _: PreparedCompositeInput<'_, B::Tensor, Self::InputPartPlan>,
        _: usize,
    ) -> Result<Option<Vec<crate::composite_execution::CompositeTensorCollective>>, String> {
        // Vocabulary, input expansion and lexical computation are replicated.
        Ok(Some(Vec::new()))
    }
    fn routed_tensor_reductions(
        &self,
        unit: usize,
        routed: bool,
    ) -> Result<oi_kit_inference_runtime::RoutedTensorReductions, Error> {
        let this = self;
        this.modules.target.routed_tensor_reductions(unit, routed)
    }
    fn routed_tensor_vocabulary_sharded(&self) -> bool {
        false
    }

    fn partition_boundary_schema(
        &self,
        source_group: usize,
        destination_group: usize,
        _: &ResolvedBoundaryWireSchema,
        batch: i32,
        source_sequence: i32,
        _: &[crate::composite_execution::CompositeGroupInvocation],
        continuation: Option<(i32, i32)>,
    ) -> Result<Option<ResolvedBoundaryWireSchema>, Error> {
        let this = self;
        if source_group == TARGET_INDEX && destination_group == TARGET_INDEX {
            return this
                .modules
                .target
                .spec
                .boundary_schema()?
                .wire_schema()
                .and_then(|schema| schema.resolve(batch, source_sequence))
                .map(Some)
                .map_err(Error::backend);
        }
        if source_group != VISION_INDEX || !matches!(destination_group, TARGET_INDEX | VISION_INDEX)
        {
            return Ok(None);
        }
        use oi_kit_inference_core::communication::BoundaryTensorDtype as K;
        use oi_kit_inference_runtime::BoundaryTensorDimension as D;
        let (name, primary, sequence) = if destination_group == VISION_INDEX {
            let (patches, width) = continuation
                .ok_or_else(|| Error::backend("missing vision continuation geometry"))?;
            (
                "qwen4_exp.vision_continuation",
                BoundaryTensorSpec::new("hidden", [D::Sequence, D::Fixed(width)], K::Activation),
                patches,
            )
        } else {
            (
                "qwen4_exp.vision_to_target",
                BoundaryTensorSpec::new(
                    "hidden",
                    [D::Batch, D::Sequence, D::Fixed(this.vision.out_hidden_size)],
                    K::Activation,
                ),
                source_sequence,
            )
        };
        BoundaryWireSchema::new(name, primary, [])
            .and_then(|schema| schema.resolve(batch, sequence))
            .map(Some)
            .map_err(Error::backend)
    }
    fn partition_boundary_values(
        &self,
        source_group: usize,
        destination_group: usize,
        schema: &ResolvedBoundaryWireSchema,
        hidden: &B::Tensor,
        forward: &Self::ForwardContext,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Option<Vec<ArchitectureBoundaryValue<B::Tensor>>>, Error> {
        let this = self;
        let mut values =
            vec![
                ArchitectureBoundaryValue::new(schema.primary().role(), hidden.clone())
                    .map_err(Error::backend)?,
            ];
        if source_group == TARGET_INDEX && destination_group == TARGET_INDEX {
            let request = &forward
                .target
                .as_ref()
                .ok_or_else(|| Error::backend("missing target transport context"))?
                .request;
            values.extend(
                this.modules
                    .target
                    .spec
                    .boundary_schema()?
                    .encode(request.boundary())
                    .map_err(Error::backend)?,
            );
        } else if source_group != VISION_INDEX
            || !matches!(destination_group, TARGET_INDEX | VISION_INDEX)
        {
            return Ok(None);
        }
        Ok(Some(values))
    }
    fn accept_partition_boundary(
        &mut self,
        source_group: usize,
        destination_group: usize,
        _: &ResolvedBoundaryWireSchema,
        values: Vec<B::Tensor>,
        forward: &mut Self::ForwardContext,
        _context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<Option<B::Tensor>, Error> {
        let this = self;
        if source_group != VISION_INDEX
            && !(source_group == TARGET_INDEX && destination_group == TARGET_INDEX)
        {
            return Ok(None);
        }
        if !matches!(destination_group, TARGET_INDEX | VISION_INDEX) {
            return Ok(None);
        }
        let mut values = values.into_iter();
        let hidden = values
            .next()
            .ok_or_else(|| Error::backend("missing conditional boundary activation"))?;
        if source_group == TARGET_INDEX {
            // Validation needs local committed state and a context; the ordinary
            // partition entry performs it before any receiving decoder unit.
            forward.incoming_target = Some(
                this.modules
                    .target
                    .spec
                    .boundary_schema()?
                    .decode(values.collect())
                    .map_err(Error::backend)?,
            );
        } else {
            if values.next().is_some() {
                return Err(Error::backend(
                    "unexpected vision boundary auxiliary values",
                ));
            }
            if destination_group == TARGET_INDEX {
                forward.projected = Some(hidden.clone());
            }
        }
        Ok(Some(hidden))
    }
}

impl<B: GroupedNeuralBackend + DistributedNeuralBackend> ConditionalKernel<B> {
    pub(super) fn begin_prepared<'a, S>(
        &mut self,
        input: PreparedCompositeInput<'a, B::Tensor, MediaInputPartPlan<B::Tensor>>,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ConditionalForward<B::Tensor>>, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor>
            + RuntimeStateComponents<B>
            + oi_kit_inference_runtime::RuntimeAppendStreams<B>,
    {
        let this = self;
        let request = MediaInputPartPlan::request(input.admitted().parts())
            .map_err(Error::invalid_input_source)?;
        request
            .validate_policy(this.ingress.admission_config())
            .map_err(Error::invalid_input_source)?;
        if let Some(chunk) = MediaInputPartPlan::chunk(input.admitted().parts()) {
            return this.begin(
                ConditionalInput::MediaChunk {
                    prepared: &chunk.prepared,
                    range: chunk.range.clone(),
                    projected: chunk.projected.as_ref(),
                },
                state,
                context,
            );
        }
        if input.admitted().decoder_positions() > this.modules.target.spec.limits.qsa.tokens as u64
        {
            return Err(Error::invalid_input_source(
                super::super::media::MediaInputError::Geometry(
                    "composite prompt exceeds the admitted target invocation",
                ),
            ));
        }
        // The state frontier is needed even for text-only composite continuations.
        // Reject before request tensors, embeddings or a vision invocation exist.
        let offset = state.layer(0).map_err(Error::backend)?.position();
        this.modules
            .target
            .spec
            .limits
            .validate_history(offset, input.admitted().decoder_positions() as i32)
            .map_err(Error::other_source)?;
        let prepared = request
            .prepare(context)
            .map_err(Error::invalid_input_source)?;
        let modalities = prepared.admission().active_modalities();
        if modalities.image || modalities.video {
            return this.begin(ConditionalInput::Media(&prepared), state, context);
        }
        if this
            .partition_state
            .as_ref()
            .is_some_and(|partition| partition.global_layer_offset() != 0)
        {
            // Only the input owner embeds text. The receiving owner restores
            // original IDs and the media-derived rotary delta from its boundary.
            let input = <Self as TextComponentKernel<B>>::text_input(prepared.token_ids(), None);
            return this.begin(input, state, context);
        }
        // Ordinary token/projected-text continuation derives rotary positions from
        // committed state, including a previous media prompt's signed delta.
        let assembled = prepared
            .assemble(
                0..prepared.token_ids().dim(1),
                None,
                |ids| {
                    this.modules
                        .target
                        .statics
                        .embedding_mut()?
                        .forward(ids, context)
                },
                context,
            )
            .map_err(Error::invalid_input_source)?;
        assembled.with_target_input(|mut input| {
            input.rotary = None;
            input.position_delta = None;
            this.begin(ConditionalInput::Target(input), state, context)
        })
    }
}
