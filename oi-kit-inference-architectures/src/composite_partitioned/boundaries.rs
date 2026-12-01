//! Architecture-authored wire geometry for composite pipeline edges.
use oi_kit_inference_core::communication::BoundaryTensorDtype as Dtype;
use oi_kit_inference_runtime::{
    BoundaryTensorDimension as Dim, BoundaryTensorSpec, BoundaryWireSchema, PipelineBoundaries,
    PipelineBoundary, PipelineSequenceExtent,
};

fn hidden(width: i32, unbatched: bool) -> Result<BoundaryWireSchema, String> {
    let mut shape = Vec::new();
    if !unbatched {
        shape.push(Dim::Batch);
    }
    shape.extend([Dim::Sequence, Dim::Fixed(width)]);
    BoundaryWireSchema::new(
        "composite-group-activation-v1",
        BoundaryTensorSpec::new("hidden", shape, Dtype::Activation),
        [],
    )
    .map_err(|error| error.to_string())
}

/// Existing family projections author transport once during header preparation.
/// Later rank admission consumes the retained declarations, not configuration.
pub(crate) fn from_config(
    config: &crate::replicated_text::CompositeConfig<'_>,
) -> Result<PipelineBoundaries, String> {
    use crate::replicated_text::CompositeConfig;
    use PipelineSequenceExtent::{Decoder, DecoderMultiple, Fixed};
    let mut plan = PipelineBoundaries::default();
    match config {
        CompositeConfig::NemotronLabsDiffusion(args) => {
            let factor = args
                .spatial_merge_size
                .checked_mul(args.spatial_merge_size)
                .ok_or("image patch expansion overflows i32")?;
            let factor = i32::try_from(factor).map_err(|_| "image patch expansion exceeds i32")?;
            for (source, destination, extent) in [
                (0, 0, DecoderMultiple(factor)),
                (0, 1, DecoderMultiple(factor)),
                (1, 2, Decoder),
            ] {
                plan = plan.with_boundary(
                    source,
                    destination,
                    PipelineBoundary::fixed(
                        crate::nemotron_labs_diffusion::composite::group_boundary_schema(
                            args,
                            source,
                            destination,
                        )
                        .map_err(|error| error.to_string())?,
                        extent,
                    ),
                )?;
            }
        }
        CompositeConfig::Diffusion(args) => {
            if let Some(vision) = &args.vision {
                let factor = vision
                    .pooling_kernel_size
                    .checked_mul(vision.pooling_kernel_size)
                    .ok_or("image patch expansion overflows")?;
                plan = plan.with_boundary(
                    0,
                    0,
                    PipelineBoundary::fixed(
                        hidden(vision.hidden_size, false)?,
                        DecoderMultiple(factor),
                    ),
                )?;
                plan = plan.with_boundary(
                    0,
                    1,
                    PipelineBoundary::fixed(hidden(args.text.hidden_size, false)?, Decoder),
                )?;
            }
        }
        CompositeConfig::Gemma4(args) => {
            for (group, width) in [
                (0, args.vision.as_ref().map(|vision| vision.hidden_size)),
                (1, args.audio.as_ref().map(|audio| audio.hidden_size)),
            ] {
                if let Some(width) = width {
                    plan = plan.with_boundary(
                        group,
                        group,
                        PipelineBoundary::fixed(hidden(width, false)?, Decoder),
                    )?;
                }
            }
        }
        CompositeConfig::Muse(args) => {
            if let Some(audio) = &args.audio_config {
                let mut factor = audio
                    .samples_per_token()
                    .map_err(|error| error.to_string())?;
                let mut width = 1;
                let mut geometry = Vec::new();
                let schema = |width, continuation| {
                    BoundaryWireSchema::new(
                        if continuation {
                            "muse.audio_continuation"
                        } else {
                            "muse.audio_to_decoder"
                        },
                        BoundaryTensorSpec::new(
                            "hidden",
                            [Dim::Batch, Dim::Sequence, Dim::Fixed(width)],
                            Dtype::Activation,
                        ),
                        [],
                    )
                    .map_err(|error| error.to_string())
                };
                for kind in audio.execution_units().map_err(|error| error.to_string())? {
                    match kind {
                        crate::muse::AudioUnitKind::Patch { stage } => {
                            factor /= audio.patch_sizes[stage];
                            width = audio.hidden_sizes[stage];
                        }
                        crate::muse::AudioUnitKind::Projection => width = audio.out_hidden_size,
                        crate::muse::AudioUnitKind::Convolution { .. } => {}
                    }
                    geometry.push((schema(width, true)?, DecoderMultiple(factor)));
                }
                plan = plan
                    .with_boundary(2, 2, PipelineBoundary::after_unit_geometry(geometry)?)?
                    .with_boundary(
                        2,
                        1,
                        PipelineBoundary::fixed(schema(args.hidden_size, false)?, Decoder),
                    )?;
            }
            if let Some(vision) = &args.vision_config {
                let factor = vision
                    .merge_size
                    .checked_mul(vision.merge_size)
                    .ok_or("Muse patch continuation factor overflows i32")?;
                for (destination, continuation, sequence) in
                    [(0, true, DecoderMultiple(factor)), (1, false, Decoder)]
                {
                    let schema =
                        crate::muse::model::vision_partition_boundary_schema(args, continuation)
                            .map_err(|error| error.to_string())?;
                    plan = plan.with_boundary(
                        0,
                        destination,
                        PipelineBoundary::fixed(schema, sequence),
                    )?;
                }
            }
        }
        CompositeConfig::QwenVl(args) => {
            let schemas = (0..args.vision.layer_count())
                .map(|last| {
                    let count = (0..=last)
                        .filter(|index| {
                            args.vision
                                .layer_policy(*index)
                                .is_some_and(|policy| policy.deepstack_merger.is_some())
                        })
                        .count();
                    crate::qwen::vl::vision_partition_boundary_schema(args, true, count)
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            plan = plan.with_boundary(0, 0, PipelineBoundary::after_units(schemas, Decoder)?)?;
            let output = crate::qwen::vl::vision_partition_boundary_schema(
                args,
                false,
                args.vision.deepstack_layer_count(),
            )
            .map_err(|error| error.to_string())?;
            plan = plan.with_boundary(0, 1, PipelineBoundary::fixed(output, Decoder))?;
        }
        CompositeConfig::QwenHybrid(args) => {
            if let Some(vision) = &args.vision {
                let schema = |continuation: bool, count: usize| {
                    let primary = if continuation {
                        vec![Dim::Sequence, Dim::Fixed(vision.hidden_size)]
                    } else {
                        vec![Dim::Batch, Dim::Sequence, Dim::Fixed(args.text.hidden_size)]
                    };
                    BoundaryWireSchema::new(
                        if continuation {
                            "qwen_conditional.vision_continuation"
                        } else {
                            "qwen_conditional.vision_to_decoder"
                        },
                        BoundaryTensorSpec::new("hidden", primary, Dtype::Activation),
                        (0..count).map(|index| {
                            BoundaryTensorSpec::new(
                                format!("deepstack.{index}"),
                                [Dim::Batch, Dim::Sequence, Dim::Fixed(args.text.hidden_size)],
                                Dtype::Activation,
                            )
                        }),
                    )
                    .map_err(|error| error.to_string())
                };
                let schemas = (0..vision.layer_count())
                    .map(|last| {
                        let count = (0..=last)
                            .filter(|index| {
                                vision
                                    .layer_policy(*index)
                                    .is_some_and(|policy| policy.deepstack_merger.is_some())
                            })
                            .count();
                        schema(true, count)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                plan = plan.with_boundary(
                    0,
                    0,
                    PipelineBoundary::after_units(schemas, Fixed(vision.num_position_embeddings))?,
                )?;
                plan = plan.with_boundary(
                    0,
                    1,
                    PipelineBoundary::fixed(
                        schema(false, vision.deepstack_layer_count())?,
                        Decoder,
                    ),
                )?;
            }
        }
        CompositeConfig::Inkling(args) => {
            if let Some(vision) = &args.vision_config {
                let geometry = vision
                    .parameters()
                    .continuation_shapes(1)
                    .into_iter()
                    .map(|shape| {
                        let width = shape[4];
                        let positions_per_patch = shape[..4].iter().product();
                        Ok((hidden(width, false)?, DecoderMultiple(positions_per_patch)))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                plan =
                    plan.with_boundary(0, 0, PipelineBoundary::after_unit_geometry(geometry)?)?;
            }
            // Audio embeddings are static modules: this execution group has
            // no units and therefore no inter-stage continuation.
        }
    }
    Ok(plan)
}
