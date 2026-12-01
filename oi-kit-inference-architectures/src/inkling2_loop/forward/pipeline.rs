//! Exact residual transport at an Inkling 2 visit boundary.

use oi_kit_inference_core::communication::BoundaryTensorDtype;
use oi_kit_inference_runtime::{
    validate_boundary_tensor_count, ArchitectureBoundary, ArchitectureBoundaryError,
    ArchitectureBoundaryValue, BoundaryTensorDimension as Dim, BoundaryTensorSpec,
};

use super::{DecoderChunk, Error, PreparedDecoder, ResidualFrame, Tensor, TensorElementType, Text};

/// Cold wire declaration for the boundary immediately before one logical decoder visit.
#[derive(Debug, Clone)]
pub struct Inkling2PipelineBoundarySchema {
    next: usize,
    completed: usize,
    prefix_completed: Option<usize>,
    previous_rows: Option<i32>,
    width: i32,
    dtype: TensorElementType,
}

/// Live residual tensors carried across one pipeline edge.
pub struct Inkling2PipelineBoundary<T> {
    completed: Vec<T>,
    prefix: Option<ResidualFrame<T>>,
    previous: Option<T>,
    next: usize,
}

impl crate::processor_plan::ArtifactArchitecturePlan {
    /// Projects the target wire schema from admitted geometry without opening weights.
    pub fn inkling2_pipeline_boundary_schema(
        &self,
        next: usize,
    ) -> Result<Option<Inkling2PipelineBoundarySchema>, Error> {
        self.inkling2_decoder_geometry()
            .map(|(text, _)| text.pipeline_boundary_schema(next))
            .transpose()
    }

    pub(crate) fn retain_inkling2_pipeline_boundaries(
        &self,
        execution: oi_kit_inference_runtime::ReplicatedTextRequirements,
        activation: oi_kit_inference_core::communication::PipelineActivationDtype,
        stages: usize,
    ) -> Result<oi_kit_inference_runtime::ReplicatedTextRequirements, Error> {
        use oi_kit_inference_core::communication::PipelineActivationDtype;

        let Some((text, _)) = self.inkling2_decoder_geometry().filter(|_| stages > 1) else {
            return Ok(execution);
        };
        let required = match text.arithmetic {
            super::DecoderArithmetic::Bfloat16 => PipelineActivationDtype::Bfloat16,
            super::DecoderArithmetic::OrderedFloat32 => PipelineActivationDtype::Float32,
        };
        if activation != required {
            return Err(Error::backend(format!(
                "Inkling 2 loop boundaries require {required:?} activation transport"
            )));
        }
        let schedule = text.schedule().map_err(Error::backend_source)?;
        let boundaries = (1..schedule.logical_count())
            .map(|cut| {
                text.pipeline_boundary_schema(cut)?
                    .wire_schema()
                    .map_err(Error::backend_source)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        use oi_kit_inference_runtime::{PipelineBoundary, PipelineSequenceExtent};
        let boundary = PipelineBoundary::after_units(boundaries, PipelineSequenceExtent::Decoder)
            .map_err(Error::backend)?;
        let boundaries = execution
            .pipeline_boundaries()
            .clone()
            .with_boundary(0, 0, boundary)
            .map_err(Error::backend)?;
        execution
            .with_pipeline_boundaries(boundaries)
            .map_err(Error::backend_source)
    }
}

impl PreparedDecoder {
    /// Declares the exact target-only wire schema before a logical visit.
    pub fn pipeline_boundary_schema(
        &self,
        next: usize,
    ) -> Result<Inkling2PipelineBoundarySchema, Error> {
        self.text.pipeline_boundary_schema(next)
    }

    /// Resumes target execution after receiving the primary and auxiliary boundary tensors.
    pub fn resume_pipeline<T: Tensor>(
        &self,
        next: usize,
        hidden: T,
        boundary: Inkling2PipelineBoundary<T>,
    ) -> Result<DecoderChunk<T>, Error> {
        let schema = self.pipeline_boundary_schema(next)?;
        schema.resume(&self.text, hidden, boundary)
    }
}

impl Text {
    pub(in crate::inkling2_loop) fn pipeline_boundary_schema(
        &self,
        next: usize,
    ) -> Result<Inkling2PipelineBoundarySchema, Error> {
        let schedule = self.schedule().map_err(Error::backend_source)?;
        let preceding = next
            .checked_sub(1)
            .and_then(|index| schedule.visit(index))
            .filter(|_| next < schedule.logical_count())
            .ok_or_else(|| {
                Error::backend("Inkling 2 pipeline cut must separate two logical visits")
            })?;
        let depth = self.n_layers_per_attn_res_block;
        let repeated = schedule.repeated_range();
        let prefix_completed = preceding
            .pass
            .filter(|&pass| pass + 1 < schedule.pass_count())
            .map(|_| repeated.start / depth);
        let previous_rows = preceding
            .pass
            .filter(|&pass| pass > 0)
            .map(|_| i32::try_from(repeated.len() / depth))
            .transpose()
            .map_err(Error::backend_source)?;
        let schema = Inkling2PipelineBoundarySchema {
            next,
            completed: preceding.physical_block / depth + 1,
            prefix_completed,
            previous_rows,
            width: i32::try_from(self.hidden_size).map_err(Error::backend_source)?,
            dtype: self.arithmetic.activation(),
        };
        schema.wire_schema().map_err(Error::backend_source)?;
        Ok(schema)
    }
}

impl<T: Tensor> DecoderChunk<T> {
    /// Splits an in-progress chunk into the primary hidden state and typed wire auxiliaries.
    pub fn into_pipeline_boundary(
        self,
        schema: &Inkling2PipelineBoundarySchema,
    ) -> Result<(T, Inkling2PipelineBoundary<T>), Error> {
        let boundary = Inkling2PipelineBoundary {
            completed: self.frame.completed,
            prefix: self.prefix,
            previous: self.previous,
            next: self.next,
        };
        schema.validate(&self.frame.hidden, &boundary)?;
        Ok((self.frame.hidden, boundary))
    }
}

impl Inkling2PipelineBoundarySchema {
    fn matches<T>(&self, value: &Inkling2PipelineBoundary<T>) -> bool {
        value.next == self.next
            && value.completed.len() == self.completed
            && value.prefix.as_ref().map(|prefix| prefix.completed.len()) == self.prefix_completed
            && value.previous.is_some() == self.previous_rows.is_some()
    }

    fn validate<T: Tensor>(
        &self,
        hidden: &T,
        value: &Inkling2PipelineBoundary<T>,
    ) -> Result<(), Error> {
        let [batch, sequence, width] = *hidden.shape() else {
            return Err(Error::backend(
                "Inkling 2 pipeline hidden value must have three axes",
            ));
        };
        let valid_activation = |tensor: &T| {
            tensor.shape() == [batch, sequence, width] && tensor.element_type() == Some(self.dtype)
        };
        let valid_completed = |tensor: &T| {
            tensor.shape() == [batch, sequence, width]
                && tensor.element_type() == Some(TensorElementType::F32)
        };
        let valid =
            self.matches(value)
                && batch > 0
                && sequence > 0
                && width == self.width
                && valid_activation(hidden)
                && value.completed.iter().all(valid_completed)
                && value.prefix.as_ref().is_none_or(|prefix| {
                    valid_activation(&prefix.hidden) && prefix.completed.iter().all(valid_completed)
                })
                && value.previous.as_ref().zip(self.previous_rows).is_none_or(
                    |(previous, rows)| {
                        previous.shape() == [batch, sequence, rows, width]
                            && previous.element_type() == Some(TensorElementType::F32)
                    },
                );
        if !valid {
            return Err(Error::backend(
                "Inkling 2 pipeline values differ from the retained cut geometry",
            ));
        }
        Ok(())
    }

    pub(in crate::inkling2_loop) fn resume<T: Tensor>(
        &self,
        text: &Text,
        hidden: T,
        boundary: Inkling2PipelineBoundary<T>,
    ) -> Result<DecoderChunk<T>, Error> {
        self.validate(&hidden, &boundary)?;
        let mut chunk = text.begin_chunk(hidden)?;
        chunk.frame.completed = boundary.completed;
        chunk.prefix = boundary.prefix;
        chunk.previous = boundary.previous;
        chunk.next = self.next;
        Ok(chunk)
    }
}

impl ArchitectureBoundary for Inkling2PipelineBoundarySchema {
    type Boundary<T> = Inkling2PipelineBoundary<T>;
    const IDENTITY: &'static str = "inkling2_loop.decoder";

    fn primary_tensor_spec(&self) -> BoundaryTensorSpec {
        BoundaryTensorSpec::primary_activation(self.width)
    }

    fn auxiliary_tensor_specs(&self) -> Vec<BoundaryTensorSpec> {
        let residual = |role: String, dtype| {
            BoundaryTensorSpec::new(
                role,
                [Dim::Batch, Dim::Sequence, Dim::Fixed(self.width)],
                dtype,
            )
        };
        let mut specs = (0..self.completed)
            .map(|block| {
                residual(
                    format!("residual.normalized.{block}"),
                    BoundaryTensorDtype::Float32,
                )
            })
            .collect::<Vec<_>>();
        if let Some(completed) = self.prefix_completed {
            specs.push(residual(
                "loop.prefix.hidden".into(),
                BoundaryTensorDtype::Activation,
            ));
            specs.extend((0..completed).map(|block| {
                residual(
                    format!("loop.prefix.normalized.{block}"),
                    BoundaryTensorDtype::Float32,
                )
            }));
        }
        if let Some(rows) = self.previous_rows {
            specs.push(BoundaryTensorSpec::new(
                "loop.previous_pass",
                [
                    Dim::Batch,
                    Dim::Sequence,
                    Dim::Fixed(rows),
                    Dim::Fixed(self.width),
                ],
                BoundaryTensorDtype::Float32,
            ));
        }
        specs
    }

    fn encode<T>(
        &self,
        boundary: Self::Boundary<T>,
    ) -> Result<Vec<ArchitectureBoundaryValue<T>>, ArchitectureBoundaryError> {
        let specs = self.auxiliary_tensor_specs();
        if !self.matches(&boundary) {
            return Err(ArchitectureBoundaryError::Invalid {
                boundary: Self::IDENTITY,
                detail: format!("residual roles do not match cut before visit {}", self.next),
            });
        }
        let prefix = boundary
            .prefix
            .into_iter()
            .flat_map(|frame| std::iter::once(frame.hidden).chain(frame.completed));
        specs
            .into_iter()
            .zip(
                boundary
                    .completed
                    .into_iter()
                    .chain(prefix)
                    .chain(boundary.previous),
            )
            .map(|(spec, tensor)| ArchitectureBoundaryValue::new(spec.role(), tensor))
            .collect()
    }

    fn decode<T>(&self, tensors: Vec<T>) -> Result<Self::Boundary<T>, ArchitectureBoundaryError> {
        validate_boundary_tensor_count(self, &tensors)?;
        let mut tensors = tensors.into_iter();
        let completed = tensors.by_ref().take(self.completed).collect();
        let prefix = self.prefix_completed.map(|count| ResidualFrame {
            hidden: tensors.next().expect("validated loop prefix tensor"),
            completed: tensors.by_ref().take(count).collect(),
        });
        let previous = self.previous_rows.and_then(|_| tensors.next());
        Ok(Inkling2PipelineBoundary {
            completed,
            prefix,
            previous,
            next: self.next,
        })
    }
}
