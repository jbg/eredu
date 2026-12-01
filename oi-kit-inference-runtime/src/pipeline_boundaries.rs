//! Logical wire geometry for selected pipeline edges.
use std::collections::BTreeMap;

use crate::{BoundaryWireSchema, ExecutionGraph, ExecutionUnitLayout};

/// Sequence bound for an encoder continuation or learned-context edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineSequenceExtent {
    /// Uses the admitted decoder invocation length.
    Decoder,
    /// Uses an architecture-declared fixed maximum encoder length.
    Fixed(i32),
    /// Expands the admitted decoder length by an exact patch/merge factor.
    DecoderMultiple(i32),
}
impl PipelineSequenceExtent {
    fn resolve(self, decoder: i32) -> Result<i32, String> {
        let result = match self {
            Self::Decoder => Some(decoder),
            Self::Fixed(value) => Some(value),
            Self::DecoderMultiple(factor) => decoder.checked_mul(factor),
        };
        result
            .filter(|value| *value > 0)
            .ok_or_else(|| "pipeline boundary sequence extent is invalid or overflows i32".into())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Schemas {
    Fixed(BoundaryWireSchema, PipelineSequenceExtent),
    AfterUnits(Vec<(BoundaryWireSchema, PipelineSequenceExtent)>),
}

/// Exact schema for one semantic edge, including source-unit-dependent context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineBoundary {
    schemas: Schemas,
}
impl PipelineBoundary {
    /// Declares one unchanged schema for every owner of this edge.
    pub fn fixed(schema: BoundaryWireSchema, sequence: PipelineSequenceExtent) -> Self {
        Self {
            schemas: Schemas::Fixed(schema, sequence),
        }
    }
    /// Declares the context after each source unit, in architecture order.
    /// The final unit may be omitted when only interior cuts are needed.
    /// This retains changing encoder widths and accumulated learned context.
    pub fn after_units(
        schemas: Vec<BoundaryWireSchema>,
        sequence: PipelineSequenceExtent,
    ) -> Result<Self, String> {
        Self::after_unit_geometry(
            schemas
                .into_iter()
                .map(|schema| (schema, sequence))
                .collect(),
        )
    }

    /// Declares each source unit's schema and sequence bound together. Patch
    /// pyramids can change both frame rate and activation width at a cut.
    pub fn after_unit_geometry(
        geometry: Vec<(BoundaryWireSchema, PipelineSequenceExtent)>,
    ) -> Result<Self, String> {
        if geometry.is_empty() {
            return Err("pipeline boundary has no source-unit schemas".into());
        }
        Ok(Self {
            schemas: Schemas::AfterUnits(geometry),
        })
    }
}

/// Family-independent transport declarations keyed by source/destination group.
/// Covers decoder and encoder continuations as well as cross-group edges.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PipelineBoundaries {
    edges: BTreeMap<(usize, usize), PipelineBoundary>,
}
impl PipelineBoundaries {
    /// Adds one exact semantic edge without assuming any canonical group order.
    pub fn with_boundary(
        mut self,
        source_group: usize,
        destination_group: usize,
        boundary: PipelineBoundary,
    ) -> Result<Self, String> {
        match &boundary.schemas {
            Schemas::Fixed(_, sequence) => {
                sequence.resolve(1)?;
            }
            Schemas::AfterUnits(geometry) => {
                for (_, sequence) in geometry {
                    sequence.resolve(1)?;
                }
            }
        }
        if source_group != destination_group && matches!(boundary.schemas, Schemas::AfterUnits(_)) {
            return Err("source-unit schemas require an intra-group continuation".into());
        }
        if self
            .edges
            .insert((source_group, destination_group), boundary)
            .is_some()
        {
            return Err("pipeline boundary edge was declared twice".into());
        }
        Ok(self)
    }

    pub(crate) fn validate(
        &self,
        graph: &ExecutionGraph,
        units: &ExecutionUnitLayout,
    ) -> Result<(), String> {
        for (&(source, destination), boundary) in &self.edges {
            if source >= graph.groups().len()
                || destination >= graph.groups().len()
                || (source != destination
                    && !graph
                        .dependencies(destination)
                        .is_some_and(|values| values.contains(&source)))
            {
                return Err("pipeline boundary does not name an execution-graph edge".into());
            }
            let count = units
                .group_range(source)
                .ok_or("composite source has no unit range")?
                .len();
            if count == 0
                || matches!(&boundary.schemas, Schemas::AfterUnits(schemas) if schemas.len() != count && schemas.len().checked_add(1) != Some(count))
            {
                return Err("pipeline boundary schemas differ from source-unit geometry".into());
            }
        }
        Ok(())
    }

    /// Resolves the schema at the producer’s exclusive group-local invocation frontier.
    pub fn resolve(
        &self,
        source_group: usize,
        destination_group: usize,
        source_unit_end: usize,
        maximum_decoder_sequence: i32,
    ) -> Result<Option<(&BoundaryWireSchema, i32)>, String> {
        let Some(boundary) = self.edges.get(&(source_group, destination_group)) else {
            return Ok(None);
        };
        let (schema, sequence) = match &boundary.schemas {
            Schemas::Fixed(schema, sequence) => (schema, sequence),
            Schemas::AfterUnits(schemas) => {
                let (schema, sequence) = source_unit_end
                    .checked_sub(1)
                    .and_then(|index| schemas.get(index))
                    .ok_or("pipeline boundary has no schema at the producer frontier")?;
                (schema, sequence)
            }
        };
        Ok(Some((schema, sequence.resolve(maximum_decoder_sequence)?)))
    }
}
