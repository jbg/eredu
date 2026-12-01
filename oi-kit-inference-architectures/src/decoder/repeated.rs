//! Portable lowering of shared-weight stacks to logical decoder invocations.
//!
//! Checkpoint recipes retain the single physical source of each repeated weight.
//! Logical invocations retain independent state while declared canonical owners
//! determine residency, pipeline replicas and materialization.

use oi_kit_inference_checkpoint::{recipe::DerivedWeightRecipe, store::TensorSelection};
use oi_kit_inference_core::{AttentionPolicy, LayerSchedule};
use std::{collections::BTreeMap, ops::Range};

/// One execution and state index, with an independent checkpoint block identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DecoderVisit {
    pub logical_block: usize,
    pub physical_block: usize,
    pub parameter_owner: usize,
    /// Zero-based pass inside the repeated range.
    pub pass: Option<usize>,
}

/// A contiguous range of physical blocks repeated between a prefix and suffix.
#[derive(Clone, Debug)]
pub(crate) struct RepeatedDecoderSchedule {
    physical_count: usize,
    repeated: Range<usize>,
    passes: usize,
    repeated_end: usize,
    logical_count: usize,
}

impl RepeatedDecoderSchedule {
    pub fn new(
        physical_count: usize,
        repeated: Range<usize>,
        passes: usize,
    ) -> Result<Self, String> {
        if repeated.is_empty() || repeated.end > physical_count || passes == 0 {
            return Err("invalid repeated decoder range or pass count".into());
        }
        let (extra, logical_count) = repeated
            .len()
            .checked_mul(passes - 1)
            .and_then(|extra| {
                physical_count
                    .checked_add(extra)
                    .map(|depth| (extra, depth))
            })
            .filter(|&(_, depth)| depth <= i32::MAX as usize)
            .ok_or("invalid repeated decoder depth")?;
        Ok(Self {
            physical_count,
            repeated_end: repeated.end + extra,
            repeated,
            passes,
            logical_count,
        })
    }

    pub fn physical_count(&self) -> usize {
        self.physical_count
    }

    pub fn pass_count(&self) -> usize {
        self.passes
    }

    pub fn logical_count(&self) -> usize {
        self.logical_count
    }

    pub fn repeated_range(&self) -> Range<usize> {
        self.repeated.clone()
    }

    pub fn visit(&self, logical_block: usize) -> Option<DecoderVisit> {
        if logical_block >= self.logical_count {
            return None;
        }
        let Some(offset) = logical_block
            .checked_sub(self.repeated.start)
            .filter(|_| logical_block < self.repeated_end)
        else {
            let extra = self.repeated_end - self.repeated.end;
            return Some(DecoderVisit {
                logical_block,
                physical_block: if logical_block < self.repeated.start {
                    logical_block
                } else {
                    logical_block - extra
                },
                parameter_owner: logical_block,
                pass: None,
            });
        };
        let physical_block = self.repeated.start + offset % self.repeated.len();
        Some(DecoderVisit {
            logical_block,
            physical_block,
            parameter_owner: physical_block,
            pass: Some(offset / self.repeated.len()),
        })
    }

    pub fn visits(&self) -> impl ExactSizeIterator<Item = DecoderVisit> + '_ {
        (0..self.logical_count).map(|index| self.visit(index).expect("validated visit index"))
    }

    pub fn attention_schedule(
        &self,
        physical: &LayerSchedule<AttentionPolicy>,
    ) -> Result<LayerSchedule<AttentionPolicy>, String> {
        if physical.len() != self.physical_count {
            return Err("attention schedule must describe the physical decoder blocks".into());
        }
        LayerSchedule::new(
            self.logical_count,
            self.visits()
                .map(|visit| {
                    *physical
                        .get(visit.physical_block)
                        .expect("validated physical attention index")
                })
                .collect(),
        )
        .map_err(|e| e.to_string())
    }
}

/// Exact recipes for canonical block owners, including normalization between passes.
/// Self aliases keep shared originals in the executable catalog when another
/// invocation consumes them through a recipe.
pub fn recipes(
    parameters: &oi_kit_inference_runtime::ArchitectureParameterDescription,
) -> BTreeMap<String, DerivedWeightRecipe> {
    let mut result = BTreeMap::new();
    if parameters.invocations().logical_addresses().len()
        == parameters.invocations().storage_layout().len()
    {
        return result;
    }
    for group in parameters.groups() {
        if !matches!(
            group.owner(),
            oi_kit_inference_runtime::ParameterGroupOwner::ExecutionUnit { .. }
        ) {
            continue;
        }
        for member in group.members() {
            let source = member.alias_of().map_or(member.target(), |id| id.as_str());
            result.insert(
                member.target().to_owned(),
                DerivedWeightRecipe::source(source, TensorSelection::Full),
            );
            // Keep each shared original visible when an inter-pass normalization aliases it.
            if member.alias_of().is_some() {
                result.insert(
                    source.to_owned(),
                    DerivedWeightRecipe::source(source, TensorSelection::Full),
                );
            }
        }
    }
    result
}
