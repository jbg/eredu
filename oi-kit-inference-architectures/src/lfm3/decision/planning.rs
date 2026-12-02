//! Resource geometry of the decoder and the input towers retained for a d1 task.

use oi_kit_inference_core::{
    residency::parameter_binding::WeightBinding, AutomaticMemoryWorkload, BackendFailure,
    BoundedResidencyRequirement,
};
use oi_kit_inference_runtime::{ComponentParameterGeometry, LayerWeightResidency};

use super::PreparedTextChoiceModel;
use crate::decision_task::DecisionMedia;

pub(crate) struct DecisionGeometry {
    decoder: ComponentParameterGeometry,
    vision: Option<ComponentParameterGeometry>,
    speech: Option<ComponentParameterGeometry>,
    activation_width: u64,
    vocabulary: u64,
    context: u64,
}

fn invalid(message: &'static str) -> BackendFailure {
    BackendFailure::from_error(std::io::Error::other(message))
}

impl PreparedTextChoiceModel {
    pub(crate) fn planning_geometry(
        &self,
        media: DecisionMedia,
        host_capacity: impl Fn(&[WeightBinding]) -> Result<u64, BackendFailure>,
    ) -> Result<DecisionGeometry, BackendFailure> {
        let parameters = self.decoder.parameters();
        let pinned = parameters
            .pinned_bindings()
            .values()
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        let decoder = ComponentParameterGeometry::new(
            parameters.invocations(),
            &pinned,
            parameters.unit_bindings(),
            &host_capacity,
        )?;
        let vision = if media.visual || media.audio {
            let vision = &self
                .vision
                .as_ref()
                .ok_or_else(|| invalid("decision model has no visual encoder"))?
                .vision;
            Some(ComponentParameterGeometry::new(
                vision.invocations(),
                &[],
                vision.unit_bindings(),
                &host_capacity,
            )?)
        } else {
            None
        };
        let speech = if media.audio {
            let (invocations, units) = self
                .audio
                .as_ref()
                .ok_or_else(|| invalid("decision model has no speech encoder"))?
                .encoder
                .unit_parameters();
            Some(ComponentParameterGeometry::new(
                invocations,
                &[],
                units,
                host_capacity,
            )?)
        } else {
            None
        };
        Ok(DecisionGeometry {
            decoder,
            vision,
            speech,
            activation_width: self
                .decoder
                .args()
                .hidden_size
                .max(self.decoder.args().dense_intermediate_size)
                as u64,
            context: self.preparation.context as u64,
            vocabulary: self.preparation.vocab as u64,
        })
    }
}

impl DecisionGeometry {
    pub(crate) fn requirements(
        &self,
        residency: LayerWeightResidency,
    ) -> Result<(BoundedResidencyRequirement, u64), BackendFailure> {
        let mut device = 0u64;
        let mut host = 0u64;
        let mut depth = 0;
        for component in std::iter::once(&self.decoder)
            .chain(&self.vision)
            .chain(&self.speech)
        {
            let (d, h) = component.budget(residency)?;
            device = device
                .checked_add(d)
                .ok_or_else(|| invalid("decision device capacity overflow"))?;
            host = host
                .checked_add(h)
                .ok_or_else(|| invalid("decision host capacity overflow"))?;
            depth = depth.max(residency.device_depth(component.unit_count()));
        }
        let pinned = self.decoder.pinned_bytes();
        Ok((
            BoundedResidencyRequirement {
                static_bytes: pinned,
                window_bytes: device - pinned,
                required_bytes: device,
                depth,
            },
            host,
        ))
    }

    /// The F32 decoder processes every packed position at hidden and feed-forward widths
    /// and publishes at least one vocabulary row.
    /// Input towers and readout run in separate phases. Additional slots, intermediate
    /// activations, conversion buffers and allocator overhead have no known upper bound.
    pub(crate) fn workload_bytes(
        &self,
        workload: AutomaticMemoryWorkload,
    ) -> Result<u64, BackendFailure> {
        let positions = workload.input.model_positions;
        if positions > self.context {
            return Err(invalid(
                "decision workload exceeds the packed-row context length",
            ));
        }
        positions
            .checked_mul(self.activation_width)
            .map(|scalars| scalars.max(self.vocabulary))
            .and_then(|scalars| scalars.checked_mul(4))
            .map(|bytes| bytes.max(workload.input.media_execution_workspace_bytes()))
            .and_then(|bytes| bytes.checked_mul(workload.batch_size))
            .ok_or_else(|| invalid("decision workload byte count overflow"))
    }

    #[cfg(feature = "image")]
    pub(crate) fn component_policies(
        &self,
        residency: LayerWeightResidency,
    ) -> Result<[LayerWeightResidency; 3], BackendFailure> {
        let (device, host) = self.requirements(residency)?;
        let limits = residency.offload().map_err(BackendFailure::from_error)?;
        if limits
            .device_budget_bytes()
            .is_some_and(|budget| device.required_bytes > budget)
            || limits
                .host_budget_bytes()
                .is_some_and(|budget| host > budget)
        {
            return Err(invalid(
                "decision component windows exceed the shared weight budget",
            ));
        }
        let mut policies = [residency; 3];
        for (policy, component) in policies.iter_mut().zip([
            Some(&self.decoder),
            self.vision.as_ref(),
            self.speech.as_ref(),
        ]) {
            if let Some(component) = component {
                let (device, host) = component.budget(residency)?;
                *policy = residency
                    .with_component_budgets(device, Some(host))
                    .map_err(BackendFailure::from_error)?;
            }
        }
        Ok(policies)
    }
}
