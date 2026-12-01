//! Typed Inkling component and runtime-state graphs.

use oi_kit_inference_core::LayerSchedule;
use oi_kit_inference_runtime::{
    ComponentDomain, ComponentGraph, ComponentGraphError, ComponentKind, ComponentResidencyClass,
    ComponentSpec, StateError, StateLayout, StateSegmentLifetime, StateSegmentSpec,
};

use super::ModelArgs;

/// Stable segment identity for the target decoder state.
pub const TARGET_STATE_SEGMENT: &str = "target";
/// Stable segment identity for checkpoint-embedded prediction state.
pub const PREDICTION_STATE_SEGMENT: &str = "prediction";

/// Builds the text/media/prediction graph from normalized family config.
pub fn component_graph(args: &ModelArgs) -> Result<ComponentGraph, ComponentGraphError> {
    let mut units = vec![ComponentSpec {
        id: "embedding".into(),
        kind: ComponentKind::StaticText,
        external_inputs: vec![ComponentDomain::TokenIds],
        dependencies: vec![],
        dependency_inputs: vec![],
        output: ComponentDomain::HiddenStates,
        residency: ComponentResidencyClass::Static,
    }];
    if args.audio_config.is_some() {
        units.push(ComponentSpec {
            id: "audio".into(),
            kind: ComponentKind::Audio,
            external_inputs: vec![ComponentDomain::AudioFeatures],
            dependencies: vec![],
            dependency_inputs: vec![],
            output: ComponentDomain::HiddenStates,
            residency: ComponentResidencyClass::Media,
        });
    }
    if args.vision_config.is_some() {
        units.push(ComponentSpec {
            id: "vision".into(),
            kind: ComponentKind::Vision,
            external_inputs: vec![ComponentDomain::PatchMatrix],
            dependencies: vec![],
            dependency_inputs: vec![],
            output: ComponentDomain::HiddenStates,
            residency: ComponentResidencyClass::Media,
        });
    }
    let media = args.audio_config.is_some() as usize + args.vision_config.is_some() as usize;
    units.push(ComponentSpec {
        id: "assembly".into(),
        kind: ComponentKind::Assembly,
        external_inputs: vec![],
        dependencies: std::iter::once("embedding".into())
            .chain(args.audio_config.is_some().then(|| "audio".into()))
            .chain(args.vision_config.is_some().then(|| "vision".into()))
            .collect(),
        dependency_inputs: vec![ComponentDomain::HiddenStates; media + 1],
        output: ComponentDomain::HiddenStates,
        residency: ComponentResidencyClass::Static,
    });
    let mut previous = "assembly".to_owned();
    for layer in 0..args.text_config.num_hidden_layers as usize {
        let id = format!("decoder.{layer}");
        units.push(ComponentSpec {
            id: id.clone(),
            kind: ComponentKind::Decoder,
            external_inputs: vec![],
            dependencies: vec![previous],
            dependency_inputs: vec![ComponentDomain::HiddenStates],
            output: ComponentDomain::HiddenStates,
            residency: ComponentResidencyClass::Decoder,
        });
        previous = id;
    }
    units.push(ComponentSpec {
        id: "output".into(),
        kind: ComponentKind::OutputProjection,
        external_inputs: vec![],
        dependencies: vec![previous.clone()],
        dependency_inputs: vec![ComponentDomain::HiddenStates],
        output: ComponentDomain::Logits,
        residency: ComponentResidencyClass::Static,
    });
    let mut outputs = vec!["output".to_owned()];
    if args
        .mtp_config
        .as_ref()
        .is_some_and(|config| config.num_nextn_predict_layers > 0)
    {
        units.push(ComponentSpec {
            id: "prediction".into(),
            kind: ComponentKind::Prediction,
            external_inputs: vec![ComponentDomain::TokenIds],
            dependencies: vec![previous],
            dependency_inputs: vec![ComponentDomain::HiddenStates],
            output: ComponentDomain::Logits,
            residency: ComponentResidencyClass::Draft,
        });
        outputs.push("prediction".into());
    }
    ComponentGraph::new(units, outputs)
}

/// Declares key/value state plus all four bounded convolution histories from
/// the same normalized layer schedule consumed by execution.
pub fn state_layout(args: &ModelArgs) -> Result<StateLayout, StateError> {
    let layers = args
        .common_layers()
        .iter()
        .map(|parameters| {
            parameters
                .state_policy()
                .map_err(|error| StateError::InvalidResidency(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    StateLayout::new(
        LayerSchedule::new(layers.len(), layers)
            .map_err(|error| StateError::InvalidResidency(error.to_string()))?,
    )
}

/// Declares rank-local text state from the per-layer geometries produced by
/// tensor-parallel placement.
pub fn parallel_state_layout(
    args: &ModelArgs,
    local_layers: &[super::TextArgs],
) -> Result<StateLayout, StateError> {
    if local_layers.len() != args.text_config.layer_schedule.len() {
        return Err(StateError::InvalidResidency(format!(
            "Inkling parallel state has {} local layers, expected {}",
            local_layers.len(),
            args.text_config.layer_schedule.len()
        )));
    }
    let policies = local_layers
        .iter()
        .enumerate()
        .map(|(layer, local)| {
            args.local_common(layer, local)
                .and_then(|parameters| parameters.state_policy())
                .map_err(|error| StateError::InvalidResidency(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    StateLayout::new(
        LayerSchedule::new(policies.len(), policies)
            .map_err(|error| StateError::InvalidResidency(error.to_string()))?,
    )
}

/// Declares the embedded predictor's KV and convolution state using the same
/// ordinary decoder-layer geometry as execution.
pub fn mtp_state_layout(args: &ModelArgs) -> Result<Option<StateLayout>, StateError> {
    if args.prediction().depths.is_empty() {
        return Ok(None);
    }
    let count = args.prediction().depths.len();
    let policies = args
        .prediction()
        .depths
        .iter()
        .map(|depth| {
            depth
                .common
                .state_policy()
                .map_err(|error| StateError::InvalidResidency(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let layers = LayerSchedule::new(policies.len(), policies)
        .map_err(|error| StateError::InvalidResidency(error.to_string()))?;
    StateLayout::segmented(
        layers,
        [StateSegmentSpec::new(
            PREDICTION_STATE_SEGMENT,
            0..count,
            StateSegmentLifetime::Persistent,
            -1,
        )?],
    )
    .map(Some)
}

/// Declares the complete target plus checkpoint-embedded prediction layout.
///
/// Both segments persist across accepted generation steps, but remain
/// independently identified so persistence and future lifecycle policy consume
/// architecture-owned boundaries rather than a flattened backend schedule.
pub fn composite_state_layout(
    target: &StateLayout,
    prediction: Option<&StateLayout>,
) -> Result<StateLayout, StateError> {
    let prediction_len = prediction.map_or(0, StateLayout::len);
    let total_len = target.len().checked_add(prediction_len).ok_or_else(|| {
        StateError::InvalidResidency("Inkling composite state layer count overflowed".into())
    })?;
    let layers = target
        .layers()
        .iter()
        .cloned()
        .chain(
            prediction
                .into_iter()
                .flat_map(|layout| layout.layers().iter().cloned()),
        )
        .collect::<Vec<_>>();
    let mut segments = vec![StateSegmentSpec::new(
        TARGET_STATE_SEGMENT,
        0..target.len(),
        StateSegmentLifetime::Persistent,
        0,
    )?];
    if prediction_len > 0 {
        segments.push(StateSegmentSpec::new(
            PREDICTION_STATE_SEGMENT,
            target.len()..total_len,
            StateSegmentLifetime::Persistent,
            -1,
        )?);
    }
    StateLayout::segmented(
        LayerSchedule::new(total_len, layers)
            .map_err(|error| StateError::InvalidResidency(error.to_string()))?,
        segments,
    )
}
