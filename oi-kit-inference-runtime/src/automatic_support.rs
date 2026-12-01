//! Portable resource sizing and telemetry for automatic execution planning.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use oi_kit_inference_core::{
    residency::{MemoryTier, TransferDirection},
    BoundedResidencyRequirement, DurationSeconds, ResidencyTelemetry, TransferTelemetry,
};

use crate::{
    replicated_text_materialization_tasks, selected_materialization_task_bytes,
    LayerWeightResidency, ReplicatedTextContractError, ReplicatedTextParameterOwner,
    ResidencyReport, SelectedReplicatedTextRealization,
};

/// Sizes the initial reusable allocator cache from current available memory.
///
/// One thirty-second of available memory balances buffer reuse with admission
/// headroom; the 8 GiB ceiling bounds idle retention on large machines. Missing
/// observations retain the conservative 256 MiB fallback. There is no minimum:
/// memory-constrained processes can select a smaller cache, including zero.
/// Native adapters preserve smaller native defaults and explicit overrides.
pub fn default_allocator_cache_bytes(available_memory_bytes: Option<u64>) -> u64 {
    available_memory_bytes
        .map(|bytes| (bytes / 32).min(8 * 1024 * 1024 * 1024))
        .unwrap_or(256 * 1024 * 1024)
}

/// Applies portable sizing to an untouched native allocator, if supported.
pub fn initialize_allocator_defaults(
    native: Option<&dyn oi_kit_inference_core::capability::NativeAllocatorCacheDefaults>,
) -> Result<(), oi_kit_inference_core::BackendFailure> {
    if let Some(native) = native {
        if let Some(facts) = native.initial_cache_facts()? {
            native.apply_initial_cache_ceiling(default_allocator_cache_bytes(
                facts.available_memory_bytes,
            ))?;
        }
    }
    Ok(())
}

/// Invalid exact resource sizing for selected bounded execution.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BoundedResidencySizingError {
    /// The authoritative selected materialization contract is invalid.
    #[error(transparent)]
    Materialization(#[from] ReplicatedTextContractError),
    /// An exact byte or unit count cannot be represented.
    #[error("selected {0} overflowed")]
    ArithmeticOverflow(&'static str),
    /// An attached executable companion has no retained source/output extent.
    #[error("selected companion {0:?} has no byte geometry")]
    MissingCompanionGeometry(String),
    /// A selected physical output has no authoritative rank-local placement.
    #[error("selected parameter {0:?} has invalid or missing local geometry")]
    InvalidLocalGeometry(String),
    /// Exact byte extents must cover each declared execution unit once.
    #[error("execution layout has {expected} units but received {actual} byte extents")]
    InvalidUnitCount {
        /// Unit count retained by the architecture layout.
        expected: usize,
        /// Number of supplied physical payload extents.
        actual: usize,
    },
}

/// Immutable device-parameter payload for the retained invocation schedule.
/// Resident execution counts each selected physical owner once; bounded execution
/// counts distinct owners in each group-local invocation window. This excludes
/// static roles, conversions, loading scratch, activations and mutable state.
pub fn execution_unit_parameter_window_bytes(
    invocations: &crate::ExecutionUnitAddressMap,
    unit_bytes: &[u64],
    residency: LayerWeightResidency,
) -> Result<u64, BoundedResidencySizingError> {
    if residency.is_fully_resident() {
        validate_storage_extents(invocations, unit_bytes)?;
        return unit_bytes.iter().try_fold(0u64, |total, bytes| {
            total
                .checked_add(*bytes)
                .ok_or(BoundedResidencySizingError::ArithmeticOverflow(
                    "resident parameter bytes",
                ))
        });
    }
    execution_unit_window_bytes(
        invocations,
        unit_bytes,
        residency.device_depth(invocations.storage_layout().len()),
    )
}

fn validate_storage_extents(
    invocations: &crate::ExecutionUnitAddressMap,
    unit_bytes: &[u64],
) -> Result<(), BoundedResidencySizingError> {
    if invocations.storage_layout().len() != unit_bytes.len() {
        return Err(BoundedResidencySizingError::InvalidUnitCount {
            expected: invocations.storage_layout().len(),
            actual: unit_bytes.len(),
        });
    }
    Ok(())
}

/// Largest distinct physical payload in a bounded group-local invocation window.
pub(crate) fn execution_unit_window_bytes(
    invocations: &crate::ExecutionUnitAddressMap,
    unit_bytes: &[u64],
    depth: usize,
) -> Result<u64, BoundedResidencySizingError> {
    validate_storage_extents(invocations, unit_bytes)?;
    if depth == 0 {
        return Ok(0);
    }
    let mut largest = 0;
    // Storage owners never cross groups, so each group's counters start unused.
    let mut counts = vec![0usize; unit_bytes.len()];
    for group in 0..invocations.storage_layout().group_count() {
        let sequence = invocations
            .group_storage_ordinals(group)
            .expect("validated invocation group");
        let mut expired = sequence.clone();
        let mut total = 0u64;
        for (position, storage) in sequence.enumerate() {
            if position >= depth {
                let old = expired
                    .next()
                    .expect("preceding invocation in the same group");
                counts[old] -= 1;
                if counts[old] == 0 {
                    total -= unit_bytes[old];
                }
            }
            if counts[storage] == 0 {
                total = total.checked_add(unit_bytes[storage]).ok_or(
                    BoundedResidencySizingError::ArithmeticOverflow("execution resource window"),
                )?;
            }
            counts[storage] += 1;
            largest = largest.max(total);
        }
    }
    Ok(largest)
}

/// Computes the pinned bytes and largest group-local device window.
///
/// Excluded logical parameters belong to independent storage and contribute no
/// ordinary residency bytes. Missing unit indices retain their zero-byte
/// positions, while memory and time depend on the number of selected tasks,
/// rather than the largest unit index. No payload or native mechanism is used.
pub fn selected_text_bounded_requirement(
    selected: &SelectedReplicatedTextRealization,
    excluded: &BTreeSet<String>,
) -> Result<BoundedResidencyRequirement, BoundedResidencySizingError> {
    let mut tasks = replicated_text_materialization_tasks(selected)?;
    tasks.extend_from_slice(selected.auxiliary_materialization_tasks());
    let (ordinary, _, _, auxiliary, sequences) = separate_auxiliary_parameters(
        task_parameter_bytes(&tasks)?,
        &auxiliary_owners(&tasks),
        &BTreeSet::new(),
        excluded,
    )?;
    let mut requirement = bounded_requirement(ordinary, selected.residency(), excluded)?;
    let auxiliary = auxiliary.device_bytes(selected.residency()).ok_or(
        BoundedResidencySizingError::ArithmeticOverflow("auxiliary phase bytes"),
    )?;
    requirement.window_bytes = if selected.residency().is_fully_resident() {
        requirement.window_bytes.checked_add(auxiliary).ok_or(
            BoundedResidencySizingError::ArithmeticOverflow("resident auxiliary bytes"),
        )?
    } else {
        requirement.window_bytes.max(auxiliary)
    };
    requirement.window_bytes = requirement
        .window_bytes
        .checked_add(sequences.window(|count| selected.residency().device_depth(count))?)
        .ok_or(BoundedResidencySizingError::ArithmeticOverflow(
            "independent component windows",
        ))?;
    requirement.required_bytes = requirement
        .static_bytes
        .checked_add(requirement.window_bytes)
        .ok_or(BoundedResidencySizingError::ArithmeticOverflow(
            "combined bounded bytes",
        ))?;
    Ok(requirement)
}

/// Exact parameter totals for the selected executable tasks. Routed storage is
/// identified by task identity, independently of its ordinary residency policy.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SelectedParameterResources {
    /// All executable parameters, including independently acquired banks.
    pub parameter_bytes: u64,
    /// Pinned ordinary parameters, excluding separately paged auxiliary owners.
    pub pinned_bytes: u64,
    /// Largest ordinary unit or auxiliary shared-plus-sequential phase, excluding independently acquired banks.
    pub largest_unit_bytes: u64,
    /// Largest adjacent ordinary pair or auxiliary shared-plus-sequential phase.
    pub largest_adjacent_units_bytes: u64,
    /// All routed-bank parameters; shared feed-forward experts remain ordinary.
    pub expert_bytes: u64,
}

/// Projects an exact selected recipe through the ordinary or member-local
/// physical placement, using the same bounded source rewrite as materialization.
pub fn placed_source_recipe<C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized>(
    recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
    target: &str,
    source: &C,
    layout: Option<&crate::LocalModelLayout>,
    member_selected: bool,
) -> Result<oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe, String> {
    let bytes = recipe.infer(source).map_err(|e| e.to_string())?.byte_len();
    let binding = oi_kit_inference_core::residency::parameter_binding::WeightBinding::from_recipe(
        target,
        recipe.clone(),
        bytes,
    )
    .and_then(|binding| binding.with_logical_target(target))
    .map_err(|e| e.to_string())?;
    let bindings = if let Some(layout) = layout {
        if member_selected {
            crate::place_addressable_member_bindings(vec![binding], source, layout)
        } else {
            crate::place_weight_bindings(vec![binding], source, layout)
        }
        .map_err(|e| e.to_string())?
    } else {
        vec![binding]
    };
    Ok(bindings
        .into_iter()
        .next()
        .expect("one binding placement preserves cardinality")
        .into_source_recipe())
}

/// Sizes exact selected tasks without reading payloads or constructing modules.
/// Attached physical companions are counted once, whether they also occur as
/// standalone tasks. Transform tasks already include their generated companions.
pub fn selected_parameter_resources(
    tasks: &[crate::ReplicatedTextMaterializationTask],
    routed: &BTreeSet<String>,
    independently_acquired: &BTreeSet<String>,
) -> Result<SelectedParameterResources, BoundedResidencySizingError> {
    parameter_resources_with_auxiliary(
        task_parameter_bytes(tasks)?,
        tasks,
        routed,
        independently_acquired,
    )
}

/// Sizes a rank's owned physical outputs using the architecture's TP/EP layout.
/// Replicated outputs retain their full extent; packed weights and companions
/// use their own physical shapes. No global-total division is involved.
pub fn selected_parameter_resources_for_layout(
    tasks: &[crate::ReplicatedTextMaterializationTask],
    layout: &crate::LocalModelLayout,
    owned: &BTreeSet<String>,
    routed: &BTreeSet<String>,
    independently_acquired: &BTreeSet<String>,
) -> Result<SelectedParameterResources, BoundedResidencySizingError> {
    use BoundedResidencySizingError::InvalidLocalGeometry;
    let names = tasks
        .iter()
        .map(|task| task.name())
        .collect::<BTreeSet<_>>();
    let mut parameters = Vec::new();
    for task in tasks {
        let target = std::iter::once(task.name())
            .chain(task.aliases().iter().map(String::as_str))
            .find(|name| layout.contains(name))
            .ok_or_else(|| InvalidLocalGeometry(task.name().into()))?;
        if !owned.contains(target) {
            continue;
        }
        let placement = layout.tensor(target).expect("resolved target");
        let bytes = if task.lowering().transforms_payload() {
            let shape = task
                .logical_shape()
                .iter()
                .zip(placement.global_shape())
                .zip(placement.local_shape())
                .map(|((&logical, &global), &local)| {
                    logical
                        .checked_mul(local)
                        .filter(|_| global != 0)
                        .filter(|scaled| scaled % global == 0)
                        .map(|scaled| scaled / global)
                        .ok_or_else(|| InvalidLocalGeometry(target.into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if shape.len() != task.logical_shape().len() {
                return Err(InvalidLocalGeometry(target.into()));
            }
            let dtype = task
                .source_encoding()
                .scalar_dtype()
                .map(oi_kit_inference_checkpoint::recipe::RecipeDtype::from)
                .ok_or_else(|| InvalidLocalGeometry(target.into()))?;
            crate::selected_addressable_parameter_bytes(
                task,
                &oi_kit_inference_checkpoint::recipe::RecipeMetadata {
                    shape,
                    dtype,
                    byte_len: 0,
                },
            )
            .map_err(|_| InvalidLocalGeometry(target.into()))?
        } else {
            local_output_bytes(
                selected_materialization_task_bytes(task)?,
                placement,
                target,
            )?
        };
        parameters.push((task.name(), task.owner(), bytes));
        if task.lowering().transforms_payload() {
            continue;
        }
        for companion in task.output_companions() {
            if names.contains(companion.name()) {
                continue;
            }
            let bytes = companion_parameter_bytes(companion)?;
            let placement = layout
                .tensor(companion.name())
                .ok_or_else(|| InvalidLocalGeometry(companion.name().into()))?;
            if !owned.contains(companion.name()) {
                return Err(InvalidLocalGeometry(companion.name().into()));
            }
            parameters.push((
                task.name(),
                task.owner(),
                local_output_bytes(bytes, placement, companion.name())?,
            ));
        }
    }
    parameter_resources_with_auxiliary(parameters, tasks, routed, independently_acquired)
}

fn local_output_bytes(
    bytes: u64,
    placement: &crate::LocalTensorLayout,
    name: &str,
) -> Result<u64, BoundedResidencySizingError> {
    let invalid = || BoundedResidencySizingError::InvalidLocalGeometry(name.into());
    let elements = |shape: &[usize]| {
        shape
            .iter()
            .try_fold(1u128, |n, &d| n.checked_mul(d as u128))
            .ok_or_else(invalid)
    };
    let global = elements(placement.global_shape())?;
    let local = elements(placement.local_shape())?;
    let scaled = (bytes as u128).checked_mul(local).ok_or_else(invalid)?;
    if global == 0 || scaled % global != 0 {
        return Err(invalid());
    }
    u64::try_from(scaled / global).map_err(|_| invalid())
}

fn companion_parameter_bytes(
    companion: &crate::ReplicatedTextOutputCompanion,
) -> Result<u64, BoundedResidencySizingError> {
    if let Some(task) = companion.materialization_task() {
        Ok(selected_materialization_task_bytes(task)?)
    } else if let Some(output) = companion.derived_output() {
        Ok(output.byte_len())
    } else if let Some(source) = companion.catalog_source() {
        Ok(source.encoded_byte_len())
    } else {
        Err(BoundedResidencySizingError::MissingCompanionGeometry(
            companion.name().into(),
        ))
    }
}

type ParameterBytes<'a> = (&'a str, &'a ReplicatedTextParameterOwner, u64);

fn task_parameter_bytes(
    tasks: &[crate::ReplicatedTextMaterializationTask],
) -> Result<Vec<ParameterBytes<'_>>, BoundedResidencySizingError> {
    let names = tasks
        .iter()
        .map(|task| task.name())
        .collect::<BTreeSet<_>>();
    let mut parameters = Vec::new();
    for task in tasks {
        parameters.push((
            task.name(),
            task.owner(),
            selected_materialization_task_bytes(task)?,
        ));
        if task.lowering().transforms_payload() {
            continue;
        }
        for companion in task.output_companions() {
            if names.contains(companion.name()) {
                continue;
            }
            let bytes = companion_parameter_bytes(companion)?;
            // Atomic companions have the primary's execution owner and bank.
            parameters.push((task.name(), task.owner(), bytes));
        }
    }
    Ok(parameters)
}

fn auxiliary_owners(
    tasks: &[crate::ReplicatedTextMaterializationTask],
) -> BTreeMap<&str, &crate::AuxiliaryModuleResidency> {
    tasks
        .iter()
        .filter_map(|task| task.auxiliary_residency().map(|owner| (task.name(), owner)))
        .collect()
}

#[derive(Default)]
struct IndependentSequenceBytes<'a>(BTreeMap<&'a str, BTreeMap<usize, u64>>);

impl IndependentSequenceBytes<'_> {
    fn window(&self, depth: impl Fn(usize) -> usize) -> Result<u64, BoundedResidencySizingError> {
        use BoundedResidencySizingError::{ArithmeticOverflow, InvalidLocalGeometry};
        let add = |a: u64, b: u64| {
            a.checked_add(b)
                .ok_or(ArithmeticOverflow("independent component window"))
        };
        self.0.values().try_fold(0u64, |total, units| {
            if !units.keys().copied().eq(0..units.len()) {
                return Err(InvalidLocalGeometry(
                    "independent component units are not contiguous".into(),
                ));
            }
            let units = units.values().copied().collect::<Vec<_>>();
            let width = depth(units.len()).clamp(1, units.len());
            let mut largest = 0;
            for window in units.windows(width) {
                largest = largest.max(window.iter().copied().try_fold(0, add)?);
            }
            add(total, largest)
        })
    }
}

fn separate_auxiliary_parameters<'a>(
    parameters: Vec<ParameterBytes<'a>>,
    owners: &BTreeMap<&str, &'a crate::AuxiliaryModuleResidency>,
    routed: &BTreeSet<String>,
    independently_acquired: &BTreeSet<String>,
) -> Result<
    (
        Vec<ParameterBytes<'a>>,
        u64,
        u64,
        crate::AuxiliaryWeightRequirements,
        IndependentSequenceBytes<'a>,
    ),
    BoundedResidencySizingError,
> {
    use BoundedResidencySizingError::{ArithmeticOverflow, InvalidLocalGeometry};
    let mut ordinary = Vec::new();
    let mut modules = BTreeMap::new();
    let mut sequences = IndependentSequenceBytes::default();
    let mut total = 0u64;
    let mut experts = 0u64;
    for (name, owner, bytes) in parameters {
        let Some(auxiliary) = owners.get(name) else {
            ordinary.push((name, owner, bytes));
            continue;
        };
        total = total
            .checked_add(bytes)
            .ok_or(ArithmeticOverflow("auxiliary parameters"))?;
        if routed.contains(name) {
            experts = experts
                .checked_add(bytes)
                .ok_or(ArithmeticOverflow("auxiliary experts"))?;
        }
        if independently_acquired.contains(name) {
            continue;
        }
        if let Some((sequence, ordinal)) = auxiliary.sequence_unit() {
            let size = sequences
                .0
                .entry(sequence)
                .or_default()
                .entry(ordinal)
                .or_default();
            *size = size
                .checked_add(bytes)
                .ok_or(ArithmeticOverflow("independent component unit"))?;
            continue;
        }
        let (shared, size) = modules
            .entry(auxiliary.module())
            .or_insert((auxiliary.shared(), 0u64));
        if *shared != auxiliary.shared() {
            return Err(InvalidLocalGeometry(format!(
                "conflicting auxiliary module roles for {name}"
            )));
        }
        *size = size
            .checked_add(bytes)
            .ok_or(ArithmeticOverflow("auxiliary module"))?;
    }
    let mut requirements = crate::AuxiliaryWeightRequirements::default();
    for (shared, bytes) in modules.into_values() {
        requirements = requirements
            .checked_add_module(bytes, 0, shared)
            .ok_or(ArithmeticOverflow("auxiliary phase"))?;
    }
    Ok((ordinary, total, experts, requirements, sequences))
}

fn parameter_resources_with_auxiliary(
    parameters: Vec<ParameterBytes<'_>>,
    tasks: &[crate::ReplicatedTextMaterializationTask],
    routed: &BTreeSet<String>,
    independently_acquired: &BTreeSet<String>,
) -> Result<SelectedParameterResources, BoundedResidencySizingError> {
    use BoundedResidencySizingError::ArithmeticOverflow;
    let (ordinary, total, experts, auxiliary, sequences) = separate_auxiliary_parameters(
        parameters,
        &auxiliary_owners(tasks),
        routed,
        independently_acquired,
    )?;
    let mut result = parameter_resources(ordinary, routed, independently_acquired)?;
    result.parameter_bytes = result
        .parameter_bytes
        .checked_add(total)
        .ok_or(ArithmeticOverflow("all parameter bytes"))?;
    result.expert_bytes = result
        .expert_bytes
        .checked_add(experts)
        .ok_or(ArithmeticOverflow("all expert bytes"))?;
    let peak = auxiliary
        .device_bytes(LayerWeightResidency::LayerwiseHost(Default::default()))
        .ok_or(ArithmeticOverflow("auxiliary peak bytes"))?;
    result.largest_unit_bytes = result.largest_unit_bytes.max(peak);
    // Auxiliary invocations have one sequential owner; the shared owner remains
    // live across it. They do not use the ordinary adjacent-unit lookahead.
    result.largest_adjacent_units_bytes = result.largest_adjacent_units_bytes.max(peak);
    result.largest_unit_bytes = result
        .largest_unit_bytes
        .checked_add(sequences.window(|_| 1)?)
        .ok_or(ArithmeticOverflow("separate component peak"))?;
    result.largest_adjacent_units_bytes = result
        .largest_adjacent_units_bytes
        .checked_add(sequences.window(|_| 2)?)
        .ok_or(ArithmeticOverflow("separate component adjacent units"))?;
    Ok(result)
}

fn parameter_resources<'a>(
    parameters: impl IntoIterator<Item = (&'a str, &'a ReplicatedTextParameterOwner, u64)>,
    routed: &BTreeSet<String>,
    independently_acquired: &BTreeSet<String>,
) -> Result<SelectedParameterResources, BoundedResidencySizingError> {
    use BoundedResidencySizingError::ArithmeticOverflow;
    let add = |total: &mut u64, bytes| -> Result<(), BoundedResidencySizingError> {
        *total = total
            .checked_add(bytes)
            .ok_or(ArithmeticOverflow("selected parameter bytes"))?;
        Ok(())
    };
    let mut result = SelectedParameterResources {
        parameter_bytes: 0,
        pinned_bytes: 0,
        largest_unit_bytes: 0,
        largest_adjacent_units_bytes: 0,
        expert_bytes: 0,
    };
    let mut groups = BTreeMap::<&str, BTreeMap<usize, u64>>::new();
    for (name, owner, bytes) in parameters {
        add(&mut result.parameter_bytes, bytes)?;
        if routed.contains(name) {
            add(&mut result.expert_bytes, bytes)?;
        }
        if independently_acquired.contains(name) {
            continue;
        }
        match owner {
            ReplicatedTextParameterOwner::StaticRole(_)
            | ReplicatedTextParameterOwner::StaticUnitConsumers { .. } => {
                add(&mut result.pinned_bytes, bytes)?
            }
            ReplicatedTextParameterOwner::ExecutionUnit { group, unit } => {
                add(
                    groups.entry(group).or_default().entry(*unit).or_default(),
                    bytes,
                )?;
            }
        }
    }
    for units in groups.values() {
        for (&unit, &bytes) in units {
            result.largest_unit_bytes = result.largest_unit_bytes.max(bytes);
            let next = unit
                .checked_add(1)
                .and_then(|next| units.get(&next))
                .copied()
                .unwrap_or(0);
            let pair = bytes
                .checked_add(next)
                .ok_or(ArithmeticOverflow("adjacent execution-unit bytes"))?;
            result.largest_adjacent_units_bytes = result.largest_adjacent_units_bytes.max(pair);
        }
    }
    Ok(result)
}

fn bounded_requirement<'a>(
    parameters: impl IntoIterator<Item = ParameterBytes<'a>>,
    residency: LayerWeightResidency,
    excluded: &BTreeSet<String>,
) -> Result<BoundedResidencyRequirement, BoundedResidencySizingError> {
    use BoundedResidencySizingError::ArithmeticOverflow;

    let mut static_bytes = 0u64;
    let mut groups = BTreeMap::<&str, BTreeMap<usize, u64>>::new();
    for (name, owner, bytes) in parameters {
        if excluded.contains(name) {
            continue;
        }
        match owner {
            ReplicatedTextParameterOwner::StaticRole(_)
            | ReplicatedTextParameterOwner::StaticUnitConsumers { .. } => {
                static_bytes = static_bytes
                    .checked_add(bytes)
                    .ok_or(ArithmeticOverflow("static parameter bytes"))?;
            }
            ReplicatedTextParameterOwner::ExecutionUnit { group, unit } => {
                let total = groups.entry(group).or_default().entry(*unit).or_default();
                *total = total
                    .checked_add(bytes)
                    .ok_or(ArithmeticOverflow("execution-unit bytes"))?;
            }
        }
    }
    let unit_count = groups.values().try_fold(0usize, |total, units| {
        let count = units
            .last_key_value()
            .map_or(Some(0), |(unit, _)| unit.checked_add(1))
            .ok_or(ArithmeticOverflow("execution-group unit count"))?;
        total
            .checked_add(count)
            .ok_or(ArithmeticOverflow("execution unit count"))
    })?;
    let depth = residency.device_depth(unit_count);
    let mut window_bytes = 0u64;
    if residency.is_fully_resident() {
        for bytes in groups.values().flat_map(|units| units.values()) {
            window_bytes = window_bytes
                .checked_add(*bytes)
                .ok_or(ArithmeticOverflow("resident execution-group bytes"))?;
        }
    } else if depth != 0 {
        for units in groups.values() {
            let mut window = VecDeque::<(usize, u64)>::new();
            let mut current = 0u64;
            for (&unit, &bytes) in units {
                while window
                    .front()
                    .is_some_and(|(first, _)| unit - first >= depth)
                {
                    let (_, expired) = window.pop_front().expect("window is nonempty");
                    current -= expired;
                }
                current = current
                    .checked_add(bytes)
                    .ok_or(ArithmeticOverflow("device-window bytes"))?;
                window.push_back((unit, bytes));
                window_bytes = window_bytes.max(current);
            }
        }
    }
    let required_bytes = static_bytes
        .checked_add(window_bytes)
        .ok_or(ArithmeticOverflow("bounded-residency bytes"))?;
    Ok(BoundedResidencyRequirement {
        static_bytes,
        window_bytes,
        required_bytes,
        depth,
    })
}

/// Projects a neutral residency snapshot into its stable telemetry document.
pub fn residency_telemetry(report: &ResidencyReport) -> ResidencyTelemetry {
    let offload = report.offload();
    let planned = offload.planned_bytes();
    let current = offload.resident_bytes();
    let peak = offload.peak_resident_bytes();
    let transfers = TransferDirection::ALL
        .into_iter()
        .map(|direction| {
            let metrics = offload.transfer(direction);
            TransferTelemetry {
                direction: match direction {
                    TransferDirection::DeviceToHost => "device_to_host",
                    TransferDirection::DeviceToDisk => "device_to_disk",
                    TransferDirection::HostToDevice => "host_to_device",
                    TransferDirection::HostToDisk => "host_to_disk",
                    TransferDirection::DiskToDevice => "disk_to_device",
                    TransferDirection::DiskToHost => "disk_to_host",
                }
                .into(),
                count: metrics.count(),
                bytes: metrics.bytes(),
                seconds: DurationSeconds(metrics.duration().as_secs_f64()),
            }
        })
        .collect();
    ResidencyTelemetry {
        parameter_conversion_retention: offload.parameter_conversion_retention().clone(),
        planned_disk_bytes: planned.get(MemoryTier::Disk),
        planned_host_bytes: planned.get(MemoryTier::Host),
        planned_device_bytes: planned.get(MemoryTier::Device),
        current_host_bytes: current.get(MemoryTier::Host),
        current_device_bytes: current.get(MemoryTier::Device),
        current_device_parameter_conversion_bytes: oi_kit_inference_core::Observed::exact(
            report.device_parameter_conversion_bytes(),
            "residency conversion allocation payload",
        ),
        total_current_device_parameter_bytes: current
            .get(MemoryTier::Device)
            .checked_add(report.device_parameter_conversion_bytes())
            .map_or_else(
                || {
                    oi_kit_inference_core::Observed::unavailable(
                        "device parameter payload total overflowed",
                    )
                },
                |bytes| {
                    oi_kit_inference_core::Observed::exact(
                        bytes,
                        "original parameter ledger plus conversion allocation payload",
                    )
                },
            ),
        peak_host_bytes: peak.get(MemoryTier::Host),
        peak_device_bytes: peak.get(MemoryTier::Device),
        transfers,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn allocator_cache_scales_with_available_memory_and_caps_idle_retention() {
        use super::default_allocator_cache_bytes;
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_allocator_cache_bytes(Some(0)), 0);
        assert_eq!(
            default_allocator_cache_bytes(Some(4 * GIB)),
            128 * 1024 * 1024
        );
        assert_eq!(default_allocator_cache_bytes(Some(32 * GIB)), GIB);
        assert_eq!(default_allocator_cache_bytes(Some(64 * GIB)), 2 * GIB);
        assert_eq!(default_allocator_cache_bytes(Some(256 * GIB)), 8 * GIB);
        assert_eq!(default_allocator_cache_bytes(Some(u64::MAX)), 8 * GIB);
        assert_eq!(default_allocator_cache_bytes(None), 256 * 1024 * 1024);
    }
    use super::*;
    use oi_kit_inference_core::residency::{OffloadConfig, OffloadTelemetry, TierByteTotals};

    fn unit(group: &str, unit: usize) -> ReplicatedTextParameterOwner {
        ReplicatedTextParameterOwner::ExecutionUnit {
            group: group.into(),
            unit,
        }
    }

    fn host(depth: usize) -> LayerWeightResidency {
        LayerWeightResidency::LayerwiseHost(crate::LayerwiseLoadOptions::new(
            OffloadConfig::new(None, None, depth).unwrap(),
        ))
    }

    #[test]
    fn shared_unit_consumers_charge_one_pinned_copy_per_selected_partition() {
        let pinned = ReplicatedTextParameterOwner::StaticUnitConsumers {
            role: "projector".into(),
            consumers: vec![("vision".into(), 0), ("vision".into(), 1)],
        };
        let first = unit("vision", 0);
        let second = unit("vision", 1);
        let resources = parameter_resources(
            [
                ("shared", &pinned, 17),
                ("first", &first, 11),
                ("second", &second, 13),
            ],
            &BTreeSet::new(),
            &BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(resources.parameter_bytes, 41);
        assert_eq!(resources.pinned_bytes, 17);
        assert_eq!(resources.largest_unit_bytes, 13);
        assert_eq!(resources.largest_adjacent_units_bytes, 24);
    }

    #[test]
    fn resources_keep_both_banks_shared_experts_and_sparse_windows() {
        let pinned = ReplicatedTextParameterOwner::StaticRole("embedding".into());
        let first = unit("text", 0);
        let second = unit("text", 1);
        let fourth = unit("text", 3);
        let parameters = [
            ("embedding", &pinned, 17),
            ("dense", &first, 11),
            ("attention", &second, 13),
            ("shared", &second, 7),
            ("values", &second, 64),
            ("feed_forward", &second, 100),
            ("later", &fourth, 40),
        ];
        let banks = BTreeSet::from(["values".into(), "feed_forward".into()]);
        let independent = parameter_resources(parameters, &banks, &banks).unwrap();
        assert_eq!(
            independent,
            SelectedParameterResources {
                parameter_bytes: 252,
                pinned_bytes: 17,
                largest_unit_bytes: 40,
                largest_adjacent_units_bytes: 40,
                expert_bytes: 164,
            }
        );
        let with_layer = parameter_resources(parameters, &banks, &BTreeSet::new()).unwrap();
        assert_eq!(with_layer.parameter_bytes, independent.parameter_bytes);
        assert_eq!(with_layer.expert_bytes, 164);
        assert_eq!(with_layer.largest_unit_bytes, 184);
        assert_eq!(with_layer.largest_adjacent_units_bytes, 195);
        assert!(parameter_resources(
            [("overflow", &pinned, u64::MAX), ("extra", &first, 1)],
            &banks,
            &banks
        )
        .is_err());
    }

    fn size(
        parameters: &[(&str, ReplicatedTextParameterOwner, u64)],
        residency: LayerWeightResidency,
        excluded: &BTreeSet<String>,
    ) -> Result<BoundedResidencyRequirement, BoundedResidencySizingError> {
        bounded_requirement(
            parameters
                .iter()
                .map(|(name, owner, bytes)| (*name, owner, *bytes)),
            residency,
            excluded,
        )
    }

    #[test]
    fn sizing_keeps_group_windows_and_excluded_parameters_exact() {
        let parameters = [
            (
                "embedding",
                ReplicatedTextParameterOwner::StaticRole("input".into()),
                7,
            ),
            ("a", unit("decoder", 0), 2),
            ("b", unit("decoder", 1), 3),
            ("c", unit("decoder", 1), 5),
            ("d", unit("decoder", 2), 11),
            ("e", unit("vision", 0), 13),
            ("f", unit("vision", 2), 17),
            ("bank", unit("decoder", usize::MAX), u64::MAX),
        ];
        let excluded = BTreeSet::from(["bank".into()]);
        let resident = size(&parameters, LayerWeightResidency::FullyResident, &excluded).unwrap();
        assert_eq!(resident.static_bytes, 7);
        assert_eq!(resident.window_bytes, 51);
        assert_eq!(resident.required_bytes, 58);
        assert_eq!(
            size(&parameters, host(2), &excluded).unwrap(),
            BoundedResidencyRequirement {
                static_bytes: 7,
                window_bytes: 19,
                required_bytes: 26,
                depth: 2,
            },
        );
        assert_eq!(
            size(&parameters, host(3), &excluded).unwrap().window_bytes,
            30
        );
        let streamed = LayerWeightResidency::DenseDiskStream(
            crate::DenseDiskStreamLoadOptions::new(1024, 2048, 5, 2).unwrap(),
        );
        assert_eq!(size(&parameters, streamed, &excluded).unwrap().depth, 2);
    }

    #[test]
    fn sparse_unit_indices_do_not_expand_all_intervening_positions() {
        let parameters = [
            ("a", unit("decoder", 0), 11),
            ("b", unit("decoder", usize::MAX - 1), 17),
        ];
        assert_eq!(
            size(&parameters, host(2), &BTreeSet::new())
                .unwrap()
                .window_bytes,
            17
        );
        assert_eq!(
            size(&parameters, host(usize::MAX), &BTreeSet::new())
                .unwrap()
                .window_bytes,
            28
        );
    }

    #[test]
    fn sparse_windows_equal_the_dense_geometry_for_every_small_occupancy() {
        for occupied in 0u16..256 {
            let bytes = (0..8)
                .map(|unit| {
                    if occupied & (1 << unit) == 0 {
                        0
                    } else {
                        unit as u64 + 1
                    }
                })
                .collect::<Vec<_>>();
            let parameters = bytes
                .iter()
                .enumerate()
                .filter(|(_, bytes)| **bytes != 0)
                .map(|(index, bytes)| ("weight", unit("decoder", index), *bytes))
                .collect::<Vec<_>>();
            for depth in 1..=10 {
                let expected = (0..bytes.len())
                    .map(|start| bytes[start..].iter().take(depth).sum::<u64>())
                    .max()
                    .unwrap_or(0);
                assert_eq!(
                    size(&parameters, host(depth), &BTreeSet::new())
                        .unwrap()
                        .window_bytes,
                    expected
                );
            }
        }
    }

    #[test]
    fn every_byte_and_unit_count_overflow_is_rejected() {
        use BoundedResidencySizingError::ArithmeticOverflow;
        let pinned = ReplicatedTextParameterOwner::StaticRole("input".into());
        for (parameters, expected) in [
            (
                vec![("a", pinned.clone(), u64::MAX), ("b", pinned.clone(), 1)],
                "static parameter bytes",
            ),
            (
                vec![("a", unit("g", 0), u64::MAX), ("b", unit("g", 0), 1)],
                "execution-unit bytes",
            ),
            (
                vec![("a", unit("g", 0), u64::MAX), ("b", unit("g", 1), 1)],
                "device-window bytes",
            ),
            (
                vec![("a", pinned, u64::MAX), ("b", unit("g", 0), 1)],
                "bounded-residency bytes",
            ),
            (
                vec![("a", unit("g", usize::MAX), 1)],
                "execution-group unit count",
            ),
            (
                vec![("a", unit("g", usize::MAX - 1), 1), ("b", unit("h", 0), 1)],
                "execution unit count",
            ),
        ] {
            assert_eq!(
                size(&parameters, host(2), &BTreeSet::new()),
                Err(ArithmeticOverflow(expected))
            );
        }
    }

    #[test]
    fn residency_projection_preserves_every_tier_and_ordered_transfer() {
        let mut source = OffloadTelemetry::default();
        source.set_planned_bytes(TierByteTotals::new(303, 202, 101));
        source.set_resident_bytes(MemoryTier::Host, 90);
        source.set_resident_bytes(MemoryTier::Host, 70);
        source.set_resident_bytes(MemoryTier::Device, 60);
        source.set_resident_bytes(MemoryTier::Device, 40);
        for (index, direction) in TransferDirection::ALL.into_iter().enumerate() {
            source.record_transfer(
                direction,
                10 + index as u64,
                std::time::Duration::from_millis(125),
            );
            source.record_transfer(direction, 20, std::time::Duration::from_millis(375));
        }
        let diagnostics = oi_kit_inference_checkpoint::store::WeightStoreDiagnostics {
            backend: oi_kit_inference_checkpoint::store::WeightStoreBackend::Memory,
            cache_hits: 0,
            cache_misses: 0,
            evictions: 0,
            currently_cached_shards: 0,
            touched_shard_paths: vec![],
            payload_shard_paths: vec![],
            physical_reads: 0,
            physical_read_bytes: 0,
            coalesced_group_hits: 0,
        };
        let report = ResidencyReport::new(true, source.snapshot(), vec![], vec![], diagnostics);
        assert_eq!(
            residency_telemetry(&report),
            ResidencyTelemetry {
                parameter_conversion_retention: oi_kit_inference_core::Observed::unavailable(
                    "parameter conversion retention groups were not reported",
                ),
                planned_disk_bytes: 101,
                planned_host_bytes: 202,
                planned_device_bytes: 303,
                current_host_bytes: 70,
                current_device_bytes: 40,
                current_device_parameter_conversion_bytes: oi_kit_inference_core::Observed::exact(
                    0,
                    "residency conversion allocation payload"
                ),
                total_current_device_parameter_bytes: oi_kit_inference_core::Observed::exact(
                    40,
                    "original parameter ledger plus conversion allocation payload"
                ),
                peak_host_bytes: 90,
                peak_device_bytes: 60,
                transfers: [
                    "device_to_host",
                    "device_to_disk",
                    "host_to_device",
                    "host_to_disk",
                    "disk_to_device",
                    "disk_to_host"
                ]
                .into_iter()
                .enumerate()
                .map(|(index, direction)| TransferTelemetry {
                    direction: direction.into(),
                    count: 2,
                    bytes: 30 + index as u64,
                    seconds: DurationSeconds(0.5),
                })
                .collect(),
            }
        );
        let partial =
            residency_telemetry(&report.clone().with_device_parameter_conversion_bytes(17));
        assert_eq!(partial.current_device_bytes, 40);
        assert_eq!(
            partial.current_device_parameter_conversion_bytes.value(),
            Some(&17)
        );
        assert_eq!(
            partial.total_current_device_parameter_bytes.value(),
            Some(&57)
        );
        let encoded = serde_json::to_value(&partial).unwrap();
        assert_eq!(
            serde_json::from_value::<ResidencyTelemetry>(encoded.clone()).unwrap(),
            partial
        );
        let mut old = encoded;
        for field in [
            "parameter_conversion_retention",
            "current_device_parameter_conversion_bytes",
            "total_current_device_parameter_bytes",
        ] {
            old.as_object_mut().unwrap().remove(field);
        }
        let old: ResidencyTelemetry = serde_json::from_value(old).unwrap();
        assert!(old.parameter_conversion_retention.value().is_none());
        assert!(old.total_current_device_parameter_bytes.value().is_none());
        let overflow =
            residency_telemetry(&report.with_device_parameter_conversion_bytes(u64::MAX));
        assert!(overflow
            .total_current_device_parameter_bytes
            .value()
            .is_none());
    }
}
