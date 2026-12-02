//! Backend-neutral semantic parameter sharding and rank-local layouts.
//!
//! Architectures describe physical checkpoint members in logical groups. An
//! execution backend may then realize the resulting placement without knowing
//! projection names, attention geometry, or other model-family semantics.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_nn::{LinearFormatSpec, ParameterMetadata};

/// Architecture-neutral information for one rank-local parallel model.
#[derive(Debug, Clone)]
pub struct ParallelModelInfo<T> {
    topology: T,
    effective_model_type: String,
    owned_tensors: Vec<String>,
    local_parameter_bytes: u64,
    global_parameter_bytes: u64,
    pinned_device_parameter_bytes: u64,
    maximum_device_parameter_bytes: u64,
}

impl<T> ParallelModelInfo<T> {
    /// Creates a complete rank-local parallel model summary.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        topology: T,
        effective_model_type: impl Into<String>,
        owned_tensors: Vec<String>,
        local_parameter_bytes: u64,
        global_parameter_bytes: u64,
        pinned_device_parameter_bytes: u64,
        maximum_device_parameter_bytes: u64,
    ) -> Self {
        Self {
            topology,
            effective_model_type: effective_model_type.into(),
            owned_tensors,
            local_parameter_bytes,
            global_parameter_bytes,
            pinned_device_parameter_bytes,
            maximum_device_parameter_bytes,
        }
    }

    /// Returns the backend's concrete topology value unchanged.
    pub fn topology(&self) -> T
    where
        T: Clone,
    {
        self.topology.clone()
    }

    /// Returns the parsed implementation or nested text-model type.
    pub fn effective_model_type(&self) -> &str {
        &self.effective_model_type
    }

    /// Returns exact checkpoint targets owned or replicated by this rank.
    pub fn owned_tensors(&self) -> &[String] {
        &self.owned_tensors
    }

    /// Returns planned rank-local parameter bytes across static and execution units.
    pub const fn local_parameter_bytes(&self) -> u64 {
        self.local_parameter_bytes
    }

    /// Returns the unsharded model parameter bytes represented by this checkpoint.
    pub const fn global_parameter_bytes(&self) -> u64 {
        self.global_parameter_bytes
    }

    /// Returns rank-local parameter bytes permanently pinned on the execution device.
    pub const fn pinned_device_parameter_bytes(&self) -> u64 {
        self.pinned_device_parameter_bytes
    }

    /// Returns the maximum planned rank-local parameter footprint on device.
    pub const fn maximum_device_parameter_bytes(&self) -> u64 {
        self.maximum_device_parameter_bytes
    }
}

/// Semantic role of a logical parameter group.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ParameterRole {
    /// Small or otherwise non-partitioned state.
    Replicated,
    /// Projection whose output features are rank-local.
    ColumnProjection,
    /// Projection whose input features are rank-local and whose output is reduced.
    RowProjection,
    /// Token embedding or output projection partitioned by vocabulary.
    Vocabulary,
    /// Query, key, or value heads.
    AttentionHeads,
    /// Dense feed-forward intermediate channels shared by input and output projections.
    FeedForwardIntermediate,
    /// Routed expert intermediate channels partitioned over the expert axis.
    ExpertIntermediate,
    /// Expert-parallel packed projections whose complete output rows are
    /// owned by tensor ranks, while every projection retains its full input.
    ExpertOutput,
    /// Always-on expert intermediate channels replicated over the expert axis.
    SharedExpertIntermediate,
    /// State-space, convolution, or recurrent channels.
    Channels,
    /// A fused tensor containing independently partitioned segments.
    Segmented,
}

/// Rank-local selection rule for one physical checkpoint tensor.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum MemberSharding {
    /// Materialize the complete member on every tensor-parallel rank.
    Replicated,
    /// Split an axis into equal contiguous shards.
    Equal {
        /// Source tensor axis to partition.
        axis: usize,
    },
    /// Split an axis into balanced, potentially uneven contiguous ranges.
    Balanced {
        /// Source tensor axis to partition.
        axis: usize,
    },
    /// Map the group's logical partition onto one physical tensor axis.
    Partitioned {
        /// Source tensor axis to partition.
        axis: usize,
    },
    /// Map shared logical units to physical chunks, retaining a short final chunk.
    PartitionedChunks {
        /// Physical source axis.
        axis: usize,
        /// Physical elements in each complete logical unit.
        chunk_size: usize,
    },
    /// Map the same group-level logical range into each supplied source segment.
    PartitionedSegments {
        /// Source tensor axis containing the fused segments.
        axis: usize,
        /// Ordered, non-overlapping physical source ranges.
        segments: Vec<Range<usize>>,
    },
    /// Apply shared logical chunks independently to each fused source segment.
    PartitionedChunkSegments {
        /// Physical source axis.
        axis: usize,
        /// Ordered, non-overlapping physical source ranges.
        segments: Vec<Range<usize>>,
        /// Elements per complete logical unit within each segment.
        chunk_size: usize,
    },
    /// Partition each supplied source range independently.
    Segmented {
        /// Source tensor axis containing the fused segments.
        axis: usize,
        /// Ordered, non-overlapping source ranges.
        segments: Vec<Range<usize>>,
    },
}

/// One physical tensor belonging to a logical parameter group.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ParameterMemberSpec {
    target: String,
    metadata: Option<ParameterMetadata>,
    logical: Option<(Vec<usize>, oi_kit_inference_nn::LogicalParameterRole)>,
    logical_linear_format: Option<LinearFormatSpec>,
    global_shape: Vec<usize>,
    sharding: MemberSharding,
}

impl ParameterMemberSpec {
    /// Creates a member with an exact pre-selection checkpoint shape.
    pub fn new(
        target: impl Into<String>,
        global_shape: impl Into<Vec<usize>>,
        sharding: MemberSharding,
    ) -> Self {
        Self {
            target: target.into(),
            metadata: None,
            logical: None,
            logical_linear_format: None,
            global_shape: global_shape.into(),
            sharding,
        }
    }

    /// Projects one logical construction declaration into an explicit placement rule.
    /// Encoding expansion remains separate and retains the construction metadata.
    pub fn from_logical_declaration(
        declaration: &oi_kit_inference_nn::LogicalParameterDeclaration<'_>,
        sharding: MemberSharding,
    ) -> Self {
        let mut member = Self::new(
            declaration.parameter.id.as_str(),
            declaration.shape.clone(),
            sharding,
        )
        .with_parameter_metadata(&ParameterMetadata::from_spec(
            declaration.parameter,
            declaration.parameter.trainable,
        ));
        member.logical = Some((declaration.shape.clone(), declaration.role));
        member.logical_linear_format = declaration.linear_format.cloned();
        member
    }

    /// Exact logical geometry retained before physical encoding expansion.
    /// Raw placement members and physical format companions have no logical slot.
    pub fn logical_shape(&self) -> Option<&[usize]> {
        self.logical.as_ref().map(|(shape, _)| shape.as_slice())
    }

    /// Neural meaning retained from the construction declaration.
    /// Encoding companions retain their separate typed companion role.
    pub fn logical_role(&self) -> Option<oi_kit_inference_nn::LogicalParameterRole> {
        self.logical.as_ref().map(|(_, role)| *role)
    }

    /// Complete construction-owned encoding, companion identities and row layout,
    /// retained independently of expanded physical axes.
    pub fn logical_linear_format(&self) -> Option<&LinearFormatSpec> {
        self.logical_linear_format.as_ref()
    }

    /// Retains complete construction metadata, including typed sharing and companion references.
    /// Group validation rejects metadata whose identity differs from the member target.
    pub fn with_parameter_metadata(mut self, metadata: &ParameterMetadata) -> Self {
        self.metadata = Some(metadata.clone());
        self
    }

    /// Construction metadata, when supplied by a logical declaration or storage extension.
    /// A raw placement member does not infer construction state or storage preferences.
    pub fn parameter_metadata(&self) -> Option<&ParameterMetadata> {
        self.metadata.as_ref()
    }

    /// Authoritative slot reused by this parameter, independently of invocation ownership.
    pub fn alias_of(&self) -> Option<&oi_kit_inference_nn::ParameterId> {
        self.metadata
            .as_ref()
            .and_then(|metadata| metadata.alias_of.as_ref())
    }

    fn metadata_mut(&mut self) -> Result<&mut ParameterMetadata, ParallelPlanError> {
        if let Some(ref mut metadata) = self.metadata {
            return Ok(metadata);
        }
        let spec = oi_kit_inference_nn::ParameterSpec::trainable(&self.target)
            .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
        Ok(self
            .metadata
            .insert(ParameterMetadata::from_spec(&spec, spec.trainable)))
    }

    fn with_shape(mut self, shape: Vec<usize>) -> Self {
        self.global_shape = shape;
        self
    }

    fn with_sharding(mut self, sharding: MemberSharding) -> Self {
        self.sharding = sharding;
        self
    }

    fn with_linear_row_layout(
        mut self,
        layout: oi_kit_inference_nn::LinearRowLayout,
    ) -> Result<Self, ParallelPlanError> {
        self.metadata_mut()?.linear_row_layout = layout;
        Ok(self)
    }

    /// Independent row-block origins of the primary encoded weight.
    pub fn linear_row_layout(&self) -> oi_kit_inference_nn::LinearRowLayout {
        self.metadata.as_ref().map_or(
            oi_kit_inference_nn::LinearRowLayout::Contiguous,
            |metadata| metadata.linear_row_layout,
        )
    }

    fn with_linear_companion(
        mut self,
        role: oi_kit_inference_nn::LinearCompanionRole,
        primary: &oi_kit_inference_nn::ParameterId,
    ) -> Result<Self, ParallelPlanError> {
        let metadata = self.metadata_mut()?;
        metadata.linear_companion = Some(role);
        metadata.linear_companion_of = Some(primary.clone());
        Ok(self)
    }

    /// Returns the rewritten checkpoint target.
    pub fn target(&self) -> &str {
        &self.target
    }

    /// Returns the complete source shape.
    pub fn global_shape(&self) -> &[usize] {
        &self.global_shape
    }

    /// Returns the requested rank-local selection.
    pub const fn sharding(&self) -> &MemberSharding {
        &self.sharding
    }

    /// Returns this member's encoded-linear companion role, when present.
    pub fn linear_companion(&self) -> Option<oi_kit_inference_nn::LinearCompanionRole> {
        self.metadata
            .as_ref()
            .and_then(|metadata| metadata.linear_companion)
    }

    /// Returns the typed identity of the primary linear weight owning this companion.
    pub fn linear_companion_of(&self) -> Option<&oi_kit_inference_nn::ParameterId> {
        self.metadata
            .as_ref()
            .and_then(|metadata| metadata.linear_companion_of.as_ref())
    }
}

/// Projects typed construction declarations into caller-authored placement rules.
/// Geometry, identities and sharing metadata come from the construction specs;
/// this visitor neither selects an encoding nor allocates a backend value.
pub fn logical_parameter_members(
    spec: &(impl oi_kit_inference_nn::DeclareLogicalParameters + ?Sized),
    mut sharding: impl FnMut(&oi_kit_inference_nn::LogicalParameterDeclaration<'_>) -> MemberSharding,
) -> Result<Vec<ParameterMemberSpec>, ParallelPlanError> {
    let declarations = spec
        .logical_parameters()
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    Ok(logical_parameter_members_from_declarations(
        &declarations,
        &mut sharding,
    ))
}

/// Projects an already collected set of logical slots using the caller's placement rules.
pub fn logical_parameter_members_from_declarations(
    declarations: &[oi_kit_inference_nn::LogicalParameterDeclaration<'_>],
    sharding: &mut dyn FnMut(
        &oi_kit_inference_nn::LogicalParameterDeclaration<'_>,
    ) -> MemberSharding,
) -> Vec<ParameterMemberSpec> {
    declarations
        .iter()
        .map(|declaration| {
            ParameterMemberSpec::from_logical_declaration(declaration, sharding(declaration))
        })
        .collect()
}

/// Projects logical slots and their retained encoding extensions into one physical group.
/// The caller supplies semantic ownership and sharding; construction specs supply
/// geometry, sharing and exact formats. `partition_units` supplies the caller's
/// semantic domain before storage alignment. External sharing targets are resolved
/// by the complete architecture description before allocation. This does not select
/// execution mechanisms.
pub fn logical_parameter_group(
    name: impl Into<String>,
    role: ParameterRole,
    partition_units: Option<usize>,
    spec: &(impl oi_kit_inference_nn::DeclareLogicalParameters + ?Sized),
    mut sharding: impl FnMut(&oi_kit_inference_nn::LogicalParameterDeclaration<'_>) -> MemberSharding,
) -> Result<ParameterGroupSpec, ParallelPlanError> {
    let declarations = spec
        .logical_parameters()
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    group_from_declarations(
        name.into(),
        role,
        partition_units,
        &declarations,
        &mut sharding,
    )
}

fn group_from_declarations(
    name: String,
    role: ParameterRole,
    partition_units: Option<usize>,
    declarations: &[oi_kit_inference_nn::LogicalParameterDeclaration<'_>],
    sharding: &mut dyn FnMut(
        &oi_kit_inference_nn::LogicalParameterDeclaration<'_>,
    ) -> MemberSharding,
) -> Result<ParameterGroupSpec, ParallelPlanError> {
    oi_kit_inference_nn::validate_logical_parameter_scope(declarations)
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    for declaration in declarations {
        if let Some(format) = declaration.linear_format {
            format
                .validate_for_weight(declaration.parameter)
                .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
        }
    }
    let formats = declarations
        .iter()
        .filter_map(|declaration| {
            declaration
                .linear_format
                .map(|format| (declaration.parameter.id.as_str(), format))
        })
        .collect::<BTreeMap<_, _>>();
    let members = declarations
        .iter()
        .map(|declaration| {
            ParameterMemberSpec::from_logical_declaration(declaration, sharding(declaration))
        })
        .collect::<Vec<_>>();
    let group = match partition_units {
        Some(units) => ParameterGroupSpec::partitioned(name, role, units, members)?,
        None => ParameterGroupSpec::new(name, role, members)?,
    };
    expand_linear_format_parameter_group(group, |member| {
        Ok(formats.get(member.target()).map(|format| (*format).clone()))
    })
}
/// Assignment of a group's logical partition units to tensor ranks.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum PartitionUnitAssignment {
    /// Every tensor rank receives a distinct nonempty range.
    #[default]
    Distinct,
    /// Every tensor rank receives the same nonzero count of logical units.
    Even,
    /// When ranks outnumber units, adjacent ranks repeat one whole unit.
    /// The rank count must be an integral multiple of the semantic unit count.
    /// Physical encoding may coarsen the partition domain, but cannot split
    /// these semantic units to satisfy repetition.
    Repeat {
        /// Original architecture units before physical encoding expansion.
        semantic_units: usize,
    },
}

/// Atomic logical parameter and all of its physical checkpoint companions.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ParameterGroupSpec {
    logical_name: String,
    role: ParameterRole,
    partition_units: Option<usize>,
    partition_unit_assignment: PartitionUnitAssignment,
    members: Vec<ParameterMemberSpec>,
}

impl ParameterGroupSpec {
    /// Creates a non-empty atomic group with resolved, unique companion roles.
    /// Tied aliases may reference authoritative slots in other architecture groups.
    pub fn new(
        logical_name: impl Into<String>,
        role: ParameterRole,
        members: impl IntoIterator<Item = ParameterMemberSpec>,
    ) -> Result<Self, ParallelPlanError> {
        Self::build(logical_name.into(), role, None, members)
    }

    /// Creates a group whose partitioned members share one logical domain.
    pub fn partitioned(
        logical_name: impl Into<String>,
        role: ParameterRole,
        units: usize,
        members: impl IntoIterator<Item = ParameterMemberSpec>,
    ) -> Result<Self, ParallelPlanError> {
        if units == 0 {
            return Err(ParallelPlanError::InvalidGroup(
                "parallel logical partition must contain at least one unit".into(),
            ));
        }
        Self::build(logical_name.into(), role, Some(units), members)
    }

    fn build(
        logical_name: String,
        role: ParameterRole,
        partition_units: Option<usize>,
        members: impl IntoIterator<Item = ParameterMemberSpec>,
    ) -> Result<Self, ParallelPlanError> {
        if logical_name.trim().is_empty() {
            return Err(ParallelPlanError::InvalidGroup(
                "parallel parameter logical name must not be empty".into(),
            ));
        }
        let members = members.into_iter().collect::<Vec<_>>();
        if members.is_empty() {
            return Err(ParallelPlanError::InvalidGroup(format!(
                "parallel parameter group {logical_name:?} must contain at least one tensor"
            )));
        }
        let mut targets = BTreeMap::new();
        let mut has_partitioned_member = false;
        for member in &members {
            if member.target.trim().is_empty() {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "parallel parameter group {logical_name:?} contains an empty tensor target"
                )));
            }
            if let Some(metadata) = member.parameter_metadata() {
                if metadata.id.as_str() != member.target() {
                    return Err(ParallelPlanError::InvalidGroup(format!(
                        "parallel parameter target {:?} conflicts with declared identity {}",
                        member.target(),
                        metadata.id
                    )));
                }
            }
            if targets.insert(member.target(), member).is_some() {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "parallel parameter group {logical_name:?} repeats tensor target {:?}",
                    member.target
                )));
            }
            has_partitioned_member |= matches!(
                member.sharding,
                MemberSharding::Partitioned { .. }
                    | MemberSharding::PartitionedSegments { .. }
                    | MemberSharding::PartitionedChunks { .. }
                    | MemberSharding::PartitionedChunkSegments { .. }
            );
            let chunks = match member.sharding() {
                MemberSharding::PartitionedChunks { axis, chunk_size } => {
                    let extent = member.global_shape().get(*axis).ok_or_else(|| {
                        ParallelPlanError::InvalidTensor("chunked partition axis is absent".into())
                    })?;
                    Some((*chunk_size, vec![*extent]))
                }
                MemberSharding::PartitionedChunkSegments {
                    axis,
                    segments,
                    chunk_size,
                } => {
                    let extent = member.global_shape().get(*axis).ok_or_else(|| {
                        ParallelPlanError::InvalidTensor("chunked segment axis is absent".into())
                    })?;
                    let mut previous = 0;
                    for segment in segments {
                        if segment.start < previous
                            || segment.start >= segment.end
                            || segment.end > *extent
                        {
                            return Err(ParallelPlanError::InvalidTensor(
                                "invalid chunked partition segments".into(),
                            ));
                        }
                        previous = segment.end;
                    }
                    Some((
                        *chunk_size,
                        segments.iter().map(|segment| segment.len()).collect(),
                    ))
                }
                _ => None,
            };
            if let Some((width, extents)) = chunks {
                if width == 0
                    || extents.is_empty()
                    || extents.iter().any(|extent| {
                        *extent == 0 || Some(extent.div_ceil(width)) != partition_units
                    })
                {
                    return Err(ParallelPlanError::InvalidGroup(
                        "physical chunks do not match the shared logical partition".into(),
                    ));
                }
            }
        }
        let mut companion_roles = BTreeSet::new();
        for member in &members {
            match (member.linear_companion(), member.linear_companion_of()) {
                (None, None) => {}
                (Some(role), Some(primary)) => {
                    let target = targets.get(primary.as_str()).ok_or_else(|| {
                        ParallelPlanError::InvalidGroup(format!(
                            "physical companion {:?} names primary {primary} outside atomic parameter group {logical_name:?}",
                            member.target()
                        ))
                    })?;
                    if target.linear_companion().is_some() {
                        return Err(ParallelPlanError::InvalidGroup(format!(
                            "physical companion {:?} names non-primary parameter {primary}",
                            member.target()
                        )));
                    }
                    if !companion_roles.insert((primary, role)) {
                        return Err(ParallelPlanError::InvalidGroup(format!(
                            "primary {primary} repeats {role:?} companions in atomic parameter group {logical_name:?}"
                        )));
                    }
                }
                _ => {
                    return Err(ParallelPlanError::InvalidGroup(format!(
                        "physical parameter {:?} has incomplete companion metadata",
                        member.target()
                    )));
                }
            }
        }
        if has_partitioned_member != partition_units.is_some() {
            return Err(ParallelPlanError::InvalidGroup(format!(
                "parallel parameter group {logical_name:?} must declare exactly one group-level logical partition for its partitioned members"
            )));
        }
        Ok(Self {
            logical_name,
            role,
            partition_units,
            partition_unit_assignment: PartitionUnitAssignment::Distinct,
            members,
        })
    }

    /// Declares whether whole logical units may repeat across adjacent ranks.
    pub fn with_partition_unit_assignment(
        mut self,
        assignment: PartitionUnitAssignment,
    ) -> Result<Self, ParallelPlanError> {
        if assignment == PartitionUnitAssignment::Even && self.partition_units.is_none() {
            return Err(ParallelPlanError::InvalidGroup(
                "even assignment requires a logical partition domain".into(),
            ));
        }
        if let PartitionUnitAssignment::Repeat { semantic_units } = assignment {
            if semantic_units == 0
                || !self
                    .partition_units
                    .is_some_and(|physical_units| semantic_units.is_multiple_of(physical_units))
            {
                return Err(ParallelPlanError::InvalidGroup(
                    "repeated assignment requires whole semantic units over its physical domain"
                        .into(),
                ));
            }
        }
        self.partition_unit_assignment = assignment;
        Ok(self)
    }

    /// Architecture-declared assignment, preserved through physical expansion.
    pub const fn partition_unit_assignment(&self) -> PartitionUnitAssignment {
        self.partition_unit_assignment
    }

    pub(crate) fn partition_coordinates(
        &self,
        rank: usize,
        parts: usize,
    ) -> Result<(usize, usize), ParallelPlanError> {
        if parts == 0 || rank >= parts {
            return Err(ParallelPlanError::InvalidGroup(format!(
                "invalid tensor-parallel coordinate {rank}/{parts}"
            )));
        }
        let (rank, parts) = if let PartitionUnitAssignment::Repeat { semantic_units } =
            self.partition_unit_assignment
        {
            if parts > semantic_units {
                if !parts.is_multiple_of(semantic_units) {
                    return Err(ParallelPlanError::InvalidGroup(format!(
                        "cannot repeat {semantic_units} logical units across {parts} tensor ranks"
                    )));
                }
                (rank / (parts / semantic_units), semantic_units)
            } else {
                (rank, parts)
            }
        } else {
            (rank, parts)
        };
        if self.partition_unit_assignment != PartitionUnitAssignment::Distinct
            && !self
                .partition_units
                .is_some_and(|units| units.is_multiple_of(parts))
        {
            return Err(ParallelPlanError::InvalidGroup(format!(
                "logical units in {:?} do not form equal whole-unit ranges for {parts} tensor partitions",
                self.logical_name,
            )));
        }
        Ok((rank, parts))
    }

    /// Returns the stable logical name.
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    /// Returns the semantic role.
    pub const fn role(&self) -> ParameterRole {
        self.role
    }

    /// Returns the shared logical-unit count, when the group is partitioned.
    pub const fn partition_units(&self) -> Option<usize> {
        self.partition_units
    }

    /// Returns physical checkpoint members.
    pub fn members(&self) -> &[ParameterMemberSpec] {
        &self.members
    }
}

/// Returns the finest legal logical-unit count for an aligned partition.
pub fn aligned_partition_units(
    name: &str,
    semantic_units: usize,
    elements_per_unit: usize,
    required_alignment: usize,
) -> Result<usize, ParallelPlanError> {
    partition_units(
        name,
        semantic_units,
        elements_per_unit,
        required_alignment,
        false,
    )
}

/// Returns aligned logical units for an encoding that permits a partial final
/// block in the complete tensor. An unaligned total is retained as one unit:
/// equal multi-rank slices would otherwise start inside an encoded block.
pub fn aligned_partition_units_with_tail(
    name: &str,
    semantic_units: usize,
    elements_per_unit: usize,
    required_alignment: usize,
) -> Result<usize, ParallelPlanError> {
    partition_units(
        name,
        semantic_units,
        elements_per_unit,
        required_alignment,
        true,
    )
}

fn partition_units(
    name: &str,
    semantic_units: usize,
    elements_per_unit: usize,
    required_alignment: usize,
    allow_tail: bool,
) -> Result<usize, ParallelPlanError> {
    if semantic_units == 0 || elements_per_unit == 0 || required_alignment == 0 {
        return Err(ParallelPlanError::InvalidGroup(format!(
            "{name} aligned partition dimensions must be positive, got units={semantic_units}, width={elements_per_unit}, alignment={required_alignment}"
        )));
    }
    let units_per_partition =
        required_alignment / greatest_common_divisor(elements_per_unit, required_alignment);
    if !semantic_units.is_multiple_of(units_per_partition) {
        if allow_tail {
            return Ok(1);
        }
        return Err(ParallelPlanError::InvalidGroup(format!(
            "{name} has {semantic_units} semantic units of width {elements_per_unit}, which cannot form complete alignment-{required_alignment} partitions"
        )));
    }
    Ok(semantic_units / units_per_partition)
}

/// Replaces uniform physical units with exact per-member chunk widths.
/// Replicated parameters remain outside the partition. Every supplied physical
/// width must describe the same logical unit count, including its final tail.
pub fn partition_parameter_group_chunks(
    group: ParameterGroupSpec,
    units: usize,
    mut width: impl FnMut(&ParameterMemberSpec) -> Result<usize, ParallelPlanError>,
) -> Result<ParameterGroupSpec, ParallelPlanError> {
    let assignment = group.partition_unit_assignment;
    let mut members = Vec::with_capacity(group.members.len());
    for member in group.members {
        let sharding = match member.sharding() {
            MemberSharding::Partitioned { axis } => MemberSharding::PartitionedChunks {
                axis: *axis,
                chunk_size: width(&member)?,
            },
            MemberSharding::PartitionedSegments { axis, segments } => {
                MemberSharding::PartitionedChunkSegments {
                    axis: *axis,
                    segments: segments.clone(),
                    chunk_size: width(&member)?,
                }
            }
            MemberSharding::Replicated => MemberSharding::Replicated,
            _ => {
                return Err(ParallelPlanError::InvalidGroup(
                    "chunk conversion requires a uniform group-level partition".into(),
                ))
            }
        };
        members.push(member.with_sharding(sharding));
    }
    ParameterGroupSpec::partitioned(group.logical_name, group.role, units, members)?
        .with_partition_unit_assignment(assignment)
}

/// Maps a logical chunk interval to exact physical coordinates without padding.
pub fn partition_chunk_range(
    extent: usize,
    chunk_size: usize,
    logical: Range<usize>,
) -> Result<Range<usize>, ParallelPlanError> {
    if extent == 0 || chunk_size == 0 || logical.start > logical.end {
        return Err(ParallelPlanError::InvalidTensor(
            "invalid physical chunk range".into(),
        ));
    }
    let units = extent.div_ceil(chunk_size);
    if logical.end > units {
        return Err(ParallelPlanError::InvalidTensor(
            "logical chunk range exceeds physical extent".into(),
        ));
    }
    let boundary = |index: usize| {
        if index == units {
            Ok(extent)
        } else {
            index.checked_mul(chunk_size).ok_or_else(|| {
                ParallelPlanError::InvalidTensor("physical chunk boundary overflows".into())
            })
        }
    };
    Ok(boundary(logical.start)?..boundary(logical.end)?)
}

/// Rewrites semantic dense matrix declarations into their authoritative
/// physical checkpoint representation and publishes every required companion
/// in the same atomic parameter group.
pub fn expand_linear_format_parameter_groups(
    groups: Vec<ParameterGroupSpec>,
    declaration: impl Fn(&ParameterMemberSpec) -> Result<Option<LinearFormatSpec>, ParallelPlanError>,
) -> Result<Vec<ParameterGroupSpec>, ParallelPlanError> {
    groups
        .into_iter()
        .map(|group| expand_linear_format_parameter_group(group, &declaration))
        .collect()
}

/// Expands one atomic group while callers retain its resource or ownership identity.
/// Physical companions and partition constraints follow the same projection as
/// ordinary parameter catalogs.
pub fn expand_linear_format_parameter_group(
    group: ParameterGroupSpec,
    declaration: impl Fn(&ParameterMemberSpec) -> Result<Option<LinearFormatSpec>, ParallelPlanError>,
) -> Result<ParameterGroupSpec, ParallelPlanError> {
    let mut members = Vec::new();
    for source in group.members() {
        members.extend(match declaration(source)? {
            Some(declaration) => expand_linear_format_parameter(source, &declaration)?,
            None => vec![source.clone()],
        });
    }
    let expanded = match group.partition_units() {
        Some(units) => partitioned_group_with_preferred_units(
            group.logical_name(),
            group.role(),
            units,
            members,
        ),
        None => ParameterGroupSpec::new(group.logical_name(), group.role(), members),
    }?;
    expanded.with_partition_unit_assignment(group.partition_unit_assignment())
}

fn partitioned_group_with_preferred_units(
    logical_name: impl Into<String>,
    role: ParameterRole,
    preferred_units: usize,
    members: Vec<ParameterMemberSpec>,
) -> Result<ParameterGroupSpec, ParallelPlanError> {
    let mut units = preferred_units;
    for member in &members {
        match member.sharding() {
            MemberSharding::Partitioned { axis } => {
                let dimension = member.global_shape().get(*axis).ok_or_else(|| {
                    ParallelPlanError::InvalidTensor(format!(
                        "partitioned parameter {} has no axis {axis}",
                        member.target()
                    ))
                })?;
                units = greatest_common_divisor(units, *dimension);
            }
            MemberSharding::PartitionedSegments { axis, segments }
            | MemberSharding::Segmented { axis, segments } => {
                if member.global_shape().get(*axis).is_none() {
                    return Err(ParallelPlanError::InvalidTensor(format!(
                        "segmented parameter {} has no axis {axis}",
                        member.target()
                    )));
                }
                for segment in segments {
                    units = greatest_common_divisor(units, segment.len());
                }
            }
            MemberSharding::Replicated
            | MemberSharding::Equal { .. }
            | MemberSharding::Balanced { .. }
            | MemberSharding::PartitionedChunks { .. }
            | MemberSharding::PartitionedChunkSegments { .. } => {}
        }
    }
    ParameterGroupSpec::partitioned(logical_name, role, units, members)
}

fn remap_linear_segments(
    sharding: &MemberSharding,
    axis: usize,
    divisor: usize,
    name: &str,
) -> Result<MemberSharding, ParallelPlanError> {
    let remap = |segments: &[Range<usize>]| {
        segments
            .iter()
            .map(|segment| {
                if !segment.start.is_multiple_of(divisor) || !segment.end.is_multiple_of(divisor) {
                    return Err(ParallelPlanError::InvalidTensor(format!(
                        "packed companion {name} segment {segment:?} is not aligned to {divisor}"
                    )));
                }
                Ok(segment.start / divisor..segment.end / divisor)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    match sharding {
        MemberSharding::PartitionedChunks {
            axis: selected,
            chunk_size,
        } if *selected == axis => {
            if *chunk_size == 0 || !chunk_size.is_multiple_of(divisor) {
                return Err(ParallelPlanError::InvalidTensor(format!(
                    "packed companion {name} chunk width {chunk_size} is not aligned to {divisor}"
                )));
            }
            Ok(MemberSharding::PartitionedChunks {
                axis,
                chunk_size: chunk_size / divisor,
            })
        }
        MemberSharding::PartitionedChunkSegments {
            axis: selected,
            segments,
            chunk_size,
        } if *selected == axis => {
            if *chunk_size == 0 || !chunk_size.is_multiple_of(divisor) {
                return Err(ParallelPlanError::InvalidTensor(format!(
                    "packed companion {name} chunk width {chunk_size} is not aligned to {divisor}"
                )));
            }
            Ok(MemberSharding::PartitionedChunkSegments {
                axis,
                segments: remap(segments)?,
                chunk_size: chunk_size / divisor,
            })
        }
        MemberSharding::PartitionedSegments {
            axis: selected,
            segments,
        } if *selected == axis => Ok(MemberSharding::PartitionedSegments {
            axis: *selected,
            segments: remap(segments)?,
        }),
        MemberSharding::Segmented {
            axis: selected,
            segments,
        } if *selected == axis => Ok(MemberSharding::Segmented {
            axis: *selected,
            segments: remap(segments)?,
        }),
        other => Ok(other.clone()),
    }
}

fn remap_fp8_rows(
    source: &ParameterMemberSpec,
    layout: oi_kit_inference_nn::LinearRowLayout,
    block: usize,
) -> Result<MemberSharding, ParallelPlanError> {
    let row_axis = source.global_shape().len() - 2;
    if layout == oi_kit_inference_nn::LinearRowLayout::Contiguous {
        return remap_linear_segments(source.sharding(), row_axis, block, source.target());
    }
    let rows = source.global_shape()[row_axis];
    let remap = |segments: &[Range<usize>]| {
        segments
            .iter()
            .map(|segment| {
                let boundary = |value| {
                    layout
                        .block_boundary(rows, block, value)
                        .map_err(|error| ParallelPlanError::InvalidTensor(error.to_string()))
                };
                Ok(boundary(segment.start)?..boundary(segment.end)?)
            })
            .collect::<Result<Vec<_>, ParallelPlanError>>()
    };
    match source.sharding() {
        MemberSharding::PartitionedSegments { axis, segments } if *axis == row_axis => {
            Ok(MemberSharding::PartitionedSegments {
                axis: *axis,
                segments: remap(segments)?,
            })
        }
        MemberSharding::Segmented { axis, segments } if *axis == row_axis => {
            Ok(MemberSharding::Segmented {
                axis: *axis,
                segments: remap(segments)?,
            })
        }
        MemberSharding::PartitionedChunkSegments {
            axis,
            segments,
            chunk_size,
        } if *axis == row_axis => {
            if *chunk_size == 0 || !chunk_size.is_multiple_of(block) {
                return Err(ParallelPlanError::InvalidTensor(
                    "FP8 row chunk splits a scale block".into(),
                ));
            }
            Ok(MemberSharding::PartitionedChunkSegments {
                axis: *axis,
                segments: remap(segments)?,
                chunk_size: chunk_size / block,
            })
        }
        MemberSharding::Partitioned { axis }
        | MemberSharding::PartitionedChunks { axis, .. }
        | MemberSharding::Equal { axis }
        | MemberSharding::Balanced { axis }
            if *axis == row_axis =>
        {
            Err(ParallelPlanError::InvalidTensor(
                "independent FP8 row blocks require explicit segment placement".into(),
            ))
        }
        other => Ok(other.clone()),
    }
}

/// Projects one logical matrix and its typed encoding companions into exact
/// physical geometry and sharding, including independent row-block origins.
/// The source member supplies logical axes; no backend allocation occurs.
pub fn expand_linear_format_parameter(
    source: &ParameterMemberSpec,
    declaration: &LinearFormatSpec,
) -> Result<Vec<ParameterMemberSpec>, ParallelPlanError> {
    let name = source.target();
    let primary = match source.parameter_metadata() {
        Some(metadata) => metadata.id.clone(),
        None => oi_kit_inference_nn::ParameterId::new(name)
            .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?,
    };
    let shape = source.global_shape();
    let format = declaration.encoding();
    if format == LinearFormat::Dense {
        return if declaration.scale().is_none() && declaration.affine_bias().is_none() {
            Ok(vec![source.clone()])
        } else {
            Err(ParallelPlanError::InvalidGroup(format!(
                "dense linear parameter {name} declares physical companions"
            )))
        };
    }
    if shape.len() < 2 {
        return Err(ParallelPlanError::InvalidTensor(format!(
            "encoded linear parameter {name} must have at least two dimensions"
        )));
    }
    let row_axis = shape.len() - 2;
    let column_axis = shape.len() - 1;
    let invalid = |detail: String| ParallelPlanError::InvalidTensor(detail);
    match format {
        LinearFormat::Dense => unreachable!(),
        LinearFormat::E4M3BlockFp8(fp8) => {
            let Some(scale) = declaration.scale() else {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "block-FP8 linear parameter {name} must declare exactly one scale companion"
                )));
            };
            if declaration.affine_bias().is_some() {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "block-FP8 linear parameter {name} must not declare an affine-bias companion"
                )));
            }
            fp8.validate().map_err(|error| invalid(error.to_string()))?;
            let rows = usize::try_from(fp8.block_rows)
                .map_err(|_| invalid(format!("invalid block rows for {name}")))?;
            let columns = usize::try_from(fp8.block_columns)
                .map_err(|_| invalid(format!("invalid block columns for {name}")))?;
            let mut scale_shape = shape.to_vec();
            scale_shape[row_axis] = declaration
                .row_layout()
                .scale_rows(shape[row_axis], rows)
                .map_err(|error| invalid(error.to_string()))?;
            scale_shape[column_axis] = scale_shape[column_axis].div_ceil(columns);
            let scale_sharding = remap_fp8_rows(source, declaration.row_layout(), rows)
                .and_then(|value| remap_linear_segments(&value, column_axis, columns, name))?;
            Ok(vec![
                source
                    .clone()
                    .with_linear_row_layout(declaration.row_layout())?,
                ParameterMemberSpec::new(scale.id.as_str(), scale_shape, scale_sharding)
                    .with_parameter_metadata(&ParameterMetadata::from_spec(scale, scale.trainable))
                    .with_linear_companion(
                        oi_kit_inference_nn::LinearCompanionRole::Scale,
                        &primary,
                    )?,
            ])
        }
        LinearFormat::GgufIQuant { ggml_type, .. } => {
            if declaration.scale().is_some() || declaration.affine_bias().is_some() {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "GGUF linear parameter {name} must not declare companion tensors"
                )));
            }
            let (block_values, block_bytes) = ggml_type
                .block_and_bytes()
                .map_err(|error| invalid(error.to_string()))?;
            let block_values = usize::try_from(block_values)
                .map_err(|_| invalid(format!("GGUF block width for {name} exceeds usize")))?;
            let block_bytes = usize::try_from(block_bytes)
                .map_err(|_| invalid(format!("GGUF block bytes for {name} exceeds usize")))?;
            let input = shape[column_axis];
            if !input.is_multiple_of(block_values) {
                return Err(invalid(format!(
                    "GGUF matrix {name} input {input} is not aligned to block {block_values}"
                )));
            }
            let mut packed = shape.to_vec();
            packed[column_axis] = input / block_values * block_bytes;
            let sharding =
                remap_linear_segments(source.sharding(), column_axis, block_values, name)?;
            // Chunk coordinates above are in encoded blocks. GGUF stores byte
            // rows, so retain byte widths and segment offsets in the placement.
            let bytes = |blocks: usize| {
                blocks
                    .checked_mul(block_bytes)
                    .ok_or_else(|| invalid(format!("GGUF chunk coordinates for {name} overflow")))
            };
            let sharding = match sharding {
                MemberSharding::PartitionedChunks { axis, chunk_size } if axis == column_axis => {
                    MemberSharding::PartitionedChunks {
                        axis,
                        chunk_size: bytes(chunk_size)?,
                    }
                }
                MemberSharding::PartitionedChunkSegments {
                    axis,
                    segments,
                    chunk_size,
                } if axis == column_axis => MemberSharding::PartitionedChunkSegments {
                    axis,
                    segments: segments
                        .into_iter()
                        .map(|segment| Ok(bytes(segment.start)?..bytes(segment.end)?))
                        .collect::<Result<Vec<_>, ParallelPlanError>>()?,
                    chunk_size: bytes(chunk_size)?,
                },
                MemberSharding::Segmented { axis, segments } if axis == column_axis => {
                    MemberSharding::Segmented {
                        axis,
                        segments: segments
                            .into_iter()
                            .map(|segment| Ok(bytes(segment.start)?..bytes(segment.end)?))
                            .collect::<Result<Vec<_>, ParallelPlanError>>()?,
                    }
                }
                MemberSharding::PartitionedSegments { axis, segments } if axis == column_axis => {
                    MemberSharding::PartitionedSegments {
                        axis,
                        segments: segments
                            .into_iter()
                            .map(|segment| Ok(bytes(segment.start)?..bytes(segment.end)?))
                            .collect::<Result<Vec<_>, ParallelPlanError>>()?,
                    }
                }
                other => other,
            };
            let mut members = vec![source.clone().with_shape(packed).with_sharding(sharding)];
            if let Some(global) = declaration.global_scale() {
                members.push(
                    ParameterMemberSpec::new(
                        global.id.as_str(),
                        Vec::new(),
                        MemberSharding::Replicated,
                    )
                    .with_parameter_metadata(&ParameterMetadata::from_spec(
                        global,
                        global.trainable,
                    ))
                    .with_linear_companion(
                        oi_kit_inference_nn::LinearCompanionRole::GlobalScale,
                        &primary,
                    )?,
                );
            }
            Ok(members)
        }
        LinearFormat::Affine(_) | LinearFormat::MxFp4 | LinearFormat::NvFp4 => {
            let quantization = format.weight_quantization().expect("packed format");
            let Some(scale) = declaration.scale() else {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "packed linear parameter {name} must declare a scale companion"
                )));
            };
            let bias = declaration.affine_bias();
            if quantization.has_biases() != bias.is_some() {
                return Err(ParallelPlanError::InvalidGroup(format!(
                    "packed linear parameter {name} declares companions inconsistent with its format"
                )));
            }
            let geometry = quantization
                .packed_word_geometry(shape[column_axis])
                .map_err(|error| invalid(format!("packed matrix {name}: {error}")))?;
            // Descriptor validation and checked conversions belong to the projection.
            let bits = quantization.bits() as usize;
            let group = quantization.group_size() as usize;
            let mut packed = shape.to_vec();
            packed[column_axis] = geometry.word_columns();
            let mut companion = shape.to_vec();
            companion[column_axis] = geometry.group_columns();
            let mut members = vec![source
                .clone()
                .with_shape(packed)
                .with_sharding(remap_linear_segments(
                    source.sharding(),
                    column_axis,
                    32 / bits,
                    name,
                )?)
                .with_linear_row_layout(declaration.row_layout())?];
            let companion_sharding =
                remap_linear_segments(source.sharding(), column_axis, group, name)?;
            members.push(
                ParameterMemberSpec::new(
                    scale.id.as_str(),
                    companion.clone(),
                    companion_sharding.clone(),
                )
                .with_parameter_metadata(&ParameterMetadata::from_spec(scale, scale.trainable))
                .with_linear_companion(oi_kit_inference_nn::LinearCompanionRole::Scale, &primary)?,
            );
            if let Some(bias) = bias {
                members.push(
                    ParameterMemberSpec::new(bias.id.as_str(), companion, companion_sharding)
                        .with_parameter_metadata(&ParameterMetadata::from_spec(
                            bias,
                            bias.trainable,
                        ))
                        .with_linear_companion(
                            oi_kit_inference_nn::LinearCompanionRole::AffineBias,
                            &primary,
                        )?,
                );
            }
            if let Some(global) = declaration.global_scale() {
                let mut global_shape = shape[..row_axis].to_vec();
                let parts = declaration.row_layout().partitions();
                declaration
                    .row_layout()
                    .rows_per_partition(shape[row_axis])
                    .map_err(|error| invalid(error.to_string()))?;
                if parts > 1 {
                    global_shape.push(parts);
                }
                members.push(
                    ParameterMemberSpec::new(
                        global.id.as_str(),
                        global_shape,
                        MemberSharding::Replicated,
                    )
                    .with_parameter_metadata(&ParameterMetadata::from_spec(
                        global,
                        global.trainable,
                    ))
                    .with_linear_companion(
                        oi_kit_inference_nn::LinearCompanionRole::GlobalScale,
                        &primary,
                    )?,
                );
            }
            Ok(members)
        }
    }
}

const fn greatest_common_divisor(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Behavior when a requested shard is not legal for the current TP size.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum ShardingPolicy {
    /// Reject the complete plan with a precise shape/alignment error.
    #[default]
    Require,
    /// Replicate the complete logical parameter group.
    ReplicateUnsupported,
}

/// Backend-neutral placement decision for one physical tensor.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum TensorPlacement {
    /// Materialize the complete tensor on every rank.
    Replicated,
    /// Materialize the complete tensor on this rank.
    Local,
    /// Intentionally omit this tensor on this rank.
    Omit,
    /// Materialize the complete tensor only on one global rank.
    Rank {
        /// Owning global rank.
        rank: usize,
    },
    /// Materialize an equal contiguous source-tensor slice.
    Shard {
        /// Source tensor axis being sharded.
        axis: usize,
        /// Shard index.
        index: usize,
        /// Total shard count.
        parts: usize,
    },
    /// Materialize an explicit contiguous source-tensor range.
    Range {
        /// Source tensor axis being sliced.
        axis: usize,
        /// Inclusive element offset on `axis`.
        start: usize,
        /// Exclusive element offset on `axis`.
        end: usize,
    },
    /// Materialize selected source-tensor indices in the supplied order.
    Indices {
        /// Source tensor axis being selected.
        axis: usize,
        /// Distinct source indices in local output order.
        indices: Vec<usize>,
    },
}

/// Rank-local shape and placement for one planned physical tensor.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct LocalTensorLayout<P = TensorPlacement> {
    logical_name: String,
    role: ParameterRole,
    global_shape: Vec<usize>,
    local_shape: Vec<usize>,
    placement: P,
    additional_placements: Vec<TensorPlacement>,
    logical_units: Option<usize>,
    logical_range: Option<Range<usize>>,
    partition_chunk_size: Option<usize>,
    fell_back_to_replication: bool,
}

impl<P> LocalTensorLayout<P> {
    /// Creates one validated-planner output entry.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        logical_name: impl Into<String>,
        role: ParameterRole,
        global_shape: Vec<usize>,
        local_shape: Vec<usize>,
        placement: P,
        logical_units: Option<usize>,
        logical_range: Option<Range<usize>>,
        fell_back_to_replication: bool,
    ) -> Self {
        Self {
            logical_name: logical_name.into(),
            role,
            global_shape,
            local_shape,
            placement,
            additional_placements: Vec::new(),
            logical_units,
            logical_range,
            partition_chunk_size: None,
            fell_back_to_replication,
        }
    }

    /// Returns the logical parameter group name.
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    /// Returns the semantic parameter role.
    pub const fn role(&self) -> ParameterRole {
        self.role
    }

    /// Returns the checkpoint-global shape.
    pub fn global_shape(&self) -> &[usize] {
        &self.global_shape
    }

    /// Returns the shape materialized on this rank.
    pub fn local_shape(&self) -> &[usize] {
        &self.local_shape
    }

    /// Returns the backend-realized placement.
    pub const fn placement(&self) -> &P {
        &self.placement
    }

    /// Returns independent checkpoint-global selections applied before the
    /// primary placement.
    ///
    /// This is used when distinct parallel axes own distinct tensor axes, such
    /// as EP selection of packed experts followed by TP selection of each
    /// expert matrix. Empty means the primary placement is complete.
    pub fn additional_placements(&self) -> &[TensorPlacement] {
        &self.additional_placements
    }

    /// Adds one exact checkpoint-global selection preceding the primary
    /// placement.
    pub fn with_additional_placement(mut self, placement: TensorPlacement) -> Self {
        self.additional_placements.push(placement);
        self
    }

    /// Returns the rank-local range in the parameter group's semantic domain.
    pub fn logical_range(&self) -> Option<&Range<usize>> {
        self.logical_range.as_ref()
    }

    /// Returns the size of the complete semantic partition domain.
    pub const fn logical_units(&self) -> Option<usize> {
        self.logical_units
    }

    /// Expands uniform partition units into an architecture-supplied logical
    /// width. Encoded weights and companions may share one partition unit per
    /// quantization block, rather than one unit per scalar component.
    ///
    /// Missing ranges and explicit chunk mappings are rejected: neither tensor
    /// shape nor a nonuniform physical partition determines this correspondence.
    pub fn expanded_logical_range(
        &self,
        global_width: usize,
    ) -> Result<Range<usize>, ParallelPlanError> {
        let invalid =
            |reason| ParallelPlanError::InvalidTensor(format!("{}: {reason}", self.logical_name));
        let units = self
            .logical_units
            .filter(|&units| units > 0 && global_width > 0 && global_width.is_multiple_of(units))
            .ok_or_else(|| invalid("partition units do not uniformly divide the logical width"))?;
        if self.partition_chunk_size.is_some() {
            return Err(invalid(
                "explicit partition chunks require their own logical mapping",
            ));
        }
        let range = self
            .logical_range
            .as_ref()
            .filter(|range| !range.is_empty() && range.end <= units)
            .ok_or_else(|| invalid("missing or invalid exact partition range"))?;
        let width = global_width / units;
        // Both endpoints are bounded by `units`; the expanded endpoints cannot
        // exceed the caller's representable global width.
        Ok(range.start * width..range.end * width)
    }

    /// Retains the physical width of each complete logical partition chunk.
    /// `None` denotes the existing uniform-unit mapping.
    pub fn with_partition_chunk_size(mut self, width: Option<usize>) -> Self {
        self.partition_chunk_size = width;
        self
    }

    /// Physical chunk width on the primary partition axis, when declared.
    pub const fn partition_chunk_size(&self) -> Option<usize> {
        self.partition_chunk_size
    }

    /// Returns whether permissive planning replicated an unsupported shard.
    pub const fn fell_back_to_replication(&self) -> bool {
        self.fell_back_to_replication
    }
}

/// Complete rank-local model geometry produced alongside checkpoint placement.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct LocalModelLayout<P = TensorPlacement> {
    tensors: BTreeMap<String, LocalTensorLayout<P>>,
}

mod transform_source;
pub use transform_source::derive_transform_source_layout;

impl<P> Default for LocalModelLayout<P> {
    fn default() -> Self {
        Self {
            tensors: BTreeMap::new(),
        }
    }
}

impl<P> LocalModelLayout<P> {
    /// Returns whether a physical target has already been planned.
    pub fn contains(&self, target: &str) -> bool {
        self.tensors.contains_key(target)
    }

    /// Inserts one planner-produced physical layout.
    pub fn insert(&mut self, target: String, layout: LocalTensorLayout<P>) {
        self.tensors.insert(target, layout);
    }

    /// Returns one physical tensor layout by rewritten target name.
    pub fn tensor(&self, target: &str) -> Option<&LocalTensorLayout<P>> {
        self.tensors.get(target)
    }

    /// Iterates physical layouts in deterministic target-name order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &LocalTensorLayout<P>)> {
        self.tensors
            .iter()
            .map(|(target, layout)| (target.as_str(), layout))
    }

    /// Returns the number of planned physical tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns whether no physical tensors were planned.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Invalid architecture-declared parallel semantics.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum ParallelPlanError {
    /// A logical group is empty, ambiguous, or internally inconsistent.
    #[error("{0}")]
    InvalidGroup(String),
    /// A backend-native parameter exposed invalid logical geometry.
    #[error("{0}")]
    InvalidTensor(String),
}

#[cfg(test)]
mod tests {
    use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding};

    use super::*;

    #[test]
    #[allow(clippy::reversed_empty_ranges)] // Deliberate range-valued validation input.
    fn logical_range_expansion_preserves_encoded_component_ownership() {
        let layout = |units, range| {
            LocalTensorLayout::new(
                "expert.intermediate",
                ParameterRole::ExpertIntermediate,
                vec![4, 64, 8],
                vec![4, 32, 8],
                TensorPlacement::Range {
                    axis: 1,
                    start: 32,
                    end: 64,
                },
                units,
                range,
                false,
            )
        };
        for units in [2, 4, 64] {
            assert_eq!(
                layout(Some(units), Some(units / 2..units))
                    .expanded_logical_range(64)
                    .unwrap(),
                32..64,
            );
        }
        for (units, range) in [
            (None, None),
            (Some(0), Some(0..0)),
            (Some(3), Some(0..1)),
            (Some(2), None),
            (Some(2), Some(1..1)),
            (Some(2), Some(1..3)),
            (Some(2), Some(2..1)),
        ] {
            assert!(layout(units, range).expanded_logical_range(64).is_err());
        }
        assert!(layout(Some(2), Some(0..1))
            .expanded_logical_range(0)
            .is_err());
        assert!(layout(Some(2), Some(0..1))
            .with_partition_chunk_size(Some(32))
            .expanded_logical_range(64)
            .is_err());
        assert_eq!(
            layout(Some(1), Some(0..1))
                .expanded_logical_range(usize::MAX)
                .unwrap(),
            0..usize::MAX,
        );
    }

    #[test]
    fn nvfp4_fused_rows_and_column_shards_keep_both_global_scales_replicated() {
        let declaration = LinearFormatSpec::nvfp4(
            oi_kit_inference_nn::ParameterSpec::trainable("blocks").unwrap(),
            oi_kit_inference_nn::ParameterSpec::trainable("globals").unwrap(),
        )
        .unwrap()
        .with_row_layout(oi_kit_inference_nn::LinearRowLayout::equal_partitions(2).unwrap())
        .unwrap();
        for (sharding, expected_weight, expected_blocks) in [
            (
                MemberSharding::PartitionedSegments {
                    axis: 1,
                    segments: vec![0..64, 64..128],
                },
                MemberSharding::PartitionedSegments {
                    axis: 1,
                    segments: vec![0..64, 64..128],
                },
                MemberSharding::PartitionedSegments {
                    axis: 1,
                    segments: vec![0..64, 64..128],
                },
            ),
            (
                MemberSharding::PartitionedChunks {
                    axis: 2,
                    chunk_size: 16,
                },
                MemberSharding::PartitionedChunks {
                    axis: 2,
                    chunk_size: 2,
                },
                MemberSharding::PartitionedChunks {
                    axis: 2,
                    chunk_size: 1,
                },
            ),
        ] {
            let group = ParameterGroupSpec::partitioned(
                "experts",
                ParameterRole::ExpertIntermediate,
                2,
                [ParameterMemberSpec::new("matrix", [3, 128, 32], sharding)],
            )
            .unwrap();
            let groups = expand_linear_format_parameter_groups(vec![group], |_| {
                Ok(Some(declaration.clone()))
            })
            .unwrap();
            let members = groups[0].members();
            assert_eq!(members[0].global_shape(), [3, 128, 4]);
            assert_eq!(members[0].sharding(), &expected_weight);
            assert_eq!(members[1].global_shape(), [3, 128, 2]);
            assert_eq!(members[1].sharding(), &expected_blocks);
            assert_eq!(members[2].global_shape(), [3, 2]);
            assert_eq!(members[2].sharding(), &MemberSharding::Replicated);
        }
    }

    #[test]
    fn fused_fp8_tails_keep_each_scale_partition_and_metadata() {
        let layout = oi_kit_inference_nn::LinearRowLayout::equal_partitions(2).unwrap();
        let group = ParameterGroupSpec::partitioned(
            "fused",
            ParameterRole::ExpertIntermediate,
            3,
            [ParameterMemberSpec::new(
                "matrix",
                [3, 518, 130],
                MemberSharding::PartitionedChunkSegments {
                    axis: 1,
                    segments: vec![0..259, 259..518],
                    chunk_size: 128,
                },
            )],
        )
        .unwrap();
        let expanded = expand_linear_format_parameter_groups(vec![group], |_| {
            Ok(Some(
                LinearFormatSpec::scaled(
                    LinearFormat::E4M3BlockFp8(
                        BlockFp8Format::new(128, 128, BlockFp8ScaleEncoding::FloatingPoint)
                            .unwrap(),
                    ),
                    oi_kit_inference_nn::ParameterSpec::trainable("scale").unwrap(),
                )
                .unwrap()
                .with_row_layout(layout)
                .unwrap(),
            ))
        })
        .unwrap();
        assert_eq!(expanded[0].partition_units(), Some(3));
        assert_eq!(expanded[0].members()[0].linear_row_layout(), layout);
        assert_eq!(expanded[0].members()[1].global_shape(), [3, 6, 2]);
        assert_eq!(
            expanded[0].members()[1].sharding(),
            &MemberSharding::PartitionedChunkSegments {
                axis: 1,
                segments: vec![0..3, 3..6],
                chunk_size: 1,
            }
        );
        let spec = oi_kit_inference_nn::GroupedProjectionSpec::new(
            oi_kit_inference_nn::ParameterSpec::trainable("matrix").unwrap(),
            None,
            LinearFormatSpec::scaled(
                LinearFormat::E4M3BlockFp8(
                    BlockFp8Format::new(128, 128, BlockFp8ScaleEncoding::FloatingPoint).unwrap(),
                ),
                oi_kit_inference_nn::ParameterSpec::trainable("scale").unwrap(),
            )
            .unwrap()
            .with_row_layout(layout)
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            oi_kit_inference_nn::ParameterMetadata::from_spec(spec.weight(), true)
                .linear_row_layout,
            layout
        );
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)] // Deliberate range-valued validation input.
    fn chunk_ranges_retain_short_tails_without_padding_or_overflow() {
        assert_eq!(partition_chunk_range(259, 128, 0..2).unwrap(), 0..256);
        assert_eq!(partition_chunk_range(259, 128, 2..3).unwrap(), 256..259);
        assert_eq!(partition_chunk_range(259, 128, 3..3).unwrap(), 259..259);
        let units = usize::MAX.div_ceil(128);
        assert_eq!(
            partition_chunk_range(usize::MAX, 128, units - 1..units).unwrap(),
            usize::MAX - 127..usize::MAX
        );
        for (extent, width, range) in [
            (0, 128, 0..1),
            (259, 0, 0..1),
            (259, 128, 2..1),
            (259, 128, 0..4),
        ] {
            assert!(partition_chunk_range(extent, width, range).is_err());
        }
    }

    #[test]
    fn fp8_chunk_expansion_preserves_shared_weight_and_scale_ownership() {
        for encoding in [
            BlockFp8ScaleEncoding::FloatingPoint,
            BlockFp8ScaleEncoding::Ue8m0,
        ] {
            let group = ParameterGroupSpec::partitioned(
                "ffn",
                ParameterRole::FeedForwardIntermediate,
                1,
                [
                    ParameterMemberSpec::new(
                        "read",
                        [259, 130],
                        MemberSharding::Partitioned { axis: 0 },
                    ),
                    ParameterMemberSpec::new(
                        "write",
                        [130, 259],
                        MemberSharding::Partitioned { axis: 1 },
                    ),
                ],
            )
            .unwrap();
            let group = partition_parameter_group_chunks(group, 3, |_| Ok(128)).unwrap();
            let format =
                LinearFormat::E4M3BlockFp8(BlockFp8Format::new(128, 128, encoding).unwrap());
            let groups = expand_linear_format_parameter_groups(vec![group], |member| {
                Ok(Some(
                    LinearFormatSpec::scaled(
                        format,
                        oi_kit_inference_nn::ParameterSpec::trainable(format!(
                            "{}_scale",
                            member.target()
                        ))
                        .unwrap(),
                    )
                    .unwrap(),
                ))
            })
            .unwrap();
            assert_eq!(groups[0].partition_units(), Some(3));
            let members = groups[0].members();
            assert_eq!(members[1].global_shape(), [3, 2]);
            assert_eq!(members[3].global_shape(), [2, 3]);
            for (index, axis, width) in [(0, 0, 128), (1, 0, 1), (2, 1, 128), (3, 1, 1)] {
                assert_eq!(
                    members[index].sharding(),
                    &MemberSharding::PartitionedChunks {
                        axis,
                        chunk_size: width
                    }
                );
                let extent = members[index].global_shape()[axis];
                let first = partition_chunk_range(extent, width, 0..2).unwrap();
                let last = partition_chunk_range(extent, width, 2..3).unwrap();
                assert_eq!(first.end, last.start);
                assert_eq!(last.end, extent);
            }
            assert_eq!(
                members[1]
                    .linear_companion_of()
                    .map(oi_kit_inference_nn::ParameterId::as_str),
                Some("read")
            );
            assert_eq!(
                members[3]
                    .linear_companion_of()
                    .map(oi_kit_inference_nn::ParameterId::as_str),
                Some("write")
            );
        }
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)] // Deliberate range-valued validation input.
    fn chunk_groups_reject_mismatched_companions_and_segments() {
        for sharding in [
            MemberSharding::PartitionedChunks {
                axis: 0,
                chunk_size: 0,
            },
            MemberSharding::PartitionedChunks {
                axis: 2,
                chunk_size: 128,
            },
            MemberSharding::PartitionedChunkSegments {
                axis: 0,
                segments: vec![],
                chunk_size: 128,
            },
            MemberSharding::PartitionedChunkSegments {
                axis: 0,
                segments: vec![0..130, 129..259],
                chunk_size: 128,
            },
            MemberSharding::PartitionedChunkSegments {
                axis: 0,
                segments: vec![0..260],
                chunk_size: 128,
            },
        ] {
            assert!(ParameterGroupSpec::partitioned(
                "bad",
                ParameterRole::FeedForwardIntermediate,
                3,
                [ParameterMemberSpec::new("weight", [259, 130], sharding)]
            )
            .is_err());
        }
        assert!(ParameterGroupSpec::partitioned(
            "bad",
            ParameterRole::FeedForwardIntermediate,
            3,
            [
                ParameterMemberSpec::new(
                    "weight",
                    [259, 130],
                    MemberSharding::PartitionedChunks {
                        axis: 0,
                        chunk_size: 128
                    }
                ),
                ParameterMemberSpec::new(
                    "scale",
                    [2, 2],
                    MemberSharding::PartitionedChunks {
                        axis: 0,
                        chunk_size: 1
                    }
                ),
            ]
        )
        .is_err());
    }

    #[test]
    fn gguf_chunk_expansion_uses_byte_coordinates_for_complete_encoded_blocks() {
        for (width, sharding, expected) in [
            (
                288,
                MemberSharding::PartitionedChunks {
                    axis: 1,
                    chunk_size: 128,
                },
                MemberSharding::PartitionedChunks {
                    axis: 1,
                    chunk_size: 136,
                },
            ),
            (
                576,
                MemberSharding::PartitionedChunkSegments {
                    axis: 1,
                    segments: vec![0..288, 288..576],
                    chunk_size: 128,
                },
                MemberSharding::PartitionedChunkSegments {
                    axis: 1,
                    segments: vec![0..306, 306..612],
                    chunk_size: 136,
                },
            ),
        ] {
            let group = ParameterGroupSpec::partitioned(
                "packed",
                ParameterRole::RowProjection,
                3,
                [ParameterMemberSpec::new("matrix", [4, width], sharding)],
            )
            .unwrap();
            let groups = expand_linear_format_parameter_groups(vec![group], |_| {
                Ok(Some(
                    LinearFormatSpec::unscaled(LinearFormat::GgufIQuant {
                        ggml_type: oi_kit_inference_gguf::GgmlType::Q8_0,
                        endian: oi_kit_inference_gguf::Endian::Little,
                    })
                    .unwrap(),
                ))
            })
            .unwrap();
            assert_eq!(groups[0].partition_units(), Some(3));
            assert_eq!(groups[0].members()[0].global_shape(), [4, width / 32 * 34]);
            assert_eq!(groups[0].members()[0].sharding(), &expected);
            assert_eq!(partition_chunk_range(306, 136, 2..3).unwrap(), 272..306);
        }
    }

    #[test]
    fn gguf_fused_segments_use_byte_coordinates() {
        for partitioned in [false, true] {
            let sharding = |segments| {
                if partitioned {
                    MemberSharding::PartitionedSegments { axis: 1, segments }
                } else {
                    MemberSharding::Segmented { axis: 1, segments }
                }
            };
            let member =
                ParameterMemberSpec::new("fused", [4, 512], sharding(vec![0..256, 256..512]));
            let group = if partitioned {
                ParameterGroupSpec::partitioned("fused", ParameterRole::Segmented, 4, [member])
            } else {
                ParameterGroupSpec::new("fused", ParameterRole::Segmented, [member])
            }
            .unwrap();
            let expanded = expand_linear_format_parameter_groups(vec![group], |_| {
                Ok(Some(
                    LinearFormatSpec::unscaled(LinearFormat::GgufIQuant {
                        ggml_type: oi_kit_inference_gguf::GgmlType::Q8_0,
                        endian: oi_kit_inference_gguf::Endian::Little,
                    })
                    .unwrap(),
                ))
            })
            .unwrap();
            assert_eq!(expanded[0].members()[0].global_shape(), [4, 544]);
            assert_eq!(
                expanded[0].members()[0].sharding(),
                &sharding(vec![0..272, 272..544])
            );
        }
    }

    #[test]
    fn encoded_partial_blocks_remain_whole_partition_units() {
        for (units, width, alignment, expected) in [
            (2, 8, 128, 1),
            (129, 1, 128, 1),
            (6, 64, 128, 3),
            (3, 128, 128, 3),
            (usize::MAX, 128, 128, usize::MAX),
        ] {
            assert_eq!(
                aligned_partition_units_with_tail("encoded", units, width, alignment).unwrap(),
                expected
            );
        }
        assert!(aligned_partition_units("packed", 129, 1, 128).is_err());
        for (units, width, alignment) in [(0, 1, 128), (1, 0, 128), (1, 1, 0)] {
            assert!(aligned_partition_units_with_tail("encoded", units, width, alignment).is_err());
        }
        let groups = vec![ParameterGroupSpec::partitioned(
            "partial",
            ParameterRole::FeedForwardIntermediate,
            aligned_partition_units_with_tail("partial", 130, 1, 128).unwrap(),
            [
                ParameterMemberSpec::new(
                    "read",
                    [130, 129],
                    MemberSharding::Partitioned { axis: 0 },
                ),
                ParameterMemberSpec::new(
                    "write",
                    [129, 130],
                    MemberSharding::Partitioned { axis: 1 },
                ),
            ],
        )
        .unwrap()];
        let format = LinearFormat::E4M3BlockFp8(
            BlockFp8Format::new(128, 128, BlockFp8ScaleEncoding::FloatingPoint).unwrap(),
        );
        let expanded = expand_linear_format_parameter_groups(groups, |member| {
            Ok(Some(
                LinearFormatSpec::scaled(
                    format,
                    oi_kit_inference_nn::ParameterSpec::trainable(format!(
                        "{}_scale",
                        member.target()
                    ))
                    .unwrap(),
                )
                .unwrap(),
            ))
        })
        .unwrap();
        assert_eq!(expanded[0].partition_units(), Some(1));
        assert_eq!(expanded[0].members()[0].global_shape(), [130, 129]);
        assert_eq!(expanded[0].members()[1].global_shape(), [2, 2]);
        assert_eq!(expanded[0].members()[2].global_shape(), [129, 130]);
        assert_eq!(expanded[0].members()[3].global_shape(), [2, 2]);
    }

    #[test]
    fn groups_reject_duplicate_physical_targets() {
        let error = ParameterGroupSpec::new(
            "attention",
            ParameterRole::AttentionHeads,
            [
                ParameterMemberSpec::new("q.weight", [8, 8], MemberSharding::Replicated),
                ParameterMemberSpec::new("q.weight", [8, 8], MemberSharding::Replicated),
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("repeats tensor target"));
    }

    #[test]
    fn group_partition_contract_is_explicit() {
        assert!(ParameterGroupSpec::new(
            "query",
            ParameterRole::AttentionHeads,
            [ParameterMemberSpec::new(
                "q.weight",
                [8, 8],
                MemberSharding::Partitioned { axis: 0 },
            )],
        )
        .is_err());
        assert!(ParameterGroupSpec::partitioned(
            "query",
            ParameterRole::AttentionHeads,
            4,
            [ParameterMemberSpec::new(
                "q.weight",
                [8, 8],
                MemberSharding::Partitioned { axis: 0 },
            )],
        )
        .is_ok());
    }

    #[test]
    fn preferred_partition_units_follow_every_physical_companion() {
        let group = partitioned_group_with_preferred_units(
            "experts.intermediate",
            ParameterRole::ExpertIntermediate,
            64,
            vec![
                ParameterMemberSpec::new(
                    "experts.up_proj",
                    [4, 64, 16],
                    MemberSharding::Partitioned { axis: 1 },
                ),
                ParameterMemberSpec::new(
                    "experts.down_proj",
                    [4, 16, 8],
                    MemberSharding::Partitioned { axis: 2 },
                ),
                ParameterMemberSpec::new(
                    "experts.down_proj_scales",
                    [4, 16, 2],
                    MemberSharding::Partitioned { axis: 2 },
                ),
            ],
        )
        .unwrap();

        assert_eq!(group.partition_units(), Some(2));
    }

    #[test]
    fn fp8_expansion_uses_architecture_declared_companion_identity() {
        let groups = vec![ParameterGroupSpec::partitioned(
            "query",
            ParameterRole::AttentionHeads,
            8,
            [ParameterMemberSpec::new(
                "opaque_matrix",
                [256, 256],
                MemberSharding::Partitioned { axis: 0 },
            )],
        )
        .unwrap()];
        let format = LinearFormat::E4M3BlockFp8(
            BlockFp8Format::new(128, 128, BlockFp8ScaleEncoding::Ue8m0).unwrap(),
        );

        let expanded = expand_linear_format_parameter_groups(groups, |_| {
            Ok(Some(
                LinearFormatSpec::scaled(
                    format,
                    oi_kit_inference_nn::ParameterSpec::trainable("opaque_scale").unwrap(),
                )
                .unwrap(),
            ))
        })
        .unwrap();
        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0].partition_units(), Some(2));
        assert_eq!(expanded[0].members().len(), 2);
        assert_eq!(
            expanded[0]
                .members()
                .iter()
                .map(ParameterMemberSpec::target)
                .collect::<Vec<_>>(),
            ["opaque_matrix", "opaque_scale"]
        );
        assert_eq!(expanded[0].members()[1].global_shape(), [2, 2]);
        assert_eq!(
            expanded[0].members()[1].sharding(),
            &MemberSharding::Partitioned { axis: 0 }
        );
    }
}
