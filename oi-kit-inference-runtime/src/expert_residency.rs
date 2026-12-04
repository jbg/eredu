//! Backend-neutral topology and checkpoint recipes for independent expert residency.

use oi_kit_inference_core::communication::{
    CollectiveBackend, CommunicationPeerCounts, CommunicationTensorMetadata, EvenGatherBackend,
    VariableAllToAllBackend,
};
use std::collections::{BTreeMap, BTreeSet};

use crate::{
    AddressableExpertRouteProvider, AddressableExpertRouteRequest, AddressableGatedProductBank,
    ExecutionGroupId, ExpertRouteCombination, ExpertRouteExchange, ParameterBankKey,
    PartitionCommunication, RoutedExpertTensorParallelOutput,
};
use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe, RecipeCatalog};
use oi_kit_inference_core::{
    balanced_contiguous_range, CollectiveGroupDescriptor, CollectiveGroupId, ParallelAxis,
    ParallelRankTopology,
};
use oi_kit_inference_nn::tensor_movement::ExpertRouteTensorMovement;
use oi_kit_inference_nn::Tensor;

/// Maps logical visits in one execution group to the physical cache units they consume.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertBankInvocations {
    owners: BTreeMap<usize, usize>,
    cache_by_owner: BTreeMap<usize, Vec<usize>>,
}

/// Invalid canonical bank ownership in the architecture's execution schedule.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ExpertBankInvocationError {
    /// A physical cache address names more than one canonical owner.
    #[error("expert cache unit {cache} has multiple canonical owners")]
    AmbiguousCacheUnit {
        /// The physical cache address.
        cache: usize,
    },
    /// No visit in the containing execution group consumes the declared owner.
    #[error("expert bank owner {group:?}/{owner} has no logical consumer")]
    UnreferencedOwner {
        /// Containing execution group.
        group: ExecutionGroupId,
        /// Canonical execution-unit index.
        owner: usize,
    },
}

impl ExpertBankInvocations {
    /// Joins a bank's canonical execution owners to the architecture's logical visits.
    /// The bank may use distinct cache addresses for multiple operations at one owner.
    /// Auxiliary groups outside the target's invocation map use their declared owners.
    pub fn new(
        group: &ExecutionGroupId,
        execution: Option<&crate::ExecutionUnitAddressMap>,
        owners: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, ExpertBankInvocationError> {
        let mut owner_by_cache = BTreeMap::new();
        for (owner, cache) in owners {
            if owner_by_cache
                .insert(cache, owner)
                .is_some_and(|previous| previous != owner)
            {
                return Err(ExpertBankInvocationError::AmbiguousCacheUnit { cache });
            }
        }
        let mut cache_by_owner = BTreeMap::<_, Vec<_>>::new();
        for (cache, owner) in owner_by_cache {
            cache_by_owner.entry(owner).or_default().push(cache);
        }
        let Some((execution, slot)) = execution.and_then(|execution| {
            let layout = execution.storage_layout();
            (0..layout.group_count())
                .find(|&slot| layout.group_id(slot) == Some(group))
                .map(|slot| (execution, slot))
        }) else {
            return Ok(Self {
                owners: cache_by_owner.keys().map(|&owner| (owner, owner)).collect(),
                cache_by_owner,
            });
        };
        let mut owners = BTreeMap::new();
        let mut consumed_owners = BTreeSet::new();
        for (ordinal, visit) in execution.logical_addresses().enumerate() {
            if visit.group() != slot {
                continue;
            }
            let owner = execution
                .local_location(ordinal)
                .expect("declared logical visit")
                .address()
                .index();
            if cache_by_owner.contains_key(&owner) {
                owners.insert(visit.index(), owner);
                consumed_owners.insert(owner);
            }
        }
        if let Some(owner) = cache_by_owner
            .keys()
            .find(|owner| !consumed_owners.contains(owner))
        {
            return Err(ExpertBankInvocationError::UnreferencedOwner {
                group: group.clone(),
                owner: *owner,
            });
        }
        Ok(Self {
            owners,
            cache_by_owner,
        })
    }

    /// Returns the canonical execution owner of the visit's bank parameters.
    pub fn owner(&self, visit: usize) -> Option<usize> {
        self.owners.get(&visit).copied()
    }

    /// Looks up the physical cache addresses used by one logical visit.
    pub fn cache_units(&self, visit: usize) -> &[usize] {
        self.owner(visit)
            .map_or(&[], |owner| self.cache_by_owner[&owner].as_slice())
    }

    /// Visits that invoke the bank, in logical order.
    pub fn visits(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.owners.keys().copied()
    }

    /// Selects each physical cache unit once for all visits assigned to a stage.
    pub fn select(&self, visits: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        visits
            .into_iter()
            .flat_map(|visit| self.cache_units(visit).iter().copied())
            .collect()
    }
}

/// Retained owner assignment used by both native construction and cold projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertOwnershipPolicy {
    Balanced,
}
impl ExpertOwnershipPolicy {
    fn range(
        self,
        count: usize,
        size: usize,
        rank: usize,
    ) -> Result<std::ops::Range<usize>, ExpertRealizationPlanError> {
        match self {
            Self::Balanced => balanced_contiguous_range(count, size, rank, false)
                .map_err(|error| ExpertRealizationPlanError::InvalidTopology(error.to_string())),
        }
    }
}

/// Complete architecture-derived ownership and rank-local bank construction plan.
///
/// The plan is deliberately independent of a concrete collective runtime. It
/// fixes the global-to-owner mapping once and carries the architecture's exact
/// rank-local construction specification for every routed execution unit.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertRealizationPlan<S> {
    ownership_policy: ExpertOwnershipPolicy,
    global_expert_count: usize,
    expert_parallel_size: usize,
    expert_parallel_rank: usize,
    owners: Vec<usize>,
    local_global_group_indices: Vec<usize>,
    collective_members: Vec<usize>,
    collective_local_rank: usize,
    unit_specs: BTreeMap<(ExecutionGroupId, usize), S>,
    replicated_units: BTreeSet<(ExecutionGroupId, usize)>,
}

impl<S> ExpertRealizationPlan<S> {
    /// Creates a balanced contiguous realization for one architecture rank.
    pub fn balanced(
        global_expert_count: usize,
        topology: ParallelRankTopology,
        unit_specs: BTreeMap<(ExecutionGroupId, usize), S>,
    ) -> Result<Self, ExpertRealizationPlanError> {
        if global_expert_count == 0 {
            return Err(ExpertRealizationPlanError::EmptyExpertBank);
        }
        if unit_specs.is_empty() {
            return Err(ExpertRealizationPlanError::EmptyUnitSchedule);
        }
        let ownership_policy = ExpertOwnershipPolicy::Balanced;
        let mut owners = vec![0; global_expert_count];
        for owner in 0..topology.expert_parallel_size() {
            let range = ownership_policy.range(
                global_expert_count,
                topology.expert_parallel_size(),
                owner,
            )?;
            owners[range].fill(owner);
        }
        let local = ownership_policy.range(
            global_expert_count,
            topology.expert_parallel_size(),
            topology.expert_parallel_rank(),
        )?;
        let collective = topology
            .subgroup(ParallelAxis::Expert)
            .map_err(|error| ExpertRealizationPlanError::InvalidTopology(error.to_string()))?;
        Ok(Self {
            ownership_policy,
            global_expert_count,
            expert_parallel_size: topology.expert_parallel_size(),
            expert_parallel_rank: topology.expert_parallel_rank(),
            owners,
            local_global_group_indices: local.collect(),
            collective_members: collective.global_ranks().to_vec(),
            collective_local_rank: collective.rank(),
            unit_specs,
            replicated_units: BTreeSet::new(),
        })
    }

    /// Projects the retained assignment policy without inventing local bank
    /// specifications. Physical unit columns are resolved separately from layout.
    pub fn project_local_groups(
        &self,
        topology: ParallelRankTopology,
    ) -> Result<Vec<usize>, ExpertRealizationPlanError> {
        self.ownership_policy
            .range(
                self.global_expert_count,
                topology.expert_parallel_size(),
                topology.expert_parallel_rank(),
            )
            .map(Iterator::collect)
    }

    /// Returns the checkpoint-global routed expert count used by preflight.
    pub const fn global_expert_count(&self) -> usize {
        self.global_expert_count
    }

    /// Returns the expert-axis rank count used to derive ownership.
    pub const fn expert_parallel_size(&self) -> usize {
        self.expert_parallel_size
    }

    /// Returns this rank's coordinate on the expert axis.
    pub const fn expert_parallel_rank(&self) -> usize {
        self.expert_parallel_rank
    }

    /// Returns one owner rank for every checkpoint-global expert identity.
    pub fn owners(&self) -> &[usize] {
        &self.owners
    }

    /// Returns this rank's global expert identities in owner-local order.
    pub fn local_global_group_indices(&self) -> &[usize] {
        &self.local_global_group_indices
    }

    /// Returns the exact rank-local bank specification for an execution unit.
    pub fn unit_spec(&self, owner_group: &str, owner_unit: usize) -> Option<&S> {
        self.unit_specs
            .iter()
            .find(|((group, unit), _)| group.as_str() == owner_group && *unit == owner_unit)
            .map(|(_, spec)| spec)
    }

    /// Returns whether the plan declares any routed unit in an execution group.
    pub fn has_routed_units_in_group(&self, owner_group: &str) -> bool {
        self.unit_specs
            .keys()
            .any(|(group, _)| group.as_str() == owner_group)
    }

    /// Returns every routed execution unit and its rank-local bank specification.
    pub fn unit_specs(&self) -> &BTreeMap<(ExecutionGroupId, usize), S> {
        &self.unit_specs
    }

    /// Retains exact per-invocation distribution from the admitted source catalog.
    /// Cache addresses are distinct from the enclosing logical decoder owner.
    pub fn with_catalog_distribution(
        mut self,
        catalog: &ExpertResidencyCatalog,
    ) -> Result<Self, String> {
        self.replicated_units.clear();
        for address in self.unit_specs.keys() {
            let mut distribution = None;
            for entry in catalog.units().iter().filter(|entry| {
                entry.owner_group() == &address.0 && entry.identity().unit() == address.1
            }) {
                if distribution.is_some_and(|previous| previous != entry.distribution()) {
                    return Err("provider invocation has inconsistent catalog distribution".into());
                }
                distribution = Some(entry.distribution());
            }
            match distribution
                .ok_or("provider invocation is absent from the distribution catalog")?
            {
                ExpertResidencyDistribution::Replicated => {
                    self.replicated_units.insert(address.clone());
                }
                ExpertResidencyDistribution::ExpertParallel => {}
            }
        }
        Ok(self)
    }

    /// Provider requests are already scoped to one bank/owner group.
    pub fn unit_is_replicated(&self, unit: usize) -> bool {
        self.replicated_units
            .iter()
            .any(|(_, candidate)| *candidate == unit)
    }

    /// Converts the unit specifications while retaining exact expert placement.
    pub fn try_map_unit_specs<T>(
        self,
        mut map: impl FnMut(S) -> Result<T, String>,
    ) -> Result<ExpertRealizationPlan<T>, String> {
        let unit_specs = self
            .unit_specs
            .into_iter()
            .map(|(address, spec)| map(spec).map(|mapped| (address, mapped)))
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        Ok(ExpertRealizationPlan {
            ownership_policy: self.ownership_policy,
            global_expert_count: self.global_expert_count,
            expert_parallel_size: self.expert_parallel_size,
            expert_parallel_rank: self.expert_parallel_rank,
            owners: self.owners,
            local_global_group_indices: self.local_global_group_indices,
            collective_members: self.collective_members,
            collective_local_rank: self.collective_local_rank,
            unit_specs,
            replicated_units: self.replicated_units,
        })
    }

    /// Translates the architecture's semantic route axis to an opaque generic group.
    pub fn collective_group(
        &self,
        id: CollectiveGroupId,
    ) -> Result<CollectiveGroupDescriptor, ExpertRealizationPlanError> {
        CollectiveGroupDescriptor::new(
            id,
            self.collective_members.clone(),
            self.collective_local_rank,
        )
        .map_err(|error| ExpertRealizationPlanError::InvalidTopology(error.to_string()))
    }
}

/// Failure while translating and executing one routed plan through generic mechanisms.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum RoutedMechanismExecutionError {
    /// Another owner rejected route validation or bank execution before return exchange.
    #[error("an expert owner rejected local provider work before reverse exchange")]
    ProviderRejected,
    /// The architecture plan did not contain the requested local bank member or unit.
    #[error("invalid routed mechanism plan: {0}")]
    InvalidPlan(String),
    /// A mechanism-only bank or collective operation failed.
    #[error("routed mechanism execution failed: {0}")]
    Mechanism(String),
    /// Original compute, storage, movement or completion failure.
    #[error("routed mechanism execution failed: {0}")]
    Source(#[source] oi_kit_inference_nn::Error),
}

impl oi_kit_inference_nn::ClassifiedError for RoutedMechanismExecutionError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            RoutedMechanismExecutionError::Source(source) => source.kind(),
            RoutedMechanismExecutionError::InvalidPlan(_) => BackendFailureKind::InvalidInput,
            _ => BackendFailureKind::Other,
        }
    }
}

impl From<RoutedMechanismExecutionError> for oi_kit_inference_nn::Error {
    fn from(error: RoutedMechanismExecutionError) -> Self {
        Self::classified(error)
    }
}

impl RoutedMechanismExecutionError {
    /// Retains a mechanism failure without erasing its typed cause.
    pub fn from_error(error: impl Into<oi_kit_inference_nn::Error>) -> Self {
        Self::Source(error.into())
    }
}

/// Architecture-owned peer counts for a forward expert dispatch and its return path.
///
/// Rows in `count_matrix` are source ranks and columns are destination ranks in
/// the selected opaque group's ordered membership. The backend never receives
/// that routing meaning: it sees only the lowered per-peer counts for one
/// variable-count exchange.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertRouteCountPlan {
    group: CollectiveGroupId,
    group_size: usize,
    local_rank: usize,
    count_matrix: Vec<usize>,
    forward: CommunicationPeerCounts,
    reverse: CommunicationPeerCounts,
}

impl ExpertRouteCountPlan {
    /// Validates count consensus and derives exact forward and reverse exchanges.
    pub fn from_consensus(
        group: CollectiveGroupId,
        local_rank: usize,
        local_send_counts: Vec<usize>,
        count_matrix: Vec<usize>,
    ) -> Result<Self, RoutedMechanismExecutionError> {
        let group_size = local_send_counts.len();
        if group_size == 0 || local_rank >= group_size {
            return Err(RoutedMechanismExecutionError::InvalidPlan(format!(
                "expert route rank {local_rank} is outside group size {group_size}"
            )));
        }
        let expected = group_size.checked_mul(group_size).ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route count matrix size overflowed usize".into(),
            )
        })?;
        if count_matrix.len() != expected {
            return Err(RoutedMechanismExecutionError::InvalidPlan(format!(
                "expert route count consensus has {} entries, expected {expected}",
                count_matrix.len()
            )));
        }
        let local_start = local_rank.checked_mul(group_size).ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route count row offset overflowed usize".into(),
            )
        })?;
        if count_matrix[local_start..local_start + group_size] != local_send_counts {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route count consensus changed the local send row".into(),
            ));
        }
        let receive = (0..group_size)
            .map(|source| count_matrix[source * group_size + local_rank])
            .collect::<Vec<_>>();
        local_send_counts
            .iter()
            .chain(&receive)
            .try_fold(0usize, |total, count| total.checked_add(*count))
            .ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert route peer count total overflowed usize".into(),
                )
            })?;
        let forward =
            CommunicationPeerCounts::new(local_send_counts.clone(), receive.clone(), group_size)
                .map_err(|error| RoutedMechanismExecutionError::InvalidPlan(error.to_string()))?;
        let reverse = CommunicationPeerCounts::new(receive, local_send_counts, group_size)
            .map_err(|error| RoutedMechanismExecutionError::InvalidPlan(error.to_string()))?;
        Ok(Self {
            group,
            group_size,
            local_rank,
            count_matrix,
            forward,
            reverse,
        })
    }

    /// Opaque communication group selected before model construction.
    pub const fn group(&self) -> CollectiveGroupId {
        self.group
    }

    /// Local position in the opaque group's ordered membership.
    pub const fn local_rank(&self) -> usize {
        self.local_rank
    }

    /// Ordered group cardinality.
    pub const fn group_size(&self) -> usize {
        self.group_size
    }

    /// Source-major count matrix produced by neutral count consensus.
    pub fn count_matrix(&self) -> &[usize] {
        &self.count_matrix
    }

    /// Destination-major counts for dispatching rows to their selected owners.
    pub const fn forward(&self) -> &CommunicationPeerCounts {
        &self.forward
    }

    /// Exact transpose direction returning owner results to source ranks.
    pub const fn reverse(&self) -> &CommunicationPeerCounts {
        &self.reverse
    }

    fn validate_rows(
        &self,
        rows: usize,
        direction: ExpertRouteExchangeDirection,
    ) -> Result<(), RoutedMechanismExecutionError> {
        let counts = match direction {
            ExpertRouteExchangeDirection::Forward => self.forward(),
            ExpertRouteExchangeDirection::Reverse => self.reverse(),
        };
        let expected = counts
            .send()
            .iter()
            .try_fold(0usize, |total, count| total.checked_add(*count));
        if expected != Some(rows) {
            return Err(RoutedMechanismExecutionError::InvalidPlan(format!(
                "expert route exchange planned {expected:?} send rows but payload has {rows}"
            )));
        }
        Ok(())
    }
}

/// Direction of one half of the architecture-owned expert exchange.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ExpertRouteExchangeDirection {
    /// Source rows are sent to their selected expert owners.
    Forward,
    /// Owner results are returned in the exact inverse peer layout.
    Reverse,
}

/// Destination-major route packing selected from architecture-global expert IDs.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertRoutePackingPlan {
    source_tokens: usize,
    routes_per_token: usize,
    send_counts: Vec<usize>,
    packed_route_positions: Vec<usize>,
    packed_token_indices: Vec<usize>,
    packed_global_experts: Vec<usize>,
    packed_owner_local_experts: Vec<usize>,
}

impl ExpertRoutePackingPlan {
    /// Validates route IDs and orders them stably by selected owner rank.
    pub fn new<S>(
        realization: &ExpertRealizationPlan<S>,
        source_tokens: usize,
        routes_per_token: usize,
        global_experts: &[usize],
    ) -> Result<Self, RoutedMechanismExecutionError> {
        if routes_per_token == 0
            || source_tokens.checked_mul(routes_per_token) != Some(global_experts.len())
        {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route IDs do not match source token and route cardinality".into(),
            ));
        }
        let mut owner_local = vec![0usize; realization.global_expert_count()];
        let mut next_local = vec![0usize; realization.expert_parallel_size()];
        for (global, owner) in realization.owners().iter().copied().enumerate() {
            let local = next_local.get_mut(owner).ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(format!(
                    "global expert {global} has owner {owner} outside the selected group"
                ))
            })?;
            owner_local[global] = *local;
            *local = local.checked_add(1).ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "owner-local expert identity overflowed usize".into(),
                )
            })?;
        }
        let mut send_counts = vec![0; realization.expert_parallel_size()];
        for (position, &global) in global_experts.iter().enumerate() {
            let &owner = realization.owners().get(global).ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(format!(
                    "route position {position} selects invalid global expert {global}"
                ))
            })?;
            send_counts[owner] += 1;
        }
        let mut next = Vec::with_capacity(send_counts.len());
        let mut offset = 0;
        for &count in &send_counts {
            next.push(offset);
            offset += count;
        }
        // Each owner's cursor advances in source order within its exact peer block.
        let mut packed_route_positions = vec![0; global_experts.len()];
        let mut packed_token_indices = vec![0; global_experts.len()];
        let mut packed_global_experts = vec![0; global_experts.len()];
        let mut packed_owner_local_experts = vec![0; global_experts.len()];
        for (token, selections) in global_experts.chunks_exact(routes_per_token).enumerate() {
            for (slot, &global) in selections.iter().enumerate() {
                let cursor = &mut next[realization.owners()[global]];
                let packed = *cursor;
                *cursor += 1;
                packed_route_positions[packed] = token * routes_per_token + slot;
                packed_token_indices[packed] = token;
                packed_global_experts[packed] = global;
                packed_owner_local_experts[packed] = owner_local[global];
            }
        }
        Ok(Self {
            source_tokens,
            routes_per_token,
            send_counts,
            packed_route_positions,
            packed_token_indices,
            packed_global_experts,
            packed_owner_local_experts,
        })
    }

    /// Source token rows before route expansion.
    pub const fn source_tokens(&self) -> usize {
        self.source_tokens
    }

    /// Selected expert slots per source token.
    pub const fn routes_per_token(&self) -> usize {
        self.routes_per_token
    }

    /// Exact destination-major route counts, including idle peers.
    pub fn send_counts(&self) -> &[usize] {
        &self.send_counts
    }

    /// Original flattened route positions in destination-major transport order.
    pub fn packed_route_positions(&self) -> &[usize] {
        &self.packed_route_positions
    }

    /// Source token row for every packed route.
    pub fn packed_token_indices(&self) -> &[usize] {
        &self.packed_token_indices
    }

    /// Architecture-global expert identity for every packed route.
    pub fn packed_global_experts(&self) -> &[usize] {
        &self.packed_global_experts
    }

    /// Dense owner-local expert identity for grouped execution.
    pub fn packed_owner_local_experts(&self) -> &[usize] {
        &self.packed_owner_local_experts
    }
}

/// Performs one neutral count-consensus gather before any variable exchange.
#[allow(clippy::too_many_arguments)]
pub fn agree_expert_route_counts<B, G, R, I>(
    group: CollectiveGroupId,
    local_rank: usize,
    local_send_counts: Vec<usize>,
    communication: &PartitionCommunication<B, G, R, I>,
    executor: &B::Executor,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<ExpertRouteCountPlan, RoutedMechanismExecutionError>
where
    B: EvenGatherBackend,
    G: std::borrow::Borrow<B::CommunicationGroup>,
    R: std::borrow::Borrow<B::CommunicationRoute>,
    I: CommunicationTensorMetadata<B>,
{
    let group_size = local_send_counts.len();
    let descriptor = communication
        .manifest()
        .groups()
        .iter()
        .find(|candidate| candidate.id() == group)
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert count-consensus group is absent from the communication manifest".into(),
            )
        })?;
    if descriptor.members().len() != group_size || descriptor.local_index() != Some(local_rank) {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert count consensus differs from opaque group membership".into(),
        ));
    }
    let shape = [i32::try_from(group_size).map_err(|_| {
        RoutedMechanismExecutionError::InvalidPlan(
            "expert route group size exceeds i32 tensor geometry".into(),
        )
    })?];
    let values = local_send_counts
        .iter()
        .map(|count| {
            i32::try_from(*count).map_err(|_| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert route count exceeds i32 consensus geometry".into(),
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let local = B::Tensor::from_i32_slice(&values, &shape, context)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let gathered = communication
        .all_gather_even(local, 0, group, executor)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let matrix = gathered
        .to_i32_vec(context)
        .map_err(RoutedMechanismExecutionError::from_error)?
        .into_iter()
        .map(|count| {
            usize::try_from(count).map_err(|_| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert route count consensus returned a negative count".into(),
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    ExpertRouteCountPlan::from_consensus(group, local_rank, local_send_counts, matrix)
}

/// Exchanges already packed expert rows through an opaque generic mechanism.
#[allow(clippy::too_many_arguments)]
pub fn exchange_expert_rows<B, G, R, I>(
    counts: &ExpertRouteCountPlan,
    direction: ExpertRouteExchangeDirection,
    value: B::Tensor,
    communication: &PartitionCommunication<B, G, R, I>,
    executor: &B::Executor,
) -> Result<B::Tensor, RoutedMechanismExecutionError>
where
    B: VariableAllToAllBackend,
    G: std::borrow::Borrow<B::CommunicationGroup>,
    R: std::borrow::Borrow<B::CommunicationRoute>,
    I: CommunicationTensorMetadata<B>,
{
    let descriptor = communication
        .manifest()
        .groups()
        .iter()
        .find(|candidate| candidate.id() == counts.group())
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route group is absent from the communication manifest".into(),
            )
        })?;
    if descriptor.members().len() != counts.group_size()
        || descriptor.local_index() != Some(counts.local_rank())
    {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert route count plan differs from opaque group membership".into(),
        ));
    }
    let maximum = descriptor
        .requirements()
        .operations()
        .iter()
        .find(|requirement| {
            requirement.operation()
                == oi_kit_inference_core::communication::CommunicationOperation::VariableAllToAll
        })
        .and_then(|requirement| requirement.limits())
        .and_then(|limits| limits.max_count_per_peer())
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route group omitted variable-count exchange limits".into(),
            )
        })?;
    if counts
        .forward()
        .send()
        .iter()
        .chain(counts.forward().receive())
        .any(|count| *count > maximum)
    {
        return Err(RoutedMechanismExecutionError::InvalidPlan(format!(
            "expert route peer count exceeds selected maximum {maximum}"
        )));
    }
    let shape = value.shape();
    let rows = shape
        .first()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route payload must have a nonnegative leading row dimension".into(),
            )
        })?;
    counts.validate_rows(rows, direction)?;
    let peer_counts = match direction {
        ExpertRouteExchangeDirection::Forward => counts.forward(),
        ExpertRouteExchangeDirection::Reverse => counts.reverse(),
    };
    let expected_rows = peer_counts
        .receive()
        .iter()
        .try_fold(0usize, |total, count| {
            total.checked_add(*count).ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert route receive row count overflowed".into(),
                )
            })
        })?;
    let output = communication
        .variable_all_to_all(value, peer_counts, 0, counts.group(), executor)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let actual_rows = output
        .shape()
        .first()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            RoutedMechanismExecutionError::Mechanism(
                "expert route exchange returned an invalid leading row dimension".into(),
            )
        })?;
    if actual_rows != expected_rows {
        return Err(RoutedMechanismExecutionError::Mechanism(format!(
            "expert route exchange returned {actual_rows} rows, expected {expected_rows}"
        )));
    }
    Ok(output)
}

/// Shared provider-work vote for exchanged and replicated invocations. Every
/// participant enters TP, EP and optional pipeline-wave agreement in that order.
pub fn agree_partition_provider_work<B, G, R, I>(
    communication: &PartitionCommunication<B, G, R, I>,
    executor: &B::Executor,
    tensor_group: Option<CollectiveGroupId>,
    expert_group: CollectiveGroupId,
    wave_group: Option<CollectiveGroupId>,
    local_success: bool,
) -> Result<bool, RoutedMechanismExecutionError>
where
    B: oi_kit_inference_core::communication::FailureAgreementBackend,
    G: std::borrow::Borrow<B::CommunicationGroup>,
    R: std::borrow::Borrow<B::CommunicationRoute>,
    I: CommunicationTensorMetadata<B>,
{
    let tensor = tensor_group.map_or(Ok(local_success), |group| {
        crate::PartitionCommitAgreement::agree_phase(
            &mut crate::OpaqueFailureAgreement,
            communication,
            group,
            crate::DistributedExecutionPhase::Execution,
            local_success,
            executor,
        )
        .map_err(RoutedMechanismExecutionError::from_error)
    });
    // A TP rejection must still reach the EP owners before any participant
    // returns. Inactive pipeline waves use this same ordered pair of votes.
    let expert = crate::PartitionCommitAgreement::agree_phase(
        &mut crate::OpaqueFailureAgreement,
        communication,
        expert_group,
        crate::DistributedExecutionPhase::Execution,
        matches!(tensor, Ok(true)),
        executor,
    )
    .map_err(RoutedMechanismExecutionError::from_error);
    let owners = match (tensor, expert) {
        (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        (Ok(tensor), Ok(expert)) => Ok(tensor && expert),
    };
    let wave = wave_group.map_or(Ok(matches!(owners, Ok(true))), |group| {
        crate::PartitionCommitAgreement::agree_phase(
            &mut crate::OpaqueFailureAgreement,
            communication,
            group,
            crate::DistributedExecutionPhase::Execution,
            matches!(owners, Ok(true)),
            executor,
        )
        .map_err(RoutedMechanismExecutionError::from_error)
    });
    match (owners, wave) {
        (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        (Ok(owners), Ok(wave)) => Ok(owners && wave),
    }
}

/// Borrowed opaque communication adapter for one half of expert exchange.
///
/// Integer metadata uses the same selected variable-count operation as tensor
/// rows, so manifest dtype/count/shape validation and exact completion remain
/// centralized in [`PartitionCommunication`].
pub struct PartitionExpertRouteExchange<'a, B, G, R, I>
where
    B: VariableAllToAllBackend,
{
    counts: &'a ExpertRouteCountPlan,
    direction: ExpertRouteExchangeDirection,
    provider_tensor_group: Option<CollectiveGroupId>,
    provider_wave_group: Option<CollectiveGroupId>,
    communication: &'a PartitionCommunication<B, G, R, I>,
    executor: &'a B::Executor,
    context: &'a <B::Tensor as Tensor>::Context,
}

impl<'a, B, G, R, I> PartitionExpertRouteExchange<'a, B, G, R, I>
where
    B: VariableAllToAllBackend,
{
    /// Binds one checked direction to already realized opaque resources.
    pub const fn new(
        counts: &'a ExpertRouteCountPlan,
        direction: ExpertRouteExchangeDirection,
        communication: &'a PartitionCommunication<B, G, R, I>,
        executor: &'a B::Executor,
        context: &'a <B::Tensor as Tensor>::Context,
    ) -> Self {
        Self {
            counts,
            direction,
            provider_tensor_group: None,
            provider_wave_group: None,
            communication,
            executor,
            context,
        }
    }

    /// Retains the selected tensor group for the local-work vote preceding EP
    /// return exchange. Validation and idle owners participate in both votes.
    pub const fn with_provider_tensor_group(mut self, group: Option<CollectiveGroupId>) -> Self {
        self.provider_tensor_group = group;
        self
    }

    /// Binds every active and inactive participant in a shared pipeline wave.
    pub const fn with_provider_wave_group(mut self, group: Option<CollectiveGroupId>) -> Self {
        self.provider_wave_group = group;
        self
    }

    fn expected_counts(&self) -> &CommunicationPeerCounts {
        match self.direction {
            ExpertRouteExchangeDirection::Forward => self.counts.forward(),
            ExpertRouteExchangeDirection::Reverse => self.counts.reverse(),
        }
    }
}

impl<B, G, R, I> ExpertRouteExchange<B::Tensor> for PartitionExpertRouteExchange<'_, B, G, R, I>
where
    B: VariableAllToAllBackend + oi_kit_inference_core::communication::FailureAgreementBackend,
    G: std::borrow::Borrow<B::CommunicationGroup>,
    R: std::borrow::Borrow<B::CommunicationRoute>,
    I: CommunicationTensorMetadata<B>,
{
    type Error = RoutedMechanismExecutionError;

    fn agree_provider_success(&mut self, local_success: bool) -> Result<bool, Self::Error> {
        agree_partition_provider_work(
            self.communication,
            self.executor,
            self.provider_tensor_group,
            self.counts.group(),
            self.provider_wave_group,
            local_success,
        )
    }

    fn exchange_tensor(
        &mut self,
        counts: &CommunicationPeerCounts,
        value: B::Tensor,
    ) -> Result<B::Tensor, Self::Error> {
        if counts != self.expected_counts() {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route exchange received counts for the wrong direction".into(),
            ));
        }
        exchange_expert_rows(
            self.counts,
            self.direction,
            value,
            self.communication,
            self.executor,
        )
    }

    fn exchange_indices(
        &mut self,
        counts: &CommunicationPeerCounts,
        values: Vec<usize>,
    ) -> Result<Vec<usize>, Self::Error> {
        if counts != self.expected_counts() {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route metadata received counts for the wrong direction".into(),
            ));
        }
        let values = values
            .into_iter()
            .map(|value| {
                i32::try_from(value).map_err(|_| {
                    RoutedMechanismExecutionError::InvalidPlan(
                        "expert route metadata exceeds i32 transport geometry".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rows = i32::try_from(values.len()).map_err(|_| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route metadata row count exceeds i32 geometry".into(),
            )
        })?;
        let tensor = B::Tensor::from_i32_slice(&values, &[rows, 1], self.context)
            .map_err(RoutedMechanismExecutionError::from_error)?;
        let exchanged = exchange_expert_rows(
            self.counts,
            self.direction,
            tensor,
            self.communication,
            self.executor,
        )?;
        // Metadata is resolved on the host below. Complete the selected native
        // dependency on every participant first, including peers whose exact
        // exchange has zero rows. Otherwise an empty peer can advance to the
        // next world-backed collective while a non-empty peer is still
        // materializing this exchange.
        self.communication
            .complete_execution_dependencies(std::iter::once(&exchanged), self.executor)
            .map_err(RoutedMechanismExecutionError::from_error)?;
        exchanged
            .to_i32_vec(self.context)
            .map_err(RoutedMechanismExecutionError::from_error)?
            .into_iter()
            .map(|value| {
                usize::try_from(value).map_err(|_| {
                    RoutedMechanismExecutionError::Mechanism(
                        "expert route exchange returned negative metadata".into(),
                    )
                })
            })
            .collect()
    }
}

/// Forces the shared exchange engine through its complete-output provider path.
struct CompleteRouteProvider<'a, P>(&'a mut P);

impl<T, P> AddressableExpertRouteProvider<T> for CompleteRouteProvider<'_, P>
where
    P: AddressableExpertRouteProvider<T>,
{
    type Error = P::Error;

    fn execute_addressable_routes(
        &mut self,
        request: AddressableExpertRouteRequest<'_, T>,
    ) -> Result<T, Self::Error> {
        self.0.execute_addressable_routes(request)
    }

    fn execute_addressable_routes_tensor_parallel(
        &mut self,
        request: AddressableExpertRouteRequest<'_, T>,
    ) -> Result<RoutedExpertTensorParallelOutput<T>, Self::Error> {
        self.0
            .execute_addressable_routes(request)
            .map(RoutedExpertTensorParallelOutput::Complete)
    }
}

/// Executes a complete architecture-owned expert dispatch and return protocol.
///
/// The caller supplies architecture-selected destination-major packing and
/// source-major count consensus. All structural relationships are checked
/// before tensor movement, provider execution, or communication. The local
/// provider receives one route per row and applies its coefficient; duplicate
/// source-token routes are combined additively only after the exact reverse
/// permutation has been verified.
#[allow(clippy::too_many_arguments)]
pub fn execute_expert_route_exchange<S, T, M, X, P>(
    realization: &ExpertRealizationPlan<S>,
    packing: &ExpertRoutePackingPlan,
    counts: &ExpertRouteCountPlan,
    input: &T,
    selected_scores: &T,
    coefficients: &T,
    invocation: crate::ExpertRouteInvocation,
    movement: &mut M,
    forward: &mut X,
    reverse: &mut X,
    provider: &mut P,
) -> Result<T, RoutedMechanismExecutionError>
where
    M: ExpertRouteTensorMovement<T>,
    M::Error: std::fmt::Display,
    X: ExpertRouteExchange<T>,
    X::Error: std::fmt::Display,
    P: AddressableExpertRouteProvider<T>,
    P::Error: std::fmt::Display,
{
    let mut provider = CompleteRouteProvider(provider);
    match execute_expert_route_exchange_tensor_parallel(
        realization,
        packing,
        counts,
        input,
        selected_scores,
        coefficients,
        invocation,
        movement,
        forward,
        reverse,
        &mut provider,
    )? {
        RoutedExpertTensorParallelOutput::Complete(output) => Ok(output),
        RoutedExpertTensorParallelOutput::Partial(_) => {
            Err(RoutedMechanismExecutionError::InvalidPlan(
                "complete expert exchange received an unconsumed tensor-parallel partial".into(),
            ))
        }
    }
}

/// Executes an architecture-owned expert dispatch without collapsing TP work.
///
/// Both the rank-local activation contribution and its optional replicated
/// selection-weighted down bias traverse the exact inverse route permutation.
/// The returned partial is still awaiting the caller's tensor all-sum; adding
/// `post_reduce` before that sum would multiply the bias by the TP group size.
#[allow(clippy::too_many_arguments)]
pub fn execute_expert_route_exchange_tensor_parallel<S, T, M, X, P>(
    realization: &ExpertRealizationPlan<S>,
    packing: &ExpertRoutePackingPlan,
    counts: &ExpertRouteCountPlan,
    input: &T,
    selected_scores: &T,
    coefficients: &T,
    invocation: crate::ExpertRouteInvocation,
    movement: &mut M,
    forward: &mut X,
    reverse: &mut X,
    provider: &mut P,
) -> Result<RoutedExpertTensorParallelOutput<T>, RoutedMechanismExecutionError>
where
    M: ExpertRouteTensorMovement<T>,
    M::Error: std::fmt::Display,
    X: ExpertRouteExchange<T>,
    X::Error: std::fmt::Display,
    P: AddressableExpertRouteProvider<T>,
    P::Error: std::fmt::Display,
{
    if invocation.output_dimensions == 0 {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert output width must be positive".into(),
        ));
    }
    validate_expert_route_execution(
        realization,
        packing,
        counts,
        input,
        selected_scores,
        coefficients,
        movement,
    )?;

    let output_rows = match invocation.combination {
        ExpertRouteCombination::CoefficientWeightedSum => packing.source_tokens(),
        ExpertRouteCombination::PerSelection => packing
            .source_tokens()
            .checked_mul(packing.routes_per_token())
            .ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert selection output row count overflowed".into(),
                )
            })?,
    };

    let packed_input = movement
        .gather_rows(input, packing.packed_token_indices())
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let packed_scores = movement
        .gather_route_values(selected_scores, packing.packed_route_positions())
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let packed_coefficients = movement
        .gather_route_values(coefficients, packing.packed_route_positions())
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let packed_rows = packing.packed_route_positions().len();
    let hidden = movement.shape(input)[1];
    validate_packed_tensor_shape(movement, &packed_input, packed_rows, Some(hidden), "input")?;
    validate_packed_tensor_shape(movement, &packed_scores, packed_rows, Some(1), "scores")?;
    validate_packed_tensor_shape(
        movement,
        &packed_coefficients,
        packed_rows,
        Some(1),
        "coefficients",
    )?;

    let received_global_experts = forward
        .exchange_indices(counts.forward(), packing.packed_global_experts().to_vec())
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let received_local_experts = forward
        .exchange_indices(
            counts.forward(),
            packing.packed_owner_local_experts().to_vec(),
        )
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let received_route_tags = forward
        .exchange_indices(counts.forward(), packing.packed_route_positions().to_vec())
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let received_input = forward
        .exchange_tensor(counts.forward(), packed_input)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let received_scores = forward
        .exchange_tensor(counts.forward(), packed_scores)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let received_coefficients = forward
        .exchange_tensor(counts.forward(), packed_coefficients)
        .map_err(RoutedMechanismExecutionError::from_error)?;

    let local = (|| {
        let received_rows = counts
            .forward()
            .receive()
            .iter()
            .try_fold(0usize, |total, count| total.checked_add(*count))
            .ok_or_else(|| {
                RoutedMechanismExecutionError::InvalidPlan(
                    "expert route receive row count overflowed usize".into(),
                )
            })?;
        if received_global_experts.len() != received_rows
            || received_local_experts.len() != received_rows
            || received_route_tags.len() != received_rows
        {
            return Err(RoutedMechanismExecutionError::Mechanism(format!(
                "expert route metadata returned ({}, {}, {}) rows, expected {received_rows}",
                received_global_experts.len(),
                received_local_experts.len(),
                received_route_tags.len()
            )));
        }
        validate_packed_tensor_shape(
            movement,
            &received_input,
            received_rows,
            Some(hidden),
            "received input",
        )?;
        validate_packed_tensor_shape(
            movement,
            &received_scores,
            received_rows,
            Some(1),
            "received scores",
        )?;
        validate_packed_tensor_shape(
            movement,
            &received_coefficients,
            received_rows,
            Some(1),
            "received coefficients",
        )?;
        validate_received_expert_identities(
            realization,
            &received_global_experts,
            &received_local_experts,
        )?;

        let output = provider
            .execute_addressable_routes_tensor_parallel(AddressableExpertRouteRequest {
                unit_origins: crate::RoutedUnitOrigins::new(
                    counts.forward().receive(),
                    &received_route_tags,
                    packing.routes_per_token(),
                )
                .map_err(RoutedMechanismExecutionError::from_error)?,
                bank: invocation.bank,
                unit: invocation.unit,
                input: &received_input,
                global_experts: &received_global_experts,
                owner_local_experts: &received_local_experts,
                selected_scores: &received_scores,
                coefficients: &received_coefficients,
                pass: invocation.pass,
                access: invocation.pass.parameter_bank_access(),
                combination: invocation.combination,
            })
            .map_err(RoutedMechanismExecutionError::from_error)?;
        let (complete, reducible, post_reduce) = match output {
            RoutedExpertTensorParallelOutput::Complete(output) => (true, output, None),
            RoutedExpertTensorParallelOutput::Partial(output) => {
                let (reducible, post_reduce) = output.into_parts();
                (false, reducible, post_reduce)
            }
        };
        validate_packed_tensor_shape(
            movement,
            &reducible,
            received_rows,
            Some(invocation.output_dimensions),
            "provider activation contribution",
        )?;
        if let Some(bias) = post_reduce.as_ref() {
            validate_packed_tensor_shape(
                movement,
                bias,
                received_rows,
                Some(invocation.output_dimensions),
                "provider post-reduction bias",
            )?;
        }

        Ok((complete, reducible, post_reduce))
    })();
    // Every owner reaches the vote, even if its bank or local output validation
    // failed. The originating rank keeps its exact cause; peers get a typed
    // rejection before submitting reverse exchange.
    let agreed = forward
        .agree_provider_success(local.is_ok())
        .map_err(RoutedMechanismExecutionError::from_error);
    let (complete, reducible, post_reduce) = match (local, agreed) {
        (Err(error), _) => return Err(error),
        (Ok(_), Err(error)) => return Err(error),
        (Ok(_), Ok(false)) => return Err(RoutedMechanismExecutionError::ProviderRejected),
        (Ok(output), Ok(true)) => output,
    };

    let returned = reverse
        .exchange_tensor(counts.reverse(), reducible)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let returned_bias = post_reduce
        .map(|bias| {
            reverse
                .exchange_tensor(counts.reverse(), bias)
                .map_err(RoutedMechanismExecutionError::from_error)
        })
        .transpose()?;
    let returned_route_tags = reverse
        .exchange_indices(counts.reverse(), received_route_tags)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    validate_packed_tensor_shape(
        movement,
        &returned,
        packed_rows,
        Some(invocation.output_dimensions),
        "returned output",
    )?;
    if let Some(bias) = returned_bias.as_ref() {
        validate_packed_tensor_shape(
            movement,
            bias,
            packed_rows,
            Some(invocation.output_dimensions),
            "returned post-reduction bias",
        )?;
    }
    if returned_route_tags != packing.packed_route_positions() {
        return Err(RoutedMechanismExecutionError::Mechanism(
            "expert route return order differs from the dispatched route permutation".into(),
        ));
    }
    // Transport preserves peer order. Sequential accumulation instead follows
    // the architecture-global expert order, independently for every token.
    let (returned, returned_bias, destinations) = if invocation.combination
        == ExpertRouteCombination::PerSelection
    {
        // The verified inverse permutation restores each unique slot;
        // no coefficient multiplication or expert summation occurs here.
        (
            returned,
            returned_bias,
            packing.packed_route_positions().to_vec(),
        )
    } else if invocation.reduction == oi_kit_inference_nn::GroupReduction::SequentialGroupOrder {
        let mut order = (0..packed_rows).collect::<Vec<_>>();
        order.sort_by_key(|row| packing.packed_global_experts()[*row]);
        let returned = movement
            .gather_rows(&returned, &order)
            .map_err(RoutedMechanismExecutionError::from_error)?;
        let returned_bias = returned_bias
            .map(|bias| movement.gather_rows(&bias, &order))
            .transpose()
            .map_err(RoutedMechanismExecutionError::from_error)?;
        let destinations = order
            .iter()
            .map(|row| packing.packed_token_indices()[*row])
            .collect::<Vec<_>>();
        (returned, returned_bias, destinations)
    } else {
        (
            returned,
            returned_bias,
            packing.packed_token_indices().to_vec(),
        )
    };
    let output = movement
        .scatter_add_rows(returned, &destinations, output_rows, invocation.reduction)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let post_reduce = returned_bias
        .map(|bias| {
            movement
                .scatter_add_rows(bias, &destinations, output_rows, invocation.reduction)
                .map_err(RoutedMechanismExecutionError::from_error)
        })
        .transpose()?;
    Ok(if complete {
        RoutedExpertTensorParallelOutput::Complete(output)
    } else {
        RoutedExpertTensorParallelOutput::Partial(
            oi_kit_inference_nn::TensorParallelGroupedOutput::new(output, post_reduce),
        )
    })
}

fn validate_received_expert_identities<S>(
    realization: &ExpertRealizationPlan<S>,
    global_experts: &[usize],
    owner_local_experts: &[usize],
) -> Result<(), RoutedMechanismExecutionError> {
    if global_experts.len() != owner_local_experts.len() {
        return Err(RoutedMechanismExecutionError::Mechanism(
            "expert route global and owner-local identity counts differ".into(),
        ));
    }
    let local_globals = realization.local_global_group_indices();
    for (row, (&global, &owner_local)) in global_experts.iter().zip(owner_local_experts).enumerate()
    {
        if local_globals.get(owner_local) != Some(&global)
            || realization.owners().get(global) != Some(&realization.expert_parallel_rank())
        {
            return Err(RoutedMechanismExecutionError::Mechanism(format!(
                "expert route row {row} maps global expert {global} to invalid owner-local identity {owner_local}"
            )));
        }
    }
    Ok(())
}

fn validate_expert_route_execution<S, T, M>(
    realization: &ExpertRealizationPlan<S>,
    packing: &ExpertRoutePackingPlan,
    counts: &ExpertRouteCountPlan,
    input: &T,
    selected_scores: &T,
    coefficients: &T,
    movement: &M,
) -> Result<(), RoutedMechanismExecutionError>
where
    M: ExpertRouteTensorMovement<T>,
{
    if counts.group_size() != realization.expert_parallel_size()
        || counts.local_rank() != realization.expert_parallel_rank()
        || counts.group_size() != packing.send_counts().len()
        || counts.forward().send() != packing.send_counts()
    {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert route packing differs from count consensus".into(),
        ));
    }
    let route_count = packing
        .source_tokens()
        .checked_mul(packing.routes_per_token())
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route cardinality overflowed usize".into(),
            )
        })?;
    let arrays = [
        packing.packed_route_positions(),
        packing.packed_token_indices(),
        packing.packed_global_experts(),
        packing.packed_owner_local_experts(),
    ];
    if arrays.iter().any(|values| values.len() != route_count) {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert route packing arrays have inconsistent cardinality".into(),
        ));
    }
    let mut owner_local = vec![0usize; realization.global_expert_count()];
    let mut next_local = vec![0usize; realization.expert_parallel_size()];
    for (global, owner) in realization.owners().iter().copied().enumerate() {
        let local = next_local.get_mut(owner).ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert realization contains an owner outside its selected group".into(),
            )
        })?;
        owner_local[global] = *local;
        *local = local.checked_add(1).ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "owner-local expert identity overflowed usize".into(),
            )
        })?;
    }
    let mut packed_offset = 0usize;
    for (owner, owner_count) in packing.send_counts().iter().copied().enumerate() {
        let end = packed_offset.checked_add(owner_count).ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(
                "expert route owner block overflowed usize".into(),
            )
        })?;
        for packed in packed_offset..end {
            let global = packing.packed_global_experts()[packed];
            if realization.owners().get(global) != Some(&owner)
                || owner_local.get(global) != packing.packed_owner_local_experts().get(packed)
            {
                return Err(RoutedMechanismExecutionError::InvalidPlan(
                    "expert route packing changed expert ownership or local identity".into(),
                ));
            }
        }
        packed_offset = end;
    }
    if packed_offset != route_count {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert route owner blocks do not consume every packed row".into(),
        ));
    }
    let mut seen = vec![false; route_count];
    for (packed, position) in packing.packed_route_positions().iter().copied().enumerate() {
        if position >= route_count || std::mem::replace(&mut seen[position], true) {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route packing is not an exact route permutation".into(),
            ));
        }
        if packing.packed_token_indices()[packed] != position / packing.routes_per_token() {
            return Err(RoutedMechanismExecutionError::InvalidPlan(
                "expert route packing changed source-token association".into(),
            ));
        }
    }
    let input_shape = movement.shape(input);
    let selection_shape = [packing.source_tokens(), packing.routes_per_token()];
    if input_shape.len() != 2 || input_shape.first() != Some(&packing.source_tokens()) {
        return Err(RoutedMechanismExecutionError::InvalidPlan(format!(
            "expert route input shape {input_shape:?} is not [source_tokens, hidden]"
        )));
    }
    if movement.shape(selected_scores) != selection_shape
        || movement.shape(coefficients) != selection_shape
    {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "expert route score and coefficient shapes differ from route geometry".into(),
        ));
    }
    Ok(())
}

fn validate_packed_tensor_shape<T, M>(
    movement: &M,
    value: &T,
    rows: usize,
    trailing: Option<usize>,
    name: &str,
) -> Result<(), RoutedMechanismExecutionError>
where
    M: ExpertRouteTensorMovement<T>,
{
    let shape = movement.shape(value);
    if shape.len() != 2
        || shape.first() != Some(&rows)
        || trailing.is_some_and(|trailing| shape.get(1) != Some(&trailing))
    {
        return Err(RoutedMechanismExecutionError::Mechanism(format!(
            "expert route {name} has invalid shape {shape:?}"
        )));
    }
    Ok(())
}

/// Executes an architecture-owned route through generic bank, grouped, and collective mechanisms.
#[allow(clippy::too_many_arguments)]
pub fn execute_routed_gated_product<B, P>(
    plan: &ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
    owner_group: &str,
    bank_id: crate::RoutedBankId,
    owner_unit: usize,
    local_bank_member: usize,
    input: &B::Tensor,
    routes: &oi_kit_inference_nn::GroupSelection<B::Tensor>,
    bank: &mut P,
    collective: &CollectiveGroupDescriptor,
    group: &B::Group,
    executor: &B::Executor,
    context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
) -> Result<B::Tensor, RoutedMechanismExecutionError>
where
    B: oi_kit_inference_nn::GroupedNeuralBackend + CollectiveBackend,
    P: AddressableGatedProductBank<B>,
    P::Error: std::fmt::Display,
    B::CollectiveError: std::fmt::Display,
{
    let expected = plan
        .collective_group(collective.id())
        .map_err(|error| RoutedMechanismExecutionError::InvalidPlan(error.to_string()))?;
    if &expected != collective {
        return Err(RoutedMechanismExecutionError::InvalidPlan(
            "collective membership does not match the architecture route plan".into(),
        ));
    }
    let global_member = plan
        .local_global_group_indices()
        .get(local_bank_member)
        .copied()
        .ok_or_else(|| {
            RoutedMechanismExecutionError::InvalidPlan(format!(
                "local bank member {local_bank_member} is outside the selected bank"
            ))
        })?;
    let spec = plan.unit_spec(owner_group, owner_unit).ok_or_else(|| {
        RoutedMechanismExecutionError::InvalidPlan(format!(
            "execution unit {owner_group:?}/{owner_unit} has no grouped bank"
        ))
    })?;
    let key = ParameterBankKey::new(bank_id.value() as usize, owner_unit, global_member);
    let groups = bank
        .acquire(key, spec, context)
        .map_err(RoutedMechanismExecutionError::from_error)?;
    let output = oi_kit_inference_nn::GroupedGatedProductOperator::forward_grouped(
        groups, input, routes, context,
    )
    .map_err(RoutedMechanismExecutionError::from_error)?;
    if collective.members().len() > 1 {
        B::all_to_all(output, group, executor).map_err(RoutedMechanismExecutionError::from_error)
    } else {
        Ok(output)
    }
}

/// Invalid architecture-derived expert realization.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ExpertRealizationPlanError {
    /// The architecture declared no routed experts.
    #[error("expert realization requires at least one routed expert")]
    EmptyExpertBank,
    /// The architecture declared no routed execution units.
    #[error("expert realization requires at least one routed execution unit")]
    EmptyUnitSchedule,
    /// The requested rank topology cannot own a non-empty expert partition.
    #[error("invalid expert realization topology: {0}")]
    InvalidTopology(String),
}

/// Placement of one expert relative to an expert-parallel axis.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExpertResidencyDistribution {
    /// Assign the expert by its global router identity across expert ranks.
    ExpertParallel,
    /// Materialize the expert on every rank that owns its execution unit.
    Replicated,
}

/// One architecture-logical parameter in an independently resident expert.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertParameterRecipe {
    binding_name: String,
    logical_target: String,
    recipe: DerivedWeightRecipe,
    role: ExpertParameterRole,
    metadata: Option<oi_kit_inference_checkpoint::recipe::RecipeMetadata>,
}

/// Quantization semantics of one independently resident expert parameter.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ExpertParameterRole {
    /// Preserve this binding exactly as declared by the architecture.
    Preserved,
    /// Quantize this projection and publish companions under these exact local names.
    QuantizableProjection {
        /// Local binding name for packed quantization scales.
        scales_binding: String,
        /// Local binding name for packed affine biases, when the format uses them.
        biases_binding: String,
    },
}

impl ExpertParameterRole {
    /// Declares a projection eligible for load-time quantization.
    pub fn quantizable_projection(
        scales_binding: impl Into<String>,
        biases_binding: impl Into<String>,
    ) -> Self {
        Self::QuantizableProjection {
            scales_binding: scales_binding.into(),
            biases_binding: biases_binding.into(),
        }
    }
}

impl ExpertParameterRecipe {
    /// Creates one exact local binding and its architecture-logical destination.
    pub fn new(
        binding_name: impl Into<String>,
        logical_target: impl Into<String>,
        recipe: DerivedWeightRecipe,
        role: ExpertParameterRole,
    ) -> Result<Self, ExpertResidencyCatalogError> {
        let binding_name = binding_name.into();
        if binding_name.trim().is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyBindingName);
        }
        let logical_target = logical_target.into();
        if logical_target.trim().is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyLogicalTarget {
                binding: binding_name,
            });
        }
        if recipe.source_keys().is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyRecipe {
                binding: binding_name,
            });
        }
        if let ExpertParameterRole::QuantizableProjection {
            scales_binding,
            biases_binding,
        } = &role
        {
            for companion in [scales_binding, biases_binding] {
                if companion.trim().is_empty() {
                    return Err(ExpertResidencyCatalogError::EmptyQuantizationCompanion {
                        binding: binding_name,
                    });
                }
                if companion == &binding_name {
                    return Err(
                        ExpertResidencyCatalogError::QuantizationCompanionCollision {
                            binding: binding_name,
                            companion: companion.clone(),
                        },
                    );
                }
            }
            if scales_binding == biases_binding {
                return Err(
                    ExpertResidencyCatalogError::QuantizationCompanionCollision {
                        binding: binding_name,
                        companion: scales_binding.clone(),
                    },
                );
            }
        }
        Ok(Self {
            binding_name,
            logical_target,
            recipe,
            role,
            metadata: None,
        })
    }

    /// Returns the stable name used by an acquired expert bank.
    pub fn binding_name(&self) -> &str {
        &self.binding_name
    }

    /// Returns the exact architecture parameter destination.
    pub fn logical_target(&self) -> &str {
        &self.logical_target
    }

    /// Returns the checkpoint-derived recipe for this expert-local value.
    pub const fn recipe(&self) -> &DerivedWeightRecipe {
        &self.recipe
    }

    /// Returns the architecture-declared parameter and quantization semantics.
    pub const fn role(&self) -> &ExpertParameterRole {
        &self.role
    }

    /// Returns admission-time metadata for this expert-local recipe output.
    pub const fn metadata(&self) -> Option<&oi_kit_inference_checkpoint::recipe::RecipeMetadata> {
        self.metadata.as_ref()
    }

    /// Consumes the declaration into a named handoff artifact.
    pub fn into_artifact(self) -> ExpertParameterArtifact {
        ExpertParameterArtifact {
            binding_name: Some(self.binding_name),
            logical_target: Some(self.logical_target),
            recipe: Some(self.recipe),
            role: Some(self.role),
        }
    }
}

/// Named consuming artifact for one expert-local parameter declaration.
pub struct ExpertParameterArtifact {
    binding_name: Option<String>,
    logical_target: Option<String>,
    recipe: Option<DerivedWeightRecipe>,
    role: Option<ExpertParameterRole>,
}

impl ExpertParameterArtifact {
    /// Takes the local binding name exactly once.
    pub fn take_binding_name(&mut self) -> String {
        self.binding_name
            .take()
            .expect("binding name already taken")
    }
    /// Takes the architecture-logical destination exactly once.
    pub fn take_logical_target(&mut self) -> String {
        self.logical_target
            .take()
            .expect("logical target already taken")
    }
    /// Takes the checkpoint-derived recipe exactly once.
    pub fn take_recipe(&mut self) -> DerivedWeightRecipe {
        self.recipe.take().expect("expert recipe already taken")
    }
    /// Takes parameter-role semantics exactly once.
    pub fn take_role(&mut self) -> ExpertParameterRole {
        self.role
            .take()
            .expect("expert parameter role already taken")
    }
}

/// One independently addressable expert and its owning execution unit.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertResidencyUnit {
    identity: ParameterBankKey,
    owner_group: ExecutionGroupId,
    owner_unit: usize,
    unit_path: String,
    distribution: ExpertResidencyDistribution,
    parameters: Vec<ExpertParameterRecipe>,
    byte_len: Option<u64>,
}

impl ExpertResidencyUnit {
    /// Creates one complete atomic expert unit.
    pub fn new(
        identity: ParameterBankKey,
        owner_group: ExecutionGroupId,
        owner_unit: usize,
        unit_path: impl Into<String>,
        distribution: ExpertResidencyDistribution,
        parameters: impl IntoIterator<Item = ExpertParameterRecipe>,
    ) -> Result<Self, ExpertResidencyCatalogError> {
        let unit_path = unit_path.into();
        if unit_path.trim().is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyUnitPath { identity });
        }
        let parameters = parameters.into_iter().collect::<Vec<_>>();
        if parameters.is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyUnit { identity });
        }
        let mut names = BTreeSet::new();
        let mut targets = BTreeSet::new();
        for parameter in &parameters {
            if !names.insert(parameter.binding_name.as_str()) {
                return Err(ExpertResidencyCatalogError::DuplicateBinding {
                    identity,
                    binding: parameter.binding_name.clone(),
                });
            }
            if !targets.insert(parameter.logical_target.as_str()) {
                return Err(ExpertResidencyCatalogError::DuplicateLogicalTarget {
                    identity,
                    target: parameter.logical_target.clone(),
                });
            }
            if let ExpertParameterRole::QuantizableProjection {
                scales_binding,
                biases_binding,
            } = parameter.role()
            {
                for companion in [scales_binding, biases_binding] {
                    if parameters
                        .iter()
                        .any(|candidate| candidate.binding_name() == companion)
                    {
                        return Err(
                            ExpertResidencyCatalogError::QuantizationCompanionCollision {
                                binding: parameter.binding_name.clone(),
                                companion: companion.clone(),
                            },
                        );
                    }
                }
            }
        }
        Ok(Self {
            identity,
            owner_group,
            owner_unit,
            unit_path,
            distribution,
            parameters,
            byte_len: None,
        })
    }

    /// Returns the global cache identity selected by architecture routing.
    pub const fn identity(&self) -> ParameterBankKey {
        self.identity
    }

    /// Returns the canonical execution group that owns this expert.
    pub const fn owner_group(&self) -> &ExecutionGroupId {
        &self.owner_group
    }

    /// Returns the architecture-global unit index inside the owning group.
    pub const fn owner_unit(&self) -> usize {
        self.owner_unit
    }

    /// Returns the architecture execution-unit path that owns these parameters.
    pub fn unit_path(&self) -> &str {
        &self.unit_path
    }

    /// Returns how this expert participates in expert-parallel placement.
    pub const fn distribution(&self) -> ExpertResidencyDistribution {
        self.distribution
    }

    /// Returns every exact expert-local parameter recipe.
    pub fn parameters(&self) -> &[ExpertParameterRecipe] {
        &self.parameters
    }

    /// Attaches exact admitted materialized bytes when already derived upstream.
    pub fn with_byte_len(mut self, byte_len: u64) -> Result<Self, ExpertResidencyCatalogError> {
        if byte_len == 0 {
            return Err(ExpertResidencyCatalogError::InvalidByteGeometry {
                identity: self.identity,
                detail: "materialized byte count is zero".into(),
            });
        }
        self.byte_len = Some(byte_len);
        Ok(self)
    }

    /// Returns exact admitted materialized bytes for this atomic unit.
    pub const fn byte_len(&self) -> Option<u64> {
        self.byte_len
    }

    /// Consumes the unit into its parameter recipes.
    pub fn into_parameters(self) -> Vec<ExpertParameterRecipe> {
        self.parameters
    }
}

/// Complete architecture-owned schedule for independent expert residency.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ExpertResidencyCatalog {
    units: Vec<ExpertResidencyUnit>,
    unit_indices: BTreeMap<ParameterBankKey, usize>,
}

impl ExpertResidencyCatalog {
    /// Validates a non-empty catalog with globally unique cache identities.
    pub fn new(
        units: impl IntoIterator<Item = ExpertResidencyUnit>,
    ) -> Result<Self, ExpertResidencyCatalogError> {
        let units = units.into_iter().collect::<Vec<_>>();
        if units.is_empty() {
            return Err(ExpertResidencyCatalogError::EmptyCatalog);
        }
        let mut unit_indices = BTreeMap::new();
        for (index, unit) in units.iter().enumerate() {
            if unit_indices.insert(unit.identity, index).is_some() {
                return Err(ExpertResidencyCatalogError::DuplicateIdentity(
                    unit.identity,
                ));
            }
        }
        Ok(Self {
            units,
            unit_indices,
        })
    }

    /// Returns the deterministic architecture order of resident expert units.
    pub fn units(&self) -> &[ExpertResidencyUnit] {
        &self.units
    }

    /// Returns one atomic unit by its architecture-translated bank identity.
    pub fn unit(&self, identity: ParameterBankKey) -> Option<&ExpertResidencyUnit> {
        self.unit_indices
            .get(&identity)
            .map(|index| &self.units[*index])
    }

    /// Returns every canonical parameter assigned to addressable storage.
    pub fn logical_targets(&self) -> BTreeSet<&str> {
        self.units
            .iter()
            .flat_map(|unit| unit.parameters.iter())
            .map(ExpertParameterRecipe::logical_target)
            .collect()
    }

    /// Infers and retains exact materialized bytes from admitted recipe metadata.
    pub fn with_inferred_byte_geometry<C: RecipeCatalog + ?Sized>(
        mut self,
        catalog: &C,
    ) -> Result<Self, ExpertResidencyCatalogError> {
        for unit in &mut self.units {
            let bytes = unit
                .parameters
                .iter_mut()
                .try_fold(0u64, |total, parameter| {
                    let metadata = parameter.recipe().infer(catalog).map_err(|error| {
                        ExpertResidencyCatalogError::InvalidByteGeometry {
                            identity: unit.identity,
                            detail: error.to_string(),
                        }
                    })?;
                    let bytes = metadata.byte_len;
                    parameter.metadata = Some(metadata);
                    total.checked_add(bytes).ok_or_else(|| {
                        ExpertResidencyCatalogError::InvalidByteGeometry {
                            identity: unit.identity,
                            detail: "materialized byte count overflowed".into(),
                        }
                    })
                })?;
            if bytes == 0 {
                return Err(ExpertResidencyCatalogError::InvalidByteGeometry {
                    identity: unit.identity,
                    detail: "materialized byte count is zero".into(),
                });
            }
            unit.byte_len = Some(bytes);
        }
        Ok(self)
    }

    /// Consumes the catalog into its deterministic architecture order.
    pub fn into_units(self) -> Vec<ExpertResidencyUnit> {
        self.units
    }

    /// Consumes the catalog and retains units owned by a caller's execution partition.
    ///
    /// Selection is expressed only in the architecture's canonical group-local address
    /// space so adapters do not flatten heterogeneous execution groups back into layer
    /// ordinals.
    pub fn into_units_selected_by_owner(
        self,
        mut owns_unit: impl FnMut(&ExecutionGroupId, usize) -> bool,
    ) -> impl Iterator<Item = ExpertResidencyUnit> {
        self.units
            .into_iter()
            .filter(move |unit| owns_unit(unit.owner_group(), unit.owner_unit()))
    }
}

impl IntoIterator for ExpertResidencyCatalog {
    type Item = ExpertResidencyUnit;
    type IntoIter = std::vec::IntoIter<ExpertResidencyUnit>;

    fn into_iter(self) -> Self::IntoIter {
        self.units.into_iter()
    }
}

/// Invalid architecture-owned expert residency topology.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum ExpertResidencyCatalogError {
    /// A local acquired-bank name is empty.
    #[error("expert residency binding name must not be empty")]
    EmptyBindingName,
    /// A binding has no exact architecture destination.
    #[error("expert residency binding {binding:?} has an empty logical target")]
    EmptyLogicalTarget {
        /// Invalid local binding name.
        binding: String,
    },
    /// A binding recipe has no checkpoint inputs.
    #[error("expert residency binding {binding:?} has no checkpoint recipe source")]
    EmptyRecipe {
        /// Invalid local binding name.
        binding: String,
    },
    /// A quantizable binding did not declare a usable companion name.
    #[error("expert residency binding {binding:?} has an empty quantization companion")]
    EmptyQuantizationCompanion {
        /// Invalid projection binding.
        binding: String,
    },
    /// A packed companion collides with its projection or another declared binding.
    #[error(
        "expert residency binding {binding:?} quantization companion {companion:?} collides with an existing binding"
    )]
    QuantizationCompanionCollision {
        /// Quantizable projection binding.
        binding: String,
        /// Colliding packed companion binding.
        companion: String,
    },
    /// An expert is not attached to an architecture execution unit.
    #[error("expert {identity:?} has an empty architecture unit path")]
    EmptyUnitPath {
        /// Invalid expert identity.
        identity: ParameterBankKey,
    },
    /// An expert has no checkpoint-backed parameters.
    #[error("expert {identity:?} has no residency parameters")]
    EmptyUnit {
        /// Invalid expert identity.
        identity: ParameterBankKey,
    },
    /// Admitted recipes did not yield a finite nonzero atomic byte count.
    #[error("expert {identity:?} has invalid materialized byte geometry: {detail}")]
    InvalidByteGeometry {
        /// Invalid unit.
        identity: ParameterBankKey,
        /// Metadata inference failure.
        detail: String,
    },
    /// One acquired bank name is repeated inside an expert.
    #[error("expert {identity:?} repeats local binding {binding:?}")]
    DuplicateBinding {
        /// Invalid expert identity.
        identity: ParameterBankKey,
        /// Repeated local binding.
        binding: String,
    },
    /// One architecture target is repeated inside an expert.
    #[error("expert {identity:?} repeats logical target {target:?}")]
    DuplicateLogicalTarget {
        /// Invalid expert identity.
        identity: ParameterBankKey,
        /// Repeated logical destination.
        target: String,
    },
    /// No independently resident experts were declared.
    #[error("architecture declares no independently resident experts")]
    EmptyCatalog,
    /// Two units use the same router/cache identity.
    #[error("architecture repeats expert residency identity {0:?}")]
    DuplicateIdentity(ParameterBankKey),
}

/// Builds independently resident gated-product members from architecture-owned
/// unit identities and resolved checkpoint projections. Shared invocation count
/// does not affect either the cache key or the admitted byte geometry.
pub fn gated_product_residency_catalog<C, I>(
    catalog: &C,
    owner: ExecutionGroupId,
    bank: usize,
    experts: usize,
    banks: I,
) -> Result<ExpertResidencyCatalog, String>
where
    C: RecipeCatalog + ?Sized,
    I: IntoIterator<
        Item = Result<
            (
                usize,
                String,
                oi_kit_inference_checkpoint::expert::GatedProductExpertRecipes,
            ),
            String,
        >,
    >,
{
    if experts == 0 {
        return Err("gated-product residency requires a positive expert count".into());
    }
    let mut units = Vec::new();
    for entry in banks {
        let (unit, path, recipes) = entry?;
        let outputs = oi_kit_inference_checkpoint::expert::gated_product_materialization_recipes(
            catalog, &recipes,
        )?;
        let selected_outputs = [&recipes.target_gate_up, &recipes.target_down]
            .into_iter()
            .flat_map(|target| {
                ["", "_scales", "_biases", "_global_scale"]
                    .map(|suffix| format!("{target}{suffix}"))
            })
            .filter_map(|target| outputs.get(&target).cloned().map(|recipe| (target, recipe)))
            .collect();
        let members = crate::ParameterBankRecipes::new(catalog, selected_outputs, experts)
            .map_err(|error| error.to_string())?;
        for expert in 0..experts {
            let selected = members
                .member(expert)
                .expect("validated expert bank member");
            let mut parameters = Vec::new();
            for (binding, target) in [
                ("gate_up_proj", &recipes.target_gate_up),
                ("down_proj", &recipes.target_down),
            ] {
                let has_companions = ["_scales", "_biases", "_global_scale"]
                    .iter()
                    .any(|suffix| outputs.contains_key(&format!("{target}{suffix}")));
                for suffix in ["", "_scales", "_biases", "_global_scale"] {
                    let name = format!("{target}{suffix}");
                    let Some(recipe) = selected.get(&name) else {
                        continue;
                    };
                    let role = if suffix.is_empty() && !has_companions {
                        ExpertParameterRole::quantizable_projection(
                            format!("{binding}_scales"),
                            format!("{binding}_biases"),
                        )
                    } else {
                        ExpertParameterRole::Preserved
                    };
                    parameters.push(
                        ExpertParameterRecipe::new(
                            format!("{binding}{suffix}"),
                            name,
                            recipe.clone(),
                            role,
                        )
                        .map_err(|error| error.to_string())?,
                    );
                }
            }
            units.push(
                ExpertResidencyUnit::new(
                    ParameterBankKey::new(bank, unit, expert),
                    owner.clone(),
                    unit,
                    &path,
                    ExpertResidencyDistribution::ExpertParallel,
                    parameters,
                )
                .map_err(|error| error.to_string())?,
            );
        }
    }
    ExpertResidencyCatalog::new(units)
        .and_then(|residency| residency.with_inferred_byte_geometry(catalog))
        .map_err(|error| error.to_string())
}

/// Architecture-owned grouped equation and exact per-unit realization plan.
#[derive(Debug, Clone, PartialEq)]
pub enum RoutedGroupedPlan {
    /// Activated selected-linear banks with owned output rows.
    Linear(ExpertRealizationPlan<oi_kit_inference_nn::GroupedLinearSpec>),
    /// Gated-product grouped banks.
    Gated(ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>),
    /// ReLU-squared grouped banks.
    Relu2(ExpertRealizationPlan<oi_kit_inference_nn::GroupedRelu2Spec>),
}

impl RoutedGroupedPlan {
    /// Projects route cardinality for the selected partition exchange policy.
    pub fn partition_routes(
        &self,
        routes: &BTreeMap<usize, usize>,
        exchange: bool,
    ) -> BTreeMap<usize, usize> {
        routes
            .iter()
            .map(|(unit, count)| {
                let replicated = match self {
                    Self::Gated(plan) => plan.unit_is_replicated(*unit),
                    Self::Relu2(plan) => plan.unit_is_replicated(*unit),
                    Self::Linear(plan) => plan.unit_is_replicated(*unit),
                };
                (*unit, if exchange && !replicated { 1 } else { *count })
            })
            .collect()
    }

    /// Retains the replicated unit placement declared by the selected catalog.
    pub fn with_catalog_distribution(
        self,
        catalog: &ExpertResidencyCatalog,
    ) -> Result<Self, String> {
        Ok(match self {
            Self::Linear(plan) => Self::Linear(plan.with_catalog_distribution(catalog)?),
            Self::Gated(plan) => Self::Gated(plan.with_catalog_distribution(catalog)?),
            Self::Relu2(plan) => Self::Relu2(plan.with_catalog_distribution(catalog)?),
        })
    }

    /// Projects checkpoint-global owners onto the selected topology.
    pub fn project_local_groups(
        &self,
        topology: oi_kit_inference_core::ParallelRankTopology,
    ) -> Result<Vec<usize>, ExpertRealizationPlanError> {
        match self {
            Self::Linear(plan) => plan.project_local_groups(topology),
            Self::Gated(plan) => plan.project_local_groups(topology),
            Self::Relu2(plan) => plan.project_local_groups(topology),
        }
    }

    /// Checkpoint-global members owned by this rank for this bank alone.
    pub fn local_global_group_indices(&self) -> &[usize] {
        match self {
            Self::Linear(plan) => plan.local_global_group_indices(),
            Self::Gated(plan) => plan.local_global_group_indices(),
            Self::Relu2(plan) => plan.local_global_group_indices(),
        }
    }

    /// Whether this bank is invoked by the specified logical unit.
    pub fn has_unit(&self, owner: &str, unit: usize) -> bool {
        match self {
            Self::Linear(plan) => plan.unit_spec(owner, unit).is_some(),
            Self::Gated(plan) => plan.unit_spec(owner, unit).is_some(),
            Self::Relu2(plan) => plan.unit_spec(owner, unit).is_some(),
        }
    }
    /// Returns the architecture-global routed member count.
    pub fn global_group_count(&self) -> usize {
        match self {
            Self::Linear(plan) => plan.global_expert_count(),
            Self::Gated(plan) => plan.global_expert_count(),
            Self::Relu2(plan) => plan.global_expert_count(),
        }
    }

    /// Returns the selected expert-axis width.
    pub fn expert_parallel_size(&self) -> usize {
        match self {
            Self::Linear(plan) => plan.expert_parallel_size(),
            Self::Gated(plan) => plan.expert_parallel_size(),
            Self::Relu2(plan) => plan.expert_parallel_size(),
        }
    }

    /// Returns this rank's coordinate in the selected expert axis.
    pub fn expert_parallel_rank(&self) -> usize {
        match self {
            Self::Linear(plan) => plan.expert_parallel_rank(),
            Self::Gated(plan) => plan.expert_parallel_rank(),
            Self::Relu2(plan) => plan.expert_parallel_rank(),
        }
    }

    /// Returns the selected-linear plan when that equation was selected.
    pub const fn linear(
        &self,
    ) -> Option<&ExpertRealizationPlan<oi_kit_inference_nn::GroupedLinearSpec>> {
        match self {
            Self::Linear(plan) => Some(plan),
            _ => None,
        }
    }

    /// Returns the gated-product plan when that equation was selected.
    pub const fn gated(
        &self,
    ) -> Option<&ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>> {
        match self {
            Self::Gated(plan) => Some(plan),
            Self::Linear(_) | Self::Relu2(_) => None,
        }
    }

    /// Returns the ReLU-squared plan when that equation was selected.
    pub const fn relu2(
        &self,
    ) -> Option<&ExpertRealizationPlan<oi_kit_inference_nn::GroupedRelu2Spec>> {
        match self {
            Self::Relu2(plan) => Some(plan),
            Self::Linear(_) | Self::Gated(_) => None,
        }
    }
}

impl From<ExpertRealizationPlan<oi_kit_inference_nn::GroupedLinearSpec>> for RoutedGroupedPlan {
    fn from(plan: ExpertRealizationPlan<oi_kit_inference_nn::GroupedLinearSpec>) -> Self {
        Self::Linear(plan)
    }
}

impl From<ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>>
    for RoutedGroupedPlan
{
    fn from(plan: ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>) -> Self {
        Self::Gated(plan)
    }
}

impl From<ExpertRealizationPlan<oi_kit_inference_nn::GroupedRelu2Spec>> for RoutedGroupedPlan {
    fn from(plan: ExpertRealizationPlan<oi_kit_inference_nn::GroupedRelu2Spec>) -> Self {
        Self::Relu2(plan)
    }
}

/// Converts one architecture-owned grouped specification into the opaque
/// routed plan retained by the neutral execution driver.
pub trait RoutedGroupedSpec: Clone {
    /// Erases the concrete grouped equation after architecture preparation.
    fn into_routed_grouped_plan(plan: ExpertRealizationPlan<Self>) -> RoutedGroupedPlan;
}

impl RoutedGroupedSpec for oi_kit_inference_nn::GroupedLinearSpec {
    fn into_routed_grouped_plan(plan: ExpertRealizationPlan<Self>) -> RoutedGroupedPlan {
        RoutedGroupedPlan::Linear(plan)
    }
}

impl RoutedGroupedSpec for oi_kit_inference_nn::GroupedGatedProductSpec {
    fn into_routed_grouped_plan(plan: ExpertRealizationPlan<Self>) -> RoutedGroupedPlan {
        RoutedGroupedPlan::Gated(plan)
    }
}

impl RoutedGroupedSpec for oi_kit_inference_nn::GroupedRelu2Spec {
    fn into_routed_grouped_plan(plan: ExpertRealizationPlan<Self>) -> RoutedGroupedPlan {
        RoutedGroupedPlan::Relu2(plan)
    }
}
