//! Runtime ownership boundary for parameter acquisition and operator providers.

use oi_kit_inference_nn::{
    DistributedNeuralBackend, GroupSelection, GroupedGatedProductOperator, GroupedLinearOperator,
    GroupedNeuralBackend, GroupedRelu2Operator, Tensor, TensorParallelGroupedOutput,
};

use crate::ExpertPass;

mod acquisition;
pub use acquisition::{
    acquire_addressable_demand, acquire_grouped_bank, BankAcquisitionError,
    BankAcquisitionResources, BankPassStatistics, BankTierStatistics, BankTransfer,
    GroupedBankAcquisitionGuard, ParameterBankStatistics,
};
mod agreement;
mod banks;
mod catalog;
mod placement;
mod quantization;
mod route_intervention;
mod storage;
mod telemetry;
pub use storage::{
    publish_bank_parameter_replacements, AddressableParameterBank, SharedAddressableParameterBank,
};
pub use telemetry::{
    ParameterBankResidencyReport, ParameterBanksResidencyReport, RowLookupPoolReport,
};
mod units;
use crate::{
    observe_and_intervene, ActivationObserver, ParameterBankAccess, ParameterBankKey,
    ReplicatedTextMaterializationTask, ReplicatedTextParameterOwner, RoutingObservation,
};
pub use agreement::{
    AgreeingAddressableExpertProvider, AgreeingParameterProvider, ProviderAgreementRejected,
};
pub use banks::{RoutedBankProviderError, RoutedBankProviders};
mod demand;
pub use demand::{AddressableBankDemand, AddressableBankDemandError};
mod preparation;
pub use catalog::{
    plan_addressable_bank_residency, AddressableBankCatalog, AddressableBankCatalogError,
    AddressableBankEntry, AddressableBankEntryError, AddressableBankResidencyError,
    PreparedAddressableBankResidency,
};
pub use placement::{
    place_addressable_bank_members, validate_addressable_bank_selection,
    AddressableBankPlacementError, AddressableBankSelectionError,
};
pub use preparation::{
    materialize_addressable_bank_conversion, preflight_addressable_bank,
    prepare_addressable_bank_members, prepare_selected_addressable_bank,
    AddressableBankPreparation, AddressableBankPreparationError, AddressableBankStorage,
    PreparedAddressableBankStorage, PreparedSelectedAddressableBank,
};
pub use quantization::{
    prepare_addressable_bank_quantization, AddressableBankQuantizationBindings,
    AddressableBankQuantizationError, AddressableBankTransformGroup, AddressableBankTransformPlan,
};
pub use route_intervention::{select_routes_with_observer, select_routes_with_provider};
pub use units::{
    with_exchanged_unit_observer, with_partition_unit_observer, with_provider_unit_observer,
    with_resident_unit_coordinates, with_routed_unit_invocation, ProviderUnitObserver,
    RoutedUnitBatch, RoutedUnitInvocation, RoutedUnitObserver, RoutedUnitOrigin, RoutedUnitOrigins,
};

/// A validated materialization task shared by all members of one bank target.
///
/// The complete bank recipe and its source index are retained once, so member
/// validation visits only that member's source leaves.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AddressableBankTask(std::sync::Arc<AddressableBankTaskData>);

#[derive(Debug, Eq, PartialEq)]
struct AddressableBankTaskData {
    task: ReplicatedTextMaterializationTask,
    sources: std::collections::BTreeSet<String>,
}

impl AddressableBankTask {
    /// Validates the immutable selected task before sharing it across members.
    pub fn new(
        task: ReplicatedTextMaterializationTask,
    ) -> Result<Self, AddressableBankMemberError> {
        task.source_recipe()
            .map_err(|error| AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: error.to_string(),
            })?;
        let descriptor = task.lowering_descriptor();
        if descriptor.source() != task.source_encoding()
            || descriptor.executable() != task.executable()
            || descriptor.physical_shape() != task.physical_shape()
            || descriptor.logical_shape() != task.logical_shape()
        {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: format!(
                    "selected lowering descriptor drifted: source {:?}/{:?}, executable {:?}/{:?}, physical {:?}/{:?}, logical {:?}/{:?}",
                    descriptor.source(), task.source_encoding(),
                    descriptor.executable(), task.executable(),
                    descriptor.physical_shape(), task.physical_shape(),
                    descriptor.logical_shape(), task.logical_shape(),
                ),
            });
        }
        let sources = task
            .sources()
            .iter()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let physical = task
            .physical_sources()
            .iter()
            .map(|item| item.catalog_key().to_owned())
            .collect::<std::collections::BTreeSet<_>>();
        if sources != physical || physical.len() != task.physical_sources().len() {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "selected physical provenance does not exactly cover task sources".into(),
            });
        }
        Ok(Self(std::sync::Arc::new(AddressableBankTaskData {
            task,
            sources,
        })))
    }

    /// Returns the exact selected task.
    pub fn task(&self) -> &ReplicatedTextMaterializationTask {
        &self.0.task
    }
}

/// Preparation-local sharing of validated bank tasks from one immutable exact
/// task index. This shares cold task descriptions, never native modules, leases,
/// mutable state, or the accounting of distinct parameters.
#[derive(Debug)]
pub struct AddressableBankTaskCache<'a> {
    tasks: &'a crate::MaterializationTaskIndex<'a>,
    prepared: std::collections::BTreeMap<AddressableBankTaskSelection, AddressableBankTask>,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AddressableBankTaskSelection {
    target: String,
    shape: Vec<usize>,
    companions: Option<(String, Option<String>)>,
}

impl<'a> AddressableBankTaskCache<'a> {
    /// Retains exact selected task authority for all subsequent member projections.
    pub fn new(tasks: &'a crate::MaterializationTaskIndex<'a>) -> Self {
        Self {
            tasks,
            prepared: std::collections::BTreeMap::new(),
        }
    }

    /// Resolves a canonical output and validates its task only once per selected
    /// shape and local companion binding set. Existing declared output companions
    /// remain authoritative. The callback supplies missing generated outputs; it
    /// cannot replace the selected source, owner, executable, or lowering.
    ///
    /// The callback runs only on a cache miss that requires generated companions.
    /// Its declarations must be deterministic for the given selection. Failed
    /// declarations or validation are never cached.
    pub fn resolve<E>(
        &mut self,
        target: &str,
        shape: &[usize],
        companions: Option<
            &oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings,
        >,
        declare_outputs: impl FnOnce(
            &ReplicatedTextMaterializationTask,
            &oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings,
        ) -> Result<Vec<crate::ReplicatedTextOutputCompanion>, E>,
    ) -> Result<AddressableBankTask, E>
    where
        E: From<AddressableBankMemberError> + From<crate::ReplicatedTextContractError>,
    {
        let selection = AddressableBankTaskSelection {
            target: target.to_owned(),
            shape: shape.to_vec(),
            companions: companions.map(|bindings| {
                (
                    bindings.scale().to_owned(),
                    bindings.affine_bias().map(str::to_owned),
                )
            }),
        };
        if let Some(prepared) = self.prepared.get(&selection) {
            return Ok(prepared.clone());
        }
        let task = self.tasks.get(target).ok_or_else(|| {
            E::from(AddressableBankMemberError::InvalidParameter {
                parameter: target.to_owned(),
                detail: "no exact selected materialization task".into(),
            })
        })?;
        let mut task = task.clone();
        if task.output_companions().is_empty() {
            if let Some(companions) = companions {
                let outputs = declare_outputs(&task, companions)?;
                task = task.with_output_companions(outputs).map_err(E::from)?;
            }
        }
        let prepared = AddressableBankTask::new(task).map_err(E::from)?;
        self.prepared.insert(selection, prepared.clone());
        Ok(prepared)
    }
}

/// One exact selected parameter in an independently addressable bank member.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AddressableBankParameter {
    binding_name: String,
    task: AddressableBankTask,
    recipe: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
    source_output: oi_kit_inference_checkpoint::recipe::RecipeMetadata,
    selected_bytes: u64,
    quantization_companions:
        Option<oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings>,
}

impl AddressableBankParameter {
    /// Retains and validates one selected task and its member-local recipe.
    pub fn new(
        binding_name: impl Into<String>,
        task: ReplicatedTextMaterializationTask,
        recipe: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source_output: oi_kit_inference_checkpoint::recipe::RecipeMetadata,
        selected_bytes: u64,
        quantization_companions: Option<
            oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings,
        >,
    ) -> Result<Self, AddressableBankMemberError> {
        Self::from_shared_task(
            binding_name,
            AddressableBankTask::new(task)?,
            recipe,
            source_output,
            selected_bytes,
            quantization_companions,
        )
    }

    /// Validates a member against an already validated shared bank task.
    pub fn from_shared_task(
        binding_name: impl Into<String>,
        shared_task: AddressableBankTask,
        recipe: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source_output: oi_kit_inference_checkpoint::recipe::RecipeMetadata,
        selected_bytes: u64,
        quantization_companions: Option<
            oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings,
        >,
    ) -> Result<Self, AddressableBankMemberError> {
        let task = shared_task.task();
        let binding_name = binding_name.into();
        if binding_name.trim().is_empty() {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "addressable binding name is empty".into(),
            });
        }
        let recipe_sources = recipe
            .source_keys()
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        if recipe_sources.is_empty()
            || !recipe_sources
                .iter()
                .all(|key| shared_task.0.sources.contains(*key))
        {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "member recipe consumes sources outside the selected task".into(),
            });
        }
        if source_output.byte_len() == 0 {
            return Err(AddressableBankMemberError::ZeroSourceBytes {
                parameter: task.name().to_owned(),
            });
        }
        if selected_bytes == 0 {
            return Err(AddressableBankMemberError::ZeroSelectedBytes {
                parameter: task.name().to_owned(),
            });
        }
        let transforms = task.lowering().transforms_payload();
        if !transforms && quantization_companions.is_some() {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "non-transform lowering declared local transform companions".into(),
            });
        }
        if transforms
            && quantization_companions.is_none()
            && source_output.dtype() != &oi_kit_inference_checkpoint::recipe::RecipeDtype::F4
        {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "floating transform omitted its local output companions".into(),
            });
        }
        if transforms
            && source_output.dtype() != &oi_kit_inference_checkpoint::recipe::RecipeDtype::F4
            && task.output_companions().is_empty()
        {
            return Err(AddressableBankMemberError::InvalidParameter {
                parameter: task.name().to_owned(),
                detail: "floating transform omitted its exact selected output companions".into(),
            });
        }
        if let Some(companions) = quantization_companions.as_ref() {
            let declared_roles = task
                .output_companions()
                .iter()
                .map(|companion| companion.role())
                .collect::<std::collections::BTreeSet<_>>();
            let mut bound_roles =
                std::collections::BTreeSet::from([oi_kit_inference_nn::LinearCompanionRole::Scale]);
            if companions.affine_bias().is_some() {
                bound_roles.insert(oi_kit_inference_nn::LinearCompanionRole::AffineBias);
            }
            if declared_roles != bound_roles {
                return Err(AddressableBankMemberError::InvalidParameter {
                    parameter: task.name().to_owned(),
                    detail: "selected quantization companion roles differ from exact outputs"
                        .into(),
                });
            }
            for companion in task.output_companions() {
                let local = match companion.role() {
                    oi_kit_inference_nn::LinearCompanionRole::GlobalScale => {
                        return Err(AddressableBankMemberError::InvalidParameter {
                            parameter: task.name().to_owned(),
                            detail: "load-time quantization does not produce NVFP4 global scales"
                                .into(),
                        });
                    }
                    oi_kit_inference_nn::LinearCompanionRole::Scale => companions.scale(),
                    oi_kit_inference_nn::LinearCompanionRole::AffineBias => companions
                        .affine_bias()
                        .expect("validated affine-bias role has one binding"),
                };
                if companion.name() != local && !companion.name().ends_with(&format!(".{local}")) {
                    return Err(AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: format!(
                            "local companion {local:?} differs from selected output {:?}",
                            companion.name()
                        ),
                    });
                }
                let owner_matches = task
                    .owner()
                    .parameter_group_owner()
                    .is_ok_and(|owner| companion.owner().refines_storage_owner(&owner));
                if !owner_matches {
                    return Err(AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: format!(
                            "selected companion {:?} has a different owner",
                            companion.name()
                        ),
                    });
                }
            }
        }
        let expected = selected_addressable_parameter_bytes(task, &source_output)?;
        if selected_bytes != expected {
            return Err(AddressableBankMemberError::SelectedByteMismatch {
                parameter: task.name().to_owned(),
                expected,
                actual: selected_bytes,
            });
        }
        Ok(Self {
            binding_name,
            task: shared_task,
            recipe,
            source_output,
            selected_bytes,
            quantization_companions,
        })
    }

    /// Returns the local grouped-operator binding name.
    pub fn binding_name(&self) -> &str {
        &self.binding_name
    }

    /// Returns the complete authoritative selected materialization task.
    pub fn task(&self) -> &ReplicatedTextMaterializationTask {
        self.task.task()
    }

    /// Returns the reusable validation proof for the complete selected bank task.
    pub const fn shared_task(&self) -> &AddressableBankTask {
        &self.task
    }

    /// Returns the exact member-local source recipe.
    pub const fn recipe(&self) -> &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe {
        &self.recipe
    }

    /// Returns admitted metadata for the member-local source recipe.
    pub const fn source_output(&self) -> &oi_kit_inference_checkpoint::recipe::RecipeMetadata {
        &self.source_output
    }

    /// Returns source bytes before an optional lowering.
    pub const fn source_bytes(&self) -> u64 {
        self.source_output.byte_len()
    }

    /// Returns executable bytes after the selected lowering.
    pub const fn selected_bytes(&self) -> u64 {
        self.selected_bytes
    }

    /// Returns exact local scale and affine-bias binding names for a transform.
    pub const fn quantization_companions(
        &self,
    ) -> Option<&oi_kit_inference_core::residency::parameter_binding::QuantizationCompanionBindings>
    {
        self.quantization_companions.as_ref()
    }
}

/// Exact generic storage member projected from an architecture-owned bank catalog.
/// The key identifies a bank invocation; placement identifies its execution owner.
/// Multiple distinct invocations, such as routed and shared banks, may have one owner.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AddressableBankMember {
    key: ParameterBankKey,
    placement: AddressableBankMemberPlacement,
    parameters: Vec<AddressableBankParameter>,
    source_bytes: u64,
    selected_bytes: u64,
}

/// Neutral placement class for one independently addressable member.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum AddressableBankDistribution {
    /// The member is present on every execution rank.
    Replicated,
    /// The member follows an architecture-selected expert partition.
    ExpertParallel,
}

/// Architecture-selected ownership retained with an addressable member.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AddressableBankMemberPlacement {
    owner_group: crate::ExecutionGroupId,
    owner_unit: usize,
    unit_path: String,
    distribution: AddressableBankDistribution,
    owner_rank: Option<usize>,
}

impl AddressableBankMemberPlacement {
    /// Creates exact architecture-global member placement.
    pub fn new(
        owner_group: crate::ExecutionGroupId,
        owner_unit: usize,
        unit_path: impl Into<String>,
        distribution: AddressableBankDistribution,
    ) -> Result<Self, AddressableBankMemberError> {
        let unit_path = unit_path.into();
        if unit_path.trim().is_empty() {
            return Err(AddressableBankMemberError::InvalidPlacement(
                "addressable member unit path is empty".into(),
            ));
        }
        Ok(Self {
            owner_group,
            owner_unit,
            unit_path,
            distribution,
            owner_rank: None,
        })
    }

    /// Binds this selected member projection to one global partition rank.
    pub fn with_owner_rank(mut self, owner_rank: usize) -> Self {
        self.owner_rank = Some(owner_rank);
        self
    }

    /// Returns the architecture execution group that owns this member.
    pub const fn owner_group(&self) -> &crate::ExecutionGroupId {
        &self.owner_group
    }
    /// Returns the architecture-global execution-unit index.
    pub const fn owner_unit(&self) -> usize {
        self.owner_unit
    }
    /// Returns the stable architecture path of the owning unit.
    pub fn unit_path(&self) -> &str {
        &self.unit_path
    }
    /// Returns the architecture-selected distribution class.
    pub const fn distribution(&self) -> AddressableBankDistribution {
        self.distribution
    }
    /// Returns the global partition rank after rank-local projection.
    pub const fn owner_rank(&self) -> Option<usize> {
        self.owner_rank
    }
}

impl AddressableBankMember {
    /// Validates one atomic member and all of its selected parameter tasks.
    pub fn new(
        key: ParameterBankKey,
        placement: AddressableBankMemberPlacement,
        parameters: impl IntoIterator<Item = AddressableBankParameter>,
    ) -> Result<Self, AddressableBankMemberError> {
        let parameters = parameters.into_iter().collect::<Vec<_>>();
        if parameters.is_empty() {
            return Err(AddressableBankMemberError::EmptyMember { key });
        }
        let mut bindings = std::collections::BTreeSet::new();
        let mut targets = std::collections::BTreeSet::new();
        let footprint = AddressableBankFootprint::try_from_parameters(
            key,
            parameters.iter().map(|parameter| {
                if !bindings.insert(parameter.binding_name())
                    || !targets.insert(parameter.task().name())
                {
                    return Err(AddressableBankMemberError::DuplicateParameter { key });
                }
                if !matches!(
                    parameter.task().owner(),
                    ReplicatedTextParameterOwner::ExecutionUnit { group, unit }
                        if *unit == placement.owner_unit()
                            && group == placement.owner_group().as_str()
                ) {
                    return Err(AddressableBankMemberError::InvalidParameter {
                        parameter: parameter.task().name().to_owned(),
                        detail: "selected task has a non-bank owner".into(),
                    });
                }
                Ok((parameter.source_bytes(), parameter.selected_bytes()))
            }),
        )?;
        let (source_bytes, selected_bytes) = footprint.into_parts();
        Ok(Self {
            key,
            placement,
            parameters,
            source_bytes,
            selected_bytes,
        })
    }

    /// Returns the generic bank key selected by neutral composition.
    pub const fn key(&self) -> ParameterBankKey {
        self.key
    }

    /// Exact group/unit/distribution/rank ownership selected for this member.
    pub const fn placement(&self) -> &AddressableBankMemberPlacement {
        &self.placement
    }

    /// Retains the global rank selected by a partition projection.
    pub fn with_owner_rank(mut self, owner_rank: usize) -> Self {
        self.placement = self.placement.with_owner_rank(owner_rank);
        self
    }

    /// Returns every exact selected parameter in deterministic binding order.
    pub fn parameters(&self) -> &[AddressableBankParameter] {
        &self.parameters
    }

    /// Returns admitted source bytes before optional lowerings.
    pub const fn source_bytes(&self) -> u64 {
        self.source_bytes
    }

    /// Returns executable bytes after selected lowerings.
    pub const fn selected_bytes(&self) -> u64 {
        self.selected_bytes
    }
}

/// Backend-neutral transform retained for one addressable binding.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AddressableBindingTransform {
    quantization: oi_kit_inference_checkpoint::WeightQuantization,
    companion_dtype: oi_kit_inference_checkpoint::recipe::RecipeDtype,
}

impl AddressableBindingTransform {
    /// Retains the selected encoding and companion precision. Capability and
    /// geometry admission belong to the selected task and materialization plan.
    pub const fn new(
        quantization: oi_kit_inference_checkpoint::WeightQuantization,
        companion_dtype: oi_kit_inference_checkpoint::recipe::RecipeDtype,
    ) -> Self {
        Self {
            quantization,
            companion_dtype,
        }
    }
    /// Selected packed executable format.
    pub const fn quantization(&self) -> oi_kit_inference_checkpoint::WeightQuantization {
        self.quantization
    }
    /// Selected scale and affine-bias scalar representation.
    pub const fn companion_dtype(&self) -> &oi_kit_inference_checkpoint::recipe::RecipeDtype {
        &self.companion_dtype
    }
}

/// Canonical binding and transformation plan for one addressable member.
#[derive(Debug, Clone)]
pub struct AddressableBankBindingPlan {
    key: ParameterBankKey,
    bindings: Vec<oi_kit_inference_core::residency::parameter_binding::WeightBinding>,
    transformations: std::collections::BTreeMap<String, AddressableBindingTransform>,
    footprint: AddressableBankFootprint,
    parameter_targets: std::collections::BTreeMap<String, String>,
    placement: AddressableBankMemberPlacement,
}

impl AddressableBankBindingPlan {
    /// Generic member identity.
    pub const fn key(&self) -> ParameterBankKey {
        self.key
    }
    /// Source-side canonical bindings.
    pub fn bindings(
        &self,
    ) -> &[oi_kit_inference_core::residency::parameter_binding::WeightBinding] {
        &self.bindings
    }
    /// Per-binding transforms selected by architecture admission.
    pub const fn transformations(
        &self,
    ) -> &std::collections::BTreeMap<String, AddressableBindingTransform> {
        &self.transformations
    }
    /// Local binding destinations, including generated transform companions.
    pub const fn parameter_targets(&self) -> &std::collections::BTreeMap<String, String> {
        &self.parameter_targets
    }
    /// Bytes consumed by the final source recipes, including checkpoint-format
    /// recipe lowering, before selected load-time transformations.
    pub const fn source_bytes(&self) -> u64 {
        self.footprint.source_bytes()
    }
    /// Exact executable bytes after all transforms.
    pub const fn selected_bytes(&self) -> u64 {
        self.footprint.selected_bytes()
    }
    /// Exact rank-local architecture placement.
    pub const fn placement(&self) -> &AddressableBankMemberPlacement {
        &self.placement
    }
    /// Consumes the complete canonical member plan.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        ParameterBankKey,
        Vec<oi_kit_inference_core::residency::parameter_binding::WeightBinding>,
        std::collections::BTreeMap<String, AddressableBindingTransform>,
        AddressableBankFootprint,
        AddressableBankMemberPlacement,
        std::collections::BTreeMap<String, String>,
    ) {
        (
            self.key,
            self.bindings,
            self.transformations,
            self.footprint,
            self.placement,
            self.parameter_targets,
        )
    }
}

/// Validates exact addressable tasks and derives their singular canonical binding plans.
pub fn plan_addressable_bank_bindings<L, E>(
    members: &[AddressableBankMember],
    source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    mut lower_mxfp4: L,
) -> Result<Vec<AddressableBankBindingPlan>, AddressableBankMemberError>
where
    L: FnMut(
        &ReplicatedTextMaterializationTask,
        oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe, E>,
    E: std::fmt::Display,
{
    // This handoff binds one immutable source store. All members sharing a
    // task share its provenance check against that store as well.
    let mut bound_tasks = std::collections::BTreeSet::new();
    let mut plans = Vec::with_capacity(members.len());
    for member in members {
        let mut bindings = Vec::with_capacity(member.parameters().len());
        let mut transformations = std::collections::BTreeMap::new();
        let mut parameter_targets = std::collections::BTreeMap::new();
        for parameter in member.parameters() {
            let task = parameter.task();
            parameter_targets.insert(parameter.binding_name().to_owned(), task.name().to_owned());
            if let Some(companions) = parameter.quantization_companions() {
                for companion in task.output_companions() {
                    let local = match companion.role() {
                        oi_kit_inference_nn::LinearCompanionRole::Scale => companions.scale(),
                        oi_kit_inference_nn::LinearCompanionRole::AffineBias => companions
                            .affine_bias()
                            .ok_or_else(|| AddressableBankMemberError::InvalidParameter {
                                parameter: task.name().to_owned(),
                                detail: "missing selected companion binding".into(),
                            })?,
                        oi_kit_inference_nn::LinearCompanionRole::GlobalScale => {
                            return Err(AddressableBankMemberError::InvalidParameter {
                                parameter: task.name().to_owned(),
                                detail: "load-time NVFP4 encoding is unavailable".into(),
                            });
                        }
                    };
                    parameter_targets.insert(local.to_owned(), companion.name().to_owned());
                }
            }
            if bound_tasks.insert(std::ptr::from_ref(task)) {
                for admitted in task.physical_sources() {
                    let actual =
                        source
                            .source_provenance(admitted.catalog_key())
                            .map_err(|error| AddressableBankMemberError::InvalidParameter {
                                parameter: task.name().to_owned(),
                                detail: error.to_string(),
                            })?;
                    let metadata =
                        source
                            .source_metadata(admitted.catalog_key())
                            .map_err(|error| AddressableBankMemberError::InvalidParameter {
                                parameter: task.name().to_owned(),
                                detail: error.to_string(),
                            })?;
                    if actual.catalog_key != admitted.catalog_key()
                        || actual.physical_tensor != admitted.tensor()
                        || actual.output != admitted.output()
                        || actual.backing_shard.as_deref() != Some(admitted.shard())
                        || actual.source_encoding != *admitted.source_encoding()
                        || metadata.encoded_byte_len != admitted.encoded_byte_len()
                    {
                        return Err(AddressableBankMemberError::InvalidParameter {
                            parameter: task.name().to_owned(),
                            detail: format!(
                                "source {:?} differs from admitted provenance",
                                admitted.catalog_key()
                            ),
                        });
                    }
                }
            }
            let mut recipe = parameter.recipe().clone();
            let inferred = recipe.infer(source).map_err(|error| {
                AddressableBankMemberError::InvalidParameter {
                    parameter: task.name().to_owned(),
                    detail: error.to_string(),
                }
            })?;
            if &inferred != parameter.source_output() {
                return Err(AddressableBankMemberError::InvalidParameter {
                    parameter: task.name().to_owned(),
                    detail: "member-local recipe output drifted".into(),
                });
            }
            let metadata = if task.executable() == oi_kit_inference_checkpoint::LinearFormat::MxFp4
                && inferred.dtype() == &oi_kit_inference_checkpoint::recipe::RecipeDtype::F4
                && parameter.quantization_companions().is_none()
            {
                recipe = lower_mxfp4(task, recipe, source).map_err(|error| {
                    AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: error.to_string(),
                    }
                })?;
                recipe.infer(source).map_err(|error| {
                    AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: error.to_string(),
                    }
                })?
            } else {
                inferred
            };
            let mut binding =
                oi_kit_inference_core::residency::parameter_binding::WeightBinding::from_recipe(
                    parameter.binding_name(),
                    recipe,
                    metadata.byte_len(),
                )
                .and_then(|binding| binding.with_logical_target(task.name()))
                .map_err(|error| AddressableBankMemberError::InvalidParameter {
                    parameter: task.name().to_owned(),
                    detail: error.to_string(),
                })?;
            if let Some(companions) = parameter.quantization_companions() {
                let quantization = task.executable().weight_quantization().ok_or_else(|| {
                    AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: "transformed task has no packed format".into(),
                    }
                })?;
                transformations.insert(
                    parameter.binding_name().to_owned(),
                    AddressableBindingTransform::new(
                        quantization,
                        parameter.source_output().dtype().clone(),
                    ),
                );
                binding = binding
                    .with_quantization_companions(
                        companions.scale(),
                        companions.affine_bias().map(str::to_owned),
                    )
                    .map_err(|error| AddressableBankMemberError::InvalidParameter {
                        parameter: task.name().to_owned(),
                        detail: error.to_string(),
                    })?;
            }
            bindings.push(binding);
        }
        oi_kit_inference_core::residency::parameter_binding::WeightBindingPlan::new(&bindings)
            .map_err(|error| AddressableBankMemberError::InvalidParameter {
                parameter: format!("{:?}", member.key()),
                detail: error.to_string(),
            })?;
        let footprint = AddressableBankFootprint::try_from_parameters(
            member.key(),
            bindings
                .iter()
                .zip(member.parameters())
                .map(|(binding, parameter)| {
                    Ok::<_, AddressableBankMemberError>((
                        binding.expected_bytes(),
                        parameter.selected_bytes(),
                    ))
                }),
        )?;
        plans.push(AddressableBankBindingPlan {
            key: member.key(),
            bindings,
            transformations,
            footprint,
            parameter_targets,
            placement: member.placement().clone(),
        });
    }
    Ok(plans)
}

/// Checked source and executable payload totals for one independently leased member.
/// Each declared parameter contributes once; source equality does not imply shared
/// storage. This describes payload only, without scratch, state or lease authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddressableBankFootprint {
    source_bytes: u64,
    selected_bytes: u64,
}
impl AddressableBankFootprint {
    /// Accumulates admitted per-parameter extents while preserving the caller's
    /// validation failures and typed overflow errors identifying the bank member.
    pub fn try_from_parameters<E: From<AddressableBankMemberError>>(
        key: ParameterBankKey,
        parameters: impl IntoIterator<Item = Result<(u64, u64), E>>,
    ) -> Result<Self, E> {
        let mut footprint = Self {
            source_bytes: 0,
            selected_bytes: 0,
        };
        for parameter in parameters {
            let (source_bytes, selected_bytes) = parameter?;
            footprint.source_bytes = footprint
                .source_bytes
                .checked_add(source_bytes)
                .ok_or(AddressableBankMemberError::SourceByteOverflow { key })
                .map_err(E::from)?;
            footprint.selected_bytes = footprint
                .selected_bytes
                .checked_add(selected_bytes)
                .ok_or(AddressableBankMemberError::SelectedByteOverflow { key })
                .map_err(E::from)?;
        }
        Ok(footprint)
    }
    /// Source payload at the retained preparation stage.
    pub const fn source_bytes(self) -> u64 {
        self.source_bytes
    }
    /// Exact selected executable payload, including generated companions.
    pub const fn selected_bytes(self) -> u64 {
        self.selected_bytes
    }
    /// Consumes the totals for retained member construction.
    pub const fn into_parts(self) -> (u64, u64) {
        (self.source_bytes, self.selected_bytes)
    }
}

/// Computes executable storage bytes for one admitted member-local task output.
///
/// A task's own derived output describes whole-parameter derivation before a
/// member projection. `metadata` instead describes the exact member-local
/// recipe retained by [`AddressableBankParameter`], including rank-local
/// sharding. This function is the single neutral authority for their selected
/// executable byte geometry.
pub fn selected_addressable_parameter_bytes(
    task: &ReplicatedTextMaterializationTask,
    metadata: &oi_kit_inference_checkpoint::recipe::RecipeMetadata,
) -> Result<u64, AddressableBankMemberError> {
    if !task.lowering().transforms_payload() {
        return Ok(metadata.byte_len());
    }
    let quantization = task.executable().weight_quantization().ok_or_else(|| {
        AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "transform lowering has no packed executable format".into(),
        }
    })?;
    if matches!(
        quantization,
        oi_kit_inference_checkpoint::WeightQuantization::GgufIQuant { .. }
    ) {
        return Err(AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "load-time transform selected checkpoint-native GGUF encoding".into(),
        });
    }
    if task.lowering_descriptor().packed_axis() != metadata.shape().len().checked_sub(1) {
        return Err(AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "transform packed axis is not the final logical matrix axis".into(),
        });
    }
    let shape = metadata.shape();
    let columns = *shape
        .last()
        .ok_or_else(|| AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "transform target is not a matrix".into(),
        })?;
    let group = usize::try_from(quantization.group_size()).map_err(|_| {
        AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "transform group size is invalid".into(),
        }
    })?;
    if group == 0 || !columns.is_multiple_of(group) || !columns.is_multiple_of(32) {
        return Err(AddressableBankMemberError::InvalidParameter {
            parameter: task.name().to_owned(),
            detail: "transform geometry is incompatible with its packed format".into(),
        });
    }
    addressable_projection_bytes(task.name(), shape, quantization, metadata.dtype())
}

/// Computes packed payload bytes for already admitted addressable projection
/// geometry, including the selected companion precision and format-specific
/// scales. Source-format support, packed-axis and alignment admission remain
/// the selected task's responsibility; this function grants no capability.
pub fn addressable_projection_bytes(
    parameter: &str,
    shape: &[usize],
    quantization: oi_kit_inference_checkpoint::WeightQuantization,
    companion_dtype: &oi_kit_inference_checkpoint::recipe::RecipeDtype,
) -> Result<u64, AddressableBankMemberError> {
    let invalid = |detail: String| AddressableBankMemberError::InvalidParameter {
        parameter: parameter.to_owned(),
        detail,
    };
    let (&columns, rows) = shape
        .split_last()
        .ok_or_else(|| invalid("entry projection has no input dimension".into()))?;
    let rows = rows.iter().try_fold(1u64, |count, dimension| {
        count
            .checked_mul(*dimension as u64)
            .ok_or_else(|| invalid("entry projection row count overflowed".into()))
    })?;
    let packed = (columns as u64)
        .checked_mul(quantization.bits() as u64)
        .and_then(|bits| bits.checked_div(8))
        .ok_or_else(|| invalid("packed entry row size overflowed".into()))?;
    let groups = columns
        .checked_div(quantization.group_size() as usize)
        .ok_or_else(|| invalid("entry group geometry is invalid".into()))? as u64;
    let scalar_bytes = companion_dtype
        .bit_width()
        .map_err(|error| invalid(error.to_string()))?
        / 8;
    let scale_bytes = if matches!(
        quantization,
        oi_kit_inference_checkpoint::WeightQuantization::MxFp4
    ) {
        groups
    } else {
        groups
            .checked_mul(scalar_bytes)
            .ok_or_else(|| invalid("entry scale row size overflowed".into()))?
    };
    let bias_bytes = if quantization.has_biases() {
        groups
            .checked_mul(scalar_bytes)
            .ok_or_else(|| invalid("entry bias row size overflowed".into()))?
    } else {
        0
    };
    let row_bytes = packed
        .checked_add(scale_bytes)
        .and_then(|bytes| bytes.checked_add(bias_bytes))
        .ok_or_else(|| invalid("packed entry row total overflowed".into()))?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| invalid("packed entry projection size overflowed".into()))
}

/// Invalid generic addressable-bank member projection.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum AddressableBankMemberError {
    /// Member placement was empty or disagreed with task ownership.
    #[error("invalid addressable bank member placement: {0}")]
    InvalidPlacement(String),
    /// A member contained no parameter task.
    #[error("addressable bank member {key:?} is empty")]
    EmptyMember {
        /// Invalid member identity.
        key: ParameterBankKey,
    },
    /// A member repeated a local binding or logical task.
    #[error("addressable bank member {key:?} repeats a parameter")]
    DuplicateParameter {
        /// Invalid member identity.
        key: ParameterBankKey,
    },
    /// One parameter's exact task closure was inconsistent.
    #[error("invalid addressable bank parameter {parameter:?}: {detail}")]
    InvalidParameter {
        /// Invalid logical parameter.
        parameter: String,
        /// Exact validation failure.
        detail: String,
    },
    /// A source recipe selected no bytes.
    #[error("addressable bank parameter {parameter:?} source byte geometry is zero")]
    ZeroSourceBytes {
        /// Invalid logical parameter.
        parameter: String,
    },
    /// Source binding byte accounting overflowed.
    #[error("addressable bank member {key:?} source byte geometry overflowed")]
    SourceByteOverflow {
        /// Invalid member.
        key: ParameterBankKey,
    },
    /// Selected executable byte accounting overflowed.
    #[error("addressable bank member {key:?} selected byte geometry overflowed")]
    SelectedByteOverflow {
        /// Invalid member identity.
        key: ParameterBankKey,
    },
    /// Selected executable storage was empty.
    #[error("addressable bank parameter {parameter:?} selected byte geometry is zero")]
    ZeroSelectedBytes {
        /// Invalid parameter.
        parameter: String,
    },
    /// Selected executable byte geometry differed from the task.
    #[error("addressable bank parameter {parameter:?} selected bytes differ: expected {expected}, got {actual}")]
    SelectedByteMismatch {
        /// Invalid logical parameter.
        parameter: String,
        /// Authoritative computed byte total.
        expected: u64,
        /// Supplied selected byte total.
        actual: u64,
    },
}

/// Opaque variable-count transport used by architecture-owned expert routing.
///
/// Implementations must preserve peer-block and within-block order, validate
/// every tensor against the selected communication requirement, and retain all
/// native resources until the exact completion has finished.
pub trait ExpertRouteExchange<T> {
    /// Communication or metadata transport failure.
    type Error: std::error::Error + Send + Sync + 'static + Into<oi_kit_inference_nn::Error>;

    /// Completes one all-member vote after local route validation and bank work,
    /// before any member enters reverse exchange. Idle owners participate too.
    /// This is execution agreement, independent of observation or intervention.
    fn agree_provider_success(&mut self, local_success: bool) -> Result<bool, Self::Error>;

    /// Exchanges one tensor whose leading rows match the supplied peer counts.
    fn exchange_tensor(
        &mut self,
        counts: &oi_kit_inference_core::communication::CommunicationPeerCounts,
        value: T,
    ) -> Result<T, Self::Error>;

    /// Exchanges one unsigned metadata value per leading tensor row.
    fn exchange_indices(
        &mut self,
        counts: &oi_kit_inference_core::communication::CommunicationPeerCounts,
        values: Vec<usize>,
    ) -> Result<Vec<usize>, Self::Error>;
}

/// Architecture-selected combination for one expert-exchange batch.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExpertRouteCombination {
    /// Apply each route coefficient once, then add routes targeting one token.
    CoefficientWeightedSum,
    /// Return complete unweighted rows to their original token/selection slots.
    /// Nonlinear expert transformations and weighted accumulation occur later.
    PerSelection,
}

/// Architecture-selected identity and result geometry for one exchange wave.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct ExpertRouteInvocation {
    /// Whether reverse dispatch accumulates tokens or retains individual slots.
    pub combination: ExpertRouteCombination,
    /// Independently identified bank within the logical layer.
    pub bank: RoutedBankId,
    /// Global logical layer ordinal.
    pub unit: usize,
    /// Rank-local output width after a complete expert projection.
    pub output_dimensions: usize,
    /// Addition policy; sequential contributions follow global expert identity.
    pub reduction: oi_kit_inference_nn::GroupReduction,
    /// Prompt or cached-decoding access class.
    pub pass: ExpertPass,
}

/// One owner-local grouped batch submitted after expert exchange.
pub struct AddressableExpertRouteRequest<'a, T> {
    /// Preserved peer/token/slot identities in exchange receive order.
    pub unit_origins: RoutedUnitOrigins<'a>,
    /// Independently identified bank within the logical layer.
    pub bank: RoutedBankId,
    /// Global execution unit containing the addressable expert bank.
    pub unit: usize,
    /// Rows received from every source peer.
    pub input: &'a T,
    /// Checkpoint-global expert identity for every received row.
    ///
    /// Addressable storage keys must be derived from this identity. It is
    /// deliberately kept separate from `owner_local_experts`, whose values
    /// are valid only as indices into the rank-local grouped operator.
    pub global_experts: &'a [usize],
    /// Dense owner-local expert identity for every received row.
    pub owner_local_experts: &'a [usize],
    /// Selected router scores aligned one-for-one with received rows.
    pub selected_scores: &'a T,
    /// Final route coefficients aligned one-for-one with received rows.
    pub coefficients: &'a T,
    /// Prefill or decode execution classification.
    pub pass: ExpertPass,
    /// Storage access classification derived from `pass`.
    pub access: ParameterBankAccess,
    /// Architecture-declared route combination.
    pub combination: ExpertRouteCombination,
}

impl<T> AddressableExpertRouteRequest<'_, T> {
    /// Returns the only valid addressable-bank key for one routed row.
    ///
    /// The owner-local ID is intentionally not accepted here: it addresses the
    /// compact grouped operator, not checkpoint-global storage.
    pub fn addressable_bank_key(&self, row: usize) -> Option<ParameterBankKey> {
        self.global_experts
            .get(row)
            .copied()
            .map(|global| ParameterBankKey::new(self.bank.value() as usize, self.unit, global))
    }

    /// Returns the rank-local grouped-operator ID for one routed row.
    pub fn owner_local_execution_id(&self, row: usize) -> Option<usize> {
        self.owner_local_experts.get(row).copied()
    }
}

/// Local addressable grouped execution used by expert exchange.
///
/// The provider must consume every submitted row exactly once, select its
/// corresponding owner-local expert, and apply its route coefficient exactly
/// once. Acquired bank resources remain provider-owned until the returned
/// tensor is natively complete.
pub trait AddressableExpertRouteProvider<T> {
    /// Acquisition or grouped execution failure.
    type Error: std::error::Error + Send + Sync + Into<oi_kit_inference_nn::Error> + 'static;

    /// Executes one owner-local grouped batch.
    fn execute_addressable_routes(
        &mut self,
        request: AddressableExpertRouteRequest<'_, T>,
    ) -> Result<T, Self::Error>;

    /// Executes one owner-local grouped batch while retaining tensor-parallel
    /// reduction structure.
    ///
    /// Providers without rank-local TP work inherit complete-output behavior.
    /// A TP provider overrides this method and returns its reducible activation
    /// contribution plus the optional selection-weighted post-reduction bias.
    /// The exchange protocol returns both values to their source-token order;
    /// it must not add the bias before the caller's tensor all-sum.
    fn execute_addressable_routes_tensor_parallel(
        &mut self,
        request: AddressableExpertRouteRequest<'_, T>,
    ) -> Result<RoutedExpertTensorParallelOutput<T>, Self::Error> {
        self.execute_addressable_routes(request)
            .map(RoutedExpertTensorParallelOutput::Complete)
    }
}

/// Generic addressable storage and grouped-operator construction mechanisms.
///
/// The mechanism receives already translated bank keys, compact specifications,
/// and access classes. Architecture identity, routing policy, global identity
/// mapping, chunking, and text-session behavior remain outside this contract.
pub trait AddressableGroupedBank<B>:
    crate::ParameterBank<B, Error: From<oi_kit_inference_core::BackendFailure>>
where
    B: GroupedNeuralBackend,
{
    /// Holds stable access to this pool while the driver admits and acquires it.
    fn acquisition_guard(
        &self,
    ) -> Result<impl GroupedBankAcquisitionGuard<Residency = Self::Residency> + '_, Self::Error>;

    /// Constructs one compact gated-product operator from acquired bindings.
    fn gated_product_groups(
        &mut self,
        acquisition: &mut Self::Acquisition,
        spec: &oi_kit_inference_nn::GroupedGatedProductSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::GatedProductGroups, Self::Error>;

    /// Constructs one compact selected-linear bank from acquired bindings.
    fn linear_groups(
        &mut self,
        acquisition: &mut Self::Acquisition,
        spec: &oi_kit_inference_nn::GroupedLinearSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::LinearGroups, Self::Error>;

    /// Constructs compact ReLU-squared projections.
    fn relu2_groups(
        &mut self,
        acquisition: &mut Self::Acquisition,
        spec: &oi_kit_inference_nn::GroupedRelu2Spec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Relu2Groups, Self::Error>;
}

/// Mechanism-only lookup of one grouped operator in an addressable parameter bank.
pub trait AddressableGatedProductBank<B>
where
    B: GroupedNeuralBackend,
{
    /// Bank lookup or construction failure.
    type Error: std::error::Error + Send + Sync + 'static + Into<oi_kit_inference_nn::Error>;

    /// Resolves one generic bank key and exact grouped construction specification.
    fn acquire(
        &mut self,
        key: ParameterBankKey,
        spec: &oi_kit_inference_nn::GroupedGatedProductSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<&mut B::GatedProductGroups, Self::Error>;
}

/// Stable bank identity within a logical layer; independent banks can have
/// different equations, cardinalities, ownership maps, and residency policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoutedBankId(u32);
impl RoutedBankId {
    /// Creates an architecture-declared bank identity.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }
    /// Returns the architecture-declared ordinal.
    pub const fn value(self) -> u32 {
        self.0
    }
}

/// One architecture route batch submitted to a runtime expert provider.
pub struct RoutedExpertRequest<'a, 'observer, T: Tensor> {
    /// Independently identified bank in this logical layer.
    pub bank: RoutedBankId,
    /// Global decoder layer requesting experts.
    pub layer: usize,
    /// Flattened token rows submitted to the selected experts.
    pub input: &'a T,
    /// Backend-native selected expert IDs, scores, and weights.
    pub routes: &'a GroupSelection<T>,
    /// Whether this route batch belongs to prefill or decode.
    pub pass: ExpertPass,
    /// Optional admitted sparse-unit observer. Providers must preserve it through
    /// bank compaction and token chunking; it observes the values used downstream.
    pub unit_observer: Option<&'observer mut dyn RoutedUnitObserver<T>>,
}

impl<T: Tensor> RoutedExpertRequest<'_, '_, T> {
    /// Projects architecture execution semantics into the storage workload
    /// class exposed to backend parameter-bank mechanisms.
    pub const fn parameter_bank_access(&self) -> ParameterBankAccess {
        self.pass.parameter_bank_access()
    }
}

/// Provider result that distinguishes complete outputs from rank-local TP work.
pub enum RoutedExpertTensorParallelOutput<T> {
    /// Provider already completed every required collective and bias addition.
    Complete(T),
    /// Caller must all-sum `reducible`, then add `post_reduce` exactly once.
    Partial(TensorParallelGroupedOutput<T>),
}

/// Completes one rank-local expert output with one all-sum and one post-bias add.
pub fn reduce_tensor_parallel_expert_output<B>(
    output: TensorParallelGroupedOutput<B::Tensor>,
    parallel: &B::ParallelContext,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, oi_kit_inference_nn::Error>
where
    B: GroupedNeuralBackend + DistributedNeuralBackend,
{
    let reduced = B::sum_parallel(output.reducible().clone(), parallel, context)?;
    match output.post_reduce().cloned() {
        Some(bias) => reduced.add(&bias, context),
        None => Ok(reduced),
    }
}

/// Combines two rank-local expert partials without introducing another collective.
pub fn combine_tensor_parallel_expert_outputs<B>(
    left: TensorParallelGroupedOutput<B::Tensor>,
    right: TensorParallelGroupedOutput<B::Tensor>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<TensorParallelGroupedOutput<B::Tensor>, oi_kit_inference_nn::Error>
where
    B: GroupedNeuralBackend,
{
    let post_reduce = match (left.post_reduce().cloned(), right.post_reduce().cloned()) {
        (Some(left), Some(right)) => Some(left.add(&right, context)?),
        (Some(bias), None) | (None, Some(bias)) => Some(bias),
        (None, None) => None,
    };
    Ok(TensorParallelGroupedOutput::new(
        left.reducible().add(right.reducible(), context)?,
        post_reduce,
    ))
}

/// Combines routed/shared provider outputs while requiring one coherent TP mode.
pub fn combine_routed_expert_tensor_parallel<B>(
    left: RoutedExpertTensorParallelOutput<B::Tensor>,
    right: RoutedExpertTensorParallelOutput<B::Tensor>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error>
where
    B: GroupedNeuralBackend,
{
    match (left, right) {
        (
            RoutedExpertTensorParallelOutput::Complete(left),
            RoutedExpertTensorParallelOutput::Complete(right),
        ) => Ok(RoutedExpertTensorParallelOutput::Complete(
            left.add(&right, context)?,
        )),
        (
            RoutedExpertTensorParallelOutput::Partial(left),
            RoutedExpertTensorParallelOutput::Partial(right),
        ) => combine_tensor_parallel_expert_outputs::<B>(left, right, context)
            .map(RoutedExpertTensorParallelOutput::Partial),
        _ => Err(oi_kit_inference_nn::Error::backend(
            "provider mixed complete and rank-local expert outputs in one block",
        )),
    }
}

/// Completes a provider TP result while preserving provider-owned collectives.
pub fn reduce_routed_expert_tensor_parallel<B>(
    output: RoutedExpertTensorParallelOutput<B::Tensor>,
    parallel: &B::ParallelContext,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, oi_kit_inference_nn::Error>
where
    B: GroupedNeuralBackend + DistributedNeuralBackend,
{
    match output {
        RoutedExpertTensorParallelOutput::Complete(output) => Ok(output),
        RoutedExpertTensorParallelOutput::Partial(output) => {
            reduce_tensor_parallel_expert_output::<B>(output, parallel, context)
        }
    }
}

/// Runtime boundary for resident or independently cached routed experts.
///
/// Implementations own identity ordering, acquisition, leases, chunking,
/// budgets, and residency reports. They keep every lease alive until the
/// backend-native result is safe to return. Row lookups use the same unit and
/// completion paths as grouped operations. The backend retains tensor
/// storage, transfers, compact-bank construction, and execution kernels.
pub trait ParameterProvider<B>
where
    B: GroupedNeuralBackend,
{
    /// Provider-specific acquisition or execution failure.
    type Error: std::error::Error
        + Send
        + Sync
        + Into<oi_kit_inference_nn::Error>
        + 'static
        + oi_kit_inference_nn::ClassifiedError;

    /// Whether this prepared provider owns the exact row parameter.
    fn has_row_parameter(&self, _parameter: &oi_kit_inference_nn::ParameterId) -> bool {
        false
    }

    /// Looks up architecture-supplied integer IDs through the shared unit driver.
    /// Providers without a declared table fail before any acquisition.
    fn lookup_rows(
        &mut self,
        spec: &crate::RowLookupSpec,
        _rows: &[u64],
        _access: crate::ParameterBankAccess,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, crate::RowLookupError> {
        Err(crate::RowLookupError::Missing(spec.parameter.clone()))
    }

    /// Optional pre-dispatch control supplied by an instrumented provider adapter.
    fn routing_control(
        &mut self,
        _bank: RoutedBankId,
        _token_rows: u64,
    ) -> Result<Option<oi_kit_inference_nn::routing_intervention::GroupSelectionControl>, Self::Error>
    {
        Ok(None)
    }

    /// Consumes bounded decision evidence before dispatch. Shared experts are not included.
    fn routing_applied(
        &mut self,
        _bank: RoutedBankId,
        _original: Option<crate::RoutingDecision<'_, B::Tensor>>,
        _effective: crate::RoutingDecision<'_, B::Tensor>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Attributes selector failure without claiming cache rollback.
    fn routing_failed(&mut self, _bank: RoutedBankId, _message: &str) {}

    /// Executes one typed route batch while retaining its acquired resources.
    fn forward_grouped(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Returns complete, unweighted expert outputs in original route-slot order.
    /// The shape is `[tokens, selected_slots, output_dimensions]`. Acquisition,
    /// chunking and unit-observer semantics match the combined operation.
    /// Provider failures retain their original error as the neural error's source.
    fn forward_grouped_uncombined(
        &mut self,
        _resident_bank: &mut B::GatedProductGroups,
        _request: RoutedExpertRequest<'_, '_, B::Tensor>,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, oi_kit_inference_nn::Error> {
        Err(oi_kit_inference_nn::Error::from(
            oi_kit_inference_nn::UncombinedGroupedOutputUnavailable,
        ))
    }

    /// Returns unweighted outputs for destination-local, one-expert-per-row work.
    /// The original top-k cardinality does not apply to this compact batch.
    fn forward_compact_grouped_uncombined(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, oi_kit_inference_nn::Error> {
        self.forward_grouped_uncombined(resident_bank, request, context)
    }

    /// Executes destination-local rows that were already expanded to one
    /// owner-local expert per row by the neutral expert exchange.
    ///
    /// The compact request deliberately has route cardinality one; providers
    /// must not compare it with the architecture's original top-k cardinality.
    fn forward_compact_grouped(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        self.forward_grouped(resident_bank, request, context)
    }

    /// Executes an activated selected-linear bank with owned output rows.
    fn forward_linear_routed(
        &mut self,
        resident_bank: &mut B::LinearGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;

    /// Executes a routed ReLU-squared batch.
    fn forward_relu2_routed(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>;
}

/// Additive provider mechanism for tensor-parallel grouped partials.
pub trait TensorParallelParameterProvider<B>: ParameterProvider<B>
where
    B: GroupedNeuralBackend,
{
    /// Returns unweighted per-slot partials and replicated bias. The caller
    /// reconstructs complete experts before nonlinear normalization or routing.
    fn forward_grouped_uncombined_tensor_parallel(
        &mut self,
        _resident_bank: &mut B::GatedProductGroups,
        _request: RoutedExpertRequest<'_, '_, B::Tensor>,
        _partitions: usize,
        _context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error> {
        Err(oi_kit_inference_nn::Error::from(
            oi_kit_inference_nn::UncombinedGroupedOutputUnavailable,
        ))
    }

    /// Executes a rank-local gated-product contribution.
    fn forward_grouped_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error>;

    /// Returns unweighted TP partials for destination-local compact rows.
    fn forward_compact_grouped_uncombined_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error> {
        self.forward_grouped_uncombined_tensor_parallel(resident_bank, request, partitions, context)
    }

    /// Executes destination-local, one-expert-per-row contributions while
    /// preserving the backend's TP reduction and post-bias structure.
    fn forward_compact_grouped_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error> {
        self.forward_grouped_tensor_parallel(resident_bank, request, partitions, context)
    }

    /// Executes a rank-local ReLU-squared contribution.
    fn forward_relu2_routed_tensor_parallel(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error>;
}

/// Stable bank-specific routing observation metadata.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RoutedObservationPoint {
    path: String,
    expert_count: i32,
}
impl RoutedObservationPoint {
    /// Canonical routed module path.
    pub fn path(&self) -> &str {
        &self.path
    }
    /// Global routed cardinality for this bank.
    pub const fn expert_count(&self) -> i32 {
        self.expert_count
    }
}

/// Independently identified routed observation points within one logical layer.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RoutedObservationPoints(
    std::collections::BTreeMap<RoutedBankId, RoutedObservationPoint>,
);
impl RoutedObservationPoints {
    /// Declares the first routing bank in a logical layer.
    pub fn new(bank: RoutedBankId, path: impl Into<String>, expert_count: i32) -> Self {
        Self(std::collections::BTreeMap::from([(
            bank,
            RoutedObservationPoint {
                path: path.into(),
                expert_count,
            },
        )]))
    }
    /// Adds a distinct bank without replacing an existing observation identity.
    pub fn with_bank(
        mut self,
        bank: RoutedBankId,
        path: impl Into<String>,
        expert_count: i32,
    ) -> Result<Self, oi_kit_inference_nn::Error> {
        if self.0.contains_key(&bank) {
            return Err(oi_kit_inference_nn::Error::backend(
                "duplicate routed observation bank",
            ));
        }
        self.0.insert(
            bank,
            RoutedObservationPoint {
                path: path.into(),
                expert_count,
            },
        );
        Ok(self)
    }
    /// Resolves one bank's canonical path and global cardinality.
    pub fn bank(&self, bank: RoutedBankId) -> Option<&RoutedObservationPoint> {
        self.0.get(&bank)
    }
}

/// Failure from either canonical expert execution or its observation hook.
#[derive(Debug)]
pub enum ObservedExpertProviderError<P, O> {
    /// Original sparse-unit observer failure, retained across provider adapters.
    Unit(oi_kit_inference_nn::Error),
    /// Two owners attempted to attach unit observation to the same request.
    DuplicateUnitObserver,
    /// Request names a bank absent from architecture discovery.
    Bank(RoutedBankId),
    /// The wrapped provider rejected or failed the expert request.
    Provider(P),
    /// The observer rejected the normalized routing event.
    Observer(O),
}

impl<P, O> oi_kit_inference_nn::ClassifiedError for ObservedExpertProviderError<P, O>
where
    P: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
    O: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
{
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::Unit(error) => error.kind(),
            Self::Provider(error) => oi_kit_inference_nn::ClassifiedError::failure_kind(error),
            Self::Observer(error) => oi_kit_inference_nn::ClassifiedError::failure_kind(error),
            Self::Bank(_) | Self::DuplicateUnitObserver => BackendFailureKind::InvalidInput,
        }
    }
}

impl<P, O> From<ObservedExpertProviderError<P, O>> for oi_kit_inference_nn::Error
where
    P: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
    O: std::error::Error + Send + Sync + oi_kit_inference_nn::ClassifiedError + 'static,
{
    fn from(error: ObservedExpertProviderError<P, O>) -> Self {
        Self::backend_source(
            oi_kit_inference_nn::ClassifiedError::failure_kind(&error),
            error,
        )
    }
}

impl<P, O> std::fmt::Display for ObservedExpertProviderError<P, O>
where
    P: std::fmt::Display,
    O: std::fmt::Display,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unit(error) => write!(formatter, "routed unit observer failed: {error}"),
            Self::DuplicateUnitObserver => {
                formatter.write_str("routed request already has a unit observer")
            }
            Self::Bank(bank) => write!(
                formatter,
                "unknown routed observation bank {}",
                bank.value()
            ),
            Self::Provider(error) => write!(formatter, "routed expert provider failed: {error}"),
            Self::Observer(error) => write!(formatter, "routed expert observer failed: {error}"),
        }
    }
}

impl<P, O> std::error::Error for ObservedExpertProviderError<P, O>
where
    P: std::error::Error + 'static,
    O: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unit(error) => Some(error),
            Self::Provider(error) => Some(error),
            Self::Observer(error) => Some(error),
            _ => None,
        }
    }
}

impl<P: std::error::Error + Send + Sync + Into<oi_kit_inference_nn::Error> + 'static>
    ObservedExpertProviderError<P, oi_kit_inference_nn::Error>
{
    /// Preserves neural observer failures when returning through an architecture.
    /// Provider failures retain their original typed cause through the same boundary.
    pub fn into_neural_error(self) -> oi_kit_inference_nn::Error {
        match self {
            Self::Unit(error) | Self::Observer(error) => error,
            Self::Provider(error) => {
                let error = error.into();
                oi_kit_inference_nn::Error::backend_source(
                    error.kind(),
                    ObservedExpertProviderError::<_, oi_kit_inference_nn::Error>::Provider(error),
                )
            }
            other => oi_kit_inference_nn::Error::invalid_input_source(other),
        }
    }
}

/// Decorates a routed provider with normalized routing observation.
///
/// The decorator sees the exact request and output of canonical provider
/// execution. It therefore adds observation without reimplementing a model
/// family's block, routing, shape, or residency lifecycle. Tensor-parallel
/// requests are delegated without an event because their provider result may
/// still require an architecture-owned reduction before it is observable.
pub struct ObservedExpertProvider<'a, P, O: ?Sized, E> {
    provider: &'a mut P,
    observer: &'a mut O,
    point: RoutedObservationPoints,
    unit_failure: Option<oi_kit_inference_nn::Error>,
    error: std::marker::PhantomData<fn() -> E>,
}

impl<'a, P, O: ?Sized, E> ObservedExpertProvider<'a, P, O, E> {
    /// Wraps `provider` for one canonical routed module invocation.
    pub fn new(provider: &'a mut P, observer: &'a mut O, point: RoutedObservationPoints) -> Self {
        Self {
            provider,
            observer,
            point,
            unit_failure: None,
            error: std::marker::PhantomData,
        }
    }

    /// Executes a neural architecture adapter while preserving a unit callback
    /// failure even if that adapter formats its generic provider error as text.
    pub fn execute_neural<R>(
        mut self,
        execute: impl FnOnce(&mut Self) -> Result<R, oi_kit_inference_nn::Error>,
    ) -> Result<R, oi_kit_inference_nn::Error> {
        let result = execute(&mut self);
        match self.unit_failure {
            Some(error) => Err(error),
            None => result,
        }
    }

    fn observe<T, ObservationError>(
        &mut self,
        point: &RoutedObservationPoint,
        routes: &oi_kit_inference_nn::GroupSelection<T>,
        output: &T,
    ) -> Result<T, ObservationError>
    where
        T: Clone,
        O: ActivationObserver<T, ObservationError>,
    {
        self.observer.observe_routing(RoutingObservation {
            path: point.path(),
            selected_experts: routes.group_indices(),
            selected_scores: routes.selected_scores(),
            coefficients: routes.coefficients(),
            routed_output: output,
            local_routed_output: None,
            reduced_routed_output: None,
            shared_output: None,
            combined_output: None,
            expert_count: point.expert_count(),
        })?;
        observe_and_intervene(self.observer, &format!("{}.output", point.path()), output)
    }
}

impl<B, P, O, E> ParameterProvider<B> for ObservedExpertProvider<'_, P, O, E>
where
    B: GroupedNeuralBackend,
    P: ParameterProvider<B>,
    O: ActivationObserver<B::Tensor, E> + ?Sized,
    E: std::error::Error + Send + Sync + 'static + oi_kit_inference_nn::ClassifiedError,
{
    type Error = ObservedExpertProviderError<P::Error, E>;

    fn has_row_parameter(&self, parameter: &oi_kit_inference_nn::ParameterId) -> bool {
        self.provider.has_row_parameter(parameter)
    }
    fn lookup_rows(
        &mut self,
        spec: &crate::RowLookupSpec,
        rows: &[u64],
        access: crate::ParameterBankAccess,
        context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, crate::RowLookupError> {
        self.provider.lookup_rows(spec, rows, access, context)
    }
    fn routing_control(
        &mut self,
        bank: RoutedBankId,
        token_rows: u64,
    ) -> Result<Option<oi_kit_inference_nn::routing_intervention::GroupSelectionControl>, Self::Error>
    {
        let point = self
            .point
            .bank(bank)
            .ok_or(ObservedExpertProviderError::Bank(bank))?;
        self.observer
            .routing_control(point.path(), token_rows)
            .map_err(ObservedExpertProviderError::Observer)
    }

    fn routing_applied(
        &mut self,
        bank: RoutedBankId,
        original: Option<crate::RoutingDecision<'_, B::Tensor>>,
        effective: crate::RoutingDecision<'_, B::Tensor>,
    ) -> Result<(), Self::Error> {
        let point = self
            .point
            .bank(bank)
            .ok_or(ObservedExpertProviderError::Bank(bank))?;
        self.observer
            .routing_applied(point.path(), original, effective)
            .map_err(ObservedExpertProviderError::Observer)
    }

    fn routing_failed(&mut self, bank: RoutedBankId, message: &str) {
        if let Some(point) = self.point.bank(bank) {
            self.observer.routing_failed(point.path(), message);
        }
    }

    fn forward_compact_grouped_uncombined(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, oi_kit_inference_nn::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or_else(|| {
                oi_kit_inference_nn::Error::from(ObservedExpertProviderError::<P::Error, E>::Bank(
                    request.bank,
                ))
            })?
            .clone();
        // Raw expert values are transformed by the architecture before they
        // become a logical routed output. Only unit observations run here.
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider
                .forward_compact_grouped_uncombined(resident_bank, request, context)
        })
        .map_err(oi_kit_inference_nn::Error::from)
    }

    fn forward_grouped_uncombined(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, oi_kit_inference_nn::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or_else(|| {
                oi_kit_inference_nn::Error::from(ObservedExpertProviderError::<P::Error, E>::Bank(
                    request.bank,
                ))
            })?
            .clone();
        // Raw expert values are transformed by the architecture before they
        // become a logical routed output. Only unit observations run here.
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider
                .forward_grouped_uncombined(resident_bank, request, context)
        })
        .map_err(oi_kit_inference_nn::Error::from)
    }

    fn forward_grouped(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or(ObservedExpertProviderError::Bank(request.bank))?
            .clone();
        let routes = request.routes;
        let output = with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider
                .forward_grouped(resident_bank, request, context)
        })
        .inspect_err(|error| {
            if let ObservedExpertProviderError::Unit(cause) = error {
                self.unit_failure = Some(cause.clone());
            }
        })?;
        self.observe(&point, routes, &output)
            .map_err(ObservedExpertProviderError::Observer)
    }

    /// Executes an activated selected-linear bank with owned output rows.
    fn forward_linear_routed(
        &mut self,
        resident_bank: &mut B::LinearGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or(ObservedExpertProviderError::Bank(request.bank))?
            .clone();
        let routes = request.routes;
        let output = self
            .provider
            .forward_linear_routed(resident_bank, request, context)
            .map_err(ObservedExpertProviderError::Provider)?;
        self.observe(&point, routes, &output)
            .map_err(ObservedExpertProviderError::Observer)
    }

    fn forward_relu2_routed(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or(ObservedExpertProviderError::Bank(request.bank))?
            .clone();
        let routes = request.routes;
        let output = with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider
                .forward_relu2_routed(resident_bank, request, context)
        })
        .inspect_err(|error| {
            if let ObservedExpertProviderError::Unit(cause) = error {
                self.unit_failure = Some(cause.clone());
            }
        })?;
        self.observe(&point, routes, &output)
            .map_err(ObservedExpertProviderError::Observer)
    }
}

impl<B, P, O, E> TensorParallelParameterProvider<B> for ObservedExpertProvider<'_, P, O, E>
where
    B: GroupedNeuralBackend,
    P: TensorParallelParameterProvider<B>,
    O: ActivationObserver<B::Tensor, E> + ?Sized,
    E: std::error::Error + Send + Sync + 'static + oi_kit_inference_nn::ClassifiedError,
{
    fn forward_compact_grouped_uncombined_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or_else(|| {
                oi_kit_inference_nn::Error::from(ObservedExpertProviderError::<P::Error, E>::Bank(
                    request.bank,
                ))
            })?
            .clone();
        // Raw expert values are transformed by the architecture before they
        // become a logical routed output. Only unit observations run here.
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider
                .forward_compact_grouped_uncombined_tensor_parallel(
                    resident_bank,
                    request,
                    partitions,
                    context,
                )
        })
        .map_err(oi_kit_inference_nn::Error::from)
    }

    fn forward_grouped_uncombined_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or_else(|| {
                oi_kit_inference_nn::Error::from(ObservedExpertProviderError::<P::Error, E>::Bank(
                    request.bank,
                ))
            })?
            .clone();
        // Raw expert values are transformed by the architecture before they
        // become a logical routed output. Only unit observations run here.
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider.forward_grouped_uncombined_tensor_parallel(
                resident_bank,
                request,
                partitions,
                context,
            )
        })
        .map_err(oi_kit_inference_nn::Error::from)
    }

    fn forward_grouped_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or(ObservedExpertProviderError::Bank(request.bank))?;
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider.forward_grouped_tensor_parallel(
                resident_bank,
                request,
                partitions,
                context,
            )
        })
        .inspect_err(|error| {
            if let ObservedExpertProviderError::Unit(cause) = error {
                self.unit_failure = Some(cause.clone());
            }
        })
    }

    fn forward_relu2_routed_tensor_parallel(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error> {
        let point = self
            .point
            .bank(request.bank)
            .ok_or(ObservedExpertProviderError::Bank(request.bank))?;
        with_routed_unit_observer(self.observer, point.path(), request, |request| {
            self.provider.forward_relu2_routed_tensor_parallel(
                resident_bank,
                request,
                partitions,
                context,
            )
        })
        .inspect_err(|error| {
            if let ObservedExpertProviderError::Unit(cause) = error {
                self.unit_failure = Some(cause.clone());
            }
        })
    }
}

fn attach_unit_observer<'data, 'a, 'source: 'a, T, O, E, P>(
    observer: &'a mut O,
    path: &str,
    request: RoutedExpertRequest<'data, 'source, T>,
) -> Result<RoutedExpertRequest<'data, 'a, T>, ObservedExpertProviderError<P, E>>
where
    T: Tensor,
    O: ActivationObserver<T, E> + ?Sized,
{
    let added = observer
        .routed_unit_observer(path)
        .map_err(ObservedExpertProviderError::Observer)?;
    if added.is_some() && request.unit_observer.is_some() {
        return Err(ObservedExpertProviderError::DuplicateUnitObserver);
    }
    Ok(RoutedExpertRequest {
        bank: request.bank,
        layer: request.layer,
        input: request.input,
        routes: request.routes,
        pass: request.pass,
        unit_observer: added.or(request
            .unit_observer
            .map(|observer| observer as &'a mut (dyn RoutedUnitObserver<T> + 'a))),
    })
}

struct RecordingUnitObserver<'a, T: Tensor> {
    inner: &'a mut dyn RoutedUnitObserver<T>,
    failure: &'a mut Option<oi_kit_inference_nn::Error>,
}
impl<T: Tensor> RoutedUnitObserver<T> for RecordingUnitObserver<'_, T> {
    fn begin_invocation(
        &mut self,
        invocation: &RoutedUnitInvocation<'_, T>,
    ) -> Result<(), oi_kit_inference_nn::Error> {
        self.inner
            .begin_invocation(invocation)
            .inspect_err(|error| {
                self.failure.get_or_insert_with(|| error.clone());
            })
    }
    fn finish_invocation(&mut self, success: bool) -> Result<(), oi_kit_inference_nn::Error> {
        self.inner.finish_invocation(success).inspect_err(|error| {
            if success {
                self.failure.get_or_insert_with(|| error.clone());
            }
        })
    }
    fn invocation_active(&self) -> bool {
        self.inner.invocation_active()
    }
    fn observe(
        &mut self,
        batch: &RoutedUnitBatch<'_, T>,
    ) -> Result<(), oi_kit_inference_nn::Error> {
        self.inner.observe(batch).inspect_err(|error| {
            self.failure.get_or_insert_with(|| error.clone());
        })
    }
    fn intervene(
        &mut self,
        batch: &RoutedUnitBatch<'_, T>,
    ) -> Result<Option<T>, oi_kit_inference_nn::Error> {
        self.inner.intervene(batch).inspect_err(|error| {
            self.failure.get_or_insert_with(|| error.clone());
        })
    }
    fn observe_effective(
        &mut self,
        batch: &RoutedUnitBatch<'_, T>,
    ) -> Result<(), oi_kit_inference_nn::Error> {
        self.inner.observe_effective(batch).inspect_err(|error| {
            self.failure.get_or_insert_with(|| error.clone());
        })
    }
}
/// Attaches a borrowed unit observer for one routed invocation and preserves its
/// original failure across provider error adaptation. Architecture drivers that
/// observe shared and routed outputs together use this without duplicating their
/// completed routing event. No completed-output observation is emitted here.
pub fn with_routed_unit_observer<'data, T, O, E, P, R>(
    observer: &mut O,
    path: &str,
    request: RoutedExpertRequest<'data, '_, T>,
    execute: impl for<'unit> FnOnce(RoutedExpertRequest<'data, 'unit, T>) -> Result<R, P>,
) -> Result<R, ObservedExpertProviderError<P, E>>
where
    T: Tensor,
    O: ActivationObserver<T, E> + ?Sized,
{
    let request = attach_unit_observer(observer, path, request)?;
    let mut failure = None;
    let mut recording = request.unit_observer.map(|inner| RecordingUnitObserver {
        inner,
        failure: &mut failure,
    });
    let result = execute(RoutedExpertRequest {
        bank: request.bank,
        layer: request.layer,
        input: request.input,
        routes: request.routes,
        pass: request.pass,
        unit_observer: recording
            .as_mut()
            .map(|observer| observer as &mut dyn RoutedUnitObserver<T>),
    });
    match failure {
        Some(error) => Err(ObservedExpertProviderError::Unit(error)),
        None => result.map_err(ObservedExpertProviderError::Provider),
    }
}

/// Provider for a fully resident expert bank.
#[derive(Debug, Default, Clone, Copy)]
pub struct ResidentExpertProvider;

impl<B> ParameterProvider<B> for ResidentExpertProvider
where
    B: GroupedNeuralBackend,
{
    type Error = oi_kit_inference_nn::Error;

    fn forward_grouped_uncombined(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, oi_kit_inference_nn::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                resident_bank.forward_uncombined(request.input, request.routes, context, observer)
            },
        )
    }

    fn forward_grouped(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                resident_bank.forward_grouped_with_unit_observer(
                    request.input,
                    request.routes,
                    context,
                    observer,
                )
            },
        )
    }

    /// Executes an activated selected-linear bank with owned output rows.
    fn forward_linear_routed(
        &mut self,
        resident_bank: &mut B::LinearGroups,
        request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        if request.unit_observer.is_some() {
            return Err(oi_kit_inference_nn::Error::from(
                oi_kit_inference_nn::GroupedUnitError::Unavailable,
            ));
        }
        resident_bank.forward_grouped(request.input, request.routes, context)
    }

    fn forward_relu2_routed(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                resident_bank.forward_grouped_with_unit_observer(
                    request.input,
                    request.routes,
                    context,
                    observer,
                )
            },
        )
    }
}

impl<B> TensorParallelParameterProvider<B> for ResidentExpertProvider
where
    B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend,
{
    fn forward_grouped_uncombined_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, oi_kit_inference_nn::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                B::gated_product_groups_uncombined_tensor_parallel(
                    resident_bank,
                    request.input,
                    request.routes,
                    partitions,
                    context,
                    observer,
                )
            },
        )
        .map(RoutedExpertTensorParallelOutput::Partial)
    }

    fn forward_grouped_tensor_parallel(
        &mut self,
        resident_bank: &mut B::GatedProductGroups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                B::gated_product_groups_tensor_parallel_with_unit_observer(
                    resident_bank,
                    request.input,
                    request.routes,
                    partitions,
                    context,
                    observer,
                )
            },
        )
        .map(RoutedExpertTensorParallelOutput::Partial)
    }

    fn forward_relu2_routed_tensor_parallel(
        &mut self,
        resident_bank: &mut B::Relu2Groups,
        mut request: RoutedExpertRequest<'_, '_, B::Tensor>,
        partitions: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<RoutedExpertTensorParallelOutput<B::Tensor>, Self::Error> {
        with_provider_unit_observer(
            &mut request.unit_observer,
            request.routes.group_indices(),
            None,
            0,
            |observer| {
                B::relu2_groups_tensor_parallel_with_unit_observer(
                    resident_bank,
                    request.input,
                    request.routes,
                    partitions,
                    context,
                    observer,
                )
            },
        )
        .map(RoutedExpertTensorParallelOutput::Partial)
    }
}

mod installed;

pub use storage::ScopedParameterBank;
