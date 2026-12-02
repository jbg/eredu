//! Portable binding of independently addressable parameter units.

use oi_kit_inference_core::checkpoint_mechanisms::unit_binding::{
    ComponentPreparationScope, NativeParameterUnitBinding, ParameterStorageBinding,
};

use oi_kit_inference_checkpoint::store::SharedCheckpointSource;
use oi_kit_inference_core::residency::parameter_binding::WeightBinding;
use oi_kit_inference_core::residency::ResidencyStorageMechanisms;
use oi_kit_inference_core::{
    residency::{
        MemoryTier, OffloadUnitId, ParameterConversionRetentionEligibility,
        ParameterConversionRetentionPolicy, ResidencyStorage,
    },
    BackendFailure,
};
use oi_kit_inference_nn::{NeuralBackend, Parameterized};
use std::{collections::BTreeSet, sync::Arc};

use crate::{
    bounded_execution::units::BoundUnitStorage,
    dense::{DenseStreamController, DenseStreamMechanisms},
    residency::{PreparedResidency, ResidencyAccess, ResidencyDriver},
    ExecutionUnitAddressMap, ImmutableParameterPolicy, LayerWeightResidency,
    LayerwiseModelMetadata, LayerwisePolicy, PreparedParameterResources, UnitPolicyResidency,
};

/// Admitted residency for the parameter backend used by the native storage.
pub type PreparedUnitResidency<R> =
    PreparedResidency<<<R as ResidencyAccess>::Storage as ResidencyStorage>::Backend>;

/// Admitted layout for the portable owner of the bound parameter units.
pub struct ParameterUnitLayout {
    /// Ordered invocation and storage geometry.
    pub invocations: ExecutionUnitAddressMap,
    /// Physical unit identities in storage order.
    pub unit_ids: Vec<OffloadUnitId>,
    /// Selected storage and sampling configuration.
    pub residency: LayerWeightResidency,
    /// Capacity and residency metadata for the installed units.
    pub metadata: LayerwiseModelMetadata,
}

/// Exact leases and streaming resources prepared for the selected unit layout.
pub struct ParameterUnitStorageResources<R: DenseStreamMechanisms> {
    /// Device transfer and leases for each fully resident unit in storage order.
    pub resident_transfer: Option<R::Transfer>,
    /// Physical units pinned by the residency plan.
    pub pinned_units: BTreeSet<OffloadUnitId>,
    /// Bounded dense streaming controller when selected.
    pub dense: Option<Arc<DenseStreamController<R>>>,
}

type UnitResidency<B, M> = ResidencyDriver<<M as ParameterStorageBinding<B>>::ResidencyMechanisms>;

/// Source and pinned parameters still owned by the ordinary execution policy.
pub struct OrdinaryParameterInputs {
    /// Exact retained source.
    pub source: SharedCheckpointSource,
    /// Binding destinations pinned across ordinary execution.
    pub pinned: Vec<WeightBinding>,
    /// Selected immutable parameter policy.
    pub residency: LayerWeightResidency,
}

/// Divides the physical budget between independently retained unit policies.
/// The input counts are exact device windows (including any pinned weights)
/// and host capacities for the selected storage mechanism.
pub fn split_parameter_budgets(
    residency: LayerWeightResidency,
    ordinary: (u64, u64),
    auxiliary: (u64, u64),
) -> Result<(LayerWeightResidency, LayerWeightResidency), BackendFailure> {
    if residency.is_fully_resident() {
        return Ok((residency, residency));
    }
    let limits = residency.offload().map_err(BackendFailure::from_error)?;
    for (resource, first, second, limit) in [
        (
            "device",
            ordinary.0,
            auxiliary.0,
            limits.device_budget_bytes(),
        ),
        ("host", ordinary.1, auxiliary.1, limits.host_budget_bytes()),
    ] {
        let required = first.checked_add(second).ok_or_else(|| {
            BackendFailure::from_error(std::io::Error::other(
                "combined component parameter bytes overflow",
            ))
        })?;
        if let Some(limit) = limit.filter(|&limit| required > limit) {
            return Err(BackendFailure::from_error(std::io::Error::other(format!(
                "combined components require {required} {resource} parameter bytes, exceeding budget {limit}",
            ))));
        }
    }
    let policy = |(device, host)| {
        residency
            .with_component_budgets(device, Some(host))
            .map_err(BackendFailure::from_error)
    };
    Ok((policy(ordinary)?, policy(auxiliary)?))
}

/// Sizes one independently bound component using exact native host capacities.
pub fn component_parameter_budget<B, M>(
    mechanisms: &M,
    invocations: &ExecutionUnitAddressMap,
    pinned: &[WeightBinding],
    units: &[Vec<WeightBinding>],
    residency: LayerWeightResidency,
) -> Result<(u64, u64), BackendFailure>
where
    B: NeuralBackend,
    M: ParameterStorageBinding<B>,
{
    ComponentParameterGeometry::new(invocations, pinned, units, |unit| {
        mechanisms.unit_host_capacity(unit)
    })?
    .budget(residency)
}

/// Retained physical payloads and native host transfer capacities of one component.
pub struct ComponentParameterGeometry {
    invocations: ExecutionUnitAddressMap,
    pinned: u64,
    device: Vec<u64>,
    host: Vec<u64>,
}

impl ComponentParameterGeometry {
    /// Measures the exact prepared bindings once for comparisons across residency policies.
    pub fn new(
        invocations: &ExecutionUnitAddressMap,
        pinned: &[WeightBinding],
        units: &[Vec<WeightBinding>],
        host_capacity: impl Fn(&[WeightBinding]) -> Result<u64, BackendFailure>,
    ) -> Result<Self, BackendFailure> {
        use oi_kit_inference_core::residency::parameter_binding::physical_binding_bytes;
        Ok(Self {
            invocations: invocations.clone(),
            pinned: physical_binding_bytes(pinned).map_err(BackendFailure::from_error)?,
            device: units
                .iter()
                .map(|unit| physical_binding_bytes(unit))
                .collect::<Result<_, _>>()
                .map_err(BackendFailure::from_error)?,
            host: units
                .iter()
                .map(|unit| host_capacity(unit))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Physical weights pinned outside the unit schedule.
    pub fn pinned_bytes(&self) -> u64 {
        self.pinned
    }

    /// Number of independently materialized owners.
    pub fn unit_count(&self) -> usize {
        self.device.len()
    }

    /// Required device bytes (including pinned weights) and host transfer capacity.
    pub fn budget(&self, residency: LayerWeightResidency) -> Result<(u64, u64), BackendFailure> {
        let limits = crate::execution_unit_resource_requirements(
            &self.invocations,
            &self.device,
            &self.host,
            residency,
            Default::default(),
        )
        .map_err(BackendFailure::from_error)?;
        let device = self
            .pinned
            .checked_add(limits.required_device_bytes)
            .ok_or_else(|| {
                BackendFailure::from_error(std::io::Error::other(
                    "component parameter bytes overflow",
                ))
            })?;
        Ok((device, limits.required_host_bytes))
    }
}

/// Portable storage constructed from the backend's native unit mechanisms.
pub type ParameterUnitStorage<B, M> = BoundUnitStorage<
    <M as ParameterStorageBinding<B>>::ResidencyMechanisms,
    <M as ParameterStorageBinding<B>>::UnitOperations,
>;

/// Portable layerwise execution over the exact storage and leases of a backend.
pub type ParameterUnitPolicy<B, U, M> = crate::bounded_execution::units::BoundParameterUnitPolicy<
    B,
    U,
    <M as ParameterStorageBinding<B>>::ResidencyMechanisms,
    <M as ParameterStorageBinding<B>>::UnitOperations,
    <M as ParameterStorageBinding<B>>::ImmutableParameters,
>;

/// Portable residency policy derived from the native unit mechanisms.
pub trait ParameterUnitMechanisms<B: NeuralBackend>: NativeParameterUnitBinding<B> {
    /// Selected residency policy for a sequence of parameterized units.
    type UnitPolicy<U>: LayerwisePolicy<B, U, Error = Self::UnitError>
        + crate::UnitResidencyTelemetry<Error = Self::UnitError>
        + crate::bounded_execution::units::BindResidentPolicy<B, U, ParameterUnitStorage<B, Self>>
        + crate::bounded_execution::units::BindBoundedPolicy<U, ParameterUnitStorage<B, Self>>
        + UnitPolicyResidency
        + crate::LocalParameterRetention
        + ImmutableParameterPolicy<B, Certificate = Self::ImmutableParameters>
        + Clone
        + 'static
    where
        U: Parameterized<B::Tensor> + 'static;
}

impl<B: NeuralBackend, M: NativeParameterUnitBinding<B>> ParameterUnitMechanisms<B> for M {
    type UnitPolicy<U>
        = ParameterUnitPolicy<B, U, M>
    where
        U: Parameterized<B::Tensor> + 'static;
}

/// Plans and materializes exact pinned and independently acquired parameter units.
#[allow(clippy::too_many_arguments)]
pub fn prepare_parameter_unit_storage<B, M, SM>(
    mechanisms: &M,
    source: SharedCheckpointSource,
    static_modules: &mut SM,
    invocations: &ExecutionUnitAddressMap,
    residency: LayerWeightResidency,
    pinned: Vec<WeightBinding>,
    units: Vec<Vec<WeightBinding>>,
    ignored: impl Fn(&str) -> bool,
    conversion_retention: Option<(
        Option<ParameterConversionRetentionPolicy>,
        ParameterConversionRetentionEligibility,
    )>,
) -> Result<(ParameterUnitStorage<B, M>, LayerwiseModelMetadata), BackendFailure>
where
    B: NeuralBackend,
    M: ParameterStorageBinding<B>,
    SM: Parameterized<B::Tensor>,
{
    crate::checkpoint_quantization::realize_prepared_quantization(&source, || {
        mechanisms.unit_quantizer()
    })?;
    let resources = crate::prepare_parameter_resources(
        source.as_ref(),
        invocations,
        residency,
        pinned,
        units,
        Vec::new(),
        ignored,
        |bindings| mechanisms.unit_host_capacity(bindings),
    )
    .map_err(BackendFailure::from_error)?;
    materialize_parameter_units(
        mechanisms,
        source,
        static_modules,
        resources,
        None,
        conversion_retention,
        None,
    )
}

/// Binds exact prepared parameters, constructing resident units in portable code.
pub fn bind_parameter_units<B, M, U>(
    mechanisms: &M,
    source: SharedCheckpointSource,
    invocations: ExecutionUnitAddressMap,
    units: Vec<Vec<WeightBinding>>,
    residency: LayerWeightResidency,
    build_resident: impl FnOnce() -> Result<Vec<U>, BackendFailure>,
) -> Result<(M::UnitPolicy<U>, LayerwiseModelMetadata), BackendFailure>
where
    B: NeuralBackend,
    M: ParameterUnitMechanisms<B>,
    U: Parameterized<B::Tensor> + 'static,
{
    let scope = mechanisms.begin_unit_binding()?;
    let result = (|| {
        let (storage, metadata) = prepare_parameter_unit_storage(
            mechanisms,
            source,
            &mut crate::EmptyParameterModule,
            &invocations,
            residency,
            Vec::new(),
            units,
            |_| false,
            None,
        )?;
        let policy = if residency.is_fully_resident() {
            let units = build_resident()?;
            bind_component_resident_units(mechanisms, storage, units)?
        } else {
            <M::UnitPolicy<U> as crate::bounded_execution::units::BindBoundedPolicy<_, _>>::bind_bounded(storage)
        };
        Ok((policy, metadata))
    })();
    scope.finish(result)
}

/// Validates and binds the admitted storage shared by local and pipeline components.
pub(crate) fn materialize_component_storage<B, S, A, M>(
    mechanisms: &M,
    architecture: &mut A,
    source: SharedCheckpointSource,
    invocations: &ExecutionUnitAddressMap,
    residency: LayerWeightResidency,
    pinned: Vec<WeightBinding>,
    units: Vec<Vec<WeightBinding>>,
    conversion_retention: Option<(
        Option<ParameterConversionRetentionPolicy>,
        ParameterConversionRetentionEligibility,
    )>,
) -> Result<(ParameterUnitStorage<B, M>, LayerwiseModelMetadata), BackendFailure>
where
    B: NeuralBackend,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
    M: ParameterUnitMechanisms<B>,
{
    let declared = architecture
        .execution_unit_storage_map()
        .map_err(BackendFailure::from_error)?;
    let logical = architecture
        .execution_unit_layout()
        .map_err(BackendFailure::from_error)?;
    declared
        .validate_layout(&logical)
        .map_err(BackendFailure::from_error)?;
    if declared
        .select_invocations(invocations.logical_addresses())
        .map_err(BackendFailure::from_error)?
        != *invocations
    {
        return Err(BackendFailure::from_error(
            oi_kit_inference_nn::Error::backend(
                "prepared invocation map differs from architecture storage ownership",
            ),
        ));
    }
    let ordinary = architecture.bind_auxiliary_units(
        mechanisms,
        OrdinaryParameterInputs {
            source,
            pinned,
            residency,
        },
        invocations,
        &units,
    )?;
    prepare_parameter_unit_storage(
        mechanisms,
        ordinary.source,
        architecture.static_modules_mut(),
        invocations,
        ordinary.residency,
        ordinary.pinned,
        units,
        |_| false,
        conversion_retention,
    )
}

/// Opens admitted residency and pins static parameters before publishing unit storage.
pub(crate) fn materialize_parameter_units<B, M, SM>(
    mechanisms: &M,
    source: SharedCheckpointSource,
    static_modules: &mut SM,
    resources: PreparedParameterResources,
    population: Option<crate::bounded_execution::units::SelectiveUnitParameters<B::Tensor>>,
    conversion_retention: Option<(
        Option<ParameterConversionRetentionPolicy>,
        ParameterConversionRetentionEligibility,
    )>,
    supplementary: Option<crate::speculative::PredictionResidency<UnitResidency<B, M>>>,
) -> Result<(ParameterUnitStorage<B, M>, LayerwiseModelMetadata), BackendFailure>
where
    B: NeuralBackend,
    M: ParameterStorageBinding<B>,
    SM: Parameterized<B::Tensor>,
{
    let source = resources
        .restrict_primary_source(source)
        .map_err(BackendFailure::from_error)?;
    let PreparedParameterResources {
        residency: options,
        plan,
        definitions,
        sources,
        invocations,
        unit_ids,
        static_id,
        static_parameters,
        metadata,
        ..
    } = resources;
    let prepared = PreparedUnitResidency::<UnitResidency<B, M>>::new(
        source.clone(),
        sources,
        plan,
        definitions,
        Vec::new(),
    )
    .map_err(BackendFailure::from_error)?;
    let prepared = match conversion_retention {
        Some((requested, eligibility)) => {
            prepared.select_conversion_retention(requested, eligibility)
        }
        None => prepared,
    };
    let residency = prepared
        .install::<UnitResidency<B, M>>(
            mechanisms.unit_residency_context(options.dense().is_some())?,
        )
        .map_err(BackendFailure::from_error)?;
    residency.initialize().map_err(BackendFailure::from_error)?;
    let pinned = static_id
        .map(|id| {
            let lease = residency
                .acquire(&id, MemoryTier::Device)
                .map_err(BackendFailure::from_error)?;
            let unit = crate::parameter::resident_parameter_values::<M::Parameters, _>(
                &lease,
                M::retain_parameter,
            )?;
            crate::bind_materialized_unit_excluding::<M::Parameters, _, _>(
                static_modules,
                unit,
                |id| !static_parameters.contains(id.as_str()),
            )
            .map_err(BackendFailure::from_error)?;
            Ok::<_, BackendFailure>(lease)
        })
        .transpose()?;
    let layout = ParameterUnitLayout {
        invocations,
        unit_ids,
        residency: options,
        metadata: metadata.clone(),
    };
    let dense = DenseStreamController::for_parameter_units(&residency, &layout)
        .map_err(BackendFailure::from_error)?;
    let pinned_units = residency
        .pinned_unit_ids(&layout.unit_ids)
        .map_err(BackendFailure::from_error)?;
    let resident_transfer = if options.is_fully_resident() {
        let requests = layout
            .unit_ids
            .iter()
            .cloned()
            .map(|id| (id, 1))
            .collect::<Vec<_>>();
        Some(
            residency
                .acquire_many_with_transfer(&requests, MemoryTier::Device)
                .map_err(BackendFailure::from_error)?,
        )
    } else {
        None
    };
    let native = mechanisms.unit_operations();
    let supplementary_owner = supplementary.as_ref().map(|_| residency.clone());
    let storage = BoundUnitStorage::new(
        residency,
        source,
        layout,
        ParameterUnitStorageResources {
            resident_transfer,
            pinned_units,
            dense,
        },
        native,
        population,
        pinned,
    )
    .map_err(BackendFailure::from_error)?;
    if let (Some(supplementary), Some(owner)) = (supplementary, supplementary_owner) {
        supplementary.attach(&owner)?;
    }
    Ok((storage, metadata))
}

/// Native storage used to derive the portable owner of supplementary weights.
pub trait WeightResidencyStorage {
    /// Shared owner into which the runtime installs supplementary units.
    type Owner;
}

impl<N: ResidencyStorageMechanisms> WeightResidencyStorage for N {
    type Owner = ResidencyDriver<N>;
}

/// Portable weight inputs supplied by the selected local or partitioned route.
pub struct ReplicatedWeightOptions<N: WeightResidencyStorage> {
    /// Supplementary predictor units sharing the same residency authority.
    pub supplementary: crate::speculative::PredictionResidency<N::Owner>,
    /// Admitted checkpoint keys supplied by other owners.
    pub ignored_sources: BTreeSet<String>,
}

impl<N: WeightResidencyStorage> Default for ReplicatedWeightOptions<N> {
    fn default() -> Self {
        Self {
            supplementary: Default::default(),
            ignored_sources: BTreeSet::new(),
        }
    }
}

/// Installation of prepared parameter storage before the execution policy takes ownership.
pub trait BindReplicatedParameterStorage<B: NeuralBackend> {
    /// Owner that the selected supplementary units will share.
    type WeightStorage: crate::WeightResidencyStorage;

    /// Parameter storage supplied to the installed policy.
    type Storage;

    /// Binds the admitted ordinary and auxiliary parameter storage.
    fn bind<A, S>(
        self,
        prepared: Option<crate::PreparedReplicatedParameterBindings>,
        weights: ReplicatedWeightOptions<Self::WeightStorage>,
        architecture: &mut A,
        selected: &crate::SelectedReplicatedTextRealization,
    ) -> Result<Self::Storage, BackendFailure>
    where
        S: crate::RuntimeState<B>,
        A: crate::LayeredArchitecture<B, S>;
}

impl<B, M> BindReplicatedParameterStorage<B> for &M
where
    B: NeuralBackend,
    M: ParameterUnitMechanisms<B>,
{
    type Storage = ParameterUnitStorage<B, M>;
    type WeightStorage = M::ResidencyMechanisms;

    fn bind<A, S>(
        self,
        prepared: Option<crate::PreparedReplicatedParameterBindings>,
        weights: ReplicatedWeightOptions<Self::WeightStorage>,
        architecture: &mut A,
        selected: &crate::SelectedReplicatedTextRealization,
    ) -> Result<Self::Storage, BackendFailure>
    where
        S: crate::RuntimeState<B>,
        A: crate::LayeredArchitecture<B, S>,
    {
        let prepared = prepared.ok_or_else(|| {
            BackendFailure::from_error(std::io::Error::other(
                "parameter binding requires a retained checkpoint source",
            ))
        })?;
        let population = crate::bounded_execution::units::SelectiveUnitParameters::new(
            prepared.excluded_parameters.clone(),
        );
        let mut supplementary = weights.supplementary;
        let requirements = selected.requirements();
        let mut ignored_sources = weights.ignored_sources;
        ignored_sources.extend(requirements.nonparameter_sources().iter().cloned());
        for parameter in requirements.parameters() {
            ignored_sources.extend(parameter.admitted_redundant_sources().iter().cloned());
            if prepared.excluded_parameters.contains(parameter.name())
                || prepared
                    .local_parameters
                    .as_ref()
                    .is_some_and(|local| !local.contains(parameter.name()))
            {
                ignored_sources.extend(parameter.sources().iter().cloned());
                if let Some(recipe) = requirements.derived_recipes().get(parameter.name()) {
                    ignored_sources.extend(recipe.source_keys().into_iter().map(str::to_owned));
                }
            }
        }
        crate::checkpoint_quantization::realize_prepared_quantization(&prepared.source, || {
            self.unit_quantizer()
        })?;
        let ordinary = architecture.bind_auxiliary_units(
            self,
            OrdinaryParameterInputs {
                source: prepared.source,
                pinned: prepared.static_bindings,
                residency: selected.residency(),
            },
            &prepared.invocations,
            &prepared.unit_bindings,
        )?;
        let resources = crate::prepare_parameter_resources(
            ordinary.source.as_ref(),
            &prepared.invocations,
            ordinary.residency,
            ordinary.pinned,
            prepared.unit_bindings,
            supplementary.take_units(),
            |key| ignored_sources.contains(key),
            |bindings| self.unit_host_capacity(bindings),
        )
        .map_err(BackendFailure::from_error)?;
        let eligibility = if selected.topology().is_replicated() {
            ParameterConversionRetentionEligibility::Eligible
        } else {
            ParameterConversionRetentionEligibility::Unsupported {
                reason:
                    "partitioned execution has no cross-rank conversion retention budget authority"
                        .into(),
            }
        };
        let (storage, _) = materialize_parameter_units(
            self,
            ordinary.source,
            architecture.static_modules_mut(),
            resources,
            Some(population),
            Some((selected.parameter_conversion_retention(), eligibility)),
            Some(supplementary),
        )?;
        Ok(storage)
    }
}

/// Constructs one unit per physical storage owner, in materialization order.
pub fn build_resident_units<B, S, A>(
    architecture: &A,
    invocations: &ExecutionUnitAddressMap,
    context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
) -> Result<Vec<A::Unit>, BackendFailure>
where
    B: NeuralBackend,
    S: crate::RuntimeState<B>,
    A: crate::LayeredArchitecture<B, S>,
{
    (0..invocations.storage_layout().len())
        .map(|ordinal| {
            let storage = invocations
                .storage_location(ordinal)
                .expect("admitted physical storage ordinal");
            architecture
                .build_storage_unit(storage, context)
                .map_err(BackendFailure::from_error)
        })
        .collect()
}

pub(crate) fn bind_component_resident_units<B, M, U>(
    mechanisms: &M,
    storage: ParameterUnitStorage<B, M>,
    units: Vec<U>,
) -> Result<M::UnitPolicy<U>, BackendFailure>
where
    B: NeuralBackend,
    M: ParameterUnitMechanisms<B>,
    U: Parameterized<B::Tensor> + 'static,
{
    use crate::bounded_execution::units::BindResidentPolicy as _;
    let mut policy = M::UnitPolicy::<U>::bind_resident(storage, units, mechanisms.unit_executor())?;
    policy.set_immutable_certificate(mechanisms.resident_parameter_certificate()?);
    Ok(policy)
}
