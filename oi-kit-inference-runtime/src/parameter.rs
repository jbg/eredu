//! Backend-neutral checkpoint materialization and parameter binding.

use oi_kit_inference_core::checkpoint_mechanisms::CheckpointParameterBackend;
use oi_kit_inference_core::checkpoint_mechanisms::ParameterBindingTarget;
use std::{
    collections::{BTreeMap, BTreeSet},
    marker::PhantomData,
    sync::Arc,
};

use oi_kit_inference_checkpoint::{
    recipe::{
        AtomicRecipeSet, DerivedWeightRecipe, RecipeAlias, RecipeCatalog, RecipeDtype, RecipeError,
    },
    store::{
        CheckpointSource, PreparedCheckpointSource, ReadPolicy, RestrictedCheckpointSource,
        SharedCheckpointSource, StoreError, TensorReadRequest, TensorSelection,
    },
};
use oi_kit_inference_nn::{
    ParameterId, ParameterMetadata, ParameterVisitor, ParameterVisitorMut, Parameterized,
};

use crate::{ReplicatedTextMaterializationTask, WeightLoweringKind};
use oi_kit_inference_core::residency::parameter_binding::{
    preflight_bindings, BindingPreflightError, ResidencyDeclarationError, WeightBinding,
    WeightBindingPlan,
};

/// Portable bound on a group of final parameter allocations during loading.
/// A single parameter larger than the byte target is admitted alone; splitting
/// a parameter's physical reads is a separate checkpoint mechanism.
#[derive(Debug, Default)]
pub struct ParameterBatchBudget {
    bytes: u64,
    parameters: usize,
}

impl ParameterBatchBudget {
    /// Adds a parameter if the group remains within 1 GiB and 64 parameters,
    /// or if this is the group's first (possibly oversized) parameter.
    pub fn try_push(&mut self, bytes: u64) -> bool {
        const MAX_BYTES: u64 = 1 << 30;
        const MAX_PARAMETERS: usize = 64;
        if self.parameters != 0
            && (self.parameters == MAX_PARAMETERS
                || self
                    .bytes
                    .checked_add(bytes)
                    .is_none_or(|total| total > MAX_BYTES))
        {
            return false;
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.parameters += 1;
        true
    }
}

/// One logical parameter target and the exact recipe that produces it.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PlannedBinding {
    /// Stable parameter identity populated by this binding.
    pub target_name: String,
    /// Exact logical shape required by the destination.
    pub expected_shape: Vec<usize>,
    /// Logical dtype required by the destination.
    pub expected_dtype: RecipeDtype,
    /// Declarative transformation from checkpoint sources to the target.
    pub recipe: DerivedWeightRecipe,
}

impl PlannedBinding {
    /// Creates a direct full-source declaration.
    pub fn direct(
        target_name: impl Into<String>,
        source_key: impl Into<String>,
        expected_shape: impl Into<Vec<usize>>,
        expected_dtype: RecipeDtype,
    ) -> Self {
        Self {
            target_name: target_name.into(),
            expected_shape: expected_shape.into(),
            expected_dtype,
            recipe: DerivedWeightRecipe::source(source_key, TensorSelection::Full),
        }
    }
}

/// Canonical deterministic declaration for one atomic parameter-binding unit.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct BindingPlan {
    bindings: Vec<PlannedBinding>,
    shared_source_keys: std::collections::BTreeSet<String>,
    permitted_dtype_conversions: BTreeMap<String, Vec<RecipeDtype>>,
}

impl BindingPlan {
    /// Builds a plan in which every physical source claim is exclusive.
    pub fn new(bindings: Vec<PlannedBinding>) -> Result<Self, BindingPlanError> {
        Self::with_explicit_exceptions(bindings, std::collections::BTreeSet::new(), BTreeMap::new())
    }

    /// Builds a plan with an explicit allowlist for intentionally shared sources.
    pub fn allowing_shared_sources(
        bindings: Vec<PlannedBinding>,
        shared_source_keys: std::collections::BTreeSet<String>,
    ) -> Result<Self, BindingPlanError> {
        Self::with_explicit_exceptions(bindings, shared_source_keys, BTreeMap::new())
    }

    /// Builds a plan with explicit shared-source and native source-dtype declarations.
    ///
    /// Admitted source dtypes retain their recipe metadata and byte accounting.
    /// This declaration does not insert a dtype conversion.
    pub fn with_explicit_exceptions(
        mut bindings: Vec<PlannedBinding>,
        shared_source_keys: std::collections::BTreeSet<String>,
        permitted_dtype_conversions: BTreeMap<String, Vec<RecipeDtype>>,
    ) -> Result<Self, BindingPlanError> {
        bindings.sort_by(|left, right| left.target_name.cmp(&right.target_name));
        let mut previous_target = None;
        let mut claims = BTreeMap::<&str, &str>::new();
        for binding in &bindings {
            if binding.target_name.trim().is_empty() {
                return Err(BindingPlanError::EmptyTarget);
            }
            if binding.expected_shape.contains(&0) {
                return Err(BindingPlanError::InvalidTargetShape {
                    target: binding.target_name.clone(),
                    shape: binding.expected_shape.clone(),
                });
            }
            binding
                .expected_shape
                .iter()
                .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
                .ok_or_else(|| BindingPlanError::TargetShapeOverflow {
                    target: binding.target_name.clone(),
                })?;
            if previous_target.replace(binding.target_name.as_str())
                == Some(binding.target_name.as_str())
            {
                return Err(BindingPlanError::DuplicateTarget {
                    target: binding.target_name.clone(),
                });
            }
            let source_keys = binding.recipe.source_keys();
            if source_keys.is_empty() {
                return Err(BindingPlanError::EmptyRecipeSources {
                    target: binding.target_name.clone(),
                });
            }
            for source in source_keys {
                if source.trim().is_empty() {
                    return Err(BindingPlanError::InvalidSourceKey {
                        target: binding.target_name.clone(),
                    });
                }
                if shared_source_keys.contains(source) {
                    continue;
                }
                if let Some(first) = claims.insert(source, binding.target_name.as_str()) {
                    return Err(BindingPlanError::DuplicateSourceClaim {
                        source_key: source.into(),
                        first: first.to_owned(),
                        second: binding.target_name.clone(),
                    });
                }
            }
        }
        Ok(Self {
            bindings,
            shared_source_keys,
            permitted_dtype_conversions,
        })
    }

    /// Returns declarations in deterministic target order.
    pub fn bindings(&self) -> &[PlannedBinding] {
        &self.bindings
    }

    /// Returns distinct physical source keys in lexical order.
    pub fn source_keys(&self) -> Vec<&str> {
        let mut keys = std::collections::BTreeSet::new();
        for binding in &self.bindings {
            keys.extend(binding.recipe.source_keys());
        }
        keys.into_iter().collect()
    }

    /// Returns sources explicitly declared as shared by multiple targets.
    pub fn shared_source_keys(&self) -> &std::collections::BTreeSet<String> {
        &self.shared_source_keys
    }

    /// Infers every recipe and lowers this declaration to residency bindings.
    ///
    /// An authoritative materialized overlay wins over its semantic recipe.
    pub fn build_bindings(
        &self,
        source: &dyn CheckpointSource,
    ) -> Result<Vec<WeightBinding>, BindingPlanError> {
        let mut output = Vec::with_capacity(self.bindings.len());
        for planned in &self.bindings {
            let recipe = if source.is_authoritative_materialized_key(&planned.target_name) {
                DerivedWeightRecipe::source(&planned.target_name, TensorSelection::Full)
            } else {
                planned.recipe.clone()
            };
            let metadata = recipe.infer(source)?;
            if metadata.shape() != planned.expected_shape {
                return Err(BindingPlanError::ShapeMismatch {
                    target: planned.target_name.clone(),
                    expected: planned.expected_shape.clone(),
                    actual: metadata.shape().to_vec(),
                });
            }
            let explicitly_permitted = self
                .permitted_dtype_conversions
                .get(&planned.target_name)
                .is_some_and(|dtypes| dtypes.contains(metadata.dtype()));
            if planned.expected_dtype != *metadata.dtype() && !explicitly_permitted {
                return Err(BindingPlanError::DtypeMismatch {
                    target: planned.target_name.clone(),
                    expected: planned.expected_dtype.clone(),
                    actual: metadata.dtype().clone(),
                });
            }
            let binding = match recipe {
                DerivedWeightRecipe::Source { key, selection } => {
                    WeightBinding::new(&planned.target_name, key, selection, metadata.byte_len())?
                }
                recipe => {
                    WeightBinding::from_recipe(&planned.target_name, recipe, metadata.byte_len())?
                }
            };
            output.push(binding.with_logical_target(&planned.target_name)?);
        }
        Ok(output)
    }
}

/// Invalid canonical binding declarations or inferred outputs.
#[derive(Debug, thiserror::Error)]
pub enum BindingPlanError {
    /// A declaration has no stable destination identity.
    #[error("binding target must not be empty")]
    EmptyTarget,
    /// A destination contains a zero-sized dimension.
    #[error("binding target {target:?} has invalid shape {shape:?}")]
    InvalidTargetShape {
        /// Invalid target identity.
        target: String,
        /// Invalid logical shape.
        shape: Vec<usize>,
    },
    /// Destination element-count computation overflowed.
    #[error("binding target {target:?} shape element count overflows")]
    TargetShapeOverflow {
        /// Target whose element count overflowed.
        target: String,
    },
    /// Two declarations claim the same destination.
    #[error("binding plan contains duplicate target {target:?}")]
    DuplicateTarget {
        /// Repeated target identity.
        target: String,
    },
    /// A recipe contains no physical source.
    #[error("binding target {target:?} has a recipe with no checkpoint sources")]
    EmptyRecipeSources {
        /// Target with no physical source.
        target: String,
    },
    /// A recipe contains an empty physical source identity.
    #[error("binding target {target:?} has an empty checkpoint source key")]
    InvalidSourceKey {
        /// Target containing the invalid source.
        target: String,
    },
    /// Two destinations claimed an undeclared shared physical source.
    #[error("checkpoint source {source_key:?} is claimed by both {first:?} and {second:?}")]
    DuplicateSourceClaim {
        /// Physical source claimed twice.
        source_key: String,
        /// First target claiming the source.
        first: String,
        /// Second target claiming the source.
        second: String,
    },
    /// Inferred and declared shapes differ.
    #[error("binding target {target:?} expects shape {expected:?}, recipe produces {actual:?}")]
    ShapeMismatch {
        /// Stable target identity.
        target: String,
        /// Declared logical shape.
        expected: Vec<usize>,
        /// Inferred recipe shape.
        actual: Vec<usize>,
    },
    /// Inferred and declared dtypes differ.
    #[error("binding target {target:?} expects dtype {expected:?}, recipe produces {actual:?}")]
    DtypeMismatch {
        /// Stable target identity.
        target: String,
        /// Declared logical dtype.
        expected: RecipeDtype,
        /// Inferred recipe dtype.
        actual: RecipeDtype,
    },
    /// Recipe inference failed.
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    /// Lowered residency declaration is invalid.
    #[error(transparent)]
    Declaration(#[from] ResidencyDeclarationError),
}

/// A canonical binding plan with ordered identities, logical targets and storage preferences.
#[derive(Debug, Clone)]
pub struct ModuleBindingPlan {
    plan: BindingPlan,
    destinations: Vec<(
        ParameterId,
        String,
        oi_kit_inference_nn::ParameterStorageLayout,
    )>,
}

impl ModuleBindingPlan {
    /// Returns the canonical declarative plan.
    pub const fn plan(&self) -> &BindingPlan {
        &self.plan
    }

    /// Resolves this declaration against one exact checkpoint source.
    pub fn build_bindings(
        &self,
        source: &dyn CheckpointSource,
    ) -> Result<Vec<WeightBinding>, ModuleBindingPlanError> {
        let bindings = self.plan.build_bindings(source)?;
        assert_eq!(
            bindings.len(),
            self.destinations.len(),
            "module binding declaration retains every target"
        );
        bindings
            .into_iter()
            .zip(&self.destinations)
            .map(|(binding, (parameter, target, layout))| {
                assert_eq!(
                    binding.name(),
                    parameter.as_str(),
                    "canonical module binding order"
                );
                binding
                    .with_storage_layout(*layout)
                    .with_logical_target(target)
                    .map_err(ModuleBindingPlanError::from)
            })
            .collect()
    }
}

pub(crate) fn collect_module_parameters<P: 'static, M: Parameterized<P>>(
    module: &M,
) -> Result<
    BTreeMap<ParameterId, (&P, oi_kit_inference_nn::ParameterStorageLayout)>,
    ModuleBindingPlanError,
> {
    struct Collector<'a, P> {
        parameters: BTreeMap<ParameterId, (&'a P, oi_kit_inference_nn::ParameterStorageLayout)>,
        duplicate: Option<ParameterId>,
    }
    impl<'a, P: 'a> ParameterVisitor<'a, P> for Collector<'a, P> {
        fn visit(&mut self, metadata: ParameterMetadata, parameter: &'a P) {
            let name = metadata.id;
            if self
                .parameters
                .insert(name.clone(), (parameter, metadata.storage_layout))
                .is_some()
            {
                self.duplicate = Some(name);
            }
        }
    }
    let mut collector = Collector {
        parameters: BTreeMap::new(),
        duplicate: None,
    };
    module.visit_parameters(&mut collector);
    if let Some(parameter) = collector.duplicate {
        return Err(ModuleBindingPlanError::DuplicateParameter {
            parameter: parameter.to_string(),
        });
    }
    Ok(collector.parameters)
}

/// Builds bindings for one module out of a shared recipe catalog.
///
/// Recipes for other modules remain available for their own construction.
pub fn bind_module_recipe_subset<P: 'static, M: Parameterized<P>>(
    module: &M,
    source: &dyn CheckpointSource,
    recipes: &mut BTreeMap<String, DerivedWeightRecipe>,
    shared_source_keys: BTreeSet<String>,
    excluded: impl Fn(&str) -> bool,
    describe: impl Fn(&P) -> Option<ParameterBindingTarget>,
) -> Result<Vec<WeightBinding>, ModuleBindingPlanError> {
    let parameters = collect_module_parameters(module)?;
    let selected = parameters
        .keys()
        .filter_map(|name| {
            recipes
                .remove(name.as_str())
                .map(|recipe| (name.to_string(), recipe))
        })
        .collect();
    build_module_binding_plan(
        module,
        "",
        source,
        selected,
        shared_source_keys,
        excluded,
        describe,
    )?
    .build_bindings(source)
}

/// Builds the singular declarative plan by traversing any neutral parameterized module.
///
/// `describe` is the backend's only type-binding hook: it exposes native slot
/// geometry but cannot select sources, inspect payloads, or publish values.
pub fn build_module_binding_plan<P, M, F, D>(
    module: &M,
    prefix: &str,
    source: &dyn CheckpointSource,
    mut recipes: BTreeMap<String, DerivedWeightRecipe>,
    shared_source_keys: std::collections::BTreeSet<String>,
    excluded: F,
    describe: D,
) -> Result<ModuleBindingPlan, ModuleBindingPlanError>
where
    P: 'static,
    M: Parameterized<P>,
    F: Fn(&str) -> bool,
    D: Fn(&P) -> Option<ParameterBindingTarget>,
{
    let parameters = collect_module_parameters::<P, M>(module)?;

    recipes.retain(|name, _| !excluded(name));
    let source_keys = source
        .source_keys()
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let mut declarations = Vec::new();
    let mut destinations = Vec::new();
    let mut permitted_dtype_conversions = BTreeMap::new();

    for (parameter_id, (parameter, storage_layout)) in parameters
        .into_iter()
        .filter(|(name, _)| !excluded(name.as_str()))
    {
        let local_name = parameter_id.to_string();
        let destination = qualify_parameter(prefix, &local_name);
        destinations.push((parameter_id, destination.clone(), storage_layout));
        let description = describe(parameter).ok_or_else(|| {
            ModuleBindingPlanError::InvalidParameterRepresentation {
                parameter: destination.clone(),
            }
        })?;

        let recipe = if source.is_authoritative_materialized_key(&destination) {
            recipes.remove(&local_name);
            DerivedWeightRecipe::source(destination.clone(), TensorSelection::Full)
        } else if let Some(recipe) = recipes.remove(&local_name) {
            recipe
        } else if source_keys.contains(&destination) {
            DerivedWeightRecipe::source(destination.clone(), TensorSelection::Full)
        } else {
            return Err(ModuleBindingPlanError::MissingParameter { destination });
        };
        if !description.permitted_source_dtypes.is_empty() {
            permitted_dtype_conversions
                .insert(local_name.clone(), description.permitted_source_dtypes);
        }
        declarations.push(PlannedBinding {
            target_name: local_name,
            expected_shape: description.shape,
            expected_dtype: description.dtype,
            recipe,
        });
    }

    if !recipes.is_empty() {
        return Err(ModuleBindingPlanError::UnknownRecipeParameters {
            parameters: recipes.into_keys().collect(),
        });
    }
    Ok(ModuleBindingPlan {
        plan: BindingPlan::with_explicit_exceptions(
            declarations,
            shared_source_keys,
            permitted_dtype_conversions,
        )?,
        destinations,
    })
}

/// Builds canonical bindings for an exact architecture-selected task partition.
///
/// Module traversal supplies destination geometry and storage preferences. Task
/// identities (including admitted aliases), physical provenance, recipes, companions,
/// and coverage are validated before backend payload or native work. `lower_mxfp4`
/// is the sole backend hook and may only replace an admitted derived F4 recipe for
/// an MXFP4 executable. When `local_layout` is present, its exact placements are
/// applied before destination-shape validation. Selected transform outputs are
/// already rank-local and are never placed a second time.
pub fn build_exact_replicated_text_bindings<P, M, D, L, E>(
    module: &M,
    source: &dyn CheckpointSource,
    tasks: &[&ReplicatedTextMaterializationTask],
    addressable_parameters: &std::collections::BTreeSet<String>,
    local_layout: Option<&crate::LocalModelLayout>,
    describe: D,
    mut lower_mxfp4: L,
) -> Result<Vec<WeightBinding>, ModuleBindingPlanError>
where
    P: 'static,
    M: Parameterized<P>,
    D: Fn(&P) -> Option<ParameterBindingTarget>,
    L: FnMut(
        &ReplicatedTextMaterializationTask,
        DerivedWeightRecipe,
        &dyn CheckpointSource,
    ) -> Result<DerivedWeightRecipe, E>,
    E: std::fmt::Display,
{
    let parameters = collect_module_parameters::<P, M>(module)?
        .into_iter()
        .map(|(name, (parameter, storage_layout))| {
            let description = describe(parameter).ok_or_else(|| {
                ModuleBindingPlanError::InvalidParameterRepresentation {
                    parameter: name.to_string(),
                }
            })?;
            Ok((name, (description, storage_layout)))
        })
        .collect::<Result<BTreeMap<_, _>, ModuleBindingPlanError>>()?;

    bindings_from_parameter_targets(
        parameters,
        source,
        tasks,
        addressable_parameters,
        local_layout,
        &mut |task, recipe, source| {
            lower_mxfp4(task, recipe, source).map_err(|error| ModuleBindingPlanError::ExactTask {
                details: format!(
                    "MXFP4 recipe lowering for {:?} failed: {error}",
                    task.name()
                ),
            })
        },
    )
}

type ParameterTargets = BTreeMap<
    ParameterId,
    (
        ParameterBindingTarget,
        oi_kit_inference_nn::ParameterStorageLayout,
    ),
>;
type LowerMxFp4Recipe<'a> = dyn FnMut(
        &ReplicatedTextMaterializationTask,
        DerivedWeightRecipe,
        &dyn CheckpointSource,
    ) -> Result<DerivedWeightRecipe, ModuleBindingPlanError>
    + 'a;

fn bindings_from_parameter_targets(
    parameters: ParameterTargets,
    source: &dyn CheckpointSource,
    tasks: &[&ReplicatedTextMaterializationTask],
    addressable_parameters: &std::collections::BTreeSet<String>,
    local_layout: Option<&crate::LocalModelLayout>,
    lower_mxfp4: &mut LowerMxFp4Recipe<'_>,
) -> Result<Vec<WeightBinding>, ModuleBindingPlanError> {
    // Each admitted destination records whether its recipe is already rank-local.
    let mut covered = BTreeMap::new();
    let mut declarations = Vec::new();
    let mut conversions = BTreeMap::new();
    let shared_source_keys = tasks
        .iter()
        .flat_map(|task| task.shared_source_keys().iter().cloned())
        .collect();

    for task in tasks {
        let candidates = std::iter::once(task.name())
            .chain(task.aliases().iter().map(String::as_str))
            .filter(|candidate| parameters.contains_key(*candidate))
            .collect::<std::collections::BTreeSet<_>>();
        if candidates.len() != 1 {
            return Err(ModuleBindingPlanError::ExactTask {
                details: format!(
                    "task {:?} resolves to {} module destinations through its canonical identity and aliases: {candidates:?}",
                    task.name(),
                    candidates.len()
                ),
            });
        }
        let target = (*candidates.first().expect("one candidate was validated")).to_owned();
        let is_local_transform = task.lowering().transforms_payload();
        if covered.insert(target.clone(), is_local_transform).is_some() {
            return Err(ModuleBindingPlanError::ExactTask {
                details: format!("module destination {target:?} is claimed more than once"),
            });
        }
        validate_exact_task_provenance(task, source)?;
        let recipe = exact_task_recipe(task, source, lower_mxfp4)?;
        push_exact_declaration(
            &parameters,
            &mut declarations,
            &mut conversions,
            target,
            recipe,
            task.permitted_native_source_dtypes(),
        )?;

        for companion in task.output_companions() {
            let target = companion.name().to_owned();
            if !parameters.contains_key(target.as_str()) {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!(
                        "task {:?} companion {:?} has no module destination",
                        task.name(),
                        companion.name()
                    ),
                });
            }
            if covered.insert(target.clone(), is_local_transform).is_some() {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!("companion destination {target:?} is claimed more than once"),
                });
            }
            let recipe = if let Some(exact) = companion.materialization_task() {
                validate_exact_task_provenance(exact, source)?;
                exact_task_recipe(exact, source, lower_mxfp4)?
            } else if let (Some(recipe), Some(expected)) =
                (companion.derived_recipe(), companion.derived_output())
            {
                let actual = recipe.infer(source)?;
                if &actual != expected {
                    return Err(ModuleBindingPlanError::ExactTask {
                        details: format!(
                            "companion {:?} differs from its admitted derived output",
                            companion.name()
                        ),
                    });
                }
                recipe.clone()
            } else if let Some(physical) = companion.catalog_source() {
                validate_physical_source(physical, source)?;
                DerivedWeightRecipe::source(physical.catalog_key(), TensorSelection::Full)
            } else if task.lowering().transforms_payload()
                || matches!(
                    task.source_encoding(),
                    oi_kit_inference_checkpoint::SourceTensorEncoding::Gguf { .. }
                )
            {
                if !source.is_authoritative_materialized_key(companion.name()) {
                    return Err(ModuleBindingPlanError::ExactTask {
                        details: format!(
                            "generated companion {:?} has no authoritative materialized output",
                            companion.name()
                        ),
                    });
                }
                DerivedWeightRecipe::source(companion.name(), TensorSelection::Full)
            } else {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!(
                        "companion {:?} has neither an exact task nor causal source",
                        companion.name()
                    ),
                });
            };
            push_exact_declaration(
                &parameters,
                &mut declarations,
                &mut conversions,
                target,
                recipe,
                companion.materialization_task().map_or(
                    &[][..],
                    ReplicatedTextMaterializationTask::permitted_native_source_dtypes,
                ),
            )?;
        }
    }

    let missing = parameters
        .keys()
        .filter(|name| {
            !covered.contains_key(name.as_str()) && !addressable_parameters.contains(name.as_str())
        })
        .map(|name| name.to_string())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(ModuleBindingPlanError::ExactTask {
            details: format!("module parameters have no exact materialization task: {missing:?}"),
        });
    }

    // The module already has rank-local slots. Place the admitted source recipe
    // before validating its output against those slots, never after validation.
    // Transform tasks have already produced their selected rank-local overlays.
    if let Some(layout) = local_layout {
        let bindings = declarations
            .iter()
            .filter(|declaration| !covered[&declaration.target_name])
            .map(|declaration| {
                Ok(WeightBinding::from_recipe(
                    &declaration.target_name,
                    declaration.recipe.clone(),
                    declaration.recipe.infer(source)?.byte_len(),
                )?
                .with_logical_target(&declaration.target_name)?)
            })
            .collect::<Result<Vec<_>, ModuleBindingPlanError>>()?;
        let placed = crate::place_weight_bindings(bindings, source, layout).map_err(|error| {
            ModuleBindingPlanError::ExactTask {
                details: error.to_string(),
            }
        })?;
        // Placement preserves input order and produces exactly one output per
        // binding; logical identities remain the declarations' exact targets.
        for (declaration, binding) in declarations
            .iter_mut()
            .filter(|declaration| !covered[&declaration.target_name])
            .zip(placed)
        {
            declaration.recipe = binding.into_source_recipe();
        }
    }

    BindingPlan::with_explicit_exceptions(declarations, shared_source_keys, conversions)?
        .build_bindings(source)
        .map(|bindings| {
            bindings
                .into_iter()
                .map(|binding| {
                    let (_, layout) = parameters
                        .get(binding.name())
                        .expect("validated exact destination retains its storage preference");
                    binding.with_storage_layout(*layout)
                })
                .collect()
        })
        .map_err(Into::into)
}

fn push_exact_declaration(
    parameters: &ParameterTargets,
    declarations: &mut Vec<PlannedBinding>,
    conversions: &mut BTreeMap<String, Vec<RecipeDtype>>,
    target: String,
    recipe: DerivedWeightRecipe,
    explicitly_permitted_source_dtypes: &[RecipeDtype],
) -> Result<(), ModuleBindingPlanError> {
    let (description, _) = parameters
        .get(target.as_str())
        .expect("validated module destination remains present");
    let mut permitted = description.permitted_source_dtypes.clone();
    for dtype in explicitly_permitted_source_dtypes {
        if !permitted.contains(dtype) {
            permitted.push(dtype.clone());
        }
    }
    if !permitted.is_empty() {
        conversions.insert(target.clone(), permitted);
    }
    declarations.push(PlannedBinding {
        target_name: target,
        expected_shape: description.shape.clone(),
        expected_dtype: description.dtype.clone(),
        recipe,
    });
    Ok(())
}

fn validate_exact_task_provenance(
    task: &ReplicatedTextMaterializationTask,
    source: &dyn CheckpointSource,
) -> Result<(), ModuleBindingPlanError> {
    if task.lowering().transforms_payload() {
        return Ok(());
    }
    let declared = task
        .sources()
        .iter()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let physical = task
        .physical_sources()
        .iter()
        .map(|source| source.catalog_key())
        .collect::<std::collections::BTreeSet<_>>();
    if declared != physical || physical.len() != task.physical_sources().len() {
        return Err(ModuleBindingPlanError::ExactTask {
            details: format!(
                "task {:?} has inconsistent exact physical-source coverage",
                task.name()
            ),
        });
    }
    for physical in task.physical_sources() {
        validate_physical_source(physical, source)?;
    }
    Ok(())
}

fn validate_physical_source(
    physical: &crate::ReplicatedTextPhysicalSource,
    source: &dyn CheckpointSource,
) -> Result<(), ModuleBindingPlanError> {
    let provenance = source.source_provenance(physical.catalog_key())?;
    let metadata = source.source_metadata(physical.catalog_key())?;
    if provenance.catalog_key != physical.catalog_key()
        || provenance.physical_tensor != physical.tensor()
        || provenance.output != physical.output()
        || provenance.backing_shard.as_deref() != Some(physical.shard())
        || provenance.source_encoding != *physical.source_encoding()
        || metadata.encoded_byte_len != physical.encoded_byte_len()
    {
        return Err(ModuleBindingPlanError::ExactTask {
            details: format!(
                "physical source {:?} differs from admitted provenance",
                physical.catalog_key()
            ),
        });
    }
    Ok(())
}

fn exact_task_recipe(
    task: &ReplicatedTextMaterializationTask,
    source: &dyn CheckpointSource,
    lower_mxfp4: &mut LowerMxFp4Recipe<'_>,
) -> Result<DerivedWeightRecipe, ModuleBindingPlanError> {
    match task.lowering() {
        WeightLoweringKind::Transform | WeightLoweringKind::DerivedTransform => {
            if !source.is_authoritative_materialized_key(task.name()) {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!(
                        "transformed task {:?} has no authoritative materialized output",
                        task.name()
                    ),
                });
            }
            Ok(DerivedWeightRecipe::source(
                task.name(),
                TensorSelection::Full,
            ))
        }
        WeightLoweringKind::Direct => {
            let [key] = task.sources() else {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!("direct task {:?} must name exactly one source", task.name()),
                });
            };
            Ok(DerivedWeightRecipe::source(key, TensorSelection::Full))
        }
        WeightLoweringKind::Derived => {
            let recipe =
                task.source_recipe()
                    .map_err(|error| ModuleBindingPlanError::ExactTask {
                        details: error.to_string(),
                    })?;
            let admitted = recipe.infer(source)?;
            if task
                .derived_output()
                .is_some_and(|expected| expected != &admitted)
            {
                return Err(ModuleBindingPlanError::ExactTask {
                    details: format!(
                        "derived task {:?} differs from its admitted output",
                        task.name()
                    ),
                });
            }
            if task.executable() == oi_kit_inference_checkpoint::LinearFormat::MxFp4
                && admitted.dtype() == &RecipeDtype::F4
            {
                lower_mxfp4(task, recipe, source)
            } else {
                Ok(recipe)
            }
        }
    }
}

fn qualify_parameter(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Failure while converting a neutral module traversal into a binding plan.
#[derive(Debug, thiserror::Error)]
pub enum ModuleBindingPlanError {
    /// Immutable traversal repeated a stable parameter identity.
    #[error("module traversal repeats parameter {parameter:?}")]
    DuplicateParameter {
        /// Repeated identity.
        parameter: String,
    },
    /// A native parameter could not expose portable geometry.
    #[error("parameter {parameter:?} has an invalid native representation")]
    InvalidParameterRepresentation {
        /// Invalid destination.
        parameter: String,
    },
    /// No recipe, overlay, or direct checkpoint source exists.
    #[error("checkpoint is missing parameter {destination:?}")]
    MissingParameter {
        /// Fully qualified logical destination.
        destination: String,
    },
    /// Recipe declarations remained after complete module traversal.
    #[error("recipes target unknown or excluded parameters: {parameters:?}")]
    UnknownRecipeParameters {
        /// Unknown local identities.
        parameters: Vec<String>,
    },
    /// An exact architecture-selected task disagreed with its module or source.
    #[error("exact materialization task is invalid: {details}")]
    ExactTask {
        /// Exact causal mismatch.
        details: String,
    },
    /// Checkpoint metadata access failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Recipe metadata inference failed while validating an exact task.
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    /// The canonical declaration was invalid.
    #[error(transparent)]
    Plan(#[from] BindingPlanError),
    /// A lowered residency binding was invalid.
    #[error(transparent)]
    Declaration(#[from] ResidencyDeclarationError),
}

/// Family-admitted recipes and logical aliases for one independently owned resource.
/// Aliases resolve only within this resource; separate resources retain separate
/// materializations even when they read the same checkpoint input.
pub struct ParameterResourceRecipes {
    /// Canonical physical outputs, keyed by parameter identity.
    pub outputs: BTreeMap<String, DerivedWeightRecipe>,
    /// Logical consumers sharing an output within this resource.
    pub aliases: Vec<RecipeAlias>,
}

/// Projects a canonical parameter recipe through declared physical selections.
///
/// No selection retains the validated complete recipe. One selection preserves
/// its representation; multiple ordered ranges on one axis concatenate their
/// bounded projections on that axis. Families supply ranges after accounting for
/// their packed geometry. This function inspects metadata without reading payloads.
pub fn select_parameter_recipe<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    target: &str,
    source: &DerivedWeightRecipe,
    selections: Option<&[TensorSelection]>,
) -> Result<DerivedWeightRecipe, RecipeBindingError> {
    let invalid_recipe = |source| RecipeBindingError::ParameterRecipe {
        target: target.to_owned(),
        source,
    };
    let recipe = match selections {
        None => source.clone(),
        Some([selection]) => source
            .select_bounded(catalog, selection.clone())
            .map_err(invalid_recipe)?,
        Some(selections) => {
            let Some(TensorSelection::Range { axis, .. }) = selections.first() else {
                return Err(RecipeBindingError::InvalidParameterSelection {
                    target: target.to_owned(),
                });
            };
            if !selections.iter().all(|selection| {
                matches!(selection, TensorSelection::Range { axis: selected, .. } if selected == axis)
            }) {
                return Err(RecipeBindingError::InvalidParameterSelection {
                    target: target.to_owned(),
                });
            }
            let inputs = selections
                .iter()
                .map(|selection| {
                    source
                        .select_bounded(catalog, selection.clone())
                        .map_err(invalid_recipe)
                })
                .collect::<Result<_, _>>()?;
            DerivedWeightRecipe::Concatenate {
                axis: *axis,
                inputs,
            }
        }
    };
    recipe.infer(catalog).map_err(invalid_recipe)?;
    Ok(recipe)
}

/// Selects ordered bank-global member identities from canonical parameter recipes.
///
/// Selection validates the nonempty, unique member list against the declared
/// global count before inspecting recipes. The family supplies the canonical
/// member axis; checkpoint selection pushdown preserves layout transforms and
/// the requested order without acquiring payloads or inferring family geometry.
/// Repeated canonical parameter destinations are rejected rather than overwritten.
pub fn select_parameter_bank_recipes<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    global_members: usize,
    member_axis: usize,
    members: &[usize],
    outputs: impl IntoIterator<Item = (String, DerivedWeightRecipe)>,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, RecipeBindingError> {
    if members.is_empty() {
        return Err(RecipeBindingError::EmptyBankSelection);
    }
    let mut unique = BTreeSet::new();
    for &member in members {
        if member >= global_members {
            return Err(RecipeBindingError::BankMemberOutOfBounds {
                member,
                global_members,
            });
        }
        if !unique.insert(member) {
            return Err(RecipeBindingError::DuplicateBankMember { member });
        }
    }
    let selection = TensorSelection::Indices {
        axis: member_axis,
        indices: members.to_vec(),
    };
    let mut selected = BTreeMap::new();
    for (target, recipe) in outputs {
        if selected.contains_key(&target) {
            return Err(ResidencyDeclarationError::DuplicateLogicalBinding { name: target }.into());
        }
        let recipe = select_parameter_recipe(
            catalog,
            &target,
            &recipe,
            Some(std::slice::from_ref(&selection)),
        )?;
        selected.insert(target, recipe);
    }
    Ok(selected)
}

/// Source-free canonical bank recipes and bounded leading-axis member projections.
///
/// Member identities are bank-global ordinals. Every declared parameter retains
/// the singleton member axis and original recipe transforms. This catalog owns no
/// payload, native operator, mutable state, or residency selection.
#[derive(Debug)]
pub struct ParameterBankRecipes {
    recipes: BTreeMap<String, DerivedWeightRecipe>,
    members: Vec<BTreeMap<String, DerivedWeightRecipe>>,
}

impl ParameterBankRecipes {
    /// Validates every declared bank member count and prepares bounded recipes
    /// against metadata only. Physical source admission remains with the caller.
    pub fn new<C: RecipeCatalog + ?Sized>(
        catalog: &C,
        recipes: BTreeMap<String, DerivedWeightRecipe>,
        member_count: usize,
    ) -> Result<Self, RecipeBindingError> {
        let mut members = vec![BTreeMap::new(); member_count];
        for (target, recipe) in &recipes {
            let selected = recipe.select_bounded_members(catalog).map_err(|source| {
                RecipeBindingError::ParameterRecipe {
                    target: target.clone(),
                    source,
                }
            })?;
            if selected.len() != member_count {
                return Err(RecipeBindingError::BankMemberCount {
                    target: target.clone(),
                    expected: member_count,
                    actual: selected.len(),
                });
            }
            for (member, recipe) in members.iter_mut().zip(selected) {
                member.insert(target.clone(), recipe);
            }
        }
        Ok(Self { recipes, members })
    }

    /// Transforms complete bank recipes before deriving bounded members again.
    /// Canonical targets and the declared bank-global member count remain fixed;
    /// families supply their rank geometry and format-specific selections.
    pub fn map_recipes<C: RecipeCatalog + ?Sized, E>(
        &self,
        catalog: &C,
        mut transform: impl FnMut(&str, &DerivedWeightRecipe) -> Result<DerivedWeightRecipe, E>,
    ) -> Result<Self, E>
    where
        E: From<RecipeBindingError>,
    {
        let recipes = self
            .recipes
            .iter()
            .map(|(target, recipe)| {
                transform(target, recipe).map(|recipe| (target.clone(), recipe))
            })
            .collect::<Result<_, E>>()?;
        Self::new(catalog, recipes, self.member_count()).map_err(E::from)
    }

    /// Complete bank geometry and parameter identities before member selection.
    pub fn recipes(&self) -> &BTreeMap<String, DerivedWeightRecipe> {
        &self.recipes
    }

    /// Number of globally indexed members, independent of local resource order.
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Exact parameter recipes for one bank-global member, retaining its axis.
    pub fn member(&self, member: usize) -> Option<&BTreeMap<String, DerivedWeightRecipe>> {
        self.members.get(member)
    }
}

/// Exact recipes and immutable physical source authority for one parameter owner.
/// Empty owners are valid. This retains no native tensor or execution state and
/// does not merge separately leased ordinary units, experts or pinned resources.
#[derive(Clone)]
pub struct PreparedParameterRecipes {
    source: SharedCheckpointSource,
    recipes: Arc<BTreeMap<String, DerivedWeightRecipe>>,
}

impl PreparedParameterRecipes {
    /// Retains only the recipes' physical inputs and validates their outputs
    /// against the exact metadata snapshot, without acquiring payloads.
    pub fn new(
        scope: impl Into<String>,
        source: SharedCheckpointSource,
        recipes: BTreeMap<String, DerivedWeightRecipe>,
    ) -> Result<Self, RecipeBindingError> {
        let keys = recipes
            .values()
            .flat_map(|recipe| recipe.source_keys().into_iter().map(str::to_owned))
            .collect();
        let source: SharedCheckpointSource =
            Arc::new(PreparedCheckpointSource::retain(source, scope, keys)?);
        for recipe in recipes.values() {
            recipe.infer(source.as_ref())?;
        }
        Ok(Self {
            source,
            recipes: Arc::new(recipes),
        })
    }

    /// Transforms recipes without changing canonical parameter identities or
    /// borrowing physical inputs outside this retained owner's authority.
    /// Family hooks borrow retained recipes and metadata to supply equations such
    /// as rank-local range selection; they cannot acquire payloads through this view.
    /// The result validates transformed outputs and narrows source authority to
    /// their actual inputs without reading payloads or allocating native values.
    pub fn map_recipes<E>(
        self,
        scope: impl Into<String>,
        mut transform: impl FnMut(
            &str,
            &DerivedWeightRecipe,
            &dyn RecipeCatalog,
        ) -> Result<DerivedWeightRecipe, E>,
    ) -> Result<Self, E>
    where
        E: From<RecipeBindingError>,
    {
        struct MetadataView<'a>(&'a dyn CheckpointSource);
        impl RecipeCatalog for MetadataView<'_> {
            fn tensor_metadata(
                &self,
                key: &str,
            ) -> Result<oi_kit_inference_checkpoint::store::TensorMetadata, StoreError>
            {
                self.0.source_metadata(key)
            }
            fn recipe_cache(
                &self,
            ) -> Option<&oi_kit_inference_checkpoint::recipe::RecipeInferenceCache> {
                self.0.recipe_cache()
            }
        }
        let catalog = MetadataView(self.source.as_ref());
        let recipes = self
            .recipes
            .iter()
            .map(|(name, recipe)| {
                transform(name, recipe, &catalog).map(|recipe| (name.clone(), recipe))
            })
            .collect::<Result<_, E>>()?;
        Self::new(scope, self.source, recipes).map_err(E::from)
    }

    /// Projects retained canonical parameter identities without transforming their
    /// recipes. Empty selections are valid; unknown identities fail explicitly.
    /// Deferred reads retain the original exact metadata and provenance guards.
    pub fn project(
        mut self,
        scope: impl Into<String>,
        targets: &BTreeSet<String>,
    ) -> Result<Self, RecipeBindingError> {
        for target in targets {
            if !self.recipes.contains_key(target) {
                return Err(RecipeBindingError::UnknownParameter {
                    target: target.clone(),
                });
            }
        }
        // Admission above makes equal cardinality an identical selection.
        if self.recipes.len() != targets.len() {
            self.recipes = Arc::new(match Arc::try_unwrap(self.recipes) {
                Ok(mut recipes) => {
                    recipes.retain(|target, _| targets.contains(target));
                    recipes
                }
                Err(recipes) => targets
                    .iter()
                    .map(|target| (target.clone(), recipes[target].clone()))
                    .collect(),
            });
        }
        let keys = self
            .recipes
            .values()
            .flat_map(|recipe| recipe.source_keys().into_iter().map(str::to_owned))
            .collect();
        self.source = Arc::new(RestrictedCheckpointSource::including(
            self.source,
            scope,
            keys,
        )?);
        Ok(self)
    }

    /// Exact restricted metadata and provenance authority for deferred binding.
    pub fn source(&self) -> &SharedCheckpointSource {
        &self.source
    }

    /// Canonical parameter identities mapped to family-admitted physical recipes.
    pub fn recipes(&self) -> &BTreeMap<String, DerivedWeightRecipe> {
        &self.recipes
    }
}

/// Prepares independent resources against one exact restricted source authority.
///
/// The keys retain canonical storage ownership; their order does not define logical
/// invocation or state identities. This reads metadata only. No resource is merged
/// with another, and aliases cannot borrow a neighboring resource's materialization.
pub fn prepare_resource_bindings<K: Ord>(
    source: SharedCheckpointSource,
    scope: impl Into<String>,
    resources: BTreeMap<K, ParameterResourceRecipes>,
) -> Result<(SharedCheckpointSource, BTreeMap<K, Vec<WeightBinding>>), RecipeBindingError> {
    let inputs = resources
        .values()
        .flat_map(|resource| resource.outputs.values())
        .flat_map(|recipe| recipe.source_keys().into_iter().map(str::to_owned))
        .collect();
    let source: SharedCheckpointSource =
        Arc::new(PreparedCheckpointSource::retain(source, scope, inputs)?);
    let bindings = resources
        .into_iter()
        .map(|(owner, resource)| {
            let set = AtomicRecipeSet::new_with_aliases(
                source.as_ref(),
                resource.outputs,
                resource.aliases,
            )?;
            Ok((owner, bindings_from_recipe_set(source.as_ref(), set)?))
        })
        .collect::<Result<_, RecipeBindingError>>()?;
    Ok((source, bindings))
}

/// Consumes one atomic recipe publication into owner bindings and lightweight
/// logical aliases without cloning any derived recipe.
pub fn bindings_from_recipe_set<C: RecipeCatalog + ?Sized>(
    catalog: &C,
    set: AtomicRecipeSet,
) -> Result<Vec<WeightBinding>, RecipeBindingError> {
    let (outputs, aliases) = set.into_parts();
    let mut bindings = outputs
        .into_iter()
        .map(|(name, recipe)| {
            let expected = recipe.infer(catalog)?.byte_len();
            Ok(WeightBinding::from_recipe(name, recipe, expected)?)
        })
        .collect::<Result<Vec<_>, RecipeBindingError>>()?;
    // Canonical owners retain recipe-set order; appended aliases do not join this search.
    let owners = bindings.len();
    for (alias, owner) in aliases {
        let index = bindings[..owners]
            .binary_search_by(|binding| binding.name().cmp(owner.as_str()))
            .expect("validated recipe alias names a canonical output");
        let bytes = bindings[index].expected_bytes();
        bindings.push(WeightBinding::alias(alias, owner, bytes)?);
    }
    WeightBindingPlan::new(&bindings)?;
    Ok(bindings)
}

/// Failure preparing exact source authority or lowering atomic recipe bindings.
#[derive(Debug, thiserror::Error)]
pub enum RecipeBindingError {
    /// A segmented projection has no ranges or mixes range axes or kinds.
    #[error("parameter {target:?} selection requires one selection or ordered ranges on one axis")]
    InvalidParameterSelection {
        /// Canonical parameter whose selected pieces cannot be assembled.
        target: String,
    },
    /// An ordered bank projection selected no members.
    #[error("parameter bank selection requires at least one member")]
    EmptyBankSelection,
    /// A selected identity is outside the declared global bank.
    #[error("parameter bank member {member} is outside {global_members} members")]
    BankMemberOutOfBounds {
        /// Requested bank-global member identity.
        member: usize,
        /// Declared global member count.
        global_members: usize,
    },
    /// A bank projection repeats a global identity.
    #[error("parameter bank selection repeats member {member}")]
    DuplicateBankMember {
        /// Repeated bank-global member identity.
        member: usize,
    },
    /// A canonical parameter recipe cannot be inferred or projected.
    #[error("parameter {target:?} recipe failed: {source}")]
    ParameterRecipe {
        /// Canonical parameter identity.
        target: String,
        /// Original typed recipe failure.
        #[source]
        source: RecipeError,
    },
    /// A bank parameter describes a different leading-axis member count.
    #[error("parameter {target:?} has {actual} bank members; expected {expected}")]
    BankMemberCount {
        /// Canonical parameter identity.
        target: String,
        /// Declared bank member count.
        expected: usize,
        /// Actual recipe member count.
        actual: usize,
    },
    /// An identity projection names a parameter outside the retained owner.
    #[error("parameter {target:?} is absent from the prepared recipe owner")]
    UnknownParameter {
        /// Canonical parameter identity requested by the projection.
        target: String,
    },
    /// Exact physical source authority cannot be restricted.
    #[error(transparent)]
    Source(#[from] StoreError),
    /// Recipe metadata inference failed.
    #[error(transparent)]
    Recipe(#[from] RecipeError),
    /// A runtime binding declaration was invalid.
    #[error(transparent)]
    Declaration(#[from] ResidencyDeclarationError),
}

/// One fully realized atomic unit keyed by stable parameter identity.
pub struct MaterializedUnit<B: CheckpointParameterBackend> {
    weights: BTreeMap<ParameterId, B::MaterializedWeight>,
}

/// An immutable binding unit admitted by one backend against one exact source.
///
/// Construction is intentionally restricted to [`select_bindings`]. Consuming
/// this token materializes the already selected operations without asking the
/// backend to select them again.
pub struct SelectedBindingPlan<B: CheckpointParameterBackend> {
    source: SharedCheckpointSource,
    plan: WeightBindingPlan<'static>,
    backend: PhantomData<fn() -> B>,
}

impl<B: CheckpointParameterBackend> std::fmt::Debug for SelectedBindingPlan<B> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SelectedBindingPlan")
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

/// Selects a complete immutable binding unit against one exact source.
///
/// Selection validates every declaration, recipe, byte count, and backend
/// capability without reading payloads, allocating native tensors, or
/// publishing parameters. The returned token owns both the source and tasks so
/// later materialization cannot substitute either or repeat backend selection.
pub fn select_bindings<B: CheckpointParameterBackend>(
    source: SharedCheckpointSource,
    bindings: Vec<WeightBinding>,
) -> Result<SelectedBindingPlan<B>, ParameterOrchestrationError<B::ParameterError>> {
    let plan = WeightBindingPlan::owned(bindings)
        .map_err(BindingPreflightError::Declaration)?
        .validate_source::<B>(source.as_ref())?;
    Ok(SelectedBindingPlan {
        source,
        plan,
        backend: PhantomData,
    })
}

impl<B: CheckpointParameterBackend> MaterializedUnit<B> {
    /// Creates a realized unit from already completed backend-native weights.
    ///
    /// This supports bounded backend executors while preserving the singular
    /// neutral traversal and atomic publication path.
    pub fn try_from_weights(
        weights: impl IntoIterator<Item = (ParameterId, B::MaterializedWeight)>,
    ) -> Result<Self, ParameterOrchestrationError<B::ParameterError>> {
        let mut collected = BTreeMap::new();
        for (id, weight) in weights {
            if collected.insert(id.clone(), weight).is_some() {
                return Err(ParameterOrchestrationError::DuplicateBinding { parameter: id });
            }
        }
        Ok(Self { weights: collected })
    }

    /// Adopts materialized tensors with exact checkpoint binding names.
    pub fn try_from_named_weights<S: Into<String>>(
        weights: impl IntoIterator<Item = (S, B::MaterializedWeight)>,
    ) -> Result<Self, ParameterOrchestrationError<B::ParameterError>> {
        let weights = weights
            .into_iter()
            .map(|(name, weight)| {
                ParameterId::new(name)
                    .map(|id| (id, weight))
                    .map_err(|error| {
                        ParameterOrchestrationError::InvalidParameterIdentity(error.to_string())
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_from_weights(weights)
    }

    /// Returns the number of realized parameter values.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Returns whether this unit contains no values.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Returns whether a stable parameter identity is present.
    pub fn contains(&self, id: &ParameterId) -> bool {
        self.weights.contains_key(id)
    }
}

/// Collects native device handles protected by an exact resident lease.
pub fn resident_parameter_values<B, S>(
    lease: &oi_kit_inference_core::residency::ResidencyLease<S>,
    retain: impl Fn(&S::DeviceValue) -> B::MaterializedWeight,
) -> Result<MaterializedUnit<B>, oi_kit_inference_core::BackendFailure>
where
    B: CheckpointParameterBackend,
    S: oi_kit_inference_core::residency::ResidencyLeaseStorage<
        Error: std::error::Error + Send + Sync + 'static,
    >,
{
    let weights = lease
        .binding_names()
        .map(|name| {
            let value = lease
                .device_value(name)
                .map_err(oi_kit_inference_core::BackendFailure::from_error)?;
            Ok((name, retain(value)))
        })
        .collect::<Result<Vec<_>, oi_kit_inference_core::BackendFailure>>()?;
    MaterializedUnit::try_from_named_weights(weights)
        .map_err(oi_kit_inference_core::BackendFailure::from_error)
}

/// Materializes one atomic unit without inspecting backend-native values.
///
/// Each encoded source remains retained by its backend materialization guard
/// until exact completion. The returned weights are independently owned native
/// handles ready for binding.
pub fn materialize_bindings<B: CheckpointParameterBackend>(
    source: &dyn CheckpointSource,
    bindings: &[WeightBinding],
    context: &B::MaterializationContext,
) -> Result<MaterializedUnit<B>, ParameterOrchestrationError<B::ParameterError>> {
    let plan = preflight_bindings::<B>(source, bindings)?;
    materialize_validated_plan::<B>(source, plan, context)
}

/// Materializes a previously selected binding unit without repeating backend
/// capability selection.
pub fn materialize_selected_bindings<B: CheckpointParameterBackend>(
    selected: SelectedBindingPlan<B>,
    context: &B::MaterializationContext,
) -> Result<MaterializedUnit<B>, ParameterOrchestrationError<B::ParameterError>> {
    let SelectedBindingPlan {
        source,
        plan,
        backend: _,
    } = selected;
    materialize_validated_plan::<B>(source.as_ref(), plan, context)
}

fn materialize_validated_plan<B: CheckpointParameterBackend>(
    source: &dyn CheckpointSource,
    plan: WeightBindingPlan<'_>,
    context: &B::MaterializationContext,
) -> Result<MaterializedUnit<B>, ParameterOrchestrationError<B::ParameterError>> {
    let mut weights = BTreeMap::new();
    for binding in plan.owners() {
        let materialization =
            if binding.storage_layout() != oi_kit_inference_nn::ParameterStorageLayout::Canonical {
                B::materialize_recipe_with_layout(
                    &binding.recipe_view(),
                    source,
                    binding.storage_layout(),
                    context,
                )
            } else {
                match binding.recipe() {
                    Some(recipe) => B::materialize_recipe(recipe, source, context),
                    None => {
                        let lease = source.acquire_lease(TensorReadRequest {
                            key: binding.checkpoint_key().to_owned(),
                            selection: binding.selection().clone(),
                            policy: ReadPolicy::RequireBounded,
                        })?;
                        B::materialize(lease, context)
                    }
                }
            }
            .map_err(ParameterOrchestrationError::Backend)?;
        let weight = B::finish_materialization(materialization)
            .map_err(ParameterOrchestrationError::Backend)?;
        let id = ParameterId::new(binding.name()).map_err(|error| {
            ParameterOrchestrationError::InvalidParameterIdentity(error.to_string())
        })?;
        if weights.insert(id.clone(), weight).is_some() {
            return Err(ParameterOrchestrationError::DuplicateBinding { parameter: id });
        }
    }
    for (alias, owner) in plan.aliases() {
        let owner_id = ParameterId::new(owner.name()).map_err(|error| {
            ParameterOrchestrationError::InvalidParameterIdentity(error.to_string())
        })?;
        let weight = weights
            .get(&owner_id)
            .expect("validated owner was materialized before aliases");
        let weight =
            B::share_materialized_weight(weight).map_err(ParameterOrchestrationError::Backend)?;
        let alias_id = ParameterId::new(alias.name()).map_err(|error| {
            ParameterOrchestrationError::InvalidParameterIdentity(error.to_string())
        })?;
        weights.insert(alias_id, weight);
    }
    Ok(MaterializedUnit { weights })
}

/// Binds a realized unit into a statically traversed native module.
///
/// Binding is keyed exclusively by stable parameter identity. Missing and
/// unexpected values fail closed; native tensor shape or storage remains
/// backend-owned.
pub fn bind_materialized_unit<B, M>(
    module: &mut M,
    unit: MaterializedUnit<B>,
) -> Result<(), ParameterOrchestrationError<B::ParameterError>>
where
    B: CheckpointParameterBackend,
    M: Parameterized<B::Parameter>,
{
    bind_materialized_unit_excluding::<B, M, _>(module, unit, |_| false)
}

/// Binds a realized unit while leaving explicitly excluded destinations untouched.
pub fn bind_materialized_unit_excluding<B, M, F>(
    module: &mut M,
    mut unit: MaterializedUnit<B>,
    excluded: F,
) -> Result<(), ParameterOrchestrationError<B::ParameterError>>
where
    B: CheckpointParameterBackend,
    M: Parameterized<B::Parameter>,
    F: Fn(&ParameterId) -> bool,
{
    struct Validator<'a, B: CheckpointParameterBackend> {
        weights: &'a BTreeMap<ParameterId, B::MaterializedWeight>,
        visited: BTreeSet<ParameterId>,
        error: Option<ParameterOrchestrationError<B::ParameterError>>,
        excluded: &'a dyn Fn(&ParameterId) -> bool,
    }

    impl<'a, 'value, B: CheckpointParameterBackend> ParameterVisitor<'value, B::Parameter>
        for Validator<'a, B>
    {
        fn visit(&mut self, metadata: ParameterMetadata, parameter: &'value B::Parameter) {
            if self.error.is_some() {
                return;
            }
            if (self.excluded)(&metadata.id) {
                return;
            }
            if !self.visited.insert(metadata.id.clone()) {
                self.error = Some(ParameterOrchestrationError::DuplicateParameter {
                    parameter: metadata.id,
                });
                return;
            }
            let Some(weight) = self.weights.get(&metadata.id) else {
                self.error = Some(ParameterOrchestrationError::MissingBinding {
                    parameter: metadata.id,
                });
                return;
            };
            if let Err(error) = B::validate_bind(parameter, weight) {
                self.error = Some(ParameterOrchestrationError::Backend(error));
            }
        }
    }

    let mut validator = Validator::<B> {
        weights: &unit.weights,
        visited: BTreeSet::new(),
        error: None,
        excluded: &excluded,
    };
    module.visit_parameters(&mut validator);
    if let Some(error) = validator.error {
        return Err(error);
    }
    let unexpected = unit
        .weights
        .keys()
        .filter(|id| !validator.visited.contains(*id))
        .cloned()
        .collect::<Vec<_>>();
    if !unexpected.is_empty() {
        return Err(ParameterOrchestrationError::UnexpectedBindings {
            parameters: unexpected,
        });
    }

    // Immutable traversal and materialized keys now agree exactly.
    drop(validator);

    struct MutableTopologyValidator<'a, W> {
        expected: &'a BTreeMap<ParameterId, W>,
        visited: BTreeSet<ParameterId>,
        unexpected: Vec<ParameterId>,
        duplicate: Option<ParameterId>,
        excluded: &'a dyn Fn(&ParameterId) -> bool,
    }

    impl<'a, 'value, P: 'value, W> ParameterVisitorMut<'value, P> for MutableTopologyValidator<'a, W> {
        fn visit_mut(&mut self, metadata: ParameterMetadata, _: &'value mut P) {
            if self.duplicate.is_some() {
                return;
            }
            if (self.excluded)(&metadata.id) {
                return;
            }
            if !self.visited.insert(metadata.id.clone()) {
                self.duplicate = Some(metadata.id);
            } else if !self.expected.contains_key(&metadata.id) {
                self.unexpected.push(metadata.id);
            }
        }
    }

    let mut mutable_topology = MutableTopologyValidator {
        expected: &unit.weights,
        visited: BTreeSet::new(),
        unexpected: Vec::new(),
        duplicate: None,
        excluded: &excluded,
    };
    module.visit_parameters_mut(&mut mutable_topology);
    if let Some(parameter) = mutable_topology.duplicate {
        return Err(ParameterOrchestrationError::DuplicateParameter { parameter });
    }
    let mut mismatch = mutable_topology.unexpected;
    mismatch.extend(
        unit.weights
            .keys()
            .filter(|id| !mutable_topology.visited.contains(*id))
            .cloned(),
    );
    if !mismatch.is_empty() {
        mismatch.sort();
        mismatch.dedup();
        return Err(ParameterOrchestrationError::ParameterTraversalMismatch {
            parameters: mismatch,
        });
    }

    struct Binder<'a, B: CheckpointParameterBackend> {
        weights: &'a mut BTreeMap<ParameterId, B::MaterializedWeight>,
        excluded: &'a dyn Fn(&ParameterId) -> bool,
    }

    impl<'a, 'value, B: CheckpointParameterBackend> ParameterVisitorMut<'value, B::Parameter>
        for Binder<'a, B>
    {
        fn visit_mut(&mut self, metadata: ParameterMetadata, parameter: &'value mut B::Parameter) {
            if (self.excluded)(&metadata.id) {
                return;
            }
            let weight = self
                .weights
                .remove(&metadata.id)
                .expect("prepublication mutable traversal validated every binding identity");
            B::bind(parameter, weight);
        }
    }

    let mut binder = Binder::<B> {
        weights: &mut unit.weights,
        excluded: &excluded,
    };
    module.visit_parameters_mut(&mut binder);
    assert!(
        unit.weights.is_empty(),
        "prepublication mutable traversal validated complete binding consumption"
    );
    Ok(())
}

/// Failure in backend-neutral parameter materialization or binding.
#[derive(Debug, thiserror::Error)]
pub enum ParameterOrchestrationError<E>
where
    E: std::error::Error + Send + Sync + 'static,
{
    /// Exact binding inputs failed validation before materialization.
    #[error(transparent)]
    Preflight(#[from] BindingPreflightError<E>),
    /// Neutral checkpoint access failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A stable runtime parameter identity was invalid.
    #[error("invalid runtime parameter identity: {0}")]
    InvalidParameterIdentity(String),
    /// Two bindings targeted the same stable parameter.
    #[error("duplicate materialized binding for parameter {parameter}")]
    DuplicateBinding {
        /// Duplicated identity.
        parameter: ParameterId,
    },
    /// A module traversal repeated one stable destination identity.
    #[error("module parameter traversal repeats identity {parameter}")]
    DuplicateParameter {
        /// Repeated module parameter identity.
        parameter: ParameterId,
    },
    /// Immutable and mutable module traversals declared different identities.
    #[error("immutable and mutable module parameter traversals disagree: {parameters:?}")]
    ParameterTraversalMismatch {
        /// Identities present in only one traversal.
        parameters: Vec<ParameterId>,
    },
    /// A traversed parameter had no realized value.
    #[error("materialized unit has no value for parameter {parameter}")]
    MissingBinding {
        /// Missing parameter identity.
        parameter: ParameterId,
    },
    /// Realized values remained after complete parameter traversal.
    #[error("materialized unit contains values for unknown parameters: {parameters:?}")]
    UnexpectedBindings {
        /// Unknown parameter identities.
        parameters: Vec<ParameterId>,
    },
    /// Backend-native realization or binding failed.
    #[error("backend parameter operation failed: {0}")]
    Backend(E),
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod batch_budget_tests {
    use super::ParameterBatchBudget;

    #[test]
    fn batches_bound_bytes_and_parameter_count_without_rejecting_large_parameters() {
        let mut bytes = ParameterBatchBudget::default();
        assert!(bytes.try_push((1 << 30) - 1));
        assert!(bytes.try_push(1));
        assert!(!bytes.try_push(1));
        let mut count = ParameterBatchBudget::default();
        for _ in 0..64 {
            assert!(count.try_push(1));
        }
        assert!(!count.try_push(1));
        let mut oversized = ParameterBatchBudget::default();
        assert!(oversized.try_push(u64::MAX));
        assert!(!oversized.try_push(1));
        assert!(!oversized.try_push(0));
    }
}

/// Applies backend-selected immutable storage preferences from a module's neutral
/// topology. Source authority, equations, logical shapes and byte charges stay fixed.
pub fn apply_parameter_storage_layouts<P: 'static, M: Parameterized<P>>(
    module: &M,
    bindings: Vec<WeightBinding>,
) -> Vec<WeightBinding> {
    struct Layouts(BTreeMap<ParameterId, oi_kit_inference_nn::ParameterStorageLayout>);
    impl<'a, P: 'a> ParameterVisitor<'a, P> for Layouts {
        fn visit(&mut self, metadata: ParameterMetadata, _: &'a P) {
            self.0.insert(metadata.id, metadata.storage_layout);
        }
    }
    let mut layouts = Layouts(BTreeMap::new());
    module.visit_parameters(&mut layouts);
    bindings
        .into_iter()
        .map(|binding| {
            let layout = layouts
                .0
                .get(binding.name())
                .copied()
                .unwrap_or(binding.storage_layout());
            binding.with_storage_layout(layout)
        })
        .collect()
}
