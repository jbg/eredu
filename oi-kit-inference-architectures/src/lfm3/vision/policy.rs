//! Vision unit preparation and traversal through the shared residency policy.

use std::{collections::BTreeMap, marker::PhantomData, path::Path, sync::Arc};

use oi_kit_inference_checkpoint::{
    recipe::{DerivedWeightRecipe, RecipeDtype},
    store::SharedCheckpointSource,
};
use oi_kit_inference_core::residency::parameter_binding::WeightBinding;
use oi_kit_inference_nn::{Error, NeuralBackend, Tensor};
use oi_kit_inference_runtime::{
    prepare_resource_bindings, ExecutionGraph, ExecutionGroupSpec, ExecutionUnitAddressMap,
    ExecutionUnitLayout, LayerwisePolicy, ParameterResourceRecipes,
};

use oi_kit_inference_runtime::vision_traversal::{
    VisionAdvance, VisionContinuation, VisionTraversal,
};

use super::{Declaration, VisionExecution, VisionInput, VisionModule};

/// Exact weight bindings and execution addresses for the vision tower.
pub struct PreparedVisionExecution {
    declaration: Declaration,
    source: SharedCheckpointSource,
    addresses: ExecutionUnitAddressMap,
    bindings: Vec<Vec<WeightBinding>>,
}

impl PreparedVisionExecution {
    /// Resolves the selected vision dtype and independent unit scopes from retained metadata.
    pub fn new(
        declaration: Declaration,
        source: &SharedCheckpointSource,
        dtype: RecipeDtype,
    ) -> Result<Self, Error> {
        let recipes = declaration
            .prepare_weight_units(source, dtype)?
            .into_iter()
            .enumerate()
            .map(|(ordinal, unit)| {
                (
                    ordinal,
                    ParameterResourceRecipes {
                        outputs: unit.recipes,
                        aliases: Vec::new(),
                    },
                )
            })
            .collect();
        Self::from_resources(declaration, Arc::clone(source), recipes)
    }

    /// Opens a released GGUF media projector and retains its selected vision bindings.
    pub fn new_gguf(
        declaration: Declaration,
        projector: &Path,
        dtype: RecipeDtype,
        max_cached_readers: usize,
    ) -> Result<Self, Error> {
        let (declaration, source, recipes) =
            super::gguf::retain_projector(projector, &declaration, max_cached_readers)?;
        Self::from_canonical_recipes(declaration, source, &recipes, dtype)
    }

    pub(in crate::lfm3) fn from_canonical_recipes(
        declaration: Declaration,
        source: SharedCheckpointSource,
        recipes: &BTreeMap<String, DerivedWeightRecipe>,
        dtype: RecipeDtype,
    ) -> Result<Self, Error> {
        let resources = declaration
            .units()
            .enumerate()
            .map(|(ordinal, unit)| {
                let outputs = declaration
                    .unit_members(unit)?
                    .into_iter()
                    .map(|member| {
                        let key = member.target();
                        let input = recipes.get(key).ok_or_else(|| {
                            Error::backend(format!("missing GGUF projector binding for {key}"))
                        })?;
                        Ok((
                            key.to_owned(),
                            crate::lfm3::checkpoint::language_storage_recipe(
                                &member,
                                input.clone(),
                                dtype.clone(),
                            ),
                        ))
                    })
                    .collect::<Result<_, Error>>()?;
                Ok((
                    ordinal,
                    ParameterResourceRecipes {
                        outputs,
                        aliases: Vec::new(),
                    },
                ))
            })
            .collect::<Result<_, Error>>()?;
        Self::from_resources(declaration, source, resources)
    }

    fn from_resources(
        declaration: Declaration,
        source: SharedCheckpointSource,
        recipes: BTreeMap<usize, ParameterResourceRecipes>,
    ) -> Result<Self, Error> {
        let (source, bindings) = prepare_resource_bindings(source, "lfm3/vision", recipes)
            .map_err(Error::other_source)?;
        let addresses = addresses(&declaration)?;
        Ok(Self {
            declaration,
            source,
            addresses,
            bindings: bindings.into_values().collect(),
        })
    }

    pub(super) fn from_component(
        declaration: Declaration,
        source: SharedCheckpointSource,
        component: &oi_kit_inference_runtime::PreparedComponent<
            Arc<oi_kit_inference_runtime::ComponentDefinition>,
        >,
    ) -> Result<Self, Error> {
        let group = component
            .description()
            .graph()
            .group_index(super::component::VISION_GROUP)
            .ok_or_else(|| Error::backend("VL component omitted its vision group"))?;
        let addresses = addresses(&declaration)?;
        let bindings = component
            .addressed_unit_bindings()
            .filter(|(address, _)| address.group() == group)
            .map(|(_, bindings)| bindings.to_vec())
            .collect::<Vec<_>>();
        if bindings.len() != declaration.units().count() {
            return Err(Error::backend("VL component omitted vision unit bindings"));
        }
        Ok(Self {
            declaration,
            source,
            addresses,
            bindings,
        })
    }

    /// Exact invocation order used for residency sizing.
    pub fn invocations(&self) -> &ExecutionUnitAddressMap {
        &self.addresses
    }

    /// Per-unit physical bindings used for residency sizing.
    pub fn unit_bindings(&self) -> &[Vec<WeightBinding>] {
        &self.bindings
    }

    #[cfg(feature = "audio")]
    pub(in crate::lfm3) fn validate_device_window(
        &self,
        residency: oi_kit_inference_runtime::LayerWeightResidency,
    ) -> Result<(), Error> {
        let limits = residency.offload().map_err(Error::invalid_input_source)?;
        if let Some(budget) = limits.device_budget_bytes() {
            let bytes = super::selection::window(&self.addresses, &self.bindings, residency)?;
            if bytes > budget {
                return Err(Error::backend(format!(
                    "LFM3 vision requires {bytes} device parameter bytes with a budget of {budget}"
                )));
            }
        }
        Ok(())
    }

    /// Constructs the portable vision traversal through a generic unit policy binder.
    pub fn bind<B, M>(
        self,
        context: &<B::Tensor as Tensor>::Context,
        residency: oi_kit_inference_runtime::LayerWeightResidency,
        mechanisms: &M,
    ) -> Result<
        PolicyVision<B, M::UnitPolicy<VisionModule<B>>>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        B: NeuralBackend,
        M: oi_kit_inference_runtime::ParameterUnitMechanisms<B>,
    {
        use oi_kit_inference_core::BackendFailure;

        let (declaration, source, addresses, bindings) = self.into_parts();
        let (policy, _) = oi_kit_inference_runtime::bind_parameter_units(
            mechanisms,
            source,
            addresses.clone(),
            bindings,
            residency,
            || {
                declaration
                    .units()
                    .map(|unit| VisionModule::new(&declaration, unit, context))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(BackendFailure::from_error)
            },
        )?;
        PolicyVision::new(declaration, addresses, policy).map_err(BackendFailure::from_error)
    }

    /// Transfers the prepared policy inputs to a native binding visitor.
    pub fn into_parts(
        self,
    ) -> (
        Declaration,
        SharedCheckpointSource,
        ExecutionUnitAddressMap,
        Vec<Vec<WeightBinding>>,
    ) {
        (self.declaration, self.source, self.addresses, self.bindings)
    }
}

fn addresses(declaration: &Declaration) -> Result<ExecutionUnitAddressMap, Error> {
    let id = "lfm3.vision";
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root(id)], id)
        .map_err(Error::invalid_input_source)?;
    let layout = ExecutionUnitLayout::new(&graph, [declaration.units().count()])
        .map_err(Error::invalid_input_source)?;
    Ok(ExecutionUnitAddressMap::identity(&layout))
}

/// Vision encoder and projector over a selected resident or bounded unit policy.
pub struct PolicyVision<B: NeuralBackend, P> {
    declaration: Declaration,
    addresses: ExecutionUnitAddressMap,
    policy: P,
    backend: PhantomData<fn() -> B>,
}

impl<B: NeuralBackend, P> PolicyVision<B, P> {
    /// Binds traversal to the invocation map retained during weight preparation.
    pub fn new(
        declaration: Declaration,
        invocations: ExecutionUnitAddressMap,
        policy: P,
    ) -> Result<Self, Error> {
        if addresses(&declaration)? != invocations {
            return Err(Error::backend(
                "vision invocation map differs from the declaration",
            ));
        }
        Ok(Self {
            declaration,
            addresses: invocations,
            policy,
            backend: PhantomData,
        })
    }

    /// Returns the bound policy for native resource reporting.
    pub fn policy(&self) -> &P {
        &self.policy
    }
}

impl<B, P> PolicyVision<B, P>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, VisionModule<B>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    /// Begins a controlled pass with no vision unit acquired.
    pub fn begin<'a>(
        &'a mut self,
        input: VisionInput<'_, B::Tensor>,
        context: &'a <B::Tensor as Tensor>::Context,
    ) -> Result<
        VisionTraversal<
            'a,
            B,
            VisionModule<B>,
            P,
            VisionExecution<B::Tensor>,
            impl Fn(
                    super::VisionUnit,
                    &<B::Tensor as Tensor>::Context,
                ) -> Result<VisionModule<B>, Error>
                + 'a,
        >,
        Error,
    > {
        let declaration = &self.declaration;
        VisionTraversal::begin(
            &self.addresses,
            &mut self.policy,
            VisionExecution::new(declaration, input),
            |unit, context| VisionModule::new(declaration, unit, context),
            context,
        )
    }

    /// Projects admitted media and returns the complete expanded language prompt.
    pub fn project_prompt(
        &mut self,
        mut input: super::VisionPromptPreparation<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<super::ProjectedVisionPrompt<B::Tensor>, Error> {
        while let Some(media) = input.next_media() {
            let (_, rows) = self.forward(media, context)?;
            input.accept_projection(rows)?;
        }
        input.finish(context)
    }

    /// Drains the controlled driver and returns encoder activations and projected rows.
    pub fn forward(
        &mut self,
        input: VisionInput<'_, B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, B::Tensor), Error> {
        self.begin(input, context)?.finish()
    }
}

impl<B: NeuralBackend> VisionContinuation<B, VisionModule<B>> for VisionExecution<B::Tensor> {
    type Unit = super::VisionUnit;

    fn next_unit(&self) -> Self::Unit {
        VisionExecution::next_unit(self)
    }

    fn activation(&self) -> &B::Tensor {
        self.input_or_activation()
    }

    fn retained(&self) -> impl Iterator<Item = &B::Tensor> {
        self.retained_positions().into_iter().flatten()
    }

    fn submit(
        &self,
        module: &mut VisionModule<B>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionAdvance<Self, B::Tensor>, Error> {
        self.advance(module, context)
    }
}
