//! Bounded expert decoding and the portable gated expert equation.

use std::{collections::BTreeMap, sync::Arc};

use oi_kit_inference_checkpoint::{
    expert::{
        ExpertProjection, ExpertProjectionDtype, ExpertProjectionEncoding, ExpertSourceProjection,
    },
    recipe::{ArtifactCatalog, DerivedWeightRecipe, RecipeCatalog},
    store::{RestrictedCheckpointSource, SharedCheckpointSource, TensorSelection},
    StoredDtype,
};
use oi_kit_inference_core::residency::parameter_binding::{OffloadUnit, WeightBinding};
use oi_kit_inference_nn::{
    publish_parameter_replacements, Error, GatedProductGroupLayout, GatedProductPolicy,
    GroupScoring, GroupSelectionOrder, GroupedGatedProductSpec, GroupedNeuralBackend,
    GroupedProjectionSpec, ParameterSpec, Tensor, TopKGroupSelectionSpec, TopKGroupSelectorSpec,
};
use oi_kit_inference_runtime::expert_residency::{
    ExpertParameterRecipe, ExpertParameterRole, ExpertRealizationPlan, ExpertResidencyCatalog,
    ExpertResidencyDistribution, ExpertResidencyUnit,
};
use oi_kit_inference_runtime::{
    AddressableBankCatalog, AddressableBankDistribution, AddressableBankEntry,
    AddressableBankMemberPlacement, ExecutionGroupId, ParameterBankKey, ParameterBankLoadOptions,
};

use super::{artifact::DecoderLayout, PreparedDecoder, Text};

impl PreparedDecoder {
    pub(super) fn prepare_expert_source(&self) -> Result<SharedCheckpointSource, Error> {
        self.experts
            .bind(self.source().clone())
            .map_err(Error::backend_source)
    }
}

/// The separate decoded source and cache catalog for a prepared Mini decoder.
pub struct PreparedExpertBank {
    source: SharedCheckpointSource,
    catalog: AddressableBankCatalog,
    experts: ExpertResidencyCatalog,
    plan: ExpertRealizationPlan<GroupedGatedProductSpec>,
    group: ExecutionGroupId,
    routes: usize,
}

impl PreparedExpertBank {
    /// Installs the existing independent cache and binds its grouped provider.
    pub fn bind<B, V>(
        self,
        options: ParameterBankLoadOptions,
        visitor: &V,
    ) -> Result<
        crate::routed_text::PlannedAddressableGatedProduct<B, V::Bank, V::Movement>,
        oi_kit_inference_core::BackendFailure,
    >
    where
        B: GroupedNeuralBackend,
        V: oi_kit_inference_runtime::executable_binding::routed_session::RoutedStorage<B>,
    {
        use oi_kit_inference_core::BackendFailure;
        let support = visitor.row_lookup_support();
        let rows = oi_kit_inference_runtime::SelectedRowLookups::select(
            Default::default(),
            options,
            0,
            &support,
        )
        .map_err(BackendFailure::from_error)?;
        let bytes = self.catalog.expected_bytes.clone();
        let storage = oi_kit_inference_runtime::expert::prepare_selected_addressable_bank(
            self.source,
            self.catalog,
            &rows,
            &support,
            &visitor.bank_materializer(),
        )?
        .install::<oi_kit_inference_runtime::residency::ResidencyDriver<V::BankMechanisms>>(
            visitor.bank_residency_context(),
        )
        .map_err(BackendFailure::from_error)?;
        crate::routed_text::PlannedAddressableGatedProduct::new(
            self.group,
            self.plan,
            self.experts,
            bytes,
            V::Bank::from(storage),
            visitor.indexed_movement(),
            options,
            self.routes,
        )
        .map_err(BackendFailure::from_error)
    }

    /// Transfers selected resources into the shared expert residency preparation.
    pub fn into_parts(self) -> (SharedCheckpointSource, AddressableBankCatalog) {
        (self.source, self.catalog)
    }
}

impl PreparedDecoder {
    /// Lowers both checkpoint layouts to component-major, independently leased
    /// expert members. Logical loop invocations share physical bank identities.
    pub fn prepare_expert_bank(&self) -> Result<PreparedExpertBank, Error> {
        self.prepare_expert_bank_with(|_| true)
    }

    pub(super) fn prepare_expert_bank_with(
        &self,
        owns_storage: impl Fn(usize) -> bool,
    ) -> Result<PreparedExpertBank, Error> {
        let group = self
            .definition()
            .parameters()
            .unit_layout()
            .group_id(0)
            .expect("prepared decoder group");
        let (plan, experts) = self.text.expert_requirements(
            self.layout,
            self.experts.as_ref(),
            group,
            owns_storage,
        )?;
        let mut catalog = AddressableBankCatalog {
            parameter_targets: BTreeMap::new(),
            entries: Vec::new(),
            transformations: BTreeMap::new(),
            expected_bytes: BTreeMap::new(),
            placements: BTreeMap::new(),
        };
        let mut selected_keys = std::collections::BTreeSet::new();
        for member in experts.units() {
            let key = member.identity();
            let mut bindings = Vec::new();
            for parameter in member.parameters() {
                let recipe = parameter.recipe();
                let DerivedWeightRecipe::Source {
                    key: source,
                    selection,
                } = recipe
                else {
                    return Err(Error::backend(
                        "expert member must select a projected source",
                    ));
                };
                let bytes = recipe
                    .infer(self.experts.as_ref())
                    .map_err(Error::backend_source)?
                    .byte_len();
                let name = parameter.binding_name();
                let target = parameter.logical_target();
                selected_keys.insert(target.to_owned());
                catalog
                    .parameter_targets
                    .insert((key, name.to_owned()), target.to_owned());
                bindings.push(
                    WeightBinding::new(name, source, selection.clone(), bytes)
                        .map_err(Error::backend_source)?,
                );
            }
            let extent = member.byte_len().expect("inferred expert byte geometry");
            let unit = OffloadUnit::new(key.unit_id(), bindings).map_err(Error::backend_source)?;
            catalog
                .entries
                .push(AddressableBankEntry::new(key, unit, extent).map_err(Error::backend_source)?);
            catalog.expected_bytes.insert(key, extent);
            let placement = AddressableBankMemberPlacement::new(
                group.clone(),
                member.owner_unit(),
                member.unit_path(),
                AddressableBankDistribution::ExpertParallel,
            )
            .map_err(Error::backend_source)?;
            catalog.placements.insert(key, placement);
        }
        let source: SharedCheckpointSource = Arc::new(
            RestrictedCheckpointSource::including(
                self.prepare_expert_source()?,
                "rank expert projections",
                selected_keys,
            )
            .map_err(Error::backend_source)?,
        );
        Ok(PreparedExpertBank {
            source,
            catalog,
            experts,
            plan,
            group: group.clone(),
            routes: self.text.num_experts_per_tok,
        })
    }
}

impl super::DecoderArithmetic {
    fn expert_dtype(self) -> ExpertProjectionDtype {
        match self {
            Self::Bfloat16 => ExpertProjectionDtype::Bf16,
            Self::OrderedFloat32 => ExpertProjectionDtype::F32,
        }
    }
}

impl Text {
    pub(super) fn admit_expert_projection(
        &self,
        source: &(impl oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized),
        layout: DecoderLayout,
        physical: usize,
        projection: &str,
        rows: usize,
        columns: usize,
    ) -> Result<ExpertProjection, Error> {
        let name = self.expert_projection_name(physical, projection);
        let weight = layout.parameter_key(&name)?.into_owned();
        let encoding = match source
            .tensor_metadata(&weight)
            .map_err(Error::backend_source)?
            .stored_dtype
        {
            StoredDtype::U8 => match self.packed_expert_projections.get(&weight) {
                Some(&oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                    ggml_type,
                    endian,
                }) => ExpertProjectionEncoding::Packed { ggml_type, endian },
                _ => ExpertProjectionEncoding::NvFp4Amax {
                    scale: format!("{weight}_scale"),
                    amax: format!("{weight}_amax"),
                    denominator: format!("{weight}_outer_scale_denominator"),
                },
            },
            StoredDtype::F8E4M3 => ExpertProjectionEncoding::MxFp8 {
                scale: format!("{weight}_scale"),
            },
            StoredDtype::F32 | StoredDtype::F16 | StoredDtype::BF16 => {
                ExpertProjectionEncoding::Dense
            }
            dtype => {
                return Err(Error::backend(format!(
                    "unsupported Inkling 2 expert encoding {dtype:?}"
                )))
            }
        };
        ExpertProjection::new(
            source,
            weight,
            encoding,
            [self.n_routed_experts, rows, columns],
            layout == DecoderLayout::Safetensors && projection == "w13",
        )
        .map_err(Error::backend_source)
    }

    pub(super) fn expert_projection_name(&self, physical: usize, projection: &str) -> String {
        format!("model.llm.layers.{physical}.mlp.experts.{projection}_weight")
    }

    pub(super) fn expert_cache_name(&self, physical: usize, projection: &str) -> String {
        format!("model.llm.layers.{physical}.mlp.experts.{projection}")
    }

    pub(super) fn expert_linear_format(
        &self,
        layout: DecoderLayout,
        physical: usize,
        projection: &str,
    ) -> Result<oi_kit_inference_checkpoint::LinearFormat, Error> {
        let name = self.expert_projection_name(physical, projection);
        let key = layout.parameter_key(&name)?;
        Ok(self
            .packed_expert_projections
            .get(key.as_ref())
            .copied()
            .filter(|format| {
                *format != oi_kit_inference_checkpoint::LinearFormat::NvFp4
                    || self.direct_nvfp4_experts
            })
            .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense))
    }

    pub(super) fn grouped_expert_spec(
        &self,
        layout: DecoderLayout,
        physical: usize,
    ) -> Result<GroupedGatedProductSpec, Error> {
        let projection = |part, raw| {
            let name = self.expert_cache_name(physical, part);
            GroupedProjectionSpec::new(
                ParameterSpec::trainable(&name).map_err(Error::backend_source)?,
                None,
                crate::linear_format::standard_expert_format(
                    &name,
                    self.expert_linear_format(layout, physical, raw)?,
                    if raw == "w13" {
                        oi_kit_inference_nn::LinearRowLayout::equal_partitions(2)?
                    } else {
                        oi_kit_inference_nn::LinearRowLayout::Contiguous
                    },
                )?
                .with_nvfp4_outer_factor(
                    self.expert_linear_format(layout, physical, raw)?
                        == oi_kit_inference_checkpoint::LinearFormat::NvFp4,
                )?,
            )
        };
        let dimension = |size| i32::try_from(size).map_err(Error::backend_source);
        let mut policy = match self.arithmetic {
            super::DecoderArithmetic::Bfloat16 => GatedProductPolicy::softcapped_silu,
            super::DecoderArithmetic::OrderedFloat32 => {
                GatedProductPolicy::softcapped_silu_ordered_f32
            }
        }(self.mlp_gate_softcap, self.mlp_up_softcap)?;
        if self.expert_linear_format(layout, physical, "w2")?
            == oi_kit_inference_checkpoint::LinearFormat::Dense
            && self.uses_q8_input(layout, &self.expert_projection_name(physical, "w2"))?
        {
            policy = policy.with_gguf_q8_down_input()?;
        }
        GroupedGatedProductSpec::new(
            dimension(self.n_routed_experts)?,
            dimension(self.hidden_size)?,
            dimension(self.intermediate_size)?,
            dimension(self.hidden_size)?,
            policy,
            GatedProductGroupLayout::Packed {
                gate_up: projection("gate_up_proj", "w13")?,
                down: projection("down_proj", "w2")?,
            },
        )
    }

    pub(crate) fn local_expert_spec(
        spec: GroupedGatedProductSpec,
        experts: usize,
        partitions: usize,
    ) -> Result<GroupedGatedProductSpec, Error> {
        let width = spec.intermediate_dimensions() as usize;
        if partitions == 0 || !width.is_multiple_of(partitions) {
            return Err(Error::backend(
                "Inkling 2 expert channels do not divide across tensor ranks",
            ));
        }
        let experts = i32::try_from(experts).map_err(Error::backend_source)?;
        spec.with_group_geometry(experts, (width / partitions) as i32)
    }

    pub(super) fn bind_router<B: GroupedNeuralBackend>(
        &self,
        physical: usize,
        bind: impl Fn(String) -> Result<B::Tensor, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Selector, Error> {
        if physical >= self.num_hidden_layers {
            return Err(Error::backend("Inkling 2 router block is out of range"));
        }
        let dimension = |value| i32::try_from(value).map_err(Error::backend_source);
        let root = format!("model.llm.layers.{physical}.mlp.gate");
        let weight = format!("{root}.weight");
        let selection = TopKGroupSelectionSpec::new(
            dimension(self.n_routed_experts)?,
            dimension(self.num_experts_per_tok)?,
            GroupScoring::Sigmoid,
            true,
        )?
        .with_weight_policy(1e-20, self.route_scale)?
        .with_order(match self.arithmetic {
            super::DecoderArithmetic::Bfloat16 => GroupSelectionOrder::Partition,
            super::DecoderArithmetic::OrderedFloat32 => GroupSelectionOrder::Ranked,
        });
        let parameter = |name: &str| ParameterSpec::trainable(name).map_err(Error::backend_source);
        let mut spec = TopKGroupSelectorSpec::new(
            dimension(self.hidden_size)?,
            parameter(&weight)?,
            crate::linear_format::standard_linear_format(
                &weight,
                oi_kit_inference_checkpoint::LinearFormat::Dense,
            )?,
            selection,
        )?;
        if self.arithmetic == super::DecoderArithmetic::OrderedFloat32 {
            spec = spec.with_ordered_f32_routing()?;
        }
        let mut names = vec![weight];
        if self.use_gate_bias {
            let bias = format!("{root}.bias");
            spec = spec.with_correction_bias(parameter(&bias)?)?;
            names.push(bias);
        }
        let mut router = B::top_k_group_selector(spec, context)?;
        let weights = names
            .into_iter()
            .map(|name| {
                let value = bind(name.clone())?;
                Ok((name, value))
            })
            .collect::<Result<BTreeMap<_, _>, Error>>()?;
        publish_parameter_replacements(&mut router, &weights);
        Ok(router)
    }
}

impl Text {
    pub(super) fn expert_bindings(
        spec: &GroupedGatedProductSpec,
    ) -> Result<Vec<(String, String)>, Error> {
        let GatedProductGroupLayout::Packed { gate_up, down } = spec.layout() else {
            return Err(Error::backend("expected packed expert bank"));
        };
        Ok([gate_up, down]
            .into_iter()
            .flat_map(|p| p.parameters())
            .map(|parameter| {
                let key = parameter.id.as_str();
                (
                    key.rsplit('.').next().unwrap_or(key).to_owned(),
                    key.to_owned(),
                )
            })
            .collect())
    }
    pub(super) fn expert_requirements(
        &self,
        layout: DecoderLayout,
        source: &(impl RecipeCatalog + ?Sized),
        group: &ExecutionGroupId,
        owns_storage: impl Fn(usize) -> bool,
    ) -> Result<
        (
            ExpertRealizationPlan<GroupedGatedProductSpec>,
            ExpertResidencyCatalog,
        ),
        Error,
    > {
        let mut members = Vec::new();
        let mut specs = BTreeMap::new();
        let schedule = self.schedule().map_err(Error::backend_source)?;
        for visit in schedule.visits().filter(|visit| {
            visit.logical_block == visit.parameter_owner && owns_storage(visit.parameter_owner)
        }) {
            let physical = visit.physical_block;
            let owner = visit.parameter_owner;
            let spec = self.grouped_expert_spec(layout, physical)?;
            let outputs = Self::expert_bindings(&spec)?;
            specs.insert((group.clone(), owner), spec);
            let path = format!("decoder.{owner}");
            for expert in 0..self.n_routed_experts {
                let key = ParameterBankKey::new(0, owner, expert);
                let recipes = outputs
                    .iter()
                    .map(|(name, target)| {
                        let selection = TensorSelection::Range {
                            axis: 0,
                            start: expert,
                            end: expert + 1,
                        };
                        ExpertParameterRecipe::new(
                            name,
                            target,
                            DerivedWeightRecipe::source(target, selection),
                            ExpertParameterRole::Preserved,
                        )
                        .map_err(Error::backend_source)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                members.push(
                    ExpertResidencyUnit::new(
                        key,
                        group.clone(),
                        owner,
                        &path,
                        ExpertResidencyDistribution::ExpertParallel,
                        recipes,
                    )
                    .map_err(Error::backend_source)?,
                );
            }
        }
        let rank = oi_kit_inference_core::ParallelRankTopology::new(
            oi_kit_inference_core::ParallelTopology::new(1, 1, 1, 1)
                .map_err(Error::backend_source)?,
            0,
        )
        .map_err(Error::backend_source)?;
        let plan = ExpertRealizationPlan::balanced(self.n_routed_experts, rank, specs)
            .map_err(Error::backend_source)?;
        let catalog = ExpertResidencyCatalog::new(members)
            .and_then(|catalog| catalog.with_inferred_byte_geometry(source))
            .map_err(Error::backend_source)?;
        Ok((plan, catalog))
    }

    pub(super) fn expert_shapes(
        &self,
    ) -> Result<[(&'static str, &'static str, [usize; 3]); 2], Error> {
        let gate_rows = self
            .intermediate_size
            .checked_mul(2)
            .ok_or_else(|| Error::backend("expert shape overflow"))?;
        Ok([
            (
                "gate_up_proj",
                "w13",
                [self.n_routed_experts, gate_rows, self.hidden_size],
            ),
            (
                "down_proj",
                "w2",
                [
                    self.n_routed_experts,
                    self.hidden_size,
                    self.intermediate_size,
                ],
            ),
        ])
    }

    pub(super) fn declare_expert_source(
        &self,
        catalog: &(impl ArtifactCatalog + ?Sized),
        layout: DecoderLayout,
    ) -> Result<Arc<ExpertSourceProjection>, Error> {
        let shapes = self.expert_shapes()?;
        let mut outputs = BTreeMap::new();
        for physical in 0..self.num_hidden_layers {
            for (part, projection, [_, rows, columns]) in shapes {
                let recipe = self.admit_expert_projection(
                    catalog, layout, physical, projection, rows, columns,
                )?;
                let key = self.expert_cache_name(physical, part);
                if self.expert_linear_format(layout, physical, projection)?
                    == oi_kit_inference_checkpoint::LinearFormat::NvFp4
                {
                    let [words, scales, global] = recipe
                        .packed_nvfp4_members(if projection == "w13" { 2 } else { 1 })
                        .map_err(Error::backend_source)?;
                    use crate::linear_format::standard_expert_companion_name as companion;
                    use oi_kit_inference_nn::LinearCompanionRole as Role;
                    outputs.insert(companion(&key, Role::Scale), scales);
                    outputs.insert(companion(&key, Role::GlobalScale), global);
                    outputs.insert(key, words);
                } else {
                    outputs.insert(key, recipe);
                }
            }
        }
        Ok(Arc::new(
            ExpertSourceProjection::new(catalog, outputs, self.arithmetic.expert_dtype())
                .map_err(Error::backend_source)?,
        ))
    }
}

impl crate::processor_plan::ArtifactArchitecturePlan {
    pub(crate) fn inkling2_expert_projection(
        &self,
        source: &(impl ArtifactCatalog + ?Sized),
    ) -> Result<Option<Arc<ExpertSourceProjection>>, Error> {
        self.inkling2_decoder_geometry()
            .map(|(text, layout)| text.declare_expert_source(source, layout))
            .transpose()
    }
}
