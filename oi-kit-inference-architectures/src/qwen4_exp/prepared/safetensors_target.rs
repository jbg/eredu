//! Complete header admission followed by exact source binding and bounded literals.
use super::*;
use crate::qwen4_exp::mtp::{PredictionLimits, PredictionSpec};
use crate::routed_text::SelectedRoutedTextRealization;
use checkpoint::SafetensorsTableSourcePlan;
use oi_kit_inference_checkpoint::{
    schema::SafetensorsCheckpointPlan,
    validation::{CatalogTensorMetadata, ResolvedCheckpointPlan, SafetensorsCatalog},
};
use oi_kit_inference_core::cache::append_stream::AppendStreamBinding;
use oi_kit_inference_runtime::{ReplicatedTextPhysicalSource, SelectedRowLookupPlans};

/// Header-only target, prediction and vision contract. This value needs neither a
/// readable source nor backend resources. Source provenance becomes authoritative
/// at binding; the supplied source must match every admitted physical header.
#[derive(Debug, Clone)]
pub struct SafetensorsTargetPlan {
    declaration: Arc<crate::qwen4_exp::Declaration>,
    prediction: Option<SafetensorsPredictionPlan>,
    parameters: Arc<TargetParameters>,
    formats: ParameterFormats,
    banks: BTreeMap<String, Arc<ParameterBankRecipes>>,
    catalog: HeaderCatalog,
    checkpoint: SafetensorsCheckpointPlan,
    resolution: ResolvedCheckpointPlan,
    tables: BTreeMap<usize, SafetensorsTableSourcePlan>,
}

#[derive(Debug, Clone)]
pub(super) struct HeaderCatalog(pub(super) BTreeMap<String, CatalogTensorMetadata>);
impl SafetensorsCatalog for HeaderCatalog {
    fn keys(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
    fn metadata(&self, key: &str) -> Result<CatalogTensorMetadata, String> {
        self.0
            .get(key)
            .cloned()
            .ok_or_else(|| format!("missing admitted header {key}"))
    }
}
impl HeaderCatalog {
    pub(super) fn tensor_bytes(metadata: &CatalogTensorMetadata) -> Option<u64> {
        use oi_kit_inference_checkpoint::StoredDtype;
        let width = match metadata.stored_dtype {
            StoredDtype::I64 => 8u64,
            StoredDtype::F32 => 4,
            StoredDtype::BF16 | StoredDtype::F16 => 2,
            StoredDtype::F8E4M3 => 1,
            _ => return None,
        };
        metadata
            .shape
            .iter()
            .try_fold(width, |n, &axis| n.checked_mul(axis as u64))
    }
}
impl oi_kit_inference_checkpoint::recipe::RecipeCatalog for HeaderCatalog {
    fn tensor_metadata(
        &self,
        key: &str,
    ) -> Result<oi_kit_inference_checkpoint::store::TensorMetadata, StoreError> {
        let metadata = self
            .0
            .get(key)
            .ok_or_else(|| StoreError::UnknownTensor { key: key.into() })?;
        let bytes = Self::tensor_bytes(metadata)
            .ok_or_else(|| StoreError::PreparedCatalogMismatch { key: key.into() })?;
        Ok(oi_kit_inference_checkpoint::store::TensorMetadata {
            name: key.into(),
            logical_shape: metadata.shape.clone(),
            physical_shape: metadata.shape.clone(),
            stored_dtype: metadata.stored_dtype.clone(),
            encoded_byte_len: bytes,
            backing_shard: None,
        })
    }
}
impl SafetensorsTargetPlan {
    /// Projects the exact normalized input representation intent before any source access.
    /// The target and projector are selected jointly; the target-only entry rejects this intent.
    pub fn conditional_execution_plan_for_load(
        &self,
        request: &oi_kit_inference_runtime::NormalizedLoadRequest,
        element: oi_kit_inference_nn::TensorElementType,
        support: &impl oi_kit_inference_runtime::RowLookupMechanismSupport,
        vision: VisionPlan,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<ConditionalHeaderExecutionPlan, TargetLoadError> {
        let oi_kit_inference_runtime::MediaLoadRequest::Required(media) = request.media_execution()
        else {
            return Err(TargetLoadError::MissingMediaPolicy);
        };
        let target_request = request
            .clone()
            .with_media_execution(oi_kit_inference_runtime::MediaLoadRequest::Disabled);
        let target = self.execution_plan_for_load(&target_request, element, support, physical)?;
        Ok(target
            .with_vision(vision)?
            .with_load_processor(media.processor().clone(), media.processor_budget()))
    }

    /// Resolves the complete artifact before acquiring integer controls or scales.
    /// All later validation consumes this one immutable catalog snapshot.
    pub fn prepare<C: SafetensorsCatalog + ?Sized>(
        catalog: &C,
        declaration: Arc<crate::qwen4_exp::Declaration>,
        encoding: SafetensorsEncoding,
    ) -> Result<Self, PreparationError> {
        let config = declaration.configuration();
        let mut headers = BTreeMap::new();
        for key in catalog.keys() {
            let metadata = catalog.metadata(&key).map_err(PreparationError::Contract)?;
            if headers.insert(key.clone(), metadata).is_some() {
                return Err(PreparationError::Contract(format!(
                    "duplicate header {key}"
                )));
            }
        }
        let catalog = HeaderCatalog(headers);
        let tables = config
            .ngram
            .layers
            .iter()
            .map(|&layer| {
                Ok((
                    layer,
                    SafetensorsTableSourcePlan::prepare(&catalog, &config, layer)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>, PreparationError>>()?;
        let parameters = declaration.target_parameters.clone();
        let prediction_parameters = declaration.prediction_parameters.clone();
        let checkpoint = checkpoint::schema::safetensors_plan(
            &config,
            &encoding,
            &tables,
            &parameters,
            prediction_parameters.as_deref(),
        )
        .map_err(PreparationError::Contract)?;
        let resolution = resolve_safetensors_plan(&catalog, &checkpoint)
            .map_err(|error| PreparationError::Contract(format!("{error:?}")))?;
        let keys = resolution.source_keys().iter().cloned().collect::<Vec<_>>();
        let prediction = prediction_parameters
            .map(|parameters| {
                SafetensorsPredictionPlan::prepare_from_parameters(
                    &catalog,
                    config.clone(),
                    encoding.clone(),
                    parameters,
                )
            })
            .transpose()?;
        let target_keys = keys
            .iter()
            .filter(|key| !key.starts_with("mtp."))
            .cloned()
            .collect::<Vec<_>>();
        let (mut formats, mut banks) = safetensors_formats_and_banks(
            &catalog,
            &target_keys,
            &encoding,
            parameters
                .units
                .iter()
                .filter_map(|unit| unit.expert_bank()),
        )?;
        if let Some(prediction) = &prediction {
            formats.0.extend(prediction.formats.0.clone());
            formats.1.extend(prediction.formats.1.clone());
            banks.extend(prediction.banks.clone());
        }
        let parameters = Arc::new(super::execution::target_parameters_from_formats(
            &parameters,
            &formats,
        )?);
        Ok(Self {
            parameters,
            formats,
            banks,
            declaration,
            prediction,
            catalog,
            checkpoint,
            resolution,
            tables,
        })
    }

    /// Normalizes admitted layout, formats and recipes before execution policy.
    pub fn normalize(
        &self,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<TargetArtifactDeclaration, PreparationError> {
        self.declarations(physical, true)
    }
    fn declarations(
        &self,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
        exact: bool,
    ) -> Result<TargetArtifactDeclaration, PreparationError> {
        if exact
            && physical.keys().collect::<BTreeSet<_>>()
                != self.resolution.source_keys().iter().collect()
        {
            return Err(PreparationError::Contract(
                "physical declarations differ from admitted source set".into(),
            ));
        }
        for (key, entry) in &physical {
            let header = &self.catalog.0[key];
            if entry.catalog_key() != key
                || entry.source_encoding()
                    != &oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(
                        header.stored_dtype.clone(),
                    )
                || Some(entry.encoded_byte_len()) != HeaderCatalog::tensor_bytes(header)
            {
                return Err(PreparationError::Contract(format!(
                    "physical declaration differs from header {key}"
                )));
            }
        }
        let keys = self
            .resolution
            .source_keys()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        let formats = self.formats.clone();
        let banks = self.banks.clone();
        let mut static_recipes = recipes::parameter_recipes(
            keys.clone(),
            self.declaration.configuration(),
            ParameterScope::Static,
        )
        .map_err(PreparationError::Contract)?;
        static_recipes.retain(|name, _| {
            name.starts_with("model.embed_tokens.")
                || name.starts_with("model.hyper_connection_mixer.")
                || name.starts_with("lm_head.")
        });
        let unit_recipes = TargetInvocation::schedule(self.declaration.configuration())
            .map(|invocation| {
                recipes::parameter_recipes(
                    keys.clone(),
                    self.declaration.configuration(),
                    invocation.parameter_scope(),
                )
                .map_err(PreparationError::Contract)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let prediction = self
            .prediction
            .clone()
            .map(|prediction| {
                if exact {
                    prediction.with_physical(physical.clone())
                } else {
                    Ok(prediction)
                }
            })
            .transpose()?;
        let metadata = self
            .catalog
            .0
            .iter()
            .map(|(key, header)| {
                (
                    key.clone(),
                    oi_kit_inference_checkpoint::store::TensorMetadata {
                        name: key.clone(),
                        logical_shape: header.shape.clone(),
                        physical_shape: header.shape.clone(),
                        stored_dtype: header.stored_dtype.clone(),
                        encoded_byte_len: HeaderCatalog::tensor_bytes(header).unwrap_or_default(),
                        backing_shard: None,
                    },
                )
            })
            .collect();
        let declaration = self.parameters.clone();
        let parameters = if exact {
            super::requirements::target_parameters(
                &declaration,
                &self.catalog,
                &physical,
                &static_recipes,
                &unit_recipes,
                &banks,
            )?
        } else {
            Default::default()
        };
        let normalized = Arc::new(
            crate::artifact_preparation::NormalizedArtifactPreparation::from_parameters(
                metadata, physical, parameters,
            ),
        );
        Ok(TargetArtifactDeclaration {
            parameters: declaration,
            config: self.declaration.configuration().clone(),
            formats,
            normalized,
            binding_keys: self.resolution.source_keys().clone(),
            resolution: self.resolution.clone(),
            gguf_source: None,
            tables: self
                .tables
                .iter()
                .map(|(&layer, table)| Ok((layer, table.normalized()?)))
                .collect::<Result<_, checkpoint::NGramArtifactError>>()?,
            banks,
            static_recipes,
            unit_recipes,
            embedded_prediction: prediction,
            vision_reset: None,
        })
    }

    /// Exact schema, including alternate expert layouts and physical table shards.
    pub fn checkpoint(&self) -> &SafetensorsCheckpointPlan {
        &self.checkpoint
    }
    /// Admitted physical source set; binding cannot choose a different alias/layout.
    pub fn resolution(&self) -> &ResolvedCheckpointPlan {
        &self.resolution
    }
    /// Distinct family geometry retained by this admission.
    pub fn configuration(&self) -> &Config {
        self.declaration.configuration()
    }
    /// Source declaration retained from configuration through complete header admission.
    pub fn parameter_declaration(&self) -> &Arc<crate::qwen4_exp::Declaration> {
        &self.declaration
    }

    /// Declares the integrated tower from this admission's exact tensor headers.
    /// Physical identities come from the same artifact admission as target execution.
    pub fn vision_plan(
        &self,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<VisionPlan, PreparationError> {
        VisionPlan::safetensors(self.declaration.configuration(), &self.catalog, physical)
    }

    /// Derives executable geometry from headers without reading hash constants,
    /// scale values or weights. Literal binding remains a separate required stage.
    pub fn target_spec(&self, limits: TargetLimits) -> Result<TargetSpec, PreparationError> {
        self.target_spec_selected(limits, None)
    }
    pub(super) fn target_spec_selected(
        &self,
        limits: TargetLimits,
        selected: Option<&SelectedRoutedTextRealization>,
    ) -> Result<TargetSpec, PreparationError> {
        limits.validate_for_config(self.declaration.configuration())?;
        let mut rows = BTreeMap::new();
        for (ordinal, invocation) in
            TargetInvocation::schedule(self.declaration.configuration()).enumerate()
        {
            if let TargetInvocation::Lexical { layer } = invocation {
                let table = self.tables.get(&layer).ok_or_else(|| {
                    PreparationError::Contract("missing declared lexical table".into())
                })?;
                rows.insert(
                    layer,
                    table.lookup_spec(rows.len() + 1, ordinal, limits.element)?,
                );
            }
        }
        Ok(super::execution::target_spec_from_parameters(
            self.declaration.configuration().clone(),
            &rows,
            limits,
            &self.parameters,
            selected,
        )?)
    }

    /// Prediction geometry from admitted headers, without source acquisition.
    pub fn prediction_spec(
        &self,
        limits: PredictionLimits,
    ) -> Result<PredictionSpec, PreparationError> {
        self.prediction_parts(limits).map(|(spec, _, _)| spec)
    }

    fn prediction_parts(
        &self,
        limits: PredictionLimits,
    ) -> Result<
        (
            PredictionSpec,
            ParameterFormats,
            BTreeMap<String, Arc<ParameterBankRecipes>>,
        ),
        PreparationError,
    > {
        self.prediction
            .as_ref()
            .ok_or(PreparationError::MissingPrediction)?
            .parts(limits)
    }

    /// Declares compact row banks without readable sources. The returned contract
    /// can be selected once and passed to the bound target's execution plan.
    pub fn row_descriptors(
        &self,
        limits: TargetLimits,
        row_limits: RowLookupLimits,
        policy: ResidencyPolicy,
    ) -> Result<oi_kit_inference_runtime::RowLookupDescriptors, PreparationError> {
        let spec = self.target_spec(limits)?;
        if row_limits.requests < limits.lookup_rows {
            return Err(oi_kit_inference_runtime::RowLookupError::Budget {
                resource: "target lookup requests",
                required: limits.lookup_rows as u64,
                limit: row_limits.requests as u64,
            }
            .into());
        }
        let mut entries = Vec::new();
        for (ordinal, unit) in spec.units.iter().enumerate() {
            if let UnitSpec::Lexical { layer, .. } = unit {
                entries.push(self.tables[layer].row_descriptor(
                    entries.len() + 1,
                    ordinal,
                    limits.element,
                    row_limits,
                    policy,
                )?);
            }
        }
        Ok(oi_kit_inference_runtime::RowLookupDescriptors::new(
            entries,
            spec.units.len(),
        )?)
    }

    /// Projects bounded normalized load policy using headers alone, selecting row
    /// mechanisms before any source is bound. The exact request remains authoritative
    /// through subsequent ordinary mechanism selection and source binding.
    pub fn execution_plan_for_load(
        &self,
        request: &oi_kit_inference_runtime::NormalizedLoadRequest,
        element: oi_kit_inference_nn::TensorElementType,
        support: &impl oi_kit_inference_runtime::RowLookupMechanismSupport,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<TargetPreparationPlan, TargetLoadError> {
        self.normalize(physical)?
            .execution_plan_for_load(request, element, support)
    }

    /// Retains a normalized TP/PP request through source-free mechanism selection.
    pub fn partition_execution_plan_for_load(
        &self,
        request: &oi_kit_inference_runtime::NormalizedLoadRequest,
        element: oi_kit_inference_nn::TensorElementType,
        support: &impl oi_kit_inference_runtime::RowLookupMechanismSupport,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<TargetPartitionExecutionPlan, TargetLoadError> {
        let partition = super::partition_selection::load_partition_request(request)?;
        Ok(self
            .execution_plan_for_load(request, element, support, physical)?
            .partition(partition)?)
    }

    /// Authors complete target requirements using headers and exact physical
    /// provenance supplied by artifact admission. No readable source is accepted.
    pub fn execution_plan(
        &self,
        limits: TargetLimits,
        streams: Vec<AppendStreamBinding>,
        row_admission: SelectedRowLookupPlans,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<TargetPreparationPlan, PreparationError> {
        self.normalize(physical)?
            .execution_plan(limits, streams, row_admission)
    }

    /// Consumes header authority and pins exact metadata/provenance before reading
    /// bounded hash vectors and scalar scales. Accepts the complete admitted source
    /// or its already-resolved claimed view; it never opens an artifact.
    pub fn bind(
        self,
        source: SharedCheckpointSource,
        limits: TargetLimits,
    ) -> Result<PreparedTarget, PreparationError> {
        self.declarations(BTreeMap::new(), false)?
            .bind(source, limits)
    }
}
