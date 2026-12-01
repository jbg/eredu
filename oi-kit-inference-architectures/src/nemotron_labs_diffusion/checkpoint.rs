use oi_kit_inference_checkpoint::schema::{
    CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint, StoredDtypeConstraint,
};
use oi_kit_inference_checkpoint::StoredDtype;

use super::FamilyConfig;

/// Normalizes only the family's exact published shared-backbone namespaces.
pub fn canonical_parameter_name(source: &str) -> String {
    if let Some(rest) = source.strip_prefix("nemotron.gguf.pixtral.layers.") {
        if let Some((index, field)) = rest.split_once('.') {
            if index.parse::<usize>().is_ok() && matches!(field, "q_proj.weight" | "k_proj.weight")
            {
                return format!("model.vision_tower.transformer.layers.{index}.attention.{field}");
            }
        }
    }
    if let Some(name) = source.strip_prefix("base_model.model.encoder.layers.") {
        if let Some((layer, suffix)) = name.split_once(".self_attn.o_proj.") {
            if layer.parse::<usize>().is_ok() && matches!(suffix, "lora_A.weight" | "lora_B.weight")
            {
                return format!("draft_adapter.layers.{layer}.o_proj.{suffix}");
            }
        }
    }
    if let Some(name) = source.strip_prefix("language_model.model.") {
        return format!("model.{name}");
    }
    if let Some(name) = source.strip_prefix("language_model.diffusion_head.") {
        return format!("lm_head.{name}");
    }
    if let Some(name) = source.strip_prefix("encoder.") {
        format!("model.{name}")
    } else if let Some(name) = source.strip_prefix("diffusion_head.") {
        format!("lm_head.{name}")
    } else {
        source.to_owned()
    }
}

/// Projects exact source conversions through the family-owned declarations.
/// Physical layouts and dtype constraints remain explicit format extensions.
pub fn source_recipes(
    config: &FamilyConfig,
    source: &(impl oi_kit_inference_checkpoint::recipe::ArtifactCatalog + ?Sized),
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    source_recipes_for(config, source, |_| true)
}

fn source_recipes_for(
    config: &FamilyConfig,
    source: &(impl oi_kit_inference_checkpoint::recipe::ArtifactCatalog + ?Sized),
    owns: impl Fn(&str) -> bool,
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    let mut recipes = std::collections::BTreeMap::new();
    let mut names = std::collections::BTreeSet::new();
    let keys = source
        .source_keys()
        .into_iter()
        .filter(|key| owns(&canonical_parameter_name(key)))
        .collect::<Vec<_>>();
    let mut conversion_inputs = std::collections::BTreeSet::new();
    for key in &keys {
        if source
            .source_metadata(key)
            .map_err(|e| e.to_string())?
            .stored_dtype
            == StoredDtype::F8E4M3
        {
            let prefix = key
                .strip_suffix(".weight")
                .ok_or_else(|| "FP8 source is not a projection weight".to_owned())?;
            conversion_inputs.insert(format!("{prefix}.weight_scale"));
        }
    }
    for key in keys {
        // Scales are dependencies of DecodeTensorFp8, not independently
        // normalized outputs or additional resident parameter aliases.
        if conversion_inputs.contains(&key) {
            continue;
        }
        let canonical = canonical_parameter_name(&key);
        if !names.insert(canonical.clone()) {
            return Err(format!("ambiguous shared-backbone parameter {canonical}"));
        }
        if key.starts_with("nemotron.gguf.pixtral.layers.") && canonical != key {
            use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe as Recipe, RecipeDtype};
            use oi_kit_inference_nn::DeclareLogicalParameters;
            let vision = super::vision_gguf::companion_geometry(config)
                .map_err(|error| error.to_string())?;
            let (index, field) = super::vision_gguf::vision_pair(&canonical)
                .ok_or("unresolved Pixtral GGUF projection reference")?;
            let index = index.parse::<usize>().map_err(|error| error.to_string())?;
            if index >= vision.num_hidden_layers as usize {
                return Err(format!(
                    "Pixtral GGUF projection {canonical} is outside the declared tower"
                ));
            }
            let layer = vision
                .tower()
                .layer(index)
                .map_err(|error| error.to_string())?;
            let projection = match field {
                "q_proj" => &layer.attention.query,
                "k_proj" => &layer.attention.key,
                _ => return Err("unresolved Pixtral GGUF projection".into()),
            };
            let parameter = projection
                .logical_parameters()
                .map_err(|error| error.to_string())?
                .into_iter()
                .find(|p| p.parameter.id.as_str() == canonical)
                .ok_or("Pixtral source does not reference a declared projection")?;
            let metadata = source.source_metadata(&key).map_err(|e| e.to_string())?;
            if metadata.stored_dtype != StoredDtype::F16
                || metadata.logical_shape != parameter.shape
            {
                return Err(
                    "Pixtral GGUF Q/K differs from admitted half-head conversion geometry".into(),
                );
            }
            let recipe = Recipe::Reshape {
                input: Box::new(Recipe::Transpose {
                    input: Box::new(Recipe::Reshape {
                        input: Box::new(Recipe::Cast {
                            input: Box::new(Recipe::source(
                                &key,
                                oi_kit_inference_checkpoint::store::TensorSelection::Full,
                            )),
                            dtype: RecipeDtype::F32,
                        }),
                        shape: vec![
                            layer.attention.geometry.query_heads() as usize,
                            layer.attention.geometry.key_dimensions() as usize / 2,
                            2,
                            projection.input as usize,
                        ],
                    }),
                    axes: vec![0, 2, 1, 3],
                }),
                shape: parameter.shape,
            };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if source
            .source_metadata(&key)
            .map_err(|e| e.to_string())?
            .stored_dtype
            == StoredDtype::F8E4M3
        {
            let prefix = key
                .strip_suffix(".weight")
                .ok_or_else(|| "FP8 source is not a projection weight".to_owned())?;
            let recipe =
                oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::DecodeTensorFp8 {
                    weight: Box::new(
                        oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::source(
                            &key,
                            oi_kit_inference_checkpoint::store::TensorSelection::Full,
                        ),
                    ),
                    scale: Box::new(
                        oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::source(
                            format!("{prefix}.weight_scale"),
                            oi_kit_inference_checkpoint::store::TensorSelection::Full,
                        ),
                    ),
                };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if canonical != key {
            recipes.insert(
                canonical,
                oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::Source {
                    key,
                    selection: oi_kit_inference_checkpoint::store::TensorSelection::Full,
                },
            );
        }
    }
    Ok(recipes)
}

pub(crate) fn module_source_recipes<T: 'static, M: oi_kit_inference_nn::Parameterized<T>>(
    config: &FamilyConfig,
    module: &M,
    source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    struct Names(std::collections::BTreeSet<String>);
    impl<'a, T: 'a> oi_kit_inference_nn::ParameterVisitor<'a, T> for Names {
        fn visit(&mut self, metadata: oi_kit_inference_nn::ParameterMetadata, _: &'a T) {
            self.0.insert(metadata.id.to_string());
        }
    }
    let mut names = Names(std::collections::BTreeSet::new());
    module.visit_parameters(&mut names);
    source_recipes_for(config, source, |name| names.0.contains(name))
}

/// Complete text tensor geometry, including independently encoded affine companions.
pub fn safetensors_plan(config: &FamilyConfig) -> Result<SafetensorsCheckpointPlan, String> {
    let description = config
        .text_declaration()
        .parameter_description(config, crate::decoder::ParameterEncoding::Logical)
        .map_err(|error| error.to_string())?;
    let dense = crate::llama::checkpoint::safetensors_plan_from_parameters(
        description.groups().iter().flat_map(|g| g.members()),
    )
    .map_err(|error| error.to_string())?;
    let mut tensors = dense.common_tensors;
    if config.vision.is_some() {
        use oi_kit_inference_nn::DeclareLogicalParameters;
        let declaration =
            super::vision::specs::VisionSpec::new(config).map_err(|e| e.to_string())?;
        for parameter in declaration
            .logical_parameters()
            .map_err(|e| e.to_string())?
        {
            tensors.push(SafetensorsTensorConstraint::required(
                parameter.parameter.id.as_str(),
                parameter.shape,
                StoredDtypeConstraint::OneOf(vec![
                    StoredDtype::F32,
                    StoredDtype::F16,
                    StoredDtype::BF16,
                ]),
            ));
        }
    }
    if config.tensor_fp8() {
        let mut scales = Vec::new();
        for tensor in &mut tensors {
            if tensor.key.starts_with("model.layers.") && tensor.key.ends_with("_proj.weight") {
                tensor.dtype = StoredDtypeConstraint::Exact(StoredDtype::F8E4M3);
                let prefix = tensor
                    .key
                    .strip_suffix(".weight")
                    .expect("projection weight");
                let mut scale = SafetensorsTensorConstraint::required(
                    format!("{prefix}.weight_scale"),
                    vec![],
                    StoredDtypeConstraint::Exact(StoredDtype::F32),
                );
                // The bounded decode recipe consumes this admitted source
                // companion. It is not a separately bound model parameter.
                scale.role = oi_kit_inference_checkpoint::schema::TensorRole::RecipeInput;
                scales.push(scale);
            }
        }
        tensors.extend(scales);
    }
    for tensor in &mut tensors {
        let source = if let Some(name) = tensor.key.strip_prefix("model.") {
            Some(format!("encoder.{name}"))
        } else {
            tensor
                .key
                .strip_prefix("lm_head.")
                .map(|name| format!("diffusion_head.{name}"))
        };
        if let Some(source) = source {
            tensor.aliases.push(source);
        }
        if let Some(name) = tensor.key.strip_prefix("model.") {
            tensor.aliases.push(format!("language_model.model.{name}"));
        } else if let Some(name) = tensor.key.strip_prefix("lm_head.") {
            tensor
                .aliases
                .push(format!("language_model.diffusion_head.{name}"));
        }
    }
    let mut policy = CatalogPolicy::strict();
    policy.allowed_suffixes.push(".rotary_emb.inv_freq".into());
    SafetensorsCheckpointPlan::new(
        "Nemotron-Labs-Diffusion shared text SafeTensors",
        tensors,
        Vec::new(),
        policy,
    )
    .map_err(|error| error.to_string())
}
