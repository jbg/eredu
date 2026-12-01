//! Header admission and exact prepared views for Inkling 2 SafeTensors.

use std::{
    collections::BTreeSet,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::Arc,
};

use oi_kit_inference_checkpoint::{
    prepared_cache::PreparedCheckpointCachePolicy,
    safetensors::{checkpoint_member_path, SafetensorsMetadataCatalog, SafetensorsShardError},
    schema::SafetensorsCheckpointPlan,
    store::{
        open_validated_safetensors_source, RestrictedCheckpointSource, SharedCheckpointSource,
        StoreError,
    },
    validation::{resolve_safetensors_plan, CheckpointValidation, ResolvedCheckpointPlan},
};

use super::{target_plan, CheckpointError, Config, Text, Vision};

/// Failure to admit or prepare one official SafeTensors source role.
#[derive(Debug, thiserror::Error)]
pub enum SafetensorsError {
    /// An admitted configuration file could not be opened.
    #[error("cannot open Inkling 2 metadata at {path:?}: {source}")]
    MetadataIo {
        /// Admitted metadata path.
        path: PathBuf,
        /// Filesystem error.
        #[source]
        source: std::io::Error,
    },
    /// A configuration or its quantization manifest was invalid.
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
    /// A declared member could not be admitted.
    #[error(transparent)]
    Shards(#[from] SafetensorsShardError),
    /// The exact catalog disagreed with the architecture's tensor constraints.
    #[error("Inkling 2 {role} checkpoint layout differs: {validation:?}")]
    Schema {
        /// Target or DSpark source role.
        role: &'static str,
        /// Tensor layout diagnostics.
        validation: CheckpointValidation,
    },
    /// The decoder component definition disagreed with the resolved layout.
    #[error(transparent)]
    Definition(#[from] oi_kit_inference_nn::Error),
    /// Retained source preparation failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

struct AdmittedSource {
    catalog: SafetensorsMetadataCatalog,
    plan: SafetensorsCheckpointPlan,
    resolution: ResolvedCheckpointPlan,
}

impl AdmittedSource {
    fn inspect(
        path: &Path,
        role: &'static str,
        plan: SafetensorsCheckpointPlan,
    ) -> Result<Self, SafetensorsError> {
        let catalog = SafetensorsMetadataCatalog::discover(path)?;
        let resolution = resolve_safetensors_plan(&catalog, &plan)
            .map_err(|validation| SafetensorsError::Schema { role, validation })?;
        Ok(Self {
            catalog,
            plan,
            resolution,
        })
    }

    fn prepare(
        self,
        max_cached_shards: usize,
        cache: Option<&PreparedCheckpointCachePolicy>,
    ) -> Result<SharedCheckpointSource, StoreError> {
        let tensors = self.catalog.tensors().clone();
        open_validated_safetensors_source(
            self.catalog.into_admitted_shards(),
            tensors,
            &self.plan,
            self.resolution,
            max_cached_shards,
            cache,
        )
    }
}

/// A validated local SafeTensors checkpoint with retained shard admissions.
pub struct AdmittedSafetensors {
    text: Text,
    vision: Vision,
    image_token_id: u32,
    target: AdmittedSource,
}

impl AdmittedSafetensors {
    /// Inspects configuration and tensor headers. A requested draft is admitted
    /// separately under the exact official sidecar role.
    pub fn inspect(root: &Path) -> Result<Self, SafetensorsError> {
        let mut config: Config = serde_json::from_reader(open_metadata(root, "config.json")?)
            .map_err(CheckpointError::from)?;
        let quantization = serde_json::from_reader(open_metadata(root, "hf_quant_config.json")?)
            .map_err(CheckpointError::from)?;
        let target = AdmittedSource::inspect(root, "target", target_plan(&config, quantization)?)?;
        config.resolve_decoder_arithmetic(&target.catalog)?;
        Ok(Self {
            text: config.text_config,
            vision: config.vision_config,
            image_token_id: config.image_token_id,
            target,
        })
    }

    /// Opens the exact admitted stores without acquiring tensor payloads.
    pub fn prepare(
        self,
        max_cached_shards: usize,
        cache: Option<&PreparedCheckpointCachePolicy>,
    ) -> Result<PreparedSafetensors, SafetensorsError> {
        let definition = super::component::safetensors_definition(&self.text, &self.target.plan)?;
        let (text, vision) = safetensors_source_keys(self.target.resolution.source_keys());
        let target = self.target.prepare(max_cached_shards, cache)?;
        let text_source = Arc::new(RestrictedCheckpointSource::including(
            target.clone(),
            "Inkling 2 text",
            text,
        )?);
        let vision_source = Arc::new(RestrictedCheckpointSource::including(
            target,
            "Inkling 2 vision",
            vision,
        )?);
        let experts = self.text.declare_expert_source(
            text_source.as_ref() as &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
            DecoderLayout::Safetensors,
        )?;
        Ok(PreparedSafetensors {
            decoder: PreparedDecoder {
                text: self.text,
                source: text_source,
                layout: DecoderLayout::Safetensors,
                definition,
                experts,
            },
            vision: self.vision,
            image_token_id: self.image_token_id,
            vision_source,
        })
    }
}

/// Prepared, role-restricted sources for materialization by neutral bindings.
pub struct PreparedSafetensors {
    decoder: PreparedDecoder,
    pub(super) vision: Vision,
    pub(super) image_token_id: u32,
    vision_source: SharedCheckpointSource,
}

impl PreparedSafetensors {
    /// Embedding, physical decoder blocks, and output projection.
    pub fn text_source(&self) -> &SharedCheckpointSource {
        self.decoder.source()
    }

    /// Prepared decoder using the family's shared text execution.
    pub const fn decoder(&self) -> &PreparedDecoder {
        &self.decoder
    }

    /// Image tower and image-to-language projection.
    pub fn vision_source(&self) -> &SharedCheckpointSource {
        &self.vision_source
    }
}

fn open_metadata(root: &Path, member: &str) -> Result<BufReader<File>, SafetensorsError> {
    let path = checkpoint_member_path(root, Path::new(member))?;
    File::open(&path)
        .map(BufReader::new)
        .map_err(|source| SafetensorsError::MetadataIo { path, source })
}

/// Physical parameter names and axes in an admitted checkpoint schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecoderLayout {
    Safetensors,
    Gguf,
}

impl DecoderLayout {
    pub(super) fn parameter_key<'a>(
        self,
        name: &'a str,
    ) -> Result<std::borrow::Cow<'a, str>, oi_kit_inference_nn::Error> {
        match self {
            Self::Safetensors => Ok(std::borrow::Cow::Borrowed(name)),
            Self::Gguf => Ok(std::borrow::Cow::Owned(super::gguf::decoder_key(name)?)),
        }
    }
}

/// Exact decoder geometry and weights with format-specific physical tensor binding.
pub struct PreparedDecoder {
    pub(super) text: Text,
    pub(super) source: SharedCheckpointSource,
    pub(super) layout: DecoderLayout,
    pub(super) definition: oi_kit_inference_runtime::ComponentDefinition,
    pub(super) experts: Arc<oi_kit_inference_checkpoint::expert::ExpertSourceProjection>,
}

impl PreparedDecoder {
    /// Canonical parameter ownership and logical state slots for this prepared decoder.
    pub const fn definition(&self) -> &oi_kit_inference_runtime::ComponentDefinition {
        &self.definition
    }

    /// Returns the underlying exact text source in its physical tensor namespace.
    pub fn source(&self) -> &SharedCheckpointSource {
        &self.source
    }
}

pub(crate) const DECODER_SOURCE_ROLE: &str = "inkling2_loop.decoder";
pub(crate) const EXPERT_SOURCE_ROLE: &str = "inkling2_loop.experts";

pub(crate) fn safetensors_source_keys(
    keys: &BTreeSet<String>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    keys.iter()
        .cloned()
        .partition(|name| name.starts_with("model.llm."))
}

impl crate::processor_plan::ArtifactArchitecturePlan {
    pub(crate) fn inkling2_decoder_geometry(&self) -> Option<(&Text, DecoderLayout)> {
        use crate::configuration::{GgufModelConfig, SafetensorsModelConfig};

        match (
            self.safetensors_architecture().map(|plan| plan.model()),
            self.gguf_plan().map(|plan| plan.model()),
        ) {
            (Some(SafetensorsModelConfig::Inkling2Loop(config)), _) => {
                Some((config.text(), DecoderLayout::Safetensors))
            }
            (_, Some(GgufModelConfig::Inkling2Loop(config))) => {
                Some((config.text(), DecoderLayout::Gguf))
            }
            _ => None,
        }
    }
}
