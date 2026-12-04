//! Canonical discovery and index validation for SafeTensors checkpoints.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use serde::{de::MapAccess, Deserialize, Deserializer};

use crate::{
    recipe::RecipeCatalog,
    store::{AdmittedShard, StoreError, TensorMetadata},
    validation::{CatalogTensorMetadata, SafetensorsCatalog},
};
use safetensors::tensor::{Metadata, TensorInfo};

pub(crate) const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Encoded SafeTensors header, including its eight-byte length prefix.
/// The full member length is supplied separately; no payload bytes are needed.
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    /// Relative member name, matching the index when present.
    pub member: String,
    /// Eight-byte length prefix followed by exactly the JSON header bytes.
    pub bytes: Vec<u8>,
    /// Full source object length, including payload.
    pub file_len: u64,
}

/// Structurally validated supplied headers, without filesystem admission.
#[derive(Debug, Clone)]
pub struct SafetensorsHeaderCatalog {
    tensors: BTreeMap<String, TensorMetadata>,
    offsets: BTreeMap<String, u64>,
}

impl SafetensorsHeaderCatalog {
    /// Validates header geometry, full lengths and exact index membership.
    /// A multi-member checkpoint requires its complete index. Source provenance
    /// and payload integrity are the caller's responsibility.
    pub fn from_headers(
        headers: &[SafetensorsHeader],
        index: Option<&[u8]>,
    ) -> Result<Self, SafetensorsShardError> {
        let index_path = Path::new("model.safetensors.index.json");
        let expected = index
            .map(|bytes| {
                serde_json::from_slice::<SafetensorsIndex>(bytes)
                    .map(|index| index.weight_map.0)
                    .map_err(|error| SafetensorsShardError::MalformedIndex {
                        path: index_path.into(),
                        message: error.to_string(),
                    })
            })
            .transpose()?;
        if headers.is_empty() || (expected.is_none() && headers.len() != 1) {
            return Err(malformed_shard(
                index_path,
                "a complete shard set and an index for multiple shards are required",
            ));
        }
        if let Some(expected) = &expected {
            if expected.is_empty() || expected.keys().any(String::is_empty) {
                return Err(malformed_shard(index_path, "empty index or tensor name"));
            }
            for member in expected.values() {
                validate_relative_shard_path(Path::new(member))?;
            }
        }
        let mut members = BTreeSet::new();
        let mut tensors = BTreeMap::new();
        let mut offsets = BTreeMap::new();
        for header in headers {
            let member = Path::new(&header.member);
            validate_relative_shard_path(member)?;
            if header.member.contains('\\') || !members.insert(header.member.as_str()) {
                return Err(malformed_shard(member, "invalid or duplicate shard member"));
            }
            let (payload_offset, metadata) =
                crate::store::supplied_safetensors_metadata(member, &header.bytes, header.file_len)
                    .map_err(|error| malformed_shard(member, error.to_string()))?;
            if payload_offset != header.bytes.len() {
                return Err(malformed_shard(
                    member,
                    "supply exactly the encoded header, without payload",
                ));
            }
            for (name, info) in metadata.tensors() {
                let offset = (payload_offset + info.data_offsets.0) as u64;
                if name.is_empty() || offsets.insert(name.clone(), offset).is_some() {
                    return Err(malformed_shard(member, "empty or duplicate tensor name"));
                }
                tensors.insert(
                    name.clone(),
                    TensorMetadata {
                        name,
                        logical_shape: info.shape.clone(),
                        physical_shape: info.shape.clone(),
                        stored_dtype: crate::store::stored_dtype_from_safetensors(info.dtype),
                        encoded_byte_len: (info.data_offsets.1 - info.data_offsets.0) as u64,
                        backing_shard: Some(member.into()),
                    },
                );
            }
        }
        if let Some(expected) = expected {
            let expected_members = expected
                .values()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            let index_matches =
                expected
                    .iter()
                    .zip(&tensors)
                    .all(|((key, member), (name, tensor))| {
                        key == name
                            && tensor
                                .backing_shard
                                .as_ref()
                                .is_some_and(|path| path.as_os_str() == member.as_str())
                    });
            if expected.len() != tensors.len() || members != expected_members || !index_matches {
                return Err(malformed_shard(
                    index_path,
                    "index does not exactly match supplied shard headers",
                ));
            }
        }
        Ok(Self { tensors, offsets })
    }

    /// Exact tensor metadata in deterministic order.
    pub fn tensors(&self) -> &BTreeMap<String, TensorMetadata> {
        &self.tensors
    }

    /// Absolute byte offset within the named source member.
    pub fn tensor_offset(&self, name: &str) -> Option<u64> {
        self.offsets.get(name).copied()
    }
}

impl SafetensorsCatalog for SafetensorsHeaderCatalog {
    fn keys(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
    fn metadata(&self, key: &str) -> Result<CatalogTensorMetadata, String> {
        let tensor = self
            .tensors
            .get(key)
            .ok_or_else(|| format!("missing tensor {key:?}"))?;
        Ok(CatalogTensorMetadata {
            shape: tensor.logical_shape.clone(),
            stored_dtype: tensor.stored_dtype.clone(),
        })
    }
}

/// One canonically resolved SafeTensors checkpoint shard set.
///
/// Discovery parses an optional Hugging Face index exactly once, requires its
/// tensor map to exactly match the referenced shard headers, and resolves every
/// payload beneath the checkpoint access roots. Snapshot payload symlinks may
/// target repository-local blobs or the enclosing model cache's shared `blobs`
/// directory. Other paths outside the checkpoint repository are rejected.
#[derive(Debug, Clone)]
pub struct SafetensorsShards(Arc<ShardCatalog>);

#[derive(Debug)]
struct ShardCatalog {
    payload_paths: Vec<PathBuf>,
    logical_payload_paths: BTreeMap<String, PathBuf>,
    tensor_locations: Option<Arc<BTreeMap<String, PathBuf>>>,
    admissions: BTreeMap<PathBuf, Arc<AdmittedShard>>,
    recipes: crate::recipe::RecipeInferenceCache,
}

impl SafetensorsShards {
    /// Discovers, admits, and validates a SafeTensors file or checkpoint directory.
    pub fn discover(path: impl AsRef<Path>) -> Result<Self, SafetensorsShardError> {
        let path = path.as_ref();
        let shards = Self::discover_catalog(path)?;
        shards.validate_headers(path)
    }

    fn validate_headers(self, path: &Path) -> Result<Self, SafetensorsShardError> {
        for payload in self.payload_paths() {
            self.admission(payload)
                .header(payload)
                .map_err(|error| match error {
                    StoreError::ContradictoryIndexMapping { .. }
                    | StoreError::UnindexedShardTensor { .. } => {
                        SafetensorsShardError::MalformedIndex {
                            path: path.join("model.safetensors.index.json"),
                            message: error.to_string(),
                        }
                    }
                    other => malformed_shard(payload, other.to_string()),
                })?;
        }
        Ok(self)
    }

    /// Builds an admitted tensor-to-shard catalog without reading payload headers.
    ///
    /// The neutral weight store uses this path so it can validate and buffer only
    /// shards requested by the caller. Public discovery remains strict.
    pub(crate) fn discover_catalog(path: impl AsRef<Path>) -> Result<Self, SafetensorsShardError> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::discover_directory(path, None);
        }
        let payload = canonicalize(path)?;
        Self::admit_single(payload)
    }

    fn admit_single(payload: PathBuf) -> Result<Self, SafetensorsShardError> {
        Self::admit(
            vec![payload.clone()],
            BTreeMap::from([("weights".into(), payload)]),
            None,
        )
    }

    fn discover_directory(
        root: &Path,
        selection: Option<&dyn Fn(&str) -> bool>,
    ) -> Result<Self, SafetensorsShardError> {
        let access_roots = checkpoint_access_roots(root)?;
        let index_path = root.join("model.safetensors.index.json");
        if !index_path.exists() {
            let payload = admit_payload(&root.join("model.safetensors"), &access_roots)?;
            return Self::admit_single(payload);
        }

        let raw =
            std::fs::read_to_string(&index_path).map_err(|error| io_error(&index_path, error))?;
        let index: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|error| SafetensorsShardError::MalformedIndex {
                path: index_path.clone(),
                message: error.to_string(),
            })?;
        if index.weight_map.0.is_empty() {
            return Err(SafetensorsShardError::MalformedIndex {
                path: index_path,
                message: "weight_map must not be empty".into(),
            });
        }

        // Validate the complete index syntax even when only some members are
        // selected. Omitted members grant no file-opening authority.
        for (tensor, relative) in &index.weight_map.0 {
            if tensor.is_empty() {
                return Err(SafetensorsShardError::MalformedIndex {
                    path: index_path.clone(),
                    message: "tensor names must not be empty".into(),
                });
            }
            validate_relative_shard_path(Path::new(relative))?;
        }
        let selected = selection.map(|predicate| {
            index
                .weight_map
                .0
                .iter()
                .filter(|(tensor, _)| predicate(tensor))
                .map(|(_, relative)| relative.clone())
                .collect::<BTreeSet<_>>()
        });
        if selected.as_ref().is_some_and(BTreeSet::is_empty) {
            return Err(SafetensorsShardError::EmptyTensorSelection);
        }
        let mut logical_payload_paths = selected
            .as_ref()
            .map(|members| {
                members
                    .iter()
                    .map(|relative| {
                        Ok((
                            relative.clone(),
                            admit_payload(&root.join(relative), &access_roots)?,
                        ))
                    })
                    .collect::<Result<BTreeMap<_, _>, SafetensorsShardError>>()
            })
            .transpose()?
            .unwrap_or_default();
        let selected_payloads = selected.as_ref().map(|_| {
            logical_payload_paths
                .values()
                .cloned()
                .collect::<BTreeSet<_>>()
        });

        let mut payload_paths = selected_payloads.clone().unwrap_or_default();
        let mut tensor_locations = BTreeMap::new();
        for (tensor, relative) in index.weight_map.0 {
            let payload = if let Some(payload) = logical_payload_paths.get(&relative) {
                PathBuf::clone(payload)
            } else if let Some(payloads) = &selected_payloads {
                // Preserve aliases of a retained physical blob. Canonicalizing
                // an omitted member neither opens it nor requires it to exist.
                let Some(payload) = root
                    .join(&relative)
                    .canonicalize()
                    .ok()
                    .filter(|path| payloads.contains(path))
                else {
                    continue;
                };
                logical_payload_paths.insert(relative, payload.clone());
                payload
            } else {
                let payload = admit_payload(&root.join(&relative), &access_roots)?;
                payload_paths.insert(payload.clone());
                logical_payload_paths.insert(relative, payload.clone());
                payload
            };
            tensor_locations.insert(tensor, payload);
        }
        Self::admit(
            payload_paths.into_iter().collect(),
            logical_payload_paths,
            Some(tensor_locations),
        )
    }

    fn admit(
        payload_paths: Vec<PathBuf>,
        logical_payload_paths: BTreeMap<String, PathBuf>,
        tensor_locations: Option<BTreeMap<String, PathBuf>>,
    ) -> Result<Self, SafetensorsShardError> {
        let mut expected = BTreeMap::<&Path, BTreeSet<String>>::new();
        if let Some(locations) = &tensor_locations {
            for (key, path) in locations {
                expected
                    .entry(path.as_path())
                    .or_default()
                    .insert(key.clone());
            }
        }
        let mut admissions = BTreeMap::new();
        for path in &payload_paths {
            let shard = AdmittedShard::new(path, expected.remove(path.as_path()))
                .map_err(|error| malformed_shard(path, error.to_string()))?;
            admissions.insert(path.clone(), Arc::new(shard));
        }
        Ok(Self(Arc::new(ShardCatalog {
            payload_paths,
            logical_payload_paths,
            tensor_locations: tensor_locations.map(Arc::new),
            admissions,
            recipes: Default::default(),
        })))
    }

    pub(crate) fn recipe_cache(&self) -> &crate::recipe::RecipeInferenceCache {
        &self.0.recipes
    }

    pub(crate) fn admission(&self, path: &Path) -> &Arc<AdmittedShard> {
        &self.0.admissions[path]
    }

    /// Returns the canonical, deterministically ordered payload paths.
    pub fn payload_paths(&self) -> &[PathBuf] {
        &self.0.payload_paths
    }

    /// Returns location-independent logical shard roles paired with admitted paths.
    ///
    /// Indexed artifacts retain the relative member names from the admitted
    /// index even when snapshot symlinks resolve outside the submitted
    /// directory. Direct artifacts use the stable semantic role `weights`.
    pub fn logical_payload_paths(&self) -> &BTreeMap<String, PathBuf> {
        &self.0.logical_payload_paths
    }

    /// Consumes the discovery result into canonical payload paths.
    pub fn into_payload_paths(self) -> Vec<PathBuf> {
        match Arc::try_unwrap(self.0) {
            Ok(catalog) => catalog.payload_paths,
            Err(shared) => shared.payload_paths.clone(),
        }
    }

    /// Returns indexed tensor-to-canonical-shard mappings.
    ///
    /// `None` denotes a direct file or an unindexed `model.safetensors` file.
    pub fn tensor_locations(&self) -> Option<&BTreeMap<String, PathBuf>> {
        self.0.tensor_locations.as_deref()
    }

    pub(crate) fn shared_tensor_locations(&self) -> Option<Arc<BTreeMap<String, PathBuf>>> {
        self.0.tensor_locations.clone()
    }
}

// Memoization is not part of the value's catalog identity.
impl PartialEq for SafetensorsShards {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.payload_paths == other.0.payload_paths
                && self.0.logical_payload_paths == other.0.logical_payload_paths
                && self.0.tensor_locations == other.0.tensor_locations)
    }
}
impl Eq for SafetensorsShards {}

/// Exact header-only metadata for one strictly admitted SafeTensors shard set.
///
/// Construction performs strict [`SafetensorsShards`] discovery and reads only
/// each shard's eight-byte header length and JSON header. Tensor payload bytes
/// are never read. The retained shard set can later be passed literally to
/// [`crate::store::SafetensorsWeightStore::open_admitted`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SafetensorsMetadataCatalog {
    shards: SafetensorsShards,
    tensors: BTreeMap<String, TensorMetadata>,
}

impl SafetensorsMetadataCatalog {
    /// Discovers an exact shard set and validates all tensor metadata from headers only.
    pub fn discover(path: impl AsRef<Path>) -> Result<Self, SafetensorsShardError> {
        Self::from_admitted(SafetensorsShards::discover(path)?)
    }

    /// Admits complete physical members touched by matching tensor names.
    ///
    /// An indexed directory may omit unrelated members. Every retained member's
    /// full header must still exactly match its original index assignments,
    /// including nonmatching tensors sharing that member. The returned catalog
    /// includes those tensors: consumers must declare restricted logical views
    /// separately. This is component-source admission, not a complete checkpoint
    /// proof. Ordinary [`Self::discover`] requires every indexed member.
    pub fn discover_members_matching(
        path: impl AsRef<Path>,
        predicate: impl Fn(&str) -> bool,
    ) -> Result<Self, SafetensorsShardError> {
        let path = path.as_ref();
        let shards = if path.is_dir() {
            SafetensorsShards::discover_directory(path, Some(&predicate))?.validate_headers(path)?
        } else {
            SafetensorsShards::discover(path)?
        };
        let catalog = Self::from_admitted(shards)?;
        if catalog.shards.tensor_locations().is_none()
            && !catalog.tensors.keys().any(|name| predicate(name))
        {
            return Err(SafetensorsShardError::EmptyTensorSelection);
        }
        Ok(catalog)
    }

    /// Builds a catalog using the retained shard admissions without rereading headers.
    pub fn from_admitted(shards: SafetensorsShards) -> Result<Self, SafetensorsShardError> {
        let mut tensors = BTreeMap::new();
        for shard in shards.payload_paths() {
            let header = shards
                .admission(shard)
                .header(shard)
                .map_err(|error| malformed_shard(shard, error.to_string()))?;
            for (name, metadata) in &header.tensors {
                if tensors.insert(name.clone(), metadata.clone()).is_some() {
                    return Err(malformed_shard(
                        shard,
                        format!("tensor {name:?} occurs in more than one admitted shard"),
                    ));
                }
            }
        }
        Ok(Self { shards, tensors })
    }

    /// Returns the absolute encoded byte offset retained during header admission.
    pub fn tensor_offset(&self, name: &str) -> Option<u64> {
        let tensor = self.tensors.get(name)?;
        let path = tensor.backing_shard.as_ref()?;
        let header = self.shards.admission(path).header(path).ok()?;
        Some((header.payload_offset + header.metadata.info(name)?.data_offsets.0) as u64)
    }

    /// Returns the strictly admitted shard set used to build this catalog.
    pub const fn shards(&self) -> &SafetensorsShards {
        &self.shards
    }

    /// Clones the admitted shards for deferred payload-store construction.
    pub fn admitted_shards(&self) -> SafetensorsShards {
        self.shards.clone()
    }

    /// Consumes the catalog into its admitted shards.
    pub fn into_admitted_shards(self) -> SafetensorsShards {
        self.shards
    }

    /// Returns exact tensor metadata in deterministic name order.
    pub const fn tensors(&self) -> &BTreeMap<String, TensorMetadata> {
        &self.tensors
    }

    /// Returns exact metadata for one admitted tensor.
    pub fn tensor(&self, name: &str) -> Option<&TensorMetadata> {
        self.tensors.get(name)
    }
}

impl SafetensorsCatalog for SafetensorsMetadataCatalog {
    fn keys(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    fn metadata(&self, key: &str) -> Result<CatalogTensorMetadata, String> {
        self.tensors
            .get(key)
            .map(|metadata| CatalogTensorMetadata {
                shape: metadata.logical_shape.clone(),
                stored_dtype: metadata.stored_dtype.clone(),
            })
            .ok_or_else(|| format!("unknown SafeTensors tensor {key:?}"))
    }
}

impl RecipeCatalog for SafetensorsMetadataCatalog {
    fn recipe_cache(&self) -> Option<&crate::recipe::RecipeInferenceCache> {
        Some(self.shards.recipe_cache())
    }

    fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        self.tensors
            .get(key)
            .cloned()
            .ok_or_else(|| StoreError::UnknownTensor { key: key.into() })
    }
}

/// Failure to discover and admit a SafeTensors checkpoint shard set.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum SafetensorsShardError {
    /// No tensor belongs to the explicitly selected component source.
    #[error("SafeTensors component selection matches no tensors")]
    EmptyTensorSelection,
    /// A checkpoint path or referenced payload does not exist.
    #[error("SafeTensors checkpoint shard does not exist: {path}", path = .path.display())]
    MissingShard {
        /// Missing checkpoint or payload path.
        path: PathBuf,
    },
    /// The checkpoint index could not be decoded or validated.
    #[error("malformed SafeTensors index {path}: {message}", path = .path.display())]
    MalformedIndex {
        /// Index path.
        path: PathBuf,
        /// Decoder or validation detail.
        message: String,
    },
    /// A referenced payload header could not be decoded for index validation.
    #[error("malformed SafeTensors shard {path}: {message}", path = .path.display())]
    MalformedShard {
        /// Invalid payload path.
        path: PathBuf,
        /// Decoder or validation detail.
        message: String,
    },
    /// A shard name is absolute, traversing, empty, or resolves outside the access root.
    #[error("unsafe SafeTensors shard path {path}", path = .path.display())]
    UnsafeShardPath {
        /// Rejected path.
        path: PathBuf,
    },
    /// Filesystem access failed.
    #[error("SafeTensors shard discovery failed for {path}: {message}", path = .path.display())]
    Io {
        /// Affected path.
        path: PathBuf,
        /// Stable failure detail.
        message: String,
    },
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: UniqueWeightMap,
}

#[derive(Debug)]
struct UniqueWeightMap(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for UniqueWeightMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueWeightMap;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a tensor-to-shard object with unique names")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some((key, shard)) = map.next_entry::<String, String>()? {
                    match values.entry(key) {
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            entry.insert(shard);
                        }
                        std::collections::btree_map::Entry::Occupied(entry) => {
                            return Err(serde::de::Error::custom(format!(
                                "duplicate tensor mapping for {:?}",
                                entry.key()
                            )));
                        }
                    }
                }
                Ok(UniqueWeightMap(values))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

#[derive(Debug)]
struct UniqueHeader {
    metadata: Option<HashMap<String, String>>,
    tensors: Vec<(String, TensorInfo)>,
}

impl<'de> Deserialize<'de> for UniqueHeader {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueHeader;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a SafeTensors header with unique tensor names")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                #[derive(Deserialize)]
                struct HeaderKey<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

                let mut seen = BTreeSet::new();
                let mut metadata = None;
                let mut tensors = Vec::new();
                while let Some(HeaderKey(key)) = map.next_key::<HeaderKey<'de>>()? {
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate SafeTensors header entry for {key:?}"
                        )));
                    }
                    if key == "__metadata__" {
                        metadata = map.next_value()?;
                    } else {
                        tensors.push((key.into_owned(), map.next_value::<TensorInfo>()?));
                    }
                }
                Ok(UniqueHeader { metadata, tensors })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// Decode JSON once, rejecting duplicate names before typed offset validation.
pub(crate) fn parse_header(bytes: &[u8]) -> Result<Metadata, serde_json::Error> {
    let mut header = serde_json::from_slice::<UniqueHeader>(bytes)?;
    header.tensors.sort_by_key(|(_, info)| info.data_offsets);
    Metadata::new(header.metadata, header.tensors).map_err(serde::de::Error::custom)
}

fn malformed_shard(path: &Path, message: impl Into<String>) -> SafetensorsShardError {
    SafetensorsShardError::MalformedShard {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn validate_relative_shard_path(path: &Path) -> Result<&Path, SafetensorsShardError> {
    if path.as_os_str().is_empty()
        || path.is_absolute()
        || path.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(SafetensorsShardError::UnsafeShardPath {
            path: path.to_path_buf(),
        });
    }
    Ok(path)
}

/// Resolves a relative checkpoint asset using the payload access-root policy.
/// Hugging Face snapshot assets may refer to repository or shared cache blobs.
/// This checks paths only and reads no asset contents.
pub fn checkpoint_member_path(
    root: &Path,
    member: &Path,
) -> Result<PathBuf, SafetensorsShardError> {
    validate_relative_shard_path(member)?;
    admit_payload(&root.join(member), &checkpoint_access_roots(root)?)
}

fn admit_payload(path: &Path, access_roots: &[PathBuf]) -> Result<PathBuf, SafetensorsShardError> {
    let canonical = canonicalize(path)?;
    if !access_roots.iter().any(|root| canonical.starts_with(root)) {
        return Err(SafetensorsShardError::UnsafeShardPath {
            path: path.to_path_buf(),
        });
    }
    Ok(canonical)
}

fn checkpoint_access_roots(path: &Path) -> Result<Vec<PathBuf>, SafetensorsShardError> {
    let canonical_root = canonicalize(path)?;
    let mut roots = vec![canonical_root.clone()];
    for revision in canonical_root.ancestors() {
        let Some(snapshots) = revision.parent() else {
            break;
        };
        if snapshots.file_name().and_then(|name| name.to_str()) != Some("snapshots") {
            continue;
        }
        let Some(repository_root) = snapshots.parent() else {
            continue;
        };
        let model_cache = repository_root
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("models--"));
        let repository_blobs = repository_root.join("blobs");
        if revision == canonical_root && repository_blobs.is_dir() {
            roots.push(repository_root.to_path_buf());
        } else if model_cache {
            roots.push(repository_blobs);
        }
        if model_cache {
            if let Some(cache_root) = repository_root.parent() {
                // Keep the blob roots lexical so a symlink at a blob directory
                // cannot authorize its destination.
                roots.push(cache_root.join("blobs"));
            }
        }
        if revision == canonical_root || model_cache {
            break;
        }
    }
    Ok(roots)
}

fn canonicalize(path: &Path) -> Result<PathBuf, SafetensorsShardError> {
    std::fs::canonicalize(path).map_err(|error| io_error(path, error))
}

fn io_error(path: &Path, error: std::io::Error) -> SafetensorsShardError {
    if error.kind() == std::io::ErrorKind::NotFound {
        SafetensorsShardError::MissingShard {
            path: path.to_path_buf(),
        }
    } else {
        SafetensorsShardError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::StoredDtype;
    use std::fs::File;
    use std::io::Write;

    use super::*;
    use safetensors::{tensor::serialize_to_file, tensor::TensorView, Dtype};

    use crate::store::{SafetensorsWeightStore, WeightStore};

    fn write_index(root: &Path, contents: &str) {
        std::fs::write(root.join("model.safetensors.index.json"), contents).unwrap();
    }

    fn write_shard(path: &Path, name: &str) {
        serialize_to_file(
            [(name, TensorView::new(Dtype::U8, vec![1], &[0]).unwrap())],
            None,
            path,
        )
        .unwrap();
    }

    fn write_component_member(path: &Path) {
        serialize_to_file(
            [
                (
                    "vision.weight",
                    TensorView::new(Dtype::U8, vec![1], &[7]).unwrap(),
                ),
                (
                    "decoder.shared",
                    TensorView::new(Dtype::U8, vec![1], &[9]).unwrap(),
                ),
            ],
            None,
            path,
        )
        .unwrap();
    }

    #[test]
    fn component_member_selection_retains_complete_headers_without_unrelated_payloads() {
        let root = tempfile::tempdir().unwrap();
        write_component_member(&root.path().join("mixed.safetensors"));
        write_index(
            root.path(),
            r#"{"weight_map":{"vision.weight":"mixed.safetensors","decoder.shared":"mixed.safetensors","audio.weight":"absent.safetensors"}}"#,
        );
        let catalog = SafetensorsMetadataCatalog::discover_members_matching(root.path(), |key| {
            key.starts_with("vision.")
        })
        .unwrap();
        assert_eq!(catalog.shards().payload_paths().len(), 1);
        assert_eq!(
            catalog
                .tensors()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["decoder.shared", "vision.weight"]
        );
        assert!(matches!(
            SafetensorsShards::discover(root.path()),
            Err(SafetensorsShardError::MissingShard { .. })
        ));
        std::fs::remove_file(root.path().join("model.safetensors.index.json")).unwrap();
        let store = SafetensorsWeightStore::open_admitted(catalog.admitted_shards(), 1).unwrap();
        assert_eq!(
            WeightStore::keys(&store),
            ["decoder.shared", "vision.weight"]
        );
    }

    #[test]
    fn component_member_selection_rejects_unindexed_corresident_tensors_and_missing_roles() {
        let root = tempfile::tempdir().unwrap();
        write_component_member(&root.path().join("mixed.safetensors"));
        write_index(
            root.path(),
            r#"{"weight_map":{"vision.weight":"mixed.safetensors","audio.weight":"absent.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsMetadataCatalog::discover_members_matching(root.path(), |key| key
                .starts_with("vision.")),
            Err(SafetensorsShardError::MalformedIndex { .. })
        ));
        assert!(matches!(
            SafetensorsMetadataCatalog::discover_members_matching(root.path(), |key| key
                .starts_with("audio.")),
            Err(SafetensorsShardError::MissingShard { .. })
        ));
        assert!(matches!(
            SafetensorsMetadataCatalog::discover_members_matching(root.path(), |key| key
                .starts_with("unknown.")),
            Err(SafetensorsShardError::EmptyTensorSelection)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn component_member_selection_preserves_canonical_payload_aliases() {
        let root = tempfile::tempdir().unwrap();
        write_component_member(&root.path().join("mixed.safetensors"));
        std::os::unix::fs::symlink("mixed.safetensors", root.path().join("alias.safetensors"))
            .unwrap();
        write_index(
            root.path(),
            r#"{"weight_map":{"vision.weight":"mixed.safetensors","decoder.shared":"alias.safetensors","audio.weight":"absent.safetensors"}}"#,
        );
        let catalog = SafetensorsMetadataCatalog::discover_members_matching(root.path(), |key| {
            key.starts_with("vision.")
        })
        .unwrap();
        assert_eq!(catalog.shards().payload_paths().len(), 1);
        assert_eq!(catalog.tensors().len(), 2);
        assert_eq!(
            catalog.shards().tensor_locations().unwrap()["vision.weight"],
            catalog.shards().tensor_locations().unwrap()["decoder.shared"]
        );
    }

    fn write_header_and_sparse_payload(path: &Path, header: serde_json::Value, payload_len: u64) {
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.set_len(8 + header.len() as u64 + payload_len).unwrap();
    }

    #[test]
    fn header_admission_rejects_duplicate_tensor_fields() {
        assert!(parse_header(
            br#"{"weight":{"dtype":"U8","dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#
        )
        .is_err());
        assert!(parse_header(
            br#"{"weight":{"dtype":"U8","shape":[1],"shape":[1],"data_offsets":[0,1]}}"#
        )
        .is_err());
    }

    #[test]
    fn metadata_catalog_reads_a_huge_sparse_shard_header_without_payload_materialization() {
        let root = tempfile::tempdir().unwrap();
        let shard = root.path().join("huge.safetensors");
        let payload_len = 8_u64 << 30;
        write_header_and_sparse_payload(
            &shard,
            serde_json::json!({
                "huge": {
                    "dtype": "U8",
                    "shape": [payload_len],
                    "data_offsets": [0, payload_len]
                }
            }),
            payload_len,
        );

        let catalog = SafetensorsMetadataCatalog::discover(&shard).unwrap();
        let metadata = catalog.tensor("huge").unwrap();
        assert_eq!(metadata.logical_shape, [payload_len as usize]);
        assert_eq!(metadata.physical_shape, [payload_len as usize]);
        assert_eq!(metadata.stored_dtype, StoredDtype::U8);
        assert_eq!(metadata.encoded_byte_len, payload_len);
        assert_eq!(
            metadata.backing_shard.as_deref(),
            Some(shard.canonicalize().unwrap().as_path())
        );
    }

    #[test]
    fn metadata_catalog_retains_exact_indexed_provenance_and_admitted_shards() {
        let root = tempfile::tempdir().unwrap();
        let left = root.path().join("left.safetensors");
        let right = root.path().join("right.safetensors");
        write_shard(&left, "left");
        write_shard(&right, "right");
        write_index(
            root.path(),
            r#"{"weight_map":{"right":"right.safetensors","left":"left.safetensors"}}"#,
        );

        let catalog = SafetensorsMetadataCatalog::discover(root.path()).unwrap();
        let admitted = SafetensorsShards::discover(root.path()).unwrap();
        assert_eq!(catalog.shards(), &admitted);
        assert_eq!(catalog.admitted_shards(), admitted);
        assert_eq!(
            catalog.tensor("left").unwrap().backing_shard.as_deref(),
            Some(left.canonicalize().unwrap().as_path())
        );
        assert_eq!(
            catalog.tensor("right").unwrap().backing_shard.as_deref(),
            Some(right.canonicalize().unwrap().as_path())
        );
        assert_eq!(
            SafetensorsCatalog::keys(&catalog),
            vec!["left".to_owned(), "right".to_owned()]
        );
        assert_eq!(
            SafetensorsCatalog::metadata(&catalog, "left").unwrap(),
            CatalogTensorMetadata {
                shape: vec![1],
                stored_dtype: StoredDtype::U8,
            }
        );
        assert_eq!(
            RecipeCatalog::tensor_metadata(&catalog, "right").unwrap(),
            catalog.tensor("right").unwrap().clone()
        );
        let store = SafetensorsWeightStore::open_admitted(catalog.admitted_shards(), 1).unwrap();
        assert_eq!(
            WeightStore::keys(&store),
            vec!["left".to_owned(), "right".to_owned()]
        );
    }

    #[test]
    fn metadata_catalog_rejects_invalid_offsets_and_file_lengths() {
        let root = tempfile::tempdir().unwrap();
        let offsets = root.path().join("offsets.safetensors");
        write_header_and_sparse_payload(
            &offsets,
            serde_json::json!({
                "bad": {
                    "dtype": "U8",
                    "shape": [1],
                    "data_offsets": [1, 2]
                }
            }),
            2,
        );
        assert!(matches!(
            SafetensorsMetadataCatalog::discover(&offsets),
            Err(SafetensorsShardError::MalformedShard { .. })
        ));

        let truncated = root.path().join("truncated.safetensors");
        write_header_and_sparse_payload(
            &truncated,
            serde_json::json!({
                "bad": {
                    "dtype": "U8",
                    "shape": [4],
                    "data_offsets": [0, 4]
                }
            }),
            3,
        );
        let error = SafetensorsMetadataCatalog::discover(&truncated).unwrap_err();
        assert!(matches!(
            error,
            SafetensorsShardError::MalformedShard { .. }
        ));
        assert!(error.to_string().contains("provides 3"));
    }

    #[test]
    fn metadata_catalog_rejects_duplicate_tensor_names_within_one_header() {
        let root = tempfile::tempdir().unwrap();
        let shard = root.path().join("duplicate.safetensors");
        let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut padded = header.to_vec();
        padded.resize(padded.len().next_multiple_of(8), b' ');
        let mut file = File::create(&shard).unwrap();
        file.write_all(&(padded.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&padded).unwrap();
        file.write_all(&[0]).unwrap();

        let error = SafetensorsMetadataCatalog::discover(&shard).unwrap_err();
        assert!(matches!(
            error,
            SafetensorsShardError::MalformedShard { .. }
        ));
        assert!(error.to_string().contains("duplicate SafeTensors header"));
    }

    #[test]
    fn indexed_discovery_is_unique_canonical_and_deterministic() {
        let root = tempfile::tempdir().unwrap();
        write_shard(&root.path().join("z.safetensors"), "z");
        write_shard(&root.path().join("a.safetensors"), "a");
        write_index(
            root.path(),
            r#"{"weight_map":{"z":"z.safetensors","a":"a.safetensors"}}"#,
        );

        let shards = SafetensorsShards::discover(root.path()).unwrap();
        assert_eq!(
            shards.payload_paths(),
            [
                root.path().join("a.safetensors").canonicalize().unwrap(),
                root.path().join("z.safetensors").canonicalize().unwrap(),
            ]
        );
        assert_eq!(
            shards.tensor_locations().unwrap()["a"],
            shards.payload_paths()[0]
        );
    }

    #[test]
    fn indexed_discovery_rejects_missing_misassigned_and_unindexed_tensors() {
        let missing = tempfile::tempdir().unwrap();
        write_shard(&missing.path().join("payload.safetensors"), "actual");
        write_index(
            missing.path(),
            r#"{"weight_map":{"claimed":"payload.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsShards::discover(missing.path()),
            Err(SafetensorsShardError::MalformedIndex { .. })
        ));

        let swapped = tempfile::tempdir().unwrap();
        write_shard(&swapped.path().join("a.safetensors"), "a");
        write_shard(&swapped.path().join("b.safetensors"), "b");
        write_index(
            swapped.path(),
            r#"{"weight_map":{"a":"b.safetensors","b":"a.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsShards::discover(swapped.path()),
            Err(SafetensorsShardError::MalformedIndex { .. })
        ));

        let unindexed = tempfile::tempdir().unwrap();
        let first = [0_u8];
        let second = [1_u8];
        serialize_to_file(
            [
                (
                    "declared",
                    TensorView::new(Dtype::U8, vec![1], &first).unwrap(),
                ),
                (
                    "extra",
                    TensorView::new(Dtype::U8, vec![1], &second).unwrap(),
                ),
            ],
            None,
            &unindexed.path().join("payload.safetensors"),
        )
        .unwrap();
        write_index(
            unindexed.path(),
            r#"{"weight_map":{"declared":"payload.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsShards::discover(unindexed.path()),
            Err(SafetensorsShardError::MalformedIndex { .. })
        ));
    }

    #[test]
    fn index_rejects_duplicates_empty_names_and_unsafe_paths() {
        for contents in [
            r#"{"weight_map":{"a":"one","a":"two"}}"#,
            r#"{"weight_map":{"":"one"}}"#,
            r#"{"weight_map":{}}"#,
        ] {
            let root = tempfile::tempdir().unwrap();
            write_index(root.path(), contents);
            assert!(matches!(
                SafetensorsShards::discover(root.path()),
                Err(SafetensorsShardError::MalformedIndex { .. })
            ));
        }
        for shard in ["", "../outside", "/absolute"] {
            let root = tempfile::tempdir().unwrap();
            write_index(
                root.path(),
                &serde_json::json!({"weight_map": {"a": shard}}).to_string(),
            );
            assert!(matches!(
                SafetensorsShards::discover(root.path()),
                Err(SafetensorsShardError::UnsafeShardPath { .. })
            ));
        }
    }

    #[test]
    fn discovery_rejects_missing_indexed_payloads() {
        let root = tempfile::tempdir().unwrap();
        write_index(
            root.path(),
            r#"{"weight_map":{"weight":"missing.safetensors"}}"#,
        );
        assert!(matches!(
            SafetensorsShards::discover(root.path()),
            Err(SafetensorsShardError::MissingShard { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn discovery_rejects_payload_symlinks_outside_the_access_root() {
        use std::os::unix::fs::symlink;

        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("checkpoint");
        std::fs::create_dir(&root).unwrap();
        let outside = parent.path().join("outside.safetensors");
        std::fs::write(&outside, []).unwrap();
        symlink(&outside, root.join("linked.safetensors")).unwrap();
        write_index(&root, r#"{"weight_map":{"weight":"linked.safetensors"}}"#);

        assert!(matches!(
            SafetensorsShards::discover(&root),
            Err(SafetensorsShardError::UnsafeShardPath { .. })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn discovery_accepts_snapshot_symlinks_into_repository_blobs() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let repository = cache.path().join("models--owner--model");
        let snapshot = repository.join("snapshots/revision");
        let blobs = repository.join("blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        let blob = blobs.join("payload");
        write_header_and_sparse_payload(
            &blob,
            serde_json::json!({"weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}),
            1,
        );
        symlink("../../blobs/payload", snapshot.join("model.safetensors")).unwrap();

        let shards = SafetensorsShards::discover(&snapshot).unwrap();
        assert_eq!(shards.payload_paths(), [blob.canonicalize().unwrap()]);
        assert_eq!(
            shards.logical_payload_paths(),
            &BTreeMap::from([("weights".into(), blob.canonicalize().unwrap())])
        );
    }

    #[cfg(unix)]
    #[test]
    fn discovery_accepts_indexed_snapshot_symlinks_into_shared_blobs() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let snapshot = cache.path().join("models--owner--model/snapshots/revision");
        let blobs = cache.path().join("blobs/92");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(&blobs).unwrap();
        let blob = blobs.join("92c258");
        write_shard(&blob, "weight");
        symlink(
            "../../../blobs/92/92c258",
            snapshot.join("part.safetensors"),
        )
        .unwrap();
        write_index(&snapshot, r#"{"weight_map":{"weight":"part.safetensors"}}"#);

        let shards = SafetensorsShards::discover(&snapshot).unwrap();
        assert_eq!(shards.payload_paths(), [blob.canonicalize().unwrap()]);
        assert_eq!(
            shards.logical_payload_paths(),
            &BTreeMap::from([("part.safetensors".into(), blob.canonicalize().unwrap())])
        );
    }

    #[cfg(unix)]
    #[test]
    fn discovery_rejects_snapshot_symlinks_outside_shared_blob_boundary() {
        use std::os::unix::fs::symlink;

        let cache = tempfile::tempdir().unwrap();
        let snapshot = cache.path().join("models--owner--model/snapshots/revision");
        let blobs = cache.path().join("blobs");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir(&blobs).unwrap();
        write_index(&snapshot, r#"{"weight_map":{"weight":"part.safetensors"}}"#);
        let member = snapshot.join("part.safetensors");
        let unrelated = cache.path().join("unrelated.safetensors");
        write_shard(&unrelated, "weight");
        let other_repository = cache.path().join("models--other--model");
        std::fs::create_dir(&other_repository).unwrap();
        let other_payload = other_repository.join("payload");
        write_shard(&other_payload, "weight");
        symlink(&unrelated, blobs.join("escaped")).unwrap();

        for target in [&unrelated, &other_payload, &blobs.join("escaped")] {
            symlink(target, &member).unwrap();
            assert!(matches!(
                SafetensorsShards::discover(&snapshot),
                Err(SafetensorsShardError::UnsafeShardPath { .. })
            ));
            std::fs::remove_file(&member).unwrap();
        }

        // Redirecting the shared directory itself cannot expand admission.
        std::fs::remove_file(blobs.join("escaped")).unwrap();
        std::fs::remove_dir(&blobs).unwrap();
        symlink(&other_repository, &blobs).unwrap();
        symlink("../../../blobs/payload", &member).unwrap();
        assert!(matches!(
            SafetensorsShards::discover(&snapshot),
            Err(SafetensorsShardError::UnsafeShardPath { .. })
        ));
    }
}

#[cfg(test)]
mod supplied_header_tests {
    use super::*;
    fn header(member: &str, name: &str) -> SafetensorsHeader {
        let json = serde_json::to_vec(
            &serde_json::json!({ name: {"dtype":"F16","shape":[32,2],"data_offsets":[0,128]} }),
        )
        .unwrap();
        let bytes = [
            (json.len() as u64).to_le_bytes().as_slice(),
            json.as_slice(),
        ]
        .concat();
        SafetensorsHeader {
            member: member.into(),
            file_len: bytes.len() as u64 + 128,
            bytes,
        }
    }
    #[test]
    fn supplied_catalog_rejects_incomplete_and_contradictory_metadata() {
        let headers = [header("a.safetensors", "a"), header("b.safetensors", "b")];
        let index = br#"{"weight_map":{"a":"a.safetensors","b":"b.safetensors"}}"#;
        let catalog = SafetensorsHeaderCatalog::from_headers(&headers, Some(index)).unwrap();
        assert_eq!(catalog.tensors().len(), 2);
        assert_eq!(catalog.tensors()["a"].encoded_byte_len, 128);
        assert!(SafetensorsHeaderCatalog::from_headers(&headers, None).is_err());
        assert!(SafetensorsHeaderCatalog::from_headers(&headers[..1], Some(index)).is_err());
        let mut invalid = headers.clone();
        invalid[0].file_len -= 1;
        assert!(SafetensorsHeaderCatalog::from_headers(&invalid, Some(index)).is_err());
        let mut invalid = headers.clone();
        invalid[0].bytes.truncate(8);
        assert!(SafetensorsHeaderCatalog::from_headers(&invalid, Some(index)).is_err());
        let mut invalid = headers.clone();
        invalid[1] = header("b.safetensors", "a");
        assert!(SafetensorsHeaderCatalog::from_headers(&invalid, Some(index)).is_err());
        let invalid = [header("../a.safetensors", "a")];
        assert!(SafetensorsHeaderCatalog::from_headers(&invalid, None).is_err());
        let duplicate_index = br#"{"weight_map":{"a":"a.safetensors","a":"b.safetensors"}}"#;
        assert!(SafetensorsHeaderCatalog::from_headers(&headers, Some(duplicate_index)).is_err());
        let overflow = [SafetensorsHeader {
            member: "a.safetensors".into(),
            bytes: u64::MAX.to_le_bytes().to_vec(),
            file_len: u64::MAX,
        }];
        assert!(SafetensorsHeaderCatalog::from_headers(&overflow, None).is_err());
    }
}
