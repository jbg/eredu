//! Backend-neutral model artifact inspection and preparation planning.
//!
//! Inspection parses configuration and checkpoint headers only. It never
//! materializes tensor payloads or creates a device/runtime object.

use crate::checkpoint::{TensorCatalog, TensorDescriptor, TensorDtype, TensorStorage};
pub use oi_kit_inference_checkpoint::artifact::ArtifactFile;
use oi_kit_inference_checkpoint::{
    artifact::{
        fingerprint_artifact_files, ArtifactFingerprintError, ArtifactFingerprintSource,
        ArtifactMemberFingerprint,
    },
    safetensors::SafetensorsShards,
    store::{SharedCheckpointSource, TensorMetadata},
    StoredDtype,
};
pub use oi_kit_inference_gguf::QuantizedTensorRepresentation;
use oi_kit_inference_gguf::{Checkpoint as GgufCheckpoint, GgmlType, MetadataValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Content-exact identity of one ordered logical artifact.
///
/// The representation is intentionally independent of filesystem location and
/// metadata. Its digest covers the identity domain, sorted logical file roles,
/// exact byte lengths, and exact file content.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct ArtifactIdentity([u8; 32]);

impl ArtifactIdentity {
    /// Returns the raw SHA-256 digest.
    pub const fn digest(self) -> [u8; 32] {
        self.0
    }
}

/// Lazily computed content identity, shared across source views and discovery calls.
/// File identities and metadata are recorded immediately; payloads are read only by `resolve`.
#[derive(Debug, Clone)]
pub struct DeferredArtifactIdentity(Arc<DeferredArtifactIdentityInner>);

#[derive(Debug)]
struct DeferredArtifactIdentityInner {
    source: Option<(String, ArtifactFingerprintSource)>,
    identity: std::sync::OnceLock<Result<ArtifactIdentity, Arc<ArtifactError>>>,
}

impl DeferredArtifactIdentity {
    /// Retains filesystem sources without hashing their payloads.
    pub fn filesystem(
        domain: impl Into<String>,
        files: impl IntoIterator<Item = ArtifactFile>,
    ) -> Result<Self, ArtifactError> {
        let domain = domain.into();
        if domain.is_empty() {
            return Err(ArtifactError::InvalidArtifactIdentity(
                "artifact identity domain is empty".into(),
            ));
        }
        Ok(Self(Arc::new(DeferredArtifactIdentityInner {
            source: Some((domain, ArtifactFingerprintSource::new(files)?)),
            identity: Default::default(),
        })))
    }

    /// Retains all admitted SafeTensors shards without reading their payloads.
    pub fn safetensors(
        domain: impl Into<String>,
        shards: &SafetensorsShards,
    ) -> Result<Self, ArtifactError> {
        Self::filesystem(
            domain,
            shards
                .logical_payload_paths()
                .iter()
                .map(|(role, path)| ArtifactFile::new(role, path)),
        )
    }

    /// Retains all admitted GGUF split members without reading their payloads.
    pub fn gguf(
        domain: impl Into<String>,
        checkpoint: &GgufCheckpoint,
    ) -> Result<Self, ArtifactError> {
        Self::filesystem(
            domain,
            checkpoint.shards().iter().map(|shard| {
                ArtifactFile::new(format!("split/{:05}", shard.split_no()), shard.path())
            }),
        )
    }

    /// Retains an identity already established by a caller or reference source.
    pub fn ready(identity: ArtifactIdentity) -> Self {
        Self(Arc::new(DeferredArtifactIdentityInner {
            source: None,
            identity: std::sync::OnceLock::from(Ok(identity)),
        }))
    }

    /// Computes the content hash on first demand, retaining successes and failures.
    pub fn resolve(&self) -> Result<ArtifactIdentity, Arc<ArtifactError>> {
        self.0
            .identity
            .get_or_init(|| {
                let (domain, source) = self
                    .0
                    .source
                    .as_ref()
                    .expect("unresolved identity retains sources");
                source
                    .fingerprint()
                    .map_err(ArtifactError::from)
                    .and_then(|members| {
                        fingerprint_artifact(
                            domain,
                            members.into_iter().map(ArtifactMemberIdentity::from),
                        )
                    })
                    .map_err(Arc::new)
            })
            .clone()
    }

    /// Whether a caller has already requested the content identity.
    pub fn is_resolved(&self) -> bool {
        self.0.identity.get().is_some()
    }
}

/// Opaque identity of one header-inspection admission instance.
///
/// Cloning or architecture-projecting an inspection preserves this token. Independently
/// inspecting even identical bytes creates a different token, allowing later cold-selection
/// handoffs to reject accidental cross-plan substitution without reading payload content.
#[derive(Clone)]
pub struct ArtifactAdmissionToken(Arc<()>);

impl ArtifactAdmissionToken {
    fn new() -> Self {
        Self(Arc::new(()))
    }

    /// Returns whether two values originated from the same admitted inspection instance.
    pub fn same_admission(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for ArtifactAdmissionToken {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ArtifactAdmissionToken(..)")
    }
}

impl std::fmt::Display for ArtifactIdentity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "sha256:{}", hex_digest(&self.0))
    }
}

impl std::fmt::Debug for ArtifactIdentity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, formatter)
    }
}

/// Exact in-memory identity facts for one logical artifact member.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ArtifactMemberIdentity {
    logical_role: String,
    length: u64,
    digest: [u8; 32],
}

impl ArtifactMemberIdentity {
    /// Creates one exact logical member identity.
    pub fn new(logical_role: impl Into<String>, length: u64, digest: [u8; 32]) -> Self {
        Self {
            logical_role: logical_role.into(),
            length,
            digest,
        }
    }

    /// Stable role used in the artifact layout.
    pub fn logical_role(&self) -> &str {
        &self.logical_role
    }

    /// Exact member byte length.
    pub const fn length(&self) -> u64 {
        self.length
    }

    /// Exact member content digest.
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }
}

impl From<ArtifactMemberFingerprint> for ArtifactMemberIdentity {
    fn from(member: ArtifactMemberFingerprint) -> Self {
        Self::new(member.logical_role(), member.length(), member.digest())
    }
}

/// Fingerprints exact content under one explicit semantic domain.
///
/// Input order is immaterial: logical roles are sorted canonically. Empty
/// domains, empty roles, empty artifacts, and duplicate roles are rejected.
pub fn fingerprint_artifact(
    domain: &str,
    members: impl IntoIterator<Item = ArtifactMemberIdentity>,
) -> Result<ArtifactIdentity, ArtifactError> {
    if domain.is_empty() {
        return Err(ArtifactError::InvalidArtifactIdentity(
            "artifact identity domain must not be empty".into(),
        ));
    }
    let mut members = members.into_iter().collect::<Vec<_>>();
    if members.is_empty() {
        return Err(ArtifactError::InvalidArtifactIdentity(
            "artifact identity requires at least one file".into(),
        ));
    }
    if members.iter().any(|member| member.logical_role.is_empty()) {
        return Err(ArtifactError::InvalidArtifactIdentity(
            "artifact member has an empty logical role".into(),
        ));
    }
    members.sort_unstable_by(|left, right| left.logical_role.cmp(&right.logical_role));
    if let Some(pair) = members
        .windows(2)
        .find(|pair| pair[0].logical_role == pair[1].logical_role)
    {
        return Err(ArtifactError::InvalidArtifactIdentity(format!(
            "duplicate artifact logical role {:?}",
            pair[0].logical_role
        )));
    }

    let mut hasher = sha2::Sha256::new();
    hash_identity_component(&mut hasher, b"oi-kit-inference-checkpoint-artifact-v2");
    hash_identity_component(&mut hasher, domain.as_bytes());
    use sha2::Digest as _;
    hasher.update((members.len() as u64).to_le_bytes());
    for member in members {
        hash_identity_component(&mut hasher, member.logical_role.as_bytes());
        hasher.update(member.length.to_le_bytes());
        hasher.update(member.digest);
    }
    Ok(ArtifactIdentity(hasher.finalize().into()))
}

/// Fingerprints filesystem members through checkpoint-owned stable I/O and
/// applies the canonical in-memory identity algorithm.
pub fn fingerprint_filesystem_artifact(
    domain: &str,
    files: impl IntoIterator<Item = ArtifactFile>,
) -> Result<ArtifactIdentity, ArtifactError> {
    fingerprint_artifact(
        domain,
        fingerprint_artifact_files(files)?
            .into_iter()
            .map(ArtifactMemberIdentity::from),
    )
}

/// Fingerprints the exact SafeTensors members admitted during inspection.
///
/// Member names come from the admitted index (or the submitted direct-file
/// name), so relocation of an otherwise identical artifact does not affect
/// the identity.
pub fn fingerprint_safetensors_artifact(
    domain: &str,
    shards: &SafetensorsShards,
) -> Result<ArtifactIdentity, ArtifactError> {
    fingerprint_filesystem_artifact(
        domain,
        shards
            .logical_payload_paths()
            .iter()
            .map(|(role, path)| ArtifactFile::new(role, path)),
    )
}

/// Fingerprints the exact GGUF split members admitted by the portable parser.
///
/// Logical roles derive solely from validated split numbers rather than
/// filenames or filesystem locations.
pub fn fingerprint_gguf_artifact(
    domain: &str,
    checkpoint: &GgufCheckpoint,
) -> Result<ArtifactIdentity, ArtifactError> {
    fingerprint_filesystem_artifact(
        domain,
        checkpoint
            .shards()
            .iter()
            .map(|shard| ArtifactFile::new(format!("split/{:05}", shard.split_no()), shard.path())),
    )
}

fn hash_identity_component(hasher: &mut sha2::Sha256, value: &[u8]) {
    use sha2::Digest as _;
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

fn hex_digest(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(DIGITS[usize::from(byte >> 4)] as char);
        output.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    output
}

/// Backend-neutral loader contract required by an inspected artifact.
///
/// Architecture registries select this protocol while resolving family identity.
/// Core uses it to route preparation without knowing any concrete model family.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoadingProtocol {
    /// Ordinary whole-model preparation followed by a model session.
    Model,
    /// Realtime multi-stream preparation followed by a realtime session.
    Realtime,
}

/// Artifact container selected during inspection.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArtifactFormat {
    /// Hugging Face SafeTensors directory.
    SafeTensors,
    /// Single-file or canonically sharded GGUF checkpoint.
    Gguf,
}

/// Resolved portable model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfiguration {
    /// Submitted outer `model_type` or GGUF architecture.
    declared_model_type: String,
    /// Nested text architecture selected for dispatch where applicable.
    effective_model_type: String,
    /// Open canonical family name supplied by the architecture registry.
    family: String,
    /// Neutral loader contract selected by the architecture registry.
    loading_protocol: LoadingProtocol,
    /// Raw JSON configuration for SafeTensors artifacts.
    #[serde(skip_serializing_if = "Option::is_none")]
    json: Option<Value>,
}

impl ModelConfiguration {
    /// Creates validated portable model-configuration facts.
    pub fn new(
        declared_model_type: impl Into<String>,
        effective_model_type: impl Into<String>,
        family: impl Into<String>,
        loading_protocol: LoadingProtocol,
        json: Option<Value>,
    ) -> Result<Self, ArtifactError> {
        let configuration = Self {
            declared_model_type: declared_model_type.into(),
            effective_model_type: effective_model_type.into(),
            family: family.into(),
            loading_protocol,
            json,
        };
        if [
            &configuration.declared_model_type,
            &configuration.effective_model_type,
            &configuration.family,
        ]
        .into_iter()
        .any(|value| value.trim().is_empty())
        {
            return Err(ArtifactError::InvalidArtifact(
                "model configuration identities must be non-empty".into(),
            ));
        }
        Ok(configuration)
    }

    /// Submitted outer model type or GGUF architecture.
    pub fn declared_model_type(&self) -> &str {
        &self.declared_model_type
    }

    /// Nested model type selected for architecture dispatch.
    pub fn effective_model_type(&self) -> &str {
        &self.effective_model_type
    }

    /// Open canonical architecture-family name.
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Neutral loading protocol selected by the architecture registry.
    pub const fn loading_protocol(&self) -> LoadingProtocol {
        self.loading_protocol
    }

    /// Raw SafeTensors JSON configuration, when present.
    pub const fn json(&self) -> Option<&Value> {
        self.json.as_ref()
    }
}

/// Portable configuration plus the architecture-owned plan produced while resolving it.
#[derive(Debug, Clone)]
pub struct ResolvedModelConfiguration<P> {
    /// Backend-neutral configuration facts used by core orchestration.
    configuration: ModelConfiguration,
    /// Typed architecture state proven valid by the resolver.
    architecture_plan: P,
}

impl<P> ResolvedModelConfiguration<P> {
    /// Couples one portable configuration with the exact plan derived from it.
    pub fn new(configuration: ModelConfiguration, architecture_plan: P) -> Self {
        Self {
            configuration,
            architecture_plan,
        }
    }

    /// Portable configuration facts used by neutral orchestration.
    pub const fn configuration(&self) -> &ModelConfiguration {
        &self.configuration
    }

    /// Architecture-owned plan derived from the exact configuration.
    pub const fn architecture_plan(&self) -> &P {
        &self.architecture_plan
    }

    /// Separates the portable facts from architecture-owned state.
    pub fn into_parts(self) -> (ModelConfiguration, P) {
        (self.configuration, self.architecture_plan)
    }
}

mod metadata;
pub use metadata::{
    inspect_artifact_metadata, ArtifactMetadata, CheckpointMetadata, GgufCompanionMetadata,
    GgufHeader, MetadataProvenance, SafetensorsHeader,
};

/// Architecture-owned resolver used by neutral artifact inspection.
///
/// Core owns the transport contract but deliberately does not recognize model
/// family aliases, GGUF architecture spellings, or nested configuration wrappers.
pub trait ModelConfigurationResolver {
    /// Architecture-owned state retained from artifact inspection through materialization.
    type ArtifactPlan: Clone + std::fmt::Debug;

    /// Resolves one Hugging Face `config.json` value to its canonical family.
    fn resolve_safetensors(
        &self,
        json: &Value,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError>;

    /// Resolves and structurally admits one GGUF architecture and checkpoint.
    fn resolve_gguf(
        &self,
        architecture: &str,
        checkpoint: &GgufCheckpoint,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError>;

    /// Declares the sibling artifacts required by one admitted GGUF architecture.
    fn gguf_companion_requirements(
        &self,
        architecture: &str,
        checkpoint: &GgufCheckpoint,
    ) -> Result<Vec<GgufCompanionRequirement>, ArtifactError>;

    /// Optional sidecar member names consumed by architecture planning.
    fn sidecar_names(&self, _plan: &Self::ArtifactPlan) -> &[&str] {
        &[]
    }

    /// Sidecars read beside a local GGUF primary during architecture admission.
    fn gguf_sidecar_names(&self, _plan: &Self::ArtifactPlan) -> &[&str] {
        &[]
    }

    /// Finalizes resolved architecture state against the inspected tensor catalog
    /// and exact sidecars selected by inspection.
    fn artifact_plan(
        &self,
        _sidecars: &BTreeMap<String, Vec<u8>>,
        _format: ArtifactFormat,
        _configuration: &ModelConfiguration,
        _tensors: &TensorCatalog,
        _validated_gguf: Option<&ValidatedGguf>,
        resolved_plan: Self::ArtifactPlan,
    ) -> Result<Self::ArtifactPlan, ArtifactError> {
        Ok(resolved_plan)
    }
}

/// Semantic identity of a separately stored companion, independent of encoding.
#[derive(Debug, Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum ArtifactCompanionRole {
    /// Independently selected image/video tower and language adapter.
    Vision,
    /// Independently selected waveform tower and perception projection.
    Audio,
    /// Media encoder and projection weights consumed with the decoder.
    MediaProjector,
    /// Architecture-declared role not covered by a common semantic variant.
    Named(String),
}

/// Encoding policy used to select among matching GGUF companions.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum GgufCompanionEncoding {
    /// Require a checkpoint whose tensor catalog contains no quantized weights.
    DenseRequired,
    /// Prefer a dense checkpoint, but admit one unambiguous quantized checkpoint.
    DensePreferred,
}

/// Architecture-declared filename and encoding policy for one GGUF companion.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct GgufCompanionRequirement {
    role: ArtifactCompanionRole,
    required: bool,
    filename_prefix: String,
    parent_search_depth: usize,
    encoding: GgufCompanionEncoding,
}

impl GgufCompanionRequirement {
    /// Creates one validated companion requirement.
    pub fn new(
        role: ArtifactCompanionRole,
        required: bool,
        filename_prefix: impl Into<String>,
        parent_search_depth: usize,
        encoding: GgufCompanionEncoding,
    ) -> Result<Self, ArtifactError> {
        let filename_prefix = filename_prefix.into();
        if filename_prefix.trim().is_empty()
            || matches!(&role, ArtifactCompanionRole::Named(name) if name.trim().is_empty())
        {
            return Err(ArtifactError::InvalidArtifact(
                "GGUF companion roles and filename prefixes must be non-empty".into(),
            ));
        }
        Ok(Self {
            role,
            required,
            filename_prefix,
            parent_search_depth,
            encoding,
        })
    }

    /// Semantic role of the resolved artifact.
    pub fn role(&self) -> &ArtifactCompanionRole {
        &self.role
    }
}

/// Parses an optional GGUF integer metadata value as lossless `u32` values.
pub fn gguf_u32_metadata_values(
    key: &str,
    value: Option<&MetadataValue>,
) -> Result<Vec<u32>, ArtifactError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    value.to_u32_vec().ok_or_else(|| {
        ArtifactError::InvalidArtifact(format!(
            "GGUF metadata key {key:?} must contain an integer or integer array whose values fit in u32"
        ))
    })
}

/// Selection of one architecture-declared companion source.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub enum CompanionSelection {
    /// Resolve an unambiguous companion using architecture discovery policy.
    #[default]
    Discover,
    /// Admit this exact file, without discovery or fallback.
    Explicit(PathBuf),
    /// Omit an optional companion; required roles reject this selection.
    Disabled,
}

/// Local primary artifact and its explicit inspection options.
#[derive(Debug, Clone)]
pub struct ArtifactSource {
    path: PathBuf,
    companions: BTreeMap<ArtifactCompanionRole, CompanionSelection>,
    gguf_representation: Option<QuantizedTensorRepresentation>,
}

impl ArtifactSource {
    /// Selects a primary checkpoint, discovering declared companions by default.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_owned(),
            companions: BTreeMap::new(),
            gguf_representation: None,
        }
    }

    /// Chooses a representation for quantized tensors in the primary GGUF.
    /// The architecture still validates the resulting parameter layout.
    pub fn with_gguf_tensor_representation(
        mut self,
        representation: QuantizedTensorRepresentation,
    ) -> Self {
        self.gguf_representation = Some(representation);
        self
    }

    /// Sets selection for one semantic companion role. `Discover` restores the
    /// architecture's default policy, including absence of undeclared roles.
    pub fn with_companion(
        mut self,
        role: ArtifactCompanionRole,
        selection: CompanionSelection,
    ) -> Self {
        if selection == CompanionSelection::Discover {
            self.companions.remove(&role);
        } else {
            self.companions.insert(role, selection);
        }
        self
    }

    /// Sets the media projector source before checkpoint admission.
    pub fn with_projector(self, selection: CompanionSelection) -> Self {
        self.with_companion(ArtifactCompanionRole::MediaProjector, selection)
    }

    /// Primary checkpoint path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Header-only artifact inspection result.
#[derive(Debug, Clone)]
pub struct ArtifactInspection<P = ()> {
    admission_token: ArtifactAdmissionToken,
    path: PathBuf,
    format: ArtifactFormat,
    configuration: ModelConfiguration,
    tensors: TensorCatalog,
    safetensors_shards: Option<SafetensorsShards>,
    validated_gguf: Option<ValidatedGguf>,
    architecture_plan: P,
    metadata_provenance: Option<MetadataProvenance>,
}

/// Portable GGUF facts admitted by core inspection.
///
/// Backends may enrich this result with runtime-specific compatibility checks,
/// but do not need to repeat the portable metadata and catalog validation.
#[derive(Debug, Clone)]
pub struct ValidatedGguf {
    checkpoint: GgufCheckpoint,
    requested_representation: Option<QuantizedTensorRepresentation>,
    companions: BTreeMap<ArtifactCompanionRole, ValidatedGgufCompanion>,
    sidecars: Arc<BTreeMap<String, Vec<u8>>>,
}

/// One exact sibling GGUF admitted during portable inspection.
#[derive(Debug, Clone)]
pub struct ValidatedGgufCompanion {
    path: PathBuf,
    checkpoint: GgufCheckpoint,
}

impl ValidatedGgufCompanion {
    /// Resolved companion path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Header-only checkpoint admitted by portable inspection.
    pub fn checkpoint(&self) -> &GgufCheckpoint {
        &self.checkpoint
    }
}

impl ValidatedGguf {
    /// Header-only checkpoint admitted by portable inspection.
    pub fn checkpoint(&self) -> &GgufCheckpoint {
        &self.checkpoint
    }

    /// Uniform representation explicitly requested at artifact inspection.
    pub const fn requested_representation(&self) -> Option<QuantizedTensorRepresentation> {
        self.requested_representation
    }

    /// Returns the resolved companion for one semantic role.
    pub fn companion(&self, role: &ArtifactCompanionRole) -> Option<&ValidatedGgufCompanion> {
        self.companions.get(role)
    }

    /// Returns every resolved companion in stable role order.
    pub fn companions(
        &self,
    ) -> impl Iterator<Item = (&ArtifactCompanionRole, &ValidatedGgufCompanion)> {
        self.companions.iter()
    }

    /// Consumes the admission proof into its exact primary and companion handles.
    pub fn into_parts(
        self,
    ) -> (
        GgufCheckpoint,
        BTreeMap<ArtifactCompanionRole, ValidatedGgufCompanion>,
    ) {
        (self.checkpoint, self.companions)
    }
}

impl<P> ArtifactInspection<P> {
    /// Opaque origin retained across clones and architecture-plan projections.
    pub fn admission_token(&self) -> ArtifactAdmissionToken {
        self.admission_token.clone()
    }
    /// Caller-supplied immutable source identity for metadata-only planning.
    /// Presence means this inspection carries no authority to load payloads.
    pub fn metadata_provenance(&self) -> Option<&MetadataProvenance> {
        self.metadata_provenance.as_ref()
    }

    /// Local artifact path or metadata source label; metadata labels are never opened.
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// Detected artifact format.
    pub const fn format(&self) -> ArtifactFormat {
        self.format
    }
    /// Resolved model configuration.
    pub fn configuration(&self) -> &ModelConfiguration {
        &self.configuration
    }
    /// Validated portable tensor catalog.
    pub fn tensors(&self) -> &TensorCatalog {
        &self.tensors
    }
    /// Exact canonical SafeTensors shard set admitted during inspection.
    pub fn safetensors_shards(&self) -> Option<&SafetensorsShards> {
        self.safetensors_shards.as_ref()
    }
    /// Validated portable GGUF result, when applicable.
    pub fn validated_gguf(&self) -> Option<&ValidatedGguf> {
        self.validated_gguf.as_ref()
    }
    /// Portable GGUF checkpoint handle, when applicable.
    pub fn gguf_checkpoint(&self) -> Option<&GgufCheckpoint> {
        self.validated_gguf().map(ValidatedGguf::checkpoint)
    }

    /// Readmits the primary GGUF layout with selected quantized tensors kept as
    /// encoded blocks. Uses the retained headers, sidecars and companion handles.
    pub fn with_encoded_gguf_tensors(
        mut self,
        names: Vec<String>,
        resolver: &impl ModelConfigurationResolver<ArtifactPlan = P>,
    ) -> Result<Self, ArtifactError> {
        if names.is_empty() {
            return Ok(self);
        }
        let validated = self.validated_gguf.take().ok_or_else(|| {
            ArtifactError::InvalidArtifact("encoded tensors require a GGUF inspection".into())
        })?;
        let checkpoint = validated
            .checkpoint
            .into_tensor_representation(names, QuantizedTensorRepresentation::Encoded)?;
        let name = checkpoint
            .metadata()
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .ok_or(ArtifactError::MissingGgufArchitecture)?;
        let (configuration, plan) = resolver.resolve_gguf(name, &checkpoint)?.into_parts();
        finish_gguf_inspection(
            &self.path,
            checkpoint,
            validated.companions,
            configuration,
            plan,
            validated.sidecars,
            resolver,
            self.metadata_provenance,
            validated.requested_representation,
        )
    }
    /// Architecture-owned state derived from the exact inspected artifact.
    pub fn architecture_plan(&self) -> &P {
        &self.architecture_plan
    }
    /// Mutably borrows architecture-owned state for facade-level enrichment.
    pub fn architecture_plan_mut(&mut self) -> &mut P {
        &mut self.architecture_plan
    }

    /// Replaces architecture-owned state without changing admitted artifact facts.
    ///
    /// Architecture registries use this only for typed additive projections
    /// whose original checkpoint admission remains authoritative.
    pub fn map_architecture_plan<Q>(self, map: impl FnOnce(P) -> Q) -> ArtifactInspection<Q> {
        ArtifactInspection {
            admission_token: self.admission_token,
            path: self.path,
            format: self.format,
            configuration: self.configuration,
            tensors: self.tensors,
            safetensors_shards: self.safetensors_shards,
            validated_gguf: self.validated_gguf,
            architecture_plan: map(self.architecture_plan),
            metadata_provenance: self.metadata_provenance,
        }
    }
}

/// Requested load-time weight transformation.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantizationRequest {
    /// Per-group affine integer quantization.
    Affine {
        /// Scalars per quantization group.
        group_size: u32,
        /// Packed bits per scalar.
        bits: u8,
    },
    /// Microscaling FP4 with E2M1 values and E8M0 scales.
    MxFp4,
}

/// Coarse backend-neutral weight residency request.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ResidencyRequest {
    /// Keep all owned weights resident.
    #[default]
    FullyResident,
    /// Keep a bounded layer window resident and stage remaining layers from host.
    LayerwiseHost,
    /// Stream bounded layer units from disk.
    DenseDiskStream,
    /// Manage independently addressable parameter banks beside ordinary units.
    AddressableParameterBanks,
}

/// Backend-neutral inputs to materialization-route selection.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PreparationPolicy {
    /// Optional requested load-time transformation.
    quantization: Option<QuantizationRequest>,
    /// Requested residency family.
    residency: ResidencyRequest,
    /// Exact parallel topology selected for materialization, when explicitly configured.
    topology: Option<crate::topology::ParallelTopology>,
    /// Capabilities required from the exact prepared session.
    required_session_capabilities: crate::backend::SessionCapabilities,
}

impl PreparationPolicy {
    /// Creates a portable preparation request with no optional session facilities.
    pub const fn new(
        quantization: Option<QuantizationRequest>,
        residency: ResidencyRequest,
    ) -> Self {
        Self {
            quantization,
            residency,
            topology: None,
            required_session_capabilities: crate::backend::SessionCapabilities::new(
                false, false, false,
            ),
        }
    }

    /// Returns the requested load-time transformation.
    pub const fn quantization(self) -> Option<QuantizationRequest> {
        self.quantization
    }
    /// Returns the requested residency family.
    pub const fn residency(self) -> ResidencyRequest {
        self.residency
    }
    /// Returns the requested semantic topology.
    pub const fn topology(self) -> Option<crate::topology::ParallelTopology> {
        self.topology
    }
    /// Returns the exact required session facilities.
    pub const fn required_session_capabilities(self) -> crate::backend::SessionCapabilities {
        self.required_session_capabilities
    }
    /// Returns a request with a selected semantic topology.
    pub const fn with_topology(mut self, topology: crate::topology::ParallelTopology) -> Self {
        self.topology = Some(topology);
        self
    }
    /// Returns a request with exact required session facilities.
    pub const fn with_required_session_capabilities(
        mut self,
        capabilities: crate::backend::SessionCapabilities,
    ) -> Self {
        self.required_session_capabilities = capabilities;
        self
    }

    /// Validates exact session requirements independently from device requirements.
    pub fn validate_session_capabilities(
        &self,
        available: &crate::backend::SessionCapabilities,
    ) -> Result<(), crate::backend::SessionCapabilityError> {
        self.required_session_capabilities.validate(available)
    }
}

/// Canonical materialization recipe selected by the core planner.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MaterializationRoute {
    /// Resident materialization, optionally with a load-time transform.
    Resident,
    /// Bounded ordinary-unit materialization.
    Layerwise,
    /// Independent addressable parameter-bank materialization.
    AddressableParameterBanks,
}

/// Fully inspected input supplied to one selected backend for materialization.
#[derive(Debug, Clone)]
pub struct ModelPreparationPlan<P = ()> {
    inspection: ArtifactInspection<P>,
    policy: PreparationPolicy,
    route: MaterializationRoute,
    admitted_session_capabilities: crate::backend::SessionCapabilities,
}

impl<P> ModelPreparationPlan<P> {
    /// Builds a plan directly from the exact admission retained by a neutral
    /// inspection/selection outcome.
    pub fn from_retained_admission(
        inspection: ArtifactInspection<P>,
        admission: crate::PreparationAdmission,
    ) -> Result<Self, ArtifactError> {
        if inspection.metadata_provenance.is_some() {
            return Err(ArtifactError::MetadataOnly);
        }
        if admission.request().format() != inspection.format() {
            return Err(ArtifactError::InvalidArtifact(
                "retained preparation admission has a different artifact format".into(),
            ));
        }
        Ok(Self {
            inspection,
            policy: admission.request().policy(),
            route: admission.route(),
            admitted_session_capabilities: admission.session_capabilities(),
        })
    }

    /// Header-only inspection owned by the plan.
    pub fn inspection(&self) -> &ArtifactInspection<P> {
        &self.inspection
    }
    /// Validated caller policy.
    pub const fn policy(&self) -> PreparationPolicy {
        self.policy
    }
    /// Canonical materialization route.
    pub const fn route(&self) -> MaterializationRoute {
        self.route
    }
    /// Exact session capabilities admitted before materialization.
    pub const fn admitted_session_capabilities(&self) -> crate::backend::SessionCapabilities {
        self.admitted_session_capabilities
    }

    /// Consumes the plan into the exact portable artifact admitted by inspection.
    ///
    /// Architecture state remains available through [`Self::inspection`] before
    /// this consuming operation. Policy and route are intentionally not repeated
    /// in a positional handoff: materializers must inspect those named properties
    /// before consuming the plan.
    pub fn into_artifact(self) -> ModelArtifact {
        match self.inspection.validated_gguf {
            Some(validated) => ModelArtifact::Gguf {
                path: self.inspection.path,
                configuration: self.inspection.configuration,
                tensors: self.inspection.tensors,
                validated,
            },
            None => ModelArtifact::SafeTensors {
                path: self.inspection.path,
                configuration: self.inspection.configuration,
                tensors: self.inspection.tensors,
                shards: self
                    .inspection
                    .safetensors_shards
                    .expect("SafeTensors inspection retains its admitted shard set"),
            },
        }
    }
}

/// Portable artifact payload consumed by a backend materializer.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ModelArtifact {
    /// SafeTensors directory and validated header catalog.
    SafeTensors {
        /// Model directory.
        path: PathBuf,
        /// Resolved configuration.
        configuration: ModelConfiguration,
        /// Header-only tensor catalog.
        tensors: TensorCatalog,
        /// Exact canonical shard set admitted during header inspection.
        shards: SafetensorsShards,
    },
    /// Validated GGUF checkpoint handle and metadata-derived configuration.
    Gguf {
        /// Submitted first-shard path.
        path: PathBuf,
        /// Resolved configuration.
        configuration: ModelConfiguration,
        /// Header-only tensor catalog.
        tensors: TensorCatalog,
        /// Portable admission proof containing the exact primary and companions.
        validated: ValidatedGguf,
    },
}

/// Opens an admitted SafeTensors artifact through the canonical prepared source.
///
/// The exact shard set comes from header-only inspection. This function does
/// not rediscover a directory or index, and it validates the current headers
/// against the retained portable catalog before applying the already admitted
/// checkpoint resolution. Tensor payloads remain unopened until a later
/// selected materialization requests a lease.
pub fn open_prepared_safetensors_artifact(
    tensors: &TensorCatalog,
    shards: SafetensorsShards,
    resolution: oi_kit_inference_checkpoint::validation::ResolvedCheckpointPlan,
    max_cached_shards: usize,
) -> Result<SharedCheckpointSource, ArtifactError> {
    let catalog = prepared_safetensors_metadata(tensors)?;
    oi_kit_inference_checkpoint::store::open_prepared_safetensors_source(
        shards,
        catalog,
        resolution,
        max_cached_shards,
        None,
    )
    .map_err(Into::into)
}

/// Projects an admitted portable catalog into exact SafeTensors source metadata.
/// This performs no file discovery, payload reads, or backend allocation.
pub fn prepared_safetensors_metadata(
    tensors: &TensorCatalog,
) -> Result<BTreeMap<String, TensorMetadata>, ArtifactError> {
    tensors
        .descriptors()
        .map(|tensor| {
            let storage = tensor.storage.as_ref().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!(
                    "prepared SafeTensors tensor {:?} has no storage provenance",
                    tensor.name
                ))
            })?;
            let stored_dtype = tensor_dtype_to_stored(&tensor.dtype);
            Ok((
                tensor.name.clone(),
                TensorMetadata {
                    name: tensor.name.clone(),
                    logical_shape: tensor.shape.clone(),
                    physical_shape: tensor.shape.clone(),
                    stored_dtype,
                    encoded_byte_len: storage.length,
                    backing_shard: Some(PathBuf::from(&storage.member)),
                },
            ))
        })
        .collect()
}

fn tensor_dtype_to_stored(dtype: &TensorDtype) -> StoredDtype {
    match dtype {
        TensorDtype::Bool => StoredDtype::Bool,
        TensorDtype::U8 => StoredDtype::U8,
        TensorDtype::I8 => StoredDtype::I8,
        TensorDtype::I16 => StoredDtype::I16,
        TensorDtype::U16 => StoredDtype::U16,
        TensorDtype::F16 => StoredDtype::F16,
        TensorDtype::Bf16 => StoredDtype::BF16,
        TensorDtype::I32 => StoredDtype::I32,
        TensorDtype::U32 => StoredDtype::U32,
        TensorDtype::F32 => StoredDtype::F32,
        TensorDtype::F64 => StoredDtype::F64,
        TensorDtype::I64 => StoredDtype::I64,
        TensorDtype::U64 => StoredDtype::U64,
        TensorDtype::Complex64 => StoredDtype::C64,
        TensorDtype::Encoded(name) => match name.as_str() {
            "F8_E4M3" => StoredDtype::F8E4M3,
            "F4" => StoredDtype::F4,
            "F8_E8M0" => StoredDtype::F8E8M0,
            "F8_E5M2" => StoredDtype::F8E5M2,
            _ => StoredDtype::Other(name.clone()),
        },
    }
}

/// Inspect a local artifact without loading tensor payloads.
pub fn inspect_artifact<R: ModelConfigurationResolver>(
    path: impl AsRef<Path>,
    resolver: &R,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    inspect_artifact_source(&ArtifactSource::new(path), resolver)
}

/// Admits an exact primary artifact and its companion-selection policy.
pub fn inspect_artifact_source<R: ModelConfigurationResolver>(
    source: &ArtifactSource,
    resolver: &R,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    let path = source.path();
    if is_gguf(path) {
        inspect_gguf(source, resolver)
    } else if path.is_dir() {
        if source.gguf_representation.is_some() {
            return Err(ArtifactError::InvalidArtifact(
                "SafeTensors checkpoints do not accept a GGUF tensor representation".into(),
            ));
        }
        if !source.companions.is_empty() {
            return Err(ArtifactError::InvalidArtifact(
                "SafeTensors checkpoints do not accept GGUF companion selections".into(),
            ));
        }
        inspect_safetensors(path, resolver)
    } else if !path.exists() {
        Err(ArtifactError::MissingArtifact(path.to_path_buf()))
    } else {
        Err(ArtifactError::UnsupportedContainer(path.to_path_buf()))
    }
}

/// Validate policy and select one backend-independent materialization route.
pub fn plan_model_preparation<P>(
    inspection: ArtifactInspection<P>,
    policy: PreparationPolicy,
    admitted_session_capabilities: crate::backend::SessionCapabilities,
) -> Result<ModelPreparationPlan<P>, ArtifactError> {
    if inspection.metadata_provenance.is_some() {
        return Err(ArtifactError::MetadataOnly);
    }
    let route = validate_preparation_policy(inspection.configuration.loading_protocol, policy)?;
    Ok(ModelPreparationPlan {
        inspection,
        policy,
        route,
        admitted_session_capabilities,
    })
}

/// Validate a preparation policy against resolved portable artifact facts.
pub fn validate_preparation_policy(
    protocol: LoadingProtocol,
    policy: PreparationPolicy,
) -> Result<MaterializationRoute, ArtifactError> {
    if protocol != LoadingProtocol::Model {
        return Err(ArtifactError::UnsupportedLoadingProtocol(protocol));
    }
    let route = match policy.residency {
        ResidencyRequest::FullyResident => MaterializationRoute::Resident,
        ResidencyRequest::LayerwiseHost | ResidencyRequest::DenseDiskStream => {
            MaterializationRoute::Layerwise
        }
        ResidencyRequest::AddressableParameterBanks => {
            MaterializationRoute::AddressableParameterBanks
        }
    };
    Ok(route)
}

fn inspect_gguf<R: ModelConfigurationResolver>(
    source: &ArtifactSource,
    resolver: &R,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    let path = source.path();
    let checkpoint = match source.gguf_representation {
        Some(representation) => {
            GgufCheckpoint::open_with_representation(path, Default::default(), representation)?
        }
        None => GgufCheckpoint::open(path)?,
    };
    let architecture_name = checkpoint
        .metadata()
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        .ok_or(ArtifactError::MissingGgufArchitecture)?;
    let (configuration, resolved_plan) = resolver
        .resolve_gguf(architecture_name, &checkpoint)?
        .into_parts();
    let requirements = resolver.gguf_companion_requirements(architecture_name, &checkpoint)?;
    let companions = resolve_selected_gguf_companions(source, &requirements)?;
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let sidecars = read_artifact_sidecars(directory, resolver.gguf_sidecar_names(&resolved_plan))?;
    finish_gguf_inspection(
        path,
        checkpoint,
        companions,
        configuration,
        resolved_plan,
        Arc::new(sidecars),
        resolver,
        None,
        source.gguf_representation,
    )
}

fn finish_gguf_inspection<R: ModelConfigurationResolver>(
    path: &Path,
    checkpoint: GgufCheckpoint,
    companions: BTreeMap<ArtifactCompanionRole, ValidatedGgufCompanion>,
    configuration: ModelConfiguration,
    resolved_plan: R::ArtifactPlan,
    sidecars: Arc<BTreeMap<String, Vec<u8>>>,
    resolver: &R,
    metadata_provenance: Option<MetadataProvenance>,
    requested_representation: Option<QuantizedTensorRepresentation>,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    validate_gguf_container(&checkpoint)?;
    let tensors = checkpoint
        .tensors()
        .map(|tensor| {
            let descriptor = tensor.descriptor();
            let shape = descriptor
                .dimensions
                .iter()
                .map(|&dimension| {
                    usize::try_from(dimension).map_err(|_| {
                        ArtifactError::InvalidArtifact(format!(
                            "GGUF tensor {:?} dimension {dimension} exceeds the host address space",
                            descriptor.name
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(TensorDescriptor {
                name: descriptor.name.clone(),
                shape,
                dtype: gguf_dtype(descriptor.ggml_type),
                storage: None,
            })
        })
        .collect::<Result<Vec<_>, ArtifactError>>()?;
    let tensors = TensorCatalog::new(tensors)?;
    let validated_gguf = ValidatedGguf {
        checkpoint,
        requested_representation,
        companions,
        sidecars,
    };
    let architecture_plan = resolver.artifact_plan(
        &validated_gguf.sidecars,
        ArtifactFormat::Gguf,
        &configuration,
        &tensors,
        Some(&validated_gguf),
        resolved_plan,
    )?;
    Ok(ArtifactInspection {
        admission_token: ArtifactAdmissionToken::new(),
        path: path.to_path_buf(),
        format: ArtifactFormat::Gguf,
        configuration,
        tensors,
        safetensors_shards: None,
        validated_gguf: Some(validated_gguf),
        architecture_plan,
        metadata_provenance,
    })
}

/// Resolves architecture-declared GGUF companions without materializing payloads.
pub fn resolve_gguf_companions(
    primary: &Path,
    requirements: &[GgufCompanionRequirement],
) -> Result<BTreeMap<ArtifactCompanionRole, ValidatedGgufCompanion>, ArtifactError> {
    resolve_selected_gguf_companions(&ArtifactSource::new(primary), requirements)
}

fn resolve_selected_gguf_companions(
    source: &ArtifactSource,
    requirements: &[GgufCompanionRequirement],
) -> Result<BTreeMap<ArtifactCompanionRole, ValidatedGgufCompanion>, ArtifactError> {
    let primary = source.path();
    for role in source.companions.keys() {
        if !requirements
            .iter()
            .any(|requirement| &requirement.role == role)
        {
            return Err(ArtifactError::UndeclaredGgufCompanion { role: role.clone() });
        }
    }
    let mut resolved = BTreeMap::new();
    let mut declared_roles = BTreeSet::new();
    for requirement in requirements {
        if !declared_roles.insert(requirement.role.clone()) {
            return Err(ArtifactError::InvalidArtifact(format!(
                "GGUF companion role {:?} was declared more than once",
                requirement.role
            )));
        }
        match source
            .companions
            .get(&requirement.role)
            .unwrap_or(&CompanionSelection::Discover)
        {
            CompanionSelection::Disabled => {
                if requirement.required {
                    return Err(ArtifactError::RequiredGgufCompanionDisabled {
                        role: requirement.role.clone(),
                    });
                }
                continue;
            }
            CompanionSelection::Explicit(path) => {
                let checkpoint = (|| -> Result<_, ArtifactError> {
                    if std::fs::canonicalize(path)? == std::fs::canonicalize(primary)? {
                        return Err(ArtifactError::InvalidArtifact(
                            "primary checkpoint cannot also be its own companion".into(),
                        ));
                    }
                    let checkpoint = GgufCheckpoint::open(path)?;
                    validate_companion_checkpoint(&checkpoint, requirement)?;
                    Ok(checkpoint)
                })()
                .map_err(|source| ArtifactError::InvalidGgufCompanion {
                    role: requirement.role.clone(),
                    path: path.clone(),
                    source: Box::new(source),
                })?;
                resolved.insert(
                    requirement.role.clone(),
                    ValidatedGgufCompanion {
                        path: path.clone(),
                        checkpoint,
                    },
                );
                continue;
            }
            CompanionSelection::Discover => {}
        }
        let mut directories = Vec::new();
        let mut directory = primary.parent().unwrap_or_else(|| Path::new("."));
        directories.push(directory.to_path_buf());
        for _ in 0..requirement.parent_search_depth {
            let Some(parent) = directory.parent() else {
                break;
            };
            if parent == directory {
                break;
            }
            directories.push(parent.to_path_buf());
            directory = parent;
        }
        let mut candidates = Vec::new();
        for directory in &directories {
            let candidate_start = candidates.len();
            for entry in std::fs::read_dir(directory)? {
                let path = entry?.path();
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default();
                if path != primary
                    && path.is_file()
                    && name
                        .get(..requirement.filename_prefix.len())
                        .is_some_and(|prefix| {
                            prefix.eq_ignore_ascii_case(&requirement.filename_prefix)
                        })
                    && is_gguf(&path)
                {
                    let checkpoint = GgufCheckpoint::open(&path)?;
                    if checkpoint.physical_tensor_count() == 0 {
                        return Err(ArtifactError::InvalidArtifact(format!(
                            "GGUF companion {} contains no tensors",
                            path.display()
                        )));
                    }
                    let dense = checkpoint.tensors().all(|tensor| {
                        matches!(
                            tensor.descriptor().ggml_type,
                            oi_kit_inference_gguf::GgmlType::F32
                                | oi_kit_inference_gguf::GgmlType::F16
                                | oi_kit_inference_gguf::GgmlType::Bf16
                        )
                    });
                    candidates.push((path, checkpoint, dense));
                }
            }
            if candidates.len() != candidate_start {
                break;
            }
        }
        candidates.sort_by(|left, right| left.0.cmp(&right.0));
        candidates.dedup_by(|left, right| left.0 == right.0);
        let dense = candidates
            .iter()
            .filter(|candidate| candidate.2)
            .collect::<Vec<_>>();
        let selected = match requirement.encoding {
            GgufCompanionEncoding::DenseRequired => match dense.as_slice() {
                [candidate] => Some(*candidate),
                [] if candidates.is_empty() => None,
                [] => {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "GGUF companion {:?} requires dense F32, F16, or BF16 tensors, but all {} matching candidates are quantized",
                        requirement.role,
                        candidates.len()
                    )))
                }
                _ => return Err(ambiguous_companion(requirement, &directories, dense.len())),
            },
            GgufCompanionEncoding::DensePreferred => match dense.as_slice() {
                [candidate] => Some(*candidate),
                [] => match candidates.as_slice() {
                    [candidate] => Some(candidate),
                    [] => None,
                    _ => {
                        return Err(ambiguous_companion(
                            requirement,
                            &directories,
                            candidates.len(),
                        ))
                    }
                },
                _ => return Err(ambiguous_companion(requirement, &directories, dense.len())),
            },
        };
        match selected {
            Some((path, checkpoint, _)) => {
                validate_companion_checkpoint(checkpoint, requirement)?;
                resolved.insert(
                    requirement.role.clone(),
                    ValidatedGgufCompanion {
                        path: path.clone(),
                        checkpoint: checkpoint.clone(),
                    },
                );
            }
            None if requirement.required => {
                return Err(ArtifactError::MissingRequiredGgufCompanion {
                    role: requirement.role.clone(),
                    filename_prefix: requirement.filename_prefix.clone(),
                    searched_directories: directories,
                })
            }
            None => {}
        }
    }
    Ok(resolved)
}

fn validate_companion_checkpoint(
    checkpoint: &GgufCheckpoint,
    requirement: &GgufCompanionRequirement,
) -> Result<(), ArtifactError> {
    validate_gguf_container(checkpoint)?;
    if requirement.encoding == GgufCompanionEncoding::DenseRequired
        && checkpoint.tensors().any(|tensor| {
            !matches!(
                tensor.descriptor().ggml_type,
                GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16
            )
        })
    {
        return Err(ArtifactError::InvalidArtifact(format!(
            "GGUF companion {:?} requires dense tensors",
            requirement.role
        )));
    }
    Ok(())
}

fn ambiguous_companion(
    requirement: &GgufCompanionRequirement,
    directories: &[PathBuf],
    candidates: usize,
) -> ArtifactError {
    ArtifactError::InvalidArtifact(format!(
        "GGUF companion {:?} is ambiguous: found {candidates} preferred candidates in {}",
        requirement.role,
        display_directories(directories)
    ))
}

fn display_directories(directories: &[PathBuf]) -> String {
    directories
        .iter()
        .map(|directory| directory.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn validate_gguf_container(checkpoint: &GgufCheckpoint) -> Result<(), ArtifactError> {
    if checkpoint.physical_tensor_count() == 0 {
        return Err(ArtifactError::InvalidArtifact(
            "GGUF model checkpoint contains no tensors".into(),
        ));
    }
    Ok(())
}

fn inspect_safetensors<R: ModelConfigurationResolver>(
    path: &Path,
    resolver: &R,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    let config_path = path.join("config.json");
    let json: Value = serde_json::from_reader(File::open(&config_path)?)?;
    let (configuration, resolved_plan) = resolver.resolve_safetensors(&json)?.into_parts();
    let catalog =
        oi_kit_inference_checkpoint::safetensors::SafetensorsMetadataCatalog::discover(path)?;
    let shards = catalog.admitted_shards();
    let tensors =
        safetensors_tensor_catalog(catalog.tensors(), |name| catalog.tensor_offset(name))?;
    let sidecars = read_artifact_sidecars(path, resolver.sidecar_names(&resolved_plan))?;
    finish_safetensors_inspection(
        path,
        configuration,
        resolved_plan,
        tensors,
        Some(shards),
        &sidecars,
        resolver,
        None,
    )
}

fn read_artifact_sidecars(
    path: &Path,
    names: &[&str],
) -> Result<BTreeMap<String, Vec<u8>>, ArtifactError> {
    let mut sidecars = BTreeMap::new();
    for name in names {
        match std::fs::read(path.join(name)) {
            Ok(bytes) => {
                sidecars.insert((*name).to_owned(), bytes);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(sidecars)
}

/// Projects a validated SafeTensors header catalog into portable tensor descriptors.
pub fn safetensors_tensor_catalog(
    metadata: &BTreeMap<String, TensorMetadata>,
    offset: impl Fn(&str) -> Option<u64>,
) -> Result<TensorCatalog, ArtifactError> {
    TensorCatalog::new(metadata.values().map(|tensor| {
        TensorDescriptor {
            name: tensor.name.clone(),
            shape: tensor.logical_shape.clone(),
            dtype: stored_to_tensor_dtype(&tensor.stored_dtype),
            storage: Some(TensorStorage {
                member: tensor
                    .backing_shard
                    .as_ref()
                    .expect("validated member")
                    .display()
                    .to_string(),
                offset: offset(&tensor.name).expect("validated offset"),
                length: tensor.encoded_byte_len,
            }),
        }
    }))
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
fn finish_safetensors_inspection<R: ModelConfigurationResolver>(
    path: &Path,
    configuration: ModelConfiguration,
    resolved_plan: R::ArtifactPlan,
    tensors: TensorCatalog,
    shards: Option<SafetensorsShards>,
    sidecars: &BTreeMap<String, Vec<u8>>,
    resolver: &R,
    metadata_provenance: Option<MetadataProvenance>,
) -> Result<ArtifactInspection<R::ArtifactPlan>, ArtifactError> {
    if tensors.is_empty() {
        return Err(ArtifactError::InvalidArtifact(
            "SafeTensors checkpoint contains no tensors".into(),
        ));
    }
    let architecture_plan = resolver.artifact_plan(
        sidecars,
        ArtifactFormat::SafeTensors,
        &configuration,
        &tensors,
        None,
        resolved_plan,
    )?;
    Ok(ArtifactInspection {
        admission_token: ArtifactAdmissionToken::new(),
        path: path.to_path_buf(),
        format: ArtifactFormat::SafeTensors,
        configuration,
        tensors,
        safetensors_shards: shards,
        validated_gguf: None,
        architecture_plan,
        metadata_provenance,
    })
}

/// Converts a stored scalar to its portable tensor dtype.
pub fn stored_to_tensor_dtype(dtype: &StoredDtype) -> TensorDtype {
    match dtype {
        StoredDtype::Bool => TensorDtype::Bool,
        StoredDtype::U8 => TensorDtype::U8,
        StoredDtype::I8 => TensorDtype::I8,
        StoredDtype::I16 => TensorDtype::I16,
        StoredDtype::U16 => TensorDtype::U16,
        StoredDtype::F16 => TensorDtype::F16,
        StoredDtype::BF16 => TensorDtype::Bf16,
        StoredDtype::I32 => TensorDtype::I32,
        StoredDtype::U32 => TensorDtype::U32,
        StoredDtype::F32 => TensorDtype::F32,
        StoredDtype::F64 => TensorDtype::F64,
        StoredDtype::I64 => TensorDtype::I64,
        StoredDtype::U64 => TensorDtype::U64,
        StoredDtype::C64 => TensorDtype::Complex64,
        StoredDtype::F8E4M3 => TensorDtype::Encoded("F8_E4M3".into()),
        StoredDtype::F8E5M2 => TensorDtype::Encoded("F8_E5M2".into()),
        StoredDtype::F8E8M0 => TensorDtype::Encoded("F8_E8M0".into()),
        StoredDtype::F4 => TensorDtype::Encoded("F4".into()),
        StoredDtype::Other(name) => TensorDtype::Encoded(name.clone()),
    }
}

fn gguf_dtype(dtype: GgmlType) -> TensorDtype {
    match dtype {
        GgmlType::F32 => TensorDtype::F32,
        GgmlType::F16 => TensorDtype::F16,
        GgmlType::Bf16 => TensorDtype::Bf16,
        GgmlType::I8 => TensorDtype::I8,
        GgmlType::I16 => TensorDtype::I16,
        GgmlType::I32 => TensorDtype::I32,
        GgmlType::I64 => TensorDtype::I64,
        GgmlType::F64 => TensorDtype::F64,
        encoded => TensorDtype::Encoded(format!("{encoded:?}")),
    }
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

/// Portable artifact inspection/planning failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ArtifactError {
    /// Supplied metadata supports planning but does not admit local payload access.
    #[error("metadata-only inspection cannot prepare payload sources; inspect the downloaded checkpoint before loading")]
    MetadataOnly,
    /// Artifact identity domain, membership, or logical roles are invalid.
    #[error("invalid artifact identity: {0}")]
    InvalidArtifactIdentity(String),
    /// Artifact path does not exist.
    #[error("model artifact does not exist: {0}")]
    MissingArtifact(PathBuf),
    /// Path is not a supported artifact container.
    #[error("model artifact must be a SafeTensors directory or .gguf file: {0}")]
    UnsupportedContainer(PathBuf),
    /// Model type is not recognized.
    #[error("unsupported model type: {0}")]
    UnsupportedModelType(String),
    /// GGUF architecture is not recognized.
    #[error("unsupported GGUF architecture: {0}")]
    UnsupportedGgufArchitecture(String),
    /// GGUF architecture metadata is absent or has the wrong type.
    #[error("GGUF metadata is missing string key \"general.architecture\"")]
    MissingGgufArchitecture,
    /// An architecture-required sibling GGUF artifact could not be found.
    #[error(
        "required GGUF companion {role:?} matching {filename_prefix:?} was not found in {searched}",
        searched = display_directories(.searched_directories)
    )]
    MissingRequiredGgufCompanion {
        /// Semantic role of the missing companion.
        role: ArtifactCompanionRole,
        /// Filename prefix used to discover the companion.
        filename_prefix: String,
        /// Directories searched in priority order.
        searched_directories: Vec<PathBuf>,
    },
    /// An explicit companion failed admission; no discovery fallback is attempted.
    #[error("could not admit GGUF companion {role:?} at {path}: {source}", path = .path.display())]
    InvalidGgufCompanion {
        /// Semantic role being admitted.
        role: ArtifactCompanionRole,
        /// Exact caller-selected source.
        path: PathBuf,
        /// Container, encoding, or filesystem failure.
        #[source]
        source: Box<ArtifactError>,
    },
    /// A caller selected a role not declared by this architecture.
    #[error("undeclared GGUF companion role {role:?}")]
    UndeclaredGgufCompanion {
        /// Rejected semantic role.
        role: ArtifactCompanionRole,
    },
    /// An architecture-required role was explicitly disabled.
    #[error("required GGUF companion {role:?} cannot be disabled")]
    RequiredGgufCompanionDisabled {
        /// Required semantic role.
        role: ArtifactCompanionRole,
    },
    /// Header/catalog content is contradictory.
    #[error("invalid model artifact: {0}")]
    InvalidArtifact(String),
    /// A portable preparation mechanism rejected the retained artifact contract.
    #[error("artifact preparation failed: {source}")]
    Preparation {
        /// Original typed policy, ownership, geometry or accounting failure.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// Architecture-owned artifact planning rejected the inspected inputs.
    #[error("invalid architecture artifact plan: {0}")]
    InvalidArchitecturePlan(String),
    /// A tensor name occurred more than once.
    #[error("duplicate checkpoint tensor {0:?}")]
    DuplicateTensor(String),
    /// Canonical SafeTensors shard discovery or path admission failed.
    #[error(transparent)]
    SafetensorsShards(#[from] oi_kit_inference_checkpoint::safetensors::SafetensorsShardError),
    /// Filesystem-backed stable content fingerprinting failed.
    #[error(transparent)]
    ArtifactFingerprint(#[from] ArtifactFingerprintError),
    /// Prepared checkpoint source validation or acquisition failed.
    #[error(transparent)]
    CheckpointStore(#[from] oi_kit_inference_checkpoint::store::StoreError),
    /// Requested quantization transformation is unavailable for the artifact.
    #[error("unsupported model quantization policy: {0}")]
    UnsupportedQuantizationPolicy(String),
    /// Requested residency mode is unavailable for the artifact.
    #[error("unsupported model residency policy: {0}")]
    UnsupportedResidencyPolicy(String),
    /// The general model planner cannot satisfy the resolved loader contract.
    #[error("model artifact requires the {0:?} loading protocol")]
    UnsupportedLoadingProtocol(LoadingProtocol),
    /// Ordinary filesystem error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON configuration/header error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// GGUF parsing/catalog error.
    #[error(transparent)]
    Gguf(#[from] oi_kit_inference_gguf::Error),
    /// Neutral tensor catalog error.
    #[error(transparent)]
    Catalog(#[from] crate::checkpoint::CatalogError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use oi_kit_inference_gguf::{GgmlType, MetadataArray, TensorInput, Writer};
    use std::io::Write;

    #[test]
    fn content_identity_is_deferred_shared_and_resolved_only_once() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("weights");
        std::fs::write(&path, b"original weights").unwrap();
        let deferred =
            DeferredArtifactIdentity::filesystem("model", [ArtifactFile::new("weights", &path)])
                .unwrap();
        let clone = deferred.clone();
        assert!(!deferred.is_resolved());
        let expected =
            fingerprint_filesystem_artifact("model", [ArtifactFile::new("weights", &path)])
                .unwrap();
        assert_eq!(deferred.resolve().unwrap(), expected);
        assert!(clone.is_resolved());
        // A second consumer needs neither the filesystem nor another hashing pass.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(clone.resolve().unwrap(), expected);
    }

    #[test]
    fn deferred_identity_rejects_changed_sources_and_retains_the_failure() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("weights");
        std::fs::write(&path, b"original").unwrap();
        let deferred =
            DeferredArtifactIdentity::filesystem("model", [ArtifactFile::new("weights", &path)])
                .unwrap();
        std::fs::write(&path, b"changed weights").unwrap();
        let error = deferred.resolve().unwrap_err();
        assert!(matches!(
            error.as_ref(),
            ArtifactError::ArtifactFingerprint(ArtifactFingerprintError::Changed { .. })
        ));
        assert!(Arc::ptr_eq(
            &error,
            &deferred.clone().resolve().unwrap_err()
        ));
    }

    #[test]
    fn artifact_identity_rejects_empty_and_duplicate_layouts() {
        assert!(matches!(
            fingerprint_artifact("", [ArtifactMemberIdentity::new("weights", 7, [1; 32])]),
            Err(ArtifactError::InvalidArtifactIdentity(_))
        ));
        assert!(matches!(
            fingerprint_artifact("model", std::iter::empty::<ArtifactMemberIdentity>()),
            Err(ArtifactError::InvalidArtifactIdentity(_))
        ));
        assert!(matches!(
            fingerprint_artifact("model", [ArtifactMemberIdentity::new("", 7, [1; 32])]),
            Err(ArtifactError::InvalidArtifactIdentity(_))
        ));
        assert!(matches!(
            fingerprint_artifact(
                "model",
                [
                    ArtifactMemberIdentity::new("weights", 7, [1; 32]),
                    ArtifactMemberIdentity::new("weights", 7, [1; 32]),
                ],
            ),
            Err(ArtifactError::InvalidArtifactIdentity(_))
        ));
    }

    #[test]
    fn artifact_identity_is_order_and_location_independent_but_domain_and_layout_exact() {
        let first = tempfile::tempdir().unwrap();
        let relocated = tempfile::tempdir().unwrap();
        for directory in [first.path(), relocated.path()] {
            std::fs::write(directory.join("a"), b"first").unwrap();
            std::fs::write(directory.join("b"), b"second").unwrap();
        }
        let fingerprint = |root: &Path, domain: &str, reversed: bool| {
            let mut files = vec![
                ArtifactFile::new("decoder", root.join("a")),
                ArtifactFile::new("projector", root.join("b")),
            ];
            if reversed {
                files.reverse();
            }
            fingerprint_filesystem_artifact(domain, files).unwrap()
        };
        let identity = fingerprint(first.path(), "model", false);
        assert_eq!(identity, fingerprint(first.path(), "model", true));
        assert_eq!(identity, fingerprint(relocated.path(), "model", false));
        assert_ne!(identity, fingerprint(first.path(), "assistant", false));
        assert_ne!(
            identity,
            fingerprint_filesystem_artifact(
                "model",
                [
                    ArtifactFile::new("decoder-renamed", first.path().join("a")),
                    ArtifactFile::new("projector", first.path().join("b")),
                ],
            )
            .unwrap()
        );
        assert_eq!(format!("{identity:?}"), identity.to_string());
        assert_eq!(identity.to_string().len(), 71);
    }

    #[test]
    fn artifact_identity_includes_exact_content_and_length() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("weights");
        let identify = || {
            fingerprint_filesystem_artifact("model", [ArtifactFile::new("weights", &path)]).unwrap()
        };
        std::fs::write(&path, b"a").unwrap();
        let short = identify();
        std::fs::write(&path, b"b").unwrap();
        assert_ne!(short, identify());
        std::fs::write(&path, b"a\0").unwrap();
        assert_ne!(short, identify());
    }

    #[test]
    fn admitted_safetensors_identity_is_relocation_independent_and_content_exact() {
        let first = tempfile::tempdir().unwrap();
        let relocated = tempfile::tempdir().unwrap();
        write_safetensors_fixture(first.path(), "llama");
        write_safetensors_fixture(relocated.path(), "llama");
        let first_path = first.path().join("original-name.safetensors");
        let relocated_path = relocated.path().join("renamed.safetensors");
        std::fs::rename(first.path().join("model.safetensors"), &first_path).unwrap();
        std::fs::rename(relocated.path().join("model.safetensors"), &relocated_path).unwrap();
        let first_shards = SafetensorsShards::discover(&first_path).unwrap();
        let relocated_shards = SafetensorsShards::discover(&relocated_path).unwrap();
        let identify = |shards: &SafetensorsShards| {
            fingerprint_safetensors_artifact("speculative-test", shards).unwrap()
        };
        let original = identify(&first_shards);
        assert_eq!(original, identify(&relocated_shards));

        let payload = relocated_path;
        let mut bytes = std::fs::read(&payload).unwrap();
        let last = bytes.last_mut().unwrap();
        *last ^= 0x01;
        std::fs::write(&payload, bytes).unwrap();
        assert_ne!(original, identify(&relocated_shards));
    }

    #[test]
    fn admitted_gguf_identity_uses_split_roles_and_exact_content() {
        let first = tempfile::tempdir().unwrap();
        let relocated = tempfile::tempdir().unwrap();
        let write = |path: &Path| {
            let data = 1.0_f32.to_le_bytes();
            Writer::default()
                .write(
                    File::create(path).unwrap(),
                    &BTreeMap::from([(
                        "general.architecture".into(),
                        MetadataValue::String("llama".into()),
                    )]),
                    &[TensorInput {
                        name: "weight",
                        dimensions: &[1],
                        ggml_type: GgmlType::F32,
                        data: &data,
                    }],
                )
                .unwrap();
        };
        let first_path = first.path().join("first-name.gguf");
        let relocated_path = relocated.path().join("different-name.gguf");
        write(&first_path);
        write(&relocated_path);
        let first_checkpoint = GgufCheckpoint::open(&first_path).unwrap();
        let relocated_checkpoint = GgufCheckpoint::open(&relocated_path).unwrap();
        let original = fingerprint_gguf_artifact("speculative-test", &first_checkpoint).unwrap();
        assert_eq!(
            original,
            fingerprint_gguf_artifact("speculative-test", &relocated_checkpoint).unwrap()
        );

        let mut bytes = std::fs::read(&relocated_path).unwrap();
        *bytes.last_mut().unwrap() ^= 0x01;
        std::fs::write(&relocated_path, bytes).unwrap();
        assert_ne!(
            original,
            fingerprint_gguf_artifact("speculative-test", &relocated_checkpoint).unwrap()
        );
    }

    #[test]
    fn canonical_prepared_safetensors_open_rejects_substitution_without_payload_reads() {
        use oi_kit_inference_checkpoint::{
            schema::{
                CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
                StoredDtypeConstraint,
            },
            store::SafetensorsWeightStore,
        };

        let directory = tempfile::tempdir().unwrap();
        write_safetensors_fixture(directory.path(), "llama");
        let inspection = inspect_artifact(directory.path(), &FixtureResolver).unwrap();
        let shards = inspection.safetensors_shards().unwrap().clone();
        let plan = SafetensorsCheckpointPlan::new(
            "fixture",
            vec![SafetensorsTensorConstraint::required(
                "token_embd.weight",
                vec![2, 2],
                StoredDtypeConstraint::Exact(StoredDtype::F32),
            )],
            Vec::new(),
            CatalogPolicy::strict(),
        )
        .unwrap();
        let store = SafetensorsWeightStore::open_admitted(shards.clone(), 1).unwrap();
        let resolution =
            oi_kit_inference_checkpoint::validation::resolve_safetensors_plan(&store, &plan)
                .unwrap();
        let prepared = open_prepared_safetensors_artifact(
            inspection.tensors(),
            shards.clone(),
            resolution.clone(),
            1,
        )
        .unwrap();
        assert_eq!(prepared.source_diagnostics().unwrap().physical_reads, 0);

        let header = br#"{"token_embd.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut file = File::create(directory.path().join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&[0_u8; 16]).unwrap();
        drop(file);
        let prepared =
            open_prepared_safetensors_artifact(inspection.tensors(), shards, resolution, 1)
                .unwrap();
        assert_eq!(
            prepared
                .source_metadata("token_embd.weight")
                .unwrap()
                .logical_shape,
            [2, 2]
        );
        assert!(matches!(
            prepared.acquire_lease(oi_kit_inference_checkpoint::store::TensorReadRequest {
                key: "token_embd.weight".into(),
                selection: oi_kit_inference_checkpoint::store::TensorSelection::Full,
                policy: oi_kit_inference_checkpoint::store::ReadPolicy::RequireBounded,
            }),
            Err(oi_kit_inference_checkpoint::store::StoreError::AdmittedFileChanged { .. })
        ));
        assert_eq!(prepared.source_diagnostics().unwrap().physical_reads, 0);
    }

    struct FixtureResolver;

    #[derive(Debug, Clone, Default, Eq, PartialEq)]
    struct FixtureArtifactPlan {
        format: Option<ArtifactFormat>,
    }

    impl ModelConfigurationResolver for FixtureResolver {
        type ArtifactPlan = FixtureArtifactPlan;

        fn resolve_safetensors(
            &self,
            json: &Value,
        ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
            let model_type = json
                .get("model_type")
                .and_then(Value::as_str)
                .ok_or_else(|| ArtifactError::InvalidArtifact("missing model_type".into()))?;
            let family = match model_type {
                "llama" => "llama",
                "gemma4" => "gemma4",
                "future" | "future_required" => "future_family",
                other => return Err(ArtifactError::UnsupportedModelType(other.into())),
            };
            Ok(ResolvedModelConfiguration::new(
                ModelConfiguration {
                    declared_model_type: model_type.into(),
                    effective_model_type: model_type.into(),
                    family: family.into(),
                    loading_protocol: LoadingProtocol::Model,
                    json: Some(json.clone()),
                },
                FixtureArtifactPlan::default(),
            ))
        }

        fn resolve_gguf(
            &self,
            architecture: &str,
            _checkpoint: &GgufCheckpoint,
        ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
            let family = match architecture {
                "llama" => "llama",
                "future" | "future_required" => "future_family",
                other => return Err(ArtifactError::UnsupportedGgufArchitecture(other.into())),
            };
            Ok(ResolvedModelConfiguration::new(
                ModelConfiguration {
                    declared_model_type: architecture.into(),
                    effective_model_type: architecture.into(),
                    family: family.into(),
                    loading_protocol: LoadingProtocol::Model,
                    json: None,
                },
                FixtureArtifactPlan::default(),
            ))
        }

        fn gguf_companion_requirements(
            &self,
            architecture: &str,
            _checkpoint: &GgufCheckpoint,
        ) -> Result<Vec<GgufCompanionRequirement>, ArtifactError> {
            if matches!(architecture, "future" | "future_required") {
                return Ok(vec![GgufCompanionRequirement::new(
                    ArtifactCompanionRole::MediaProjector,
                    architecture == "future_required",
                    "mmproj",
                    0,
                    if architecture == "future_required" {
                        GgufCompanionEncoding::DenseRequired
                    } else {
                        GgufCompanionEncoding::DensePreferred
                    },
                )?]);
            }
            Ok(Vec::new())
        }

        fn artifact_plan(
            &self,
            _sidecars: &BTreeMap<String, Vec<u8>>,
            format: ArtifactFormat,
            _configuration: &ModelConfiguration,
            _tensors: &TensorCatalog,
            _validated_gguf: Option<&ValidatedGguf>,
            _resolved_plan: Self::ArtifactPlan,
        ) -> Result<Self::ArtifactPlan, ArtifactError> {
            Ok(FixtureArtifactPlan {
                format: Some(format),
            })
        }
    }

    fn write_safetensors_fixture(root: &Path, model_type: &str) {
        std::fs::write(
            root.join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let header =
            br#"{"token_embd.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut file = File::create(root.join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&[0_u8; 16]).unwrap();
    }

    fn write_gguf_fixture(path: &Path, ggml_type: GgmlType) {
        let metadata = BTreeMap::from([(
            "general.architecture".into(),
            MetadataValue::String("clip".into()),
        )]);
        let (dimensions, data) = match ggml_type {
            GgmlType::F32 => (vec![1], 1.0_f32.to_le_bytes().to_vec()),
            GgmlType::Q8_0 => (vec![32], vec![0_u8; 34]),
            other => panic!("unsupported fixture encoding {other:?}"),
        };
        Writer::default()
            .write(
                File::create(path).unwrap(),
                &metadata,
                &[TensorInput {
                    name: "projector.weight",
                    dimensions: &dimensions,
                    ggml_type,
                    data: &data,
                }],
            )
            .unwrap();
    }

    #[test]
    fn companion_planning_selects_by_catalog_encoding_not_filename() {
        let root = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        write_gguf_fixture(&primary, GgmlType::F32);
        let quantized_name = root.path().join("mmproj-f16.gguf");
        let dense_name = root.path().join("mmproj-q4_k.gguf");
        write_gguf_fixture(&quantized_name, GgmlType::Q8_0);
        write_gguf_fixture(&dense_name, GgmlType::F32);
        let requirement = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            true,
            "mmproj",
            1,
            GgufCompanionEncoding::DensePreferred,
        )
        .unwrap();

        let companions = resolve_gguf_companions(&primary, &[requirement]).unwrap();

        assert_eq!(
            companions
                .get(&ArtifactCompanionRole::MediaProjector)
                .unwrap()
                .path(),
            dense_name
        );
    }

    #[test]
    fn explicit_companion_selection_bypasses_discovery_and_never_falls_back() {
        let root = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        write_gguf_fixture(&primary, GgmlType::F32);
        for name in ["mmproj-a.gguf", "mmproj-b.gguf"] {
            write_gguf_fixture(&root.path().join(name), GgmlType::F32);
        }
        let requirement = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            false,
            "mmproj",
            0,
            GgufCompanionEncoding::DenseRequired,
        )
        .unwrap();
        assert!(resolve_gguf_companions(&primary, &[requirement.clone()]).is_err());
        let exact = elsewhere.path().join("application-selected.gguf");
        write_gguf_fixture(&exact, GgmlType::F32);
        let source = ArtifactSource::new(&primary)
            .with_projector(CompanionSelection::Explicit(exact.clone()));
        let selected = resolve_selected_gguf_companions(&source, &[requirement.clone()]).unwrap();
        assert_eq!(
            selected[&ArtifactCompanionRole::MediaProjector].path(),
            exact
        );
        // A stale explicit path cannot silently switch to a discovered file.
        std::fs::remove_file(&exact).unwrap();
        assert!(resolve_selected_gguf_companions(&source, &[requirement.clone()]).is_err());
        write_gguf_fixture(&exact, GgmlType::Q8_0);
        assert!(resolve_selected_gguf_companions(&source, &[requirement.clone()]).is_err());
        let disabled = ArtifactSource::new(&primary).with_projector(CompanionSelection::Disabled);
        assert!(resolve_selected_gguf_companions(&disabled, &[requirement])
            .unwrap()
            .is_empty());
        let required = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            true,
            "mmproj",
            0,
            GgufCompanionEncoding::DenseRequired,
        )
        .unwrap();
        assert!(matches!(
            resolve_selected_gguf_companions(&disabled, &[required]),
            Err(ArtifactError::RequiredGgufCompanionDisabled {
                role: ArtifactCompanionRole::MediaProjector
            })
        ));
        assert!(matches!(
            resolve_selected_gguf_companions(&source, &[]),
            Err(ArtifactError::UndeclaredGgufCompanion { .. })
        ));
        let reset = source.with_projector(CompanionSelection::Discover);
        assert!(resolve_selected_gguf_companions(&reset, &[])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn dense_only_and_required_companion_policies_fail_closed() {
        let root = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        write_gguf_fixture(&primary, GgmlType::F32);
        write_gguf_fixture(&root.path().join("mmproj.gguf"), GgmlType::Q8_0);
        let optional = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            false,
            "mmproj",
            0,
            GgufCompanionEncoding::DenseRequired,
        )
        .unwrap();
        assert!(resolve_gguf_companions(&primary, &[optional]).is_err());
        let required = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            true,
            "mmproj",
            0,
            GgufCompanionEncoding::DenseRequired,
        )
        .unwrap();
        assert!(resolve_gguf_companions(&primary, &[required]).is_err());
    }

    #[test]
    fn missing_required_companion_preserves_its_semantic_role() {
        let root = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        write_gguf_fixture(&primary, GgmlType::F32);
        let requirement = GgufCompanionRequirement::new(
            ArtifactCompanionRole::MediaProjector,
            true,
            "mmproj",
            0,
            GgufCompanionEncoding::DensePreferred,
        )
        .unwrap();

        let error = resolve_gguf_companions(&primary, &[requirement]).unwrap_err();

        assert!(matches!(
            error,
            ArtifactError::MissingRequiredGgufCompanion {
                role: ArtifactCompanionRole::MediaProjector,
                filename_prefix,
                searched_directories,
            } if filename_prefix == "mmproj" && searched_directories == [root.path()]
        ));
    }

    #[test]
    fn loading_protocol_is_family_agnostic() {
        assert!(matches!(
            validate_preparation_policy(LoadingProtocol::Realtime, PreparationPolicy::default()),
            Err(ArtifactError::UnsupportedLoadingProtocol(
                LoadingProtocol::Realtime
            ))
        ));
    }

    #[test]
    fn gguf_u32_metadata_is_lossless_and_fail_closed() {
        let values = MetadataValue::Array(MetadataArray::Uint64(vec![0, u32::MAX.into()]));
        assert_eq!(
            gguf_u32_metadata_values("tokenizer.ids", Some(&values)).unwrap(),
            vec![0, u32::MAX]
        );
        assert!(gguf_u32_metadata_values(
            "tokenizer.ids",
            Some(&MetadataValue::Uint64(u64::from(u32::MAX) + 1))
        )
        .is_err());
        assert!(
            gguf_u32_metadata_values("tokenizer.ids", Some(&MetadataValue::Int32(-1))).is_err()
        );
        assert!(gguf_u32_metadata_values(
            "tokenizer.ids",
            Some(&MetadataValue::String("1".into()))
        )
        .is_err());
        assert!(gguf_u32_metadata_values("tokenizer.ids", None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn safetensors_inspection_and_planning_are_backend_neutral() {
        let root = tempfile::tempdir().unwrap();
        write_safetensors_fixture(root.path(), "llama");
        let inspection = inspect_artifact(root.path(), &FixtureResolver).unwrap();
        assert_eq!(inspection.configuration().family, "llama");
        assert_eq!(inspection.tensors().len(), 1);
        assert_eq!(
            inspection
                .safetensors_shards()
                .unwrap()
                .payload_paths()
                .len(),
            1
        );
        let plan = plan_model_preparation(
            inspection,
            PreparationPolicy::default(),
            crate::backend::SessionCapabilities::default(),
        )
        .unwrap();
        assert_eq!(plan.route(), MaterializationRoute::Resident);
        let architecture_plan = plan.inspection().architecture_plan().clone();
        let artifact = plan.into_artifact();
        let ModelArtifact::SafeTensors { shards, .. } = artifact else {
            panic!("expected SafeTensors artifact");
        };
        assert_eq!(shards.payload_paths().len(), 1);
        assert_eq!(architecture_plan.format, Some(ArtifactFormat::SafeTensors));
    }

    #[test]
    fn safetensors_inspection_rejects_index_entries_missing_from_their_shard() {
        let root = tempfile::tempdir().unwrap();
        write_safetensors_fixture(root.path(), "llama");
        std::fs::rename(
            root.path().join("model.safetensors"),
            root.path().join("model-00001.safetensors"),
        )
        .unwrap();
        std::fs::write(
            root.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"missing.weight":"model-00001.safetensors"}}"#,
        )
        .unwrap();

        assert!(matches!(
            inspect_artifact(root.path(), &FixtureResolver),
            Err(ArtifactError::SafetensorsShards(
                oi_kit_inference_checkpoint::safetensors::SafetensorsShardError::MalformedIndex { .. }
            ))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn safetensors_inspection_rejects_indexed_symlinks_outside_the_access_root() {
        use std::os::unix::fs::symlink;

        let parent = tempfile::tempdir().unwrap();
        let outside = parent.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        write_safetensors_fixture(&outside, "llama");

        let checkpoint = parent.path().join("checkpoint");
        std::fs::create_dir(&checkpoint).unwrap();
        std::fs::write(checkpoint.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        symlink(
            outside.join("model.safetensors"),
            checkpoint.join("model-00001.safetensors"),
        )
        .unwrap();
        std::fs::write(
            checkpoint.join("model.safetensors.index.json"),
            r#"{"weight_map":{"token_embd.weight":"model-00001.safetensors"}}"#,
        )
        .unwrap();

        assert!(matches!(
            inspect_artifact(&checkpoint, &FixtureResolver),
            Err(ArtifactError::SafetensorsShards(
                oi_kit_inference_checkpoint::safetensors::SafetensorsShardError::UnsafeShardPath { .. }
            ))
        ));
    }

    #[test]
    fn core_accepts_families_defined_only_by_the_resolver() {
        let root = tempfile::tempdir().unwrap();
        write_safetensors_fixture(root.path(), "future");
        let inspection = inspect_artifact(root.path(), &FixtureResolver).unwrap();
        assert_eq!(inspection.configuration().family, "future_family");
        assert_eq!(
            inspection.configuration().loading_protocol,
            LoadingProtocol::Model
        );
        assert!(plan_model_preparation(
            inspection,
            PreparationPolicy::default(),
            crate::backend::SessionCapabilities::default(),
        )
        .is_ok());
    }

    #[test]
    fn safetensors_inspection_accepts_rank_zero_scalar_parameters() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("config.json"),
            r#"{"model_type":"gemma4"}"#,
        )
        .unwrap();
        let header = br#"{"clip.output_max":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#;
        let mut file = File::create(root.path().join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&0.0_f32.to_le_bytes()).unwrap();

        let inspection = inspect_artifact(root.path(), &FixtureResolver).unwrap();
        assert_eq!(
            inspection.tensors().get("clip.output_max").unwrap().shape,
            Vec::<usize>::new()
        );
    }

    #[test]
    fn gguf_plan_owns_the_portable_checkpoint_for_later_materialization() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.gguf");
        let data = [0_u8; 2];
        let metadata = BTreeMap::from([
            (
                "general.architecture".into(),
                MetadataValue::String("llama".into()),
            ),
            ("llama.block_count".into(), MetadataValue::Uint32(1)),
            ("llama.embedding_length".into(), MetadataValue::Uint32(1)),
        ]);
        Writer::default()
            .write(
                File::create(&path).unwrap(),
                &metadata,
                &[TensorInput {
                    name: "token_embd.weight",
                    dimensions: &[1],
                    ggml_type: GgmlType::F16,
                    data: &data,
                }],
            )
            .unwrap();

        let inspection = inspect_artifact(&path, &FixtureResolver).unwrap();
        let validated = inspection.validated_gguf().unwrap();
        assert_eq!(validated.checkpoint().physical_tensor_count(), 1);
        assert_eq!(inspection.configuration().declared_model_type, "llama");
        assert_eq!(
            inspection.tensors().get("token_embd.weight").unwrap().dtype,
            TensorDtype::F16
        );

        let plan = plan_model_preparation(
            inspection,
            PreparationPolicy::default(),
            crate::backend::SessionCapabilities::default(),
        )
        .unwrap();
        let architecture_plan = plan.inspection().architecture_plan().clone();
        let artifact = plan.into_artifact();
        let ModelArtifact::Gguf {
            configuration,
            validated,
            ..
        } = artifact
        else {
            panic!("expected GGUF artifact");
        };
        assert_eq!(architecture_plan.format, Some(ArtifactFormat::Gguf));
        assert_eq!(configuration.family, "llama");
        assert_eq!(validated.checkpoint().physical_tensor_count(), 1);
    }

    #[test]
    fn core_accepts_architecture_owned_gguf_schema() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.gguf");
        let data = 1.0_f32.to_le_bytes();
        let metadata = BTreeMap::from([
            (
                "general.architecture".into(),
                MetadataValue::String("future".into()),
            ),
            ("future.state_width".into(), MetadataValue::Uint32(1)),
        ]);
        Writer::default()
            .write(
                File::create(&path).unwrap(),
                &metadata,
                &[TensorInput {
                    name: "state.in_proj",
                    dimensions: &[1],
                    ggml_type: GgmlType::F32,
                    data: &data,
                }],
            )
            .unwrap();

        let inspection = inspect_artifact(&path, &FixtureResolver).unwrap();

        assert_eq!(inspection.configuration().family, "future_family");
        assert!(inspection.tensors().get("state.in_proj").is_some());
    }

    #[test]
    fn preparation_plan_carries_the_exact_explicit_companion() {
        let root = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        let scalar = 1.0_f32.to_le_bytes();
        Writer::default()
            .write(
                File::create(&primary).unwrap(),
                &BTreeMap::from([(
                    "general.architecture".into(),
                    MetadataValue::String("future".into()),
                )]),
                &[TensorInput {
                    name: "state.in_proj",
                    dimensions: &[1],
                    ggml_type: GgmlType::F32,
                    data: &scalar,
                }],
            )
            .unwrap();
        let other = tempfile::tempdir().unwrap();
        let projector = other.path().join("application-projector.gguf");
        write_gguf_fixture(&projector, GgmlType::F32);

        let source = ArtifactSource::new(&primary)
            .with_projector(CompanionSelection::Explicit(projector.clone()));
        let inspection = inspect_artifact_source(&source, &FixtureResolver).unwrap();
        assert_eq!(
            inspection
                .validated_gguf()
                .unwrap()
                .companion(&ArtifactCompanionRole::MediaProjector)
                .unwrap()
                .path(),
            projector
        );
        let ModelArtifact::Gguf { validated, .. } = plan_model_preparation(
            inspection,
            PreparationPolicy::default(),
            crate::backend::SessionCapabilities::default(),
        )
        .unwrap()
        .into_artifact() else {
            panic!("expected GGUF preparation artifact");
        };
        assert_eq!(
            validated
                .companion(&ArtifactCompanionRole::MediaProjector)
                .unwrap()
                .path(),
            projector
        );
    }
    #[test]
    fn supplied_gguf_companions_preserve_roles_and_encoding_requirements() {
        use oi_kit_inference_gguf::{CheckpointHeader, Reader, TensorInput, Writer};
        let root = tempfile::tempdir().unwrap();
        let primary = root.path().join("model.gguf");
        let metadata = BTreeMap::from([(
            "general.architecture".into(),
            MetadataValue::String("future_required".into()),
        )]);
        Writer::default()
            .write(
                File::create(&primary).unwrap(),
                &metadata,
                &[TensorInput {
                    name: "weight",
                    dimensions: &[2, 2],
                    ggml_type: GgmlType::F32,
                    data: &[0; 16],
                }],
            )
            .unwrap();
        let companion = root.path().join("mmproj.gguf");
        write_gguf_fixture(&companion, GgmlType::F32);
        let header = |path: &Path| {
            let mut bytes = std::fs::read(path).unwrap();
            let file_len = bytes.len() as u64;
            let reader = Reader::new(std::io::Cursor::new(&bytes)).unwrap();
            let end = reader
                .tensors()
                .iter()
                .map(|t| t.data_offset)
                .min()
                .unwrap() as usize;
            bytes.truncate(end);
            CheckpointHeader {
                member: path.file_name().unwrap().to_str().unwrap().into(),
                bytes,
                file_len,
            }
        };
        let local = inspect_artifact(&primary, &FixtureResolver).unwrap();
        let mut bundle = ArtifactMetadata {
            provenance: MetadataProvenance {
                source: "remote/fixture".into(),
                revision: "pinned".into(),
            },
            checkpoint: CheckpointMetadata::Gguf {
                headers: vec![header(&primary)],
                companions: vec![GgufCompanionMetadata {
                    role: ArtifactCompanionRole::MediaProjector,
                    headers: vec![header(&companion)],
                }],
            },
            sidecars: BTreeMap::new(),
        };
        write_gguf_fixture(&companion, GgmlType::Q8_0);
        let quantized = header(&companion);
        root.close().unwrap();
        let remote = inspect_artifact_metadata(&bundle, &FixtureResolver).unwrap();
        assert_eq!(local.tensors(), remote.tensors());
        let role = ArtifactCompanionRole::MediaProjector;
        assert_eq!(
            local
                .validated_gguf()
                .unwrap()
                .companion(&role)
                .unwrap()
                .checkpoint()
                .tensors()
                .collect::<Vec<_>>(),
            remote
                .validated_gguf()
                .unwrap()
                .companion(&role)
                .unwrap()
                .checkpoint()
                .tensors()
                .collect::<Vec<_>>()
        );
        let CheckpointMetadata::Gguf { companions, .. } = &mut bundle.checkpoint else {
            unreachable!()
        };
        let dense = companions[0].clone();
        companions[0].headers = vec![quantized];
        assert!(inspect_artifact_metadata(&bundle, &FixtureResolver).is_err());
        let CheckpointMetadata::Gguf { companions, .. } = &mut bundle.checkpoint else {
            unreachable!()
        };
        *companions = vec![dense.clone(), dense.clone()];
        assert!(inspect_artifact_metadata(&bundle, &FixtureResolver).is_err());
        let CheckpointMetadata::Gguf { companions, .. } = &mut bundle.checkpoint else {
            unreachable!()
        };
        companions.clear();
        assert!(matches!(
            inspect_artifact_metadata(&bundle, &FixtureResolver),
            Err(ArtifactError::MissingRequiredGgufCompanion { .. })
        ));
        let CheckpointMetadata::Gguf { companions, .. } = &mut bundle.checkpoint else {
            unreachable!()
        };
        companions.push(GgufCompanionMetadata {
            role: ArtifactCompanionRole::Named("unrecognized".into()),
            ..dense
        });
        assert!(inspect_artifact_metadata(&bundle, &FixtureResolver).is_err());
    }
}
