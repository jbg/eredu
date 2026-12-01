//! Explicit backend selection for metadata-only application inspection.

pub use oi_kit_inference_core::communication::CommunicationCompletionPolicy;
pub use oi_kit_inference_core::communication::PipelineActivationDtype;
pub use oi_kit_inference_core::residency::{
    CacheEvictionPolicy, OffloadConfig, OffloadError, ParameterConversionRetentionPolicy,
};
pub use oi_kit_inference_core::{
    BackendId, CapabilityError, CompletionCancellationMode, DevicePlan, ExecutionPlanError,
    HardwareBackendProfile, HardwareDeviceKind, HardwareDeviceProfile, HardwareMemorySemantics,
    HardwareProfile, InputTokenCount, InspectionIssue, InspectionIssueCode, InspectionReadiness,
    InspectionSeverity, ModelInspectionReport, ObservationKind, Observed, ParallelRankTopology,
    ParallelTopology, QuantizationRequest, SessionCapabilities,
};
pub use oi_kit_inference_runtime::{
    CacheResidencyPolicy, DenseDiskStreamLoadOptions, DraftingLoadRequest, LayerWeightResidency,
    LayerwiseLoadOptions, NormalizedLoadRequest, NormalizedLoadRequestError,
    OrdinaryWeightResidency, PagedCacheOptions, ParallelLoadRequest, ParameterBankLoadOptions,
    PipelineWireContract, WeightResidency,
};

pub use oi_kit_inference_architectures::inspect_model_metadata;
