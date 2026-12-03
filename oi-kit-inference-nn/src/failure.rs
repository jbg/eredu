pub use oi_kit_inference_failure::{BackendFailureKind, ClassifiedError};

impl ClassifiedError for Error {
    fn failure_kind(&self) -> BackendFailureKind {
        self.kind()
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::backend_source(error.kind().into(), error)
    }
}

impl From<oi_kit_inference_checkpoint::store::StoreError> for Error {
    fn from(error: oi_kit_inference_checkpoint::store::StoreError) -> Self {
        Self::classified(error)
    }
}

/// Backend operation failure.
#[derive(Debug, Clone)]
pub struct Error {
    kind: BackendFailureKind,
    message: String,
    source: Option<std::sync::Arc<dyn std::error::Error + Send + Sync>>,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.as_deref().map(|error| error as _)
    }
}

impl Error {
    /// Creates a backend operation failure without exposing backend-native
    /// exception types through architecture code.
    pub fn backend(error: impl std::fmt::Display) -> Self {
        Self {
            kind: BackendFailureKind::Other,
            message: error.to_string(),
            source: None,
        }
    }

    /// Returns the classification supplied by the operation owner.
    pub const fn kind(&self) -> BackendFailureKind {
        self.kind
    }

    /// Retains the original error with its owner's portable classification.
    pub fn backend_source(
        kind: BackendFailureKind,
        error: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind,
            message: error.to_string(),
            source: Some(std::sync::Arc::new(error)),
        }
    }

    /// Wraps a typed failure with its owner-supplied classification.
    pub fn classified(
        error: impl ClassifiedError + std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::backend_source(error.failure_kind(), error)
    }

    /// Retains the validation error for an invalid input or configuration.
    pub fn invalid_input_source(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::backend_source(BackendFailureKind::InvalidInput, error)
    }

    /// Retains an error for which the owner has no portable classification.
    pub fn other_source(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::backend_source(BackendFailureKind::Other, error)
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(error: std::num::TryFromIntError) -> Self {
        Self::backend_source(BackendFailureKind::InvalidInput, error)
    }
}

impl From<std::collections::TryReserveError> for Error {
    fn from(error: std::collections::TryReserveError) -> Self {
        Self::backend_source(BackendFailureKind::ResourceExhausted, error)
    }
}

impl From<crate::LogicalParameterTopologyError> for Error {
    fn from(error: crate::LogicalParameterTopologyError) -> Self {
        Self::backend_source(BackendFailureKind::InvalidInput, error)
    }
}

impl From<crate::UncombinedGroupedOutputUnavailable> for Error {
    fn from(error: crate::UncombinedGroupedOutputUnavailable) -> Self {
        Self::backend_source(BackendFailureKind::Unsupported, error)
    }
}

impl From<crate::GroupedUnitError> for Error {
    fn from(error: crate::GroupedUnitError) -> Self {
        let kind = match error {
            crate::GroupedUnitError::Unavailable => BackendFailureKind::Unsupported,
            crate::GroupedUnitError::ReplacementShape { .. }
            | crate::GroupedUnitError::ReplacementDtype => BackendFailureKind::InvalidInput,
        };
        Self::backend_source(kind, error)
    }
}

impl From<std::convert::Infallible> for Error {
    fn from(error: std::convert::Infallible) -> Self {
        match error {}
    }
}

impl From<&'static str> for Error {
    fn from(message: &'static str) -> Self {
        Self::backend(message)
    }
}
