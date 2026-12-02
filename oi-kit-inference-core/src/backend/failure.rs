use std::error::Error;

pub use oi_kit_inference_nn::BackendFailureKind;

/// Common backend failure used by the application API on every backend.
///
/// Applications handle [`Self::kind`] without naming the backend's error type.
/// The original typed error and its cause chain remain available through
/// [`Error::source`], including optional downcasting for backend-specific diagnostics.
#[derive(Debug, thiserror::Error)]
#[error("{operation} failed ({kind:?}): {source}")]
pub struct BackendFailure {
    kind: BackendFailureKind,
    operation: &'static str,
    model_state_preserved: bool,
    #[source]
    source: Box<dyn Error + Send + Sync + 'static>,
}

impl BackendFailure {
    /// Retains the original failure with a classification established by its owner.
    /// Use `Other` when only an unstructured diagnostic is available.
    pub fn new(kind: BackendFailureKind, source: impl Error + Send + Sync + 'static) -> Self {
        Self {
            kind,
            operation: "backend operation",
            model_state_preserved: false,
            source: Box::new(source),
        }
    }

    /// Converts a classified mechanism failure, retaining an existing backend failure intact.
    pub fn classified(
        source: impl oi_kit_inference_nn::ClassifiedError + Error + Send + Sync + 'static,
    ) -> Self {
        let kind = source.failure_kind();
        Self::from_boxed_with_kind(Box::new(source), kind)
    }

    /// Reports a missing backend capability with an unstructured diagnostic.
    pub fn unsupported(detail: impl Into<String>) -> Self {
        Self::new(
            BackendFailureKind::Unsupported,
            std::io::Error::other(detail.into()),
        )
    }

    /// Reports rejected input or configuration with an unstructured diagnostic.
    pub fn invalid_input(detail: impl Into<String>) -> Self {
        Self::new(
            BackendFailureKind::InvalidInput,
            std::io::Error::other(detail.into()),
        )
    }

    /// Returns the portable reason for failure.
    pub const fn kind(&self) -> BackendFailureKind {
        self.kind
    }

    /// Adds application operation context without replacing the original source.
    pub fn with_operation(mut self, operation: &'static str) -> Self {
        self.operation = operation;
        self
    }

    /// Returns the operation reported by the adapter or facade.
    pub const fn operation(&self) -> &'static str {
        self.operation
    }

    /// Records evidence from the operation owner that model state was not advanced.
    /// Native submission still needs its own independent settlement evidence.
    pub fn with_model_state_preserved(mut self, preserved: bool) -> Self {
        self.model_state_preserved = preserved;
        self
    }

    /// Whether the operation owner proved that model state was preserved.
    pub const fn model_state_preserved(&self) -> bool {
        self.model_state_preserved
    }

    /// Preserves an error whose portable classification is not known.
    pub fn from_error(source: impl Error + Send + Sync + 'static) -> Self {
        // Preserve a classification already supplied by a lower adapter.
        Self::from_boxed_error(Box::new(source))
    }

    /// Preserves an already boxed failure and its original dynamic type.
    pub fn from_boxed_error(source: Box<dyn Error + Send + Sync>) -> Self {
        let kind = failure_kind(source.as_ref());
        Self::from_boxed_with_kind(source, kind)
    }

    fn from_boxed_with_kind(
        source: Box<dyn Error + Send + Sync>,
        kind: BackendFailureKind,
    ) -> Self {
        let source = match source.downcast::<Self>() {
            Ok(error) => return *error,
            Err(source) => source,
        };
        Self {
            kind,
            operation: "backend operation",
            model_state_preserved: false,
            source,
        }
    }
}

impl oi_kit_inference_nn::ClassifiedError for BackendFailure {
    fn failure_kind(&self) -> BackendFailureKind {
        self.kind()
    }
}

fn failure_kind(source: &(dyn Error + 'static)) -> BackendFailureKind {
    if let Some(error) = source.downcast_ref::<BackendFailure>() {
        error.kind()
    } else if let Some(error) = source.downcast_ref::<oi_kit_inference_nn::Error>() {
        error.kind()
    } else if let Some(error) = source.downcast_ref::<crate::SessionAuthorityError>() {
        authority_failure_kind(*error)
    } else if source.is::<crate::SessionAdmissionError>() {
        BackendFailureKind::InvalidSession
    } else if let Some(error) = source.downcast_ref::<std::io::Error>() {
        error.kind().into()
    } else {
        BackendFailureKind::Other
    }
}

fn authority_failure_kind(error: crate::SessionAuthorityError) -> BackendFailureKind {
    match error {
        crate::SessionAuthorityError::Busy => BackendFailureKind::Busy,
        crate::SessionAuthorityError::TicketExhausted => BackendFailureKind::ResourceExhausted,
    }
}

impl From<crate::SessionAuthorityError> for BackendFailure {
    fn from(source: crate::SessionAuthorityError) -> Self {
        Self::new(authority_failure_kind(source), source)
    }
}

impl From<crate::SessionAdmissionError> for BackendFailure {
    fn from(source: crate::SessionAdmissionError) -> Self {
        Self::new(BackendFailureKind::InvalidSession, source)
    }
}

impl From<crate::parameters::ParameterError> for BackendFailure {
    fn from(error: crate::parameters::ParameterError) -> Self {
        Self::new(error.failure_kind(), error)
    }
}

impl From<oi_kit_inference_nn::Error> for BackendFailure {
    fn from(error: oi_kit_inference_nn::Error) -> Self {
        Self::new(error.kind(), error)
    }
}

impl From<BackendFailure> for oi_kit_inference_nn::Error {
    fn from(error: BackendFailure) -> Self {
        Self::backend_source(error.kind(), error)
    }
}

impl From<crate::SessionAuthorityError> for oi_kit_inference_nn::Error {
    fn from(error: crate::SessionAuthorityError) -> Self {
        Self::backend_source(authority_failure_kind(error), error)
    }
}

impl From<crate::SessionAdmissionError> for oi_kit_inference_nn::Error {
    fn from(error: crate::SessionAdmissionError) -> Self {
        Self::backend_source(BackendFailureKind::InvalidSession, error)
    }
}

impl From<crate::capture::CaptureError> for BackendFailure {
    fn from(error: crate::capture::CaptureError) -> Self {
        Self::new(error.failure_kind(), error)
    }
}

impl From<crate::BackendError> for BackendFailure {
    fn from(error: crate::BackendError) -> Self {
        Self::from_error(error)
    }
}
