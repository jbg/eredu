//! Shared failure classifications for portable and native mechanisms.

/// Backend-independent reason a model operation failed.
///
/// No error kind establishes successful settlement or safe session reuse.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[non_exhaustive]
pub enum BackendFailureKind {
    /// Another submission still owns the session; settle it before retrying.
    Busy,
    /// The session is poisoned, mismatched, or otherwise invalid for this operation.
    InvalidSession,
    /// The backend identified insufficient memory or another exhausted resource.
    ResourceExhausted,
    /// The request requires an unavailable backend capability.
    Unsupported,
    /// The backend rejected invalid input or configuration.
    InvalidInput,
    /// A filesystem or host I/O operation failed.
    Io,
    /// The backend failed without a more precise portable classification.
    Other,
}

/// Supplies the portable classification of a typed mechanism failure.
pub trait ClassifiedError {
    /// Returns the classification established by the operation owner.
    fn failure_kind(&self) -> BackendFailureKind;
}

impl ClassifiedError for std::io::Error {
    fn failure_kind(&self) -> BackendFailureKind {
        self.kind().into()
    }
}

impl ClassifiedError for std::convert::Infallible {
    fn failure_kind(&self) -> BackendFailureKind {
        match *self {}
    }
}

impl From<std::io::ErrorKind> for BackendFailureKind {
    fn from(kind: std::io::ErrorKind) -> Self {
        match kind {
            std::io::ErrorKind::OutOfMemory => Self::ResourceExhausted,
            std::io::ErrorKind::InvalidInput => Self::InvalidInput,
            std::io::ErrorKind::Unsupported => Self::Unsupported,
            _ => Self::Io,
        }
    }
}

impl ClassifiedError for String {
    fn failure_kind(&self) -> BackendFailureKind {
        BackendFailureKind::Other
    }
}

impl ClassifiedError for &'static str {
    fn failure_kind(&self) -> BackendFailureKind {
        BackendFailureKind::Other
    }
}

impl ClassifiedError for std::num::TryFromIntError {
    fn failure_kind(&self) -> BackendFailureKind {
        BackendFailureKind::InvalidInput
    }
}
