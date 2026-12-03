//! Custom error types and handler for the c ffi

use crate::Dtype;
pub use oi_kit_inference_failure::{BackendFailureKind, ClassifiedError};
use std::convert::Infallible;
use std::ffi::{CStr, NulError};
use std::panic::Location;
use std::sync::Once;
use std::{cell::Cell, cell::RefCell, ffi::c_char};
use thiserror::Error;

/// Type alias for a `Result` with an `Exception` error type.
pub type Result<T> = std::result::Result<T, Exception>;

/// Error with io operations
#[derive(Error, PartialEq, Debug)]
pub enum IoError {
    /// Path must point to a local file
    #[error("Path must point to a local file")]
    NotFile,

    /// Path contains invalid UTF-8
    #[error("Path contains invalid UTF-8")]
    InvalidUtf8,

    /// Path contains null bytes
    #[error("Path contains null bytes")]
    NullBytes,

    /// No file extension found
    #[error("No file extension found")]
    NoExtension,

    /// Unsupported file format
    #[error("Unsupported file format")]
    UnsupportedFormat,

    /// Invalid or unsupported serialized data
    #[error("invalid serialized data: {0}")]
    InvalidFormat(String),

    /// Unable to open file
    #[error("Unable to open file")]
    UnableToOpenFile,

    /// Unable to allocate memory
    #[error("Unable to allocate memory")]
    AllocationError,

    /// Null error
    #[error(transparent)]
    NulError(#[from] NulError),

    /// Exception
    #[error(transparent)]
    Exception(#[from] Exception),
}

impl From<Infallible> for IoError {
    fn from(_: Infallible) -> Self {
        unreachable!()
    }
}

impl From<RawException> for IoError {
    #[track_caller]
    fn from(e: RawException) -> Self {
        Self::Exception(e.into())
    }
}

/// Error associated with `Array::try_as_slice()`
#[derive(Debug, PartialEq, Error)]
pub enum AsSliceError {
    /// A strided view cannot be borrowed as a contiguous logical Rust slice.
    #[error("The array is not row-contiguous; use try_to_vec for logical values.")]
    NonContiguous,
    /// The underlying data pointer is null.
    ///
    /// This is likely because the array has not been evaluated yet.
    #[error("The data pointer is null.")]
    Null,

    /// The underlying data pointer does not satisfy the element alignment.
    #[error("The data pointer is not aligned for the requested element type.")]
    Misaligned,

    /// The requested slice would exceed Rust's maximum allocation size.
    #[error("The array is too large to represent as a Rust slice.")]
    TooLarge,

    /// The output dtype does not match the data type of the array.
    #[error("dtype mismatch: expected {expecting:?}, found {found:?}")]
    DtypeMismatch {
        /// The expected data type.
        expecting: Dtype,

        /// The actual data type
        found: Dtype,
    },

    /// Exception
    #[error(transparent)]
    Exception(#[from] Exception),
}

cfg_safetensors! {
    /// Error associated with conversion between `safetensors::tensor::TensorView` and `Array`
    /// when the data type is not supported.
    #[derive(Debug, Error)]
    pub enum ConversionError {
        /// The safetensors data type that is not supported.
        ///
        /// This is the error type for conversions from `safetensors::tensor::TensorView` to `Array`.
        #[error("The safetensors data type {0:?} is not supported.")]
        SafeTensorDtype(safetensors::tensor::Dtype),

        /// The mlx data type that is not supported.
        ///
        /// This is the error type for conversions from `Array` to `safetensors::tensor::TensorView`.
        #[error("The mlx data type {0:?} is not supported.")]
        MlxDtype(crate::Dtype),

        /// Error casting the data buffer to `&[u8]`.
        #[error(transparent)]
        PodCastError(#[from] bytemuck::PodCastError),

        /// Evaluated MLX storage could not be borrowed as contiguous tensor data.
        #[error(transparent)]
        ArrayData(#[from] AsSliceError),

        /// Error with creating a `safetensors::tensor::TensorView`.
        #[error(transparent)]
        SafeTensorError(#[from] safetensors::tensor::SafeTensorError),

        /// MLX rejected construction of an externally backed array.
        #[error(transparent)]
        Exception(#[from] Exception),
    }
}

cfg_safetensors! {
    impl ClassifiedError for ConversionError {
        fn failure_kind(&self) -> BackendFailureKind {
            match self {
                Self::Exception(e) => e.failure_kind(),
                Self::ArrayData(e) => e.failure_kind(),
                Self::SafeTensorDtype(_) | Self::MlxDtype(_) => BackendFailureKind::Unsupported,
                Self::PodCastError(_) | Self::SafeTensorError(_) => BackendFailureKind::InvalidInput,
            }
        }
    }
}

pub(crate) struct RawException {
    kind: BackendFailureKind,
    what: String,
}

/// Exception. Most will come from the C API.
#[derive(Debug, Clone)]
pub struct Exception {
    kind: BackendFailureKind,
    what: String,
    location: &'static Location<'static>,
    source: Option<std::sync::Arc<dyn std::error::Error + Send + Sync>>,
}

impl ClassifiedError for Exception {
    fn failure_kind(&self) -> BackendFailureKind {
        self.kind
    }
}

impl ClassifiedError for AsSliceError {
    fn failure_kind(&self) -> BackendFailureKind {
        match self {
            Self::Exception(e) => e.failure_kind(),
            Self::TooLarge => BackendFailureKind::ResourceExhausted,
            Self::DtypeMismatch { .. } | Self::NonContiguous | Self::Misaligned | Self::Null => {
                BackendFailureKind::InvalidInput
            }
        }
    }
}

impl std::fmt::Display for Exception {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?} at {}", self.what, self.location)
    }
}

impl std::error::Error for Exception {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.as_deref().map(|source| source as _)
    }
}

impl PartialEq for Exception {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.what == other.what
            && self.location == other.location
            && match (&self.source, &other.source) {
                (None, None) => true,
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                _ => false,
            }
    }
}

impl Exception {
    /// Creates an exception for a rejected input or configuration.
    #[track_caller]
    pub fn invalid_input(what: impl Into<String>) -> Self {
        Self::new(BackendFailureKind::InvalidInput, what)
    }

    /// The error message.
    pub fn what(&self) -> &str {
        &self.what
    }

    /// The location of the error.
    ///
    /// The location is obtained from `std::panic::Location::caller()` and points
    /// to the location in the code where the error was created and not where it was
    /// propagated.
    pub fn location(&self) -> &'static Location<'static> {
        self.location
    }

    /// Creates a new exception with the given message.
    #[track_caller]
    pub fn custom(what: impl Into<String>) -> Self {
        Self::new(BackendFailureKind::Other, what)
    }

    /// Creates an exception with its operation owner's classification.
    #[track_caller]
    pub fn new(kind: BackendFailureKind, what: impl Into<String>) -> Self {
        Self {
            kind,
            what: what.into(),
            location: Location::caller(),
            source: None,
        }
    }

    /// Preserves a Rust failure while crossing an API that returns MLX exceptions.
    /// The original error remains available through [`std::error::Error::source`].
    #[track_caller]
    pub fn from_source(
        error: impl ClassifiedError + std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::with_source(error.failure_kind(), error)
    }

    /// Retains a diagnostic source with the classification supplied by its caller.
    #[track_caller]
    pub fn with_source(
        kind: BackendFailureKind,
        error: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind,
            what: error.to_string(),
            location: Location::caller(),
            source: Some(std::sync::Arc::new(error)),
        }
    }
}

impl From<RawException> for Exception {
    #[track_caller]
    fn from(e: RawException) -> Self {
        Self::new(e.kind, e.what)
    }
}

impl From<&str> for Exception {
    #[track_caller]
    fn from(what: &str) -> Self {
        Self::custom(what)
    }
}

impl From<Infallible> for Exception {
    fn from(_: Infallible) -> Self {
        unreachable!()
    }
}

impl From<Exception> for String {
    fn from(e: Exception) -> Self {
        e.what
    }
}

thread_local! {
    static CLOSURE_ERROR: Cell<Option<Exception>> = const { Cell::new(None) };
    static LAST_MLX_ERROR: RefCell<Option<RawException>> = const { RefCell::new(None) };
}

static INIT_ERR_HANDLER: Once = Once::new();

#[no_mangle]
extern "C" fn default_mlx_error_handler(msg: *const c_char, _data: *mut std::ffi::c_void) {
    let message = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    let kind = match unsafe { safemlx_sys::mlx_current_error_kind() } {
        safemlx_sys::mlx_error_kind__MLX_ERROR_INVALID_INPUT => BackendFailureKind::InvalidInput,
        safemlx_sys::mlx_error_kind__MLX_ERROR_RESOURCE_EXHAUSTED => {
            BackendFailureKind::ResourceExhausted
        }
        safemlx_sys::mlx_error_kind__MLX_ERROR_UNSUPPORTED => BackendFailureKind::Unsupported,
        safemlx_sys::mlx_error_kind__MLX_ERROR_BUSY => BackendFailureKind::Busy,
        safemlx_sys::mlx_error_kind__MLX_ERROR_IO => BackendFailureKind::Io,
        _ => BackendFailureKind::Other,
    };
    LAST_MLX_ERROR.with(|last_error| {
        last_error.replace(Some(RawException {
            what: message,
            kind,
        }));
    });
}

fn setup_mlx_error_handler() {
    let handler = default_mlx_error_handler;
    unsafe {
        safemlx_sys::mlx_set_error_handler(Some(handler), std::ptr::null_mut(), None);
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        let status = unsafe {
            safemlx_sys::mlx_metal_set_embedded_metallib(
                safemlx_sys::MLX_METALLIB_LZFSE.as_ptr(),
                safemlx_sys::MLX_METALLIB_LZFSE.len(),
                safemlx_sys::MLX_METALLIB_UNCOMPRESSED_SIZE,
            )
        };
        assert_eq!(status, 0, "failed to register the embedded MLX metallib");
    }
}

pub(crate) fn ensure_mlx_error_handler() {
    INIT_ERR_HANDLER.call_once(setup_mlx_error_handler);
}

pub(crate) fn set_closure_error(err: Exception) {
    CLOSURE_ERROR.with(|closure_error| closure_error.set(Some(err)));
}

pub(crate) fn get_and_clear_closure_error() -> Option<Exception> {
    CLOSURE_ERROR.with(|closure_error| closure_error.replace(None))
}

#[track_caller]
pub(crate) fn get_and_clear_last_mlx_error() -> Option<RawException> {
    LAST_MLX_ERROR.with(|last_error| last_error.borrow_mut().take())
}

/// The dtype is not a float-point type
#[derive(Debug, Error)]
#[error("[finfo] dtype {:?} is not inexact", .0)]
pub struct InexactDtypeError(pub Dtype);

impl From<InexactDtypeError> for Exception {
    #[track_caller]
    fn from(value: InexactDtypeError) -> Self {
        Exception::with_source(BackendFailureKind::InvalidInput, value)
    }
}

#[cfg(test)]
mod tests {
    use crate::{array, Array};

    #[test]
    fn rust_exception_source_survives_nested_native_error_domains() {
        use std::error::Error;
        let cause = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "source sentinel");
        let inner = super::Exception::from_source(cause);
        assert_eq!(inner.what(), "source sentinel");
        assert_eq!(inner.location().file(), file!());
        let outer = super::Exception::from_source(inner);
        assert_eq!(
            super::ClassifiedError::failure_kind(&outer),
            super::BackendFailureKind::Io
        );
        let retained = outer
            .source()
            .unwrap()
            .downcast_ref::<super::Exception>()
            .unwrap();
        let cause = retained
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(cause.to_string(), "source sentinel");
        assert_eq!(outer, outer);
        assert!(super::Exception::custom("source sentinel")
            .source()
            .is_none());
    }

    #[test]
    fn test_exception() {
        let stream = crate::test_stream();
        let a = array!([1.0, 2.0, 3.0]);
        let b = array!([4.0, 5.0]);

        let result = a.add(&b, stream);
        let error = result.expect_err("Expected error");

        assert_eq!(
            super::ClassifiedError::failure_kind(&error),
            super::BackendFailureKind::InvalidInput
        );
        // The full error message would also contain the full path to the original c++ file,
        // so we just check for a substring
        assert!(error
            .what()
            .contains("Shapes (3) and (2) cannot be broadcast."))
    }

    #[test]
    fn mlx_errors_are_thread_local() {
        let threads = (0..8)
            .map(|thread_index| {
                std::thread::spawn(move || {
                    let stream = crate::test_stream();
                    for iteration in 0..64 {
                        let lhs_len = 3 + thread_index;
                        let rhs_len = lhs_len + 1 + iteration % 3;
                        let lhs = Array::from_slice(&vec![0.0f32; lhs_len], &[lhs_len as i32]);
                        let rhs = Array::from_slice(&vec![0.0f32; rhs_len], &[rhs_len as i32]);
                        let error = lhs.add(&rhs, stream).expect_err("add should fail");
                        let expected = format!("Shapes ({lhs_len}) and ({rhs_len})");
                        assert!(
                            error.what().contains(&expected),
                            "expected thread-local error containing {expected:?}, got {:?}",
                            error.what()
                        );
                    }
                })
            })
            .collect::<Vec<_>>();

        for thread in threads {
            thread.join().expect("worker thread panicked");
        }
    }
}
