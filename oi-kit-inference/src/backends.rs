//! Feature-gated native factories for artifact inspection and planned loading.

#[cfg(feature = "candle")]
pub use oi_kit_inference_backend_candle::CandleBackendFactory;
#[cfg(feature = "mlx")]
pub use oi_kit_inference_backend_mlx::MlxBackendFactory;
