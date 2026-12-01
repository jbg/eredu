//! Shared residency and image inputs for released DSpark acceptance.

pub fn dspark_residency() -> oi_kit_inference_core::ResidencyPlan {
    use oi_kit_inference_core::ResidencyPlan;
    const DEVICE_BYTES: u64 = 1152 << 20;
    match std::env::var("OI_KIT_INFERENCE_MINI_DSPARK_RESIDENCY").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("resident") => ResidencyPlan::FullyResident,
        Ok("host") => ResidencyPlan::LayerwiseHost {
            device_layer_window: 1,
            device_budget_bytes: Some(DEVICE_BYTES),
            host_budget_bytes: Some(2 << 30),
        },
        Ok("disk") => ResidencyPlan::DenseDiskStream {
            device_budget_bytes: DEVICE_BYTES,
            host_budget_bytes: 0,
            host_lookahead: 0,
            background_queue: 0,
        },
        other => panic!("unknown DSpark fixture residency {other:?}"),
    }
}

#[cfg(feature = "image")]
pub fn dspark_image_prompt(gguf: bool) -> oi_kit_inference_core::MultimodalRequest {
    use oi_kit_inference_core::{Media, MultimodalRequest, MultimodalSegment, RgbImage};
    let rgb = std::fs::read(std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_RGB").unwrap()).unwrap();
    let (prefix, suffix) = if gguf {
        (
            vec![27, 91, 1424, 277, 911, 91, 29, 200005],
            vec![187039, 149876, 160200, 13],
        )
    } else {
        (vec![1, 200005], vec![3, 2])
    };
    MultimodalRequest::new(vec![
        MultimodalSegment::TokenIds(prefix),
        MultimodalSegment::Media(Media::Image(RgbImage::new(rgb, 73, 38).unwrap())),
        MultimodalSegment::TokenIds(suffix),
    ])
    .unwrap()
}
