#[test]
#[ignore = "requires the pinned released Mini SafeTensors and independent image-conditioned scores"]
fn released_inkling2_safetensors_vision() {
    acceptance("SAFETENSORS", "RGB", "SAFE_REFERENCE", [73, 38], None);
}

#[test]
#[ignore = "requires the released Mini GGUF, published projector and independent image-conditioned scores"]
fn released_inkling2_gguf_vision() {
    acceptance("GGUF", "RGB", "GGUF_REFERENCE", [73, 38], Some(2));
}

#[test]
#[ignore = "requires the released Mini GGUF, published projector and odd-tile image scores"]
fn released_inkling2_gguf_vision_odd_tiles() {
    acceptance(
        "GGUF",
        "ODD_RGB",
        "GGUF_ODD_REFERENCE",
        [347, 247],
        Some(63),
    );
}

fn acceptance(
    layout: &str,
    rgb_key: &str,
    reference_key: &str,
    dimensions: [u32; 2],
    gguf_image_tiles: Option<i32>,
) {
    let (stream, weights) = super::execution_streams();
    let backend = oi_kit_inference_backend_mlx::native::backend(&stream, &weights);
    super::inkling2_vision_case::acceptance(
        backend,
        &stream,
        oi_kit_inference_core::ModelLoadOptions::new(super::inkling2_vision_case::load_request(
            std::env::var_os("OI_KIT_INFERENCE_MINI_VISION_STREAMED").is_some(),
        )),
        true,
        layout,
        rgb_key,
        reference_key,
        dimensions,
        gguf_image_tiles,
    )
    .expect("local scores");
}
