//! Released RGB-to-tile policy for Inkling 2.

use oi_kit_inference_core::RgbImage;
use oi_kit_inference_gguf::MetadataValue;
use oi_kit_inference_media::MediaError;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Inkling2ProcessorPlan {
    tile: usize,
    mean: [f32; 3],
    std: [f32; 3],
    gguf: bool,
}

#[derive(Deserialize)]
struct HfProcessor {
    image_processor: HfImage,
}
#[derive(Deserialize)]
struct HfImage {
    size: TileSize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    rescale_factor: f64,
    do_normalize: bool,
    do_rescale: bool,
}
#[derive(Deserialize)]
struct TileSize {
    height: usize,
    width: usize,
}

impl Inkling2ProcessorPlan {
    pub(crate) fn safetensors(config: &super::Config, bytes: &[u8]) -> Result<Self, String> {
        let image = serde_json::from_slice::<HfProcessor>(bytes)
            .map_err(|error| error.to_string())?
            .image_processor;
        let tile = config.vision_config.native_patch_size * config.vision_config.adapter_merge_size;
        if image.size.height != tile
            || image.size.width != tile
            || !image.do_normalize
            || !image.do_rescale
        {
            return Err("Inkling 2 processor differs from the vision tower's tiling policy".into());
        }
        Self::new(
            tile,
            image.image_mean,
            image.image_std,
            image.rescale_factor,
            false,
        )
    }

    pub(crate) fn gguf(projector: &BTreeMap<String, MetadataValue>) -> Result<Self, String> {
        let extent = |key: &str| {
            projector
                .get(key)
                .and_then(MetadataValue::as_i64)
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("missing Inkling 2 projector extent {key}"))
        };
        let channels = |key: &str| match projector.get(key).and_then(MetadataValue::as_array) {
            Some(oi_kit_inference_gguf::MetadataArray::Float32(values)) => values
                .as_slice()
                .try_into()
                .map_err(|_| format!("expected three channels for {key}")),
            _ => Err(format!("missing Inkling 2 normalization metadata {key}")),
        };
        let tile = extent("clip.vision.patch_size")?
            .checked_mul(extent("clip.vision.spatial_merge_size")?)
            .ok_or("Inkling 2 projector tile geometry overflowed")?;
        Self::new(
            tile,
            channels("clip.vision.image_mean")?,
            channels("clip.vision.image_std")?,
            1.0 / 255.0,
            true,
        )
    }

    fn new(
        tile: usize,
        mean: [f32; 3],
        std: [f32; 3],
        rescale: f64,
        gguf: bool,
    ) -> Result<Self, String> {
        if tile == 0
            || mean.iter().any(|value| !value.is_finite())
            || std.iter().any(|&value| !value.is_finite() || value <= 0.0)
            || !rescale.is_finite()
            || rescale <= 0.0
        {
            return Err("invalid Inkling 2 RGB normalization".into());
        }
        let multiplier = rescale.recip() as f32;
        Ok(Self {
            tile,
            mean: mean.map(|value| value * multiplier),
            std: std.map(|value| value * multiplier),
            gguf,
        })
    }

    pub(crate) fn tile_geometry(
        &self,
        image: &RgbImage,
    ) -> Result<([usize; 4], [usize; 2], usize), MediaError> {
        let width = image.width() as usize;
        let height = image.height() as usize;
        let tile = self.tile;
        let rows = height.div_ceil(tile);
        let columns = width.div_ceil(tile);
        let invalid = || MediaError::Invalid("Inkling 2 image tile geometry overflowed".into());
        let count = rows.checked_mul(columns).ok_or_else(invalid)?;
        if self.gguf && count > 4096 {
            return Err(MediaError::Invalid(
                "Inkling 2 GGUF image exceeds the 4096-tile projector limit".into(),
            ));
        }
        let len = count
            .checked_mul(tile)
            .and_then(|n| n.checked_mul(tile))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(invalid)?;
        Ok(([count, tile, tile, 3], [rows, columns], len))
    }

    pub(crate) fn tile_image(
        &self,
        image: &RgbImage,
    ) -> Result<(Vec<f32>, [usize; 4], [usize; 2]), MediaError> {
        let (shape, [rows, columns], len) = self.tile_geometry(image)?;
        let width = image.width() as usize;
        let height = image.height() as usize;
        let tile = self.tile;
        let mut output = Vec::new();
        output
            .try_reserve_exact(len)
            .map_err(|error| MediaError::Invalid(error.to_string()))?;
        for row in 0..rows {
            for column in 0..columns {
                for y in row * tile..(row + 1) * tile {
                    for x in column * tile..(column + 1) * tile {
                        for channel in 0..3 {
                            let pixel = if y < height && x < width {
                                f32::from(image.pixels()[(y * width + x) * 3 + channel])
                            } else {
                                -1.0
                            };
                            output.push((pixel - self.mean[channel]) / self.std[channel]);
                        }
                    }
                }
            }
        }
        Ok((output, shape, [rows, columns]))
    }
}
