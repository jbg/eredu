//! Storage facts for the selected MLX attention path.
use oi_kit_inference_nn::{mechanism_memory::*, Error, TensorElementType};

use super::{allocation, bytes};
use crate::backend::nn::{attention, matrix};

pub(super) fn record(
    result: &mut MechanismMemoryContract,
    invocation: &MechanismInvocation,
    device: Option<safemlx::DeviceType>,
    unmasked_attention: bool,
) -> Result<(), Error> {
    let MechanismInvocation::Attention {
        batch,
        query_heads,
        kv_heads,
        queries,
        keys,
        key_width,
        value_width,
        element,
        arithmetic,
        softcap,
        sinks,
    } = *invocation
    else {
        unreachable!("dispatched attention invocation")
    };
    if arithmetic == oi_kit_inference_nn::AttentionArithmetic::Float32 && sinks {
        let mut cast = allocation(
            "attention_fp32_sinks",
            bytes(&[query_heads], 4)?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        );
        cast.payload.lower = 0;
        cast.capacity.lower = 0;
        cast.detail = "optional FP32 sink conversion; same-dtype sources alias".into();
        result.storage.push(cast);
    }
    let element = if arithmetic == oi_kit_inference_nn::AttentionArithmetic::Float32
        && element != TensorElementType::F32
    {
        for (name, dimensions) in [
            (
                "attention_fp32_queries",
                vec![batch, query_heads, queries, key_width],
            ),
            (
                "attention_fp32_keys",
                vec![batch, kv_heads, keys, key_width],
            ),
            (
                "attention_fp32_values",
                vec![batch, kv_heads, keys, value_width],
            ),
            (
                "attention_fp32_output",
                vec![batch, query_heads, queries, value_width],
            ),
        ] {
            result.storage.push(allocation(
                name,
                bytes(&dimensions, 4)?,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            ));
        }
        TensorElementType::F32
    } else {
        element
    };
    let path = attention::memory_path(queries, keys, arithmetic, softcap);
    if path == attention::AttentionMemoryPath::Fused {
        if !unmasked_attention {
            let mut cast = allocation(
                "sdpa_visibility_cast",
                bytes(&[batch, query_heads, queries, keys], element_bytes(element))?,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            );
            cast.payload.lower = 0;
            cast.capacity.lower = 0;
            cast.backing = MechanismBacking::Unknown;
            cast.detail = "optional floating visibility mask cast to query precision; full broadcast extent is conservative because bound mask shape/dtype and same-dtype aliasing are unavailable".into();
            result.storage.push(cast);
        }
        if device == Some(safemlx::DeviceType::Cpu) {
            // MLX fast.cpp's CPU SDPA fallback is ordinary full-score
            // attention, not the tiled InputScores implementation below.
            // Precise softmax accumulates internally in F32 but returns
            // the input dtype. Native kernel workspace remains unknown.
            let scalar = element_bytes(element);
            let scores = bytes(&[batch, query_heads, queries, keys], scalar)?;
            for (name, payload) in [
                (
                    "sdpa_scaled_queries",
                    bytes(&[batch, query_heads, queries, key_width], scalar)?,
                ),
                ("sdpa_full_scores", scores),
            ] {
                let mut storage = allocation(
                    name,
                    payload,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                );
                if unmasked_attention && name == "sdpa_scaled_queries" {
                    storage.backing = MechanismBacking::Unknown;
                    storage.capacity = MechanismBytes::unknown(0);
                    storage.detail = "CPU SDPA scales queries in the promoted input representation; elementwise lowering may donate or reuse input backing".into();
                }
                result.storage.push(storage);
            }
            // Mask presence is not part of MechanismInvocation. The
            // backend receives an optional caller-owned array mask;
            // allow its where/add result without inventing a mask copy.
            if !unmasked_attention {
                let mut masked = allocation(
                    "sdpa_masked_scores",
                    scores,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                );
                masked.payload.lower = 0;
                masked.capacity = MechanismBytes::unknown(0);
                masked.detail = "CPU SDPA optional array-mask where/add result; mask presence is not described by this invocation".into();
                result.storage.push(masked);
            }
            let columns = keys
                .checked_add(u64::from(sinks))
                .ok_or_else(|| Error::backend("attention sink column overflowed"))?;
            let probability_bytes = bytes(&[batch, query_heads, queries, columns], scalar)?;
            if sinks {
                result.storage.push(allocation(
                    "sdpa_sink_scores",
                    probability_bytes,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            }
            let mut probabilities = allocation(
                "sdpa_probabilities",
                probability_bytes,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            );
            probabilities.backing = MechanismBacking::Unknown;
            probabilities.detail = if unmasked_attention {
                "CPU SDPA precise softmax returns promoted-dtype full probabilities; native donation may reuse score storage"
            } else {
                "CPU SDPA precise softmax returns input-dtype full probabilities; native donation may reuse score storage, and removing the sink column is a view"
            }.into();
            result.storage.push(probabilities);
            result.missing.push(if unmasked_attention {
                "CPU SDPA fallback uses unmasked full score matrices; native buffer donation, layout and lazy graph overlap remain unresolved"
            } else {
                "CPU SDPA fallback uses full score matrices; mask presence, native buffer donation and lazy graph overlap require bound invocation/lifetime facts"
            }.into());
        } else {
            result.missing.push("native SDPA fused/fallback selection and scratch depend on device, layout and kernel geometry; full CPU score facts cannot be assumed".into());
        }
    } else {
        let score_bytes = if arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores {
            element_bytes(element)
        } else {
            4
        };
        let mut tile = attention::memory_tile_geometry(queries, keys, path);
        let key_tiled = path == attention::AttentionMemoryPath::KeyTiles;
        let float32 = element == TensorElementType::F32;
        if key_tiled {
            tile.0 = attention::input_score_key_query_tile(batch, queries, float32, device) as u64;
        }
        if arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
            && element == TensorElementType::Bf16
            && device == Some(safemlx::DeviceType::Cpu)
        {
            for (name, reduction, left, right, output) in [
                (
                    "score",
                    matrix::BatchedDotReduction::for_scores(
                        oi_kit_inference_nn::arithmetic::Bf16DotGeometry {
                            rows: queries,
                            width: key_width,
                            columns: keys,
                        },
                    ),
                    vec![batch, query_heads, tile.0, key_width],
                    vec![batch, kv_heads, key_width, tile.1],
                    vec![batch, query_heads, tile.0, tile.1],
                ),
                (
                    "value",
                    matrix::BatchedDotReduction::for_native_values(
                        oi_kit_inference_nn::arithmetic::Bf16DotGeometry {
                            rows: queries,
                            width: keys,
                            columns: value_width,
                        },
                    ),
                    vec![batch, query_heads, tile.0, tile.1],
                    vec![batch, kv_heads, tile.1, value_width],
                    vec![batch, query_heads, tile.0, value_width],
                ),
            ] {
                if reduction == matrix::BatchedDotReduction::Native {
                    continue;
                }
                for (suffix, dimensions) in [
                    ("left", left),
                    ("right", right),
                    ("host_output", output.clone()),
                ] {
                    let mut storage = allocation(
                        &format!("ordered_{name}_{suffix}"),
                        bytes(&dimensions, 2)?,
                        MechanismStorageRole::Scratch,
                        StorageRetention::NativeCompletion,
                    );
                    storage.placement = MechanismPlacement::Host;
                    if suffix != "host_output" {
                        storage.payload.lower = 0;
                    }
                    storage.capacity = MechanismBytes::unknown(storage.payload.lower);
                    storage.detail = "CPU ordered BF16 product borrows bounded BF16 layouts and converts products in registers; KV heads stay shared, and allocator capacity/contiguous sharing are not exposed".into();
                    result.storage.push(storage);
                }
                let mut raw = allocation(
                    &format!("ordered_{name}_result"),
                    bytes(&output, 2)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                );
                raw.payload.lower = 0;
                raw.backing = MechanismBacking::Unknown;
                raw.capacity = MechanismBytes::unknown(0);
                raw.detail = "raw BF16 product before scaling/assembly; donation may share score or output storage, so this is not an assertion of separate backing".into();
                result.storage.push(raw);
                result.missing.push("CPU ordered product contiguous aliasing and host Vec capacity require bound-storage observations".into());
            }
        }
        let score_columns = tile
            .1
            .checked_add(u64::from(sinks))
            .ok_or_else(|| Error::backend("attention sink column overflowed"))?;
        let score_count = bytes(&[batch, query_heads, tile.0, score_columns], 1)?;
        result.storage.push(allocation(
            "score_tile",
            bytes(&[score_count], score_bytes)?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        ));
        result.storage.push(allocation(
            "softmax_float32_tile",
            bytes(&[score_count], 4)?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        ));
        let mut probabilities = allocation(
            "probability_tile",
            bytes(
                &[batch, query_heads, tile.0, tile.1],
                element_bytes(element),
            )?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        );
        if element == TensorElementType::F32 {
            probabilities.backing = MechanismBacking::Unknown;
            probabilities.detail = "F32 probability result is a view of softmax output, including sink removal; no second independent allocation".into();
        }
        result.storage.push(probabilities);
        for (name, width, scalar) in [
            ("prepared_keys", key_width, score_bytes),
            ("prepared_values", value_width, element_bytes(element)),
        ] {
            let mut storage = allocation(
                name,
                bytes(
                    &[batch, kv_heads, tile.1, width],
                    if path == attention::AttentionMemoryPath::KeyTiles {
                        4
                    } else {
                        scalar
                    },
                )?,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            );
            // Contiguous no-op and dtype-preserving casts can retain the
            // borrowed input. We cannot assign fresh backing cold.
            storage.backing = MechanismBacking::Unknown;
            storage.detail = format!("selected {path:?} shared physical K/V heads; native layout/dtype conversion may alias input");
            result.storage.push(storage);
        }
        if path == attention::AttentionMemoryPath::KeyTiles
            && arithmetic == oi_kit_inference_nn::AttentionArithmetic::InputScores
            && element == TensorElementType::Bf16
            && cfg!(all(feature = "metal", not(feature = "cuda")))
            && device == Some(safemlx::DeviceType::Gpu)
        {
            for (name, dimensions) in [
                ("bf16_softmax_lanes", vec![batch, query_heads, tile.0, 4, 2]),
                (
                    "bf16_value_lanes",
                    vec![batch, query_heads, tile.0, value_width, 4, 2],
                ),
            ] {
                result.storage.push(allocation(
                    name,
                    bytes(&dimensions, 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            }
        }
        result.missing.push(format!("selected {path:?}: lazy graph retention follows tile evaluation policy; tile count and overlap require lifetime composition"));
        if key_tiled {
            let possible_device = device.or(Some(safemlx::DeviceType::Gpu));
            let query_rows =
                attention::input_score_key_query_tile(batch, queries, float32, possible_device);
            let groups = if query_rows > 1 {
                let tail = queries % query_rows as u64;
                let smallest_tile = if tail == 0 { query_rows } else { tail as usize };
                result.missing.push(format!("Metal can batch up to {query_rows} query rows per key tile with shared K/V views; native layout copies depend on bound strides"));
                attention::input_score_batched_key_tile_group(smallest_tile)
            } else {
                attention::input_score_key_tile_batch(queries, float32, possible_device)
            };
            if groups > 1 {
                result.missing.push(format!("each storage payload describes one key tile; up to {groups} key-tile graphs may remain live until grouped evaluation"));
            }
        }
    }
    Ok(())
}
