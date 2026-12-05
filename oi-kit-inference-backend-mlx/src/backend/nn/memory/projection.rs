//! Storage facts for the selected MLX projection path.
use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_nn::{mechanism_memory::*, Error, TensorElementType};

use super::{allocation, bytes};
use crate::backend::nn::{fp8, native_quantization, nvfp4};

pub(super) fn record(
    result: &mut MechanismMemoryContract,
    invocation: &MechanismInvocation,
    device: Option<safemlx::DeviceType>,
    projection_pre_bias_element: Option<TensorElementType>,
) -> Result<(), Error> {
    let MechanismInvocation::Projection {
        rows,
        input,
        output,
        format,
        element,
        weight_element,
        bias,
        bias_element,
        arithmetic,
    } = *invocation
    else {
        unreachable!("dispatched projection invocation")
    };
    if let oi_kit_inference_nn::LinearArithmetic::Compute(compute) = arithmetic {
        if compute != element {
            for (name, dimensions) in [
                ("projection_compute_input", vec![rows, input]),
                ("projection_compute_output", vec![rows, output]),
            ] {
                result.storage.push(allocation(
                    name,
                    bytes(&dimensions, element_bytes(compute))?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            }
        }
    }
    if matches!(
        arithmetic,
        oi_kit_inference_nn::LinearArithmetic::ChannelMajorAffine
            | oi_kit_inference_nn::LinearArithmetic::RowMajorAffine
    ) {
        for (name, dimensions, scalar, role) in [
            (
                "channel_affine_input_layout",
                vec![rows, input],
                element_bytes(element),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_weight_layout",
                vec![output, input],
                weight_element.map(element_bytes).unwrap_or(4),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_host_output",
                vec![rows, output],
                element_bytes(element),
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_fp32_input",
                vec![rows, input],
                4,
                MechanismStorageRole::Scratch,
            ),
            (
                "channel_affine_fp32_weight",
                vec![output, input],
                4,
                MechanismStorageRole::ParameterConversion,
            ),
            (
                "channel_affine_fp32_output",
                vec![rows, output],
                4,
                MechanismStorageRole::Scratch,
            ),
        ] {
            let mut storage = allocation(
                name,
                bytes(&dimensions, scalar)?,
                role,
                StorageRetention::Unknown,
            );
            storage.payload.lower = 0;
            storage.capacity = MechanismBytes::unknown(0);
            storage.backing = MechanismBacking::Unknown;
            storage.detail = "conditional ordered-affine layout, CPU host output or FP32 fallback storage; exact branch needs bound dtype/layout and, for channel-major arithmetic, batch/time shape".into();
            if name == "channel_affine_host_output" {
                storage.placement = MechanismPlacement::Host;
            }
            result.storage.push(storage);
        }
        result.missing.push("ordered-affine layout sharing and retained fallback promotion need bound storage; channel-major singleton selection additionally needs batch/time shape, not flattened rows alone".into());
    }
    match format {
        LinearFormat::Dense => {
            if arithmetic.compute_element().unwrap_or(element) == TensorElementType::F32
                && matches!(
                    weight_element,
                    Some(TensorElementType::Bf16 | TensorElementType::F16)
                )
            {
                let mut promotion = allocation(
                    "promoted_weight",
                    bytes(&[input, output], 4)?,
                    MechanismStorageRole::ParameterConversion,
                    StorageRetention::Unknown,
                );
                promotion.backing = MechanismBacking::Unknown;
                promotion.detail = "ordinary F32 activation promotion; residency registry decides whether conversion is retained by a parameter owner or invocation-local".into();
                result.storage.push(promotion);
                result.missing.push("converted weight backing/retention requires the actual resident parameter owner".into());
            } else if weight_element.is_none() {
                result
                    .missing
                    .push("dense weight dtype and any promotion storage are unknown".into());
            }
        }
        LinearFormat::Affine(_) | LinearFormat::MxFp4 => {
            result.missing.push("native packed matmul's internal activation conversions/workspace are opaque; packed parameters are borrowed".into());
            result.missing.push("packed matmul result promotion from scale and quantization-bias representations is not established; logical output representation remains conditional".into());
        }
        LinearFormat::NvFp4 => {
            let tile_rows = output.min(nvfp4::ROW_TILE as u64);
            let mut host = allocation(
                "nvfp4_host_tile",
                bytes(&[tile_rows, input], 6)?,
                MechanismStorageRole::Scratch,
                StorageRetention::NativeCompletion,
            );
            host.placement = MechanismPlacement::Host;
            let tile_element = arithmetic.compute_element().unwrap_or(element);
            let metal_decode_possible = cfg!(all(feature = "metal", not(feature = "cuda")))
                && device != Some(safemlx::DeviceType::Cpu)
                && matches!(
                    tile_element,
                    TensorElementType::F32 | TensorElementType::F16 | TensorElementType::Bf16
                );
            host.payload.lower = if metal_decode_possible {
                0
            } else {
                bytes(&[tile_rows, input], 4)?
            };
            host.capacity = MechanismBytes::unknown(host.payload.lower);
            host.detail = "Metal reads block scales for validation; checked host decoding can also require packed-row compaction and a bounded F32 tile".into();
            result.storage.push(host);
            let mut native = allocation(
                "nvfp4_native_tile",
                bytes(&[tile_rows, input], 4 + element_bytes(tile_element).max(4))?,
                MechanismStorageRole::ParameterConversion,
                StorageRetention::NativeCompletion,
            );
            native.payload.lower = bytes(&[tile_rows, input], element_bytes(tile_element))?;
            native.capacity = MechanismBytes::unknown(native.payload.lower);
            native.detail = "Metal decodes directly into the projection dtype when scale values permit; checked host decoding copies a bounded F32 tile to the device".into();
            result.storage.push(native);
        }
        LinearFormat::GgufIQuant { ggml_type, .. } => match device {
            Some(device) if native_quantization::uses_metal_device(device) => {
                use oi_kit_inference_gguf::GgmlType;
                if arithmetic == oi_kit_inference_nn::LinearArithmetic::GgmlBlockDot
                    && element == TensorElementType::F32
                    && !(ggml_type == GgmlType::Q5_0
                        && native_quantization::fused_q5_decode(rows, input))
                {
                    let (width, _) = ggml_type.block_and_bytes().map_err(Error::backend)?;
                    let blocks = input / width;
                    let code_bytes = if ggml_type == GgmlType::Q8_0
                        && native_quantization::dense_q8_matrix_tile(rows)
                    {
                        2
                    } else {
                        1
                    };
                    let mut codes = allocation(
                        "activation_codes",
                        bytes(&[rows, input], code_bytes)?,
                        MechanismStorageRole::Scratch,
                        StorageRetention::Evaluation,
                    );
                    if rows == 8 && code_bytes == 2 {
                        // A short causal append can request the scalar Q8 path.
                        codes.payload.lower = bytes(&[rows, input], 1)?;
                        codes.capacity.lower = codes.payload.lower;
                    }
                    result.storage.push(codes);
                    for (name, payload) in [
                        ("activation_scales", bytes(&[rows, blocks], 4)?),
                        (
                            "activation_block_sums",
                            bytes(&[rows, blocks, if width == 32 { 1 } else { 8 }], 4)?,
                        ),
                    ] {
                        result.storage.push(allocation(
                            name,
                            payload,
                            MechanismStorageRole::Scratch,
                            StorageRetention::Evaluation,
                        ));
                    }
                }
                result.missing.push("GGUF direct Metal kernel register/threadgroup scratch is native-private; no full dense weight conversion".into());
            }
            Some(_) => {
                let mut row = allocation(
                    "decoded_weight_row",
                    bytes(&[input], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::NativeCompletion,
                );
                row.placement = MechanismPlacement::Host;
                row.detail = "ordinary GGUF fallback decodes one F32 weight row at a time".into();
                result.storage.push(row);
                let mut output = allocation(
                    "host_projection_output",
                    bytes(&[rows, output], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::NativeCompletion,
                );
                output.placement = MechanismPlacement::Host;
                result.storage.push(output);
                if element != TensorElementType::F32 {
                    result.storage.push(allocation(
                        "float32_activation",
                        bytes(&[rows, input], 4)?,
                        MechanismStorageRole::Scratch,
                        StorageRetention::Evaluation,
                    ));
                }
            }
            None => result.missing.push(
                "GGUF device selection is unknown (direct Metal vs host row-wise decoding)".into(),
            ),
        },
        LinearFormat::E4M3BlockFp8(_) => {
            result.storage.push(allocation(
                "fp8_activations",
                bytes(&[rows, input], 1)?,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            ));
            result.storage.push(allocation(
                "fp8_activation_scales",
                bytes(&[rows, input.div_ceil(fp8::SCALE_BLOCK as u64)], 4)?,
                MechanismStorageRole::Scratch,
                StorageRetention::Evaluation,
            ));
            if device == Some(safemlx::DeviceType::Cpu) {
                result.storage.push(allocation(
                    "dequantized_weight",
                    bytes(&[output, input], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
                result.storage.push(allocation(
                    "dequantized_activations",
                    bytes(&[rows, input], 4)?,
                    MechanismStorageRole::Scratch,
                    StorageRetention::Evaluation,
                ));
            } else if device.is_none() {
                result.missing.push(
                    "FP8 CPU fallback dequantized weight/input depends on selected device".into(),
                );
            }
        }
    }
    if bias {
        let scalar = projection_pre_bias_element.unwrap_or_else(|| {
            result
                .values
                .iter()
                .find(|value| value.name == "output")
                .expect("projection output")
                .element
        });
        result.storage.push(allocation(
            "pre_bias_output",
            bytes(&[rows, output], element_bytes(scalar))?,
            MechanismStorageRole::Scratch,
            StorageRetention::Evaluation,
        ));
        if format == LinearFormat::Dense && weight_element.is_none()
            || matches!(format, LinearFormat::Affine(_) | LinearFormat::MxFp4)
            || matches!(format, LinearFormat::GgufIQuant { .. }) && device.is_none()
        {
            let pre_bias = result.storage.last_mut().expect("pre-bias output");
            pre_bias.payload = MechanismBytes::unknown(0);
            pre_bias.capacity = MechanismBytes::unknown(0);
        }
        if bias_element.is_none() {
            result.missing.push("ordinary bias dtype can further promote the final output; inspect its bound parameter metadata".into());
            if let Some(output) = result
                .storage
                .iter_mut()
                .find(|storage| storage.name == "output")
            {
                output.payload.upper = None;
            }
        }
    }
    Ok(())
}
