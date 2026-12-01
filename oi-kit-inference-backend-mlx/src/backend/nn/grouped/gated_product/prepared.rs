//! Fixed-shape Metal execution for complete slot-ordered routed FFNs.

use super::super::super::{gated_arithmetic, matrix};
use super::*;
use crate::native_quantization::{routed_decode_projection, RoutedDecodeActivation};
use oi_kit_inference_checkpoint::GgmlType;
use oi_kit_inference_nn::LinearRowLayout;
use safemlx::{transforms::graph_replay::ReplayGraph, DeviceType};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotEncoding {
    Integer([GgmlType; 2]),
    Bfloat16,
    NvFp4(LinearRowLayout),
}

#[derive(Debug, Clone, Default)]
pub(super) enum PreparedDecode {
    #[default]
    Unrecorded,
    Unsupported,
    Ready {
        plan: Arc<ReplayGraph>,
        policy: GatedProductPolicy,
        encoding: SlotEncoding,
    },
}

impl PreparedDecode {
    fn run(
        &mut self,
        bindings: &[&Array],
        encoding: SlotEncoding,
        policy: GatedProductPolicy,
        coefficients: &Array,
        stream: &Stream,
        project: impl FnOnce() -> Result<Array, Exception>,
    ) -> Result<Option<Array>, Exception> {
        if let Self::Ready {
            plan,
            policy: previous,
            encoding: storage,
        } = self
        {
            if *previous == policy && *storage == encoding {
                if let Some(mut outputs) = plan.apply(bindings, stream)? {
                    return Ok(outputs.pop());
                }
            }
        }
        let projected = project()?.expand_dims(0, stream)?;
        let output = sum_slots(&projected, coefficients, stream)?;
        if matches!(self, Self::Unrecorded) {
            const KERNELS: &[&str] = &[
                "gguf_integer_dot_activations",
                "gguf_integer_dot_projection",
                "gguf_gated_dot_activations",
                "bf16_dense_tile",
                "bf16_nvfp4_tile",
                "bf16_softcapped_silu",
            ];
            *self = ReplayGraph::record(bindings, &[&output], stream, KERNELS, &[])?.map_or(
                Self::Unsupported,
                |graph| Self::Ready {
                    plan: Arc::new(graph),
                    policy,
                    encoding,
                },
            );
        }
        Ok(Some(output))
    }
}

impl PackedGatedProductGroups {
    pub(super) fn try_prepared_decode(
        &mut self,
        hidden: &Array,
        indices: &Array,
        coefficients: &Array,
        stream: &Stream,
    ) -> Result<Option<Array>, Exception> {
        if hidden.shape() != [1, self.hidden_dim]
            || indices.ndim() != 2
            || !matches!(indices.dtype(), Dtype::Int32 | Dtype::Uint32)
            || indices.dim(0) != 1
            || !(1..=32).contains(&indices.dim(1))
            || coefficients.shape() != indices.shape()
            || coefficients.dtype() != Dtype::Float32
            || self.reduction != oi_kit_inference_nn::GroupReduction::Sum
            || self.gate_up_proj_bias.as_ref().is_some()
            || self.down_proj_bias.as_ref().is_some()
            || self.native_fp8
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let slots = indices.dim(1);
        let gate_weights = self.gate_up_proj.as_ref();
        let down_weights = self.down_proj.as_ref();
        let gate_shape = [self.group_count, 2 * self.intermediate_dim, self.hidden_dim];
        let down_shape = [self.group_count, self.hidden_dim, self.intermediate_dim];
        let policy = self.policy;
        if let (Some(gate), Some(down), Some((gate_cap, up_cap))) = (
            self.gate_up_iquant.and_then(packed_routed_encoding),
            self.down_iquant.and_then(packed_routed_encoding),
            self.ordered_projection_softcaps(),
        ) {
            if hidden.dtype() != Dtype::Float32
                || gate_weights.dtype() != Dtype::Uint8
                || down_weights.dtype() != Dtype::Uint8
            {
                return Ok(None);
            }
            return self.prepared_decode.run(
                &[hidden, indices, coefficients, gate_weights, down_weights],
                SlotEncoding::Integer([gate, down]),
                policy,
                coefficients,
                stream,
                || {
                    let groups = indices
                        .reshape(&[slots], stream)?
                        .as_dtype(Dtype::Int32, stream)?;
                    let gate_up = routed_decode_projection(
                        hidden,
                        gate_weights,
                        gate_shape,
                        gate,
                        &groups,
                        RoutedDecodeActivation::Shared,
                        stream,
                    )?;
                    routed_decode_projection(
                        &gate_up,
                        down_weights,
                        down_shape,
                        down,
                        &groups,
                        RoutedDecodeActivation::Softcapped {
                            gate: gate_cap,
                            up: up_cap,
                        },
                        stream,
                    )
                },
            );
        }
        let Some((gate_cap, up_cap)) = gated_arithmetic::bf16_lookup_softcaps(policy) else {
            return Ok(None);
        };
        if hidden.dtype() != Dtype::Bfloat16
            || self.gate_up_iquant.is_some()
            || self.down_iquant.is_some()
            || self.hidden_dim % 32 != 0
            || self.intermediate_dim % 32 != 0
        {
            return Ok(None);
        }
        let (encoding, gate, down) = match (self.gate_up_affine, self.down_affine) {
            (None, None)
                if gate_weights.dtype() == Dtype::Bfloat16
                    && down_weights.dtype() == Dtype::Bfloat16
                    && gate_weights.shape() == gate_shape
                    && down_weights.shape() == down_shape
                    && gate_shape[1] >= 64
                    && down_shape[1] >= 64 =>
            {
                (SlotEncoding::Bfloat16, None, None)
            }
            (Some(WeightQuantization::NvFp4), Some(WeightQuantization::NvFp4))
                if self.nvfp4.iter().all(|decoder| decoder.outer_factor) =>
            {
                let (Some(gate_scales), Some(gate_global), Some(down_scales), Some(down_global)) = (
                    self.gate_up_proj_scales.as_ref(),
                    self.gate_up_proj_global_scale.as_ref(),
                    self.down_proj_scales.as_ref(),
                    self.down_proj_global_scale.as_ref(),
                ) else {
                    return Err(Exception::custom(
                        "NVFP4 slot projection requires both scale bindings",
                    ));
                };
                let [gate_decoder, down_decoder] = &mut self.nvfp4;
                let layout = self.gate_up_row_layout;
                let gate = gate_decoder.slot_tile(
                    gate_weights,
                    gate_scales,
                    gate_global,
                    gate_shape,
                    layout,
                    stream,
                )?;
                let down = down_decoder.slot_tile(
                    down_weights,
                    down_scales,
                    down_global,
                    down_shape,
                    LinearRowLayout::Contiguous,
                    stream,
                )?;
                (SlotEncoding::NvFp4(layout), Some(gate), Some(down))
            }
            _ => return Ok(None),
        };
        // Validate every invocation, including replay. Both matrix products consume
        // the same bounded indices and keep their original selection order.
        let groups = matrix::validate_projection_groups(
            &indices.reshape(&[slots], stream)?,
            slots,
            self.group_count,
            stream,
        )?;
        let factors = gated_arithmetic::bf16_gate_factors(gate_cap, up_cap, stream)?;
        let mut bindings: smallvec::SmallVec<[&Array; 11]> = smallvec::smallvec![
            hidden,
            &groups,
            coefficients,
            gate_weights,
            down_weights,
            &factors[0],
            &factors[1]
        ];
        for tile in [&gate, &down].into_iter().flatten() {
            bindings.extend([tile.scales, tile.palette]);
        }
        self.prepared_decode
            .run(&bindings, encoding, policy, coefficients, stream, || {
                let gate_up =
                    matrix::bf16_group_tile(hidden, gate_weights, &groups, false, gate, stream)?;
                let width = self.intermediate_dim;
                let activated = gated_arithmetic::bf16_gate_product(
                    &gate_up.try_index_device((.., ..width), stream)?,
                    &gate_up.try_index_device((.., width..), stream)?,
                    &factors,
                    stream,
                )?;
                matrix::bf16_group_tile(&activated, down_weights, &groups, false, down, stream)
            })
    }
}
