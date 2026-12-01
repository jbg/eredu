//! Group selection and packed grouped-projection implementations.

use oi_kit_inference_checkpoint::WeightQuantization;
use oi_kit_inference_nn::{GatedProductPolicy, TensorParallelGroupedOutput};

use oi_kit_inference_backend_mlx_macros::PhysicalParameters;
use safemlx::{
    error::Exception,
    ops::{
        arange, argpartition_axis, concatenate_axis, gather_qmm_with_mode,
        indexing::{scatter_single, take_along_axis, topk_axis, NewAxis, TryIndexOp},
        matmul, quantized_matmul_with_mode, quantized_packed_dimension, r#where, softmax_axis,
        sum_axis, zeros_dtype, QuantizationMode,
    },
    Array, Dtype, Stream,
};

use crate::{
    module::PhysicalParam,
    native_quantization::{native_grouped_linear_from_array, NativeQuantizedTensor},
};

use super::grouping::{
    gather_grouped_rows, gather_selection_values, grouped_matmul, topk_group_plan,
    GroupedProjectionRows, GroupedSelectionPlan,
};
use super::layers::relu2;

/// Applies one affine- or MXFP4-packed group projection to group-major rows.
///
/// The packed weight and its metadata keep the group dimension leading, so
/// this is usable by any checkpoint layout once split groups have been
/// assembled into `[groups, output, input]` banks.
mod gated_product;
mod packed_linear;
mod relu2;
pub(super) mod selection;
mod units;
use units::observe_units;
pub(crate) use units::NativeGroupedUnitObserver;

pub use gated_product::PackedGatedProductGroups;
pub use packed_linear::packed_grouped_linear;
pub use relu2::PackedRelu2Groups;
pub(crate) use selection::{restore_grouped_slots, weighted_group_sum, GroupSelectionOutput};
pub use selection::{TopKGroupScoring, TopKGroupSelector, TopKGroupSelectorConfig};
