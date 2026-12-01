//! Backend-owned logical groups layered over native MLX communication groups.

use oi_kit_inference_core::communication::CommunicationOperation;
use oi_kit_inference_core::communication::{
    CommunicationCompletionPolicy, CommunicationGroupDescriptor, CommunicationGroupRequirements,
    CommunicationOperationRequirement,
};
use oi_kit_inference_core::{checkpoint::TensorDtype, CollectiveGroupId};
use safemlx::{
    distributed as native,
    error::{Exception, Result},
    ops::{
        concatenate_axis, indexing::TryIndexMutOp, indexing::TryIndexOp, stack_axis, zeros_dtype,
    },
    Array, Dtype, Stream,
};

mod collectives;
mod handle;
mod point_to_point;
mod status;

pub(crate) use status::independent_status_members;

pub use collectives::{all_gather, all_sum, all_to_all_v};
pub(crate) use collectives::{
    all_gather_for, all_gather_unchecked, all_sum_for, payload_free_all_sum_for,
};
pub use handle::Group;
pub(crate) use point_to_point::{broadcast_boundary_frame, recv_like};
pub use point_to_point::{recv, send};
