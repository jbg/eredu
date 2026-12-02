//! Uninhabited topology resources for single-device backends.
//!
//! A backend whose communication group and route are [`Infallible`] receives
//! every collective operation trait from blanket implementations here; no
//! collective submission can be reached because no group or route exists.

use std::{convert::Infallible, marker::PhantomData};

use oi_kit_inference_nn::{Error, NeuralBackend};

use crate::{
    checkpoint_mechanisms::unit_binding::ComponentPreparationScope,
    communication::{
        pipeline::ComponentPipelineMechanisms, BoundaryTensorDtype, BroadcastBackend,
        CommunicationAuthority, CommunicationBackend, CommunicationManifest,
        CommunicationTensorMetadata, FailureAgreementBackend, PartitionTensorAllocator,
        PipelineActivationDtype, PointToPointBackend, RankCommunication,
        RankCommunicationResources, RoleExactBoundaryValue, SumReductionBackend,
        UnevenGatherBackend,
    },
    BackendFailure, BoundedCompletionOutcome, BoundedCompletionWait, CollectiveGroupId, Submission,
};

use super::LocalComponentStorage;

/// Uninhabited rank communication of backend `B` with tensor metadata `M`.
pub struct NoRank<B, M>(Infallible, PhantomData<fn() -> (B, M)>);

impl<B, M> RankCommunication for NoRank<B, M>
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
    M: CommunicationTensorMetadata<B> + 'static,
{
    type Backend = B;
    type Group = Infallible;
    type Route = Infallible;
    type Metadata = M;
    type Parallel = Infallible;
    type Error = BackendFailure;

    fn bound_group(&self, _: CollectiveGroupId) -> Option<&Infallible> {
        match self.0 {}
    }
    fn tensor_context(&self, _: CollectiveGroupId) -> Option<Infallible> {
        match self.0 {}
    }
    fn coordinated_tensor_context(&self, _: CollectiveGroupId) -> Option<Infallible> {
        match self.0 {}
    }
    fn into_rank_resources(
        self,
        _: &CommunicationManifest,
    ) -> Result<RankCommunicationResources<B, Infallible, Infallible, M>, BackendFailure> {
        match self.0 {}
    }
}

/// Uninhabited pipeline allocation and execution of backend `B` with native scope `S`.
pub struct NoPipeline<B, S>(Infallible, PhantomData<fn() -> (B, S)>);

impl<B: NeuralBackend, S> PartitionTensorAllocator<B> for NoPipeline<B, S> {
    fn tensor_placeholder(
        &mut self,
        _: &[i32],
        _: BoundaryTensorDtype,
        _: PipelineActivationDtype,
        _: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match self.0 {}
    }
}

impl<B, S> ComponentPipelineMechanisms<B> for NoPipeline<B, S>
where
    B: CommunicationBackend + LocalComponentStorage,
    S: ComponentPreparationScope,
{
    type Scope = S;

    fn begin(&self, _: Vec<B::Tensor>) -> Result<S, BackendFailure> {
        match self.0 {}
    }

    fn complete_outputs(
        &self,
        _: Vec<B::Tensor>,
        _: &CommunicationAuthority,
        _: BoundedCompletionWait,
        _: &B::Executor,
    ) -> Result<BoundedCompletionOutcome, BackendFailure> {
        match self.0 {}
    }

    fn settle_values<'a>(values: impl Iterator<Item = &'a B::Tensor>) -> Result<(), BackendFailure>
    where
        B::Tensor: 'a,
    {
        B::settle_local_values(values)
    }
}

impl<B> PointToPointBackend for B
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
{
    fn send_receive(
        _: Vec<RoleExactBoundaryValue<B::Tensor>>,
        route: &Infallible,
        _: &B::Executor,
    ) -> Result<Submission<Vec<B::Tensor>, B::CommunicationCompletion>, B::CommunicationError> {
        match *route {}
    }
}

impl<B> BroadcastBackend for B
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
{
    fn broadcast(
        _: B::Tensor,
        _: usize,
        group: &Infallible,
        _: &B::Executor,
    ) -> Result<Submission<B::Tensor, B::CommunicationCompletion>, B::CommunicationError> {
        match *group {}
    }
}

impl<B> FailureAgreementBackend for B
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
{
    type FailureAgreementOutput = Infallible;

    fn agree_success(
        _: bool,
        _: Option<[u64; 8]>,
        group: &Infallible,
        _: &B::Executor,
    ) -> Result<Submission<Infallible, B::CommunicationCompletion>, B::CommunicationError> {
        match *group {}
    }

    fn resolve_failure_agreement(output: Infallible) -> Result<bool, B::CommunicationError> {
        match output {}
    }
}

impl<B> SumReductionBackend for B
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
{
    fn all_reduce_sum(
        _: B::Tensor,
        group: &Infallible,
        _: &B::Executor,
    ) -> Result<Submission<B::Tensor, B::CommunicationCompletion>, B::CommunicationError> {
        match *group {}
    }
}

impl<B> UnevenGatherBackend for B
where
    B: CommunicationBackend<CommunicationGroup = Infallible, CommunicationRoute = Infallible>,
{
    fn all_gather_uneven(
        _: B::Tensor,
        _: &[usize],
        _: usize,
        group: &Infallible,
        _: &B::Executor,
    ) -> Result<Submission<B::Tensor, B::CommunicationCompletion>, B::CommunicationError> {
        match *group {}
    }
}
