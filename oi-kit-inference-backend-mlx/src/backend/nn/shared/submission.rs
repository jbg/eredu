use super::*;
use crate::backend::submission_recovery::{Recovery, Retention, Status};
use oi_kit_inference_core::communication::{
    BarrierBackend, BroadcastBackend, CommunicationBackend, CommunicationPeerCounts,
    EvenGatherBackend, FailureAgreementBackend, PointToPointBackend, RoleExactBoundaryValue,
    SumReductionBackend, UnevenGatherBackend, VariableAllToAllBackend,
};
use std::{cell::Cell, rc::Rc};

struct HostResourceNode {
    values: Vec<Box<dyn Send>>,
    next: Option<Box<HostResourceNode>>,
}

struct HostResources(Option<Box<HostResourceNode>>);

impl HostResources {
    fn new(values: Vec<Box<dyn Send>>) -> Self {
        MlxNeuralBackend::prepare_thread_retirement();
        Self(Some(Box::new(HostResourceNode { values, next: None })))
    }

    fn push(&mut self, value: Box<dyn Send>) {
        self.0
            .as_mut()
            .expect("live host resource owner")
            .values
            .push(value);
    }
}

#[derive(Default)]
struct RetiredHostResources(Option<Box<HostResourceNode>>);

impl Drop for RetiredHostResources {
    fn drop(&mut self) {
        while let Some(mut node) = self.0.take() {
            self.0 = node.next.take();
            drop(node);
        }
    }
}

thread_local! {
    static RETIRED_HOST_RESOURCES: RefCell<RetiredHostResources> = RefCell::default();
    static RECLAIMING_HOST_RESOURCES: Cell<bool> = const { Cell::new(false) };
}

impl Drop for HostResources {
    fn drop(&mut self) {
        let mut node = self.0.take();
        if node.as_ref().is_some_and(|node| node.values.is_empty()) {
            return;
        }
        let _ = RETIRED_HOST_RESOURCES.try_with(|retired| {
            if let Ok(mut retired) = retired.try_borrow_mut() {
                let mut owned = node.take().expect("one preallocated host resource node");
                owned.next = retired.0.take();
                retired.0 = Some(owned);
            }
        });
        // Recursive retirement during TLS teardown still owns its values.
        drop(node);
    }
}

impl MlxNeuralBackend {
    pub(crate) fn prepare_thread_retirement() {
        let _ = RETIRED_HOST_RESOURCES.try_with(|_| {});
    }

    pub(crate) fn thread_retirement_available() -> bool {
        RETIRED_HOST_RESOURCES.try_with(|_| ()).is_ok()
    }

    /// Reclaims this thread's retired application-owned submission resources.
    ///
    /// This ordinary host operation may run arbitrary Rust destructors and block.
    /// Polling and ordinary completion Drop defer those destructors.
    /// New submissions also call this method. Reentrant calls while inside the
    /// native runtime, calls while unwinding, and recursive reclamation are deferred.
    /// Thread exit releases terminal resources that have not yet been reclaimed.
    /// Resource destructors have ordinary Rust unwinding semantics.
    pub fn reclaim_retired_resources() {
        if !safemlx::can_reclaim_submission_resources() {
            return;
        }
        let _ = RECLAIMING_HOST_RESOURCES.try_with(|reclaiming| {
            if reclaiming.replace(true) {
                return;
            }
            struct Reset<'a>(&'a Cell<bool>);
            impl Drop for Reset<'_> {
                fn drop(&mut self) {
                    self.0.set(false);
                }
            }
            let _reset = Reset(reclaiming);
            crate::backend::submission_recovery::reap();
            let _ = safemlx::reclaim_terminal_submission_resources();
            let pending = RETIRED_HOST_RESOURCES
                .try_with(|retired| {
                    retired
                        .try_borrow_mut()
                        .ok()
                        .and_then(|mut retired| retired.0.take())
                })
                .ok()
                .flatten();
            let mut pending = RetiredHostResources(pending);
            while let Some(node) = pending.0.as_mut() {
                if let Some(value) = node.values.pop() {
                    drop(value);
                } else {
                    let mut node = pending.0.take().expect("current retired node");
                    pending.0 = node.next.take();
                    drop(node);
                }
            }
            crate::backend::ordinary_retirement::reclaim();
        });
    }
}

struct SubmissionResources {
    event: RefCell<Option<Rc<Event>>>,
    _arrays: Vec<Array>,
    additional: RefCell<HostResources>,
    children: Cell<usize>,
    failed: Cell<bool>,
}

impl Retention for SubmissionResources {
    fn observe(&self, status: Status) {
        if status.failed || status.blocked {
            self.failed.set(true);
        }
    }
}

struct ConsumerResources {
    owner: Rc<SubmissionResources>,
    _stream: Stream,
}

impl ConsumerResources {
    fn new(owner: &Rc<SubmissionResources>, stream: &Stream) -> Self {
        owner.children.set(
            owner
                .children
                .get()
                .checked_add(1)
                .expect("consumer ticket overflow"),
        );
        Self {
            owner: Rc::clone(owner),
            _stream: stream.clone(),
        }
    }
}

impl Retention for ConsumerResources {
    fn observe(&self, status: Status) {
        self.owner.observe(status);
    }
}

impl Drop for ConsumerResources {
    fn drop(&mut self) {
        self.owner.children.set(self.owner.children.get() - 1);
    }
}

struct ConsumerUnwind<'a>(&'a Cell<bool>);
impl Drop for ConsumerUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.set(true);
        }
    }
}

/// Exact MLX completion retaining every Rust-side submission resource.
pub struct MlxSubmissionCompletion {
    event: Rc<Event>,
    retained: Recovery<Rc<SubmissionResources>>,
}

impl MlxSubmissionCompletion {
    fn new(event: Event, retained: Recovery<Rc<SubmissionResources>>) -> Self {
        let event = Rc::new(event);
        *retained.retention().event.borrow_mut() = Some(Rc::clone(&event));
        Self { event, retained }
    }
    fn check_native_status(&self) -> Result<bool, safemlx::error::Exception> {
        crate::backend::submission_recovery::reap();
        let status = self.retained.progress();
        if status.failed || status.blocked || self.retained.retention().failed.get() {
            Err(safemlx::error::Exception::custom(
                "native submission failed; unresolved resources remain retained",
            ))
        } else {
            Ok(status.settled && self.retained.retention().children.get() == 0)
        }
    }

    fn retain<T: Send + 'static>(&self, value: T) {
        self.retained
            .retention()
            .additional
            .borrow_mut()
            .push(Box::new(value));
    }

    /// Orders a consumer stream after this exact completion. Cross-device
    /// dependencies wait on the host because MLX events are device-local.
    pub fn wait_on(&self, stream: &Stream) -> Result<(), safemlx::error::Exception> {
        self.check_native_status()?;
        let owner = self.retained.retention();
        if let Some(producer) = self.event.device()? {
            if producer != stream.get_device()? {
                let result = self.event.synchronize();
                if result.is_err() {
                    owner.failed.set(true);
                }
                return result;
            }
        }
        let mut child = Recovery::begin(ConsumerResources::new(owner, stream))?;
        let _unwind = ConsumerUnwind(&owner.failed);
        let result = self.event.wait_on(stream);
        if result.is_err() {
            owner.failed.set(true);
        }
        child.seal();
        let status = child.progress();
        if status.failed || status.blocked {
            return Err(safemlx::error::Exception::custom(
                "consumer dependency failed; native resources remain retained",
            ));
        }
        result
    }
}

impl Completion for MlxSubmissionCompletion {
    type Error = safemlx::error::Exception;

    fn resources_releasable(&self) -> bool {
        safemlx::try_with_submission_retirement(|| {
            crate::backend::submission_recovery::reap();
            self.retained.progress().settled && self.retained.retention().children.get() == 0
        })
        .unwrap_or(false)
    }

    fn is_complete(&self) -> Result<bool, Self::Error> {
        safemlx::try_with_submission_retirement(|| {
            if !self.check_native_status()? {
                return Ok(false);
            }
            let complete = self.event.is_complete()?;
            Ok(complete && self.check_native_status()?)
        })
        .unwrap_or(Ok(false))
    }

    fn wait(&self) -> Result<(), Self::Error> {
        while !self.is_complete()? {
            std::thread::yield_now();
        }
        Ok(())
    }
}

impl SubmissionBackend for MlxNeuralBackend {
    type Executor = Stream;
    type OwnedExecutor = Stream;
    type Completion = MlxSubmissionCompletion;

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    fn bind_prefill_workspace(
        executor: &Stream,
        grant: Rc<dyn oi_kit_inference_core::backend::PrefillWorkspace>,
    ) -> Option<Box<dyn std::any::Any>> {
        crate::backend::nn::prefill_workspace::bind(executor, grant)
    }

    fn fork_executors(
        executor: &Self::Executor,
        count: usize,
    ) -> Result<Vec<Self::OwnedExecutor>, safemlx::error::Exception> {
        if count <= 1 {
            return Ok((0..count).map(|_| executor.clone()).collect());
        }
        let device = executor.get_device()?;
        Ok((0..count)
            .map(|_| Stream::new_with_device(&device))
            .collect())
    }

    fn submit<'a, I>(
        _executor: &Self::Executor,
        values: I,
    ) -> Result<Self::Completion, safemlx::error::Exception>
    where
        MlxTensor: 'a,
        I: IntoIterator<Item = &'a MlxTensor>,
    {
        Self::reclaim_retired_resources();
        let arrays = values
            .into_iter()
            .map(|value| value.as_array().clone())
            .collect();
        let mut retained = Recovery::begin(Rc::new(SubmissionResources {
            event: RefCell::new(None),
            _arrays: arrays,
            additional: RefCell::new(HostResources::new(Vec::new())),
            children: Cell::new(0),
            failed: Cell::new(false),
        }))?;
        let event = safemlx::transforms::async_eval_with_event(retained.retention()._arrays.iter());
        retained.seal();
        let completion = MlxSubmissionCompletion::new(event?, retained);
        completion.check_native_status()?;
        Ok(completion)
    }

    fn order_after(
        completion: &Self::Completion,
        executor: &Self::Executor,
    ) -> Result<(), safemlx::error::Exception> {
        completion.wait_on(executor)
    }

    fn retain_until_complete<T: Send + 'static>(
        _executor: &Self::Executor,
        completion: &Self::Completion,
        value: T,
    ) -> Result<(), <Self::Completion as Completion>::Error> {
        completion.retain(value);
        Ok(())
    }
}

const MLX_COMMUNICATION_MAX_ELEMENTS: usize = i32::MAX as usize;

#[derive(Clone, Copy)]
enum MlxCommunicationDtypes {
    Floating,
    FloatingAndI32,
    FloatingI32AndU32,
}

impl MlxCommunicationDtypes {
    fn admits(self, dtype: Dtype) -> bool {
        let floating = matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16);
        match self {
            Self::Floating => floating,
            Self::FloatingAndI32 => floating || dtype == Dtype::Int32,
            Self::FloatingI32AndU32 => floating || matches!(dtype, Dtype::Int32 | Dtype::Uint32),
        }
    }
}

fn validate_communication_tensor(
    value: &Array,
    dtypes: MlxCommunicationDtypes,
) -> Result<(), safemlx::error::Exception> {
    if !dtypes.admits(value.dtype()) {
        return Err(safemlx::error::Exception::custom(format!(
            "MLX communication does not advertise dtype {:?}",
            value.dtype()
        )));
    }
    if value.ndim() > i32::MAX as usize || value.size() > MLX_COMMUNICATION_MAX_ELEMENTS {
        return Err(safemlx::error::Exception::custom(
            "MLX communication tensor exceeds advertised rank or element limits",
        ));
    }
    Ok(())
}

fn validate_route_bundle(
    values: &[MlxTensor],
    route: &CommunicationRouteRealization,
) -> Result<(), safemlx::error::Exception> {
    let requirement = route.descriptor().requirement();
    let limits = requirement.limits().ok_or_else(|| {
        safemlx::error::Exception::custom("point-to-point route has no tensor limits")
    })?;
    if values.is_empty() || values.len() > limits.max_tensors() {
        return Err(safemlx::error::Exception::custom(format!(
            "point-to-point route bundle has {} tensors, expected 1..={}",
            values.len(),
            limits.max_tensors()
        )));
    }
    for value in values {
        let array = value.as_array();
        validate_communication_tensor(array, MlxCommunicationDtypes::FloatingI32AndU32)?;
        let dtype = crate::tensor::portable_dtype(array.dtype());
        if !requirement.dtypes().contains(&dtype) {
            return Err(safemlx::error::Exception::custom(format!(
                "point-to-point route does not admit dtype {dtype:?}"
            )));
        }
        if array.ndim() > limits.max_tensor_rank() || array.size() > limits.max_tensor_elements() {
            return Err(safemlx::error::Exception::custom(format!(
                "point-to-point placeholder shape {:?} exceeds route limits",
                array.shape()
            )));
        }
    }
    Ok(())
}

fn collective_completion(
    input: Array,
    output: &Array,
    group: &Group,
    executor: &Stream,
    count_buffers: Vec<Vec<usize>>,
) -> Result<MlxCommunicationCompletion, safemlx::error::Exception> {
    MlxCommunicationCompletion::submit(
        [output],
        vec![input, output.clone()],
        count_buffers,
        vec![group.clone()],
        Vec::new(),
        vec![executor.clone()],
    )
}

impl CommunicationBackend for MlxNeuralBackend {
    type CommunicationGroup = Group;
    type CommunicationRoute = CommunicationRouteRealization;
    type CommunicationCompletion = MlxCommunicationCompletion;
    type CommunicationError = safemlx::error::Exception;

    fn submit_local_dependencies<'a, I>(
        values: I,
        executor: &Self::Executor,
    ) -> Result<Submission<(), Self::CommunicationCompletion>, Self::CommunicationError>
    where
        Self::Tensor: 'a,
        I: IntoIterator<Item = &'a Self::Tensor>,
    {
        let outputs = values
            .into_iter()
            .map(|value| value.as_array().clone())
            .collect::<Vec<_>>();
        let retained = outputs.clone();
        let completion = MlxCommunicationCompletion::submit(
            outputs.iter(),
            retained,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![executor.clone()],
        )?;
        Ok(Submission {
            output: (),
            completion,
        })
    }
}

/// Mechanical tensor metadata used by the backend-neutral partition driver.
#[derive(Debug, Clone, Copy, Default)]
pub struct MlxCommunicationTensorMetadata;

impl oi_kit_inference_core::communication::CommunicationTensorMetadata<MlxNeuralBackend>
    for MlxCommunicationTensorMetadata
{
    fn dtype(&self, tensor: &MlxTensor) -> TensorDtype {
        crate::tensor::portable_dtype(tensor.as_array().dtype())
    }

    fn shape(&self, tensor: &MlxTensor) -> Vec<usize> {
        tensor
            .as_array()
            .shape()
            .iter()
            .map(|dimension| usize::try_from(*dimension).unwrap_or(usize::MAX))
            .collect()
    }
}

impl SumReductionBackend for MlxNeuralBackend {
    fn all_reduce_sum(
        value: MlxTensor,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxTensor, MlxCommunicationCompletion>, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let input = value.into_array();
        validate_communication_tensor(&input, MlxCommunicationDtypes::FloatingAndI32)?;
        let output = crate::backend::runtime::distributed::all_sum(&input, group, executor)?;
        let completion = collective_completion(input, &output, group, executor, Vec::new())?;
        Ok(Submission {
            output: MlxTensor::from_array(output),
            completion,
        })
    }
}

impl EvenGatherBackend for MlxNeuralBackend {
    fn all_gather_even(
        value: MlxTensor,
        axis: usize,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxTensor, MlxCommunicationCompletion>, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let input = value.into_array();
        validate_communication_tensor(&input, MlxCommunicationDtypes::FloatingAndI32)?;
        let axis = i32::try_from(axis).map_err(|_| {
            safemlx::error::Exception::custom("all-gather axis does not fit in i32")
        })?;
        let output = crate::backend::distributed::all_gather_axis(&input, axis, group, executor)?;
        let completion = collective_completion(input, &output, group, executor, Vec::new())?;
        Ok(Submission {
            output: MlxTensor::from_array(output),
            completion,
        })
    }
}

impl UnevenGatherBackend for MlxNeuralBackend {
    fn all_gather_uneven(
        value: MlxTensor,
        counts: &[usize],
        axis: usize,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxTensor, MlxCommunicationCompletion>, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let input = value.into_array();
        validate_communication_tensor(&input, MlxCommunicationDtypes::Floating)?;
        let axis = i32::try_from(axis).map_err(|_| {
            safemlx::error::Exception::custom("uneven all-gather axis does not fit in i32")
        })?;
        let output = crate::backend::distributed::all_gather_uneven_axis(
            &input, axis, counts, group, executor,
        )?;
        let completion =
            collective_completion(input, &output, group, executor, vec![counts.to_vec()])?;
        Ok(Submission {
            output: MlxTensor::from_array(output),
            completion,
        })
    }
}

impl VariableAllToAllBackend for MlxNeuralBackend {
    fn variable_all_to_all(
        value: MlxTensor,
        counts: &CommunicationPeerCounts,
        axis: usize,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxTensor, MlxCommunicationCompletion>, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let input = value.into_array();
        validate_communication_tensor(&input, MlxCommunicationDtypes::FloatingAndI32)?;
        if counts.group_size() != group.size() {
            return Err(safemlx::error::Exception::custom(format!(
                "variable all-to-all has {} peer counts for group size {}",
                counts.group_size(),
                group.size()
            )));
        }
        if counts
            .send()
            .iter()
            .chain(counts.receive())
            .any(|count| *count > i32::MAX as usize)
        {
            return Err(safemlx::error::Exception::custom(
                "variable all-to-all peer count exceeds advertised i32 limit",
            ));
        }
        let all_zero = counts
            .send()
            .iter()
            .chain(counts.receive())
            .all(|count| *count == 0);
        if all_zero && group.size() > 1 {
            // A zero-element MLX result may be considered already evaluated,
            // which would omit the native collective and let this subgroup
            // advance ahead of non-empty subgroups in the same world wave.
            // Submit one private self-directed sentinel per member while
            // preserving the selected logical zero-count result exactly.
            let mut sentinel_shape = input.shape().to_vec();
            sentinel_shape[axis] = 1;
            let sentinel = zeros_dtype(&sentinel_shape, input.dtype(), executor)?;
            let mut sentinel_counts = vec![0usize; group.size()];
            sentinel_counts[group.rank()] = 1;
            let sentinel_output = crate::backend::distributed::all_to_all_v_axis(
                &sentinel,
                axis,
                &sentinel_counts,
                &sentinel_counts,
                group,
                executor,
            )?;
            let completion = collective_completion(
                sentinel,
                &sentinel_output,
                group,
                executor,
                vec![sentinel_counts],
            )?;
            return Ok(Submission {
                output: MlxTensor::from_array(input),
                completion,
            });
        }
        let output = crate::backend::distributed::all_to_all_v_axis(
            &input,
            axis,
            counts.send(),
            counts.receive(),
            group,
            executor,
        )?;
        let completion = collective_completion(
            input,
            &output,
            group,
            executor,
            vec![counts.send().to_vec(), counts.receive().to_vec()],
        )?;
        Ok(Submission {
            output: MlxTensor::from_array(output),
            completion,
        })
    }
}

impl BroadcastBackend for MlxNeuralBackend {
    fn broadcast(
        value: MlxTensor,
        root: usize,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxTensor, MlxCommunicationCompletion>, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        if root >= group.size() {
            return Err(safemlx::error::Exception::custom(format!(
                "broadcast root {root} is outside group size {}",
                group.size()
            )));
        }
        let input = value.into_array();
        validate_communication_tensor(&input, MlxCommunicationDtypes::FloatingAndI32)?;
        // Preserve every rank's lazy predecessor graph in the submitted event.
        // A typed zero depends on the original graph without using its values.
        // Scalar F32 multiplication widens F16/BF16, and multiplying nonfinite
        // ignored values by zero would contaminate the publication with NaNs.
        let contribution = if group.rank() == root {
            input.clone()
        } else {
            let zero = safemlx::ops::zeros_dtype(input.shape(), input.dtype(), executor)?;
            safemlx::transforms::depends([&zero], [&input])?
                .pop()
                .ok_or_else(|| {
                    safemlx::error::Exception::custom("broadcast dependency returned no value")
                })?
        };
        let output = crate::backend::runtime::distributed::all_sum_for(
            oi_kit_inference_core::communication::CommunicationOperation::Broadcast,
            &contribution,
            group,
            executor,
        )?;
        let completion = MlxCommunicationCompletion::submit(
            [&output],
            vec![input, contribution, output.clone()],
            Vec::new(),
            vec![group.clone()],
            Vec::new(),
            vec![executor.clone()],
        )?;
        Ok(Submission {
            output: MlxTensor::from_array(output),
            completion,
        })
    }
}

impl BarrierBackend for MlxNeuralBackend {
    fn barrier(
        group: &Group,
        executor: &Stream,
    ) -> Result<MlxCommunicationCompletion, Self::CommunicationError> {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let token = zeros_dtype(&[], Dtype::Float32, executor)?;
        let completed = crate::backend::runtime::distributed::payload_free_all_sum_for(
            oi_kit_inference_core::communication::CommunicationOperation::Barrier,
            &token,
            group,
            executor,
        )?;
        MlxCommunicationCompletion::submit(
            [&completed],
            vec![token, completed.clone()],
            Vec::new(),
            vec![group.clone()],
            Vec::new(),
            vec![executor.clone()],
        )
    }
}

impl FailureAgreementBackend for MlxNeuralBackend {
    type FailureAgreementOutput = MlxFailureAgreement;

    fn agree_success(
        local_success: bool,
        descriptor: Option<[u64; 8]>,
        group: &Group,
        executor: &Stream,
    ) -> Result<Submission<MlxFailureAgreement, MlxCommunicationCompletion>, Self::CommunicationError>
    {
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let member_count = i32::try_from(group.size()).map_err(|_| {
            safemlx::error::Exception::custom(
                "failure-agreement group size exceeds the advertised i32 status count",
            )
        })?;
        let input = if let Some(descriptor) = descriptor {
            // Each rank owns one disjoint frame. Summing copies exact integer
            // bit patterns with zeros and therefore implements an exact gather
            // through the existing member-only bounded status protocol.
            let length = group
                .size()
                .checked_mul(MlxFailureAgreement::DESCRIPTOR_WORDS)
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| {
                    safemlx::error::Exception::custom("agreement descriptor extent exceeds i32")
                })?;
            let mut words = vec![0i32; length as usize];
            let start = group.rank() * MlxFailureAgreement::DESCRIPTOR_WORDS;
            words[start..start + MlxFailureAgreement::DESCRIPTOR_WORDS].copy_from_slice(
                &MlxFailureAgreement::descriptor_words(local_success, descriptor),
            );
            Array::from_slice(&words, &[length])
        } else {
            Array::from_slice(&[i32::from(local_success)], &[1])
        };
        let output = crate::backend::runtime::distributed::payload_free_all_sum_for(
            oi_kit_inference_core::communication::CommunicationOperation::FailureAgreement,
            &input,
            group,
            executor,
        )?;
        let completion = collective_completion(input, &output, group, executor, Vec::new())?;
        let (agreement, completion) =
            completion.with_failure_agreement(output, member_count, descriptor.is_some());
        Ok(Submission {
            output: agreement,
            completion,
        })
    }

    fn resolve_failure_agreement(
        output: Self::FailureAgreementOutput,
    ) -> Result<bool, Self::CommunicationError> {
        output.resolve()
    }
}

impl PointToPointBackend for MlxNeuralBackend {
    fn send_receive(
        values: Vec<RoleExactBoundaryValue<MlxTensor>>,
        route: &CommunicationRouteRealization,
        executor: &Stream,
    ) -> Result<Submission<Vec<MlxTensor>, MlxCommunicationCompletion>, Self::CommunicationError>
    {
        let group = route.group().ok_or_else(|| {
            safemlx::error::Exception::custom(format!(
                "world rank is not an endpoint of communication route {}",
                route.descriptor().id().value()
            ))
        })?;
        let _setup = group.begin_bounded_setup()?;
        if let Some(setup) = &_setup {
            setup.check()?;
        }
        let descriptor = route.descriptor();
        let receiving = group.rank() != descriptor.source() && descriptor.world_broadcast()
            || matches!(route.endpoint(), Some(crate::backend::runtime::distributed::topology::CommunicationRouteEndpoint::Destination));
        let peer_rank = route
            .peer_rank()
            .or(descriptor.world_broadcast().then_some(0))
            .ok_or_else(|| {
                safemlx::error::Exception::custom(format!(
                    "communication route {} endpoint has no local peer rank",
                    descriptor.id().value()
                ))
            })?;
        let logical = values
            .iter()
            .map(|value| value.tensor().clone())
            .collect::<Vec<_>>();
        validate_route_bundle(&logical, route)?;
        let mut inputs = Vec::with_capacity(values.len());
        let mut frames = Vec::with_capacity(values.len());
        let mut expected_headers = Vec::with_capacity(values.len());
        for value in values {
            let (header, tensor) = value.into_parts();
            let input = tensor.into_array();
            let bytes = input
                .view_dtype(Dtype::Uint8, executor)?
                .reshape(&[-1], executor)?;
            let header_len = i32::try_from(header.len()).map_err(|_| {
                safemlx::error::Exception::custom(
                    "boundary frame header length exceeds MLX dimensions",
                )
            })?;
            let header_array = Array::from_slice(&header, &[header_len]);
            let frame = safemlx::ops::concatenate(&[&header_array, &bytes], executor)?;
            inputs.push(input);
            frames.push(frame);
            expected_headers.push(header);
        }
        let broadcasts = if descriptor.world_broadcast() {
            Some(
                frames
                    .iter()
                    .map(|frame| {
                        crate::backend::runtime::distributed::broadcast_boundary_frame(
                            frame,
                            descriptor.source(),
                            group,
                            executor,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        let (submitted, outputs, received_headers) = if !receiving {
            let submitted = match broadcasts {
                Some(values) => values,
                None => frames
                    .iter()
                    .map(|frame| send(frame, peer_rank, group, executor))
                    .collect::<Result<Vec<_>, _>>()?,
            };
            (submitted, inputs.clone(), Vec::new())
        } else {
            let received = match broadcasts {
                Some(values) => values,
                None => frames
                    .iter()
                    .map(|placeholder| recv_like(placeholder, peer_rank, group, executor))
                    .collect::<Result<Vec<_>, _>>()?,
            };
            let mut outputs = Vec::with_capacity(received.len());
            let mut received_headers = Vec::with_capacity(received.len());
            for ((input, expected), received) in inputs.iter().zip(&expected_headers).zip(&received)
            {
                let header_len = i32::try_from(expected.len()).map_err(|_| {
                    safemlx::error::Exception::custom(
                        "boundary frame header length exceeds MLX indexing",
                    )
                })?;
                let received_header = received.try_index_device(0..header_len, executor)?;
                let payload = decode_boundary_payload(received, header_len, input, executor)?;
                outputs.push(payload);
                received_headers.push((received_header, expected.clone()));
            }
            (received.clone(), outputs, received_headers)
        };
        let mut retained = inputs;
        retained.extend(frames);
        retained.extend(outputs.iter().cloned());
        retained.extend(submitted.iter().cloned());
        let completion_outputs = submitted
            .iter()
            .chain(outputs.iter())
            .chain(received_headers.iter().map(|(header, _)| header))
            .collect::<Vec<_>>();
        let completion = MlxCommunicationCompletion::submit(
            completion_outputs,
            retained,
            Vec::new(),
            vec![group.clone()],
            vec![route.clone()],
            vec![executor.clone()],
        )?
        .with_boundary_headers(received_headers);
        Ok(Submission {
            output: outputs.into_iter().map(MlxTensor::from_array).collect(),
            completion,
        })
    }
}

/// Byte framing permits arbitrary header lengths. Copy the byte slice before
/// reinterpreting an unaligned payload: native typed kernels may round a view's
/// byte offset to an element offset even though byte-wise host reads succeed.
pub(super) fn decode_boundary_payload(
    received: &Array,
    header_len: i32,
    prototype: &Array,
    executor: &Stream,
) -> Result<Array, safemlx::error::Exception> {
    let bytes = received.try_index_device(header_len.., executor)?;
    let bytes = if (header_len as usize).is_multiple_of(prototype.item_size()) {
        bytes
    } else {
        // MLX Copy shares storage; byte arithmetic materializes an aligned
        // output while the received frame remains retained by the completion.
        bytes.add(Array::from_slice(&[0u8], &[]), executor)?
    };
    bytes
        .view_dtype(prototype.dtype(), executor)?
        .reshape(prototype.shape(), executor)
}

impl ParameterTransferBackend for MlxNeuralBackend {
    type HostBuffer = Arc<ImmutableHostTransferBuffer>;
    type Transfer = MlxSubmissionCompletion;
    type TransferError = safemlx::error::Exception;

    fn promote(
        executor: &Self::Executor,
        host: &Self::HostBuffer,
    ) -> Result<(Self::MaterializedWeight, Self::Transfer), Self::TransferError> {
        Self::reclaim_retired_resources();
        let mut retained = Recovery::begin(Rc::new(SubmissionResources {
            event: RefCell::new(None),
            _arrays: Vec::new(),
            additional: RefCell::new(HostResources::new(vec![Box::new(Arc::clone(host))])),
            children: Cell::new(0),
            failed: Cell::new(false),
        }))?;
        let submitted = host.copy_to_array(executor);
        retained.seal();
        let submitted = submitted?;
        let (weight, event) = submitted.into_parts();
        let completion = MlxSubmissionCompletion::new(event, retained);
        completion.retain(weight.clone());
        completion.check_native_status()?;
        Ok((MlxTensor::from_array(weight), completion))
    }

    fn demote(
        executor: &Self::Executor,
        weight: &Self::MaterializedWeight,
    ) -> Result<(Self::HostBuffer, Self::Transfer), Self::TransferError> {
        Self::reclaim_retired_resources();
        let mut retained = Recovery::begin(Rc::new(SubmissionResources {
            event: RefCell::new(None),
            _arrays: vec![weight.as_array().clone()],
            additional: RefCell::new(HostResources::new(Vec::new())),
            children: Cell::new(0),
            failed: Cell::new(false),
        }))?;
        let submitted = HostTransferBuffer::copy_from_array(
            weight.as_array(),
            HostTransferPolicy::Transfer,
            executor,
        );
        retained.seal();
        let submitted = submitted?;
        let (host, event) = submitted.into_parts();
        let host = Arc::new(host.freeze());
        let completion = MlxSubmissionCompletion::new(event, retained);
        completion.retain(Arc::clone(&host));
        completion.check_native_status()?;
        Ok((host, completion))
    }
}
