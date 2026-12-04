use oi_kit_inference_core::checkpoint_mechanisms::{
    CheckpointParameterBackend, ParameterTransferBackend,
};
use oi_kit_inference_core::communication::{
    BarrierBackend, CollectiveBackend, CommunicationBackend, CommunicationOperation,
    CommunicationTensorMetadata, FailureAgreementBackend, PipelineActivationDtype,
    PointToPointBackend, SumReductionBackend, UnevenGatherBackend,
};
use oi_kit_inference_core::communication::{
    RealizedCommunicationGroup, RealizedCommunicationRoute,
};
use oi_kit_inference_core::SubmissionBackend;
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use oi_kit_inference_checkpoint::{LinearFormat, SourceTensorEncoding, StoredDtype};
use oi_kit_inference_core::checkpoint_mechanisms::ParameterBindingTarget;
use oi_kit_inference_core::communication::{
    CommunicationGroupDescriptor, CommunicationGroupRequirements, CommunicationManifest,
    CommunicationOperationRequirement, CommunicationRouteDescriptor, CommunicationRouteId,
    CommunicationTensorLimits,
};
use oi_kit_inference_core::residency::parameter_binding::WeightBinding;
use oi_kit_inference_core::sampling::{PenaltyConfig, SamplingBackend, TokenDomain};
use oi_kit_inference_core::{
    cache::{
        LayerCachePolicy, MutableStateResidency, StateTensorDimension, StateTensorDtype,
        StateTensorPolicy, StateTensorRole,
    },
    checkpoint::TensorDtype,
    AttentionPolicy, CollectiveGroupId, Completion, DistributedCommitEpoch,
    DistributedCommitOutcome, DistributedCommitPhase, InputModality, InputTensorIdentity,
    LayerSchedule, Submission, TokenFilter,
};
use oi_kit_inference_core::{PreparedInputPart, PreparedInputPayload, PreparedModelInput};
use oi_kit_inference_nn::{
    AttentionCache, AttentionMask, AttentionRequest, EmbeddingOperator, EmbeddingSpec, Error,
    GatedProductPolicy, Index, LinearOperator, LinearSpec, NeuralBackend,
    NeuralOperatorCapabilities, NormalizationConstructionSpec, NormalizationOperator, PadMode,
    ParameterVisitor, ParameterVisitorMut, Parameterized, PreparedRotarySpec, RotaryOperator,
    RotaryPosition, Tensor,
};
use oi_kit_inference_runtime::{
    bind_materialized_unit, build_module_binding_plan, construct_replicated_text_session,
    construct_replicated_text_session_with_runtime, materialize_bindings,
    materialize_selected_bindings, prepare_layered_text_contract,
    prepare_partitioned_session_runtime, prepare_replicated_text_contract,
    realize_architecture_state, select_bindings, select_replicated_text_realization,
    ArchitectureBoundary, ArchitectureGroupKind, ArchitectureGroupPlacement,
    ArchitectureGroupTransport, ArchitectureMergeDestination, ArchitectureParameterDescription,
    ArchitectureParameters, ArchitecturePartition, ArchitectureStateFactory,
    BackendMechanismCapabilities, CacheResidencyPolicy, CompositeLayeredTraversalHook, DeviceState,
    DistributedExecutionPhase, ExecutionGraph, ExecutionGroupSpec, ExecutionResidency,
    ExecutionUnitAddress, ExecutionUnitLayout, LayerWeightResidency, LayeredArchitecture,
    LayeredForwardState, LayeredPartitionDriver, LayeredPartitionInput, LayeredPartitionOutput,
    LayeredTraversalHook, LayeredTraversalPoint, LayeredUnitAction, LayerwisePolicy,
    LayerwiseRuntime, LocalModelLayout, LocalTensorLayout, NoAuxiliaryBoundary,
    NoAuxiliaryBoundarySchema, NoBoundaryTransport, NoCommitAgreement, NoOutputPublisher,
    OpaqueBoundaryTransport, OpaqueCommitAgreement, OpaqueFailureAgreement,
    ParallelLayeredArchitecture, ParameterRole, PartitionBoundaryRoute, PartitionBoundaryTransport,
    PartitionCommitAgreement, PartitionCommunication, PartitionOutputPublication,
    PartitionOutputPublisher, PartitionOwnership, PartitionedExecutionPlan,
    PartitionedGroupExecutor, PartitionedLayeredArchitecture, PartitionedTextExecution,
    PartitionedTextRuntime, PipelineWireContract, PredictionDirective, ReplicatedTextArchitecture,
    ReplicatedTextMaterializationTask, ReplicatedTextOutputSelection, ReplicatedTextParameterOwner,
    ReplicatedTextParameterPresence, ReplicatedTextParameterRequirement,
    ReplicatedTextParameterRole, ReplicatedTextPhysicalSource, ReplicatedTextRequirements,
    ReplicatedTextSelectionRequest, ReplicatedTextSession, ReplicatedTextStateAccess,
    ResettableRuntimeLayerState, ResettableRuntimeState, ResidentRuntime, RuntimeLayerState,
    RuntimeState, RuntimeStateComponents, Sampler, SequentialDecisionBoundary,
    SequentialDecisionDriver, SequentialDecisionError, SequentialDecisionPlan,
    SequentialDecisionSource, SequentialDecisionTraversal, StateComponentMechanism,
    StateComponentPlacement, StateError, StateLayout, StateMechanismCapabilities, StateSegmentId,
    StateSegmentLifetime, StateSegmentSpec, StaticParameterVisitor, StaticParameterVisitorMut,
    TensorPlacement, WeightLoweringCapability, WeightLoweringKind, WeightResidencyMechanism,
};

#[derive(Debug, Clone, Eq, PartialEq)]
struct FakeTensor(Vec<i32>);

impl Tensor for FakeTensor {
    type Context = ();

    fn compact(&self, _: &Self::Context) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn shape(&self) -> &[i32] {
        &self.0
    }

    fn cast_float(
        &self,
        element: oi_kit_inference_nn::TensorElementType,
        _: &(),
    ) -> Result<Self, Error> {
        match element {
            oi_kit_inference_nn::TensorElementType::F32 => Ok(self.clone()),
            _ => Err(Error::backend("the fake tensor only supports F32")),
        }
    }

    fn unloaded_f32(shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn from_f32_slice(_: &[f32], shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn add(&self, _: &Self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn subtract(&self, _: &Self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn multiply(&self, _: &Self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn multiply_scalar(&self, _: f32, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn divide(&self, _: &Self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn square(&self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn maximum_scalar(&self, _: f32, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn reshape(&self, shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn transpose_axes(&self, _: &[i32], _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn swap_axes(&self, _: i32, _: i32, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn transpose(&self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn expand_dims(&self, _: i32, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn squeeze_axes(&self, _: &[i32], _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn index(&self, _: &[Index], _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn take_axis(&self, _: &Self, _: i32, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn concatenate(values: &[Self], _: i32, _: &()) -> Result<Self, Error> {
        Ok(values[0].clone())
    }
    fn stack(values: &[Self], _: i32, _: &()) -> Result<Self, Error> {
        Ok(values[0].clone())
    }
    fn matmul(lhs: &Self, _: &Self, _: &()) -> Result<Self, Error> {
        Ok(lhs.clone())
    }
    fn sum_axis(value: &Self, _: i32, _: bool, _: &()) -> Result<Self, Error> {
        Ok(value.clone())
    }
    fn argmin_axis(value: &Self, _: i32, _: bool, _: &()) -> Result<Self, Error> {
        Ok(value.clone())
    }
    fn pad(value: &Self, _: &[(i32, i32)], _: PadMode, _: &()) -> Result<Self, Error> {
        Ok(value.clone())
    }
    fn conv1d(
        input: &Self,
        _: &Self,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: &(),
    ) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn conv_transpose1d(
        input: &Self,
        _: &Self,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: &(),
    ) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn linear(input: &Self, _: &Self, _: Option<&Self>, _: &()) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn layer_norm(
        input: &Self,
        _: Option<&Self>,
        _: Option<&Self>,
        _: f32,
        _: oi_kit_inference_nn::LayerNormalizationArithmetic,
        _: &(),
    ) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn gelu(input: &Self, _: &()) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn elu(input: &Self, _: f32, _: &()) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn rope(input: &Self, _: i32, _: bool, _: f32, _: f32, _: i32, _: &()) -> Result<Self, Error> {
        Ok(input.clone())
    }
    fn scaled_dot_product_attention(
        queries: &Self,
        _: &Self,
        _: &Self,
        _: f32,
        _: AttentionMask<'_, Self>,
        _: &(),
    ) -> Result<Self, Error> {
        Ok(queries.clone())
    }
}

#[derive(Debug, Clone)]
struct FakeOperator;

#[derive(Debug, thiserror::Error)]
enum FakeParameterError {
    #[error("the fake backend does not support transposed parameter recipes")]
    UnsupportedTranspose,
    #[error("the fake backend was asked to select one binding more than once")]
    RepeatedPreflight,
    #[error("parameter shape {parameter:?} does not match materialized shape {weight:?}")]
    ShapeMismatch {
        parameter: Vec<i32>,
        weight: Vec<i32>,
    },
}

impl oi_kit_inference_nn::ClassifiedError for FakeParameterError {
    fn failure_kind(&self) -> oi_kit_inference_nn::BackendFailureKind {
        use oi_kit_inference_nn::BackendFailureKind;
        match self {
            Self::UnsupportedTranspose => BackendFailureKind::Unsupported,
            Self::RepeatedPreflight | Self::ShapeMismatch { .. } => {
                BackendFailureKind::InvalidInput
            }
        }
    }
}

struct FakeModule {
    weight: FakeTensor,
}

fn fake_parameter_metadata(id: &str) -> oi_kit_inference_nn::ParameterMetadata {
    oi_kit_inference_nn::ParameterMetadata {
        id: oi_kit_inference_nn::ParameterId::new(id).unwrap(),
        trainable: true,
        alias_of: None,
        group: None,
        linear_companion: None,
        linear_companion_of: None,
        linear_row_layout: oi_kit_inference_nn::LinearRowLayout::Contiguous,
        nvfp4_outer_factor: false,
        storage_layout: oi_kit_inference_nn::ParameterStorageLayout::Canonical,
    }
}

impl Parameterized<FakeTensor> for FakeModule {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, FakeTensor>,
    {
        visitor.visit(fake_parameter_metadata("weight"), &self.weight);
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, FakeTensor>,
    {
        visitor.visit_mut(fake_parameter_metadata("weight"), &mut self.weight);
    }

    fn set_trainable(&mut self, _trainable: bool) {}
}

struct AtomicFakeModule {
    first: FakeTensor,
    second: FakeTensor,
    duplicate_identity: bool,
    mutable_mismatch: bool,
    mutable_visits: usize,
}

impl Parameterized<FakeTensor> for AtomicFakeModule {
    fn visit_parameters<'a, V>(&'a self, visitor: &mut V)
    where
        V: ParameterVisitor<'a, FakeTensor>,
    {
        visitor.visit(fake_parameter_metadata("first"), &self.first);
        visitor.visit(
            fake_parameter_metadata(if self.duplicate_identity {
                "first"
            } else {
                "second"
            }),
            &self.second,
        );
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, FakeTensor>,
    {
        self.mutable_visits += 2;
        visitor.visit_mut(fake_parameter_metadata("first"), &mut self.first);
        visitor.visit_mut(
            fake_parameter_metadata(if self.mutable_mismatch {
                "third"
            } else if self.duplicate_identity {
                "first"
            } else {
                "second"
            }),
            &mut self.second,
        );
    }

    fn set_trainable(&mut self, _trainable: bool) {}
}

impl Parameterized<FakeTensor> for FakeOperator {
    fn visit_parameters<'a, V>(&'a self, _visitor: &mut V)
    where
        V: ParameterVisitor<'a, FakeTensor>,
    {
    }
    fn visit_parameters_mut<'a, V>(&'a mut self, _visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, FakeTensor>,
    {
    }
    fn set_trainable(&mut self, _trainable: bool) {}
}

impl LinearOperator<FakeTensor> for FakeOperator {
    fn forward(&mut self, input: &FakeTensor, _: &()) -> Result<FakeTensor, Error> {
        Ok(input.clone())
    }
}
impl EmbeddingOperator<FakeTensor> for FakeOperator {
    fn forward(&mut self, input: &FakeTensor, _: &()) -> Result<FakeTensor, Error> {
        Ok(input.clone())
    }
    fn as_linear(&mut self, input: &FakeTensor, _: &()) -> Result<FakeTensor, Error> {
        Ok(input.clone())
    }
}
impl NormalizationOperator<FakeTensor> for FakeOperator {
    fn forward(&mut self, input: &FakeTensor, _: &()) -> Result<FakeTensor, Error> {
        Ok(input.clone())
    }
}
impl RotaryOperator<FakeTensor> for FakeOperator {
    fn forward(
        &mut self,
        input: &FakeTensor,
        _: RotaryPosition<'_, FakeTensor>,
        _: &(),
    ) -> Result<FakeTensor, Error> {
        Ok(input.clone())
    }
}

struct FakeBackend;

impl NeuralBackend for FakeBackend {
    type Tensor = FakeTensor;
    type Linear = FakeOperator;
    type Embedding = FakeOperator;
    type Normalization = FakeOperator;
    type Rotary = FakeOperator;
    type ParallelContext = ();

    fn linear(_: LinearSpec, _: &()) -> Result<Self::Linear, Error> {
        Ok(FakeOperator)
    }
    fn embedding(_: EmbeddingSpec, _: &()) -> Result<Self::Embedding, Error> {
        Ok(FakeOperator)
    }
    fn normalization(
        _: NormalizationConstructionSpec,
        _: &(),
    ) -> Result<Self::Normalization, Error> {
        Ok(FakeOperator)
    }
    fn rotary(_: PreparedRotarySpec, _: &()) -> Result<Self::Rotary, Error> {
        Ok(FakeOperator)
    }
    fn silu(input: Self::Tensor, _: &()) -> Result<Self::Tensor, Error> {
        Ok(input)
    }
    fn gated_product(
        gate: Self::Tensor,
        _: Self::Tensor,
        _: GatedProductPolicy,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(gate)
    }
    fn attention(
        queries: Self::Tensor,
        _: Self::Tensor,
        _: Self::Tensor,
        _: f32,
        _: Option<&Self::Tensor>,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(queries)
    }
    fn sliding_window_attention(
        queries: Self::Tensor,
        _: Self::Tensor,
        _: Self::Tensor,
        _: f32,
        _: i32,
        _: i32,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(queries)
    }
    fn causal_mask(sequence: i32, _: i32, _: Option<i32>, _: &()) -> Result<Self::Tensor, Error> {
        Ok(FakeTensor(vec![sequence, sequence]))
    }
    fn prepare_row_parallel_linear(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        context: &(),
        observer: Option<&mut dyn oi_kit_inference_nn::ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<oi_kit_inference_nn::RowParallelProjection<Self::Tensor>, Error> {
        let partial =
            LinearOperator::forward_with_input_observer(linear, input, context, observer)?;
        Ok(oi_kit_inference_nn::RowParallelProjection {
            partial,
            bias: None,
            output_cast: None,
        })
    }

    fn reduce_parallel_sum(value: Self::Tensor, _: &(), _: &()) -> Result<Self::Tensor, Error> {
        Ok(value)
    }
}

struct PartitionCollectiveBackend;

#[derive(Clone)]
struct PartitionCollectiveGroup {
    members: Vec<usize>,
    local_rank: usize,
    trace: Rc<RefCell<Vec<PartitionCollectiveCall>>>,
}

#[derive(Debug, Eq, PartialEq)]
struct PartitionCollectiveCall {
    local_rank: usize,
    members: Vec<usize>,
    value: Vec<i32>,
}

impl NeuralBackend for PartitionCollectiveBackend {
    type Tensor = FakeTensor;
    type Linear = FakeOperator;
    type Embedding = FakeOperator;
    type Normalization = FakeOperator;
    type Rotary = FakeOperator;
    type ParallelContext = ();

    fn linear(_: LinearSpec, _: &()) -> Result<Self::Linear, Error> {
        Ok(FakeOperator)
    }
    fn embedding(_: EmbeddingSpec, _: &()) -> Result<Self::Embedding, Error> {
        Ok(FakeOperator)
    }
    fn normalization(
        _: NormalizationConstructionSpec,
        _: &(),
    ) -> Result<Self::Normalization, Error> {
        Ok(FakeOperator)
    }
    fn rotary(_: PreparedRotarySpec, _: &()) -> Result<Self::Rotary, Error> {
        Ok(FakeOperator)
    }
    fn silu(input: Self::Tensor, _: &()) -> Result<Self::Tensor, Error> {
        Ok(input)
    }
    fn gated_product(
        gate: Self::Tensor,
        _: Self::Tensor,
        _: GatedProductPolicy,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(gate)
    }
    fn attention(
        queries: Self::Tensor,
        _: Self::Tensor,
        _: Self::Tensor,
        _: f32,
        _: Option<&Self::Tensor>,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(queries)
    }
    fn sliding_window_attention(
        queries: Self::Tensor,
        _: Self::Tensor,
        _: Self::Tensor,
        _: f32,
        _: i32,
        _: i32,
        _: &(),
    ) -> Result<Self::Tensor, Error> {
        Ok(queries)
    }
    fn causal_mask(sequence: i32, _: i32, _: Option<i32>, _: &()) -> Result<Self::Tensor, Error> {
        Ok(FakeTensor(vec![sequence, sequence]))
    }
    fn prepare_row_parallel_linear(
        linear: &mut Self::Linear,
        input: &Self::Tensor,
        context: &(),
        observer: Option<&mut dyn oi_kit_inference_nn::ProjectionInputObserver<Self::Tensor>>,
    ) -> Result<oi_kit_inference_nn::RowParallelProjection<Self::Tensor>, Error> {
        let partial =
            LinearOperator::forward_with_input_observer(linear, input, context, observer)?;
        Ok(oi_kit_inference_nn::RowParallelProjection {
            partial,
            bias: None,
            output_cast: None,
        })
    }

    fn reduce_parallel_sum(value: Self::Tensor, _: &(), _: &()) -> Result<Self::Tensor, Error> {
        Ok(value)
    }
}

impl SamplingBackend for FakeBackend {
    type Logits = FakeTensor;
    type Token = FakeTensor;
    type RandomState = i32;
    type Context = ();
    type Error = Error;

    fn error(message: String) -> Self::Error {
        Error::backend(message)
    }

    fn validate_token(
        token: &Self::Token,
        domain: TokenDomain,
        _: &Self::Context,
    ) -> Result<Self::Token, Self::Error> {
        token
            .0
            .first()
            .copied()
            .and_then(|token| usize::try_from(token).ok())
            .filter(|token| *token < domain.cardinality())
            .map(|_| token.clone())
            .ok_or_else(|| Error::backend("token is outside its decision domain"))
    }

    fn scale_temperature(
        logits: &Self::Logits,
        _: f32,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits.clone())
    }

    fn apply_penalties(
        logits: &Self::Logits,
        _: &[u32],
        _: PenaltyConfig,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits.clone())
    }

    fn apply_top_k(
        logits: Self::Logits,
        _: i32,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits)
    }

    fn apply_top_p(
        logits: Self::Logits,
        _: f32,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits)
    }

    fn apply_min_p(
        logits: Self::Logits,
        _: f32,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits)
    }

    fn apply_token_filter(
        logits: &Self::Logits,
        _: &TokenFilter,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits.clone())
    }

    fn apply_mirostat(
        logits: &Self::Logits,
        _: &[u32],
        _: PenaltyConfig,
        _: f32,
        _: f32,
        _: &Self::Context,
    ) -> Result<Self::Logits, Self::Error> {
        Ok(logits.clone())
    }

    fn sample_raw(
        logits: &Self::Logits,
        _: f32,
        random: Option<&mut Self::RandomState>,
        _: &Self::Context,
    ) -> Result<Self::Token, Self::Error> {
        if let Some(random) = random {
            *random += 1;
        }
        Ok(logits.clone())
    }

    fn sample_processed(
        logits: &Self::Logits,
        temperature: f32,
        random: Option<&mut Self::RandomState>,
        context: &Self::Context,
    ) -> Result<Self::Token, Self::Error> {
        Self::sample_raw(logits, temperature, random, context)
    }

    fn token_id(token: &Self::Token, _: &Self::Context) -> Result<u32, Self::Error> {
        token
            .0
            .first()
            .copied()
            .ok_or_else(|| Error::backend("fixture token is empty"))
            .and_then(|token| {
                u32::try_from(token).map_err(|error| Error::backend(error.to_string()))
            })
    }

    fn token_probability(_: &Self::Logits, _: u32, _: &Self::Context) -> Result<f32, Self::Error> {
        Ok(1.0)
    }
}

#[derive(Debug)]
struct Done;

#[derive(Debug)]
struct CommunicationDone;

#[derive(Debug, Clone, Copy)]
enum FakeCommunicationError {
    Submission,
    CorruptBoundaryHeader,
}

impl std::fmt::Display for FakeCommunicationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Submission => "injected communication submission failure",
            Self::CorruptBoundaryHeader => "received boundary frame header was corrupted",
        })
    }
}

impl std::error::Error for FakeCommunicationError {}

#[derive(Debug, Clone, Copy)]
enum FakeCompletionOutcome {
    Completed,
    DeadlineExceeded,
    CorruptBoundaryHeader,
}

thread_local! {
    static FORK_COUNT: Cell<usize> = const { Cell::new(0) };
    static SUBMIT_COUNT: Cell<usize> = const { Cell::new(0) };
    static ORDER_COUNT: Cell<usize> = const { Cell::new(0) };
    static POINT_TO_POINT_COUNT: Cell<usize> = const { Cell::new(0) };
    static LOCAL_DEPENDENCY_SUBMISSION_COUNT: Cell<usize> = const { Cell::new(0) };
    static CORRUPT_GATHER: Cell<bool> = const { Cell::new(false) };
    static CORRUPT_GATHER_DTYPE: Cell<bool> = const { Cell::new(false) };
    static UNEVEN_GATHER_CALLS: Cell<usize> = const { Cell::new(0) };
    static COMMUNICATION_COMPLETION_SCRIPT: RefCell<VecDeque<FakeCompletionOutcome>> = const { RefCell::new(VecDeque::new()) };
    static BOUNDED_COMMUNICATION_WAIT_COUNT: Cell<usize> = const { Cell::new(0) };
    static FAILURE_AGREEMENT_COUNT: Cell<usize> = const { Cell::new(0) };
    static FAILURE_AGREEMENT_PEERS: RefCell<Option<ConcurrentCheckpointAgreement>> = const { RefCell::new(None) };
    static FAIL_NEXT_COMMUNICATION_SUBMISSION: Cell<bool> = const { Cell::new(false) };
}

thread_local! {
    static PARTITION_COMMIT_TRACE: RefCell<Option<Rc<RefCell<Vec<&'static str>>>>> = const { RefCell::new(None) };
    static PARTITION_PUBLICATION_VALUES: RefCell<Option<Rc<RefCell<Vec<FakeTensor>>>>> = const { RefCell::new(None) };
}

impl Completion for Done {
    type Error = Infallible;
    fn is_complete(&self) -> Result<bool, Self::Error> {
        Ok(true)
    }
    fn wait(&self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl oi_kit_inference_core::BoundedCompletion for Done {
    fn wait_bounded(
        self,
        _policy: oi_kit_inference_core::BoundedCompletionWait,
    ) -> Result<oi_kit_inference_core::BoundedCompletionOutcome, Self::Error> {
        Ok(oi_kit_inference_core::BoundedCompletionOutcome::Completed)
    }
}

impl Completion for CommunicationDone {
    type Error = FakeCommunicationError;

    fn is_complete(&self) -> Result<bool, Self::Error> {
        Ok(true)
    }

    fn wait(&self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl oi_kit_inference_core::BoundedCompletion for CommunicationDone {
    fn wait_bounded(
        self,
        policy: oi_kit_inference_core::BoundedCompletionWait,
    ) -> Result<oi_kit_inference_core::BoundedCompletionOutcome, Self::Error> {
        BOUNDED_COMMUNICATION_WAIT_COUNT.set(BOUNDED_COMMUNICATION_WAIT_COUNT.get() + 1);
        Ok(
            match COMMUNICATION_COMPLETION_SCRIPT.with(|script| script.borrow_mut().pop_front()) {
                Some(FakeCompletionOutcome::DeadlineExceeded) => {
                    oi_kit_inference_core::BoundedCompletionOutcome::DeadlineExceeded {
                        cancellation: policy.cancellation(),
                    }
                }
                Some(FakeCompletionOutcome::Completed) | None => {
                    oi_kit_inference_core::BoundedCompletionOutcome::Completed
                }
                Some(FakeCompletionOutcome::CorruptBoundaryHeader) => {
                    return Err(FakeCommunicationError::CorruptBoundaryHeader);
                }
            },
        )
    }
}

impl SubmissionBackend for FakeBackend {
    type Executor = ();
    type OwnedExecutor = ();
    type Completion = Done;
    fn fork_executors(_: &(), count: usize) -> Result<Vec<Self::OwnedExecutor>, Infallible> {
        FORK_COUNT.set(FORK_COUNT.get() + 1);
        Ok(vec![(); count])
    }
    fn submit<'a, I>(_: &(), _: I) -> Result<Self::Completion, Infallible>
    where
        FakeTensor: 'a,
        I: IntoIterator<Item = &'a FakeTensor>,
    {
        SUBMIT_COUNT.set(SUBMIT_COUNT.get() + 1);
        Ok(Done)
    }
    fn order_after(_: &Done, _: &()) -> Result<(), Infallible> {
        ORDER_COUNT.set(ORDER_COUNT.get() + 1);
        Ok(())
    }
    fn retain_until_complete<T: Send + 'static>(_: &(), _: &Done, _: T) -> Result<(), Infallible> {
        Ok(())
    }
}

impl CommunicationBackend for FakeBackend {
    type CommunicationGroup = ();
    type CommunicationRoute = ();
    type CommunicationCompletion = CommunicationDone;
    type CommunicationError = FakeCommunicationError;

    fn submit_local_dependencies<'a, I>(
        values: I,
        _: &Self::Executor,
    ) -> Result<Submission<(), Self::CommunicationCompletion>, Self::CommunicationError>
    where
        Self::Tensor: 'a,
        I: IntoIterator<Item = &'a Self::Tensor>,
    {
        let _ = values.into_iter().count();
        LOCAL_DEPENDENCY_SUBMISSION_COUNT.set(LOCAL_DEPENDENCY_SUBMISSION_COUNT.get() + 1);
        if FAIL_NEXT_COMMUNICATION_SUBMISSION.replace(false) {
            return Err(FakeCommunicationError::Submission);
        }
        Ok(Submission {
            output: (),
            completion: CommunicationDone,
        })
    }
}

impl BarrierBackend for FakeBackend {
    fn barrier(
        _: &Self::CommunicationGroup,
        _: &Self::Executor,
    ) -> Result<Self::CommunicationCompletion, Self::CommunicationError> {
        PARTITION_COMMIT_TRACE.with(|trace| {
            if let Some(trace) = trace.borrow().as_ref() {
                trace.borrow_mut().push("commit");
            }
        });
        Ok(CommunicationDone)
    }
}

impl PointToPointBackend for FakeBackend {
    fn send_receive(
        values: Vec<oi_kit_inference_core::communication::RoleExactBoundaryValue<Self::Tensor>>,
        _: &Self::CommunicationRoute,
        _: &Self::Executor,
    ) -> Result<
        Submission<Vec<Self::Tensor>, Self::CommunicationCompletion>,
        Self::CommunicationError,
    > {
        POINT_TO_POINT_COUNT.set(POINT_TO_POINT_COUNT.get() + 1);
        if FAIL_NEXT_COMMUNICATION_SUBMISSION.replace(false) {
            return Err(FakeCommunicationError::Submission);
        }
        Ok(Submission {
            output: values
                .into_iter()
                .map(|value| value.into_parts().1)
                .collect(),
            completion: CommunicationDone,
        })
    }
}

impl FailureAgreementBackend for FakeBackend {
    type FailureAgreementOutput = bool;

    fn agree_success(
        local_success: bool,
        descriptor: Option<[u64; 8]>,
        _: &Self::CommunicationGroup,
        _: &Self::Executor,
    ) -> Result<Submission<bool, Self::CommunicationCompletion>, Self::CommunicationError> {
        FAILURE_AGREEMENT_COUNT.set(FAILURE_AGREEMENT_COUNT.get() + 1);
        if FAIL_NEXT_COMMUNICATION_SUBMISSION.replace(false) {
            return Err(FakeCommunicationError::Submission);
        }
        Ok(Submission {
            output: FAILURE_AGREEMENT_PEERS.with(|peer| {
                peer.borrow().as_ref().map_or(local_success, |peer| {
                    peer.agree_backend_status(local_success, descriptor)
                })
            }),
            completion: CommunicationDone,
        })
    }

    fn resolve_failure_agreement(
        output: Self::FailureAgreementOutput,
    ) -> Result<bool, Self::CommunicationError> {
        Ok(output)
    }
}

impl UnevenGatherBackend for FakeBackend {
    fn all_gather_uneven(
        _: Self::Tensor,
        counts: &[usize],
        _: usize,
        _: &Self::CommunicationGroup,
        _: &Self::Executor,
    ) -> Result<Submission<Self::Tensor, Self::CommunicationCompletion>, Self::CommunicationError>
    {
        UNEVEN_GATHER_CALLS.with(|calls| calls.set(calls.get() + 1));
        let mut rows: usize = counts.iter().sum();
        CORRUPT_GATHER.with(|corrupt| {
            if corrupt.get() {
                rows = rows.saturating_sub(1);
            }
        });
        let mut output = vec![0; rows];
        CORRUPT_GATHER_DTYPE.with(|corrupt| {
            if corrupt.get() && !output.is_empty() {
                output[0] = i32::MIN;
            }
        });
        Ok(Submission {
            output: FakeTensor(output),
            completion: CommunicationDone,
        })
    }
}

#[derive(Clone, Copy)]
struct FakeTensorMetadata;

impl CommunicationTensorMetadata<FakeBackend> for FakeTensorMetadata {
    fn dtype(&self, tensor: &FakeTensor) -> TensorDtype {
        if tensor.0.first() == Some(&i32::MIN) {
            TensorDtype::Bf16
        } else {
            TensorDtype::F32
        }
    }

    fn shape(&self, tensor: &FakeTensor) -> Vec<usize> {
        vec![tensor.0.len()]
    }
}

#[derive(Clone, Copy)]
struct PipelineTensorMetadata;

fn test_completion_policy() -> oi_kit_inference_core::communication::CommunicationCompletionPolicy {
    oi_kit_inference_core::communication::CommunicationCompletionPolicy::new(
        std::time::Duration::from_millis(10),
        oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
    )
    .unwrap()
}

impl CommunicationTensorMetadata<FakeBackend> for PipelineTensorMetadata {
    fn dtype(&self, _: &FakeTensor) -> TensorDtype {
        TensorDtype::F32
    }

    fn shape(&self, _: &FakeTensor) -> Vec<usize> {
        vec![1, 1, 1]
    }
}

#[test]
fn uneven_gather_validates_distinct_input_and_completed_result_limits() {
    UNEVEN_GATHER_CALLS.with(|calls| calls.set(0));
    let group_id = CollectiveGroupId::new(1);
    let requirement = CommunicationOperationRequirement::tensors(
        CommunicationOperation::AllGatherUneven,
        [TensorDtype::F32],
        CommunicationTensorLimits::new(1, 1, 2, None)
            .unwrap()
            .with_output_tensor_elements(4)
            .unwrap(),
        true,
    )
    .unwrap();
    let descriptor = CommunicationGroupDescriptor::new(
        group_id,
        0,
        vec![0, 1],
        Some(0),
        CommunicationGroupRequirements::new([requirement.clone()]).unwrap(),
    )
    .unwrap();
    let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
        CommunicationManifest::new(2, 0, vec![descriptor], Vec::new())
            .unwrap()
            .with_completion_policy(test_completion_policy()),
        vec![RealizedCommunicationGroup::new(group_id, ())],
        Vec::new(),
        FakeTensorMetadata,
    )
    .unwrap();

    assert_eq!(
        communication
            .all_gather_uneven(FakeTensor(vec![1, 2]), &[2, 2], 0, group_id, &())
            .unwrap(),
        FakeTensor(vec![0, 0, 0, 0])
    );
    CORRUPT_GATHER.with(|corrupt| corrupt.set(true));
    let corrupt = communication
        .all_gather_uneven(FakeTensor(vec![1, 2]), &[2, 2], 0, group_id, &())
        .unwrap_err();
    CORRUPT_GATHER.with(|corrupt| corrupt.set(false));
    assert!(matches!(
        corrupt,
        oi_kit_inference_runtime::PartitionExecutionError::CommunicationOutputShape {
            expected,
            actual,
        } if expected == [4] && actual == [3]
    ));
    assert_eq!(UNEVEN_GATHER_CALLS.get(), 2);
    let retry = communication
        .all_gather_uneven(FakeTensor(vec![1, 2]), &[2, 2], 0, group_id, &())
        .unwrap_err();
    assert!(matches!(
        retry,
        oi_kit_inference_runtime::PartitionExecutionError::CommunicationPoisoned { .. }
    ));
    assert_eq!(UNEVEN_GATHER_CALLS.get(), 2);

    let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
        CommunicationManifest::new(
            2,
            0,
            vec![CommunicationGroupDescriptor::new(
                group_id,
                0,
                vec![0, 1],
                Some(0),
                CommunicationGroupRequirements::new([requirement]).unwrap(),
            )
            .unwrap()],
            Vec::new(),
        )
        .unwrap()
        .with_completion_policy(test_completion_policy()),
        vec![RealizedCommunicationGroup::new(group_id, ())],
        Vec::new(),
        FakeTensorMetadata,
    )
    .unwrap();
    CORRUPT_GATHER_DTYPE.with(|corrupt| corrupt.set(true));
    let corrupt = communication
        .all_gather_uneven(FakeTensor(vec![1, 2]), &[2, 2], 0, group_id, &())
        .unwrap_err();
    CORRUPT_GATHER_DTYPE.with(|corrupt| corrupt.set(false));
    assert!(matches!(
        corrupt,
        oi_kit_inference_runtime::PartitionExecutionError::TensorDtype {
            dtype: TensorDtype::Bf16
        }
    ));
    assert_eq!(UNEVEN_GATHER_CALLS.get(), 3);
    let retry = communication
        .all_gather_uneven(FakeTensor(vec![1, 2]), &[2, 2], 0, group_id, &())
        .unwrap_err();
    assert!(matches!(
        retry,
        oi_kit_inference_runtime::PartitionExecutionError::CommunicationPoisoned { .. }
    ));
    assert_eq!(UNEVEN_GATHER_CALLS.get(), 3);
}

#[test]
fn partition_communication_rejects_swapped_native_resource_identities() {
    let requirement = || {
        CommunicationGroupRequirements::new([CommunicationOperationRequirement::tensors(
            CommunicationOperation::AllReduceSum,
            [TensorDtype::F32],
            CommunicationTensorLimits::new(1, 1, 1, None).unwrap(),
            true,
        )
        .unwrap()])
        .unwrap()
    };
    let first = CollectiveGroupId::new(1);
    let second = CollectiveGroupId::new(2);
    let manifest = CommunicationManifest::new(
        1,
        0,
        vec![
            CommunicationGroupDescriptor::new(first, 0, vec![0], Some(0), requirement()).unwrap(),
            CommunicationGroupDescriptor::new(second, 1, vec![0], Some(0), requirement()).unwrap(),
        ],
        Vec::new(),
    )
    .unwrap()
    .with_completion_policy(test_completion_policy());
    let result = PartitionCommunication::<FakeBackend, (), (), _>::new(
        manifest,
        vec![
            RealizedCommunicationGroup::new(second, ()),
            RealizedCommunicationGroup::new(first, ()),
        ],
        Vec::new(),
        FakeTensorMetadata,
    );

    assert!(matches!(
        result,
        Err(
            oi_kit_inference_runtime::PartitionExecutionError::ResourceIdentity {
                expected: 1,
                actual: 2,
            }
        )
    ));
}

fn route_test_communication(
    rank: usize,
    with_failure_agreement: bool,
) -> PartitionCommunication<FakeBackend, (), (), PipelineTensorMetadata> {
    let route_id = CommunicationRouteId::new(9);
    let requirement = CommunicationOperationRequirement::tensors(
        CommunicationOperation::SendReceive,
        [TensorDtype::F32],
        CommunicationTensorLimits::new(1, 3, 1, None).unwrap(),
        true,
    )
    .unwrap();
    let group_id = CollectiveGroupId::new(1);
    let groups = with_failure_agreement
        .then(|| {
            CommunicationGroupDescriptor::new(
                group_id,
                0,
                vec![0, 1],
                Some(rank),
                CommunicationGroupRequirements::new([
                    CommunicationOperationRequirement::failure_agreement(true),
                ])
                .unwrap(),
            )
            .unwrap()
        })
        .into_iter()
        .collect::<Vec<_>>();
    let manifest = CommunicationManifest::new(
        2,
        rank,
        groups,
        vec![test_boundary_route(route_id, 0, 0, 1, requirement)],
    )
    .unwrap()
    .with_completion_policy(test_completion_policy());
    PartitionCommunication::new(
        manifest,
        with_failure_agreement
            .then(|| RealizedCommunicationGroup::new(group_id, ()))
            .into_iter()
            .collect(),
        vec![RealizedCommunicationRoute::new(route_id, ())],
        PipelineTensorMetadata,
    )
    .unwrap()
}

fn test_boundary_route(
    id: CommunicationRouteId,
    order: usize,
    source: usize,
    destination: usize,
    requirement: CommunicationOperationRequirement,
) -> CommunicationRouteDescriptor {
    let role = oi_kit_inference_core::communication::BoundaryRoleContract::symbolic(
        "hidden",
        TensorDtype::F32,
        vec![
            oi_kit_inference_core::communication::BoundaryDimensionContract::Variable {
                maximum: 1,
            },
            oi_kit_inference_core::communication::BoundaryDimensionContract::Variable {
                maximum: 1,
            },
            oi_kit_inference_core::communication::BoundaryDimensionContract::Fixed(1),
        ],
    )
    .unwrap();
    CommunicationRouteDescriptor::new(id, order, source, destination, requirement)
        .unwrap()
        .with_boundary_contract(
            oi_kit_inference_core::communication::RoleExactBoundaryContract::new("none", [role])
                .unwrap(),
        )
        .unwrap()
}

fn transfer_test_boundary(
    communication: &PartitionCommunication<FakeBackend, (), (), PipelineTensorMetadata>,
) -> Result<Vec<FakeTensor>, oi_kit_inference_runtime::PartitionExecutionError> {
    let schema = NoAuxiliaryBoundarySchema::new(1)
        .wire_schema()
        .unwrap()
        .resolve(1, 1)
        .unwrap();
    OpaqueBoundaryTransport.transfer(
        communication,
        CommunicationRouteId::new(9),
        vec![oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
            "hidden",
            FakeTensor(vec![1]),
        )
        .unwrap()],
        &schema,
        PipelineWireContract::new(PipelineActivationDtype::Float32),
        &(),
    )
}

#[test]
fn two_rank_deadline_poison_is_stable_and_retry_submits_no_native_work() {
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let outcomes = std::thread::scope(|scope| {
        (0..2)
            .map(|rank| {
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
                        script
                            .borrow_mut()
                            .push_back(FakeCompletionOutcome::DeadlineExceeded);
                    });
                    POINT_TO_POINT_COUNT.set(0);
                    let communication = route_test_communication(rank, false);
                    barrier.wait();
                    let first = transfer_test_boundary(&communication).unwrap_err();
                    let calls_after_deadline = POINT_TO_POINT_COUNT.get();
                    let retry = transfer_test_boundary(&communication).unwrap_err();
                    (
                        first,
                        retry,
                        calls_after_deadline,
                        POINT_TO_POINT_COUNT.get(),
                    )
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>()
    });

    for (first, retry, calls_after_deadline, calls_after_retry) in outcomes {
        assert!(matches!(
            first,
            oi_kit_inference_runtime::PartitionExecutionError::CommunicationDeadlineExceeded {
                operation: CommunicationOperation::SendReceive,
                phase: DistributedExecutionPhase::Execution,
                route: Some(route),
                ..
            } if route == CommunicationRouteId::new(9)
        ));
        assert!(matches!(
            retry,
            oi_kit_inference_runtime::PartitionExecutionError::CommunicationPoisoned {
                operation: CommunicationOperation::SendReceive,
                route: Some(route),
                ..
            } if route == CommunicationRouteId::new(9)
        ));
        assert_eq!(calls_after_deadline, 1);
        assert_eq!(calls_after_retry, 1);
    }
}

#[test]
fn agreement_deadline_after_completed_transfer_poisons_later_route_use() {
    let communication = route_test_communication(0, true);
    COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
        script.borrow_mut().extend([
            FakeCompletionOutcome::Completed,
            FakeCompletionOutcome::DeadlineExceeded,
        ]);
    });
    POINT_TO_POINT_COUNT.set(0);
    FAILURE_AGREEMENT_COUNT.set(0);
    transfer_test_boundary(&communication).unwrap();
    let error = OpaqueFailureAgreement
        .agree_phase(
            &communication,
            CollectiveGroupId::new(1),
            DistributedExecutionPhase::BoundarySourceReady(CommunicationRouteId::new(9)),
            true,
            &(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        oi_kit_inference_runtime::PartitionExecutionError::CommunicationDeadlineExceeded {
            operation: CommunicationOperation::FailureAgreement,
            phase: DistributedExecutionPhase::BoundarySourceReady(route),
            ..
        } if route == CommunicationRouteId::new(9)
    ));
    assert!(matches!(
        transfer_test_boundary(&communication),
        Err(
            oi_kit_inference_runtime::PartitionExecutionError::CommunicationPoisoned {
                operation: CommunicationOperation::FailureAgreement,
                ..
            }
        )
    ));
    assert_eq!(POINT_TO_POINT_COUNT.get(), 1);
    assert_eq!(FAILURE_AGREEMENT_COUNT.get(), 1);
}

#[test]
fn recovery_agreement_cannot_bypass_a_healthy_communication_authority() {
    let communication = route_test_communication(0, true);
    FAILURE_AGREEMENT_COUNT.set(0);
    let error = OpaqueFailureAgreement
        .agree_phase_after_prior_failure(
            &communication,
            CollectiveGroupId::new(1),
            DistributedExecutionPhase::Execution,
            true,
            &(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        oi_kit_inference_runtime::PartitionExecutionError::RecoveryAgreementWithoutFailure {
            phase: DistributedExecutionPhase::Execution,
        }
    ));
    assert_eq!(FAILURE_AGREEMENT_COUNT.get(), 0);
}

#[test]
fn final_agreement_rejects_different_exact_epochs_and_allows_matching_retry() {
    let coordinator = Arc::new(ConcurrentCheckpointCoordinator::new());
    std::thread::scope(|scope| {
        let workers = (0..2)
            .map(|rank| {
                let coordinator = Arc::clone(&coordinator);
                scope.spawn(move || {
                    FAILURE_AGREEMENT_PEERS.with(|peer| {
                        *peer.borrow_mut() =
                            Some(ConcurrentCheckpointAgreement { rank, coordinator });
                    });
                    let communication = route_test_communication(rank, true);
                    // Adjacent values above Float64's exact integer range must remain distinct.
                    let base = (1_u64 << 60) + 3;
                    for (offset, matches) in [(0, true), (rank as u64 + 1, false), (4, true)] {
                        let epoch = DistributedCommitEpoch::new(base + offset).unwrap();
                        let actual = OpaqueFailureAgreement.commit(
                            &communication,
                            CollectiveGroupId::new(1),
                            epoch,
                            &(),
                        );
                        assert_eq!(
                            actual,
                            if matches {
                                DistributedCommitOutcome::Committed(epoch)
                            } else {
                                DistributedCommitOutcome::Aborted(epoch)
                            }
                        );
                    }
                    FAILURE_AGREEMENT_PEERS.with(|peer| *peer.borrow_mut() = None);
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().unwrap();
        }
    });
}

#[test]
fn final_agreement_submission_and_completion_failures_are_indeterminate_and_poisoned() {
    for (submission_failure, expected_phase) in [
        (true, DistributedCommitPhase::DecisionSubmission),
        (false, DistributedCommitPhase::DecisionCompletion),
    ] {
        let communication = route_test_communication(0, true);
        FAILURE_AGREEMENT_COUNT.set(0);
        if submission_failure {
            FAIL_NEXT_COMMUNICATION_SUBMISSION.set(true);
        } else {
            COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
                script
                    .borrow_mut()
                    .push_back(FakeCompletionOutcome::DeadlineExceeded);
            });
        }
        let first = OpaqueFailureAgreement.commit(
            &communication,
            CollectiveGroupId::new(1),
            DistributedCommitEpoch::FIRST,
            &(),
        );
        assert_eq!(
            first,
            DistributedCommitOutcome::Indeterminate {
                epoch: DistributedCommitEpoch::FIRST,
                phase: expected_phase,
            }
        );
        let calls = FAILURE_AGREEMENT_COUNT.get();
        let retry_epoch = DistributedCommitEpoch::FIRST.next().unwrap();
        assert!(OpaqueFailureAgreement
            .commit(&communication, CollectiveGroupId::new(1), retry_epoch, &(),)
            .is_indeterminate());
        assert_eq!(FAILURE_AGREEMENT_COUNT.get(), calls);
    }
}

#[test]
fn communication_failures_preserve_sources_and_poison_retry_before_backend_call() {
    for submission in [true, false] {
        let communication = route_test_communication(0, false);
        POINT_TO_POINT_COUNT.set(0);
        FAIL_NEXT_COMMUNICATION_SUBMISSION.set(submission);
        COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
            let mut script = script.borrow_mut();
            script.clear();
            if !submission {
                script.push_back(FakeCompletionOutcome::CorruptBoundaryHeader);
            }
        });
        let failure = transfer_test_boundary(&communication).unwrap_err();
        match &failure {
            oi_kit_inference_runtime::PartitionExecutionError::CommunicationSubmissionFailed {
                operation: CommunicationOperation::SendReceive,
                route: Some(route),
                ..
            } if submission && *route == CommunicationRouteId::new(9) => {}
            oi_kit_inference_runtime::PartitionExecutionError::CommunicationCompletionFailed {
                operation: CommunicationOperation::SendReceive,
                route: Some(route),
                ..
            } if !submission && *route == CommunicationRouteId::new(9) => {}
            _ => panic!("unexpected communication failure: {failure}"),
        }
        let mut source: &(dyn std::error::Error + 'static) = &failure;
        loop {
            if let Some(original) = source.downcast_ref::<FakeCommunicationError>() {
                assert!(matches!(
                    (submission, original),
                    (true, FakeCommunicationError::Submission)
                        | (false, FakeCommunicationError::CorruptBoundaryHeader)
                ));
                break;
            }
            source = source
                .source()
                .expect("original backend communication cause");
        }
        assert_eq!(POINT_TO_POINT_COUNT.get(), 1);
        assert!(matches!(
            transfer_test_boundary(&communication),
            Err(oi_kit_inference_runtime::PartitionExecutionError::CommunicationPoisoned { .. })
        ));
        assert_eq!(POINT_TO_POINT_COUNT.get(), 1);
    }
}

impl SubmissionBackend for PartitionCollectiveBackend {
    type Executor = ();
    type OwnedExecutor = ();
    type Completion = Done;

    fn fork_executors(_: &(), count: usize) -> Result<Vec<Self::OwnedExecutor>, Infallible> {
        Ok(vec![(); count])
    }

    fn submit<'a, I>(_: &(), _: I) -> Result<Self::Completion, Infallible>
    where
        FakeTensor: 'a,
        I: IntoIterator<Item = &'a FakeTensor>,
    {
        Ok(Done)
    }

    fn order_after(_: &Done, _: &()) -> Result<(), Infallible> {
        Ok(())
    }

    fn retain_until_complete<T: Send + 'static>(_: &(), _: &Done, _: T) -> Result<(), Infallible> {
        Ok(())
    }
}

impl CollectiveBackend for PartitionCollectiveBackend {
    type Group = PartitionCollectiveGroup;
    type CollectiveError = Infallible;

    fn all_reduce(
        value: Self::Tensor,
        _: &Self::Group,
        _: &Self::Executor,
    ) -> Result<Self::Tensor, Self::CollectiveError> {
        Ok(value)
    }

    fn all_gather(
        value: Self::Tensor,
        _: &Self::Group,
        _: &Self::Executor,
    ) -> Result<Self::Tensor, Self::CollectiveError> {
        Ok(value)
    }

    fn all_to_all(
        value: Self::Tensor,
        group: &Self::Group,
        _: &Self::Executor,
    ) -> Result<Self::Tensor, Self::CollectiveError> {
        group.trace.borrow_mut().push(PartitionCollectiveCall {
            local_rank: group.local_rank,
            members: group.members.clone(),
            value: value.0.clone(),
        });
        Ok(value)
    }
}

impl CommunicationBackend for PartitionCollectiveBackend {
    type CommunicationGroup = PartitionCollectiveGroup;
    type CommunicationRoute = ();
    type CommunicationCompletion = Done;
    type CommunicationError = Infallible;

    fn submit_local_dependencies<'a, I>(
        _: I,
        _: &Self::Executor,
    ) -> Result<Submission<(), Self::CommunicationCompletion>, Self::CommunicationError>
    where
        Self::Tensor: 'a,
        I: IntoIterator<Item = &'a Self::Tensor>,
    {
        Ok(Submission {
            output: (),
            completion: Done,
        })
    }
}

impl SumReductionBackend for PartitionCollectiveBackend {
    fn all_reduce_sum(
        value: Self::Tensor,
        group: &Self::CommunicationGroup,
        _: &Self::Executor,
    ) -> Result<Submission<Self::Tensor, Self::CommunicationCompletion>, Self::CommunicationError>
    {
        group.trace.borrow_mut().push(PartitionCollectiveCall {
            local_rank: group.local_rank,
            members: group.members.clone(),
            value: value.0.clone(),
        });
        Ok(Submission {
            output: value,
            completion: Done,
        })
    }
}

impl CheckpointParameterBackend for FakeBackend {
    type Parameter = FakeTensor;
    type MaterializedWeight = FakeTensor;
    type MaterializationContext = ();
    type Materialization = FakeTensor;
    type ParameterError = FakeParameterError;
    fn preflight_recipe(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        _source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<(), Self::ParameterError> {
        static SINGLE_PREFLIGHT_CALLS: AtomicUsize = AtomicUsize::new(0);
        if recipe.source_keys().contains(&"single-preflight")
            && SINGLE_PREFLIGHT_CALLS.fetch_add(1, Ordering::SeqCst) != 0
        {
            return Err(FakeParameterError::RepeatedPreflight);
        }
        if matches!(
            recipe,
            oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::Transpose { .. }
        ) {
            Err(FakeParameterError::UnsupportedTranspose)
        } else {
            Ok(())
        }
    }
    fn materialize(
        lease: oi_kit_inference_checkpoint::store::CheckpointLease,
        _: &(),
    ) -> Result<Self::Materialization, Self::ParameterError> {
        use oi_kit_inference_checkpoint::store::EncodedTensorLease;
        Ok(FakeTensor(
            lease
                .output_shape()
                .iter()
                .map(|dimension| i32::try_from(*dimension).unwrap_or(i32::MAX))
                .collect(),
        ))
    }
    fn materialize_recipe(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
        _: &(),
    ) -> Result<Self::Materialization, Self::ParameterError> {
        let metadata = recipe
            .infer(source)
            .expect("fake-backend recipes are validated by the neutral catalog");
        Ok(FakeTensor(
            metadata
                .shape
                .iter()
                .map(|dimension| i32::try_from(*dimension).unwrap_or(i32::MAX))
                .collect(),
        ))
    }
    fn materialized_weight(materialization: &Self::Materialization) -> &Self::MaterializedWeight {
        materialization
    }
    fn finish_materialization(
        materialization: Self::Materialization,
    ) -> Result<Self::MaterializedWeight, Self::ParameterError> {
        Ok(materialization)
    }
    fn share_materialized_weight(
        weight: &Self::MaterializedWeight,
    ) -> Result<Self::MaterializedWeight, Self::ParameterError> {
        Ok(weight.clone())
    }
    fn validate_bind(
        parameter: &Self::Parameter,
        weight: &Self::MaterializedWeight,
    ) -> Result<(), Self::ParameterError> {
        if parameter.0 != weight.0 {
            return Err(FakeParameterError::ShapeMismatch {
                parameter: parameter.0.clone(),
                weight: weight.0.clone(),
            });
        }
        Ok(())
    }
    fn bind(parameter: &mut Self::Parameter, weight: Self::MaterializedWeight) {
        *parameter = weight;
    }
}

impl ParameterTransferBackend for FakeBackend {
    type HostBuffer = FakeTensor;
    type Transfer = Done;
    type TransferError = Infallible;
    fn promote(
        _: &(),
        host: &Self::HostBuffer,
    ) -> Result<(Self::MaterializedWeight, Done), Infallible> {
        Ok((host.clone(), Done))
    }
    fn demote(
        _: &(),
        weight: &Self::MaterializedWeight,
    ) -> Result<(Self::HostBuffer, Done), Infallible> {
        Ok((weight.clone(), Done))
    }
}

#[test]
fn minimal_text_backend_compiles_without_optional_execution_extensions() {
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: ReplicatedSessionCounters::default(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let layout = architecture.state_layout().unwrap();
    let mut state =
        DeviceState::create(layout, |_, _| Ok::<_, Infallible>(FakeLayerState(0))).unwrap();
    let mut runtime = ResidentRuntime::new(architecture, &()).unwrap();
    let tokens = FakeTensor(vec![9]);
    let input = <OrdinaryTextFixture as oi_kit_inference_runtime::ReplicatedTextArchitecture<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    >>::text_input(&tokens, None);
    let output = runtime.forward(input, &mut state, &()).unwrap();
    assert_eq!(output, FakeTensor(vec![9, 5]));
    assert_eq!(state.as_ref()[0].0, 1);
    assert_eq!(runtime.architecture().trace, ["input", "unit", "output"]);
}

#[test]
fn neutral_loader_materializes_and_binds_the_fake_backend() {
    use oi_kit_inference_checkpoint::store::{SafetensorsWeightStore, TensorSelection};
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};

    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("model.safetensors");
    let bytes = [1.0f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    serialize_to_file(
        [(
            "weight",
            TensorView::new(Dtype::F32, vec![2, 2], &bytes).unwrap(),
        )],
        None,
        &file,
    )
    .unwrap();
    let source = SafetensorsWeightStore::open(&file).unwrap();
    let binding = WeightBinding::new("weight", "weight", TensorSelection::Full, 16).unwrap();
    let unit = materialize_bindings::<FakeBackend>(&source, &[binding], &()).unwrap();
    let id = oi_kit_inference_nn::ParameterId::new("weight").unwrap();
    assert!(unit.contains(&id));

    let mut module = FakeModule {
        weight: FakeTensor(vec![2, 2]),
    };
    bind_materialized_unit::<FakeBackend, _>(&mut module, unit).unwrap();
    assert_eq!(module.weight, FakeTensor(vec![2, 2]));
}

#[test]
fn independent_backend_consumes_canonical_binding_and_placement_plans() {
    use std::collections::{BTreeMap, BTreeSet};

    use oi_kit_inference_checkpoint::{
        recipe::{DerivedWeightRecipe, RecipeDtype},
        store::{MemoryWeightStore, TensorSelection},
    };
    use oi_kit_inference_runtime::{
        place_weight_bindings, BindingPlan, BindingPlanError, PlannedBinding,
    };

    let store = MemoryWeightStore::from_safetensors([(
        "weight".to_owned(),
        safetensors::Dtype::F32,
        vec![2, 2],
        vec![0; 16],
    )])
    .unwrap();
    let module = FakeModule {
        weight: FakeTensor(vec![2, 2]),
    };
    let plan = build_module_binding_plan(
        &module,
        "",
        &store,
        BTreeMap::new(),
        BTreeSet::new(),
        |_| false,
        |parameter| {
            Some(ParameterBindingTarget {
                shape: parameter.0.iter().map(|value| *value as usize).collect(),
                dtype: RecipeDtype::F32,
                permitted_source_dtypes: Vec::new(),
            })
        },
    )
    .unwrap();
    let bindings = plan.build_bindings(&store).unwrap();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].logical_target(), Some("weight"));

    let mut layout = LocalModelLayout::default();
    layout.insert(
        "weight".into(),
        LocalTensorLayout::new(
            "weight",
            ParameterRole::ColumnProjection,
            vec![2, 2],
            vec![1, 2],
            TensorPlacement::Shard {
                axis: 0,
                index: 1,
                parts: 2,
            },
            None,
            None,
            false,
        ),
    );
    // Placement and sizing consume a metadata-only catalog with no payload API.
    struct Header(oi_kit_inference_checkpoint::store::TensorMetadata);
    impl oi_kit_inference_checkpoint::recipe::RecipeCatalog for Header {
        fn tensor_metadata(
            &self,
            key: &str,
        ) -> Result<
            oi_kit_inference_checkpoint::store::TensorMetadata,
            oi_kit_inference_checkpoint::store::StoreError,
        > {
            if key == self.0.name {
                Ok(self.0.clone())
            } else {
                Err(
                    oi_kit_inference_checkpoint::store::StoreError::UnknownTensor {
                        key: key.into(),
                    },
                )
            }
        }
    }
    let header = Header(
        oi_kit_inference_checkpoint::store::WeightStore::metadata(&store, "weight").unwrap(),
    );
    let recipe = DerivedWeightRecipe::source("weight", TensorSelection::Full);
    let peak = oi_kit_inference_runtime::placed_source_recipe(
        &recipe,
        "weight",
        &header,
        Some(&layout),
        false,
    )
    .unwrap()
    .peak_materialization_bytes(&header)
    .unwrap();
    assert_eq!(
        peak,
        oi_kit_inference_runtime::placed_source_recipe(
            &recipe,
            "weight",
            &store,
            Some(&layout),
            false
        )
        .unwrap()
        .peak_materialization_bytes(&store)
        .unwrap()
    );
    let placed = place_weight_bindings(bindings, &header, &layout).unwrap();
    assert_eq!(placed[0].expected_bytes(), 8);
    assert_eq!(
        placed[0].source_recipe(),
        DerivedWeightRecipe::source(
            "weight",
            TensorSelection::Range {
                axis: 0,
                start: 1,
                end: 2,
            },
        )
    );

    let declarations = vec![
        PlannedBinding::direct("left", "weight", vec![2, 2], RecipeDtype::F32),
        PlannedBinding::direct("right", "weight", vec![2, 2], RecipeDtype::F32),
    ];
    assert!(matches!(
        BindingPlan::new(declarations.clone()),
        Err(BindingPlanError::DuplicateSourceClaim { .. })
    ));
    let shared =
        BindingPlan::allowing_shared_sources(declarations, BTreeSet::from(["weight".to_owned()]))
            .unwrap();
    assert_eq!(shared.source_keys(), ["weight"]);

    let rank = oi_kit_inference_runtime::PlacementRank::new(6, 4).unwrap();
    let mut distributed = oi_kit_inference_runtime::PlacementPlan::new(rank);
    distributed
        .insert_expected(
            "tensor_parallel",
            vec![6, 4],
            TensorPlacement::Shard {
                axis: 0,
                index: 2,
                parts: 3,
            },
        )
        .unwrap();
    distributed.insert("pipeline_owner", TensorPlacement::Rank { rank: 5 });
    distributed.insert(
        "expert_members",
        TensorPlacement::Indices {
            axis: 0,
            indices: vec![3, 1],
        },
    );
    distributed.validate().unwrap();
    assert_eq!(
        distributed.resolve("tensor_parallel", &[6, 4]).unwrap(),
        oi_kit_inference_runtime::ResolvedTensorPlacement::Selection(TensorSelection::Range {
            axis: 0,
            start: 4,
            end: 6,
        })
    );
    assert_eq!(
        distributed.resolve("pipeline_owner", &[2]).unwrap(),
        oi_kit_inference_runtime::ResolvedTensorPlacement::Omit
    );
    assert_eq!(
        distributed.resolve("expert_members", &[4, 2]).unwrap(),
        oi_kit_inference_runtime::ResolvedTensorPlacement::Selection(TensorSelection::Indices {
            axis: 0,
            indices: vec![3, 1],
        })
    );
}

#[test]
fn binding_dtype_conversion_requires_an_explicit_target_declaration() {
    use std::collections::{BTreeMap, BTreeSet};

    use oi_kit_inference_checkpoint::{recipe::RecipeDtype, store::MemoryWeightStore};
    use oi_kit_inference_runtime::{BindingPlan, BindingPlanError, PlannedBinding};

    let store = MemoryWeightStore::from_safetensors([(
        "weight".to_owned(),
        safetensors::Dtype::F16,
        vec![2],
        vec![0; 4],
    )])
    .unwrap();
    let declaration = PlannedBinding::direct("weight", "weight", vec![2], RecipeDtype::F32);
    assert!(matches!(
        BindingPlan::new(vec![declaration.clone()])
            .unwrap()
            .build_bindings(&store),
        Err(BindingPlanError::DtypeMismatch { .. })
    ));
    let converted = BindingPlan::with_explicit_exceptions(
        vec![declaration],
        BTreeSet::new(),
        BTreeMap::from([("weight".to_owned(), vec![RecipeDtype::F16])]),
    )
    .unwrap()
    .build_bindings(&store)
    .unwrap();
    assert_eq!(converted.len(), 1);
}

struct CountingSource {
    inner: oi_kit_inference_checkpoint::store::MemoryWeightStore,
    leases: Arc<AtomicUsize>,
}

impl oi_kit_inference_checkpoint::store::CheckpointSource for CountingSource {
    fn source_keys(&self) -> Vec<String> {
        oi_kit_inference_checkpoint::store::CheckpointSource::source_keys(&self.inner)
    }

    fn source_metadata(
        &self,
        key: &str,
    ) -> Result<
        oi_kit_inference_checkpoint::store::TensorMetadata,
        oi_kit_inference_checkpoint::store::StoreError,
    > {
        oi_kit_inference_checkpoint::store::CheckpointSource::source_metadata(&self.inner, key)
    }

    fn acquire_lease(
        &self,
        request: oi_kit_inference_checkpoint::store::TensorReadRequest,
    ) -> Result<
        oi_kit_inference_checkpoint::store::CheckpointLease,
        oi_kit_inference_checkpoint::store::StoreError,
    > {
        self.leases.fetch_add(1, Ordering::SeqCst);
        oi_kit_inference_checkpoint::store::CheckpointSource::acquire_lease(&self.inner, request)
    }

    fn source_diagnostics(
        &self,
    ) -> Result<
        oi_kit_inference_checkpoint::store::WeightStoreDiagnostics,
        oi_kit_inference_checkpoint::store::StoreError,
    > {
        oi_kit_inference_checkpoint::store::CheckpointSource::source_diagnostics(&self.inner)
    }
}

fn counting_source() -> (CountingSource, Arc<AtomicUsize>) {
    let leases = Arc::new(AtomicUsize::new(0));
    let inner = oi_kit_inference_checkpoint::store::MemoryWeightStore::from_safetensors([(
        "owner".to_owned(),
        safetensors::Dtype::F32,
        vec![2, 2],
        vec![0; 16],
    )])
    .unwrap();
    (
        CountingSource {
            inner,
            leases: Arc::clone(&leases),
        },
        leases,
    )
}

#[test]
fn aliases_share_one_fake_backend_materialization() {
    use oi_kit_inference_checkpoint::store::TensorSelection;

    let (source, leases) = counting_source();
    let bindings = vec![
        WeightBinding::new("owner", "owner", TensorSelection::Full, 16).unwrap(),
        WeightBinding::alias("alias-a", "owner", 16).unwrap(),
        WeightBinding::alias("alias-b", "alias-a", 16).unwrap(),
    ];
    let unit = materialize_bindings::<FakeBackend>(&source, &bindings, &()).unwrap();
    assert_eq!(unit.len(), 3);
    assert_eq!(leases.load(Ordering::SeqCst), 1);
    let independent = ["replica-a", "replica-b"]
        .map(|name| WeightBinding::new(name, "owner", TensorSelection::Full, 16).unwrap());
    let replicas = materialize_bindings::<FakeBackend>(&source, &independent, &()).unwrap();
    assert_eq!(replicas.len(), 2);
    assert_eq!(leases.load(Ordering::SeqCst), 3);
}

#[test]
fn invalid_alias_graph_fails_before_any_physical_read() {
    use oi_kit_inference_checkpoint::store::TensorSelection;

    let (source, leases) = counting_source();
    let bindings = vec![
        WeightBinding::new("owner", "owner", TensorSelection::Full, 16).unwrap(),
        WeightBinding::alias("alias", "missing", 16).unwrap(),
    ];
    assert!(materialize_bindings::<FakeBackend>(&source, &bindings, &()).is_err());
    assert_eq!(leases.load(Ordering::SeqCst), 0);
}

#[test]
fn later_unsupported_recipe_fails_before_any_physical_read() {
    use oi_kit_inference_checkpoint::{
        recipe::DerivedWeightRecipe,
        store::{MemoryWeightStore, TensorSelection},
    };

    let leases = Arc::new(AtomicUsize::new(0));
    let inner = MemoryWeightStore::from_safetensors([
        (
            "first".to_owned(),
            safetensors::Dtype::F32,
            vec![2, 2],
            vec![0; 16],
        ),
        (
            "second".to_owned(),
            safetensors::Dtype::F32,
            vec![2, 2],
            vec![0; 16],
        ),
    ])
    .unwrap();
    let source: oi_kit_inference_checkpoint::store::SharedCheckpointSource =
        Arc::new(CountingSource {
            inner,
            leases: Arc::clone(&leases),
        });
    let bindings = vec![
        WeightBinding::new("first", "first", TensorSelection::Full, 16).unwrap(),
        WeightBinding::from_recipe(
            "second",
            DerivedWeightRecipe::Transpose {
                input: Box::new(DerivedWeightRecipe::source("second", TensorSelection::Full)),
                axes: vec![1, 0],
            },
            16,
        )
        .unwrap(),
    ];

    assert!(select_bindings::<FakeBackend>(Arc::clone(&source), bindings.clone()).is_err());
    assert!(materialize_bindings::<FakeBackend>(source.as_ref(), &bindings, &()).is_err());
    assert_eq!(leases.load(Ordering::SeqCst), 0);
}

#[test]
fn selected_binding_plan_does_not_repeat_backend_preflight() {
    use oi_kit_inference_checkpoint::store::{MemoryWeightStore, TensorSelection};

    let source: oi_kit_inference_checkpoint::store::SharedCheckpointSource = Arc::new(
        MemoryWeightStore::from_safetensors([(
            "single-preflight".to_owned(),
            safetensors::Dtype::F32,
            vec![2, 2],
            vec![0; 16],
        )])
        .unwrap(),
    );
    let binding =
        WeightBinding::new("weight", "single-preflight", TensorSelection::Full, 16).unwrap();
    let alias = WeightBinding::alias("alias", "weight", 16).unwrap();
    let chained_alias = WeightBinding::alias("chained", "alias", 16).unwrap();
    let selected =
        select_bindings::<FakeBackend>(source, vec![chained_alias, binding, alias]).unwrap();
    let unit = materialize_selected_bindings::<FakeBackend>(selected, &()).unwrap();
    assert_eq!(unit.len(), 3);
}

fn atomic_binding_fixture(
    bindings: &[(&str, &str)],
) -> oi_kit_inference_runtime::MaterializedUnit<FakeBackend> {
    use oi_kit_inference_checkpoint::store::{MemoryWeightStore, TensorSelection};

    let source = MemoryWeightStore::from_safetensors(bindings.iter().map(|(_, checkpoint)| {
        (
            (*checkpoint).to_owned(),
            safetensors::Dtype::F32,
            vec![2, 2],
            vec![0; 16],
        )
    }))
    .unwrap();
    let bindings = bindings
        .iter()
        .map(|(parameter, checkpoint)| {
            WeightBinding::new(*parameter, *checkpoint, TensorSelection::Full, 16).unwrap()
        })
        .collect::<Vec<_>>();
    materialize_bindings::<FakeBackend>(&source, &bindings, &()).unwrap()
}

#[test]
fn duplicate_module_parameter_identity_fails_before_mutable_traversal() {
    let unit = atomic_binding_fixture(&[("first", "first")]);
    let mut module = AtomicFakeModule {
        first: FakeTensor(vec![2, 2]),
        second: FakeTensor(vec![2, 2]),
        duplicate_identity: true,
        mutable_mismatch: false,
        mutable_visits: 0,
    };

    assert!(bind_materialized_unit::<FakeBackend, _>(&mut module, unit).is_err());
    assert_eq!(module.mutable_visits, 0);
}

#[test]
fn bind_validation_failure_is_atomic() {
    let unit = atomic_binding_fixture(&[("first", "first"), ("second", "second")]);
    let mut module = AtomicFakeModule {
        first: FakeTensor(vec![2, 2]),
        second: FakeTensor(vec![1]),
        duplicate_identity: false,
        mutable_mismatch: false,
        mutable_visits: 0,
    };
    let before = (module.first.clone(), module.second.clone());

    assert!(bind_materialized_unit::<FakeBackend, _>(&mut module, unit).is_err());
    assert_eq!(module.mutable_visits, 0);
    assert_eq!((module.first, module.second), before);
}

#[test]
fn immutable_and_mutable_traversal_disagreement_fails_before_binding() {
    let unit = atomic_binding_fixture(&[("first", "first"), ("second", "second")]);
    let mut module = AtomicFakeModule {
        first: FakeTensor(vec![2, 2]),
        second: FakeTensor(vec![2, 2]),
        duplicate_identity: false,
        mutable_mismatch: true,
        mutable_visits: 0,
    };
    let before = (module.first.clone(), module.second.clone());

    assert!(matches!(
        bind_materialized_unit::<FakeBackend, _>(&mut module, unit),
        Err(
            oi_kit_inference_runtime::ParameterOrchestrationError::ParameterTraversalMismatch { .. }
        )
    ));
    assert_eq!((module.first, module.second), before);
}

#[derive(Debug, Clone)]
struct FakeLayerState(i32);

impl RuntimeLayerState<FakeBackend> for FakeLayerState {
    type RetainedValues<'a> = std::iter::Empty<&'a FakeTensor>;

    fn retained_values(&self) -> Self::RetainedValues<'_> {
        std::iter::empty()
    }
}

impl ResettableRuntimeLayerState<FakeBackend> for FakeLayerState {
    fn reset(&mut self) -> Result<(), StateError> {
        self.0 = 0;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RetainedOrdinalLayerState(FakeTensor);

impl RuntimeLayerState<FakeBackend> for RetainedOrdinalLayerState {
    type RetainedValues<'a> = std::iter::Once<&'a FakeTensor>;

    fn retained_values(&self) -> Self::RetainedValues<'_> {
        std::iter::once(&self.0)
    }
}

#[test]
fn device_state_retention_uses_local_ordinal_with_nonzero_partition_offset() {
    let policy = LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 8).unwrap();
    let local =
        StateLayout::new(LayerSchedule::new(2, vec![policy.clone(), policy]).unwrap()).unwrap();
    let partition = oi_kit_inference_runtime::PartitionState::new(local.clone(), 5).unwrap();
    let state = DeviceState::<FakeBackend, RetainedOrdinalLayerState>::create(
        partition.layout().clone(),
        |ordinal, _| {
            Ok::<_, Infallible>(RetainedOrdinalLayerState(FakeTensor(vec![i32::try_from(
                ordinal,
            )
            .unwrap()])))
        },
    )
    .unwrap();
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root("decoder")], "decoder").unwrap();
    let units = ExecutionUnitLayout::new(&graph, [7]).unwrap();
    let global_address = units.address(6).unwrap();

    assert_eq!(partition.global_layer_offset(), 5);
    let retained = RuntimeState::retained_values(&state, 1, global_address)
        .unwrap()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(retained, [FakeTensor(vec![1])]);
    assert_eq!(global_address.index(), 6);
}

#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
struct ReplicatedSessionCounts {
    materializations: usize,
    materialization_reports: usize,
    resident_policies: usize,
    bounded_policies: usize,
    unit_constructions: usize,
    state_allocations: usize,
    forward_calls: usize,
    completion_attempts: usize,
    publications: usize,
}

#[derive(Clone, Default)]
struct ReplicatedSessionCounters {
    counts: Rc<Cell<ReplicatedSessionCounts>>,
    next_forward_failure: Rc<Cell<Option<std::io::ErrorKind>>>,
}

impl ReplicatedSessionCounters {
    fn snapshot(&self) -> ReplicatedSessionCounts {
        self.counts.get()
    }

    fn update(&self, update: impl FnOnce(&mut ReplicatedSessionCounts)) {
        let mut counts = self.snapshot();
        update(&mut counts);
        self.counts.set(counts);
    }
}

struct OrdinaryTextFixture {
    static_modules: FakeOperator,
    trace: Vec<&'static str>,
    counters: ReplicatedSessionCounters,
    inconsistent_transport: bool,
    inconsistent_identity: bool,
    unit_offset: usize,
    invocation_count: usize,
}

impl ArchitectureParameters<FakeBackend> for OrdinaryTextFixture {
    type DefinitionError = Error;

    fn state_layout(&self) -> Result<StateLayout, Self::DefinitionError> {
        StateLayout::new(
            LayerSchedule::new(
                self.invocation_count,
                vec![
                    LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap();
                    self.invocation_count
                ],
            )
            .unwrap(),
        )
        .map_err(Error::backend)
    }

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Self::DefinitionError> {
        oi_kit_inference_runtime::ModelStateIdentity::new(
            "ordinary-text-fixture",
            "ordinary-text-fixture",
            if self.inconsistent_identity {
                "different-architecture"
            } else {
                "ordinary-text-fixture"
            },
            self.invocation_count,
            state.global_layer_offset(),
            0,
            topology,
        )
        .map_err(Error::backend)
    }

    fn parameter_description(
        &self,
        _: &(),
    ) -> Result<ArchitectureParameterDescription, Self::DefinitionError> {
        let graph = self.execution_graph()?;
        let layout = self.execution_unit_layout().map_err(Error::backend)?;
        let group = oi_kit_inference_runtime::ParameterGroupSpec::new(
            "decoder.weight",
            oi_kit_inference_runtime::ParameterRole::Replicated,
            [oi_kit_inference_runtime::ParameterMemberSpec::new(
                "decoder.weight",
                [1, 1],
                oi_kit_inference_runtime::MemberSharding::Replicated,
            )],
        )
        .map_err(Error::backend)?;
        let owner = oi_kit_inference_runtime::ParameterGroupOwner::execution_unit_consumers(
            layout.group_id(0).expect("decoder group").clone(),
            self.unit_offset,
            self.unit_offset..self.unit_offset + self.invocation_count,
        );
        ArchitectureParameterDescription::new(
            &graph,
            &layout,
            [group.clone()],
            [oi_kit_inference_runtime::OwnedParameterGroupSpec::new(
                owner, group,
            )],
        )
        .map_err(Error::backend)
    }

    fn visit_static_parameters<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitor<FakeBackend>,
    {
        visitor.visit("embedding", &self.static_modules)
    }

    fn visit_static_parameters_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitorMut<FakeBackend>,
    {
        visitor.visit_mut("embedding", &mut self.static_modules)
    }
}

impl LayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for OrdinaryTextFixture
{
    type Input<'a> = &'a FakeTensor;
    type StaticModules = FakeOperator;
    type Unit = FakeUnit;
    type ForwardContext = ();
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Error;

    fn group_transport(&self, _: usize) -> ArchitectureGroupTransport {
        ArchitectureGroupTransport {
            placement: ArchitectureGroupPlacement::Pipeline,
            kind: ArchitectureGroupKind::Decoder,
            first_owner_static_roles: vec!["embedding".into()],
            last_owner_static_roles: Vec::new(),
            merge_destination: ArchitectureMergeDestination::LastOwner,
            parallel_subgroup: None,
            request_optional: self.inconsistent_transport,
        }
    }

    fn primary_execution_group(&self) -> &str {
        "decoder"
    }

    fn state_partition_plan(
        &self,
        _: &StateLayout,
    ) -> oi_kit_inference_runtime::ArchitectureStatePartitionPlan {
        oi_kit_inference_runtime::ArchitectureStatePartitionPlan::new([
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::group_units(
                0,
                0..self.invocation_count,
            ),
        ])
    }

    fn execution_graph(&self) -> Result<ExecutionGraph, Self::Error> {
        ExecutionGraph::new(vec![ExecutionGroupSpec::root("decoder")], "decoder")
            .map_err(Error::backend)
    }

    fn execution_unit_layout(
        &self,
    ) -> Result<
        ExecutionUnitLayout,
        oi_kit_inference_runtime::ArchitectureExecutionLayoutError<Self::Error>,
    > {
        let graph = self
            .execution_graph()
            .map_err(oi_kit_inference_runtime::ArchitectureExecutionLayoutError::Architecture)?;
        let complete =
            ExecutionUnitLayout::new(&graph, [self.unit_offset + self.invocation_count])?;
        Ok(complete.select(
            (self.unit_offset..self.unit_offset + self.invocation_count)
                .map(|index| complete.address(index).unwrap()),
        )?)
    }

    fn execution_unit_storage_map(
        &self,
    ) -> Result<
        oi_kit_inference_runtime::ExecutionUnitAddressMap,
        oi_kit_inference_runtime::ArchitectureExecutionLayoutError<Error>,
    > {
        Ok(self
            .parameter_description(&())
            .map_err(oi_kit_inference_runtime::ArchitectureExecutionLayoutError::Architecture)?
            .invocations()
            .clone())
    }

    fn group_unit_count(&self, group: usize) -> Result<usize, Self::Error> {
        (group == 0)
            .then_some(self.invocation_count)
            .ok_or_else(|| Error::backend("unknown ordinary text group"))
    }

    fn unit_path(&self, _: usize, _: usize) -> Result<String, Self::Error> {
        Ok("decoder.unit.0".into())
    }

    fn static_modules(&self) -> &Self::StaticModules {
        &self.static_modules
    }

    fn static_modules_mut(&mut self) -> &mut Self::StaticModules {
        &mut self.static_modules
    }

    fn build_unit(&self, _: usize, _: usize, _: &()) -> Result<Self::Unit, Self::Error> {
        self.counters
            .update(|counts| counts.unit_constructions += 1);
        Ok(FakeUnit { marker: 5 })
    }

    fn begin_forward<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.trace.push("input");
        Ok(LayeredForwardState {
            hidden: input.clone(),
            context: (),
        })
    }

    fn begin_execution_group(
        &mut self,
        _: usize,
        initial: &FakeTensor,
        _: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        Ok(initial.clone())
    }

    fn forward_unit(
        &mut self,
        _: usize,
        _: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.counters.update(|counts| counts.forward_calls += 1);
        state.as_mut()[0].0 += 1;
        if let Some(kind) = self.counters.next_forward_failure.take() {
            return Err(std::io::Error::from(kind).into());
        }
        self.trace.push("unit");
        let mut output = hidden.clone();
        output.0.push(unit.marker);
        Ok(output)
    }

    fn finish_forward(
        &mut self,
        hidden: &FakeTensor,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.trace.push("output");
        Ok(hidden.clone())
    }

    fn retained_context_values<'a>(
        &'a self,
        _: &'a Self::ForwardContext,
        _: usize,
        _: usize,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}

impl
    oi_kit_inference_runtime::ReplicatedTextArchitecture<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    > for OrdinaryTextFixture
{
    fn text_input<'a>(tokens: &'a FakeTensor, _: Option<&'a FakeTensor>) -> Self::Input<'a> {
        tokens
    }
}

struct PredictionCaptureFixture(OrdinaryTextFixture);

struct PredictionStateOperation {
    fail: bool,
}

impl
    oi_kit_inference_runtime::PredictionTargetOperation<
        PredictionCaptureFixture,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    > for PredictionStateOperation
{
    type Output = i32;

    fn apply(
        self,
        _: &mut PredictionCaptureFixture,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: Option<&()>,
        _: &(),
    ) -> Result<Self::Output, Error> {
        state.as_mut()[0].0 += 10;
        if self.fail {
            Err(Error::backend("injected prediction extension failure"))
        } else {
            Ok(state.as_ref()[0].0)
        }
    }
}

impl ArchitectureParameters<FakeBackend> for PredictionCaptureFixture {
    type DefinitionError = Error;

    fn state_layout(&self) -> Result<StateLayout, Self::DefinitionError> {
        self.0.state_layout()
    }

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Self::DefinitionError> {
        self.0.state_identity(state, topology)
    }

    fn parameter_description(
        &self,
        context: &(),
    ) -> Result<ArchitectureParameterDescription, Self::DefinitionError> {
        self.0.parameter_description(context)
    }

    fn visit_static_parameters<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitor<FakeBackend>,
    {
        self.0.visit_static_parameters(visitor)
    }

    fn visit_static_parameters_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitorMut<FakeBackend>,
    {
        self.0.visit_static_parameters_mut(visitor)
    }
}

impl LayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for PredictionCaptureFixture
{
    type Input<'a> = &'a FakeTensor;
    type StaticModules = FakeOperator;
    type Unit = FakeUnit;
    type ForwardContext = FakeTensor;
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Error;

    fn group_transport(&self, group: usize) -> ArchitectureGroupTransport {
        self.0.group_transport(group)
    }

    fn primary_execution_group(&self) -> &str {
        self.0.primary_execution_group()
    }

    fn state_partition_plan(
        &self,
        layout: &StateLayout,
    ) -> oi_kit_inference_runtime::ArchitectureStatePartitionPlan {
        self.0.state_partition_plan(layout)
    }

    fn execution_graph(&self) -> Result<ExecutionGraph, Self::Error> {
        self.0.execution_graph()
    }

    fn group_unit_count(&self, group: usize) -> Result<usize, Self::Error> {
        self.0.group_unit_count(group)
    }

    fn unit_path(&self, group: usize, index: usize) -> Result<String, Self::Error> {
        self.0.unit_path(group, index)
    }

    fn static_modules(&self) -> &Self::StaticModules {
        self.0.static_modules()
    }

    fn static_modules_mut(&mut self) -> &mut Self::StaticModules {
        self.0.static_modules_mut()
    }

    fn build_unit(
        &self,
        group: usize,
        index: usize,
        context: &(),
    ) -> Result<Self::Unit, Self::Error> {
        self.0.build_unit(group, index, context)
    }

    fn begin_forward<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        let forward = self.0.begin_forward(input, state, context)?;
        Ok(LayeredForwardState {
            context: forward.hidden.clone(),
            hidden: forward.hidden,
        })
    }

    fn begin_execution_group(
        &mut self,
        group: usize,
        initial: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _forward: &mut Self::ForwardContext,
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.0
            .begin_execution_group(group, initial, dependencies, state, &mut (), context)
    }

    fn forward_unit(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &mut Self::ForwardContext,
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        let output = self
            .0
            .forward_unit(group, index, unit, hidden, state, &mut (), context)?;
        forward.clone_from(&output);
        Ok(output)
    }

    fn finish_forward(
        &mut self,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _forward: &Self::ForwardContext,
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.0.finish_forward(hidden, state, &(), context)
    }

    fn retained_context_values<'a>(
        &'a self,
        _forward: &'a Self::ForwardContext,
        _group: usize,
        _index: usize,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }

    fn prediction_target_capture(context: &Self::ForwardContext) -> Option<&FakeTensor> {
        Some(context)
    }
}

impl
    oi_kit_inference_runtime::ReplicatedTextArchitecture<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    > for PredictionCaptureFixture
{
    fn text_input<'a>(tokens: &'a FakeTensor, _: Option<&'a FakeTensor>) -> Self::Input<'a> {
        tokens
    }
}

impl ParallelLayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for OrdinaryTextFixture
{
    fn begin_forward_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.begin_forward(input, state, context)
    }

    fn forward_unit_parallel(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &mut Self::ForwardContext,
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.forward_unit(group, index, unit, hidden, state, forward, context)
    }

    fn finish_forward_parallel(
        &mut self,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &Self::ForwardContext,
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.finish_forward(hidden, state, forward, context)
    }
}

impl PartitionedLayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for OrdinaryTextFixture
{
    type Boundary = NoAuxiliaryBoundarySchema;

    fn boundary_schema(&self) -> Result<Self::Boundary, Self::Error> {
        Ok(NoAuxiliaryBoundarySchema::new(1))
    }

    fn begin_partition<'a>(
        &mut self,
        input: LayeredPartitionInput<'a, FakeTensor, NoAuxiliaryBoundary>,
        _: Option<&FakeTensor>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &StateLayout,
        _: usize,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        let hidden = match input {
            LayeredPartitionInput::Tokens(tokens) => tokens.clone(),
            LayeredPartitionInput::Hidden { hidden, .. } => hidden,
        };
        Ok(LayeredForwardState {
            hidden,
            context: (),
        })
    }

    fn begin_partition_parallel<'a>(
        &mut self,
        input: LayeredPartitionInput<'a, FakeTensor, NoAuxiliaryBoundary>,
        mask: Option<&FakeTensor>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        expected: &StateLayout,
        first_state_ordinal: usize,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.begin_partition(input, mask, state, expected, first_state_ordinal, context)
    }

    fn finish_partition(
        &mut self,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &Self::ForwardContext,
        owns_output: bool,
        _: Option<&()>,
        context: &(),
    ) -> Result<LayeredPartitionOutput<FakeTensor, NoAuxiliaryBoundary>, Self::Error> {
        let output = self.finish_forward(hidden, state, forward, context)?;
        Ok(if owns_output {
            LayeredPartitionOutput::Final {
                output,
                retained: None,
            }
        } else {
            LayeredPartitionOutput::Boundary {
                hidden: output,
                auxiliary: NoAuxiliaryBoundary,
            }
        })
    }
}

#[derive(Clone)]
struct HybridLayerState {
    position: i32,
    attention_keys: Option<FakeTensor>,
    attention_values: Option<FakeTensor>,
    recurrent: Option<FakeTensor>,
    convolution: Option<FakeTensor>,
}

impl RuntimeLayerState<FakeBackend> for HybridLayerState {
    type RetainedValues<'a> = std::vec::IntoIter<&'a FakeTensor>;

    fn retained_values(&self) -> Self::RetainedValues<'_> {
        self.recurrent
            .iter()
            .chain(self.convolution.iter())
            .chain(self.attention_keys.iter())
            .chain(self.attention_values.iter())
            .collect::<Vec<_>>()
            .into_iter()
    }
}

impl AttentionCache<FakeTensor> for HybridLayerState {
    fn offset(&self) -> i32 {
        self.position
    }

    fn max_size(&self) -> Option<i32> {
        None
    }

    fn update_for_attention(
        &mut self,
        keys: FakeTensor,
        values: FakeTensor,
        _: &(),
    ) -> Result<(FakeTensor, FakeTensor), Error> {
        let cached_keys = self
            .attention_keys
            .as_mut()
            .ok_or_else(|| Error::backend("hybrid fixture omitted key state"))?;
        let cached_values = self
            .attention_values
            .as_mut()
            .ok_or_else(|| Error::backend("hybrid fixture omitted value state"))?;
        cached_keys.0.extend(keys.0);
        cached_values.0.extend(values.0);
        Ok((cached_keys.clone(), cached_values.clone()))
    }

    fn attention(
        &mut self,
        request: AttentionRequest<'_, FakeTensor>,
        _: &(),
    ) -> Result<FakeTensor, Error> {
        let _ = self.update_for_attention(request.keys, request.values, &())?;
        Ok(request.queries)
    }
}

impl RuntimeStateComponents<FakeBackend> for HybridLayerState {
    fn position(&self) -> i32 {
        self.position
    }

    fn fixed_component(
        &mut self,
        role: StateTensorRole,
    ) -> Result<&mut Option<FakeTensor>, StateError> {
        match role {
            StateTensorRole::Recurrent => Ok(&mut self.recurrent),
            StateTensorRole::Convolution { slot: 0 } => Ok(&mut self.convolution),
            _ => Err(StateError::UnknownComponent { role }),
        }
    }

    fn replace_fixed_components(
        &mut self,
        values: Vec<(
            oi_kit_inference_core::cache::StateTensorRole,
            Option<FakeTensor>,
        )>,
    ) -> Result<(), StateError> {
        oi_kit_inference_runtime::state::replace_fixed_components(
            [
                (StateTensorRole::Recurrent, &mut self.recurrent),
                (
                    StateTensorRole::Convolution { slot: 0 },
                    &mut self.convolution,
                ),
            ],
            values,
        )
    }

    fn advance_fixed(&mut self, tokens: i32) -> Result<(), StateError> {
        self.position = self
            .position
            .checked_add(tokens)
            .ok_or_else(|| StateError::InvalidAdvance("fixture position overflow".into()))?;
        Ok(())
    }
}

fn hybrid_policy() -> LayerCachePolicy {
    let fixed = |role, residency| {
        StateTensorPolicy::new(
            role,
            vec![
                StateTensorDimension::Batch,
                StateTensorDimension::fixed(4).unwrap(),
            ],
            StateTensorDtype::Floating,
            residency,
        )
        .unwrap()
    };
    LayerCachePolicy::key_value_with_state(
        AttentionPolicy::Full,
        1,
        4,
        vec![
            fixed(
                StateTensorRole::Recurrent,
                MutableStateResidency::LayerScopedOffloadable,
            ),
            fixed(
                StateTensorRole::Convolution { slot: 0 },
                MutableStateResidency::AlwaysDeviceMutable,
            ),
        ],
        Vec::new(),
    )
    .unwrap()
}

struct HybridFixture {
    static_modules: FakeOperator,
    trace: Vec<&'static str>,
}

struct HybridStateFactory {
    calls: Rc<Cell<usize>>,
}

impl ArchitectureStateFactory<FakeBackend> for HybridStateFactory {
    type State = DeviceState<FakeBackend, HybridLayerState>;
    type Error = Infallible;

    fn realize(&mut self, layout: &StateLayout) -> Result<Self::State, Self::Error> {
        self.calls.set(self.calls.get() + 1);
        DeviceState::create(layout.clone(), |_, policy| {
            assert_eq!(policy.fixed_state().len(), 2);
            assert_eq!(policy.components().len(), 4);
            Ok::<_, Infallible>(HybridLayerState {
                position: 0,
                attention_keys: Some(FakeTensor(vec![0])),
                attention_values: Some(FakeTensor(vec![0])),
                recurrent: Some(FakeTensor(vec![1, 4])),
                convolution: Some(FakeTensor(vec![1, 4])),
            })
        })
    }
}

impl ArchitectureParameters<FakeBackend> for HybridFixture {
    type DefinitionError = Error;

    fn state_layout(&self) -> Result<StateLayout, Self::DefinitionError> {
        StateLayout::new(LayerSchedule::new(1, vec![hybrid_policy()]).unwrap())
            .map_err(Error::backend)
    }

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Self::DefinitionError> {
        oi_kit_inference_runtime::ModelStateIdentity::new(
            "hybrid-fixture",
            "hybrid-fixture",
            "hybrid-fixture",
            1,
            state.global_layer_offset(),
            0,
            topology,
        )
        .map_err(Error::backend)
    }

    fn parameter_description(
        &self,
        _: &(),
    ) -> Result<ArchitectureParameterDescription, Self::DefinitionError> {
        let graph = self.execution_graph()?;
        let layout = ExecutionUnitLayout::new(&graph, [1]).map_err(Error::backend)?;
        ArchitectureParameterDescription::new(&graph, &layout, [], []).map_err(Error::backend)
    }

    fn visit_static_parameters<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitor<FakeBackend>,
    {
        visitor.visit("embedding", &self.static_modules)
    }

    fn visit_static_parameters_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitorMut<FakeBackend>,
    {
        visitor.visit_mut("embedding", &mut self.static_modules)
    }
}

impl LayeredArchitecture<FakeBackend, DeviceState<FakeBackend, HybridLayerState>>
    for HybridFixture
{
    type Input<'a> = i32;
    type StaticModules = FakeOperator;
    type Unit = FakeUnit;
    type ForwardContext = ();
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Error;

    fn group_transport(&self, _: usize) -> ArchitectureGroupTransport {
        ArchitectureGroupTransport {
            placement: ArchitectureGroupPlacement::Pipeline,
            kind: ArchitectureGroupKind::Decoder,
            first_owner_static_roles: vec!["embedding".into()],
            last_owner_static_roles: Vec::new(),
            merge_destination: ArchitectureMergeDestination::LastOwner,
            parallel_subgroup: None,
            request_optional: false,
        }
    }

    fn primary_execution_group(&self) -> &str {
        "hybrid"
    }

    fn state_partition_plan(
        &self,
        _: &StateLayout,
    ) -> oi_kit_inference_runtime::ArchitectureStatePartitionPlan {
        oi_kit_inference_runtime::ArchitectureStatePartitionPlan::new([
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::group_units(0, 0..1),
        ])
    }

    fn execution_graph(&self) -> Result<ExecutionGraph, Self::Error> {
        ExecutionGraph::new(vec![ExecutionGroupSpec::root("hybrid")], "hybrid")
            .map_err(Error::backend)
    }

    fn group_unit_count(&self, group: usize) -> Result<usize, Self::Error> {
        (group == 0)
            .then_some(1)
            .ok_or_else(|| Error::backend("unknown hybrid fixture group"))
    }

    fn unit_path(&self, _: usize, _: usize) -> Result<String, Self::Error> {
        Ok("hybrid.unit.0".into())
    }

    fn static_modules(&self) -> &Self::StaticModules {
        &self.static_modules
    }

    fn static_modules_mut(&mut self) -> &mut Self::StaticModules {
        &mut self.static_modules
    }

    fn build_unit(&self, _: usize, _: usize, _: &()) -> Result<Self::Unit, Self::Error> {
        Ok(FakeUnit { marker: 7 })
    }

    fn begin_forward<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut DeviceState<FakeBackend, HybridLayerState>,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.trace.push("input");
        Ok(LayeredForwardState {
            hidden: FakeTensor(vec![input]),
            context: (),
        })
    }

    fn begin_execution_group(
        &mut self,
        _: usize,
        initial: &FakeTensor,
        _: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut DeviceState<FakeBackend, HybridLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        Ok(initial.clone())
    }

    fn forward_unit(
        &mut self,
        _: usize,
        _: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, HybridLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        let layer =
            oi_kit_inference_runtime::LayerRuntimeState::layer(state, 0).map_err(Error::backend)?;
        let input = hidden.0[0];
        let (keys, values) = AttentionCache::update_for_attention(
            layer,
            FakeTensor(vec![1, input]),
            FakeTensor(vec![1, unit.marker]),
            &(),
        )?;
        RuntimeStateComponents::<FakeBackend>::fixed_component(layer, StateTensorRole::Recurrent)
            .map_err(|error| Error::backend(error.to_string()))?
            .as_mut()
            .unwrap()
            .0
            .push(input);
        RuntimeStateComponents::<FakeBackend>::fixed_component(
            layer,
            StateTensorRole::Convolution { slot: 0 },
        )
        .map_err(|error| Error::backend(error.to_string()))?
        .as_mut()
        .unwrap()
        .0
        .push(unit.marker);
        RuntimeStateComponents::<FakeBackend>::advance_fixed(layer, 2)
            .map_err(|error| Error::backend(error.to_string()))?;
        self.trace.push("unit");
        Ok(FakeTensor(vec![
            input,
            layer.position,
            i32::try_from(keys.0.len()).unwrap(),
            i32::try_from(values.0.len()).unwrap(),
        ]))
    }

    fn finish_forward(
        &mut self,
        hidden: &FakeTensor,
        _: &mut DeviceState<FakeBackend, HybridLayerState>,
        _: &Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.trace.push("output");
        Ok(hidden.clone())
    }

    fn retained_context_values<'a>(
        &'a self,
        _: &'a Self::ForwardContext,
        _: usize,
        _: usize,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}

#[test]
fn heterogeneous_state_uses_the_component_extension_contract() {
    let architecture = HybridFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let calls = Rc::new(Cell::new(0));
    let mut factory = HybridStateFactory {
        calls: Rc::clone(&calls),
    };
    let mut state = realize_architecture_state::<FakeBackend, _, _>(&architecture, &mut factory)
        .expect("architecture-selected heterogeneous state realization");
    assert_eq!(state.layout().layer(0).unwrap().fixed_state().len(), 2);
    assert_eq!(calls.get(), 1);
    let mut runtime = ResidentRuntime::new(architecture, &()).unwrap();
    let output = runtime.forward(11, &mut state, &()).unwrap();
    let layer = oi_kit_inference_runtime::LayerRuntimeState::layer(&mut state, 0).unwrap();
    assert_eq!(RuntimeStateComponents::<FakeBackend>::position(layer), 2);
    assert_eq!(
        RuntimeStateComponents::<FakeBackend>::fixed_component(
            layer,
            StateTensorRole::Convolution { slot: 0 },
        )
        .unwrap()
        .as_ref()
        .unwrap(),
        &FakeTensor(vec![1, 4, 7])
    );
    assert_eq!(layer.recurrent, Some(FakeTensor(vec![1, 4, 11])));
    assert_eq!(layer.attention_keys, Some(FakeTensor(vec![0, 1, 11])));
    assert_eq!(layer.attention_values, Some(FakeTensor(vec![0, 1, 7])));
    assert_eq!(output, FakeTensor(vec![11, 2, 3, 3]));
    assert_eq!(runtime.architecture().trace, ["input", "unit", "output"]);
}

#[test]
fn named_frame_local_segment_resets_without_touching_persistent_state() {
    let policies = (0..4)
        .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
        .collect();
    let layout = StateLayout::segmented(
        LayerSchedule::new(4, policies).unwrap(),
        [
            StateSegmentSpec::new("temporal", 0..2, StateSegmentLifetime::Persistent, 0).unwrap(),
            StateSegmentSpec::new("depth", 2..4, StateSegmentLifetime::FrameLocal, 0).unwrap(),
        ],
    )
    .unwrap();
    let mut state = DeviceState::<FakeBackend, FakeLayerState>::create(layout, |layer, _| {
        Ok::<_, Infallible>(FakeLayerState(i32::try_from(layer).unwrap() + 1))
    })
    .unwrap();

    state
        .reset_segment(&StateSegmentId::new("depth").unwrap())
        .unwrap();
    assert_eq!(
        state
            .as_ref()
            .iter()
            .map(|layer| layer.0)
            .collect::<Vec<_>>(),
        [1, 2, 0, 0]
    );

    let error = state
        .reset_segment(&StateSegmentId::new("missing").unwrap())
        .unwrap_err();
    assert!(matches!(
        error,
        oi_kit_inference_runtime::StateError::UnknownSegment { .. }
    ));
    assert_eq!(
        state
            .as_ref()
            .iter()
            .map(|layer| layer.0)
            .collect::<Vec<_>>(),
        [1, 2, 0, 0]
    );
}

#[derive(Debug, Clone)]
struct FakeUnit {
    marker: i32,
}

struct RecordingLease {
    ordinal: usize,
    unit: FakeUnit,
}

impl std::ops::Deref for RecordingLease {
    type Target = FakeUnit;

    fn deref(&self) -> &Self::Target {
        &self.unit
    }
}

impl std::ops::DerefMut for RecordingLease {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.unit
    }
}

#[derive(Clone)]
struct RecordingPolicy {
    units: Vec<Option<FakeUnit>>,
    addresses: Vec<(usize, usize, usize)>,
    forward_active: bool,
    aborts: usize,
}

impl RecordingPolicy {
    fn new(units: Vec<FakeUnit>) -> Self {
        Self {
            units: units.into_iter().map(Some).collect(),
            addresses: Vec::new(),
            forward_active: false,
            aborts: 0,
        }
    }

    fn bounded(unit_count: usize) -> Self {
        Self {
            units: (0..unit_count).map(|_| None).collect(),
            addresses: Vec::new(),
            forward_active: false,
            aborts: 0,
        }
    }
}

impl LayerwisePolicy<FakeBackend, FakeUnit> for RecordingPolicy {
    type Lease = RecordingLease;
    type Error = Error;

    fn inspect_unit<E, F, V>(
        &mut self,
        ordinal: usize,
        address: ExecutionUnitAddress,
        build: F,
        operation: V,
        context: &(),
    ) -> Result<bool, oi_kit_inference_runtime::LayerwiseAcquireError<E, Self::Error>>
    where
        F: FnOnce(&()) -> Result<FakeUnit, E>,
        V: FnOnce(&mut FakeUnit) -> Result<(), Self::Error>,
    {
        if self.forward_active {
            return Err(oi_kit_inference_runtime::LayerwiseAcquireError::Policy(
                "inspection during forward".into(),
            ));
        }
        let resident = self.units.get(ordinal).is_some_and(Option::is_some);
        let mut lease = self.acquire(ordinal, address, build, context)?;
        let result = operation(&mut lease);
        if resident {
            self.units[ordinal] = Some(lease.unit);
        }
        result.map_err(oi_kit_inference_runtime::LayerwiseAcquireError::Policy)?;
        Ok(true)
    }

    fn begin(&mut self, _: &FakeTensor, _: &()) -> Result<(), Self::Error> {
        if self.forward_active {
            return Err("fixture forward remained active".into());
        }
        self.forward_active = true;
        Ok(())
    }

    fn abort(&mut self, active: Option<(usize, ExecutionUnitAddress, Self::Lease)>, _: &()) {
        if let Some((ordinal, _, lease)) = active {
            assert_eq!(lease.ordinal, ordinal);
            assert!(self.units[ordinal].replace(lease.unit).is_none());
        }
        self.forward_active = false;
        self.aborts += 1;
    }

    fn acquire<E, F>(
        &mut self,
        ordinal: usize,
        address: ExecutionUnitAddress,
        build: F,
        context: &(),
    ) -> Result<Self::Lease, oi_kit_inference_runtime::LayerwiseAcquireError<E, Self::Error>>
    where
        F: FnOnce(&()) -> Result<FakeUnit, E>,
    {
        self.addresses
            .push((ordinal, address.group(), address.index()));
        let slot = self
            .units
            .get_mut(ordinal)
            .ok_or_else(|| Error::from("invalid fixture acquisition"))
            .map_err(oi_kit_inference_runtime::LayerwiseAcquireError::Policy)?;
        let unit = match slot.take() {
            Some(unit) => unit,
            None => build(context)
                .map_err(oi_kit_inference_runtime::LayerwiseAcquireError::Architecture)?,
        };
        Ok(RecordingLease { ordinal, unit })
    }

    fn complete<'a, StateValues, ContextValues>(
        &mut self,
        ordinal: usize,
        _: ExecutionUnitAddress,
        lease: Self::Lease,
        _: &'a FakeTensor,
        _: StateValues,
        _: ContextValues,
        _: &(),
    ) -> Result<(), Self::Error>
    where
        FakeTensor: 'a,
        StateValues: Iterator<Item = &'a FakeTensor>,
        ContextValues: Iterator<Item = &'a FakeTensor>,
    {
        if lease.ordinal != ordinal {
            return Err("fixture completion ordinal drifted".into());
        }
        self.units[ordinal] = Some(lease.unit);
        Ok(())
    }

    fn finish(&mut self, _: &FakeTensor, _: &()) -> Result<(), Self::Error> {
        self.forward_active = false;
        Ok(())
    }
}

const FIXTURE_CACHE_BLOCK_TOKENS: i32 = 4;

fn reference_cache_policy() -> CacheResidencyPolicy {
    CacheResidencyPolicy::Paged(
        oi_kit_inference_runtime::PagedCacheOptions::new(
            FIXTURE_CACHE_BLOCK_TOKENS,
            1 << 20,
            1 << 20,
            1,
        )
        .unwrap(),
    )
}

#[derive(Default)]
struct ReferenceCacheRestore(BTreeMap<usize, i32>);

impl oi_kit_inference_core::cache::mechanisms::PromptCacheBlockRestore for ReferenceCacheRestore {
    fn retain_block(
        &mut self,
        block: &oi_kit_inference_core::cache::PromptCacheBlock,
        pinned: bool,
        source: Arc<dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload>,
        _: std::path::PathBuf,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        self.transfer_block(block, pinned, source.as_ref())
    }

    fn transfer_block(
        &mut self,
        block: &oi_kit_inference_core::cache::PromptCacheBlock,
        _: bool,
        source: &dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        let mut keys = vec![0; (block.logical_bytes / 2) as usize];
        let mut values = vec![0; keys.len()];
        source.read_into(&mut [
            (&block.first_array, &mut keys),
            (&block.second_array, &mut values),
        ])?;
        self.0.insert(
            block.global_layer,
            i32::from_le_bytes(keys[..4].try_into().unwrap()),
        );
        Ok(())
    }
}

impl oi_kit_inference_core::cache::mechanisms::PromptCacheStateRestore for ReferenceCacheRestore {
    fn transfer_state(
        &mut self,
        _: &oi_kit_inference_core::cache::PromptCacheStateTensor,
        _: &dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload,
    ) -> Result<(), oi_kit_inference_core::BackendFailure> {
        unreachable!("fixture has only paged key/value state")
    }
}

impl oi_kit_inference_runtime::cache::live::RestoreCache<()> for ReferenceCacheRestore {
    type Restored = BTreeMap<usize, i32>;

    fn begin(
        _: &oi_kit_inference_runtime::PagedCacheOptions,
        _: &(),
    ) -> Result<Self, oi_kit_inference_runtime::cache::live::CacheResidencyError> {
        Ok(Self::default())
    }

    fn complete(
        self,
        _: &oi_kit_inference_core::cache::PromptCacheManifest,
    ) -> Result<Self::Restored, oi_kit_inference_runtime::cache::live::CacheResidencyError> {
        Ok(self.0)
    }
}

struct ReferenceCachePayload(Vec<u8>);

impl oi_kit_inference_core::cache::mechanisms::PromptCachePayload for ReferenceCachePayload {
    fn bytes(&self) -> Result<Vec<&[u8]>, oi_kit_inference_core::BackendFailure> {
        Ok(vec![&self.0, &self.0])
    }
}

struct ReferenceCacheExport {
    inventory: oi_kit_inference_core::cache::mechanisms::PromptCacheExportInventory,
    layers: Vec<i32>,
}

impl oi_kit_inference_core::cache::mechanisms::PromptCacheExport for ReferenceCacheExport {
    type Payload = ReferenceCachePayload;

    fn inventory(&self) -> &oi_kit_inference_core::cache::mechanisms::PromptCacheExportInventory {
        &self.inventory
    }

    fn transfer_block(
        &self,
        index: usize,
    ) -> Result<Self::Payload, oi_kit_inference_core::BackendFailure> {
        let bytes = self.inventory.blocks[index].tensors[0].bytes;
        Ok(ReferenceCachePayload(
            self.layers[index].to_le_bytes().repeat(bytes as usize / 4),
        ))
    }

    fn transfer_state(
        &self,
        _: usize,
    ) -> Result<Self::Payload, oi_kit_inference_core::BackendFailure> {
        unreachable!("fixture has only paged key/value state")
    }
}

type PreparedPartitionObservation = Rc<RefCell<Option<(Vec<usize>, Vec<Vec<usize>>)>>>;

struct ReferenceTextMechanisms {
    tasks: Rc<RefCell<Vec<ReplicatedTextMaterializationTask>>>,
    completions: Rc<RefCell<Vec<FakeTensor>>>,
    counters: ReplicatedSessionCounters,
    fail_completion: Rc<Cell<bool>>,
    fail_checkpoint: bool,
    fail_construction_report: bool,
    prepared_partition: Option<PreparedPartitionObservation>,
    prompt_cache: bool,
}

impl oi_kit_inference_runtime::replicated_session::ReplicatedTextSnapshotPrimitives<FakeBackend>
    for ReferenceTextMechanisms
{
    fn estimate_snapshot_state(
        &self,
        _: &Self::State,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        Some(oi_kit_inference_core::execution_control::SnapshotEstimate {
            retained_bytes: 64,
            copy_bytes: 64,
        })
    }
    fn estimate_reset_state(
        &self,
        _: &Self::State,
    ) -> Option<oi_kit_inference_core::execution_control::SnapshotEstimate> {
        Some(oi_kit_inference_core::execution_control::SnapshotEstimate {
            retained_bytes: 64,
            copy_bytes: 64,
        })
    }
    fn copy_snapshot_state(
        &mut self,
        state: &Self::State,
        _: &(),
    ) -> Result<Self::State, Self::Error> {
        if self.fail_checkpoint {
            return Err("injected independent copy failure".into());
        }
        Ok(state.clone())
    }
}

struct InMemoryUnitBinding(ReplicatedSessionCounters);

impl oi_kit_inference_runtime::WeightResidencyStorage for InMemoryUnitBinding {
    type Owner = ();
}

struct InMemoryUnitStorage {
    counters: ReplicatedSessionCounters,
    unit_count: usize,
}

impl oi_kit_inference_runtime::BindReplicatedParameterStorage<FakeBackend> for InMemoryUnitBinding {
    type Storage = InMemoryUnitStorage;
    type WeightStorage = InMemoryUnitBinding;

    fn bind<A, S>(
        self,
        prepared: Option<oi_kit_inference_runtime::PreparedReplicatedParameterBindings>,
        _: oi_kit_inference_runtime::ReplicatedWeightOptions<InMemoryUnitBinding>,
        _: &mut A,
        selected: &oi_kit_inference_runtime::SelectedReplicatedTextRealization,
    ) -> Result<Self::Storage, oi_kit_inference_core::BackendFailure>
    where
        S: oi_kit_inference_runtime::RuntimeState<FakeBackend>,
        A: oi_kit_inference_runtime::LayeredArchitecture<FakeBackend, S>,
    {
        assert!(prepared.is_none());
        Ok(InMemoryUnitStorage {
            counters: self.0,
            unit_count: selected.requirements().execution_units().len(),
        })
    }
}

impl oi_kit_inference_core::checkpoint_mechanisms::ExactParameterMaterializer<FakeBackend>
    for FakeBackend
{
    fn parameter_target(
        _: &FakeTensor,
    ) -> Option<oi_kit_inference_core::checkpoint_mechanisms::ParameterBindingTarget> {
        None
    }

    fn lower_mxfp4(
        _: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        _: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<
        oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        oi_kit_inference_core::BackendFailure,
    > {
        unreachable!("preinstalled fixture parameters do not lower recipes")
    }

    fn quantizer(
        _: &(),
    ) -> Result<
        Box<
            dyn oi_kit_inference_core::checkpoint_mechanisms::bounded_quantization::BoundedQuantizationBackend
                + '_,
        >,
        oi_kit_inference_core::BackendFailure,
    >{
        unreachable!("preinstalled fixture parameters are never transformed")
    }
}

impl oi_kit_inference_runtime::replicated_session::ReplicatedUnitBinding<FakeBackend, FakeUnit>
    for ReferenceTextMechanisms
{
    type PolicyError = Error;
    type Policy = RecordingPolicy;
}

struct ReferenceLiveCache(oi_kit_inference_runtime::PagedCacheOptions);

impl oi_kit_inference_runtime::cache::live::SelectedLiveCache for ReferenceLiveCache {
    fn open(
        selected: &oi_kit_inference_runtime::SelectedStateRealization,
    ) -> Result<Option<Self>, oi_kit_inference_core::BackendFailure> {
        selected
            .paging_options()
            .map(|options| options.cloned().map(Self))
            .map_err(oi_kit_inference_core::BackendFailure::from_error)
    }
}

impl oi_kit_inference_runtime::replicated_session::ReplicatedTextState<FakeBackend>
    for ReferenceTextMechanisms
{
    type State = DeviceState<FakeBackend, FakeLayerState>;

    type StateCheckpoint = DeviceState<FakeBackend, FakeLayerState>;

    type StateReport = Vec<i32>;

    type Error = Error;

    type LiveCache = ReferenceLiveCache;

    fn allocate_state(
        &mut self,
        selected: &oi_kit_inference_runtime::state::StateAllocation<'_>,
        cache: Option<Self::LiveCache>,
        _: Option<oi_kit_inference_core::cache::CacheRankIdentity>,
        _: usize,
        _: &(),
    ) -> Result<Self::State, Self::Error> {
        if cache.is_some_and(|cache| cache.0.block_size_tokens() != FIXTURE_CACHE_BLOCK_TOKENS) {
            return Err("unexpected reference live-cache block size".into());
        }
        self.counters.update(|counts| counts.state_allocations += 1);
        DeviceState::create(selected.layout().clone(), |_, _| {
            Ok::<_, Error>(FakeLayerState(0))
        })
    }

    fn checkpoint_state(
        &mut self,
        state: &Self::State,
        _: &(),
    ) -> Result<Self::StateCheckpoint, Self::Error> {
        if self.fail_checkpoint || auxiliary_observation::checkpoint_failure() {
            Err("injected state checkpoint failure".into())
        } else {
            Ok(state.clone())
        }
    }

    fn restore_state(
        &mut self,
        state: &mut Self::State,
        checkpoint: Self::StateCheckpoint,
        _: &(),
    ) -> Result<(), Self::Error> {
        *state = checkpoint;
        Ok(())
    }

    type CacheRestore = ReferenceCacheRestore;

    fn install_restored_cache(
        &mut self,
        restored: BTreeMap<usize, i32>,
        _: Option<oi_kit_inference_core::cache::CacheRankIdentity>,
        global_layer_start: usize,
        _: i32,
        _: &[i32],
        selected: &oi_kit_inference_runtime::state::StateAllocation<'_>,
    ) -> Result<Self::State, Self::Error> {
        if !self.prompt_cache {
            return Err("prompt cache is not selected by this fixture".into());
        }
        let mut state = DeviceState::create(selected.layout().clone(), |_, _| {
            Ok::<_, Error>(FakeLayerState(0))
        })?;
        for (layer, value) in restored {
            state.as_mut()[layer - global_layer_start].0 = value;
        }
        Ok(state)
    }

    type CacheExport = ReferenceCacheExport;

    fn cache_export(
        &mut self,
        state: &mut Self::State,
        descriptor: &oi_kit_inference_core::cache::PromptCacheDescriptor,
        layer_frontiers: &[i32],
    ) -> Result<Self::CacheExport, Self::Error> {
        if !self.prompt_cache {
            return Err("prompt cache is not selected by this fixture".into());
        }
        let batch = i32::try_from(descriptor.batch_size()).map_err(|_| "invalid cache batch")?;
        let blocks = layer_frontiers
            .iter()
            .enumerate()
            .map(|(layer, &frontier)| {
                let tensor =
                    oi_kit_inference_core::cache::mechanisms::PromptCacheTensorLayout::new(
                        vec![batch, 1, frontier, 1],
                        "Float32".into(),
                    )
                    .map_err(|_| "invalid cache tensor")?;
                Ok(
                    oi_kit_inference_core::cache::mechanisms::PromptCacheExportBlock {
                        id: oi_kit_inference_core::cache::CacheBlockId {
                            session_id: 1,
                            global_layer: descriptor.global_layer_start() + layer,
                            representation:
                                oi_kit_inference_core::cache::CacheRepresentation::KeyValue,
                            start: 0,
                            end: i64::from(frontier),
                            rank: descriptor.topology().cache_rank_identity(),
                        },
                        tensors: [tensor.clone(), tensor],
                    },
                )
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(ReferenceCacheExport {
            inventory: oi_kit_inference_core::cache::mechanisms::PromptCacheExportInventory {
                block_size_tokens: FIXTURE_CACHE_BLOCK_TOKENS,
                blocks,
                states: Vec::new(),
                unsealed_streams: Default::default(),
                transfer_bytes: 0,
            },
            layers: state.as_ref().iter().map(|layer| layer.0).collect(),
        })
    }

    fn state_roots(_: &Self::State) -> Vec<&FakeTensor> {
        Vec::new()
    }

    fn state_report(&self, state: &Self::State) -> Result<Self::StateReport, Self::Error> {
        if state.optional_layout().is_none() {
            return Ok(Vec::new());
        }
        Ok(state.as_ref().iter().map(|layer| layer.0).collect())
    }

    fn parameter_storage_error(error: oi_kit_inference_core::BackendFailure) -> Self::Error {
        error.into()
    }
}

impl oi_kit_inference_runtime::replicated_session::ReplicatedTextPrimitives<FakeBackend>
    for ReferenceTextMechanisms
{
    fn prebound_materialization_report(
        &mut self,
    ) -> Result<
        Option<oi_kit_inference_checkpoint::quantization::WeightMaterializationReport>,
        Self::Error,
    > {
        self.counters
            .update(|counts| counts.materialization_reports += 1);
        if self.fail_construction_report {
            return Err("injected construction report failure".into());
        }
        let tasks = self.tasks.borrow();
        Ok(Some(
            oi_kit_inference_checkpoint::quantization::WeightMaterializationReport {
                transformed_weights: tasks
                    .iter()
                    .filter(|task| {
                        matches!(
                            task.lowering(),
                            WeightLoweringKind::Transform | WeightLoweringKind::DerivedTransform
                        )
                    })
                    .count(),
                source_tiles: tasks.len(),
                output_bytes: u64::try_from(tasks.len()).unwrap(),
                ..Default::default()
            },
        ))
    }

    type Parameters = FakeBackend;

    fn parameter_source(
        &self,
    ) -> Option<oi_kit_inference_checkpoint::store::SharedCheckpointSource> {
        None
    }

    fn observe_prebound_parameter_tasks(
        &mut self,
        task_partition: &oi_kit_inference_runtime::ReplicatedTextMaterializationPartitionPlan,
        tasks: &[ReplicatedTextMaterializationTask],
    ) {
        if let Some(recorded) = &self.prepared_partition {
            *recorded.borrow_mut() = Some((
                task_partition.static_task_indices().to_vec(),
                task_partition.unit_task_indices().to_vec(),
            ));
        }
        self.counters.update(|counts| counts.materializations += 1);
        self.tasks.borrow_mut().extend_from_slice(tasks);
    }

    type UnitStorage = InMemoryUnitStorage;

    type WeightStorage = InMemoryUnitBinding;

    type UnitBinding<'a> = InMemoryUnitBinding;

    fn take_parameter_storage(&mut self) -> Result<Self::UnitBinding<'_>, Self::Error> {
        Ok(InMemoryUnitBinding(self.counters.clone()))
    }

    fn index_text_output(
        &mut self,
        output: FakeTensor,
        sequence_index: i32,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        assert_eq!(sequence_index, -1);
        output
            .0
            .last()
            .copied()
            .map(|value| FakeTensor(vec![value]))
            .ok_or_else(|| Error::from("empty text output"))
    }

    fn complete(
        &mut self,
        output: &FakeTensor,
        _: &[&FakeTensor],
        _: &(),
    ) -> Result<(), Self::Error> {
        PARTITION_COMMIT_TRACE.with(|trace| {
            if let Some(trace) = trace.borrow().as_ref() {
                trace.borrow_mut().push("complete");
            }
        });
        COMPOSITE_FORWARD_RESOURCE.with(|resource| {
            if let Some(dropped) = resource.borrow().as_ref() {
                assert!(
                    !dropped.get(),
                    "architecture forward resources were dropped before exact completion"
                );
            }
        });
        self.counters
            .update(|counts| counts.completion_attempts += 1);
        if self.fail_completion.get() {
            return Err(std::io::Error::other("fixture completion failed").into());
        }
        self.completions.borrow_mut().push(output.clone());
        self.counters.update(|counts| counts.publications += 1);
        Ok(())
    }
}

impl
    oi_kit_inference_runtime::bounded_execution::units::BindResidentPolicy<
        FakeBackend,
        FakeUnit,
        InMemoryUnitStorage,
    > for RecordingPolicy
{
    fn bind_resident(
        storage: InMemoryUnitStorage,
        units: Vec<FakeUnit>,
        _: &(),
    ) -> Result<Self, oi_kit_inference_core::BackendFailure> {
        storage
            .counters
            .update(|counts| counts.resident_policies += 1);
        Ok(Self::new(units))
    }
}

impl
    oi_kit_inference_runtime::bounded_execution::units::BindBoundedPolicy<
        FakeUnit,
        InMemoryUnitStorage,
    > for RecordingPolicy
{
    fn bind_bounded(storage: InMemoryUnitStorage) -> Self {
        storage
            .counters
            .update(|counts| counts.bounded_policies += 1);
        Self::bounded(storage.unit_count)
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum DeniedReferenceMechanism {
    Storage,
    State,
    Observation,
    Persistence,
    Completion,
}

fn try_select_reference_text(
    architecture: &OrdinaryTextFixture,
    residency: LayerWeightResidency,
    denied: Option<DeniedReferenceMechanism>,
) -> Result<
    oi_kit_inference_runtime::SelectedReplicatedTextRealization,
    oi_kit_inference_runtime::ReplicatedTextSelectionError,
> {
    try_select_reference_text_with_completion(
        architecture,
        residency,
        denied,
        true,
        false,
        CacheResidencyPolicy::Device,
    )
}

fn try_select_reference_text_with_completion(
    architecture: &OrdinaryTextFixture,
    residency: LayerWeightResidency,
    denied: Option<DeniedReferenceMechanism>,
    exact_completion: bool,
    chunked_request: bool,
    cache_policy: CacheResidencyPolicy,
) -> Result<
    oi_kit_inference_runtime::SelectedReplicatedTextRealization,
    oi_kit_inference_runtime::ReplicatedTextSelectionError,
> {
    let graph = architecture.execution_graph().unwrap();
    let units = ExecutionUnitLayout::new(&graph, [architecture.invocation_count]).unwrap();
    let state_layout = architecture.state_layout().unwrap();
    let source = oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(
        oi_kit_inference_checkpoint::StoredDtype::F32,
    );
    let parameter = ReplicatedTextParameterRequirement::new(
        "decoder.weight",
        vec!["decoder.weight".into()],
        vec![ReplicatedTextPhysicalSource::new(
            "decoder.weight",
            "decoder.weight",
            "model.safetensors",
            "decoder.weight",
            source.clone(),
            4,
        )
        .unwrap()],
        vec!["decoder.weight.alias".into()],
        Some(source.clone()),
        Some(vec![1, 1]),
        vec![1, 1],
        oi_kit_inference_checkpoint::LinearFormat::Dense,
        ReplicatedTextParameterRole::LinearWeight,
        ReplicatedTextParameterOwner::ExecutionUnit {
            group: "decoder".into(),
            unit: 0,
        },
        ReplicatedTextParameterPresence::Required,
        oi_kit_inference_runtime::ParameterTransformConstraint::None,
    )
    .unwrap();
    let lowering = WeightLoweringCapability::new(
        parameter
            .lowering_descriptor(oi_kit_inference_checkpoint::LinearFormat::Dense)
            .unwrap(),
        WeightLoweringKind::Direct,
    );
    let requirements = ReplicatedTextRequirements::new(
        "ordinary-text-fixture",
        NeuralOperatorCapabilities::NONE,
        graph,
        units,
        vec![architecture.group_transport(0)],
        state_layout.clone(),
        ReplicatedTextStateAccess::KeyValue,
        vec![parameter],
    )
    .unwrap()
    .with_floating_state_source(oi_kit_inference_core::checkpoint::TensorDtype::F32)
    .with_chunked_prefill(chunked_request);
    let component_mechanisms = if denied == Some(DeniedReferenceMechanism::State) {
        Vec::new()
    } else {
        state_layout
            .layers()
            .iter()
            .enumerate()
            .flat_map(|(layer, policy)| {
                policy
                    .components()
                    .into_iter()
                    .map(move |component| {
                        StateComponentMechanism::new(
                            layer,
                            component,
                            Some(StateComponentPlacement::Device),
                            Some(StateComponentPlacement::Paged),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let state_mechanisms = StateMechanismCapabilities::new(component_mechanisms)
        .with_floating_state_dtype(
            oi_kit_inference_core::checkpoint::TensorDtype::F32,
            oi_kit_inference_runtime::StateStorageDtype::F32,
        )
        .with_transactions(true, true)
        .with_reset(true)
        .with_prompt_cache(denied != Some(DeniedReferenceMechanism::Persistence))
        .with_observation_retention(denied != Some(DeniedReferenceMechanism::Observation));
    let weight_residencies = if denied == Some(DeniedReferenceMechanism::Storage) {
        vec![WeightResidencyMechanism::Windowed]
    } else {
        vec![
            WeightResidencyMechanism::Resident,
            WeightResidencyMechanism::Windowed,
        ]
    };
    let session_capabilities = if denied == Some(DeniedReferenceMechanism::Observation) {
        oi_kit_inference_core::SessionCapabilities::default()
    } else {
        oi_kit_inference_core::SessionCapabilities::new(false, true, true)
    };
    let capabilities = BackendMechanismCapabilities::new(
        NeuralOperatorCapabilities::NONE,
        vec![lowering],
        weight_residencies,
        state_mechanisms,
    )
    .with_chunked_prefill(chunked_request)
    .with_session(session_capabilities)
    .with_prompt_cache(denied != Some(DeniedReferenceMechanism::Persistence))
    .with_exact_completion(denied != Some(DeniedReferenceMechanism::Completion));
    let request = ReplicatedTextSelectionRequest::new(residency, cache_policy)
        .with_session(oi_kit_inference_core::SessionCapabilities::new(
            false, true, true,
        ))
        .with_exact_completion(exact_completion)
        .with_prompt_cache(true);
    select_replicated_text_realization(&requirements, &request, &capabilities)
}

fn selected_reference_text(
    architecture: &OrdinaryTextFixture,
    residency: LayerWeightResidency,
) -> oi_kit_inference_runtime::SelectedReplicatedTextRealization {
    try_select_reference_text(architecture, residency, None).unwrap()
}

fn selected_reference_text_with_cache(
    architecture: &OrdinaryTextFixture,
) -> oi_kit_inference_runtime::SelectedReplicatedTextRealization {
    try_select_reference_text_with_completion(
        architecture,
        LayerWeightResidency::FullyResident,
        None,
        true,
        false,
        reference_cache_policy(),
    )
    .unwrap()
}

struct FinalOutputReplacement;

impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> for FinalOutputReplacement {
    fn observe(&mut self, path: &str, _: &FakeTensor) -> Result<(), Error> {
        if path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH {
            PARTITION_COMMIT_TRACE.with(|trace| {
                if let Some(trace) = trace.borrow().as_ref() {
                    trace.borrow_mut().push("observe");
                }
            });
        }
        Ok(())
    }

    fn intervene(&mut self, path: &str, _: &FakeTensor) -> Result<Option<FakeTensor>, Error> {
        Ok(
            (path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH)
                .then(|| FakeTensor(vec![99])),
        )
    }
}

struct CommitOrderingObserver;

impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> for CommitOrderingObserver {
    fn observe(&mut self, path: &str, _: &FakeTensor) -> Result<(), Error> {
        if path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH {
            PARTITION_COMMIT_TRACE.with(|trace| {
                if let Some(trace) = trace.borrow().as_ref() {
                    trace.borrow_mut().push("observe");
                }
            });
        }
        Ok(())
    }
}

struct ReferencePartitionPass {
    hidden: FakeTensor,
    output: Option<FakeTensor>,
}

struct ReferencePartitionExecutor {
    architecture: OrdinaryTextFixture,
    unit: FakeUnit,
    fail_after_state: Rc<Cell<bool>>,
}

impl
    oi_kit_inference_runtime::parameter_operations::LayeredParameterOwner<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    > for ReferencePartitionExecutor
{
    type Architecture = OrdinaryTextFixture;
    type Policy = RecordingPolicy;
    fn parameter_policy(&self) -> Option<&Self::Policy> {
        None
    }

    fn parameter_parts(&mut self) -> Option<(&mut Self::Architecture, &mut Self::Policy)> {
        None
    }
}

impl
    PartitionedGroupExecutor<
        OrdinaryTextFixture,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        (),
        (),
        FakeTensorMetadata,
    > for ReferencePartitionExecutor
{
    type Pass<'a> = ReferencePartitionPass;

    fn apply_prediction_target_operation<O, X>(
        &mut self,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        operation: O,
        transport: &mut X,
        context: &(),
    ) -> Result<Option<O::Output>, Error>
    where
        O: oi_kit_inference_runtime::PredictionTargetOperation<
            OrdinaryTextFixture,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >,
        X: oi_kit_inference_runtime::PredictionTargetTransport<FakeBackend>,
    {
        operation
            .apply_with_transport(&mut self.architecture, state, None, transport, context)
            .map(Some)
    }

    fn begin<'a>(
        &mut self,
        input: <OrdinaryTextFixture as LayeredArchitecture<
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >>::Input<'a>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: oi_kit_inference_runtime::ExpertPass,
        _: &(),
    ) -> Result<Self::Pass<'a>, Error> {
        Ok(ReferencePartitionPass {
            hidden: input.clone(),
            output: None,
        })
    }

    fn request_group_active(&self, _: &Self::Pass<'_>, _: usize) -> Result<bool, Error> {
        Ok(false)
    }

    fn execute_group<
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> + ?Sized,
    >(
        &mut self,
        pass: &mut Self::Pass<'_>,
        driver: &LayeredPartitionDriver,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &PartitionCommunication<FakeBackend, (), (), FakeTensorMetadata>,
        _: &(),
        context: &(),
        _: &mut O,
    ) -> Result<(), Error> {
        let input = driver
            .input(LayeredPartitionInput::<FakeTensor, NoAuxiliaryBoundary>::Tokens(&pass.hidden))
            .map_err(|error| Error::backend(error.to_string()))?;
        let mut forward = driver
            .begin::<FakeBackend, _, _>(&mut self.architecture, input, None, state, None, context)
            .map_err(|error| Error::backend(error.to_string()))?;
        forward.hidden = self.architecture.forward_unit(
            driver.group_index(),
            driver.range().start,
            &mut self.unit,
            &forward.hidden,
            state,
            &mut forward.context,
            context,
        )?;
        if self.fail_after_state.get() {
            return Err(Error::backend("injected partition failure"));
        }
        pass.output = Some(
            match driver.finish::<FakeBackend, _, _>(
                &mut self.architecture,
                &forward.hidden,
                state,
                &mut forward.context,
                None,
                context,
            )? {
                LayeredPartitionOutput::Final { output, .. } => output,
                LayeredPartitionOutput::Boundary { hidden, .. } => hidden,
            },
        );
        Ok(())
    }

    fn boundary_values(
        &mut self,
        _: &mut Self::Pass<'_>,
        _: &oi_kit_inference_runtime::PartitionBoundaryRoute,
        _: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
        _: bool,
        _: &(),
    ) -> Result<Vec<oi_kit_inference_runtime::ArchitectureBoundaryValue<FakeTensor>>, Error> {
        Err(Error::backend("reference path has no pipeline boundary"))
    }

    fn boundary_schema(
        &self,
        _: &Self::Pass<'_>,
        _: &oi_kit_inference_runtime::PartitionBoundaryRoute,
    ) -> Result<oi_kit_inference_runtime::ResolvedBoundaryWireSchema, Error> {
        Err(Error::backend("reference path has no pipeline boundary"))
    }

    fn accept_boundary(
        &mut self,
        _: &mut Self::Pass<'_>,
        _: oi_kit_inference_runtime::ReceivedPartitionBoundary<FakeTensor>,
    ) -> Result<(), Error> {
        Err(Error::backend("reference path has no pipeline boundary"))
    }

    fn finish(
        &mut self,
        pass: Self::Pass<'_>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
    ) -> Result<(FakeTensor, ()), Error> {
        Ok((pass.output.unwrap_or(pass.hidden), ()))
    }

    fn prediction_target_capture(&mut self, _: &(), _: &()) -> Result<Option<FakeTensor>, Error> {
        Ok(Some(FakeTensor(vec![7])))
    }
}

struct PipelineDestinationExecutor {
    architecture: OrdinaryTextFixture,
    unit: FakeUnit,
    trace: Rc<RefCell<Vec<&'static str>>>,
    boundary: oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
    send_boundary: bool,
    fail_boundary_values: bool,
    swap_auxiliary_roles: bool,
}

impl
    oi_kit_inference_runtime::parameter_operations::LayeredParameterOwner<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    > for PipelineDestinationExecutor
{
    type Architecture = OrdinaryTextFixture;
    type Policy = RecordingPolicy;
    fn parameter_policy(&self) -> Option<&Self::Policy> {
        None
    }

    fn parameter_parts(&mut self) -> Option<(&mut Self::Architecture, &mut Self::Policy)> {
        None
    }
}

impl
    PartitionedGroupExecutor<
        OrdinaryTextFixture,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        (),
        (),
        PipelineTensorMetadata,
    > for PipelineDestinationExecutor
{
    type Pass<'a> = ReferencePartitionPass;

    fn begin<'a>(
        &mut self,
        input: <OrdinaryTextFixture as LayeredArchitecture<
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >>::Input<'a>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: oi_kit_inference_runtime::ExpertPass,
        _: &(),
    ) -> Result<Self::Pass<'a>, Error> {
        Ok(ReferencePartitionPass {
            hidden: input.clone(),
            output: None,
        })
    }

    fn request_group_active(&self, _: &Self::Pass<'_>, _: usize) -> Result<bool, Error> {
        Ok(false)
    }

    fn execute_group<
        O: oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> + ?Sized,
    >(
        &mut self,
        pass: &mut Self::Pass<'_>,
        driver: &LayeredPartitionDriver,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &PartitionCommunication<FakeBackend, (), (), PipelineTensorMetadata>,
        _: &(),
        context: &(),
        _: &mut O,
    ) -> Result<(), Error> {
        self.trace.borrow_mut().push("execute");
        if pass.hidden != FakeTensor(vec![77]) {
            return Err(Error::backend(
                "pipeline group executed before receiving its boundary",
            ));
        }
        let input = driver
            .input(LayeredPartitionInput::Hidden {
                hidden: pass.hidden.clone(),
                auxiliary: NoAuxiliaryBoundary,
            })
            .map_err(|error| Error::backend(error.to_string()))?;
        let mut forward = driver
            .begin::<FakeBackend, _, _>(&mut self.architecture, input, None, state, None, context)
            .map_err(|error| Error::backend(error.to_string()))?;
        forward.hidden = self.architecture.forward_unit(
            driver.group_index(),
            driver.range().start,
            &mut self.unit,
            &forward.hidden,
            state,
            &mut forward.context,
            context,
        )?;
        pass.output = Some(
            match driver.finish::<FakeBackend, _, _>(
                &mut self.architecture,
                &forward.hidden,
                state,
                &mut forward.context,
                None,
                context,
            )? {
                LayeredPartitionOutput::Final { output, .. } => output,
                LayeredPartitionOutput::Boundary { hidden, .. } => hidden,
            },
        );
        Ok(())
    }

    fn boundary_values(
        &mut self,
        pass: &mut Self::Pass<'_>,
        _: &PartitionBoundaryRoute,
        _: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
        source: bool,
        _: &(),
    ) -> Result<Vec<oi_kit_inference_runtime::ArchitectureBoundaryValue<FakeTensor>>, Error> {
        if source {
            if !self.send_boundary {
                return Err(Error::backend("destination fixture was asked to send"));
            }
            self.trace.borrow_mut().push("send");
            return Ok(vec![
                oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                    "hidden",
                    pass.output
                        .clone()
                        .ok_or_else(|| Error::backend("middle-stage fixture has no output"))?,
                )
                .map_err(|error| Error::backend(error.to_string()))?,
            ]);
        }
        self.trace.borrow_mut().push("receive");
        if self.fail_boundary_values {
            return Err(Error::backend("injected destination placeholder failure"));
        }
        if self.swap_auxiliary_roles {
            return Ok(vec![
                oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                    "hidden",
                    FakeTensor(vec![77]),
                )
                .unwrap(),
                oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                    "second",
                    FakeTensor(vec![77]),
                )
                .unwrap(),
                oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                    "first",
                    FakeTensor(vec![77]),
                )
                .unwrap(),
            ]);
        }
        Ok(vec![
            oi_kit_inference_runtime::ArchitectureBoundaryValue::new(
                "hidden",
                FakeTensor(vec![77]),
            )
            .map_err(|error| Error::backend(error.to_string()))?,
        ])
    }

    fn boundary_schema(
        &self,
        _: &Self::Pass<'_>,
        _: &PartitionBoundaryRoute,
    ) -> Result<oi_kit_inference_runtime::ResolvedBoundaryWireSchema, Error> {
        Ok(self.boundary.clone())
    }

    fn accept_boundary(
        &mut self,
        pass: &mut Self::Pass<'_>,
        boundary: oi_kit_inference_runtime::ReceivedPartitionBoundary<FakeTensor>,
    ) -> Result<(), Error> {
        let (_, _, mut values) = boundary.into_parts();
        self.trace.borrow_mut().push("accept");
        pass.hidden = values
            .pop()
            .ok_or_else(|| Error::backend("pipeline boundary was empty"))?;
        Ok(())
    }

    fn finish(
        &mut self,
        pass: Self::Pass<'_>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
    ) -> Result<(FakeTensor, ()), Error> {
        Ok((pass.output.unwrap_or(pass.hidden), ()))
    }
}

struct IndependentAdmissionAdapter;

impl IndependentAdmissionAdapter {
    fn admit(
        &self,
        residency: LayerWeightResidency,
    ) -> oi_kit_inference_core::PreparationAdmission {
        let residency = match residency {
            LayerWeightResidency::FullyResident => {
                oi_kit_inference_core::ResidencyRequest::FullyResident
            }
            LayerWeightResidency::LayerwiseHost(_) => {
                oi_kit_inference_core::ResidencyRequest::LayerwiseHost
            }
            LayerWeightResidency::DenseDiskStream(_) => {
                oi_kit_inference_core::ResidencyRequest::DenseDiskStream
            }
            _ => panic!("independent adapter received an unknown residency mechanism"),
        };
        let policy = oi_kit_inference_core::PreparationPolicy::new(None, residency)
            .with_required_session_capabilities(oi_kit_inference_core::SessionCapabilities::new(
                true, true, true,
            ));
        let request = oi_kit_inference_core::PreparationAdmissionRequest::new(
            oi_kit_inference_core::LoadingProtocol::Model,
            oi_kit_inference_core::ArtifactFormat::SafeTensors,
            policy,
            oi_kit_inference_core::ArchitecturePreparationCapabilities::new(
                false,
                false,
                false,
                false,
                false,
                oi_kit_inference_core::InputModalities::TEXT,
            ),
        )
        .with_exact_completion(true);
        let mechanisms = oi_kit_inference_core::PreparationMechanismCapabilities::new(true, false)
            .with_residency(residency, true)
            .with_input_modalities(oi_kit_inference_core::InputModalities::TEXT)
            .with_exact_completion(true)
            .with_session(oi_kit_inference_core::SessionCapabilities::new(
                true, true, true,
            ));
        oi_kit_inference_core::admit_preparation(request, mechanisms).unwrap()
    }
}

fn prepared_resource_query() -> oi_kit_inference_runtime::execution_resources::PreparedResourceQuery
{
    use oi_kit_inference_core::{resources::ResourceIdentity, Observed};
    oi_kit_inference_runtime::execution_resources::PreparedResourceQuery {
        scope: ResourceIdentity {
            scope: "neutral-session-fixture".into(),
            key: "target".into(),
        },
        batch_size: 1,
        prefix_positions: 5,
        additional_positions: 3,
        device_pool: Observed::Unavailable {
            reason: "neutral fixture has no native physical pool".into(),
        },
    }
}

#[test]
fn production_replicated_text_constructor_materializes_shared_storage_once() {
    for residency in [
        LayerWeightResidency::FullyResident,
        LayerWeightResidency::LayerwiseHost(Default::default()),
    ] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 3,
        };
        let selected = selected_reference_text(&architecture, residency);
        let contract = prepare_replicated_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(&architecture, None, selected, "ordinary-text-fixture", &())
        .unwrap();
        let tasks = Rc::new(RefCell::new(Vec::new()));
        let mechanisms = ReferenceTextMechanisms {
            tasks: Rc::clone(&tasks),
            completions: Rc::new(RefCell::new(Vec::new())),
            counters: counters.clone(),
            fail_completion: Rc::new(Cell::new(false)),
            fail_checkpoint: false,
            fail_construction_report: false,
            prepared_partition: None,
            prompt_cache: false,
        };
        let _session = construct_replicated_text_session::<_, FakeBackend, _>(
            architecture,
            None,
            contract,
            mechanisms,
            Default::default(),
            &(),
        )
        .unwrap();
        assert_eq!(counters.snapshot().unit_constructions, 1);
        assert_eq!(counters.snapshot().materializations, 1);
    }
}

#[test]
fn production_replicated_text_constructor_executes_reference_mechanisms() {
    for residency in [
        LayerWeightResidency::FullyResident,
        LayerWeightResidency::LayerwiseHost(Default::default()),
    ] {
        let adapter = IndependentAdmissionAdapter;
        let admission = adapter.admit(residency);
        assert_eq!(
            admission.session_capabilities(),
            oi_kit_inference_core::SessionCapabilities::new(true, true, true)
        );
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let selected = selected_reference_text(&architecture, residency);
        let expected_identity = selected.requirements().architecture_identity().to_owned();
        let contract = prepare_replicated_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(&architecture, None, selected, &expected_identity, &())
        .unwrap();
        let tasks = Rc::new(RefCell::new(Vec::new()));
        let completions = Rc::new(RefCell::new(Vec::new()));
        let fail_completion = Rc::new(Cell::new(false));
        let mechanisms = ReferenceTextMechanisms {
            tasks: Rc::clone(&tasks),
            completions: Rc::clone(&completions),
            counters: counters.clone(),
            fail_completion: Rc::clone(&fail_completion),
            fail_checkpoint: false,
            fail_construction_report: false,
            prepared_partition: None,
            prompt_cache: false,
        };
        let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
            architecture,
            None,
            contract,
            mechanisms,
            Default::default(),
            &(),
        )
        .unwrap();

        let before_description = counters.snapshot();
        let described = session
            .describe_prepared_resources(&prepared_resource_query())
            .unwrap();
        assert!(described.allocations.iter().any(|allocation| {
            allocation.uses.iter().any(|usage| {
                usage.role == oi_kit_inference_core::resources::ResourceRole::MutableState
            })
        }));
        assert_eq!(
            described,
            session
                .describe_prepared_resources(&prepared_resource_query())
                .unwrap()
        );
        assert_eq!(counters.snapshot(), before_description);

        let expected_policy_counts = if residency.is_fully_resident() {
            (1, 0)
        } else {
            (0, 1)
        };
        assert_eq!(
            counters.snapshot(),
            ReplicatedSessionCounts {
                materializations: 1,
                materialization_reports: 1,
                resident_policies: expected_policy_counts.0,
                bounded_policies: expected_policy_counts.1,
                unit_constructions: 1,
                state_allocations: 1,
                ..ReplicatedSessionCounts::default()
            }
        );

        assert_eq!(tasks.borrow().len(), 1);
        assert_eq!(
            session
                .materialization_report()
                .expect("neutral driver retains the mechanism report")
                .source_tiles,
            1
        );
        let task = &tasks.borrow()[0];
        assert_eq!(task.name(), "decoder.weight");
        assert_eq!(task.sources(), ["decoder.weight"]);
        assert_eq!(task.physical_sources()[0].output(), "decoder.weight");
        assert_eq!(task.logical_shape(), [1, 1]);
        assert_eq!(task.physical_shape(), [1, 1]);
        assert_eq!(task.lowering(), WeightLoweringKind::Direct);

        let prompt = FakeTensor(vec![1, 2]);
        let input = <OrdinaryTextFixture as ReplicatedTextArchitecture<
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >>::text_input(&prompt, None);
        assert_eq!(
            session.prefill_input(input, &()).unwrap(),
            FakeTensor(vec![5])
        );
        assert_eq!(
            session.decode(&FakeTensor(vec![3]), &()).unwrap(),
            FakeTensor(vec![5])
        );
        assert_eq!(session.report().unwrap().state_report(), &[2]);
        assert_eq!(counters.snapshot().forward_calls, 2);
        assert_eq!(counters.snapshot().completion_attempts, 2);
        assert_eq!(counters.snapshot().publications, 2);

        let before_prediction = session.report().unwrap().state_report().to_vec();
        let prediction_error = session
            .prefill_prediction_target(&FakeTensor(vec![9, 10]), None, &())
            .expect_err("an architecture without a target capture must fail closed");
        assert!(prediction_error
            .to_string()
            .contains("did not retain its declared hidden capture"));
        assert_eq!(session.report().unwrap().state_report(), &before_prediction);
        assert_eq!(counters.snapshot().publications, 2);
        assert_eq!(counters.snapshot().completion_attempts, 2);

        let checkpoint = session.checkpoint(&()).unwrap();
        session.decode(&FakeTensor(vec![4]), &()).unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[3]);
        assert_eq!(counters.snapshot().publications, 3);
        session.rollback(checkpoint, &()).unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[2]);

        fail_completion.set(true);
        assert!(session.decode(&FakeTensor(vec![8]), &()).is_err());
        assert_eq!(session.report().unwrap().state_report(), &[2]);
        assert_eq!(counters.snapshot().forward_calls, 5);
        assert_eq!(counters.snapshot().completion_attempts, 4);
        assert_eq!(counters.snapshot().publications, 3);
        fail_completion.set(false);

        let observed = session
            .forward_with_observer(&FakeTensor(vec![7]), None, &(), &mut FinalOutputReplacement)
            .unwrap();
        assert_eq!(observed, FakeTensor(vec![99]));
        assert_eq!(completions.borrow().last(), Some(&FakeTensor(vec![99])));
        assert_eq!(counters.snapshot().forward_calls, 6);
        assert_eq!(counters.snapshot().completion_attempts, 5);
        assert_eq!(counters.snapshot().publications, 4);

        session.reset(&()).unwrap();
        let report = session.report().unwrap();
        assert_eq!(report.execution(), residency.execution_residency());
        assert_eq!(report.state_report(), &[0]);
        assert_eq!(counters.snapshot().state_allocations, 2);
        assert_eq!(completions.borrow().len(), counters.snapshot().publications);
        // Iterative invocations retain the complete ordered output instead of
        // selecting the causal final position. Completion publishes this same value.
        let complete = session
            .sequence_output_with_observer(
                &FakeTensor(vec![11, 17]),
                oi_kit_inference_runtime::ExpertPass::Decode,
                &(),
                &mut oi_kit_inference_runtime::NoopObserver,
            )
            .unwrap();
        assert_eq!(complete, FakeTensor(vec![11, 17, 5]));
        assert_eq!(completions.borrow().last(), Some(&complete));
    }
}

#[test]
fn construction_report_failure_precedes_state_and_policy_native_work() {
    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
    let expected_identity = selected.requirements().architecture_identity().to_owned();
    let contract = prepare_replicated_text_contract::<
        _,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    >(&architecture, None, selected, &expected_identity, &())
    .unwrap();
    let error = match construct_replicated_text_session::<_, FakeBackend, _>(
        architecture,
        None,
        contract,
        ReferenceTextMechanisms {
            tasks: Rc::new(RefCell::new(Vec::new())),
            completions: Rc::new(RefCell::new(Vec::new())),
            counters: counters.clone(),
            fail_completion: Rc::new(Cell::new(false)),
            fail_checkpoint: false,
            fail_construction_report: true,
            prepared_partition: None,
            prompt_cache: false,
        },
        Default::default(),
        &(),
    ) {
        Ok(_) => panic!("the mechanism report failure must abort construction"),
        Err(error) => error,
    };
    assert!(error
        .to_string()
        .contains("injected construction report failure"));
    assert_eq!(
        counters.snapshot(),
        ReplicatedSessionCounts {
            materializations: 1,
            materialization_reports: 1,
            unit_constructions: 1,
            ..Default::default()
        }
    );
}

#[test]
fn prediction_target_capture_uses_one_authoritative_transaction_and_publication() {
    let counters = ReplicatedSessionCounters::default();
    let architecture = PredictionCaptureFixture(OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    });
    let selected = selected_reference_text_with_cache(&architecture.0);
    let expected_identity = selected.requirements().architecture_identity().to_owned();
    let contract = prepare_replicated_text_contract::<
        _,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    >(&architecture, None, selected, &expected_identity, &())
    .unwrap();
    let prompt_model_identity = contract.prompt_cache_identity().clone();
    let completions = Rc::new(RefCell::new(Vec::new()));
    let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
        architecture,
        None,
        contract,
        ReferenceTextMechanisms {
            tasks: Rc::new(RefCell::new(Vec::new())),
            completions: Rc::clone(&completions),
            counters: counters.clone(),
            fail_completion: Rc::new(Cell::new(false)),
            fail_checkpoint: false,
            fail_construction_report: false,
            prepared_partition: None,
            prompt_cache: true,
        },
        Default::default(),
        &(),
    )
    .unwrap();

    let (logits, capture) = session
        .prefill_prediction_target(&FakeTensor(vec![1, 2]), None, &())
        .unwrap();
    assert_eq!(logits, FakeTensor(vec![1, 2, 5]));
    assert_eq!(capture, FakeTensor(vec![1, 2, 5]));
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    assert_eq!(counters.snapshot().forward_calls, 1);
    assert_eq!(counters.snapshot().completion_attempts, 1);
    assert_eq!(counters.snapshot().publications, 1);
    assert_eq!(
        completions.borrow().as_slice(),
        &[FakeTensor(vec![1, 2, 5])]
    );

    let mut lane = session.prepare_prediction_target_state(&()).unwrap();
    session
        .exchange_prediction_target_state(&mut lane, &())
        .unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    session
        .exchange_prediction_target_state(&mut lane, &())
        .unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    assert_eq!(lane.as_ref()[0].0, 1);

    let descriptor = oi_kit_inference_core::cache::PromptCacheDescriptor::from_model_identity(
        prompt_model_identity,
        "prediction-target-fixture",
        "tokens:[1,2]",
        1,
    )
    .unwrap();
    let cache = oi_kit_inference_runtime::MemoryPromptCacheStore::new(1 << 20);
    session
        .save_prompt_cache(
            &cache,
            descriptor.clone(),
            &[1, 2],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &(),
        )
        .unwrap();

    assert_eq!(
        session
            .apply_prediction_target_operation(PredictionStateOperation { fail: false }, &())
            .unwrap(),
        11
    );
    assert_eq!(session.report().unwrap().state_report(), &[11]);
    session
        .load_prompt_cache(&cache, &descriptor, &[1, 2], &())
        .unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    let restored_lane = session.prepare_prediction_target_state(&()).unwrap();
    assert_eq!(restored_lane.as_ref()[0].0, 1);
    let before_failure = session.report().unwrap().state_report().to_vec();
    assert!(session
        .apply_prediction_target_operation(PredictionStateOperation { fail: true }, &())
        .is_err());
    assert_eq!(session.report().unwrap().state_report(), &before_failure);
}

#[test]
fn observed_prediction_target_reuses_capture_transaction_and_recovers_delivery_failure() {
    struct Probe {
        fail: bool,
        values: Vec<FakeTensor>,
        events: Vec<&'static str>,
        pass: oi_kit_inference_runtime::ExpertPass,
        counters: ReplicatedSessionCounters,
    }
    impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> for Probe {
        fn transactional(&self) -> bool {
            true
        }
        fn prepare_transaction(
            &mut self,
            _: DistributedCommitEpoch,
            pass: oi_kit_inference_runtime::ExpertPass,
        ) -> Result<(), Error> {
            assert_eq!(pass, self.pass);
            self.events.push("prepare");
            Ok(())
        }
        fn coordinate_transaction(&mut self, _: DistributedCommitEpoch) -> Result<(), Error> {
            self.events.push("coordinate");
            Ok(())
        }
        fn observe(&mut self, path: &str, value: &FakeTensor) -> Result<(), Error> {
            if path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH {
                self.values.push(value.clone());
                self.events.push("observe");
            }
            Ok(())
        }
        fn intervene(
            &mut self,
            path: &str,
            value: &FakeTensor,
        ) -> Result<Option<FakeTensor>, Error> {
            Ok(
                (path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH)
                    .then(|| FakeTensor(value.0.iter().map(|v| v + 500).collect())),
            )
        }
        fn complete_transaction(&mut self, _: DistributedCommitEpoch) -> Result<(), Error> {
            assert!(self.counters.snapshot().completion_attempts > 0);
            self.events.push("deliver");
            if self.fail {
                return Err(Error::backend(
                    "injected prediction target delivery failure",
                ));
            }
            Ok(())
        }
        fn finish_transaction(&mut self, _: DistributedCommitEpoch, success: bool) {
            self.events.push(if success { "commit" } else { "abort" });
        }
    }
    for prefill in [true, false] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = PredictionCaptureFixture(OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        });
        let selected =
            selected_reference_text(&architecture.0, LayerWeightResidency::FullyResident);
        let expected_identity = selected.requirements().architecture_identity().to_owned();
        let contract = prepare_replicated_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(&architecture, None, selected, &expected_identity, &())
        .unwrap();
        let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
            architecture,
            None,
            contract,
            ReferenceTextMechanisms {
                tasks: Rc::new(RefCell::new(Vec::new())),
                completions: Rc::new(RefCell::new(Vec::new())),
                counters: counters.clone(),
                fail_completion: Rc::new(Cell::new(false)),
                fail_checkpoint: false,
                fail_construction_report: false,
                prepared_partition: None,
                prompt_cache: false,
            },
            Default::default(),
            &(),
        )
        .unwrap();
        let mut observer = Probe {
            fail: true,
            values: Vec::new(),
            events: Vec::new(),
            pass: if prefill {
                oi_kit_inference_runtime::ExpertPass::Prefill
            } else {
                oi_kit_inference_runtime::ExpertPass::Decode
            },
            counters: counters.clone(),
        };
        let tokens = FakeTensor(vec![1, 2]);
        let mut invoke = |observer: &mut Probe| {
            if prefill {
                session
                    .prefill_input_prediction_target_observed(&tokens, &(), observer)
                    .map(|(logits, capture, _)| (logits, capture))
            } else {
                session.decode_input_prediction_target_observed(&tokens, &(), observer)
            }
        };
        assert!(invoke(&mut observer)
            .unwrap_err()
            .to_string()
            .contains("injected prediction target delivery failure"));
        assert_eq!(
            observer.events,
            ["prepare", "coordinate", "observe", "deliver", "abort"]
        );
        observer.fail = false;
        let (logits, capture) = invoke(&mut observer).unwrap();
        assert_eq!(logits, FakeTensor(vec![501, 502, 505]));
        assert_eq!(
            capture,
            FakeTensor(vec![1, 2, 5]),
            "target capture belongs to the same forward before output intervention"
        );
        assert_eq!(observer.values, [capture.clone(), capture]);
        assert_eq!(
            &observer.events[5..],
            ["prepare", "coordinate", "observe", "deliver", "commit"]
        );
        assert_eq!(
            session.report().unwrap().state_report(),
            &[1],
            "failed forward was rolled back before retry"
        );
        assert_eq!(counters.snapshot().forward_calls, 2);
    }
}

#[test]
fn production_partitioned_constructor_reuses_session_rollback_and_stateless_rank() {
    type Strategy = PartitionedTextExecution<
        ReferencePartitionExecutor,
        (),
        (),
        FakeTensorMetadata,
        NoBoundaryTransport,
        NoOutputPublisher,
        OpaqueCommitAgreement,
    >;

    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let fail_after_state = Rc::new(Cell::new(false));
    let commit_group = CollectiveGroupId::new(1);
    let commit_requirements =
        CommunicationGroupRequirements::new([CommunicationOperationRequirement::barrier(true)])
            .unwrap();
    let materialized_tasks = Rc::new(RefCell::new(Vec::new()));
    let prepared_partition = Rc::new(RefCell::new(None));
    let fail_completion = Rc::new(Cell::new(false));
    let mut mechanisms = ReferenceTextMechanisms {
        tasks: Rc::clone(&materialized_tasks),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters: counters.clone(),
        fail_completion: Rc::clone(&fail_completion),
        fail_checkpoint: false,
        fail_construction_report: false,
        prepared_partition: Some(Rc::clone(&prepared_partition)),
        prompt_cache: false,
    };
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        architecture,
        selected,
        partition,
        CommunicationManifest::new(
            1,
            0,
            vec![CommunicationGroupDescriptor::new(
                commit_group,
                0,
                vec![0],
                Some(0),
                commit_requirements,
            )
            .unwrap()],
            Vec::new(),
        )
        .unwrap()
        .with_completion_policy(test_completion_policy()),
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, selected, context| {
            let prepared = oi_kit_inference_runtime::prepare_default_partitioned_runtime(
                input,
                None,
                LocalModelLayout::default(),
                None,
                selected,
                &oi_kit_inference_core::cache::PromptCacheTopology::default(),
                oi_kit_inference_runtime::PartitionedUnitScope::Owned,
                &[],
                Default::default(),
                &mut mechanisms,
                context,
            )
            .unwrap();
            let (architecture, partition, manifest, mut execution_policy, bounded, state) =
                prepared.into_parts();
            assert!(!bounded);
            let unit = execution_policy.units[0]
                .take()
                .expect("neutral driver constructed the selected local unit");
            let driver = LayeredPartitionDriver::new(&partition, 0, 0..1).unwrap();
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![Some(driver)],
                Vec::new(),
                None,
                Some(commit_group),
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                vec![RealizedCommunicationGroup::new(commit_group, ())],
                Vec::new(),
                FakeTensorMetadata,
            )
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                ReferencePartitionExecutor {
                    architecture,
                    unit,
                    fail_after_state: Rc::clone(&fail_after_state),
                },
                communication,
                (),
                NoBoundaryTransport,
                NoOutputPublisher,
                OpaqueCommitAgreement,
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((runtime, state))
        },
    )
    .unwrap();
    let retained_parameters = Arc::clone(binding.parameter_description());
    assert_eq!(retained_parameters.as_ref(), &parameters);
    let mut session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        Strategy,
    >(binding, mechanisms, Strategy::new())
    .unwrap();

    assert!(Arc::ptr_eq(
        session.partition_parameter_description().unwrap(),
        &retained_parameters,
    ));

    assert_eq!(materialized_tasks.borrow().len(), 1);
    assert_eq!(materialized_tasks.borrow()[0].name(), "decoder.weight");
    assert_eq!(
        *prepared_partition.borrow(),
        Some((Vec::new(), vec![vec![0]]))
    );
    assert_eq!(session.materialization_report().unwrap().source_tiles, 1);

    assert_eq!(
        session.decode(&FakeTensor(vec![3]), &()).unwrap(),
        FakeTensor(vec![5])
    );
    assert_eq!(session.report().unwrap().state_report(), &[1]);

    let commit_trace = Rc::new(RefCell::new(Vec::new()));
    PARTITION_COMMIT_TRACE.with(|trace| *trace.borrow_mut() = Some(Rc::clone(&commit_trace)));
    session
        .forward_with_observer(&FakeTensor(vec![4]), None, &(), &mut CommitOrderingObserver)
        .unwrap();
    PARTITION_COMMIT_TRACE.with(|trace| *trace.borrow_mut() = None);
    assert_eq!(*commit_trace.borrow(), ["observe", "complete", "commit"]);

    fail_completion.set(true);
    commit_trace.borrow_mut().clear();
    PARTITION_COMMIT_TRACE.with(|trace| *trace.borrow_mut() = Some(Rc::clone(&commit_trace)));
    assert!(session
        .forward_with_observer(&FakeTensor(vec![5]), None, &(), &mut CommitOrderingObserver,)
        .is_err());
    PARTITION_COMMIT_TRACE.with(|trace| *trace.borrow_mut() = None);
    fail_completion.set(false);
    assert_eq!(*commit_trace.borrow(), ["observe", "complete"]);

    fail_after_state.set(true);
    assert!(session.decode(&FakeTensor(vec![9]), &()).is_err());
    assert_eq!(session.report().unwrap().state_report(), &[2]);

    // Final-commit support alone cannot coordinate a failed prepared input.
    let before = counters.snapshot().forward_calls;
    for prefill in [true, false] {
        let tokens = FakeTensor(vec![7]);
        let result = if prefill {
            session.prefill_input_result_with_observer(
                Ok(&tokens),
                None,
                &(),
                &mut oi_kit_inference_runtime::NoopObserver,
            )
        } else {
            session.decode_input_result_with_observer(
                Ok(&tokens),
                &(),
                &mut oi_kit_inference_runtime::NoopObserver,
            )
        };
        let error = result.unwrap_err();
        assert!(matches!(
            error,
            oi_kit_inference_runtime::ReplicatedTextSessionError::BeforeStateMutation(_)
        ));
        assert!(error
            .to_string()
            .contains("bounded all-rank preparation agreement"));
        assert_eq!(counters.snapshot().forward_calls, before);
        assert_eq!(session.report().unwrap().state_report(), &[2]);
    }

    let stateless_architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let stateless_selected =
        selected_reference_text(&stateless_architecture, LayerWeightResidency::FullyResident);
    let stateless_parameters = stateless_architecture.parameter_description(&()).unwrap();
    let stateless_partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        String,
    >(
        &stateless_architecture,
        std::iter::empty(),
        PartitionOwnership::new(false, false, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &stateless_parameters,
    )
    .unwrap();
    let invalid_architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let invalid_parameters = invalid_architecture.parameter_description(&()).unwrap();
    let invalid_partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        String,
    >(
        &invalid_architecture,
        std::iter::empty(),
        PartitionOwnership::new(false, false, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &invalid_parameters,
    )
    .unwrap();
    let invalid = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        invalid_architecture,
        stateless_selected.clone(),
        invalid_partition,
        CommunicationManifest::new(2, 1, Vec::new(), Vec::new())
            .unwrap()
            .with_completion_policy(test_completion_policy()),
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |_input, selected, _context| {
            let state = DeviceState::create(selected.state().layout().clone(), |_, _| {
                Ok::<_, Infallible>(FakeLayerState(42))
            })
            .unwrap();
            Ok(((), state))
        },
    );
    assert!(matches!(
        invalid,
        Err(error) if error.to_string().contains("contains mutable state geometry")
    ));
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        stateless_architecture,
        stateless_selected,
        stateless_partition,
        CommunicationManifest::new(2, 1, Vec::new(), Vec::new())
            .unwrap()
            .with_completion_policy(test_completion_policy()),
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, _selected, _context| {
            let (architecture, _partition, manifest, tasks) = input.into_parts();
            assert!(tasks.is_empty());
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![None],
                Vec::new(),
                None,
                None,
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                Vec::new(),
                Vec::new(),
                FakeTensorMetadata,
            )
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                ReferencePartitionExecutor {
                    architecture,
                    unit: FakeUnit { marker: 5 },
                    fail_after_state: Rc::new(Cell::new(false)),
                },
                communication,
                (),
                NoBoundaryTransport,
                NoOutputPublisher,
                OpaqueCommitAgreement,
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((
                runtime,
                DeviceState::<FakeBackend, FakeLayerState>::stateless(),
            ))
        },
    )
    .unwrap();
    let mechanisms = ReferenceTextMechanisms {
        tasks: Rc::new(RefCell::new(Vec::new())),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters,
        fail_completion: Rc::new(Cell::new(false)),
        fail_checkpoint: false,
        fail_construction_report: false,
        prepared_partition: None,
        prompt_cache: false,
    };
    let mut stateless_session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        Strategy,
    >(binding, mechanisms, Strategy::new())
    .unwrap();
    // Retained rank-local state ownership, not the global selected layout,
    // determines whether state appears in a prepared resource description.
    let described = stateless_session
        .describe_prepared_resources(&prepared_resource_query())
        .unwrap();
    assert!(described.allocations.is_empty());
    assert!(stateless_session
        .report()
        .unwrap()
        .state_report()
        .is_empty());
    stateless_session.reset(&()).unwrap();
    assert!(stateless_session
        .report()
        .unwrap()
        .state_report()
        .is_empty());
}

#[derive(Clone)]
struct ScriptedPhaseAgreement {
    failed_phase: DistributedExecutionPhase,
    calls: Rc<RefCell<Vec<(DistributedExecutionPhase, bool)>>>,
    commits: Rc<Cell<usize>>,
}

impl<I> PartitionCommitAgreement<FakeBackend, (), (), I> for ScriptedPhaseAgreement
where
    I: CommunicationTensorMetadata<FakeBackend>,
{
    const ENABLED: bool = true;
    const PHASE_FAILURE_AGREEMENT: bool = true;

    fn agree_phase(
        &mut self,
        _: &PartitionCommunication<FakeBackend, (), (), I>,
        _: CollectiveGroupId,
        phase: DistributedExecutionPhase,
        local_success: bool,
        _: &(),
    ) -> Result<bool, oi_kit_inference_runtime::PartitionExecutionError> {
        self.calls.borrow_mut().push((phase, local_success));
        Ok(local_success && phase != self.failed_phase)
    }

    fn commit(
        &mut self,
        _: &PartitionCommunication<FakeBackend, (), (), I>,
        _: CollectiveGroupId,
        epoch: DistributedCommitEpoch,
        _: &(),
    ) -> DistributedCommitOutcome {
        PARTITION_COMMIT_TRACE.with(|trace| {
            if let Some(trace) = trace.borrow().as_ref() {
                trace.borrow_mut().push("commit");
            }
        });
        self.commits.set(self.commits.get() + 1);
        DistributedCommitOutcome::Committed(epoch)
    }
}

struct ConcurrentCheckpointCoordinator {
    descriptors: std::sync::Mutex<[Option<[u64; 8]>; 2]>,
    rendezvous: std::sync::Barrier,
    failed: std::sync::atomic::AtomicBool,
    calls: std::sync::Mutex<Vec<(usize, DistributedExecutionPhase, bool)>>,
}

impl ConcurrentCheckpointCoordinator {
    fn new() -> Self {
        Self {
            descriptors: std::sync::Mutex::new([None; 2]),
            rendezvous: std::sync::Barrier::new(2),
            failed: std::sync::atomic::AtomicBool::new(false),
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }
}

#[derive(Clone)]
struct ConcurrentCheckpointAgreement {
    rank: usize,
    coordinator: Arc<ConcurrentCheckpointCoordinator>,
}

impl ConcurrentCheckpointAgreement {
    fn agree_backend_status(&self, local_success: bool, descriptor: Option<[u64; 8]>) -> bool {
        self.coordinator.descriptors.lock().unwrap()[self.rank] = descriptor;
        if !local_success {
            self.coordinator.failed.store(true, Ordering::SeqCst);
        }
        self.coordinator.rendezvous.wait();
        let agreed = {
            let descriptors = self.coordinator.descriptors.lock().unwrap();
            descriptors[0] == descriptors[1] && !self.coordinator.failed.load(Ordering::SeqCst)
        };
        self.coordinator.rendezvous.wait();
        if self.rank == 0 {
            self.coordinator.failed.store(false, Ordering::SeqCst);
        }
        self.coordinator.rendezvous.wait();
        agreed
    }
}

enum TestPhaseAgreement {
    Scripted(ScriptedPhaseAgreement),
    Concurrent(ConcurrentCheckpointAgreement),
    Final {
        result: FinalDecisionResult,
        commits: Rc<Cell<usize>>,
    },
}

#[derive(Clone, Copy)]
enum FinalDecisionResult {
    Committed,
    Aborted,
    Indeterminate(DistributedCommitPhase),
}

impl<I> PartitionCommitAgreement<FakeBackend, (), (), I> for TestPhaseAgreement
where
    I: CommunicationTensorMetadata<FakeBackend>,
{
    const ENABLED: bool = true;
    const PHASE_FAILURE_AGREEMENT: bool = true;

    const DESCRIPTOR_AGREEMENT: bool = true;

    fn agree_descriptor(
        &mut self,
        communication: &PartitionCommunication<FakeBackend, (), (), I>,
        group: CollectiveGroupId,
        phase: DistributedExecutionPhase,
        local_success: bool,
        descriptor: [u64; 8],
        executor: &(),
    ) -> Result<bool, oi_kit_inference_runtime::PartitionExecutionError> {
        if let Self::Concurrent(concurrent) = self {
            concurrent.coordinator.descriptors.lock().unwrap()[concurrent.rank] = Some(descriptor);
            concurrent.coordinator.rendezvous.wait();
            let exact = {
                let descriptors = concurrent.coordinator.descriptors.lock().unwrap();
                descriptors[0] == descriptors[1]
            };
            concurrent.coordinator.rendezvous.wait();
            self.agree_phase(
                communication,
                group,
                phase,
                local_success && exact,
                executor,
            )
        } else {
            self.agree_phase(communication, group, phase, local_success, executor)
        }
    }

    fn agree_phase(
        &mut self,
        communication: &PartitionCommunication<FakeBackend, (), (), I>,
        group: CollectiveGroupId,
        phase: DistributedExecutionPhase,
        local_success: bool,
        executor: &(),
    ) -> Result<bool, oi_kit_inference_runtime::PartitionExecutionError> {
        match self {
            Self::Scripted(scripted) => {
                scripted.agree_phase(communication, group, phase, local_success, executor)
            }
            Self::Concurrent(concurrent) => {
                concurrent.coordinator.calls.lock().unwrap().push((
                    concurrent.rank,
                    phase,
                    local_success,
                ));
                if !local_success {
                    concurrent.coordinator.failed.store(true, Ordering::SeqCst);
                }
                concurrent.coordinator.rendezvous.wait();
                let agreed = !concurrent.coordinator.failed.load(Ordering::SeqCst);
                concurrent.coordinator.rendezvous.wait();
                if concurrent.rank == 0 {
                    concurrent.coordinator.failed.store(false, Ordering::SeqCst);
                }
                concurrent.coordinator.rendezvous.wait();
                Ok(agreed)
            }
            Self::Final { .. } => Ok(local_success),
        }
    }

    fn commit(
        &mut self,
        communication: &PartitionCommunication<FakeBackend, (), (), I>,
        group: CollectiveGroupId,
        epoch: DistributedCommitEpoch,
        executor: &(),
    ) -> DistributedCommitOutcome {
        match self {
            Self::Scripted(scripted) => scripted.commit(communication, group, epoch, executor),
            Self::Concurrent(_) => DistributedCommitOutcome::Committed(epoch),
            Self::Final { result, commits } => {
                commits.set(commits.get() + 1);
                match result {
                    FinalDecisionResult::Committed => DistributedCommitOutcome::Committed(epoch),
                    FinalDecisionResult::Aborted => DistributedCommitOutcome::Aborted(epoch),
                    FinalDecisionResult::Indeterminate(phase) => {
                        DistributedCommitOutcome::Indeterminate {
                            epoch,
                            phase: *phase,
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum LocalPartitionFailure {
    None,
    Checkpoint,
    Execution,
    Observation,
    Intervention,
    Publication,
    Completion,
}

#[derive(Clone, Copy)]
struct ScriptedOutputPublisher {
    fail: bool,
}

impl<I> PartitionOutputPublisher<FakeBackend, (), (), I> for ScriptedOutputPublisher
where
    I: CommunicationTensorMetadata<FakeBackend>,
{
    const ENABLED: bool = true;

    fn publish(
        &mut self,
        _: &PartitionCommunication<FakeBackend, (), (), I>,
        value: FakeTensor,
        _: PartitionOutputPublication,
        _: DistributedExecutionPhase,
        _: &(),
    ) -> Result<FakeTensor, oi_kit_inference_runtime::PartitionExecutionError> {
        PARTITION_COMMIT_TRACE.with(|trace| {
            if let Some(trace) = trace.borrow().as_ref() {
                trace.borrow_mut().push("publish");
            }
        });
        PARTITION_PUBLICATION_VALUES.with(|values| {
            if let Some(values) = values.borrow().as_ref() {
                values.borrow_mut().push(value.clone());
            }
        });
        if self.fail {
            Err(
                oi_kit_inference_runtime::PartitionExecutionError::Communication(
                    "injected output publication failure".into(),
                ),
            )
        } else {
            Ok(value)
        }
    }
}

struct FailingFinalOutputObserver;

impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error>
    for FailingFinalOutputObserver
{
    fn observe(&mut self, path: &str, _: &FakeTensor) -> Result<(), Error> {
        if path == oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH {
            Err(Error::backend("injected final output observation failure"))
        } else {
            Ok(())
        }
    }
}

struct AgreementRun {
    failed: bool,
    state: Vec<i32>,
    completions: usize,
    output: Option<FakeTensor>,
    forwards: usize,
    outcome: Option<DistributedCommitOutcome>,
    retry_forwards: usize,
    cached_outcome: Option<DistributedCommitOutcome>,
}

type ReferencePartitionedStrategy = PartitionedTextExecution<
    ReferencePartitionExecutor,
    (),
    (),
    FakeTensorMetadata,
    NoBoundaryTransport,
    ScriptedOutputPublisher,
    TestPhaseAgreement,
>;

type ReferencePartitionedSession = ReplicatedTextSession<
    OrdinaryTextFixture,
    FakeBackend,
    ReferenceTextMechanisms,
    ReferencePartitionedStrategy,
>;

fn run_partitioned_agreement_rank(
    rank: usize,
    local_failure: LocalPartitionFailure,
    failed_phase: DistributedExecutionPhase,
    calls: Rc<RefCell<Vec<(DistributedExecutionPhase, bool)>>>,
    commits: Rc<Cell<usize>>,
) -> AgreementRun {
    run_partitioned_agreement_rank_with(
        rank,
        local_failure,
        TestPhaseAgreement::Scripted(ScriptedPhaseAgreement {
            failed_phase,
            calls,
            commits,
        }),
    )
}

fn run_partitioned_agreement_rank_with(
    rank: usize,
    local_failure: LocalPartitionFailure,
    agreement: TestPhaseAgreement,
) -> AgreementRun {
    run_partitioned_agreement_rank_with_observer(rank, local_failure, agreement, None)
}

fn run_partitioned_agreement_rank_with_observer(
    rank: usize,
    local_failure: LocalPartitionFailure,
    agreement: TestPhaseAgreement,
    observer: Option<&mut dyn oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error>>,
) -> AgreementRun {
    let (mut session, counters, prompt_model_identity) =
        partitioned_agreement_session(rank, local_failure, agreement, false);
    let result = if let Some(observer) = observer {
        session.decode_with_observer(&FakeTensor(vec![3]), &(), observer)
    } else {
        match local_failure {
            LocalPartitionFailure::Observation => session.forward_with_observer(
                &FakeTensor(vec![3]),
                None,
                &(),
                &mut FailingFinalOutputObserver,
            ),
            LocalPartitionFailure::Intervention => session.forward_with_observer(
                &FakeTensor(vec![3]),
                None,
                &(),
                &mut FinalOutputReplacement,
            ),
            _ => session.decode(&FakeTensor(vec![3]), &()),
        }
    };
    let output = result.as_ref().ok().cloned();
    let report = session.report().unwrap();
    let state = report.state_report().to_vec();
    let outcome = report.distributed_commit();
    let forward_calls = counters.snapshot().forward_calls;
    let retry_calls = if outcome.is_some_and(DistributedCommitOutcome::is_indeterminate) {
        assert!(session.decode(&FakeTensor(vec![4]), &()).is_err());
        let retry_calls = counters.snapshot().forward_calls - forward_calls;
        let allocations = counters.snapshot().state_allocations;
        assert!(session.reset(&()).is_err());
        assert_eq!(counters.snapshot().state_allocations, allocations);
        retry_calls
    } else {
        0
    };
    let cached_outcome = if outcome.is_some_and(DistributedCommitOutcome::is_indeterminate) {
        let descriptor = oi_kit_inference_core::cache::PromptCacheDescriptor::from_model_identity(
            prompt_model_identity,
            "fixture-checkpoint",
            "fixture-prefix",
            1,
        )
        .unwrap();
        let cache = oi_kit_inference_runtime::MemoryPromptCacheStore::new(1 << 20);
        session
            .save_prompt_cache(
                &cache,
                descriptor.clone(),
                &[3],
                &oi_kit_inference_core::cache::PromptCacheOptions::default(),
                &(),
            )
            .unwrap();
        session
            .load_prompt_cache(&cache, &descriptor, &[3], &())
            .unwrap();
        session.report().unwrap().distributed_commit()
    } else {
        None
    };
    AgreementRun {
        failed: result.is_err(),
        state,
        completions: counters.snapshot().completion_attempts,
        output,
        forwards: forward_calls,
        outcome,
        retry_forwards: retry_calls,
        cached_outcome,
    }
}

fn partitioned_agreement_session(
    rank: usize,
    local_failure: LocalPartitionFailure,
    agreement: TestPhaseAgreement,
    chunked_request: bool,
) -> (
    ReferencePartitionedSession,
    ReplicatedSessionCounters,
    oi_kit_inference_core::cache::PromptCacheModelIdentity,
) {
    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    // The cursor fixture supplies its own admitted request contract. Ordinary
    // fake text execution keeps its separate, non-chunked declaration.
    let selected = try_select_reference_text_with_completion(
        &architecture,
        LayerWeightResidency::FullyResident,
        None,
        true,
        chunked_request,
        reference_cache_policy(),
    )
    .unwrap();
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let prompt_model_identity = partition
        .state()
        .unwrap()
        .prompt_cache_identity::<FakeBackend, OrdinaryTextFixture>(
            &architecture,
            oi_kit_inference_core::cache::PromptCacheTopology::default(),
        )
        .unwrap();
    let group = CollectiveGroupId::new(41);
    let manifest = CommunicationManifest::new(
        2,
        rank,
        vec![CommunicationGroupDescriptor::new(
            group,
            0,
            vec![0, 1],
            Some(rank),
            CommunicationGroupRequirements::new([
                CommunicationOperationRequirement::tensors(
                    CommunicationOperation::Broadcast,
                    [TensorDtype::F32],
                    CommunicationTensorLimits::new(1, 3, 8, None).unwrap(),
                    true,
                )
                .unwrap(),
                CommunicationOperationRequirement::failure_agreement(true),
            ])
            .unwrap(),
        )
        .unwrap()],
        Vec::new(),
    )
    .unwrap()
    .with_completion_policy(test_completion_policy());
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        architecture,
        selected,
        partition,
        manifest,
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, _selected, _context| {
            let (architecture, partition, manifest, _) = input.into_parts();
            let driver = LayeredPartitionDriver::new(&partition, 0, 0..1).unwrap();
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![Some(driver)],
                Vec::new(),
                Some(PartitionOutputPublication {
                    group,
                    owner_rank: 0,
                }),
                Some(group),
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                vec![RealizedCommunicationGroup::new(group, ())],
                Vec::new(),
                FakeTensorMetadata,
            )
            .unwrap();
            let state = DeviceState::create(partition.state().unwrap().layout().clone(), |_, _| {
                Ok::<_, Infallible>(FakeLayerState(0))
            })
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                ReferencePartitionExecutor {
                    architecture,
                    unit: FakeUnit { marker: 5 },
                    fail_after_state: Rc::new(Cell::new(matches!(
                        local_failure,
                        LocalPartitionFailure::Execution
                    ))),
                },
                communication,
                (),
                NoBoundaryTransport,
                ScriptedOutputPublisher {
                    fail: matches!(local_failure, LocalPartitionFailure::Publication),
                },
                agreement,
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((runtime, state))
        },
    )
    .unwrap();
    let mechanisms = ReferenceTextMechanisms {
        tasks: Rc::new(RefCell::new(Vec::new())),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters: counters.clone(),
        fail_completion: Rc::new(Cell::new(matches!(
            local_failure,
            LocalPartitionFailure::Completion
        ))),
        fail_checkpoint: matches!(local_failure, LocalPartitionFailure::Checkpoint),
        fail_construction_report: false,
        prepared_partition: None,
        prompt_cache: true,
    };
    let session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        ReferencePartitionedStrategy,
    >(binding, mechanisms, ReferencePartitionedStrategy::new())
    .unwrap();
    (session, counters, prompt_model_identity)
}

#[allow(clippy::type_complexity)]
fn partitioned_cache_control_session(
    rank: usize,
    failed_phase: DistributedExecutionPhase,
    mechanism_available: bool,
) -> (
    ReferencePartitionedSession,
    oi_kit_inference_core::cache::PromptCacheDescriptor,
    Rc<RefCell<Vec<(DistributedExecutionPhase, bool)>>>,
    ReplicatedSessionCounters,
) {
    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text_with_cache(&architecture);
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let identity = partition
        .state()
        .unwrap()
        .prompt_cache_identity::<FakeBackend, OrdinaryTextFixture>(
            &architecture,
            oi_kit_inference_core::cache::PromptCacheTopology::default(),
        )
        .unwrap();
    let descriptor = oi_kit_inference_core::cache::PromptCacheDescriptor::from_model_identity(
        identity,
        "fixture-checkpoint",
        "fixture-prefix",
        1,
    )
    .unwrap();
    let group = CollectiveGroupId::new(41);
    let manifest = CommunicationManifest::new(
        2,
        rank,
        vec![CommunicationGroupDescriptor::new(
            group,
            0,
            vec![0, 1],
            Some(rank),
            CommunicationGroupRequirements::new([
                CommunicationOperationRequirement::tensors(
                    CommunicationOperation::Broadcast,
                    [TensorDtype::F32],
                    CommunicationTensorLimits::new(1, 3, 8, None).unwrap(),
                    true,
                )
                .unwrap(),
                CommunicationOperationRequirement::failure_agreement(true),
            ])
            .unwrap(),
        )
        .unwrap()],
        Vec::new(),
    )
    .unwrap()
    .with_completion_policy(test_completion_policy());
    let calls = Rc::new(RefCell::new(Vec::new()));
    let agreement = TestPhaseAgreement::Scripted(ScriptedPhaseAgreement {
        failed_phase,
        calls: Rc::clone(&calls),
        commits: Rc::new(Cell::new(0)),
    });
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        architecture,
        selected,
        partition,
        manifest,
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, _selected, _context| {
            let (architecture, partition, manifest, _) = input.into_parts();
            let driver = LayeredPartitionDriver::new(&partition, 0, 0..1).unwrap();
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![Some(driver)],
                Vec::new(),
                Some(PartitionOutputPublication {
                    group,
                    owner_rank: 0,
                }),
                Some(group),
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                vec![RealizedCommunicationGroup::new(group, ())],
                Vec::new(),
                FakeTensorMetadata,
            )
            .unwrap();
            let state = DeviceState::create(partition.state().unwrap().layout().clone(), |_, _| {
                Ok::<_, Infallible>(FakeLayerState(0))
            })
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                ReferencePartitionExecutor {
                    architecture,
                    unit: FakeUnit { marker: 5 },
                    fail_after_state: Rc::new(Cell::new(false)),
                },
                communication,
                (),
                NoBoundaryTransport,
                ScriptedOutputPublisher { fail: false },
                agreement,
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((runtime, state))
        },
    )
    .unwrap();
    let mechanisms = ReferenceTextMechanisms {
        tasks: Rc::new(RefCell::new(Vec::new())),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters: counters.clone(),
        fail_completion: Rc::new(Cell::new(false)),
        fail_checkpoint: false,
        fail_construction_report: false,
        prepared_partition: None,
        prompt_cache: mechanism_available,
    };
    let session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        ReferencePartitionedStrategy,
    >(binding, mechanisms, ReferencePartitionedStrategy::new())
    .unwrap();
    (session, descriptor, calls, counters)
}

#[test]
fn distributed_prompt_cache_save_is_reversible_and_fences_one_rank_failures() {
    let directory = tempfile::tempdir().unwrap();
    let replacement_options =
        oi_kit_inference_core::cache::PromptCacheOptions::new(None, true).unwrap();
    let (mut local_failure, descriptor, local_calls, local_counters) =
        partitioned_cache_control_session(
            0,
            DistributedExecutionPhase::PromptCacheSavePreparation,
            false,
        );
    let error = local_failure
        .save_prompt_cache_distributed(
            &directory.path().join("cache"),
            descriptor.clone(),
            &[3],
            &replacement_options,
            &(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("mechanism failed"));
    assert!(!directory.path().join("cache").exists());
    assert_eq!(
        local_calls.borrow().as_slice(),
        &[
            (DistributedExecutionPhase::PromptCacheSavePreflight, true),
            (DistributedExecutionPhase::PromptCacheSavePreparation, false),
        ]
    );
    let call_count = local_calls.borrow().len();
    assert!(local_failure
        .save_prompt_cache_distributed(
            &directory.path().join("cache"),
            descriptor.clone(),
            &[3],
            &replacement_options,
            &(),
        )
        .is_err());
    assert_eq!(local_calls.borrow().len(), call_count);
    assert_eq!(local_counters.snapshot().forward_calls, 0);

    let (mut peer, descriptor, peer_calls, _) = partitioned_cache_control_session(
        1,
        DistributedExecutionPhase::PromptCacheSavePreparation,
        true,
    );
    peer.save_prompt_cache(
        &oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
            directory.path().join("cache"),
            1 << 20,
        ),
        descriptor.clone(),
        &[1],
        &oi_kit_inference_core::cache::PromptCacheOptions::default(),
        &(),
    )
    .unwrap();
    let previous =
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("cache")).unwrap();
    assert!(peer
        .save_prompt_cache_distributed(
            &directory.path().join("cache"),
            descriptor,
            &[3],
            &replacement_options,
            &(),
        )
        .is_err());
    assert_eq!(
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("cache")).unwrap(),
        previous
    );
    assert_eq!(
        peer_calls.borrow().last(),
        Some(&(DistributedExecutionPhase::PromptCacheSavePreparation, true))
    );

    let (mut replacement, descriptor, replacement_calls, _) = partitioned_cache_control_session(
        1,
        DistributedExecutionPhase::PromptCacheSavePublication,
        true,
    );
    replacement
        .save_prompt_cache(
            &oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
                directory.path().join("replacement"),
                1 << 20,
            ),
            descriptor.clone(),
            &[1],
            &replacement_options,
            &(),
        )
        .unwrap();
    let previous =
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("replacement"))
            .unwrap();
    assert!(replacement
        .save_prompt_cache_distributed(
            &directory.path().join("replacement"),
            descriptor,
            &[3],
            &replacement_options,
            &(),
        )
        .is_err());
    assert_eq!(
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("replacement"))
            .unwrap(),
        previous
    );
    assert_eq!(
        replacement_calls.borrow().last(),
        Some(&(DistributedExecutionPhase::PromptCacheSavePublication, true))
    );

    let (mut successful, descriptor, _, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreflight,
        true,
    );
    successful
        .save_prompt_cache(
            &oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
                directory.path().join("success"),
                1 << 20,
            ),
            descriptor.clone(),
            &[1],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &(),
        )
        .unwrap();
    let old_prefix =
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("success"))
            .unwrap()
            .prefix_sha256;
    let manifest = successful
        .save_prompt_cache_distributed(
            &directory.path().join("success"),
            descriptor,
            &[3],
            &replacement_options,
            &(),
        )
        .unwrap()
        .unwrap();
    assert_ne!(manifest.prefix_sha256, old_prefix);
    assert_eq!(
        oi_kit_inference_runtime::inspect_prompt_cache(directory.path().join("success"))
            .unwrap()
            .prefix_sha256,
        manifest.prefix_sha256
    );
}

#[test]
fn distributed_prompt_cache_load_is_provisional_until_every_rank_succeeds() {
    let directory = tempfile::tempdir().unwrap();
    let (mut local_failure, descriptor, calls, counters) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreparation,
        true,
    );
    assert!(local_failure
        .load_prompt_cache_distributed(&directory.path().join("cache"), &descriptor, &[3], &(),)
        .is_err());
    assert_eq!(local_failure.report().unwrap().state_report(), &[0]);
    assert!(!directory.path().join("cache").exists());
    assert_eq!(
        calls.borrow().last(),
        Some(&(DistributedExecutionPhase::PromptCacheLoadPreparation, false))
    );
    let calls_before_retry = calls.borrow().len();
    assert!(local_failure
        .load_prompt_cache_distributed(&directory.path().join("cache"), &descriptor, &[3], &(),)
        .is_err());
    assert_eq!(calls.borrow().len(), calls_before_retry);
    assert_eq!(counters.snapshot().forward_calls, 0);

    let (mut peer, descriptor, peer_calls, _) = partitioned_cache_control_session(
        1,
        DistributedExecutionPhase::PromptCacheLoadPreparation,
        true,
    );
    peer.save_prompt_cache(
        &oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
            directory.path().join("cache"),
            1 << 20,
        ),
        descriptor.clone(),
        &[3],
        &oi_kit_inference_core::cache::PromptCacheOptions::default(),
        &(),
    )
    .unwrap();
    peer.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(peer.report().unwrap().state_report(), &[1]);
    assert!(peer
        .load_prompt_cache_distributed(&directory.path().join("cache"), &descriptor, &[3], &(),)
        .is_err());
    assert_eq!(peer.report().unwrap().state_report(), &[1]);
    assert_eq!(
        peer_calls.borrow().last(),
        Some(&(DistributedExecutionPhase::PromptCacheLoadPreparation, true))
    );

    let (mut successful, descriptor, _, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheSavePublication,
        true,
    );
    successful
        .save_prompt_cache(
            &oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
                directory.path().join("success"),
                1 << 20,
            ),
            descriptor.clone(),
            &[3],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &(),
        )
        .unwrap();
    successful.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(successful.report().unwrap().state_report(), &[1]);
    assert!(successful
        .load_prompt_cache_distributed(&directory.path().join("success"), &descriptor, &[3], &(),)
        .unwrap()
        .is_some());
    assert_eq!(successful.report().unwrap().state_report(), &[0]);
}

#[test]
fn distributed_prompt_cache_preflight_rejects_wrong_rank_and_input_before_io() {
    let directory = tempfile::tempdir().unwrap();
    let (mut wrong_rank, descriptor, calls, counters) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreflight,
        true,
    );
    let wrong_topology =
        oi_kit_inference_core::cache::PromptCacheTopology::new(Some((2, 1)), None, None, true)
            .unwrap();
    let wrong_descriptor = descriptor.with_topology(wrong_topology).unwrap();
    assert!(wrong_rank
        .load_prompt_cache_distributed(
            &directory.path().join("cache"),
            &wrong_descriptor,
            &[3],
            &(),
        )
        .is_err());
    assert!(!directory.path().join("cache").exists());
    assert_eq!(
        calls.borrow().as_slice(),
        &[(DistributedExecutionPhase::PromptCacheLoadPreflight, false)]
    );
    assert_eq!(counters.snapshot().forward_calls, 0);

    let (mut wrong_input, descriptor, calls, _) = partitioned_cache_control_session(
        1,
        DistributedExecutionPhase::PromptCacheSavePreflight,
        true,
    );
    let input_identity = oi_kit_inference_runtime::PreparedInputCacheIdentity::new(
        prepared_composite_input(99).identity().clone(),
        composite_content_fingerprint(99),
    )
    .unwrap();
    assert!(wrong_input
        .save_prompt_cache_for_input_distributed(
            &directory.path().join("cache"),
            descriptor.clone(),
            &[3],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &input_identity,
            &(),
        )
        .is_err());
    assert!(!directory.path().join("cache").exists());
    assert_eq!(
        calls.borrow().as_slice(),
        &[(DistributedExecutionPhase::PromptCacheSavePreflight, false)]
    );
    let agreement_count = calls.borrow().len();
    assert!(wrong_input
        .save_prompt_cache_distributed(
            &directory.path().join("cache"),
            descriptor,
            &[3],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &(),
        )
        .is_err());
    assert_eq!(calls.borrow().len(), agreement_count);
    assert!(!directory.path().join("cache").exists());
}

#[test]
fn distributed_state_controls_prepare_on_all_ranks_and_fence_failed_retries() {
    let (mut checkpoint_failure, _, calls, counters) =
        partitioned_cache_control_session(0, DistributedExecutionPhase::SessionCheckpoint, true);
    assert!(checkpoint_failure
        .checkpoint_complete_distributed(&())
        .is_err());
    assert_eq!(
        calls.borrow().as_slice(),
        &[(DistributedExecutionPhase::SessionCheckpoint, true)]
    );
    assert!(checkpoint_failure
        .decode(&FakeTensor(vec![3]), &())
        .is_err());
    assert_eq!(counters.snapshot().forward_calls, 0);

    let (mut rollback_failure, _, calls, counters) = partitioned_cache_control_session(
        1,
        DistributedExecutionPhase::SessionRollbackPreparation,
        true,
    );
    let checkpoint = rollback_failure
        .checkpoint_complete_distributed(&())
        .unwrap();
    rollback_failure.decode(&FakeTensor(vec![3]), &()).unwrap();
    assert_eq!(rollback_failure.report().unwrap().state_report(), &[1]);
    let forwards = counters.snapshot().forward_calls;
    assert!(rollback_failure
        .rollback_complete_distributed(checkpoint, &())
        .is_err());
    assert_eq!(rollback_failure.report().unwrap().state_report(), &[1]);
    assert_eq!(
        calls.borrow().last(),
        Some(&(DistributedExecutionPhase::SessionRollbackPreparation, true))
    );
    assert!(rollback_failure.decode(&FakeTensor(vec![4]), &()).is_err());
    assert_eq!(counters.snapshot().forward_calls, forwards);

    let (mut reset_failure, _, calls, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::SessionResetPreparation,
        true,
    );
    reset_failure.decode(&FakeTensor(vec![3]), &()).unwrap();
    assert!(reset_failure.reset_distributed(&()).is_err());
    assert_eq!(reset_failure.report().unwrap().state_report(), &[1]);
    assert_eq!(
        calls.borrow().last(),
        Some(&(DistributedExecutionPhase::SessionResetPreparation, true))
    );

    let (mut successful, _, _, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreflight,
        true,
    );
    let complete = successful.checkpoint_complete_distributed(&()).unwrap();
    successful.decode(&FakeTensor(vec![3]), &()).unwrap();
    successful
        .rollback_complete_distributed(complete, &())
        .unwrap();
    assert_eq!(successful.report().unwrap().state_report(), &[0]);
    successful.decode(&FakeTensor(vec![4]), &()).unwrap();
    successful.reset_distributed(&()).unwrap();
    assert_eq!(successful.report().unwrap().state_report(), &[0]);

    let state = successful.checkpoint_distributed(&()).unwrap();
    successful.decode(&FakeTensor(vec![5]), &()).unwrap();
    successful.rollback_distributed(state, &()).unwrap();
    assert_eq!(successful.report().unwrap().state_report(), &[0]);
}

#[test]
fn partitioned_phase_agreement_propagates_execution_observation_and_completion_failures() {
    for (failed_phase, failing_site) in [
        (
            DistributedExecutionPhase::StateCheckpoint,
            LocalPartitionFailure::Checkpoint,
        ),
        (
            DistributedExecutionPhase::Execution,
            LocalPartitionFailure::Execution,
        ),
        (
            DistributedExecutionPhase::OutputObservation,
            LocalPartitionFailure::Observation,
        ),
        (
            DistributedExecutionPhase::OutputPublication,
            LocalPartitionFailure::Publication,
        ),
        (
            DistributedExecutionPhase::MechanismCompletion,
            LocalPartitionFailure::Completion,
        ),
    ] {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let commits = Rc::new(Cell::new(0));
        let failing = run_partitioned_agreement_rank(
            0,
            failing_site,
            failed_phase,
            Rc::clone(&calls),
            Rc::clone(&commits),
        );
        let peer = run_partitioned_agreement_rank(
            1,
            LocalPartitionFailure::None,
            failed_phase,
            Rc::clone(&calls),
            Rc::clone(&commits),
        );

        assert!(
            failing.failed && peer.failed,
            "both ranks must report phase failure"
        );
        assert_eq!(failing.state, [0]);
        assert_eq!(peer.state, [0]);
        let expected_completions =
            usize::from(matches!(failing_site, LocalPartitionFailure::Completion));
        assert_eq!(failing.completions, expected_completions);
        assert_eq!(peer.completions, expected_completions);
        if matches!(failing_site, LocalPartitionFailure::Checkpoint) {
            assert_eq!(
                failing.forwards, 0,
                "checkpoint failure must precede local execution"
            );
            assert_eq!(
                peer.forwards, 0,
                "checkpoint failure must suppress peer execution"
            );
        }
        assert_eq!(commits.get(), 0, "failed phases must not commit");
        let phase_calls = calls
            .borrow()
            .iter()
            .filter(|(phase, _)| *phase == failed_phase)
            .copied()
            .collect::<Vec<_>>();
        if failed_phase == DistributedExecutionPhase::Execution {
            // Each rank votes at the execution-wave boundary, then participates
            // in the shared forward's final execution outcome after rejection.
            assert_eq!(
                phase_calls,
                [
                    (failed_phase, false),
                    (failed_phase, false),
                    (failed_phase, true),
                    (failed_phase, false),
                ]
            );
        } else {
            assert_eq!(phase_calls.len(), 2);
        }
        assert!(phase_calls.iter().any(|(_, success)| !success));
        assert!(phase_calls.iter().any(|(_, success)| *success));
    }
}

#[test]
fn concurrent_checkpoint_failure_suppresses_execution_on_every_rank() {
    let coordinator = Arc::new(ConcurrentCheckpointCoordinator::new());
    let results = std::thread::scope(|scope| {
        let workers = (0..2)
            .map(|rank| {
                let coordinator = Arc::clone(&coordinator);
                scope.spawn(move || {
                    run_partitioned_agreement_rank_with(
                        rank,
                        if rank == 0 {
                            LocalPartitionFailure::Checkpoint
                        } else {
                            LocalPartitionFailure::None
                        },
                        TestPhaseAgreement::Concurrent(ConcurrentCheckpointAgreement {
                            rank,
                            coordinator,
                        }),
                    )
                })
            })
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });

    assert!(results.iter().all(|result| result.failed));
    assert!(results.iter().all(|result| result.state == [0]));
    assert!(results.iter().all(|result| result.completions == 0));
    assert!(results.iter().all(|result| result.output.is_none()));
    assert!(results.iter().all(|result| result.forwards == 0));
    let mut calls = coordinator.calls.lock().unwrap().clone();
    calls.sort_by_key(|(rank, _, _)| *rank);
    assert_eq!(
        calls,
        [
            (0, DistributedExecutionPhase::InputPreparation, true),
            (0, DistributedExecutionPhase::ObservationParticipation, true),
            (0, DistributedExecutionPhase::StateCheckpoint, false),
            (1, DistributedExecutionPhase::InputPreparation, true),
            (1, DistributedExecutionPhase::ObservationParticipation, true),
            (1, DistributedExecutionPhase::StateCheckpoint, true),
        ]
    );
}

#[test]
fn partitioned_final_output_observer_runs_only_on_publication_owner() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let commits = Rc::new(Cell::new(0));
    let result = run_partitioned_agreement_rank(
        1,
        LocalPartitionFailure::Observation,
        DistributedExecutionPhase::Commit,
        Rc::clone(&calls),
        Rc::clone(&commits),
    );

    assert!(
        !result.failed,
        "non-owner observer must not see final logits"
    );
    assert_eq!(result.state, [1]);
    assert_eq!(result.completions, 1);
    assert_eq!(commits.get(), 1);
    assert!(calls.borrow().iter().any(|(phase, success)| {
        *phase == DistributedExecutionPhase::OutputObservation && *success
    }));
}

#[test]
fn partitioned_owner_intervenes_before_publication_completion_and_commit() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let commits = Rc::new(Cell::new(0));
    let trace = Rc::new(RefCell::new(Vec::new()));
    let published = Rc::new(RefCell::new(Vec::new()));
    PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&trace)));
    PARTITION_PUBLICATION_VALUES.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&published)));
    let result = run_partitioned_agreement_rank(
        0,
        LocalPartitionFailure::Intervention,
        DistributedExecutionPhase::Commit,
        calls,
        Rc::clone(&commits),
    );
    PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = None);
    PARTITION_PUBLICATION_VALUES.with(|slot| *slot.borrow_mut() = None);

    assert!(!result.failed);
    assert_eq!(result.output, Some(FakeTensor(vec![99])));
    assert_eq!(*published.borrow(), [FakeTensor(vec![99])]);
    assert_eq!(
        *trace.borrow(),
        ["observe", "publish", "complete", "commit"]
    );
    assert_eq!(commits.get(), 1);
}

#[test]
fn partitioned_prediction_capture_agrees_before_publication_and_rolls_back_on_rejection() {
    let (mut session, _, calls, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PredictionTargetCapture,
        true,
    );
    let published = Rc::new(RefCell::new(Vec::new()));
    PARTITION_PUBLICATION_VALUES.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&published)));
    let before = session.report().unwrap().state_report().to_vec();
    let error = session
        .prefill_prediction_target(&FakeTensor(vec![3]), None, &())
        .unwrap_err();
    PARTITION_PUBLICATION_VALUES.with(|slot| *slot.borrow_mut() = None);

    assert!(error.to_string().contains("another rank could not prepare"));
    assert_eq!(session.report().unwrap().state_report().to_vec(), before);
    assert!(
        published.borrow().is_empty(),
        "rejected capture published {:?}",
        *published.borrow()
    );
    assert!(calls.borrow().iter().any(|(phase, success)| {
        *phase == DistributedExecutionPhase::PredictionTargetCapture && *success
    }));
}

#[test]
fn distributed_commit_reports_asymmetric_observation_without_false_rollback() {
    for phase in [
        DistributedCommitPhase::DecisionSubmission,
        DistributedCommitPhase::DecisionCompletion,
        DistributedCommitPhase::DecisionObservation,
    ] {
        let committed_calls = Rc::new(Cell::new(0));
        let committed = run_partitioned_agreement_rank_with(
            0,
            LocalPartitionFailure::None,
            TestPhaseAgreement::Final {
                result: FinalDecisionResult::Committed,
                commits: Rc::clone(&committed_calls),
            },
        );
        let uncertain_calls = Rc::new(Cell::new(0));
        let uncertain = run_partitioned_agreement_rank_with(
            1,
            LocalPartitionFailure::None,
            TestPhaseAgreement::Final {
                result: FinalDecisionResult::Indeterminate(phase),
                commits: Rc::clone(&uncertain_calls),
            },
        );

        assert!(!committed.failed);
        assert_eq!(committed.state, [1]);
        assert_eq!(committed.output, Some(FakeTensor(vec![5])));
        assert_eq!(
            committed.outcome,
            Some(DistributedCommitOutcome::Committed(
                DistributedCommitEpoch::FIRST
            ))
        );
        assert!(uncertain.failed);
        assert_eq!(
            uncertain.state,
            [1],
            "indeterminate state must not roll back"
        );
        assert!(
            uncertain.output.is_none(),
            "indeterminate output must not escape"
        );
        assert_eq!(
            uncertain.outcome,
            Some(DistributedCommitOutcome::Indeterminate {
                epoch: DistributedCommitEpoch::FIRST,
                phase,
            })
        );
        assert_eq!(
            uncertain.retry_forwards, 0,
            "poisoned retry must execute no unit"
        );
        assert_eq!(committed_calls.get(), 1);
        assert_eq!(uncertain_calls.get(), 1, "poisoned retry must not re-agree");
        assert_eq!(
            uncertain.cached_outcome, uncertain.outcome,
            "cache must retain the exact epoch"
        );
        assert!(!committed.outcome.unwrap().is_indeterminate());
        assert_ne!(
            committed.outcome,
            Some(DistributedCommitOutcome::Aborted(
                DistributedCommitEpoch::FIRST
            ))
        );
        assert_ne!(
            uncertain.outcome,
            Some(DistributedCommitOutcome::Aborted(
                DistributedCommitEpoch::FIRST
            ))
        );
    }
}

#[test]
fn globally_observed_final_abort_restores_state_and_withholds_output() {
    let commits = Rc::new(Cell::new(0));
    let aborted = run_partitioned_agreement_rank_with(
        0,
        LocalPartitionFailure::None,
        TestPhaseAgreement::Final {
            result: FinalDecisionResult::Aborted,
            commits: Rc::clone(&commits),
        },
    );
    assert!(aborted.failed);
    assert_eq!(aborted.state, [0]);
    assert!(aborted.output.is_none());
    assert_eq!(
        aborted.outcome,
        Some(DistributedCommitOutcome::Aborted(
            DistributedCommitEpoch::FIRST
        ))
    );
    assert_eq!(commits.get(), 1);
}

#[test]
fn partitioned_runtime_factory_rejects_independent_task_proof_before_factory_work() {
    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters,
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let factory_called = Rc::new(Cell::new(false));
    let called = Rc::clone(&factory_called);
    let error = prepare_partitioned_session_runtime::<
        _,
        FakeBackend,
        _,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
        Infallible,
        _,
    >(
        architecture,
        selected,
        partition,
        CommunicationManifest::new(1, 0, Vec::new(), Vec::new())
            .unwrap()
            .with_completion_policy(test_completion_policy()),
        Some(&[]),
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        move |_input, _selected, _context| {
            called.set(true);
            Ok(((), DeviceState::stateless()))
        },
    )
    .err()
    .expect("independent task proof reached the partition runtime factory");
    assert!(error
        .to_string()
        .contains("precomputed local materialization tasks differ"));
    assert!(!factory_called.get());
}

#[test]
fn partitioned_factory_retains_typed_construction_causes_without_publishing_state() {
    use oi_kit_inference_runtime::PartitionedRuntimeConstructionError;
    use std::error::Error as _;

    for architecture_failure in [false, true] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
        let parameters = architecture.parameter_description(&()).unwrap();
        let partition = ArchitecturePartition::from_architecture::<
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
            _,
            _,
        >(
            &architecture,
            [("decoder", 0..1)],
            PartitionOwnership::new(true, true, std::iter::empty::<String>()).unwrap(),
            (),
            NoAuxiliaryBoundarySchema::new(1),
            &parameters,
        )
        .unwrap();
        let calls = Cell::new(0);
        let error = prepare_partitioned_session_runtime::<
            _,
            FakeBackend,
            (),
            DeviceState<FakeBackend, FakeLayerState>,
            _,
            _,
            PartitionedRuntimeConstructionError<std::io::Error, std::io::Error>,
            _,
        >(
            architecture,
            selected,
            partition,
            CommunicationManifest::new(1, 0, Vec::new(), Vec::new())
                .unwrap()
                .with_completion_policy(test_completion_policy()),
            None,
            oi_kit_inference_core::cache::PromptCacheTopology::default(),
            ReplicatedTextOutputSelection::LastSequencePosition,
            &(),
            |_, _, _| {
                calls.set(calls.get() + 1);
                let cause = std::io::Error::from_raw_os_error(5);
                Err(if architecture_failure {
                    PartitionedRuntimeConstructionError::Architecture(cause)
                } else {
                    PartitionedRuntimeConstructionError::Mechanism(cause)
                })
            },
        )
        .err()
        .expect("construction failure must abort the prepared handoff");
        assert_eq!(calls.get(), 1);
        assert_eq!(
            error
                .source()
                .unwrap()
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(5)
        );
        let counts = counters.snapshot();
        assert_eq!(counts.state_allocations, 0);
        assert_eq!(counts.materializations, 0);
        assert_eq!(counts.publications, 0);
    }
}

#[test]
fn partitioned_runtime_rejects_publication_and_agreement_manifest_perturbations_before_calls() {
    type Runtime = PartitionedTextRuntime<
        OrdinaryTextFixture,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        ReferencePartitionExecutor,
        (),
        (),
        FakeTensorMetadata,
        NoBoundaryTransport,
        ScriptedOutputPublisher,
        TestPhaseAgreement,
    >;

    let group = CollectiveGroupId::new(57);
    for (requirements, operation) in [
        (
            CommunicationGroupRequirements::new([
                CommunicationOperationRequirement::failure_agreement(true),
            ])
            .unwrap(),
            CommunicationOperation::Broadcast,
        ),
        (
            CommunicationGroupRequirements::new([
                CommunicationOperationRequirement::tensors(
                    CommunicationOperation::Broadcast,
                    [TensorDtype::F32],
                    CommunicationTensorLimits::new(1, 3, 8, None).unwrap(),
                    true,
                )
                .unwrap(),
                CommunicationOperationRequirement::failure_agreement(false),
            ])
            .unwrap(),
            CommunicationOperation::FailureAgreement,
        ),
    ] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let graph = architecture.execution_graph().unwrap();
        let plan = PartitionedExecutionPlan::new(
            graph,
            vec![(ArchitectureGroupKind::Decoder, false)],
            vec![None],
            Vec::new(),
            Some(PartitionOutputPublication {
                group,
                owner_rank: 0,
            }),
            Some(group),
            PipelineWireContract::new(PipelineActivationDtype::Float32),
        )
        .unwrap();
        let manifest = CommunicationManifest::new(
            2,
            1,
            vec![
                CommunicationGroupDescriptor::new(group, 0, vec![0, 1], Some(1), requirements)
                    .unwrap(),
            ],
            Vec::new(),
        )
        .unwrap()
        .with_completion_policy(test_completion_policy());
        let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
            manifest,
            vec![RealizedCommunicationGroup::new(group, ())],
            Vec::new(),
            FakeTensorMetadata,
        )
        .unwrap();
        let calls = Rc::new(RefCell::new(Vec::new()));
        let commits = Rc::new(Cell::new(0));
        let error = Runtime::new(
            plan,
            ReferencePartitionExecutor {
                architecture,
                unit: FakeUnit { marker: 5 },
                fail_after_state: Rc::new(Cell::new(false)),
            },
            communication,
            (),
            NoBoundaryTransport,
            ScriptedOutputPublisher { fail: false },
            TestPhaseAgreement::Scripted(ScriptedPhaseAgreement {
                failed_phase: DistributedExecutionPhase::Commit,
                calls: Rc::clone(&calls),
                commits: Rc::clone(&commits),
            }),
            ExecutionResidency::FullyResident,
            false,
        )
        .err()
        .expect("perturbed manifest reached runtime execution");

        assert!(matches!(
            error,
            oi_kit_inference_runtime::PartitionExecutionError::OperationNotSelected { operation: actual, .. }
                | oi_kit_inference_runtime::PartitionExecutionError::InexactOperationRequirement { operation: actual, .. }
                if actual == operation
        ));
        assert_eq!(counters.snapshot().forward_calls, 0);
        assert!(calls.borrow().is_empty());
        assert_eq!(commits.get(), 0);
    }
}

#[test]
fn production_partitioned_middle_stage_completes_source_before_send_and_fences_deadline_retry() {
    type Strategy = PartitionedTextExecution<
        PipelineDestinationExecutor,
        (),
        (),
        PipelineTensorMetadata,
        OpaqueBoundaryTransport,
        NoOutputPublisher,
        NoCommitAgreement,
    >;

    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(false, false, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let boundary = NoAuxiliaryBoundarySchema::new(1)
        .wire_schema()
        .unwrap()
        .resolve(1, 1)
        .unwrap();
    let route_id = CommunicationRouteId::new(0);
    let route_requirement = CommunicationOperationRequirement::tensors(
        CommunicationOperation::SendReceive,
        [TensorDtype::F32],
        CommunicationTensorLimits::new(1, 3, 1, None).unwrap(),
        true,
    )
    .unwrap();
    let outgoing_route_id = CommunicationRouteId::new(1);
    let descriptor = test_boundary_route(route_id, 0, 0, 1, route_requirement.clone());
    let outgoing_descriptor = test_boundary_route(outgoing_route_id, 1, 1, 2, route_requirement);
    let trace = Rc::new(RefCell::new(Vec::new()));
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        architecture,
        selected,
        partition,
        CommunicationManifest::new(3, 1, Vec::new(), vec![descriptor, outgoing_descriptor])
            .unwrap()
            .with_completion_policy(test_completion_policy()),
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, _selected, _context| {
            let (architecture, partition, manifest, tasks) = input.into_parts();
            assert_eq!(tasks.len(), 1);
            let driver = LayeredPartitionDriver::new(&partition, 0, 0..1).unwrap();
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![Some(driver)],
                vec![
                    PartitionBoundaryRoute {
                        source_group: 0,
                        destination_group: 0,
                        source_rank: 0,
                        destination_rank: 1,
                        route: route_id,
                    },
                    PartitionBoundaryRoute {
                        source_group: 0,
                        destination_group: 0,
                        source_rank: 1,
                        destination_rank: 2,
                        route: outgoing_route_id,
                    },
                ],
                None,
                None,
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                Vec::new(),
                vec![
                    RealizedCommunicationRoute::new(route_id, ()),
                    RealizedCommunicationRoute::new(outgoing_route_id, ()),
                ],
                PipelineTensorMetadata,
            )
            .unwrap();
            let state = DeviceState::create(partition.state().unwrap().layout().clone(), |_, _| {
                Ok::<_, Infallible>(FakeLayerState(0))
            })
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                PipelineDestinationExecutor {
                    architecture,
                    unit: FakeUnit { marker: 5 },
                    trace: Rc::clone(&trace),
                    boundary,
                    send_boundary: true,
                    fail_boundary_values: false,
                    swap_auxiliary_roles: false,
                },
                communication,
                (),
                OpaqueBoundaryTransport,
                NoOutputPublisher,
                NoCommitAgreement,
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((runtime, state))
        },
    )
    .unwrap();
    let mechanisms = ReferenceTextMechanisms {
        tasks: Rc::new(RefCell::new(Vec::new())),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters,
        fail_completion: Rc::new(Cell::new(false)),
        fail_checkpoint: false,
        fail_construction_report: false,
        prepared_partition: None,
        prompt_cache: false,
    };
    let mut session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        Strategy,
    >(binding, mechanisms, Strategy::new())
    .unwrap();

    assert_eq!(
        session.decode(&FakeTensor(vec![3]), &()).unwrap(),
        FakeTensor(vec![5])
    );
    assert_eq!(*trace.borrow(), ["receive", "accept", "execute", "send"]);

    POINT_TO_POINT_COUNT.set(0);
    LOCAL_DEPENDENCY_SUBMISSION_COUNT.set(0);
    BOUNDED_COMMUNICATION_WAIT_COUNT.set(0);
    COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
        script.borrow_mut().extend([
            FakeCompletionOutcome::Completed,
            FakeCompletionOutcome::DeadlineExceeded,
        ]);
    });
    let state_before_deadline = session.report().unwrap().state_report().to_vec();
    assert!(session.decode(&FakeTensor(vec![4]), &()).is_err());
    assert_eq!(
        session.report().unwrap().state_report().as_slice(),
        state_before_deadline.as_slice()
    );
    assert_eq!(LOCAL_DEPENDENCY_SUBMISSION_COUNT.get(), 1);
    assert_eq!(
        POINT_TO_POINT_COUNT.get(),
        1,
        "source dependency deadline must prevent the outgoing route submission",
    );
    assert_eq!(BOUNDED_COMMUNICATION_WAIT_COUNT.get(), 2);
    assert!(session.decode(&FakeTensor(vec![6]), &()).is_err());
    assert_eq!(LOCAL_DEPENDENCY_SUBMISSION_COUNT.get(), 1);
    assert_eq!(POINT_TO_POINT_COUNT.get(), 1);
}

#[derive(Clone, Copy)]
enum DestinationPreparationFailure {
    Placeholder,
    MalformedSchema,
    SwappedAuxiliaryRoles,
    CorruptReceivedHeader,
}

fn assert_destination_preparation_failure_is_agreed_before_transfer(
    failure: DestinationPreparationFailure,
) {
    type Strategy = PartitionedTextExecution<
        PipelineDestinationExecutor,
        (),
        (),
        PipelineTensorMetadata,
        OpaqueBoundaryTransport,
        NoOutputPublisher,
        ScriptedPhaseAgreement,
    >;

    let counters = ReplicatedSessionCounters::default();
    let architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected = selected_reference_text(&architecture, LayerWeightResidency::FullyResident);
    let parameters = architecture.parameter_description(&()).unwrap();
    let partition = ArchitecturePartition::from_architecture::<
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
        _,
        _,
    >(
        &architecture,
        [("decoder", 0..1)],
        PartitionOwnership::new(false, true, std::iter::empty::<String>()).unwrap(),
        (),
        NoAuxiliaryBoundarySchema::new(1),
        &parameters,
    )
    .unwrap();
    let boundary = match failure {
        DestinationPreparationFailure::Placeholder => {
            NoAuxiliaryBoundarySchema::new(1).wire_schema().unwrap()
        }
        DestinationPreparationFailure::MalformedSchema => {
            NoAuxiliaryBoundarySchema::new(2).wire_schema().unwrap()
        }
        DestinationPreparationFailure::CorruptReceivedHeader => {
            NoAuxiliaryBoundarySchema::new(1).wire_schema().unwrap()
        }
        DestinationPreparationFailure::SwappedAuxiliaryRoles => {
            oi_kit_inference_runtime::BoundaryWireSchema::new(
                "swapped.fixture",
                oi_kit_inference_runtime::BoundaryTensorSpec::primary_activation(1),
                [
                    oi_kit_inference_runtime::BoundaryTensorSpec::new(
                        "first",
                        [
                            oi_kit_inference_runtime::BoundaryTensorDimension::Batch,
                            oi_kit_inference_runtime::BoundaryTensorDimension::Sequence,
                            oi_kit_inference_runtime::BoundaryTensorDimension::Fixed(1),
                        ],
                        oi_kit_inference_core::communication::BoundaryTensorDtype::Activation,
                    ),
                    oi_kit_inference_runtime::BoundaryTensorSpec::new(
                        "second",
                        [
                            oi_kit_inference_runtime::BoundaryTensorDimension::Batch,
                            oi_kit_inference_runtime::BoundaryTensorDimension::Sequence,
                            oi_kit_inference_runtime::BoundaryTensorDimension::Fixed(1),
                        ],
                        oi_kit_inference_core::communication::BoundaryTensorDtype::Activation,
                    ),
                ],
            )
            .unwrap()
        }
    }
    .resolve(1, 1)
    .unwrap();
    let route_id = CommunicationRouteId::new(0);
    let route_requirement = CommunicationOperationRequirement::tensors(
        CommunicationOperation::SendReceive,
        [TensorDtype::F32],
        CommunicationTensorLimits::new(1, 3, 1, None).unwrap(),
        true,
    )
    .unwrap();
    let group = CollectiveGroupId::new(1);
    let manifest = CommunicationManifest::new(
        2,
        1,
        vec![CommunicationGroupDescriptor::new(
            group,
            0,
            vec![0, 1],
            Some(1),
            CommunicationGroupRequirements::new([
                CommunicationOperationRequirement::failure_agreement(true),
            ])
            .unwrap(),
        )
        .unwrap()],
        vec![test_boundary_route(route_id, 0, 0, 1, route_requirement)],
    )
    .unwrap()
    .with_completion_policy(test_completion_policy());
    let trace = Rc::new(RefCell::new(Vec::new()));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let commits = Rc::new(Cell::new(0));
    let binding = prepare_partitioned_session_runtime::<_, FakeBackend, _, _, _, _, Infallible, _>(
        architecture,
        selected,
        partition,
        manifest,
        None,
        oi_kit_inference_core::cache::PromptCacheTopology::default(),
        ReplicatedTextOutputSelection::LastSequencePosition,
        &(),
        |input, _selected, _context| {
            let (architecture, partition, manifest, _) = input.into_parts();
            let driver = LayeredPartitionDriver::new(&partition, 0, 0..1).unwrap();
            let plan = PartitionedExecutionPlan::new(
                architecture.execution_graph().unwrap(),
                vec![(ArchitectureGroupKind::Decoder, false)],
                vec![Some(driver)],
                vec![PartitionBoundaryRoute {
                    source_group: 0,
                    destination_group: 0,
                    source_rank: 0,
                    destination_rank: 1,
                    route: route_id,
                }],
                None,
                Some(group),
                PipelineWireContract::new(PipelineActivationDtype::Float32),
            )
            .unwrap();
            let communication = PartitionCommunication::<FakeBackend, (), (), _>::new(
                manifest,
                vec![RealizedCommunicationGroup::new(group, ())],
                vec![RealizedCommunicationRoute::new(route_id, ())],
                PipelineTensorMetadata,
            )
            .unwrap();
            let state = DeviceState::create(partition.state().unwrap().layout().clone(), |_, _| {
                Ok::<_, Infallible>(FakeLayerState(0))
            })
            .unwrap();
            let runtime = PartitionedTextRuntime::new(
                plan,
                PipelineDestinationExecutor {
                    architecture,
                    unit: FakeUnit { marker: 5 },
                    trace: Rc::clone(&trace),
                    boundary,
                    send_boundary: false,
                    fail_boundary_values: matches!(
                        failure,
                        DestinationPreparationFailure::Placeholder
                    ),
                    swap_auxiliary_roles: matches!(
                        failure,
                        DestinationPreparationFailure::SwappedAuxiliaryRoles
                    ),
                },
                communication,
                (),
                OpaqueBoundaryTransport,
                NoOutputPublisher,
                ScriptedPhaseAgreement {
                    failed_phase: DistributedExecutionPhase::Commit,
                    calls: Rc::clone(&calls),
                    commits: Rc::clone(&commits),
                },
                ExecutionResidency::FullyResident,
                false,
            )
            .unwrap();
            Ok((runtime, state))
        },
    )
    .unwrap();
    let mechanisms = ReferenceTextMechanisms {
        tasks: Rc::new(RefCell::new(Vec::new())),
        completions: Rc::new(RefCell::new(Vec::new())),
        counters,
        fail_completion: Rc::new(Cell::new(false)),
        fail_checkpoint: false,
        fail_construction_report: false,
        prepared_partition: None,
        prompt_cache: false,
    };
    let mut session = construct_replicated_text_session_with_runtime::<
        OrdinaryTextFixture,
        FakeBackend,
        _,
        Strategy,
    >(binding, mechanisms, Strategy::new())
    .unwrap();

    POINT_TO_POINT_COUNT.set(0);
    if matches!(
        failure,
        DestinationPreparationFailure::CorruptReceivedHeader
    ) {
        COMMUNICATION_COMPLETION_SCRIPT.with(|script| {
            script
                .borrow_mut()
                .push_back(FakeCompletionOutcome::CorruptBoundaryHeader);
        });
    }
    assert!(session.decode(&FakeTensor(vec![3]), &()).is_err());
    assert_eq!(trace.borrow().as_slice(), ["receive"]);
    assert_eq!(
        POINT_TO_POINT_COUNT.get(),
        usize::from(matches!(
            failure,
            DestinationPreparationFailure::CorruptReceivedHeader
        ))
    );
    assert_eq!(session.report().unwrap().state_report(), &[0]);
    assert_eq!(commits.get(), 0);
    let boundary_ready = matches!(
        failure,
        DestinationPreparationFailure::CorruptReceivedHeader
    );
    let mut expected_phases = vec![
        (DistributedExecutionPhase::InputPreparation, true),
        (DistributedExecutionPhase::ObservationParticipation, true),
        (DistributedExecutionPhase::StateCheckpoint, true),
        (DistributedExecutionPhase::Execution, true),
        (
            DistributedExecutionPhase::BoundarySourceCompletion(route_id),
            boundary_ready,
        ),
    ];
    if boundary_ready {
        expected_phases.push((
            DistributedExecutionPhase::BoundarySourceReady(route_id),
            true,
        ));
    }
    expected_phases.push((DistributedExecutionPhase::Execution, false));
    assert_eq!(calls.borrow().as_slice(), expected_phases);
    if matches!(
        failure,
        DestinationPreparationFailure::CorruptReceivedHeader
    ) {
        let calls_before_retry = POINT_TO_POINT_COUNT.get();
        assert!(session.decode(&FakeTensor(vec![4]), &()).is_err());
        assert_eq!(POINT_TO_POINT_COUNT.get(), calls_before_retry);
    }
}

#[test]
fn destination_placeholder_failure_is_agreed_before_native_boundary_transfer() {
    assert_destination_preparation_failure_is_agreed_before_transfer(
        DestinationPreparationFailure::Placeholder,
    );
}

#[test]
fn malformed_boundary_schema_is_agreed_before_native_boundary_transfer() {
    assert_destination_preparation_failure_is_agreed_before_transfer(
        DestinationPreparationFailure::MalformedSchema,
    );
}

#[test]
fn same_shape_auxiliary_role_swap_is_agreed_before_submission_and_rolled_back() {
    assert_destination_preparation_failure_is_agreed_before_transfer(
        DestinationPreparationFailure::SwappedAuxiliaryRoles,
    );
}

#[test]
fn corrupt_received_role_header_is_agreed_by_all_ranks_and_rolled_back() {
    assert_destination_preparation_failure_is_agreed_before_transfer(
        DestinationPreparationFailure::CorruptReceivedHeader,
    );
}

#[test]
fn replicated_text_contract_mismatch_fails_before_backend_work() {
    for (transport, offset, expected) in [
        (
            true,
            0,
            "architecture execution group 0 differs from selection",
        ),
        (
            false,
            7,
            "architecture execution-unit layout differs from selection",
        ),
    ] {
        let counters = ReplicatedSessionCounters::default();
        let selected_architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let selected =
            selected_reference_text(&selected_architecture, LayerWeightResidency::FullyResident);
        let expected_identity = selected.requirements().architecture_identity().to_owned();
        let constructed_architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: transport,
            inconsistent_identity: false,
            unit_offset: offset,
            invocation_count: 1,
        };
        let error = prepare_replicated_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(
            &constructed_architecture,
            None,
            selected,
            &expected_identity,
            &(),
        )
        .err()
        .expect("inconsistent architecture entered backend construction");
        assert!(error.contains(expected), "{error}");
        assert_eq!(counters.snapshot(), ReplicatedSessionCounts::default());
    }
}

#[test]
fn replicated_text_identity_mismatch_fails_before_backend_work() {
    let counters = ReplicatedSessionCounters::default();
    let selected_architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: false,
        unit_offset: 0,
        invocation_count: 1,
    };
    let selected =
        selected_reference_text(&selected_architecture, LayerWeightResidency::FullyResident);
    let expected_identity = selected.requirements().architecture_identity().to_owned();
    let constructed_architecture = OrdinaryTextFixture {
        static_modules: FakeOperator,
        trace: Vec::new(),
        counters: counters.clone(),
        inconsistent_transport: false,
        inconsistent_identity: true,
        unit_offset: 0,
        invocation_count: 1,
    };
    let error = prepare_replicated_text_contract::<
        _,
        FakeBackend,
        DeviceState<FakeBackend, FakeLayerState>,
    >(
        &constructed_architecture,
        None,
        selected,
        &expected_identity,
        &(),
    )
    .err()
    .expect("inconsistent identity entered backend construction");
    assert!(error.contains("prompt-cache identity differs from selection"));
    assert_eq!(counters.snapshot(), ReplicatedSessionCounts::default());
}

#[test]
fn replicated_text_selection_denies_each_required_mechanism_before_backend_work() {
    for (denied, expected) in [
        (
            DeniedReferenceMechanism::Storage,
            "weight residency Resident",
        ),
        (DeniedReferenceMechanism::State, "state component"),
        (DeniedReferenceMechanism::Observation, "observation"),
        (
            DeniedReferenceMechanism::Persistence,
            "prompt-cache persistence",
        ),
        (
            DeniedReferenceMechanism::Completion,
            "exact completion ownership",
        ),
    ] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let error = try_select_reference_text(
            &architecture,
            LayerWeightResidency::FullyResident,
            Some(denied),
        )
        .expect_err("missing mechanism was selected");
        assert!(
            error.issues().iter().any(|issue| issue.contains(expected)),
            "{denied:?}: {error}"
        );
        assert_eq!(counters.snapshot(), ReplicatedSessionCounts::default());
    }
}

impl Parameterized<FakeTensor> for FakeUnit {
    fn visit_parameters<'a, V>(&'a self, _visitor: &mut V)
    where
        V: ParameterVisitor<'a, FakeTensor>,
    {
    }

    fn visit_parameters_mut<'a, V>(&'a mut self, _visitor: &mut V)
    where
        V: ParameterVisitorMut<'a, FakeTensor>,
    {
    }

    fn set_trainable(&mut self, _trainable: bool) {}
}

struct GroupedFixture {
    serial: bool,
    storage: Option<oi_kit_inference_runtime::ExecutionUnitAddressMap>,
    static_modules: FakeOperator,
    trace: Vec<(usize, usize)>,
}

thread_local! {
    static COMPOSITE_FORWARD_RESOURCE: RefCell<Option<Rc<Cell<bool>>>> = const { RefCell::new(None) };
}

#[derive(Debug, Default)]
struct GroupedForwardContext {
    trace: Vec<(usize, usize)>,
    dropped: Option<Rc<Cell<bool>>>,
}

impl PartialEq for GroupedForwardContext {
    fn eq(&self, other: &Self) -> bool {
        self.trace == other.trace
    }
}

impl Eq for GroupedForwardContext {}

impl GroupedForwardContext {
    fn new(trace: Vec<(usize, usize)>) -> Self {
        let dropped = COMPOSITE_FORWARD_RESOURCE.with(|resource| resource.borrow().clone());
        if let Some(dropped) = &dropped {
            dropped.set(false);
        }
        Self { trace, dropped }
    }

    fn push(&mut self, value: (usize, usize)) {
        self.trace.push(value);
    }
}

impl PartialEq<Vec<(usize, usize)>> for GroupedForwardContext {
    fn eq(&self, other: &Vec<(usize, usize)>) -> bool {
        &self.trace == other
    }
}

impl Drop for GroupedForwardContext {
    fn drop(&mut self) {
        if let Some(dropped) = &self.dropped {
            dropped.set(true);
        }
    }
}

impl ArchitectureParameters<FakeBackend> for GroupedFixture {
    type DefinitionError = Error;

    fn state_layout(&self) -> Result<StateLayout, Self::DefinitionError> {
        let policies = (0..4)
            .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
            .collect();
        StateLayout::new(LayerSchedule::new(4, policies).unwrap()).map_err(Error::backend)
    }

    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Self::DefinitionError> {
        oi_kit_inference_runtime::ModelStateIdentity::new(
            "fixture",
            "fixture",
            "fixture",
            4,
            state.global_layer_offset(),
            0,
            topology,
        )
        .map_err(Error::backend)
    }

    fn parameter_description(
        &self,
        _: &(),
    ) -> Result<ArchitectureParameterDescription, Self::DefinitionError> {
        let graph = <Self as LayeredArchitecture<
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >>::execution_graph(self)?;
        let layout = ExecutionUnitLayout::new(&graph, [1, 1, 2]).map_err(Error::backend)?;
        ArchitectureParameterDescription::new(&graph, &layout, [], []).map_err(Error::backend)
    }

    fn visit_static_parameters<V>(&self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitor<FakeBackend>,
    {
        visitor.visit("embedding", &self.static_modules)
    }

    fn visit_static_parameters_mut<V>(&mut self, visitor: &mut V) -> Result<(), V::Error>
    where
        V: StaticParameterVisitorMut<FakeBackend>,
    {
        visitor.visit_mut("embedding", &mut self.static_modules)
    }
}

impl LayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>> for GroupedFixture {
    type Input<'a> = Option<&'a PreparedModelInput<FakeTensor>>;
    type StaticModules = FakeOperator;
    type Unit = FakeUnit;
    type ForwardContext = GroupedForwardContext;
    type RetainedContextValues<'a> = std::iter::Empty<&'a FakeTensor>;
    type Error = Error;

    fn group_transport(&self, group: usize) -> ArchitectureGroupTransport {
        match group {
            0 => ArchitectureGroupTransport {
                placement: ArchitectureGroupPlacement::Pipeline,
                kind: ArchitectureGroupKind::VisionEncoder,
                first_owner_static_roles: vec!["embedding".into()],
                last_owner_static_roles: Vec::new(),
                merge_destination: ArchitectureMergeDestination::FirstPipelineOwner,
                parallel_subgroup: None,
                request_optional: false,
            },
            1 => ArchitectureGroupTransport {
                placement: ArchitectureGroupPlacement::Pipeline,
                kind: ArchitectureGroupKind::AudioEncoder,
                first_owner_static_roles: Vec::new(),
                last_owner_static_roles: Vec::new(),
                merge_destination: ArchitectureMergeDestination::FirstPipelineOwner,
                parallel_subgroup: None,
                request_optional: false,
            },
            _ => ArchitectureGroupTransport {
                placement: ArchitectureGroupPlacement::Pipeline,
                kind: ArchitectureGroupKind::Decoder,
                first_owner_static_roles: Vec::new(),
                last_owner_static_roles: Vec::new(),
                merge_destination: ArchitectureMergeDestination::LastOwner,
                parallel_subgroup: None,
                request_optional: false,
            },
        }
    }

    fn primary_execution_group(&self) -> &str {
        "text"
    }

    fn state_partition_plan(
        &self,
        _: &StateLayout,
    ) -> oi_kit_inference_runtime::ArchitectureStatePartitionPlan {
        oi_kit_inference_runtime::ArchitectureStatePartitionPlan::new([
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::group_units(2, 0..2),
            oi_kit_inference_runtime::ArchitectureStatePartitionRule::output_owner(2..4),
        ])
    }

    fn execution_graph(&self) -> Result<ExecutionGraph, Self::Error> {
        ExecutionGraph::new(
            if self.serial {
                vec![
                    ExecutionGroupSpec::root("vision"),
                    ExecutionGroupSpec::with_dependencies("audio", ["vision"]),
                    ExecutionGroupSpec::with_dependencies("text", ["audio"]),
                ]
            } else {
                vec![
                    ExecutionGroupSpec::root("vision"),
                    ExecutionGroupSpec::root("audio"),
                    ExecutionGroupSpec::with_dependencies("text", ["vision", "audio"]),
                ]
            },
            "text",
        )
        .map_err(Error::backend)
    }

    fn execution_unit_storage_map(
        &self,
    ) -> Result<
        oi_kit_inference_runtime::ExecutionUnitAddressMap,
        oi_kit_inference_runtime::ArchitectureExecutionLayoutError<Error>,
    > {
        if let Some(storage) = &self.storage {
            return Ok(storage.clone());
        }
        let layout = self.execution_unit_layout()?;
        Ok(oi_kit_inference_runtime::ExecutionUnitAddressMap::new(
            &layout,
            (0..layout.len()).map(|ordinal| {
                let address = layout.address(ordinal).unwrap();
                (address, address)
            }),
        )
        .unwrap())
    }

    fn group_unit_count(&self, group: usize) -> Result<usize, Self::Error> {
        [1, 1, 2]
            .get(group)
            .copied()
            .ok_or_else(|| Error::backend(format!("unknown fixture group {group}")))
    }

    fn unit_path(&self, group: usize, index: usize) -> Result<String, Self::Error> {
        Ok(format!("group.{group}.unit.{index}"))
    }

    fn group_input_observation_path(&self, group: usize) -> Result<Option<String>, Self::Error> {
        Ok((group == 2)
            .then(|| oi_kit_inference_core::MODALITY_MERGE_OUTPUT_OBSERVATION_PATH.to_owned()))
    }

    fn group_output_observation_path(&self, group: usize) -> Result<Option<String>, Self::Error> {
        Ok(match group {
            0 => Some(oi_kit_inference_core::VISION_PROJECTOR_OUTPUT_OBSERVATION_PATH.to_owned()),
            1 => Some(oi_kit_inference_core::AUDIO_PROJECTOR_OUTPUT_OBSERVATION_PATH.to_owned()),
            _ => None,
        })
    }

    fn static_modules(&self) -> &Self::StaticModules {
        &self.static_modules
    }

    fn static_modules_mut(&mut self) -> &mut Self::StaticModules {
        &mut self.static_modules
    }

    fn build_unit(&self, group: usize, index: usize, _: &()) -> Result<Self::Unit, Self::Error> {
        Ok(FakeUnit {
            marker: i32::try_from(group * 10 + index).unwrap(),
        })
    }

    fn begin_forward<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        let hidden = match input {
            None => FakeTensor(vec![0]),
            Some(input) => {
                let expected = [
                    InputModality::Text,
                    InputModality::Image,
                    InputModality::Audio,
                ];
                if input.len() != expected.len()
                    || input
                        .parts()
                        .iter()
                        .zip(expected)
                        .any(|(part, modality)| part.modality() != modality)
                {
                    return Err(Error::backend(
                        "composite fixture requires ordered text, image, and audio parts",
                    ));
                }
                FakeTensor(
                    input
                        .parts()
                        .iter()
                        .map(|part| {
                            part.payload()
                                .value()
                                .0
                                .first()
                                .copied()
                                .ok_or_else(|| Error::backend("composite payload is empty"))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
        };
        Ok(LayeredForwardState {
            hidden,
            context: GroupedForwardContext::new(Vec::new()),
        })
    }

    fn begin_execution_group(
        &mut self,
        group: usize,
        initial: &FakeTensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, FakeTensor>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        if self.serial {
            return if group == 0 && dependencies.is_empty() {
                Ok(FakeTensor(vec![10]))
            } else if dependencies.len() == 1 {
                Ok(dependencies.only().expect("one dependency").clone())
            } else {
                Err(Error::backend("invalid serial dependency inputs"))
            };
        }
        if initial.0.len() == 3 {
            return match group {
                0 if dependencies.is_empty() => Ok(FakeTensor(vec![initial.0[1]])),
                1 if dependencies.is_empty() => Ok(FakeTensor(vec![initial.0[2]])),
                2 if dependencies.len() == 2 => Ok(FakeTensor(vec![
                    initial.0[0]
                        + dependencies.get(0).unwrap().0[0]
                        + dependencies.get(1).unwrap().0[0],
                ])),
                _ => Err(Error::backend("invalid composite dependency inputs")),
            };
        }
        match group {
            0 if dependencies.is_empty() => Ok(FakeTensor(vec![10])),
            1 if dependencies.is_empty() => Ok(FakeTensor(vec![20])),
            2 if dependencies
                .values()
                .eq([&FakeTensor(vec![10, 0]), &FakeTensor(vec![20, 10])]) =>
            {
                Ok(FakeTensor(vec![30]))
            }
            _ => Err(Error::backend("invalid fixture dependency inputs")),
        }
    }

    fn forward_unit(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &mut Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.trace.push((group, index));
        if group == 2 && state.as_ref().len() >= 4 {
            state.as_mut()[2 + index].0 += 1;
        }
        let mut output = hidden.clone();
        output.0.push(unit.marker);
        Ok(output)
    }

    fn finish_forward(
        &mut self,
        hidden: &FakeTensor,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &Self::ForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        Ok(hidden.clone())
    }

    fn retained_context_values<'a>(
        &'a self,
        _: &'a Self::ForwardContext,
        _: usize,
        _: usize,
    ) -> Self::RetainedContextValues<'a> {
        std::iter::empty()
    }
}

impl ParallelLayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for GroupedFixture
{
    fn begin_forward_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.begin_forward(input, state, context)
    }

    fn forward_unit_parallel(
        &mut self,
        group: usize,
        index: usize,
        unit: &mut Self::Unit,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &mut Self::ForwardContext,
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.forward_unit(group, index, unit, hidden, state, forward, context)
    }

    fn finish_forward_parallel(
        &mut self,
        hidden: &FakeTensor,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &Self::ForwardContext,
        _: &(),
        context: &(),
    ) -> Result<FakeTensor, Self::Error> {
        self.finish_forward(hidden, state, forward, context)
    }
}

impl PartitionedLayeredArchitecture<FakeBackend, DeviceState<FakeBackend, FakeLayerState>>
    for GroupedFixture
{
    type Boundary = NoAuxiliaryBoundarySchema;

    fn boundary_schema(&self) -> Result<Self::Boundary, Self::Error> {
        Ok(NoAuxiliaryBoundarySchema::new(8))
    }

    fn begin_partition<'a>(
        &mut self,
        input: LayeredPartitionInput<'a, FakeTensor, NoAuxiliaryBoundary>,
        _: Option<&FakeTensor>,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        expected: &StateLayout,
        first_state_ordinal: usize,
        _: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        assert!(!expected.is_empty());
        let hidden = match input {
            LayeredPartitionInput::Tokens(tokens) => tokens.clone(),
            LayeredPartitionInput::Hidden { hidden, .. } => hidden,
        };
        Ok(LayeredForwardState {
            hidden,
            context: GroupedForwardContext::new(vec![(usize::MAX, first_state_ordinal)]),
        })
    }

    fn begin_partition_parallel<'a>(
        &mut self,
        input: LayeredPartitionInput<'a, FakeTensor, NoAuxiliaryBoundary>,
        mask: Option<&FakeTensor>,
        state: &mut DeviceState<FakeBackend, FakeLayerState>,
        expected: &StateLayout,
        first_state_ordinal: usize,
        _: &(),
        context: &(),
    ) -> Result<LayeredForwardState<FakeTensor, Self::ForwardContext>, Self::Error> {
        self.begin_partition(input, mask, state, expected, first_state_ordinal, context)
    }

    fn enter_partition_group(
        &mut self,
        group: usize,
        initial: &FakeTensor,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        forward: &mut Self::ForwardContext,
        _: Option<&()>,
        _: &(),
    ) -> Result<FakeTensor, Self::Error> {
        forward.push((group, usize::MAX));
        Ok(initial.clone())
    }

    fn finish_partition(
        &mut self,
        hidden: &FakeTensor,
        _: &mut DeviceState<FakeBackend, FakeLayerState>,
        _: &Self::ForwardContext,
        owns_output: bool,
        _: Option<&()>,
        _: &(),
    ) -> Result<LayeredPartitionOutput<FakeTensor, NoAuxiliaryBoundary>, Self::Error> {
        Ok(if owns_output {
            LayeredPartitionOutput::Final {
                output: hidden.clone(),
                retained: None,
            }
        } else {
            LayeredPartitionOutput::Boundary {
                hidden: hidden.clone(),
                auxiliary: NoAuxiliaryBoundary,
            }
        })
    }
}

#[test]
fn partition_extension_uses_stable_groups_ownership_and_boundary_schema() {
    type FixtureState = DeviceState<FakeBackend, FakeLayerState>;

    let mut architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let parameters = architecture
        .parameter_description(&())
        .expect("fixture parameter description");
    let partitions = [
        ArchitecturePartition::<(), NoAuxiliaryBoundarySchema>::from_architecture::<
            FakeBackend,
            FixtureState,
            _,
            _,
        >(
            &architecture,
            [("text", 0..1)],
            PartitionOwnership::new(true, false, ["embedding"]).unwrap(),
            (),
            NoAuxiliaryBoundarySchema::new(8),
            &parameters,
        ),
        ArchitecturePartition::<(), NoAuxiliaryBoundarySchema>::from_architecture::<
            FakeBackend,
            FixtureState,
            _,
            _,
        >(
            &architecture,
            [("text", 1..2)],
            PartitionOwnership::new(false, true, std::iter::empty::<String>()).unwrap(),
            (),
            NoAuxiliaryBoundarySchema::new(8),
            &parameters,
        ),
    ]
    .map(|partition| partition.expect("partition derives its canonical graph"));
    for partition in &partitions {
        partition
            .validate_architecture::<FakeBackend, FixtureState, _>(&architecture)
            .expect("derived partition revalidates");
    }
    let drivers = [
        LayeredPartitionDriver::new(&partitions[0], 2, 0..1).unwrap(),
        LayeredPartitionDriver::new(&partitions[1], 2, 1..2).unwrap(),
    ];
    assert_eq!(drivers[0].state_layout().len(), 1);
    assert_eq!(drivers[1].state_layout().len(), 3);
    let schema = oi_kit_inference_runtime::ArchitectureBoundary::wire_schema(
        partitions[0].boundary_schema(),
    )
    .unwrap()
    .resolve(1, 1)
    .unwrap();
    assert_eq!(schema.primary().shape(), [1, 1, 8]);
    assert_eq!(
        schema.primary().dtype(),
        oi_kit_inference_core::communication::BoundaryTensorDtype::Activation
    );

    let mut states = drivers.each_ref().map(|driver| {
        DeviceState::<FakeBackend, FakeLayerState>::create(
            driver.state_layout().clone(),
            |layer, _| Ok::<_, Infallible>(FakeLayerState(layer as i32)),
        )
        .unwrap()
    });
    let token = FakeTensor(vec![7]);
    let first_input = drivers[0]
        .input(LayeredPartitionInput::<FakeTensor, NoAuxiliaryBoundary>::Tokens(&token))
        .unwrap();
    let mut first = drivers[0]
        .begin::<FakeBackend, _, _>(
            &mut architecture,
            first_input,
            None,
            &mut states[0],
            None,
            &(),
        )
        .unwrap();
    for index in drivers[0].range() {
        let mut unit = architecture.build_unit(2, index, &()).unwrap();
        first.hidden = architecture
            .forward_unit(
                2,
                index,
                &mut unit,
                &first.hidden,
                &mut states[0],
                &mut first.context,
                &(),
            )
            .unwrap();
    }
    let LayeredPartitionOutput::Boundary {
        hidden: first_boundary,
        auxiliary,
    } = drivers[0]
        .finish::<FakeBackend, _, _>(
            &mut architecture,
            &first.hidden,
            &mut states[0],
            &mut first.context,
            None,
            &(),
        )
        .unwrap()
    else {
        panic!("non-output partition must produce a boundary")
    };
    let trace = Rc::new(RefCell::new(Vec::new()));
    let groups = [0, 1].map(|local_rank| PartitionCollectiveGroup {
        members: vec![0, 1],
        local_rank,
        trace: Rc::clone(&trace),
    });
    let first_exchange = drivers[0]
        .exchange_boundary::<PartitionCollectiveBackend>(first_boundary, &groups[0], &())
        .unwrap();
    let second_input = drivers[1]
        .input(LayeredPartitionInput::Hidden {
            hidden: first_exchange,
            auxiliary,
        })
        .unwrap();
    let mut second = drivers[1]
        .begin::<FakeBackend, _, _>(
            &mut architecture,
            second_input,
            None,
            &mut states[1],
            None,
            &(),
        )
        .unwrap();
    assert_eq!(
        second.context,
        vec![(usize::MAX, 0), (2, usize::MAX)],
        "a nonzero global unit range must address its rank-local state from ordinal zero"
    );
    for index in drivers[1].range() {
        let mut unit = architecture.build_unit(2, index, &()).unwrap();
        second.hidden = architecture
            .forward_unit(
                2,
                index,
                &mut unit,
                &second.hidden,
                &mut states[1],
                &mut second.context,
                &(),
            )
            .unwrap();
    }
    let LayeredPartitionOutput::Final { output: merged, .. } = drivers[1]
        .finish::<FakeBackend, _, _>(
            &mut architecture,
            &second.hidden,
            &mut states[1],
            &mut second.context,
            None,
            &(),
        )
        .unwrap()
    else {
        panic!("output partition must produce logits")
    };

    assert_eq!(merged, FakeTensor(vec![7, 20, 21]));
    assert_eq!(
        *trace.borrow(),
        [PartitionCollectiveCall {
            local_rank: 0,
            members: vec![0, 1],
            value: vec![7, 20],
        },]
    );
    assert_eq!(architecture.trace, [(2, 0), (2, 1)]);
    assert!(partitions[0].ownership().owns_input());
    assert!(partitions[1].ownership().owns_output());
}

#[test]
fn neutral_layerwise_runtime_executes_dependency_groups_in_stable_order() {
    FORK_COUNT.set(0);
    SUBMIT_COUNT.set(0);
    ORDER_COUNT.set(0);
    let policies = (0..4)
        .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
        .collect();
    let layout = StateLayout::new(LayerSchedule::new(4, policies).unwrap()).unwrap();
    let mut state = DeviceState::<FakeBackend, FakeLayerState>::create(layout, |_, _| {
        Ok::<_, Infallible>(FakeLayerState(0))
    })
    .unwrap();
    let architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let units = [0, 10, 20, 21]
        .into_iter()
        .map(|marker| FakeUnit { marker })
        .collect();
    let mut runtime =
        LayerwiseRuntime::<_, FakeBackend, _, _>::new(architecture, RecordingPolicy::new(units));

    let (output, context_trace) = runtime
        .forward_with_context_hook(None, &mut state, &(), |group, index, context| {
            context.push((group, index));
            Ok(())
        })
        .unwrap();

    assert_eq!(output, FakeTensor(vec![30, 20, 21]));
    assert_eq!(
        runtime.architecture().trace,
        vec![(0, 0), (1, 0), (2, 0), (2, 1)]
    );
    assert_eq!(context_trace, runtime.architecture().trace);
    assert_eq!(
        runtime.policy().addresses,
        vec![(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 2, 1)]
    );
    assert_eq!(FORK_COUNT.get(), 1);
    assert_eq!(SUBMIT_COUNT.get(), 4);
    assert_eq!(ORDER_COUNT.get(), 5);

    let repeated = runtime.forward(None, &mut state, &()).unwrap();
    assert_eq!(repeated, FakeTensor(vec![30, 20, 21]));
    assert_eq!(
        FORK_COUNT.get(),
        1,
        "one runtime must retain its graph executors across decode steps"
    );
    assert_eq!(SUBMIT_COUNT.get(), 8);
    assert_eq!(ORDER_COUNT.get(), 10);
}

#[test]
fn resident_serial_groups_preserve_values_and_state_without_intermediate_submissions() {
    let run = |deferred, serial| {
        FORK_COUNT.set(0);
        SUBMIT_COUNT.set(0);
        ORDER_COUNT.set(0);
        let policies = (0..4)
            .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
            .collect();
        let layout = StateLayout::new(LayerSchedule::new(4, policies).unwrap()).unwrap();
        let mut state = DeviceState::<FakeBackend, FakeLayerState>::create(layout, |_, _| {
            Ok::<_, Infallible>(FakeLayerState(0))
        })
        .unwrap();
        let units = [0, 10, 20, 21]
            .into_iter()
            .map(|marker| FakeUnit { marker })
            .collect();
        let architecture = GroupedFixture {
            storage: None,
            serial,
            static_modules: FakeOperator,
            trace: Vec::new(),
        };
        let (first, second, trace) = if deferred {
            let mut runtime = LayerwiseRuntime::<_, FakeBackend, _, _>::new(
                architecture,
                oi_kit_inference_runtime::ResidentUnitWindow::new(units),
            );
            let first = runtime.forward(None, &mut state, &()).unwrap();
            let second = runtime.forward(None, &mut state, &()).unwrap();
            (first, second, runtime.architecture().trace.clone())
        } else {
            let mut runtime = LayerwiseRuntime::<_, FakeBackend, _, _>::new(
                architecture,
                RecordingPolicy::new(units),
            );
            let first = runtime.forward(None, &mut state, &()).unwrap();
            let second = runtime.forward(None, &mut state, &()).unwrap();
            (first, second, runtime.architecture().trace.clone())
        };
        (
            first,
            second,
            trace,
            state
                .as_ref()
                .iter()
                .map(|layer| layer.0)
                .collect::<Vec<_>>(),
            (FORK_COUNT.get(), SUBMIT_COUNT.get(), ORDER_COUNT.get()),
        )
    };
    let ordinary = run(false, true);
    let deferred = run(true, true);
    assert_eq!(ordinary.0, FakeTensor(vec![10, 0, 10, 20, 21]));
    assert_eq!(deferred.0, ordinary.0);
    assert_eq!(deferred.1, ordinary.1);
    assert_eq!(deferred.2, ordinary.2);
    assert_eq!(ordinary.3, vec![0, 0, 2, 2]);
    assert_eq!(deferred.3, ordinary.3);
    assert_eq!(ordinary.4, (1, 8, 8));
    assert_eq!(deferred.4, (0, 0, 0));
    let branched = run(true, false);
    assert_eq!(branched.0, FakeTensor(vec![30, 20, 21]));
    assert_eq!(branched.3, vec![0, 0, 2, 2]);
    assert_eq!(branched.4, (1, 8, 10));
}

fn prepared_composite_input(image: i32) -> PreparedModelInput<FakeTensor> {
    PreparedModelInput::new(
        vec![
            PreparedInputPart::new(
                InputModality::Text,
                PreparedInputPayload::TokenIds(FakeTensor(vec![7])),
                [],
            )
            .unwrap(),
            PreparedInputPart::new(
                InputModality::Image,
                PreparedInputPayload::Tensor(FakeTensor(vec![image])),
                [],
            )
            .unwrap(),
            PreparedInputPart::new(
                InputModality::Audio,
                PreparedInputPayload::Tensor(FakeTensor(vec![5])),
                [],
            )
            .unwrap(),
        ],
        |value| InputTensorIdentity::new(TensorDtype::I32, vec![value.0.len()]),
    )
    .unwrap()
}

fn composite_content_fingerprint(image: u8) -> String {
    oi_kit_inference_core::MultimodalRequest::new(vec![
        oi_kit_inference_core::MultimodalSegment::TokenIds(vec![7]),
        oi_kit_inference_core::MultimodalSegment::Media(oi_kit_inference_core::Media::Image(
            oi_kit_inference_core::RgbImage::new(vec![image; 3], 1, 1).unwrap(),
        )),
        oi_kit_inference_core::MultimodalSegment::Media(oi_kit_inference_core::Media::Audio(
            oi_kit_inference_core::Audio::new(vec![0.5], 16_000).unwrap(),
        )),
    ])
    .unwrap()
    .tokenize::<std::convert::Infallible>(|_| unreachable!())
    .unwrap()
    .semantic_content_fingerprint()
}

fn selected_reference_composite(
    architecture: &GroupedFixture,
    residency: LayerWeightResidency,
) -> oi_kit_inference_runtime::SelectedReplicatedTextRealization {
    let graph = architecture.execution_graph().unwrap();
    let units = ExecutionUnitLayout::new(&graph, [1, 1, 2]).unwrap();
    let state_layout = architecture.state_layout().unwrap();
    let requirements = ReplicatedTextRequirements::new(
        "composite-fixture",
        NeuralOperatorCapabilities::NONE,
        graph,
        units,
        (0..3)
            .map(|group| architecture.group_transport(group))
            .collect::<Vec<_>>(),
        state_layout.clone(),
        ReplicatedTextStateAccess::KeyValue,
        Vec::new(),
    )
    .unwrap()
    .with_floating_state_source(oi_kit_inference_core::checkpoint::TensorDtype::F32);
    let state = StateMechanismCapabilities::new(
        state_layout
            .layers()
            .iter()
            .enumerate()
            .flat_map(|(layer, policy)| {
                policy.components().into_iter().map(move |component| {
                    StateComponentMechanism::new(
                        layer,
                        component,
                        Some(StateComponentPlacement::Device),
                        Some(StateComponentPlacement::Paged),
                    )
                })
            })
            .collect::<Vec<_>>(),
    )
    .with_floating_state_dtype(
        oi_kit_inference_core::checkpoint::TensorDtype::F32,
        oi_kit_inference_runtime::StateStorageDtype::F32,
    )
    .with_transactions(true, true)
    .with_reset(true)
    .with_prompt_cache(true);
    let capabilities = BackendMechanismCapabilities::new(
        NeuralOperatorCapabilities::NONE,
        Vec::new(),
        vec![
            WeightResidencyMechanism::Resident,
            WeightResidencyMechanism::Windowed,
        ],
        state,
    )
    .with_prompt_cache(true)
    .with_exact_completion(true);
    let request = ReplicatedTextSelectionRequest::new(residency, reference_cache_policy())
        .with_prompt_cache(true)
        .with_exact_completion(true);
    select_replicated_text_realization(&requirements, &request, &capabilities).unwrap()
}

struct CompositeCausalObserver {
    values: Vec<(String, FakeTensor)>,
    replace_vision: bool,
    fail_path: Option<&'static str>,
}

impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> for CompositeCausalObserver {
    fn observe(&mut self, path: &str, value: &FakeTensor) -> Result<(), Error> {
        self.values.push((path.to_owned(), value.clone()));
        if self.fail_path == Some(path) {
            return Err(Error::backend("composite observer failure"));
        }
        Ok(())
    }

    fn intervene(&mut self, path: &str, _: &FakeTensor) -> Result<Option<FakeTensor>, Error> {
        Ok((self.replace_vision
            && path == oi_kit_inference_core::VISION_PROJECTOR_OUTPUT_OBSERVATION_PATH)
            .then(|| FakeTensor(vec![30, 0])))
    }
}

impl CompositeCausalObserver {
    fn value(&self, path: &str) -> &FakeTensor {
        &self
            .values
            .iter()
            .find(|(candidate, _)| candidate == path)
            .unwrap_or_else(|| panic!("missing composite observation {path}"))
            .1
    }
}

#[test]
fn production_composite_input_reuses_the_shared_session_lifecycle() {
    for residency in [
        LayerWeightResidency::FullyResident,
        LayerWeightResidency::LayerwiseHost(Default::default()),
    ] {
        let architecture = GroupedFixture {
            storage: None,
            serial: false,
            static_modules: FakeOperator,
            trace: Vec::new(),
        };
        let selected = selected_reference_composite(&architecture, residency);
        let contract = prepare_layered_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(
            &architecture,
            None,
            selected,
            "fixture",
            oi_kit_inference_runtime::ReplicatedTextOutputSelection::LastSequencePosition,
            &(),
        )
        .unwrap();
        let prompt_model_identity = contract.prompt_cache_identity().clone();
        let counters = ReplicatedSessionCounters::default();
        let completions = Rc::new(RefCell::new(Vec::new()));
        let fail_completion = Rc::new(Cell::new(false));
        let mechanisms = ReferenceTextMechanisms {
            tasks: Rc::new(RefCell::new(Vec::new())),
            completions: Rc::clone(&completions),
            counters: counters.clone(),
            fail_completion: Rc::clone(&fail_completion),
            fail_checkpoint: false,
            fail_construction_report: false,
            prepared_partition: None,
            prompt_cache: true,
        };
        let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
            architecture,
            None,
            contract,
            mechanisms,
            Default::default(),
            &(),
        )
        .unwrap();

        let resource_dropped = Rc::new(Cell::new(true));
        COMPOSITE_FORWARD_RESOURCE
            .with(|resource| *resource.borrow_mut() = Some(Rc::clone(&resource_dropped)));
        let prepared = prepared_composite_input(3);
        let input_identity = oi_kit_inference_runtime::PreparedInputCacheIdentity::new(
            prepared.identity().clone(),
            composite_content_fingerprint(3),
        )
        .unwrap();
        assert_eq!(
            session
                .prefill_input_with_cache_identity(Some(&prepared), input_identity.clone(), &(),)
                .unwrap(),
            FakeTensor(vec![21])
        );
        assert!(resource_dropped.get());
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 1, 1]);
        assert_eq!(
            session.committed_prompt_input_identity(),
            Some(&input_identity)
        );

        let checkpoint = session.checkpoint_complete(&()).unwrap();
        let decode = prepared_composite_input(4);
        let mut baseline_observer = CompositeCausalObserver {
            values: Vec::new(),
            replace_vision: false,
            fail_path: None,
        };
        session
            .decode_input_with_observer(Some(&decode), &(), &mut baseline_observer)
            .unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 2, 2]);
        session.rollback_complete(checkpoint, &()).unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 1, 1]);
        assert_eq!(
            session.committed_prompt_input_identity(),
            Some(&input_identity)
        );

        let checkpoint = session.checkpoint_complete(&()).unwrap();
        let mut causal_observer = CompositeCausalObserver {
            values: Vec::new(),
            replace_vision: true,
            fail_path: None,
        };
        session
            .decode_input_with_observer(Some(&decode), &(), &mut causal_observer)
            .unwrap();
        assert_eq!(
            baseline_observer.value(oi_kit_inference_core::MODALITY_MERGE_OUTPUT_OBSERVATION_PATH),
            &FakeTensor(vec![16])
        );
        assert_eq!(
            causal_observer.value(oi_kit_inference_core::MODALITY_MERGE_OUTPUT_OBSERVATION_PATH),
            &FakeTensor(vec![42])
        );
        assert_eq!(
            causal_observer.value("group.2.unit.0.input"),
            &FakeTensor(vec![42])
        );
        session.rollback_complete(checkpoint, &()).unwrap();

        let descriptor = oi_kit_inference_core::cache::PromptCacheDescriptor::from_model_identity(
            prompt_model_identity,
            "fixture-checkpoint",
            input_identity.prefix_content_fingerprint(),
            1,
        )
        .unwrap();
        let different_media = oi_kit_inference_runtime::PreparedInputCacheIdentity::new(
            prepared_composite_input(99).identity().clone(),
            composite_content_fingerprint(99),
        )
        .unwrap();
        let before_identity_mismatch = session.report().unwrap().state_report().clone();
        let cache = oi_kit_inference_runtime::MemoryPromptCacheStore::new(1 << 20);
        let mismatch = session
            .save_prompt_cache_for_input(
                &cache,
                descriptor.clone(),
                &[7],
                &oi_kit_inference_core::cache::PromptCacheOptions::default(),
                &different_media,
                &(),
            )
            .unwrap_err();
        assert!(mismatch
            .to_string()
            .contains("content identity differs from the prepared input"));
        assert_eq!(
            session.report().unwrap().state_report(),
            &before_identity_mismatch
        );

        session
            .save_prompt_cache_for_input(
                &cache,
                descriptor.clone(),
                &[7],
                &oi_kit_inference_core::cache::PromptCacheOptions::default(),
                &input_identity,
                &(),
            )
            .unwrap();
        session.reset(&()).unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 0, 0]);
        session
            .load_prompt_cache_for_input(&cache, &descriptor, &[7], input_identity.clone(), &())
            .unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 1, 1]);
        assert_eq!(
            session.committed_prompt_input_identity(),
            Some(&input_identity)
        );

        let mut failing_observer = CompositeCausalObserver {
            values: Vec::new(),
            replace_vision: false,
            fail_path: Some("group.2.unit.0.output"),
        };
        assert!(session
            .decode_input_with_observer(Some(&decode), &(), &mut failing_observer)
            .is_err());
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 1, 1]);

        fail_completion.set(true);
        assert!(session.decode_input(Some(&decode), &()).is_err());
        fail_completion.set(false);
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 1, 1]);
        assert_eq!(
            session.committed_prompt_input_identity(),
            Some(&input_identity)
        );

        session.reset(&()).unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[0, 0, 0, 0]);
        assert!(session.committed_prompt_input_identity().is_none());
        assert_eq!(completions.borrow().len(), counters.snapshot().publications);
        assert_eq!(
            counters.snapshot().completion_attempts,
            counters.snapshot().publications + 1
        );
        COMPOSITE_FORWARD_RESOURCE.with(|resource| resource.borrow_mut().take());
    }
}

#[test]
fn composite_prepared_parts_drive_dependency_group_output() {
    let architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let mut runtime =
        ResidentRuntime::<_, FakeBackend, DeviceState<_, _>>::new(architecture, &()).unwrap();
    let mut state = fixture_state();
    let first = prepared_composite_input(3);
    let first_output = runtime.forward(Some(&first), &mut state, &()).unwrap();
    assert_eq!(first_output, FakeTensor(vec![15, 20, 21]));
    assert_eq!(
        runtime.architecture().trace,
        [(0, 0), (1, 0), (2, 0), (2, 1)]
    );

    runtime.architecture_mut().trace.clear();
    let changed_media = prepared_composite_input(11);
    let changed_output = runtime
        .forward(Some(&changed_media), &mut state, &())
        .unwrap();
    assert_eq!(changed_output, FakeTensor(vec![23, 20, 21]));
    assert_ne!(first_output, changed_output);
    assert_eq!(
        first.parts()[0].payload().value(),
        changed_media.parts()[0].payload().value(),
        "text input remains fixed while media changes"
    );
    assert_eq!(
        runtime.architecture().trace,
        [(0, 0), (1, 0), (2, 0), (2, 1)]
    );

    // Logical text invocations use one physical owner and independent state slots.
    let logical = runtime.architecture().execution_unit_layout().unwrap();
    let storage = logical
        .select([
            logical.address(0).unwrap(),
            logical.address(1).unwrap(),
            logical.address(3).unwrap(),
        ])
        .unwrap();
    let map = oi_kit_inference_runtime::ExecutionUnitAddressMap::new(
        &storage,
        (0..logical.len()).map(|ordinal| {
            let address = logical.address(ordinal).unwrap();
            let owner = if ordinal >= 2 {
                logical.address(3).unwrap()
            } else {
                address
            };
            (address, owner)
        }),
    )
    .unwrap();
    let architecture = |map| GroupedFixture {
        serial: false,
        storage: Some(map),
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let mut shared =
        ResidentRuntime::<_, FakeBackend, DeviceState<_, _>>::new(architecture(map.clone()), &())
            .unwrap();
    let mut adopted = ResidentRuntime::<_, FakeBackend, DeviceState<_, _>>::from_units(
        architecture(map.clone()),
        vec![
            vec![FakeUnit { marker: 0 }],
            vec![FakeUnit { marker: 10 }],
            vec![FakeUnit { marker: 21 }],
        ],
    )
    .unwrap();
    let mut shared_state = fixture_state();
    let mut adopted_state = fixture_state();
    for step in 1..=3 {
        let expected = FakeTensor(vec![15, 21, 21]);
        assert_eq!(
            shared
                .forward(Some(&first), &mut shared_state, &())
                .unwrap(),
            expected
        );
        assert_eq!(
            adopted
                .forward(Some(&first), &mut adopted_state, &())
                .unwrap(),
            expected
        );
        assert_eq!(shared_state.as_ref()[2].0, step);
        assert_eq!(shared_state.as_ref()[3].0, step);
        assert_eq!(adopted_state.as_ref()[2].0, step);
        assert_eq!(adopted_state.as_ref()[3].0, step);
    }
    shared.units_mut()[2][0].marker = 9;
    assert_eq!(
        shared
            .forward(Some(&first), &mut shared_state, &())
            .unwrap(),
        FakeTensor(vec![15, 9, 9])
    );

    struct LogicalHook {
        fail: bool,
    }
    impl LayeredTraversalHook<FakeBackend, GroupedForwardContext, Error> for LogicalHook {
        fn observes_activations(&self) -> bool {
            true
        }
        fn before_unit(
            &mut self,
            group: usize,
            index: usize,
            _remaining: usize,
            _: &mut FakeTensor,
            _: &mut GroupedForwardContext,
            _: &(),
        ) -> Result<LayeredUnitAction, Error> {
            if self.fail && group == 2 && index == 1 {
                return Err(Error::backend("injected logical invocation failure"));
            }
            Ok(LayeredUnitAction::Execute)
        }
    }
    let mut hook = LogicalHook { fail: true };
    assert!(shared
        .forward_with_traversal_hook(Some(&first), &mut shared_state, &(), &mut hook)
        .is_err());
    assert_eq!(shared_state.as_ref()[2].0, 5);
    assert_eq!(shared_state.as_ref()[3].0, 4);
    hook.fail = false;
    let (output, _) = shared
        .forward_with_traversal_hook(Some(&first), &mut shared_state, &(), &mut hook)
        .unwrap();
    assert_eq!(output, FakeTensor(vec![15, 9, 9]));
    assert_eq!(shared_state.as_ref()[2].0, 6);
    assert_eq!(shared_state.as_ref()[3].0, 5);
}

#[test]
fn layerwise_runtime_aborts_active_lease_and_forward_after_observer_error() {
    let mut state = fixture_state();
    let architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let units = [0, 10, 20, 21]
        .into_iter()
        .map(|marker| FakeUnit { marker })
        .collect();
    let mut runtime =
        LayerwiseRuntime::<_, FakeBackend, _, _>::new(architecture, RecordingPolicy::new(units));

    let error = runtime
        .forward_with_context_hook(None, &mut state, &(), |_, _, _| {
            Err(Error::backend("controlled observer failure"))
        })
        .unwrap_err();
    assert!(error.to_string().contains("controlled observer failure"));
    assert_eq!(runtime.policy().aborts, 1);
    assert!(!runtime.policy().forward_active);
    assert!(runtime.policy().units.iter().all(Option::is_some));

    let output = runtime.forward(None, &mut state, &()).unwrap();
    assert_eq!(output, FakeTensor(vec![30, 20, 21]));
    assert_eq!(runtime.policy().aborts, 1);
    assert!(!runtime.policy().forward_active);
}

#[test]
fn neutral_layerwise_runtime_accepts_a_static_unit_executor() {
    let policies = (0..4)
        .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
        .collect();
    let layout = StateLayout::new(LayerSchedule::new(4, policies).unwrap()).unwrap();
    let mut state = DeviceState::<FakeBackend, FakeLayerState>::create(layout, |_, _| {
        Ok::<_, Infallible>(FakeLayerState(0))
    })
    .unwrap();
    let architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let units = [0, 10, 20, 21]
        .into_iter()
        .map(|marker| FakeUnit { marker })
        .collect();
    let mut runtime =
        LayerwiseRuntime::<_, FakeBackend, _, _>::new(architecture, RecordingPolicy::new(units));
    let mut trace = Vec::new();

    let output = runtime
        .forward_with_unit_executor(
            None,
            &mut state,
            &(),
            |_architecture, group, index, unit, hidden, _state, _forward, _context| {
                trace.push((group, index));
                let mut output = hidden.clone();
                output.0.push(unit.marker);
                Ok(output)
            },
        )
        .unwrap();

    assert_eq!(output, FakeTensor(vec![30, 20, 21]));
    assert_eq!(trace, vec![(0, 0), (1, 0), (2, 0), (2, 1)]);
    assert!(runtime.architecture().trace.is_empty());
}

#[derive(Clone)]
struct FixtureDecisionSampler(i32);

impl Sampler<FakeBackend> for FixtureDecisionSampler {
    fn sample(
        &mut self,
        logits: &FakeTensor,
        _: f32,
        random: Option<&mut i32>,
        _: &(),
    ) -> Result<FakeTensor, Error> {
        if let Some(random) = random {
            *random += 1;
        }
        let mut token = logits.clone();
        token.0.push(self.0);
        Ok(token)
    }
}

#[derive(Default)]
struct FixtureDecisionBoundary {
    accepted: Vec<(usize, LayeredTraversalPoint, FakeTensor)>,
}

impl SequentialDecisionBoundary<FakeBackend, GroupedForwardContext, Error>
    for FixtureDecisionBoundary
{
    fn prediction_at(
        &self,
        point: LayeredTraversalPoint,
        _: &GroupedForwardContext,
    ) -> Option<usize> {
        match point {
            LayeredTraversalPoint::Group { group: 0 } => Some(0),
            LayeredTraversalPoint::Unit { group: 2, index } => Some(index + 1),
            _ => None,
        }
    }

    fn logits(
        &mut self,
        _: usize,
        _: LayeredTraversalPoint,
        value: &FakeTensor,
        _: &mut GroupedForwardContext,
        _: &(),
    ) -> Result<FakeTensor, Error> {
        Ok(value.clone())
    }

    fn token_domain(
        &mut self,
        _: usize,
        _: LayeredTraversalPoint,
        _: &GroupedForwardContext,
    ) -> Result<TokenDomain, Error> {
        Ok(TokenDomain::new(10_000))
    }

    fn accept(
        &mut self,
        prediction: usize,
        point: LayeredTraversalPoint,
        token: &FakeTensor,
        forward: &mut GroupedForwardContext,
        _: &(),
    ) -> Result<(), Error> {
        let token_marker = token
            .0
            .first()
            .copied()
            .ok_or_else(|| Error::backend("fixture decision token is empty"))?;
        forward.push((
            prediction,
            usize::try_from(token_marker).map_err(|error| Error::backend(error.to_string()))?,
        ));
        self.accepted.push((prediction, point, token.clone()));
        Ok(())
    }

    fn decision_error(&mut self, error: SequentialDecisionError<Error>) -> Error {
        Error::backend(error.to_string())
    }
}

fn fixture_decision_driver() -> SequentialDecisionDriver<FakeBackend, FixtureDecisionSampler> {
    let plan = SequentialDecisionPlan::new(
        [
            PredictionDirective::Sample,
            PredictionDirective::Force(FakeTensor(vec![81])),
            PredictionDirective::Force(FakeTensor(vec![82])),
        ],
        false,
        true,
    )
    .unwrap();
    SequentialDecisionDriver::new(
        plan,
        vec![FixtureDecisionSampler(100); 3],
        vec![0.0; 3],
        Some(7),
    )
    .unwrap()
}

fn fixture_state() -> DeviceState<FakeBackend, FakeLayerState> {
    let policies = (0..4)
        .map(|_| LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap())
        .collect();
    let layout = StateLayout::new(LayerSchedule::new(4, policies).unwrap()).unwrap();
    DeviceState::create(layout, |_, _| Ok::<_, Infallible>(FakeLayerState(0))).unwrap()
}

#[test]
fn sequential_decision_driver_is_shared_by_resident_and_layerwise_traversal() {
    let resident_architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let mut resident =
        ResidentRuntime::<_, FakeBackend, DeviceState<_, _>>::new(resident_architecture, &())
            .unwrap();
    let mut resident_state = fixture_state();
    let mut resident_driver = fixture_decision_driver();
    let mut resident_boundary = FixtureDecisionBoundary::default();
    let (resident_output, resident_context) = {
        let mut hook =
            SequentialDecisionTraversal::new(&mut resident_driver, &mut resident_boundary);
        resident
            .forward_with_traversal_hook(None, &mut resident_state, &(), &mut hook)
            .unwrap()
    };

    resident_driver.finish().unwrap();
    assert_eq!(resident_output, FakeTensor(vec![30]));
    assert_eq!(resident.architecture().trace, vec![(0, 0), (1, 0)]);
    assert_eq!(resident_context, vec![(0, 10), (1, 81), (2, 82)]);
    assert_eq!(resident_driver.random_state(), Some(&8));
    assert_eq!(
        resident_driver
            .decisions()
            .iter()
            .map(|decision| decision.source())
            .collect::<Vec<_>>(),
        [
            SequentialDecisionSource::Sampled,
            SequentialDecisionSource::ForcedTailSkipped,
            SequentialDecisionSource::ForcedTailSkipped,
        ]
    );

    let layerwise_architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let units = [0, 10, 20, 21]
        .into_iter()
        .map(|marker| FakeUnit { marker })
        .collect();
    let mut layerwise = LayerwiseRuntime::<_, FakeBackend, _, _>::new(
        layerwise_architecture,
        RecordingPolicy::new(units),
    );
    let mut layerwise_state = fixture_state();
    let mut layerwise_driver = fixture_decision_driver();
    let mut layerwise_boundary = FixtureDecisionBoundary::default();
    let (layerwise_output, layerwise_context) = {
        let mut hook =
            SequentialDecisionTraversal::new(&mut layerwise_driver, &mut layerwise_boundary);
        layerwise
            .forward_with_traversal_hook(None, &mut layerwise_state, &(), &mut hook)
            .unwrap()
    };

    layerwise_driver.finish().unwrap();
    assert_eq!(layerwise_output, resident_output);
    assert_eq!(
        layerwise.architecture().trace,
        resident.architecture().trace
    );
    assert_eq!(layerwise_context, resident_context);
    assert_eq!(layerwise.policy().addresses, vec![(0, 0, 0), (1, 1, 0)]);
    assert_eq!(
        layerwise_driver
            .decisions()
            .iter()
            .map(|decision| decision.source())
            .collect::<Vec<_>>(),
        resident_driver
            .decisions()
            .iter()
            .map(|decision| decision.source())
            .collect::<Vec<_>>()
    );
    assert_eq!(layerwise_boundary.accepted, resident_boundary.accepted);
}

struct RecordingTraversalHook {
    name: &'static str,
    skip: bool,
    events: Rc<RefCell<Vec<String>>>,
}

impl LayeredTraversalHook<FakeBackend, (), Error> for RecordingTraversalHook {
    fn before_unit(
        &mut self,
        group: usize,
        index: usize,
        _: usize,
        _: &mut FakeTensor,
        _: &mut (),
        _: &(),
    ) -> Result<LayeredUnitAction, Error> {
        self.events
            .borrow_mut()
            .push(format!("{}.before.{group}.{index}", self.name));
        Ok(if self.skip {
            LayeredUnitAction::SkipRemainingGroup
        } else {
            LayeredUnitAction::Execute
        })
    }

    fn after_unit(
        &mut self,
        group: usize,
        index: usize,
        _: &mut FakeTensor,
        _: &mut (),
        _: &(),
    ) -> Result<(), Error> {
        self.events
            .borrow_mut()
            .push(format!("{}.unit.{group}.{index}", self.name));
        Ok(())
    }

    fn after_group(
        &mut self,
        group: usize,
        _: &mut FakeTensor,
        _: &mut (),
        _: &(),
    ) -> Result<(), Error> {
        self.events
            .borrow_mut()
            .push(format!("{}.group.{group}", self.name));
        Ok(())
    }
}

#[test]
fn composite_traversal_hook_preserves_order_and_combines_tail_skip() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let left = RecordingTraversalHook {
        name: "left",
        skip: false,
        events: Rc::clone(&events),
    };
    let right = RecordingTraversalHook {
        name: "right",
        skip: true,
        events: Rc::clone(&events),
    };
    let mut hook = CompositeLayeredTraversalHook::new(left, right);
    let mut value = FakeTensor(vec![1]);
    assert_eq!(
        hook.before_unit(1, 2, 3, &mut value, &mut (), &()).unwrap(),
        LayeredUnitAction::SkipRemainingGroup
    );
    hook.after_unit(1, 2, &mut value, &mut (), &()).unwrap();
    hook.after_group(1, &mut value, &mut (), &()).unwrap();
    assert_eq!(
        events.borrow().as_slice(),
        [
            "left.before.1.2",
            "right.before.1.2",
            "left.unit.1.2",
            "right.unit.1.2",
            "left.group.1",
            "right.group.1",
        ]
    );
}

#[test]
fn opaque_communication_projection_drives_backend_independent_callbacks() {
    let topology = oi_kit_inference_core::ParallelTopology::new(2, 2, 1, 1).unwrap();
    let tensor_limits =
        oi_kit_inference_core::communication::CommunicationTensorLimits::new(1, 3, 4096, None)
            .unwrap();
    let tensor_requirement =
        oi_kit_inference_core::communication::CommunicationOperationRequirement::tensors(
            oi_kit_inference_core::communication::CommunicationOperation::AllReduceSum,
            [TensorDtype::F32],
            tensor_limits,
            true,
        )
        .unwrap();
    let group_requirements =
        oi_kit_inference_core::communication::CommunicationGroupRequirements::new([
            tensor_requirement.clone(),
        ])
        .unwrap();
    let route_requirement =
        oi_kit_inference_core::communication::CommunicationOperationRequirement::tensors(
            oi_kit_inference_core::communication::CommunicationOperation::SendReceive,
            [TensorDtype::F32],
            oi_kit_inference_core::communication::CommunicationTensorLimits::new(2, 3, 4096, None)
                .unwrap(),
            true,
        )
        .unwrap();
    let plan = oi_kit_inference_runtime::TopologyCommunicationPlan::new()
        .with_completion_policy(test_completion_policy())
        .with_tensor_groups(group_requirements)
        .with_pipeline_routes(route_requirement.clone())
        .unwrap();
    let manifests =
        oi_kit_inference_runtime::project_all_communication_manifests(topology, &plan).unwrap();
    let capabilities = oi_kit_inference_core::communication::CommunicationCapabilities::new([
        tensor_requirement,
        route_requirement,
    ])
    .unwrap()
    .with_completion_capabilities(
        oi_kit_inference_core::communication::CommunicationCompletionCapabilities::new([
            oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
        ])
        .unwrap(),
    );
    let prepared = oi_kit_inference_runtime::prepare_communication_realization(
        &manifests[0],
        &manifests,
        &capabilities,
        oi_kit_inference_core::communication::CommunicationTopologyCapabilities::FullyConnected,
    )
    .unwrap();

    let local_groups = prepared
        .groups()
        .filter_map(|(descriptor, world_wave)| {
            assert!(!world_wave);
            descriptor
                .collective_descriptor()
                .map(|group| (group.id(), group.members().to_vec(), group.local_rank()))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        local_groups,
        [(
            oi_kit_inference_core::CollectiveGroupId::new(1),
            vec![0, 1],
            0
        )]
    );

    let routes = prepared
        .routes()
        .map(|(descriptor, world_wave)| {
            assert!(!world_wave);
            (
                descriptor.id(),
                descriptor.source(),
                descriptor.destination(),
                descriptor.requirement().operation(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(routes.len(), 2);
    assert!(routes.iter().all(|(_, source, destination, operation)| {
        source != destination
            && *operation
                == oi_kit_inference_core::communication::CommunicationOperation::SendReceive
    }));
}

fn independent_materialization_task(
    name: &str,
    owner: ReplicatedTextParameterOwner,
    executable: LinearFormat,
    lowering: WeightLoweringKind,
) -> ReplicatedTextMaterializationTask {
    let source_encoding = SourceTensorEncoding::Safetensors(StoredDtype::F16);
    let source = ReplicatedTextPhysicalSource::new(
        name,
        name,
        "/independent/model.safetensors",
        name,
        source_encoding.clone(),
        2,
    )
    .unwrap();
    let shape = vec![8, 32];
    let descriptor = oi_kit_inference_runtime::WeightLoweringDescriptor::new(
        source_encoding,
        executable,
        shape.clone(),
        shape.clone(),
        Some(1),
    )
    .unwrap();
    ReplicatedTextMaterializationTask::from_exact_sources(
        name,
        vec![source],
        Vec::new(),
        shape.clone(),
        shape,
        ReplicatedTextParameterRole::LinearWeight,
        owner,
        executable,
        lowering,
        descriptor,
        None,
    )
    .unwrap()
}

#[test]
fn independent_backend_uses_retained_materialization_plans_and_transform_outputs() {
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root("decoder")], "decoder").unwrap();
    let layout = ExecutionUnitLayout::new(&graph, [2]).unwrap();
    let static_task = independent_materialization_task(
        "embedding.weight",
        ReplicatedTextParameterOwner::StaticRole("embedding".into()),
        LinearFormat::Dense,
        WeightLoweringKind::Direct,
    );
    let direct_task = independent_materialization_task(
        "layers.0.weight",
        ReplicatedTextParameterOwner::ExecutionUnit {
            group: "decoder".into(),
            unit: 0,
        },
        LinearFormat::Dense,
        WeightLoweringKind::Direct,
    );
    let transform_task = independent_materialization_task(
        "layers.1.weight",
        ReplicatedTextParameterOwner::ExecutionUnit {
            group: "decoder".into(),
            unit: 1,
        },
        LinearFormat::MxFp4,
        WeightLoweringKind::Transform,
    )
    .with_output_companions(vec![
        oi_kit_inference_runtime::ReplicatedTextOutputCompanion::new(
            "layers.1.scales",
            oi_kit_inference_nn::LinearCompanionRole::Scale,
            vec![8, 1],
            oi_kit_inference_runtime::ParameterGroupOwner::execution_unit(
                oi_kit_inference_runtime::ExecutionGroupId::new("decoder").unwrap(),
                1,
            ),
        )
        .unwrap(),
    ])
    .unwrap();
    let tasks = vec![static_task, direct_task, transform_task];

    let plan =
        oi_kit_inference_runtime::plan_replicated_text_materialization_tasks(&tasks, &layout)
            .unwrap();
    assert_eq!(plan.task_count(), 3);
    assert_eq!(plan.static_task_indices(), [0]);
    assert_eq!(plan.unit_task_indices(), [vec![1], vec![2]]);
    assert_eq!(
        plan.static_tasks(&tasks).unwrap()[0].name(),
        "embedding.weight"
    );
    assert_eq!(
        plan.unit_tasks(&tasks).unwrap()[1][0].name(),
        "layers.1.weight"
    );
    assert!(plan.static_tasks(&tasks[..2]).is_err());

    let local_tasks = vec![tasks[0].clone(), tasks[2].clone()];
    let local = oi_kit_inference_runtime::plan_local_replicated_text_materialization_tasks(
        &local_tasks,
        &layout,
        &[layout.address(1).unwrap()],
    )
    .unwrap();
    assert_eq!(local.static_task_indices(), [0]);
    assert_eq!(local.unit_task_indices(), [vec![1]]);

    let outputs = oi_kit_inference_runtime::locally_materialized_replicated_text_outputs(&tasks);
    assert_eq!(
        outputs.into_iter().collect::<Vec<_>>(),
        ["layers.1.scales".to_string(), "layers.1.weight".to_string()]
    );
    let groups = oi_kit_inference_runtime::group_replicated_text_transform_tasks(&tasks).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].task_indices(), [2]);
    assert_eq!(
        groups[0].tasks(&tasks).unwrap()[0].name(),
        "layers.1.weight"
    );
}

#[test]
fn independent_materialization_helpers_fail_closed_and_merge_numeric_counters() {
    let graph = ExecutionGraph::new(vec![ExecutionGroupSpec::root("decoder")], "decoder").unwrap();
    let layout = ExecutionUnitLayout::new(&graph, [1]).unwrap();
    let unknown = independent_materialization_task(
        "layers.4.weight",
        ReplicatedTextParameterOwner::ExecutionUnit {
            group: "decoder".into(),
            unit: 4,
        },
        LinearFormat::Dense,
        WeightLoweringKind::Direct,
    );
    assert!(
        oi_kit_inference_runtime::plan_replicated_text_materialization_tasks(&[unknown], &layout)
            .is_err()
    );
    assert!(
        oi_kit_inference_runtime::plan_local_replicated_text_materialization_tasks(
            &[],
            &layout,
            &[]
        )
        .is_err()
    );
    let dense_transform = independent_materialization_task(
        "bad.weight",
        ReplicatedTextParameterOwner::StaticRole("output".into()),
        LinearFormat::Dense,
        WeightLoweringKind::Transform,
    );
    assert!(
        oi_kit_inference_runtime::group_replicated_text_transform_tasks(&[dense_transform])
            .is_err()
    );

    let mut total = oi_kit_inference_checkpoint::quantization::WeightMaterializationReport {
        admitted_working_set_bytes: 64,
        transformed_weights: 2,
        source_tiles: 3,
        peak_in_flight_tiles: 2,
        source_bytes_read: 100,
        output_bytes: 25,
        peak_planned_working_set_bytes: 48,
        largest_source_tile_bytes: 32,
        largest_output_tile_bytes: 8,
    };
    total.merge(
        oi_kit_inference_checkpoint::quantization::WeightMaterializationReport {
            admitted_working_set_bytes: 32,
            transformed_weights: 5,
            source_tiles: 7,
            peak_in_flight_tiles: 4,
            source_bytes_read: 200,
            output_bytes: 50,
            peak_planned_working_set_bytes: 56,
            largest_source_tile_bytes: 16,
            largest_output_tile_bytes: 12,
        },
    );
    assert_eq!(total.admitted_working_set_bytes, 64);
    assert_eq!(total.transformed_weights, 7);
    assert_eq!(total.source_tiles, 10);
    assert_eq!(total.peak_in_flight_tiles, 4);
    assert_eq!(total.source_bytes_read, 300);
    assert_eq!(total.output_bytes, 75);
    assert_eq!(total.peak_planned_working_set_bytes, 56);
    assert_eq!(total.largest_source_tile_bytes, 32);
    assert_eq!(total.largest_output_tile_bytes, 12);
}

#[test]
fn independent_prompt_cache_uses_the_canonical_rank_path() {
    let root = std::path::Path::new("/cache");
    let replicated = oi_kit_inference_core::cache::PromptCacheTopology::default();
    assert_eq!(
        oi_kit_inference_runtime::prompt_cache_rank_path(root, &replicated),
        root
    );
    let distributed = oi_kit_inference_core::cache::PromptCacheTopology::new(
        Some((4, 2)),
        None,
        Some((8, 5)),
        false,
    )
    .unwrap();
    assert_eq!(
        oi_kit_inference_runtime::prompt_cache_rank_path(root, &distributed),
        root.join("rank-p2-tx-e5")
    );
}

#[test]
fn distributed_independent_branches_preserve_transaction_epochs() {
    let (mut session, _, calls, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreflight,
        true,
    );
    session.decode(&FakeTensor(vec![3]), &()).unwrap();
    let saved = session.capture_control_state(&()).unwrap();
    let mut branch = session.copy_control_state(&saved, &()).unwrap();
    for expected in 2..=5 {
        session.decode(&FakeTensor(vec![4]), &()).unwrap();
        assert_eq!(
            session
                .report()
                .unwrap()
                .distributed_commit()
                .unwrap()
                .epoch()
                .value(),
            expected
        );
    }
    session.exchange_control_state(&mut branch, &()).unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        5
    );
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        6
    );
    assert_eq!(session.report().unwrap().state_report(), &[2]);
    let mut restored = session.copy_control_state(&saved, &()).unwrap();
    session.exchange_control_state(&mut restored, &()).unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        7
    );
    assert!(calls
        .borrow()
        .contains(&(DistributedExecutionPhase::ControlExchangePreparation, true)));
}

#[test]
fn parameter_state_publication_rolls_back_without_nested_collectives_or_epoch_reuse() {
    let (mut session, _, calls, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::PromptCacheLoadPreflight,
        true,
    );
    session.decode(&FakeTensor(vec![3]), &()).unwrap();
    let saved = session.capture_control_state(&()).unwrap();
    let before_calls = calls.borrow().len();
    assert!(
        session
            .estimate_parameter_reset_state()
            .unwrap()
            .retained_bytes
            >= 64
    );
    let mut replacement = session.prepare_parameter_reset_state(&()).unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    session
        .exchange_parameter_reset_state(&mut replacement)
        .unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[0]);
    session
        .exchange_parameter_reset_state(&mut replacement)
        .unwrap();
    assert_eq!(session.report().unwrap().state_report(), &[1]);
    session.validate_control_state(&saved).unwrap();
    assert_eq!(
        calls.borrow().len(),
        before_calls,
        "outer parameter coordinator owns every agreement"
    );
    session
        .exchange_parameter_reset_state(&mut replacement)
        .unwrap();
    session.invalidate_parameter_snapshots();
    assert!(session.validate_control_state(&saved).is_err());
    assert!(session
        .exchange_parameter_reset_state(&mut replacement)
        .is_err());
    assert_eq!(session.report().unwrap().state_report(), &[0]);
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        2
    );
}

#[test]
fn distributed_independent_copy_and_exchange_failures_leave_state_and_fence_retries() {
    for phase in [
        DistributedExecutionPhase::ControlCapturePreparation,
        DistributedExecutionPhase::ControlCopyPreparation,
        DistributedExecutionPhase::ControlExchangePreparation,
    ] {
        let (mut session, _, calls, counters) = partitioned_cache_control_session(0, phase, true);
        session.decode(&FakeTensor(vec![3]), &()).unwrap();
        let result = match phase {
            DistributedExecutionPhase::ControlCapturePreparation => {
                session.capture_control_state(&()).map(|_| ())
            }
            DistributedExecutionPhase::ControlCopyPreparation => {
                let saved = session.capture_control_state(&()).unwrap();
                session.copy_control_state(&saved, &()).map(|_| ())
            }
            _ => {
                let mut saved = session.capture_control_state(&()).unwrap();
                session.decode(&FakeTensor(vec![3]), &()).unwrap();
                session.exchange_control_state(&mut saved, &())
            }
        };
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("another rank failed"));
        assert_eq!(
            session.report().unwrap().state_report(),
            if phase == DistributedExecutionPhase::ControlExchangePreparation {
                &[2]
            } else {
                &[1]
            }
        );
        assert_eq!(calls.borrow().last(), Some(&(phase, true)));
        let before = counters.snapshot().forward_calls;
        assert!(session.decode(&FakeTensor(vec![4]), &()).is_err());
        assert!(session.capture_control_state(&()).is_err());
        assert_eq!(counters.snapshot().forward_calls, before);
    }
}

#[test]
fn distributed_prompt_cache_and_manual_rollback_never_reuse_a_commit_epoch() {
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("cache");
    let (mut session, descriptor, _, _) = partitioned_cache_control_session(
        0,
        DistributedExecutionPhase::ControlCapturePreparation,
        true,
    );
    session.decode(&FakeTensor(vec![3]), &()).unwrap();
    let saved = session.checkpoint_complete_distributed(&()).unwrap();
    session
        .save_prompt_cache_distributed(
            &destination,
            descriptor.clone(),
            &[3],
            &oi_kit_inference_core::cache::PromptCacheOptions::default(),
            &(),
        )
        .unwrap();
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    session.rollback_complete_distributed(saved, &()).unwrap();
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        3
    );
    session
        .load_prompt_cache_distributed(&destination, &descriptor, &[3], &())
        .unwrap();
    session.decode(&FakeTensor(vec![4]), &()).unwrap();
    assert_eq!(
        session
            .report()
            .unwrap()
            .distributed_commit()
            .unwrap()
            .epoch()
            .value(),
        4
    );
}

#[test]
fn parameter_unit_loans_preserve_semantic_addresses_and_forward_order() {
    let architecture = GroupedFixture {
        storage: None,
        serial: false,
        static_modules: FakeOperator,
        trace: Vec::new(),
    };
    let graph = architecture.execution_graph().unwrap();
    let addresses = ExecutionUnitLayout::new(&graph, vec![1, 1, 2]).unwrap();
    let mut runtime =
        LayerwiseRuntime::<_, FakeBackend, _, _>::new(architecture, RecordingPolicy::bounded(4));
    let mut markers = Vec::new();
    for ordinal in [3, 1] {
        assert!(runtime
            .inspect_parameter_unit(
                ordinal,
                addresses.address(ordinal).unwrap(),
                |unit| {
                    markers.push(unit.marker);
                    Ok(())
                },
                &()
            )
            .unwrap());
    }
    assert_eq!(markers, [21, 10]);
    let failed = runtime.inspect_parameter_unit(
        2,
        addresses.address(2).unwrap(),
        |_| Err("rejected parameter result".into()),
        &(),
    );
    assert!(matches!(
        failed,
        Err(oi_kit_inference_runtime::LayerwiseAcquireError::Policy(error)) if error.to_string() == "rejected parameter result"
    ));
    assert!(!runtime.policy().forward_active);
    assert!(runtime.policy().units.iter().all(Option::is_none));
    let layout = runtime.architecture().state_layout().unwrap();
    let mut state = DeviceState::<FakeBackend, FakeLayerState>::create(layout, |_, _| {
        Ok::<_, Infallible>(FakeLayerState(0))
    })
    .unwrap();
    let output = runtime.forward(None, &mut state, &()).unwrap();
    assert_eq!(output, FakeTensor(vec![30, 20, 21]));
    assert_eq!(
        runtime.policy().addresses,
        [
            (3, 2, 1),
            (1, 1, 0),
            (2, 2, 0),
            (0, 0, 0),
            (1, 1, 0),
            (2, 2, 0),
            (3, 2, 1)
        ]
    );
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ObservationFault {
    None,
    Preparation,
    Coordination,
    Delivery,
}

struct TransactionProbe {
    active: bool,
    fault: ObservationFault,
    events: Vec<(&'static str, u64)>,
}
impl oi_kit_inference_runtime::ActivationObserver<FakeTensor, Error> for TransactionProbe {
    fn transactional(&self) -> bool {
        self.active
    }
    fn observe(&mut self, _: &str, _: &FakeTensor) -> Result<(), Error> {
        Ok(())
    }
    fn prepare_transaction(
        &mut self,
        epoch: DistributedCommitEpoch,
        pass: oi_kit_inference_runtime::ExpertPass,
    ) -> Result<(), Error> {
        assert_eq!(pass, oi_kit_inference_runtime::ExpertPass::Decode);
        self.events.push(("prepare", epoch.value()));
        if self.fault == ObservationFault::Preparation {
            return Err(Error::backend("injected local capture admission failure"));
        }
        Ok(())
    }
    fn coordinate_transaction(&mut self, epoch: DistributedCommitEpoch) -> Result<(), Error> {
        self.events.push(("coordinate", epoch.value()));
        if self.fault == ObservationFault::Coordination {
            return Err(Error::backend("injected capture identity disagreement"));
        }
        Ok(())
    }
    fn complete_transaction(&mut self, epoch: DistributedCommitEpoch) -> Result<(), Error> {
        PARTITION_COMMIT_TRACE.with(|trace| {
            assert_eq!(
                trace.borrow().as_ref().unwrap().borrow().last(),
                Some(&"complete")
            );
        });
        self.events.push(("delivery", epoch.value()));
        if self.fault == ObservationFault::Delivery {
            return Err(Error::backend("injected completed receipt rejection"));
        }
        Ok(())
    }
    fn finish_transaction(&mut self, epoch: DistributedCommitEpoch, committed: bool) {
        self.events.push((
            if committed { "committed" } else { "discarded" },
            epoch.value(),
        ));
    }
}

#[test]
fn transactional_observers_agree_before_forward_and_deliver_only_after_completion() {
    for (fault, mixed, native_failure) in [
        (ObservationFault::None, false, false),
        (ObservationFault::Preparation, false, false),
        (ObservationFault::Coordination, false, false),
        (ObservationFault::Delivery, false, false),
        (ObservationFault::None, true, false),
        (ObservationFault::None, false, true),
    ] {
        let coordinator = Arc::new(ConcurrentCheckpointCoordinator::new());
        let results = std::thread::scope(|scope| {
            (0..2)
                .map(|rank| {
                    let coordinator = Arc::clone(&coordinator);
                    scope.spawn(move || {
                        let trace = Rc::new(RefCell::new(Vec::new()));
                        PARTITION_COMMIT_TRACE
                            .with(|slot| *slot.borrow_mut() = Some(Rc::clone(&trace)));
                        let mut observer = TransactionProbe {
                            active: !(mixed && rank == 1),
                            fault: if rank == 0 {
                                fault
                            } else {
                                ObservationFault::None
                            },
                            events: Vec::new(),
                        };
                        let result = run_partitioned_agreement_rank_with_observer(
                            rank,
                            if rank == 0 && native_failure {
                                LocalPartitionFailure::Completion
                            } else {
                                LocalPartitionFailure::None
                            },
                            TestPhaseAgreement::Concurrent(ConcurrentCheckpointAgreement {
                                rank,
                                coordinator,
                            }),
                            Some(&mut observer),
                        );
                        PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = None);
                        (result, observer.events)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        let success = fault == ObservationFault::None && !mixed && !native_failure;
        for (rank, (result, events)) in results.iter().enumerate() {
            assert_eq!(
                !result.failed, success,
                "{fault:?}, mixed={mixed}, native={native_failure}"
            );
            assert_eq!(result.state, if success { vec![1] } else { vec![0] });
            assert_eq!(result.output.is_some(), success);
            if mixed
                || matches!(
                    fault,
                    ObservationFault::Preparation | ObservationFault::Coordination
                )
            {
                assert_eq!(result.forwards, 0);
                assert_eq!(result.completions, 0);
                assert!(!events.iter().any(|(event, _)| *event == "delivery"));
            }
            if native_failure {
                assert!(!events.iter().any(|(event, _)| *event == "delivery"));
            }
            if mixed && rank == 1 {
                assert!(events.is_empty());
            } else {
                assert_eq!(
                    events.last(),
                    Some(&(if success { "committed" } else { "discarded" }, 1))
                );
            }
            if fault == ObservationFault::Preparation {
                assert!(!events.iter().any(|(event, _)| *event == "coordinate"));
            }
        }
    }
}

#[test]
fn observer_delivery_remains_provisional_until_the_final_commit_decision() {
    for result in [
        FinalDecisionResult::Aborted,
        FinalDecisionResult::Indeterminate(DistributedCommitPhase::DecisionCompletion),
    ] {
        let trace = Rc::new(RefCell::new(Vec::new()));
        PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = Some(trace));
        let mut observer = TransactionProbe {
            active: true,
            fault: ObservationFault::None,
            events: Vec::new(),
        };
        let run = run_partitioned_agreement_rank_with_observer(
            0,
            LocalPartitionFailure::None,
            TestPhaseAgreement::Final {
                result,
                commits: Rc::new(Cell::new(0)),
            },
            Some(&mut observer),
        );
        PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = None);
        assert!(run.failed);
        assert!(observer.events.contains(&("delivery", 1)));
        assert_eq!(observer.events.last(), Some(&("discarded", 1)));
        assert!(run.output.is_none());
    }
}

#[test]
fn transactional_observation_requires_available_completion_before_work() {
    for available in [true, false] {
        for residency in [
            LayerWeightResidency::FullyResident,
            LayerWeightResidency::LayerwiseHost(Default::default()),
        ] {
            let counters = ReplicatedSessionCounters::default();
            let architecture = OrdinaryTextFixture {
                static_modules: FakeOperator,
                trace: Vec::new(),
                counters: counters.clone(),
                inconsistent_transport: false,
                inconsistent_identity: false,
                unit_offset: 0,
                invocation_count: 1,
            };
            let selected = try_select_reference_text_with_completion(
                &architecture,
                residency,
                (!available).then_some(DeniedReferenceMechanism::Completion),
                false,
                false,
                CacheResidencyPolicy::Device,
            )
            .unwrap();
            assert!(!selected.exact_completion());
            assert_eq!(selected.exact_completion_available(), available);
            let identity = selected.requirements().architecture_identity().to_owned();
            let contract = prepare_replicated_text_contract::<
                _,
                FakeBackend,
                DeviceState<FakeBackend, FakeLayerState>,
            >(&architecture, None, selected, &identity, &())
            .unwrap();
            let mechanisms = ReferenceTextMechanisms {
                tasks: Rc::new(RefCell::new(Vec::new())),
                completions: Rc::new(RefCell::new(Vec::new())),
                counters: counters.clone(),
                fail_completion: Rc::new(Cell::new(false)),
                fail_checkpoint: false,
                fail_construction_report: false,
                prepared_partition: None,
                prompt_cache: false,
            };
            let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
                architecture,
                None,
                contract,
                mechanisms,
                Default::default(),
                &(),
            )
            .unwrap();
            assert_eq!(
                session.decode(&FakeTensor(vec![3]), &()).unwrap(),
                FakeTensor(vec![5])
            );
            assert_eq!(
                counters.snapshot().completion_attempts,
                0,
                "ordinary asynchronous execution stays asynchronous"
            );
            let trace = Rc::new(RefCell::new(Vec::new()));
            PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = Some(trace));
            let mut observer = TransactionProbe {
                active: true,
                fault: ObservationFault::None,
                events: Vec::new(),
            };
            let result = session.decode_with_observer(&FakeTensor(vec![4]), &(), &mut observer);
            PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = None);
            assert_eq!(result.is_ok(), available);
            assert_eq!(
                counters.snapshot().forward_calls,
                1 + usize::from(available)
            );
            assert_eq!(
                counters.snapshot().completion_attempts,
                usize::from(available)
            );
            assert_eq!(
                session.report().unwrap().state_report(),
                &[1 + i32::from(available)]
            );
            assert_eq!(
                observer.events.last(),
                Some(&(if available { "committed" } else { "discarded" }, 2))
            );
            if !available {
                assert!(matches!(
                    result,
                    Err(
                        oi_kit_inference_runtime::ReplicatedTextSessionError::BeforeStateMutation(
                            _
                        )
                    )
                ));
                assert_eq!(
                    session.successful_state_restoration_generation(),
                    Some(0),
                    "admission rejection is not a successful state restoration"
                );
                assert_eq!(
                    observer.events.len(),
                    1,
                    "capability rejection precedes observer and model work"
                );
            }
        }
    }
}

#[test]
fn asymmetric_input_rejection_precedes_capture_and_preserves_state_for_retry() {
    for prefill in [false, true] {
        for mixed_observers in [false, true] {
            let coordinator = Arc::new(ConcurrentCheckpointCoordinator::new());
            std::thread::scope(|scope| {
                let workers = (0..2)
                    .map(|rank| {
                        let coordinator = Arc::clone(&coordinator);
                        scope.spawn(move || {
                            let (mut session, counters, _) = partitioned_agreement_session(
                                rank,
                                LocalPartitionFailure::None,
                                TestPhaseAgreement::Concurrent(ConcurrentCheckpointAgreement {
                                    rank,
                                    coordinator,
                                }),
                                false,
                            );
                            // Retain nonempty, distinguishable prior state through rejection.
                            assert_eq!(
                                session.decode(&FakeTensor(vec![3]), &()).unwrap(),
                                FakeTensor(vec![5])
                            );
                            let before = counters.snapshot();
                            let mut observer = TransactionProbe {
                                active: !(mixed_observers && rank == 1),
                                fault: ObservationFault::None,
                                events: Vec::new(),
                            };
                            let tokens = FakeTensor(vec![9]);
                            let input = if rank == 0 {
                                Err(Error::from(std::io::Error::other(
                                    "local input failure",
                                )))
                            } else {
                                Ok(&tokens)
                            };
                            let result = if prefill {
                                session.prefill_input_result_with_observer(
                                    input,
                                    None,
                                    &(),
                                    &mut observer,
                                )
                            } else {
                                session.decode_input_result_with_observer(input, &(), &mut observer)
                            };
                            let error = result.unwrap_err();
                            assert!(matches!(
                                error,
                                oi_kit_inference_runtime::ReplicatedTextSessionError::BeforeStateMutation(_)
                            ));
                            if rank == 0 {
                                use std::error::Error as _;
                                let oi_kit_inference_runtime::ReplicatedTextSessionError::BeforeStateMutation(
                                    inner,
                                ) = &error
                                else {
                                    unreachable!()
                                };
                                let oi_kit_inference_runtime::ReplicatedTextSessionError::Architecture(cause) =
                                    inner.as_ref()
                                else {
                                    unreachable!()
                                };
                                let original = cause.source().unwrap();
                                assert_eq!(
                                    original
                                        .downcast_ref::<std::io::Error>()
                                        .unwrap()
                                        .to_string(),
                                    "local input failure"
                                );
                            }
                            assert_eq!(session.report().unwrap().state_report(), &[1]);
                            assert_eq!(session.successful_state_restoration_generation(), Some(0));
                            assert_eq!(counters.snapshot().forward_calls, before.forward_calls);
                            assert_eq!(
                                counters.snapshot().completion_attempts,
                                before.completion_attempts
                            );
                            assert_eq!(
                                session.report().unwrap().distributed_commit(),
                                Some(DistributedCommitOutcome::Aborted(
                                    DistributedCommitEpoch::new(2).unwrap()
                                ))
                            );
                            assert_eq!(
                                observer.events,
                                if observer.active {
                                    vec![("discarded", 2)]
                                } else {
                                    vec![]
                                }
                            );
                            // A rejected input is retryable; its epoch is never reused.
                            let trace = Rc::new(RefCell::new(Vec::new()));
                            PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = Some(trace));
                            observer.active = true;
                            let result = session
                                .decode_with_observer(&tokens, &(), &mut observer)
                                .unwrap();
                            PARTITION_COMMIT_TRACE.with(|slot| *slot.borrow_mut() = None);
                            assert_eq!(result, FakeTensor(vec![5]));
                            assert_eq!(session.report().unwrap().state_report(), &[2]);
                            assert_eq!(observer.events.last(), Some(&("committed", 3)));
                        })
                    })
                    .collect::<Vec<_>>();
                for worker in workers {
                    worker.join().unwrap();
                }
            });
            let calls = coordinator.calls.lock().unwrap();
            for rank in 0..2 {
                assert!(calls.contains(&(
                    rank,
                    DistributedExecutionPhase::InputPreparation,
                    rank != 0
                )));
            }
        }
    }
}

#[path = "backend_independence/auxiliary_observation.rs"]
mod auxiliary_observation;

#[test]
fn completed_text_prefill_settles_state_and_rolls_back_before_publication() {
    use oi_kit_inference_core::BackendFailureKind;
    use oi_kit_inference_runtime::{NoopObserver, ReplicatedTextInvocation};

    for residency in [
        LayerWeightResidency::FullyResident,
        LayerWeightResidency::LayerwiseHost(Default::default()),
    ] {
        let counters = ReplicatedSessionCounters::default();
        let architecture = OrdinaryTextFixture {
            static_modules: FakeOperator,
            trace: Vec::new(),
            counters: counters.clone(),
            inconsistent_transport: false,
            inconsistent_identity: false,
            unit_offset: 0,
            invocation_count: 1,
        };
        let request = oi_kit_inference_runtime::NormalizedLoadRequest::default();
        let selection = request
            .validate_model_preparation()
            .unwrap()
            .text_selection_request(Default::default(), false);
        let selected = try_select_reference_text_with_completion(
            &architecture,
            residency,
            None,
            selection.exact_completion(),
            false,
            CacheResidencyPolicy::Device,
        )
        .unwrap();
        assert!(!selected.exact_completion());
        let identity = selected.requirements().architecture_identity().to_owned();
        let contract = prepare_replicated_text_contract::<
            _,
            FakeBackend,
            DeviceState<FakeBackend, FakeLayerState>,
        >(&architecture, None, selected, &identity, &())
        .unwrap();
        let fail_completion = Rc::new(Cell::new(false));
        let mut session = construct_replicated_text_session::<_, FakeBackend, _>(
            architecture,
            None,
            contract,
            ReferenceTextMechanisms {
                tasks: Rc::new(RefCell::new(Vec::new())),
                completions: Rc::new(RefCell::new(Vec::new())),
                counters: counters.clone(),
                fail_completion: fail_completion.clone(),
                fail_checkpoint: false,
                fail_construction_report: false,
                prepared_partition: None,
                prompt_cache: false,
            },
            Default::default(),
            &(),
        )
        .unwrap();
        let tokens = FakeTensor(vec![1, 2]);
        session
            .prefill_input_final_position(Ok(&tokens), &())
            .unwrap();
        assert_eq!(counters.snapshot().completion_attempts, 1);
        assert_eq!(session.report().unwrap().state_report(), &[1]);
        counters
            .next_forward_failure
            .set(Some(std::io::ErrorKind::OutOfMemory));
        let failure = session
            .invoke_text(
                ReplicatedTextInvocation::Prefill {
                    tokens: Ok(tokens.clone()),
                    mask: None,
                    capture: None,
                },
                &(),
                &mut NoopObserver,
            )
            .unwrap_err();
        assert_eq!(failure.kind(), BackendFailureKind::ResourceExhausted);
        assert!(failure.model_state_preserved());
        let cause = std::iter::successors(std::error::Error::source(&failure), |source| {
            source.source()
        })
        .find_map(|source| source.downcast_ref::<std::io::Error>())
        .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::OutOfMemory);
        assert_eq!(session.report().unwrap().state_report(), &[1]);
        fail_completion.set(true);
        let failure = session
            .invoke_text(
                ReplicatedTextInvocation::FinalPositionPrefill(Ok(tokens.clone())),
                &(),
                &mut NoopObserver,
            )
            .unwrap_err();
        assert_eq!(failure.kind(), BackendFailureKind::Io);
        assert!(failure.model_state_preserved());
        assert_eq!(session.report().unwrap().state_report(), &[1]);
        assert_eq!(counters.snapshot().publications, 1);
        fail_completion.set(false);
        session
            .prefill_input_final_position(Ok(&tokens), &())
            .unwrap();
        assert_eq!(session.report().unwrap().state_report(), &[2]);
        assert_eq!(counters.snapshot().completion_attempts, 3);
        let rejection = session
            .invoke_text(
                ReplicatedTextInvocation::Decode(Err(std::io::Error::from(
                    std::io::ErrorKind::InvalidInput,
                )
                .into())),
                &(),
                &mut NoopObserver,
            )
            .unwrap_err();
        assert_eq!(rejection.kind(), BackendFailureKind::InvalidInput);
        assert!(rejection.model_state_preserved());
        assert_eq!(session.report().unwrap().state_report(), &[2]);
        // Per-prefill completion does not change ordinary decode scheduling.
        session
            .invoke_text(
                ReplicatedTextInvocation::Decode(Ok(FakeTensor(vec![3]))),
                &(),
                &mut NoopObserver,
            )
            .unwrap();
        assert_eq!(counters.snapshot().completion_attempts, 3);
    }
}

#[path = "backend_independence/prefill.rs"]
mod prefill_agreement_tests;

#[path = "backend_independence/component_adapter.rs"]
mod component_adapter;

#[test]
fn portable_prompt_cache_drives_native_transfers_publication_and_restore() {
    use oi_kit_inference_core::cache::mechanisms::{
        PromptCacheBlockRestore, PromptCacheExport, PromptCacheExportBlock,
        PromptCacheExportInventory, PromptCachePayload, PromptCacheTensorLayout,
    };
    use oi_kit_inference_core::{cache::*, BackendFailure};
    use oi_kit_inference_runtime::{
        publish_prompt_cache, DirectoryPromptCacheStore, MemoryPromptCacheStore, PromptCacheRestore,
    };
    struct Bytes(Vec<Vec<u8>>);
    impl PromptCachePayload for Bytes {
        fn bytes(&self) -> Result<Vec<&[u8]>, BackendFailure> {
            Ok(self.0.iter().map(Vec::as_slice).collect())
        }
    }
    struct Source {
        inventory: PromptCacheExportInventory,
        copies: Cell<usize>,
        fail: Cell<bool>,
    }
    impl PromptCacheExport for Source {
        type Payload = Bytes;
        fn inventory(&self) -> &PromptCacheExportInventory {
            &self.inventory
        }
        fn transfer_block(&self, _: usize) -> Result<Bytes, BackendFailure> {
            self.copies.set(self.copies.get() + 1);
            if self.fail.get() {
                return Err(BackendFailure::from_error(std::io::Error::other(
                    "native transfer failed",
                )));
            }
            Ok(Bytes(vec![
                1f32.to_le_bytes().repeat(2),
                (-2f32).to_le_bytes().repeat(2),
            ]))
        }
        fn transfer_state(&self, _: usize) -> Result<Bytes, BackendFailure> {
            unreachable!()
        }
    }
    #[derive(Default)]
    struct Target {
        bytes: Vec<Vec<u8>>,
        retained: usize,
        transferred: usize,
    }
    impl Target {
        fn read(
            &mut self,
            block: &PromptCacheBlock,
            source: &dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload,
        ) -> Result<(), BackendFailure> {
            let mut first = vec![0; 8];
            let mut second = vec![0; 8];
            source.read_into(&mut [
                (&block.first_array, &mut first),
                (&block.second_array, &mut second),
            ])?;
            self.bytes.extend([first, second]);
            Ok(())
        }
    }
    impl PromptCacheBlockRestore for Target {
        fn retain_block(
            &mut self,
            block: &PromptCacheBlock,
            _: bool,
            source: Arc<dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload>,
            _: std::path::PathBuf,
        ) -> Result<(), BackendFailure> {
            self.retained += 1;
            self.read(block, source.as_ref())
        }
        fn transfer_block(
            &mut self,
            block: &PromptCacheBlock,
            _: bool,
            source: &dyn oi_kit_inference_core::cache::mechanisms::PromptCacheShardPayload,
        ) -> Result<(), BackendFailure> {
            self.transferred += 1;
            self.read(block, source)
        }
    }
    let model = PromptCacheModelIdentity::new(
        "fixture",
        "fixture",
        "state-layout",
        1,
        0,
        1,
        0,
        PromptCacheTopology::default(),
        LayerSchedule::new(
            1,
            vec![LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap()],
        )
        .unwrap(),
        vec![0],
        vec![PromptCacheStateSegment::new("state", 0..1).unwrap()],
    )
    .unwrap();
    let descriptor =
        PromptCacheDescriptor::from_model_identity(model.clone(), "checkpoint", "input", 1)
            .unwrap();
    let source = Source {
        inventory: PromptCacheExportInventory {
            block_size_tokens: 2,
            blocks: vec![PromptCacheExportBlock {
                id: CacheBlockId {
                    session_id: 1,
                    global_layer: 0,
                    representation: CacheRepresentation::KeyValue,
                    start: 0,
                    end: 2,
                    rank: None,
                },
                tensors: std::array::from_fn(|_| {
                    PromptCacheTensorLayout::new(vec![1, 1, 2, 1], "Float32".into()).unwrap()
                }),
            }],
            states: vec![],
            unsealed_streams: vec![],
            transfer_bytes: 16,
        },
        copies: Cell::new(0),
        fail: Cell::new(false),
    };
    let options = PromptCacheOptions::new(None, true).unwrap();
    assert!(publish_prompt_cache(
        &source,
        &MemoryPromptCacheStore::new(1),
        descriptor.clone(),
        &[7, 8],
        &options
    )
    .is_err());
    assert_eq!(
        source.copies.get(),
        0,
        "budget rejection precedes native copying"
    );
    let directory = tempfile::tempdir().unwrap();
    let stores: Vec<Box<dyn PromptCacheStore>> = vec![
        Box::new(MemoryPromptCacheStore::new(1 << 20)),
        Box::new(DirectoryPromptCacheStore::new(
            directory.path().join("cache"),
            1 << 20,
        )),
    ];
    for store in stores {
        let manifest =
            publish_prompt_cache(&source, &*store, descriptor.clone(), &[7, 8], &options).unwrap();
        source.fail.set(true);
        assert!(
            publish_prompt_cache(&source, &*store, descriptor.clone(), &[7, 8], &options).is_err()
        );
        source.fail.set(false);
        let read = store.open().unwrap().unwrap();
        assert_eq!(
            read.manifest(),
            &manifest,
            "failed transfer leaves publication intact"
        );
        assert!(PromptCacheRestore::new(&*read, &descriptor, &model, &[8, 7], 2).is_err());
        let restore = PromptCacheRestore::new(&*read, &descriptor, &model, &[7, 8], 2).unwrap();
        let mut target = Target::default();
        restore.restore_blocks(&mut target).unwrap();
        assert_eq!(
            target.bytes,
            vec![
                1f32.to_le_bytes().repeat(2),
                (-2f32).to_le_bytes().repeat(2)
            ]
        );
        assert_eq!(
            (target.retained, target.transferred),
            if store.directory().is_some() {
                (1, 0)
            } else {
                (0, 1)
            }
        );
        store.clear().unwrap();
        let mut pinned = Target::default();
        restore.restore_blocks(&mut pinned).unwrap();
        assert_eq!(
            pinned.bytes, target.bytes,
            "admitted generation survives eviction"
        );
    }
    // The same portable publisher participates in the all-rank reversible protocol.
    let destination = directory.path().join("distributed");
    let active = DirectoryPromptCacheStore::new(&destination, 1 << 20);
    let stage = || {
        oi_kit_inference_runtime::PreparedPromptCachePublication::stage(
            &destination,
            descriptor.topology(),
            &options,
            |store, options| {
                publish_prompt_cache(&source, store, descriptor.clone(), &[7, 8], options)
            },
        )
        .unwrap()
    };
    let mut transaction = stage();
    assert!(active.open().unwrap().is_none());
    transaction.publish().unwrap();
    assert_eq!(
        active.open().unwrap().unwrap().manifest(),
        transaction.manifest()
    );
    transaction.rollback();
    assert!(active.open().unwrap().is_none());
    let mut transaction = stage();
    transaction.publish().unwrap();
    transaction.commit();
    assert!(active.open().unwrap().is_some());
}
