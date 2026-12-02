//! Native binding and rank-local resources for prepared components.

use std::convert::Infallible;

use oi_kit_inference_core::{
    automatic::ColdPlanPlacement,
    backend::{local::NoPipeline, local_text::NoTextTransport},
    communication::{pipeline::NativeComponentRank, WorldCommunicationBinding},
    decision::{DecisionBinding, DecisionBindingFactory},
    BackendFailure, DevicePlan,
};
#[cfg(any(feature = "image", feature = "audio"))]
use oi_kit_inference_core::{backend::TextMediaNative, input::MediaInputLowering};

use crate::{realtime::NoCandleRank, CandleBackendFactory, CandleContext, CandleNeuralBackend};
#[cfg(any(feature = "image", feature = "audio"))]
use crate::{CandleInputInspector, CandleTensor};

impl oi_kit_inference_core::decision::DecisionPlanningFactory for CandleBackendFactory {
    fn decision_unit_host_capacity(
        &self,
        bindings: &[oi_kit_inference_core::residency::parameter_binding::WeightBinding],
    ) -> Result<u64, BackendFailure> {
        oi_kit_inference_core::residency::parameter_binding::physical_binding_bytes(bindings)
            .map_err(BackendFailure::from_error)
    }
}

impl DecisionBindingFactory for CandleBackendFactory {
    type Binding = CandleContext;

    fn decision_binding(&self, device: &DevicePlan) -> Result<Self::Binding, BackendFailure> {
        self.plan_placement(device, None)
            .map_err(BackendFailure::from_error)?;
        self.open()
    }
}

impl DecisionBinding for CandleContext {
    type Backend = CandleNeuralBackend;
    type Parallel = Infallible;
    #[cfg(feature = "image")]
    type InputLowering = Self;
    #[cfg(not(feature = "image"))]
    type InputLowering = ();

    fn context(&self) -> &Self {
        self
    }

    fn input_lowering(&self) -> Self::InputLowering {
        #[cfg(feature = "image")]
        return self.clone();
        #[cfg(not(feature = "image"))]
        ()
    }

    fn synchronize(&self) -> Result<(), BackendFailure> {
        CandleContext::synchronize(self)
    }
}

#[cfg(any(feature = "image", feature = "audio"))]
impl MediaInputLowering<CandleTensor> for CandleContext {
    type ProcessorTensor = CandleTensor;
    type ProcessorError = BackendFailure;
    type Scope = crate::text_native::CandleProcessorScope;

    fn begin(&self) -> Result<Self::Scope, BackendFailure> {
        self.begin_processor()
    }

    fn inspector(
        &self,
    ) -> &impl oi_kit_inference_core::input::PreparedInputInspector<CandleTensor> {
        &CandleInputInspector
    }

    fn convert_tensor(&self, tensor: &CandleTensor) -> CandleTensor {
        tensor.clone()
    }
}

type NoCandlePipeline = NoPipeline<CandleNeuralBackend, crate::residency::CandleUnitScope>;

impl NativeComponentRank<CandleNeuralBackend, Infallible> for CandleContext {
    type PipelineRank = NoCandleRank;
    type PipelineSetupError = BackendFailure;
    type PipelineSetup<'a> = NoTextTransport;
    type PipelineAllocator = NoCandlePipeline;
    type PipelineExecution = NoCandlePipeline;

    fn supports_independent_agreement(&self, _: usize, _: &[usize]) -> bool {
        false
    }

    fn pipeline_context(&self) -> &Self {
        self
    }

    fn open_pipeline_setup(&self, communication: &Infallible) -> Option<NoTextTransport> {
        match *communication {}
    }

    fn realize_pipeline_rank(
        &self,
        communication: &Infallible,
        _: Option<WorldCommunicationBinding<NoTextTransport>>,
    ) -> Result<NoCandleRank, BackendFailure> {
        match *communication {}
    }

    fn pipeline_mechanisms(
        &self,
        _: Vec<Infallible>,
    ) -> Result<(NoCandlePipeline, NoCandlePipeline), BackendFailure> {
        Err(BackendFailure::unsupported(
            "Candle component binding requires local execution",
        ))
    }
}
