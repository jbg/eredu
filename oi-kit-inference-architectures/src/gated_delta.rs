//! Reusable gated-delta equations with architecture-authored construction specs.

pub(crate) mod checkpoint;
mod state;
pub use state::GatedDeltaStateGeometry;

use crate::decoder::ComponentInstrumentation;
use oi_kit_inference_core::cache::StateTensorRole;
use oi_kit_inference_nn::{
    CausalDepthwiseConvolution, CausalDepthwiseConvolutionSpec, Error, GatedDeltaHeadGeometry,
    GatedDeltaScanInput, HeadExpansion, LinearOperator, LinearSpec, NeuralBackend,
    OutputGateActivation, Parameter, ParameterSpec, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::RuntimeStateComponents;

const COMMON_OPERATORS: oi_kit_inference_nn::NeuralOperatorCapabilities = {
    use oi_kit_inference_nn::NeuralOperatorCapabilities as C;
    C::SIGMOID
        .union(C::SOFTPLUS)
        .union(C::OUTPUT_GATED_GROUP_RMS_NORM)
        .union(C::GATED_DELTA_SCAN)
        .union(C::BROADCAST_TO)
        .union(C::CAST_FLOAT)
};

/// Optional mechanisms for log-transition arithmetic, including FP32 boundaries.
pub const REQUIRED_OPERATORS: oi_kit_inference_nn::NeuralOperatorCapabilities = COMMON_OPERATORS
    .union(oi_kit_inference_nn::NeuralOperatorCapabilities::EXP)
    .union(oi_kit_inference_nn::NeuralOperatorCapabilities::L2_NORMALIZE);

/// Parameter and activation conventions for one gated-delta mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedDeltaArithmetic {
    /// Store log transition magnitude, add epsilon to the squared norm, and scale the query.
    LogTransition,
    /// Store negative transition directly, evaluate L2 via RMS, and scale the scan output.
    NegativeTransition,
}

impl GatedDeltaArithmetic {
    /// Forward operators needed by this arithmetic convention.
    pub const fn required_operators(self) -> oi_kit_inference_nn::NeuralOperatorCapabilities {
        match self {
            Self::LogTransition => REQUIRED_OPERATORS,
            Self::NegativeTransition => COMMON_OPERATORS
                .union(oi_kit_inference_nn::NeuralOperatorCapabilities::RMS_NORM_WITHOUT_WEIGHT),
        }
    }
}

/// Exact parameter identities, formats, geometry and arithmetic for a mixer.
#[derive(Debug, Clone)]
pub struct GatedDeltaMixerSpec {
    /// Checked independent key/value axes, including value-head expansion.
    pub geometry: GatedDeltaHeadGeometry,
    /// Component-major query, key and value projection.
    pub input_qkv: LinearSpec,
    /// Per-value-channel output gate projection.
    pub input_gate: LinearSpec,
    /// Per-value-head update projection, followed by sigmoid.
    pub input_beta: LinearSpec,
    /// Per-value-head log-decay projection, followed by biased softplus.
    pub input_decay: LinearSpec,
    /// Causal convolution over the component-major projection.
    pub convolution: CausalDepthwiseConvolutionSpec,
    /// Per-value-head softplus bias.
    pub decay_bias: ParameterSpec,
    /// Per-value-head transition parameter in the declared arithmetic convention.
    pub transition: ParameterSpec,
    /// Per-value-dimension RMS scale shared by heads.
    pub normalization_weight: ParameterSpec,
    /// Projection from value heads back to the residual width.
    pub output: LinearSpec,
    /// The output projection stores columns in [repeat, key head, value dimension] order.
    pub tiled_output_heads: bool,
    /// Epsilon for query/key L2 normalization.
    pub l2_epsilon: f32,
    /// Transition storage and recurrent activation arithmetic.
    pub arithmetic: GatedDeltaArithmetic,
    /// Additive epsilon for output RMS normalization.
    pub output_epsilon: f32,
    /// Gate activation applied after output normalization.
    pub output_gate: OutputGateActivation,
    /// Rounding boundary between normalization and learned scaling.
    pub output_arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
}

impl oi_kit_inference_nn::DeclareLogicalParameters for GatedDeltaMixerSpec {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<oi_kit_inference_nn::LogicalParameterDeclaration<'_>>, Error> {
        use oi_kit_inference_nn::{LogicalParameterDeclaration as D, LogicalParameterRole as R};
        self.validate_geometry()?;
        let mut declarations = Vec::new();
        for projection in [
            &self.input_qkv,
            &self.input_gate,
            &self.input_beta,
            &self.input_decay,
            &self.output,
        ] {
            declarations.extend(projection.logical_parameters()?);
        }
        declarations.extend(self.convolution.logical_parameters()?);
        declarations.extend([
            D::new(
                &self.decay_bias,
                &[self.geometry.value_heads()],
                R::RecurrentBias,
            )?,
            D::new(
                &self.transition,
                &[self.geometry.value_heads()],
                R::RecurrentTransition,
            )?,
            D::new(
                &self.normalization_weight,
                &[self.geometry.value_dimensions()],
                R::Normalization,
            )?,
        ]);
        oi_kit_inference_nn::validate_logical_parameter_topology(&declarations)
            .map_err(Error::from)?;
        Ok(declarations)
    }
}

impl GatedDeltaMixerSpec {
    /// Each stored output-column segment is partitioned across the same key heads.
    pub(crate) fn output_column_segments(&self) -> impl Iterator<Item = std::ops::Range<usize>> {
        let width = self.geometry.value_width() as usize;
        let segment = if self.tiled_output_heads {
            self.geometry.key_heads() as usize * self.geometry.value_dimensions() as usize
        } else {
            width
        };
        (0..width)
            .step_by(segment)
            .map(move |start| start..start + segment)
    }

    /// Declares exactly the rank-local mutable components consumed by this mixer.
    pub fn state_policy(&self) -> Result<oi_kit_inference_core::cache::LayerCachePolicy, Error> {
        self.validate()?;
        GatedDeltaStateGeometry {
            heads: self.geometry,
            kernel: self.convolution.kernel_size,
            dilation: self.convolution.dilation,
        }
        .state_policy()
    }

    /// Validates the full construction before backend parameter allocation.
    pub fn validate(&self) -> Result<(), Error> {
        oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(self).map(|_| ())
    }

    fn validate_geometry(&self) -> Result<(), Error> {
        for epsilon in [self.l2_epsilon, self.output_epsilon] {
            if !epsilon.is_finite() || epsilon <= 0.0 {
                return Err(Error::backend(
                    "gated-delta normalization epsilon must be finite and positive",
                ));
            }
        }
        let value = self.geometry.value_width();
        let qkv = self.geometry.qkv_width()?;
        let hidden = self.input_qkv.input;
        if hidden <= 0 {
            return Err(Error::backend("gated-delta input width must be positive"));
        }
        for (spec, input, output) in [
            (&self.input_qkv, hidden, qkv),
            (&self.input_gate, hidden, value),
            (&self.input_beta, hidden, self.geometry.value_heads()),
            (&self.input_decay, hidden, self.geometry.value_heads()),
            (&self.output, value, hidden),
        ] {
            if spec.input != input || spec.output != output {
                return Err(Error::backend("gated-delta projection geometry mismatch"));
            }
            spec.format.validate_for_weight(&spec.weight)?;
        }
        self.convolution.validate()?;
        if self.convolution.channels != qkv {
            return Err(Error::backend(
                "gated-delta convolution channels must match QKV width",
            ));
        }
        Ok(())
    }
}

/// One recurrent gated-delta attention operator.
#[derive(Debug, Clone, oi_kit_inference_nn::Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct GatedDeltaMixer<B: NeuralBackend> {
    #[parameter(skip)]
    arithmetic: GatedDeltaArithmetic,
    #[parameter(skip)]
    l2_epsilon: f32,
    #[parameter(skip)]
    output_epsilon: f32,
    #[parameter(skip)]
    output_gate: OutputGateActivation,
    #[parameter(skip)]
    output_arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
    #[parameter(skip)]
    key_heads: i32,
    #[parameter(skip)]
    value_heads: i32,
    #[parameter(skip)]
    key_head_dim: i32,
    #[parameter(skip)]
    value_head_dim: i32,
    #[parameter(skip)]
    key_width: i32,
    #[parameter(skip)]
    value_width: i32,
    #[parameter(skip)]
    tiled_output_heads: bool,
    input_qkv: B::Linear,
    input_gate: B::Linear,
    input_beta: B::Linear,
    input_decay: B::Linear,
    convolution: CausalDepthwiseConvolution<B>,
    /// Per-value-head decay bias.
    pub decay_bias: Parameter<B::Tensor>,
    /// Per-value-head transition parameter.
    pub transition: Parameter<B::Tensor>,
    /// Learned gated-normalization scale.
    pub normalization_weight: Parameter<B::Tensor>,
    output: B::Linear,
}

impl<B: NeuralBackend> GatedDeltaMixer<B> {
    /// Constructs one mixer from exact family-authored parameter specifications.
    pub fn new(
        spec: GatedDeltaMixerSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        spec.validate()?;
        B::require_operator_capabilities(
            "gated-delta mixer",
            spec.arithmetic.required_operators(),
        )?;
        Ok(Self {
            arithmetic: spec.arithmetic,
            key_heads: spec.geometry.key_heads(),
            value_heads: spec.geometry.value_heads(),
            key_head_dim: spec.geometry.key_dimensions(),
            value_head_dim: spec.geometry.value_dimensions(),
            key_width: spec.geometry.key_width(),
            value_width: spec.geometry.value_width(),
            tiled_output_heads: spec.tiled_output_heads,
            l2_epsilon: spec.l2_epsilon,
            output_epsilon: spec.output_epsilon,
            output_gate: spec.output_gate,
            output_arithmetic: spec.output_arithmetic,
            input_qkv: B::linear(spec.input_qkv, context)?,
            input_gate: B::linear(spec.input_gate, context)?,
            input_beta: B::linear(spec.input_beta, context)?,
            input_decay: B::linear(spec.input_decay, context)?,
            convolution: CausalDepthwiseConvolution::new(spec.convolution, context)?,
            decay_bias: Parameter::unloaded(
                spec.decay_bias,
                &[spec.geometry.value_heads()],
                context,
            )?,
            transition: Parameter::unloaded(
                spec.transition,
                &[spec.geometry.value_heads()],
                context,
            )?,
            normalization_weight: Parameter::unloaded(
                spec.normalization_weight,
                &[spec.geometry.value_dimensions()],
                context,
            )?,
            output: B::linear(spec.output, context)?,
        })
    }

    /// Executes recurrent attention and replaces convolution/recurrent state.
    pub fn forward<S>(
        &mut self,
        input: &B::Tensor,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: RuntimeStateComponents<B>,
    {
        self.forward_instrumented(
            input,
            state,
            context,
            &mut ComponentInstrumentation::disabled(),
        )
    }

    /// Executes the same recurrence with component hooks on consumed channels.
    pub fn forward_instrumented<S>(
        &mut self,
        input: &B::Tensor,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error>
    where
        S: RuntimeStateComponents<B>,
    {
        self.forward_inner(input, state, context, instrumentation, None)
    }

    fn forward_inner<S>(
        &mut self,
        input: &B::Tensor,
        state: &mut S,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
        parallel: Option<&B::ParallelContext>,
    ) -> Result<B::Tensor, Error>
    where
        S: RuntimeStateComponents<B>,
    {
        let shape = input.shape();
        if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 {
            return Err(Error::backend(format!(
                "linear attention expects [batch, sequence, hidden], got {shape:?}"
            )));
        }
        let (batch, sequence) = (shape[0], shape[1]);
        let projected = self.input_qkv.forward(input, context)?;
        instrumentation.observe("mixer.qkv.projected", &projected)?;
        let projected = if self.convolution.history_len() == 0 {
            self.convolution.forward(&projected, None, context)?.output
        } else {
            let history = state
                .fixed_component(StateTensorRole::Convolution { slot: 0 })
                .map_err(Error::backend)?;
            let output = self
                .convolution
                .forward(&projected, history.as_ref(), context)?;
            *history = output.history;
            output.output
        };
        instrumentation.observe("mixer.qkv.convolved", &projected)?;
        let activation_dtype = projected
            .element_type()
            .ok_or_else(|| Error::backend("gated-delta activation dtype is unavailable"))?;
        let query = projected
            .index(
                &[
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Range(0, self.key_width),
                ],
                context,
            )?
            .reshape(
                &[batch, sequence, self.key_heads, self.key_head_dim],
                context,
            )?
            .cast_float(TensorElementType::F32, context)?;
        let key = projected
            .index(
                &[
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Range(self.key_width, 2 * self.key_width),
                ],
                context,
            )?
            .reshape(
                &[batch, sequence, self.key_heads, self.key_head_dim],
                context,
            )?
            .cast_float(TensorElementType::F32, context)?;
        let value = projected
            .index(
                &[
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::Range(
                        2 * self.key_width,
                        2 * self.key_width + self.value_width,
                    ),
                ],
                context,
            )?
            .reshape(
                &[batch, sequence, self.value_heads, self.value_head_dim],
                context,
            )?;
        let expansion = HeadExpansion {
            axis: 2,
            source_heads: self.key_heads,
            target_heads: self.value_heads,
        };
        let head_dim = self.key_head_dim as f32;
        let scale = head_dim.sqrt().recip();
        let normalize = |value| match self.arithmetic {
            GatedDeltaArithmetic::LogTransition => B::l2_normalize(value, self.l2_epsilon, context),
            GatedDeltaArithmetic::NegativeTransition => {
                // GGUF evaluates x / sqrt(sum(x²) + epsilon) in two FP32 steps.
                B::rms_norm_without_weight(value, self.l2_epsilon / head_dim, context)?
                    .multiply_scalar(scale, context)
            }
        };
        let query = B::expand_heads(&normalize(&query)?, expansion, context)?;
        let query = match self.arithmetic {
            GatedDeltaArithmetic::LogTransition => query.multiply_scalar(scale, context)?,
            GatedDeltaArithmetic::NegativeTransition => query,
        };
        let key = B::expand_heads(&normalize(&key)?, expansion, context)?;
        let beta = {
            let projected = self.input_beta.forward(input, context)?;
            instrumentation.observe("mixer.update.projected", &projected)?;
            B::sigmoid(projected, context)?
        };
        let decay_bias = self
            .decay_bias
            .as_ref()
            .cast_float(TensorElementType::F32, context)?
            .reshape(&[1, 1, self.value_heads], context)?;
        let transition = self
            .transition
            .as_ref()
            .cast_float(TensorElementType::F32, context)?;
        let transition = match self.arithmetic {
            GatedDeltaArithmetic::LogTransition => {
                B::exp(transition, context)?.multiply_scalar(-1.0, context)?
            }
            GatedDeltaArithmetic::NegativeTransition => transition,
        };
        let decay = B::softplus(
            {
                let projected = self.input_decay.forward(input, context)?;
                instrumentation.observe("mixer.decay.projected", &projected)?;
                projected
                    .cast_float(TensorElementType::F32, context)?
                    .add(&decay_bias, context)?
            },
            1.0,
            context,
        )?
        .multiply(&transition, context)?;
        let scan = {
            let recurrent = state
                .fixed_component(StateTensorRole::Recurrent)
                .map_err(Error::backend)?;
            B::gated_delta_scan(
                GatedDeltaScanInput {
                    query: &query,
                    key: &key,
                    value: &value,
                    log_decay: &decay,
                    beta: &beta,
                    initial_state: recurrent.as_ref(),
                },
                context,
            )?
        };
        *state
            .fixed_component(StateTensorRole::Recurrent)
            .map_err(Error::backend)? = Some(scan.state);
        state.advance_fixed(sequence).map_err(Error::backend)?;
        let gate = {
            let projected = self.input_gate.forward(input, context)?;
            instrumentation.observe("mixer.gate.projected", &projected)?;
            projected.reshape(
                &[batch, sequence, self.value_heads, self.value_head_dim],
                context,
            )?
        };
        let output = match self.arithmetic {
            GatedDeltaArithmetic::LogTransition => scan.output,
            GatedDeltaArithmetic::NegativeTransition => {
                scan.output.multiply_scalar(scale, context)?
            }
        };
        let normalized = B::output_gated_group_rms_norm(
            &output.cast_float(activation_dtype, context)?,
            &gate,
            self.normalization_weight.as_ref(),
            1,
            self.output_epsilon,
            self.output_gate,
            self.output_arithmetic,
            context,
        )?
        .reshape(&[batch, sequence, self.value_width], context)?;
        let channels = instrumentation.apply("mixer.channels", normalized)?;
        // Contract in the projection's stored column order, including on each TP rank.
        let channels = if self.tiled_output_heads {
            channels
                .reshape(
                    &[
                        batch,
                        sequence,
                        self.key_heads,
                        self.value_heads / self.key_heads,
                        self.value_head_dim,
                    ],
                    context,
                )?
                .transpose_axes(&[0, 1, 3, 2, 4], context)?
                .reshape(&[batch, sequence, self.value_width], context)?
        } else {
            channels
        };
        instrumentation.project::<B>(
            "mixer.write_input",
            &mut self.output,
            &channels,
            parallel,
            context,
        )
    }
}

impl<B: NeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend> GatedDeltaMixer<B> {
    /// Executes the same recurrence with one row-parallel output reduction.
    pub fn forward_parallel<S>(
        &mut self,
        input: &B::Tensor,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: RuntimeStateComponents<B>,
    {
        self.forward_parallel_instrumented(
            input,
            state,
            parallel,
            context,
            &mut ComponentInstrumentation::disabled(),
        )
    }

    /// Executes observed recurrent channels with one row-parallel reduction.
    pub fn forward_parallel_instrumented<S>(
        &mut self,
        input: &B::Tensor,
        state: &mut S,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error>
    where
        S: RuntimeStateComponents<B>,
    {
        self.forward_inner(input, state, context, instrumentation, Some(parallel))
    }
}
