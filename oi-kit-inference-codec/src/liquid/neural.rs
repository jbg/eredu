//! LiquidCodec neural equations, retained source slots and caller-owned state.
use super::{Analysis, Config, QuantizerSpec, ScalarDecoder, ScalarEncoder, Synthesis};
use crate::{spectral::OverlapAddStream, streaming::StreamPhase, Error};
use oi_kit_inference_core::{
    cache::{LayerCachePolicy, StateTensorRole},
    AttentionPolicy, LayerSchedule,
};
use oi_kit_inference_nn::{
    AttentionCache, AttentionRequest, DeclareLogicalParameters, GatedShortConvolution,
    GatedShortConvolutionSpec, Index, LinearOperator, LinearSpec, LogicalParameterDeclaration,
    LogicalParameterRole, NeuralBackend, NormalizationConstructionSpec, NormalizationOperator,
    Parameter, ParameterSpec, Parameterized, RotaryOperator, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::{LayerRuntimeState, RuntimeStateComponents, StateLayout};

#[path = "decoder_policy.rs"]
mod policy;
pub use policy::{DecoderExecution, DecoderModule, PolicyDecoder};

const LAYERS: usize = 8;
const WIDTH: i32 = 512;
const HEADS: i32 = 8;
const KV: i32 = 2;
const HEAD: i32 = 64;
const INNER: i32 = 2304;
const CONTEXT: i32 = 131_072;

fn invalid(s: impl Into<String>) -> Error {
    Error::InvalidShape(s.into())
}
fn parameter(s: impl Into<String>) -> Result<ParameterSpec, Error> {
    ParameterSpec::trainable(s.into()).map_err(|e| invalid(e.to_string()))
}
fn linear(root: &str, input: i32, output: i32, bias: bool) -> Result<LinearSpec, Error> {
    Ok(LinearSpec {
        input,
        output,
        weight: parameter(format!("{root}.weight"))?,
        bias: bias
            .then(|| parameter(format!("{root}.bias")))
            .transpose()?,
        format: oi_kit_inference_nn::LinearFormatSpec::unscaled(
            oi_kit_inference_checkpoint::LinearFormat::Dense,
        )?,
    })
}
fn norm(root: &str, dimensions: i32) -> Result<NormalizationConstructionSpec, Error> {
    Ok(NormalizationConstructionSpec::learned(
        dimensions,
        1e-5,
        parameter(format!("{root}.weight"))?,
    ))
}
fn attention_layer(i: usize) -> bool {
    matches!(i, 2 | 4 | 6)
}

/// Semantic ownership identity of one neural or projection invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Convolutional spectral front end.
    Frontend,
    /// One causal encoder backbone block.
    EncoderBlock(usize),
    /// Encoder final normalization and quantizer-width projection.
    EncoderOutput,
    /// Learned finite-scalar projections.
    Quantizer,
    /// Latent-to-decoder-width projection.
    DecoderInput,
    /// One causal decoder backbone block.
    DecoderBlock(usize),
    /// Decoder normalization, polar projection and retained synthesis window.
    DecoderOutput,
}

/// Independent parameter ownership in the synthesis-only graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderUnit {
    /// Codebook output projection without the encoder-side quantizer weights.
    QuantizerOutput,
    /// Latent-to-decoder-width projection.
    Input,
    /// One causal decoder backbone block.
    Block(usize),
    /// Final normalization, polar projection and synthesis window.
    Output,
}

#[derive(Debug, Clone)]
struct AttentionSpec {
    projections: oi_kit_inference_nn::SelfAttentionProjectionSpec,
    query_norm: NormalizationConstructionSpec,
    key_norm: NormalizationConstructionSpec,
    gate: LinearSpec,
}
#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Keep each mixer construction specification inline in the block topology"
)]
enum MixerSpec {
    Attention(AttentionSpec),
    Convolution(GatedShortConvolutionSpec),
}
#[derive(Debug, Clone)]
struct BlockSpec {
    mixer: MixerSpec,
    norms: [NormalizationConstructionSpec; 4],
    feed_forward: oi_kit_inference_nn::SplitGatedProductSpec,
}
impl BlockSpec {
    fn new(root: &str, layer: usize) -> Result<Self, Error> {
        let p = format!("{root}.layers.{layer}");
        let mixer = if attention_layer(layer) {
            let p = format!("{p}.self_attn");
            MixerSpec::Attention(AttentionSpec {
                projections: oi_kit_inference_nn::SelfAttentionProjectionSpec::new(
                    oi_kit_inference_nn::AttentionHeadGeometry::new(HEADS, KV, HEAD, HEAD)?,
                    oi_kit_inference_nn::AttentionQueryLayout::QueryOnly,
                    linear(&format!("{p}.q_proj"), WIDTH, HEADS * HEAD, false)?,
                    linear(&format!("{p}.k_proj"), WIDTH, KV * HEAD, false)?,
                    linear(&format!("{p}.v_proj"), WIDTH, KV * HEAD, false)?,
                    linear(&format!("{p}.o_proj"), HEADS * HEAD, WIDTH, false)?,
                )?,
                query_norm: norm(&format!("{p}.q_norm"), HEAD)?,
                key_norm: norm(&format!("{p}.k_norm"), HEAD)?,
                gate: linear(&format!("{p}.gate_proj"), WIDTH, HEADS, false)?,
            })
        } else {
            MixerSpec::Convolution(GatedShortConvolutionSpec {
                input_dimensions: WIDTH,
                channels: WIDTH,
                output_dimensions: WIDTH,
                input_projection: linear(&format!("{p}.conv.in_proj"), WIDTH, 3 * WIDTH, false)?,
                output_projection: linear(&format!("{p}.conv.out_proj"), WIDTH, WIDTH, false)?,
                convolution: oi_kit_inference_nn::CausalDepthwiseConvolutionSpec {
                    arithmetic: oi_kit_inference_nn::ConvolutionArithmetic::Native,
                    dilation: 1,
                    channels: WIDTH,
                    kernel_size: 7,
                    weight: parameter(format!("{p}.conv.conv.weight"))?,
                    bias: None,
                    activation: oi_kit_inference_nn::ConvolutionActivation::Identity,
                },
            })
        };
        let f = format!("{p}.feed_forward");
        Ok(Self {
            mixer,
            norms: [
                norm(&format!("{p}.operator_norm"), WIDTH)?,
                norm(&format!("{p}.post_operator_norm"), WIDTH)?,
                norm(&format!("{p}.ffn_norm"), WIDTH)?,
                norm(&format!("{p}.post_ffn_norm"), WIDTH)?,
            ],
            feed_forward: oi_kit_inference_nn::SplitGatedProductSpec::new(
                linear(&format!("{f}.w1"), WIDTH, INNER, false)?,
                linear(&format!("{f}.w3"), WIDTH, INNER, false)?,
                linear(&format!("{f}.w2"), INNER, WIDTH, false)?,
                oi_kit_inference_nn::GatedProductPolicy::default(),
            )?,
        })
    }
}
impl DeclareLogicalParameters for BlockSpec {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, oi_kit_inference_nn::Error> {
        let mut p = self.norms.as_slice().logical_parameters()?;
        p.extend(self.feed_forward.logical_parameters()?);
        match &self.mixer {
            MixerSpec::Attention(s) => {
                p.extend(s.projections.logical_parameters()?);
                p.extend(s.query_norm.logical_parameters()?);
                p.extend(s.key_norm.logical_parameters()?);
                p.extend(s.gate.logical_parameters()?);
            }
            MixerSpec::Convolution(s) => p.extend(s.logical_parameters()?),
        }
        Ok(p)
    }
}

#[derive(Debug, Clone)]
struct ConvSpec {
    weight: ParameterSpec,
    bias: ParameterSpec,
    input: i32,
    output: i32,
    kernel: i32,
    stride: i32,
    padding: i32,
}
impl ConvSpec {
    fn new(
        root: &str,
        input: i32,
        output: i32,
        kernel: i32,
        stride: i32,
        padding: i32,
    ) -> Result<Self, Error> {
        Ok(Self {
            weight: parameter(format!("{root}.weight"))?,
            bias: parameter(format!("{root}.bias"))?,
            input,
            output,
            kernel,
            stride,
            padding,
        })
    }
}
impl DeclareLogicalParameters for ConvSpec {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, oi_kit_inference_nn::Error> {
        Ok(vec![
            LogicalParameterDeclaration::new(
                &self.weight,
                &[self.output, self.input, self.kernel],
                LogicalParameterRole::LinearWeight,
            )?,
            LogicalParameterDeclaration::new(
                &self.bias,
                &[self.output],
                LogicalParameterRole::LinearBias,
            )?,
        ])
    }
}

/// Complete SafeTensors parameter topology and independent encoder/decoder geometry.
#[derive(Debug, Clone)]
pub struct Declaration {
    config: Config,
    frontend: [ConvSpec; 3],
    encoder: Vec<BlockSpec>,
    decoder: Vec<BlockSpec>,
    encoder_norm: NormalizationConstructionSpec,
    decoder_norm: NormalizationConstructionSpec,
    to_quantizer: LinearSpec,
    from_quantizer: LinearSpec,
    polar: LinearSpec,
    window: ParameterSpec,
    quantizer: QuantizerSpec,
    encoder_state: StateLayout,
    decoder_state: StateLayout,
}
impl Declaration {
    pub(super) fn select_decoder_formats(
        &mut self,
        formats: &std::collections::BTreeMap<String, oi_kit_inference_checkpoint::LinearFormat>,
    ) -> Result<(), Error> {
        use oi_kit_inference_checkpoint::LinearFormat;
        use oi_kit_inference_nn::LinearFormatSpec;
        let project = |spec: &mut LinearSpec| -> Result<(), Error> {
            let name = spec.weight.id.as_str();
            let format = formats.get(name).copied().unwrap_or(LinearFormat::Dense);
            let root = name
                .strip_suffix(".weight")
                .ok_or_else(|| invalid("invalid matrix name"))?;
            spec.format = match format {
                LinearFormat::Dense | LinearFormat::GgufIQuant { .. } => {
                    LinearFormatSpec::unscaled(format)?
                }
                LinearFormat::Affine(_) => LinearFormatSpec::affine(
                    format,
                    parameter(format!("{root}.scales"))?,
                    parameter(format!("{root}.biases"))?,
                )?,
                _ => return Err(invalid("unsupported LiquidCodec GGUF matrix format")),
            }
            .with_arithmetic(spec.format.arithmetic())?;
            Ok(())
        };
        project(&mut self.from_quantizer)?;
        project(&mut self.polar)?;
        for block in &mut self.decoder {
            match &mut block.mixer {
                MixerSpec::Attention(spec) => {
                    project(&mut spec.projections.query)?;
                    project(&mut spec.projections.key)?;
                    project(&mut spec.projections.value)?;
                    project(&mut spec.projections.output)?;
                    project(&mut spec.gate)?;
                }
                MixerSpec::Convolution(spec) => {
                    project(&mut spec.input_projection)?;
                    project(&mut spec.output_projection)?;
                }
            }
            project(&mut block.feed_forward.gate)?;
            project(&mut block.feed_forward.up)?;
            project(&mut block.feed_forward.down)?;
        }
        Ok(())
    }

    /// Declares the neural codec without selecting a device or reopening an artifact.
    pub fn new(config: Config) -> Result<Self, Error> {
        config.validate()?;
        if config.encoder_dim != WIDTH {
            return Err(invalid(
                "LiquidCodec's released eight-head, 64-wide backbone requires width 512",
            ));
        }
        let mut window = parameter("decoder.istft.window")?;
        window.trainable = false;
        let s = Self {
            frontend: [
                ConvSpec::new(
                    "frontend.in_proj",
                    3 * (config.stft_n_fft / 2 + 1),
                    config.encoder_conv_dim,
                    1,
                    1,
                    0,
                )?,
                ConvSpec::new(
                    "frontend.conv",
                    config.encoder_conv_dim,
                    config.encoder_conv_dim,
                    3,
                    1,
                    2,
                )?,
                ConvSpec::new(
                    "frontend.out",
                    config.encoder_conv_dim,
                    WIDTH,
                    config.stft_frame_stack,
                    config.stft_frame_stack,
                    0,
                )?,
            ],
            encoder: (0..LAYERS)
                .map(|i| BlockSpec::new("encoder.lfm", i))
                .collect::<Result<_, _>>()?,
            decoder: (0..LAYERS)
                .map(|i| BlockSpec::new("decoder.lfm", i))
                .collect::<Result<_, _>>()?,
            encoder_norm: norm("encoder.lfm.embedding_norm", WIDTH)?,
            decoder_norm: norm("decoder.lfm.embedding_norm", WIDTH)?,
            to_quantizer: linear("to_quantizer", WIDTH, config.quantizer_dim, true)?,
            from_quantizer: linear("from_quantizer", config.quantizer_dim, WIDTH, true)?,
            polar: linear("decoder.lin", WIDTH, 2 * (config.stft_n_fft / 2 + 1), true)?,
            window,
            quantizer: QuantizerSpec::new(&config, "quantizer")?,
            encoder_state: state_layout(None)?,
            decoder_state: state_layout(Some(config.decoder_window))?,
            config,
        };
        oi_kit_inference_nn::validate_logical_parameter_topology(&s.logical_parameters()?)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(s)
    }
    /// Retained codec configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Backend-neutral causal encoder state geometry.
    pub fn encoder_state_layout(&self) -> &StateLayout {
        &self.encoder_state
    }
    /// Backend-neutral sliding decoder state geometry.
    pub fn decoder_state_layout(&self) -> &StateLayout {
        &self.decoder_state
    }
    /// Ordered, independent learned unit identities.
    pub fn units(&self) -> impl Iterator<Item = Unit> {
        std::iter::once(Unit::Frontend)
            .chain((0..LAYERS).map(Unit::EncoderBlock))
            .chain([Unit::EncoderOutput, Unit::Quantizer, Unit::DecoderInput])
            .chain((0..LAYERS).map(Unit::DecoderBlock))
            .chain([Unit::DecoderOutput])
    }
    /// Source identities and shapes owned by one independent learned unit.
    pub fn unit_parameters(
        &self,
        unit: Unit,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        let mut p = Vec::new();
        match unit {
            Unit::Frontend => p.extend(self.frontend.as_slice().logical_parameters()?),
            Unit::EncoderBlock(i) => p.extend(
                self.encoder
                    .get(i)
                    .ok_or_else(|| invalid("codec encoder layer out of range"))?
                    .logical_parameters()?,
            ),
            Unit::DecoderBlock(i) => p.extend(
                self.decoder
                    .get(i)
                    .ok_or_else(|| invalid("codec decoder layer out of range"))?
                    .logical_parameters()?,
            ),
            Unit::EncoderOutput => {
                p.extend(self.encoder_norm.logical_parameters()?);
                p.extend(self.to_quantizer.logical_parameters()?);
            }
            Unit::Quantizer => p.extend(self.quantizer.logical_parameters()?),
            Unit::DecoderInput => p.extend(self.from_quantizer.logical_parameters()?),
            Unit::DecoderOutput => {
                p.extend(self.decoder_norm.logical_parameters()?);
                p.extend(self.polar.logical_parameters()?);
                p.push(LogicalParameterDeclaration::new(
                    &self.window,
                    &[self.config.stft_n_fft],
                    LogicalParameterRole::Normalization,
                )?);
            }
        }
        Ok(p)
    }

    /// Synthesis units in execution order.
    pub fn decoder_units(&self) -> impl Iterator<Item = DecoderUnit> {
        self.quantizer
            .output
            .is_some()
            .then_some(DecoderUnit::QuantizerOutput)
            .into_iter()
            .chain(std::iter::once(DecoderUnit::Input))
            .chain((0..self.decoder.len()).map(DecoderUnit::Block))
            .chain(std::iter::once(DecoderUnit::Output))
    }

    /// Exact parameters owned by one synthesis unit.
    pub fn decoder_unit_parameters(
        &self,
        unit: DecoderUnit,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        match unit {
            DecoderUnit::QuantizerOutput => Ok(self
                .quantizer
                .output
                .as_ref()
                .ok_or_else(|| invalid("codec has no quantizer output projection"))?
                .logical_parameters()?),
            DecoderUnit::Input => self.unit_parameters(Unit::DecoderInput),
            DecoderUnit::Block(layer) => self.unit_parameters(Unit::DecoderBlock(layer)),
            DecoderUnit::Output => self.unit_parameters(Unit::DecoderOutput),
        }
    }

    /// Canonical learned weights and synthesis buffer required for decode.
    pub fn decoder_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        let mut parameters = Vec::new();
        for unit in self.decoder_units() {
            parameters.extend(self.decoder_unit_parameters(unit)?);
        }
        Ok(parameters)
    }
    /// Exact official floating SafeTensors schema, including the F32 synthesis buffer.
    pub fn safetensors_plan(
        &self,
    ) -> Result<oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan, Error> {
        use oi_kit_inference_checkpoint::schema::*;
        let constraints = self
            .logical_parameters()?
            .into_iter()
            .map(|p| {
                let name = p.parameter.id.to_string();
                let mut aliases = Vec::new();
                if let Some(s) = name.strip_prefix("frontend.") {
                    aliases.push(format!("_frontend.{s}"));
                }
                if let Some(s) = name.strip_prefix("quantizer.") {
                    aliases.push(format!("quantizer.fsq.{s}"));
                }
                let dtype = if name == "decoder.istft.window" {
                    StoredDtypeConstraint::Exact(oi_kit_inference_checkpoint::StoredDtype::F32)
                } else {
                    StoredDtypeConstraint::Floating
                };
                SafetensorsTensorConstraint::required(name, p.shape, dtype).with_aliases(aliases)
            })
            .collect();
        SafetensorsCheckpointPlan::new(
            "LiquidCodec neural codec",
            constraints,
            vec![],
            CatalogPolicy::strict(),
        )
        .map_err(|e| invalid(e.to_string()))
    }
}
impl DeclareLogicalParameters for Declaration {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, oi_kit_inference_nn::Error> {
        let mut p = Vec::new();
        for unit in self.units() {
            p.extend(
                self.unit_parameters(unit)
                    .map_err(oi_kit_inference_nn::Error::backend_source)?,
            );
        }
        Ok(p)
    }
}
fn state_layout(window: Option<i32>) -> Result<StateLayout, Error> {
    use oi_kit_inference_core::cache::{
        MutableStateResidency, StateTensorDimension as D, StateTensorDtype, StateTensorPolicy,
    };
    let mut policies = Vec::new();
    for i in 0..LAYERS {
        policies.push(if attention_layer(i) {
            LayerCachePolicy::key_value(
                match window {
                    Some(w) => {
                        AttentionPolicy::sliding(w as u32).map_err(|e| invalid(e.to_string()))?
                    }
                    None => AttentionPolicy::Full,
                },
                KV,
                HEAD,
            )
            .map_err(|e| invalid(e.to_string()))?
        } else {
            LayerCachePolicy::fixed_only(vec![StateTensorPolicy::new(
                StateTensorRole::Convolution { slot: 0 },
                vec![
                    D::Batch,
                    D::fixed(6).map_err(|e| invalid(e.to_string()))?,
                    D::fixed(WIDTH).map_err(|e| invalid(e.to_string()))?,
                ],
                StateTensorDtype::Floating,
                MutableStateResidency::AlwaysDeviceMutable,
            )
            .map_err(|e| invalid(e.to_string()))?])
            .map_err(|e| invalid(e.to_string()))?
        });
    }
    Ok(StateLayout::new(LayerSchedule::new(LAYERS, policies)?)?)
}

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "T")]
struct Conv<T: Tensor> {
    weight: Parameter<T>,
    bias: Parameter<T>,
    #[parameter(skip)]
    spec: ConvSpec,
}
impl<T: Tensor> Conv<T> {
    fn new(spec: ConvSpec, ctx: &T::Context) -> Result<Self, Error> {
        Ok(Self {
            weight: Parameter::unloaded(
                spec.weight.clone(),
                &[spec.output, spec.input, spec.kernel],
                ctx,
            )?,
            bias: Parameter::unloaded(spec.bias.clone(), &[spec.output], ctx)?,
            spec,
        })
    }
    fn forward(&self, x: &T, ctx: &T::Context) -> Result<T, Error> {
        let weight = self.weight.as_ref().transpose_axes(&[0, 2, 1], ctx)?;
        let y = T::conv1d(
            &x.transpose_axes(&[0, 2, 1], ctx)?,
            &weight,
            self.spec.stride,
            self.spec.padding,
            1,
            1,
            ctx,
        )?;
        Ok(y.add(self.bias.as_ref(), ctx)?
            .transpose_axes(&[0, 2, 1], ctx)?)
    }
}
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
struct Attention<B: NeuralBackend> {
    q: B::Linear,
    k: B::Linear,
    v: B::Linear,
    o: B::Linear,
    gate: B::Linear,
    qn: B::Normalization,
    kn: B::Normalization,
    rope: B::Rotary,
    #[parameter(skip)]
    window: Option<i32>,
}
impl<B: NeuralBackend> Attention<B> {
    fn new(
        s: AttentionSpec,
        window: Option<i32>,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Ok(Self {
            q: B::linear(s.projections.query, ctx)?,
            k: B::linear(s.projections.key, ctx)?,
            v: B::linear(s.projections.value, ctx)?,
            o: B::linear(s.projections.output, ctx)?,
            gate: B::linear(s.gate, ctx)?,
            qn: B::normalization(s.query_norm, ctx)?,
            kn: B::normalization(s.key_norm, ctx)?,
            rope: B::rotary(
                oi_kit_inference_nn::RotarySpec {
                    arithmetic: oi_kit_inference_nn::RotaryArithmetic::Float32Products,
                    dimensions: HEAD,
                    base: 1_000_000.0,
                    traditional: false,
                    algorithm: oi_kit_inference_nn::RotaryAlgorithm::ZeroTail {
                        rotary_fraction: 1.0,
                    },
                }
                .prepare()?,
                ctx,
            )?,
            window,
        })
    }
    fn forward<C: AttentionCache<B::Tensor>>(
        &mut self,
        x: &B::Tensor,
        state: &mut C,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let (batch, time) = (x.dim(0), x.dim(1));
        let offset = state.offset();
        let q = self
            .q
            .forward(x, ctx)?
            .reshape(&[batch, time, HEADS, HEAD], ctx)?
            .transpose_axes(&[0, 2, 1, 3], ctx)?;
        let k = self
            .k
            .forward(x, ctx)?
            .reshape(&[batch, time, KV, HEAD], ctx)?
            .transpose_axes(&[0, 2, 1, 3], ctx)?;
        let v = self
            .v
            .forward(x, ctx)?
            .reshape(&[batch, time, KV, HEAD], ctx)?
            .transpose_axes(&[0, 2, 1, 3], ctx)?;
        let q = self.qn.forward(&q, ctx)?;
        let k = self.kn.forward(&k, ctx)?;
        let q = self
            .rope
            .forward(&q, oi_kit_inference_nn::RotaryPosition::Offset(offset), ctx)?;
        let k = self
            .rope
            .forward(&k, oi_kit_inference_nn::RotaryPosition::Offset(offset), ctx)?;
        let (k, v) = state.update_for_attention(k, v, ctx)?;
        let mask = if self.window.is_none() && time > 1 {
            Some(B::causal_mask(time, offset, None, ctx)?)
        } else {
            None
        };
        let request = AttentionRequest {
            arithmetic: oi_kit_inference_nn::AttentionArithmetic::InputScores,
            queries: q,
            keys: k,
            values: v,
            scale: (HEAD as f32).powf(-0.5),
            softcap: None,
            mask: mask.as_ref(),
            sinks: None,
        };
        let attended = if let Some(w) = self.window.filter(|_| time > 1) {
            B::sliding_window_attention_with_sinks(request, w, offset, ctx)?
                .reshape(&[batch, time, HEADS, HEAD], ctx)?
        } else {
            state
                .attention(request, ctx)?
                .transpose_axes(&[0, 2, 1, 3], ctx)?
        };
        let gate = B::sigmoid(self.gate.forward(x, ctx)?, ctx)?.expand_dims(-1, ctx)?;
        let attended = attended
            .multiply(&gate, ctx)?
            .reshape(&[batch, time, WIDTH], ctx)?;
        Ok(self.o.forward(&attended, ctx)?)
    }
}
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
#[allow(
    clippy::large_enum_variant,
    reason = "Parameterized derives traverse concrete mixer fields directly"
)]
enum Mixer<B: NeuralBackend> {
    Attention(Attention<B>),
    Convolution(GatedShortConvolution<B>),
}
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
/// Independently constructible codec backbone block with caller-owned layer state.
pub struct BackboneBlock<B: NeuralBackend> {
    mixer: Mixer<B>,
    norms: Vec<B::Normalization>,
    gate: B::Linear,
    up: B::Linear,
    down: B::Linear,
    #[parameter(skip)]
    policy: oi_kit_inference_nn::GatedProductPolicy,
}
impl<B: NeuralBackend> BackboneBlock<B> {
    /// Constructs exactly one retained encoder or decoder block.
    pub fn new(
        declaration: &Declaration,
        unit: Unit,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let (spec, window) = match unit {
            Unit::EncoderBlock(i) => (declaration.encoder.get(i), None),
            Unit::DecoderBlock(i) => (
                declaration.decoder.get(i),
                Some(declaration.config.decoder_window),
            ),
            _ => return Err(invalid("codec backbone construction requires a block unit")),
        };
        Self::from_spec(
            spec.ok_or_else(|| invalid("codec backbone block out of range"))?
                .clone(),
            window,
            ctx,
        )
    }

    fn from_spec(
        s: BlockSpec,
        window: Option<i32>,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Ok(Self {
            mixer: match s.mixer {
                MixerSpec::Attention(s) => Mixer::Attention(Attention::new(s, window, ctx)?),
                MixerSpec::Convolution(s) => {
                    Mixer::Convolution(GatedShortConvolution::new(s, ctx)?)
                }
            },
            norms: s
                .norms
                .into_iter()
                .map(|n| B::normalization(n, ctx))
                .collect::<Result<_, _>>()?,
            gate: B::linear(s.feed_forward.gate, ctx)?,
            up: B::linear(s.feed_forward.up, ctx)?,
            down: B::linear(s.feed_forward.down, ctx)?,
            policy: s.feed_forward.policy,
        })
    }
    /// Advances one layer using the same equations as resident codec composition.
    /// A control owner supplies transaction state and establishes native completion.
    pub fn forward<C>(
        &mut self,
        x: &B::Tensor,
        state: &mut C,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let n = self.norms[0].forward(x, ctx)?;
        let mixed = match &mut self.mixer {
            Mixer::Attention(a) => a.forward(&n, state, ctx)?,
            Mixer::Convolution(c) => {
                let role = StateTensorRole::Convolution { slot: 0 };
                let y = c.forward(&n, state.fixed_component(role)?.as_ref(), ctx)?;
                *state.fixed_component(role)? = y.history;
                state.advance_fixed(x.dim(1))?;
                y.output
            }
        };
        let hidden = x.add(&self.norms[1].forward(&mixed, ctx)?, ctx)?;
        let n = self.norms[2].forward(&hidden, ctx)?;
        let product = B::gated_product(
            self.gate.forward(&n, ctx)?,
            self.up.forward(&n, ctx)?,
            self.policy,
            ctx,
        )?;
        let branch = self.down.forward(&product, ctx)?;
        Ok(hidden.add(&self.norms[3].forward(&branch, ctx)?, ctx)?)
    }
}

/// Caller-owned neural decoder state plus independent overlap-add continuation.
/// Native completion, transactional rollback and snapshot isolation remain the
/// responsibility of the shared execution/control owner that supplies `S`.
#[derive(Debug)]
pub struct DecoderState<S, T: Tensor> {
    neural: S,
    overlap: OverlapAddStream<T>,
    config: Config,
    batch: i32,
}

impl<S, T> oi_kit_inference_runtime::execution_control::SnapshotValue for DecoderState<S, T>
where
    S: oi_kit_inference_runtime::execution_control::SnapshotValue,
    T: Tensor + oi_kit_inference_runtime::execution_control::SnapshotValue,
{
    fn estimate_snapshot_value(
        &self,
    ) -> Result<
        oi_kit_inference_core::execution_control::SnapshotEstimate,
        oi_kit_inference_core::BackendFailure,
    > {
        use oi_kit_inference_core::execution_control::SnapshotEstimate;
        let model_type_bytes = self.config.model_type.capacity() as u64;
        oi_kit_inference_runtime::execution_control::snapshot_value_estimate::<Self>([
            self.neural.estimate_snapshot_value(),
            self.overlap.estimate_snapshot_value(),
            self.config.fsq_levels.estimate_snapshot_value(),
            Ok(SnapshotEstimate {
                retained_bytes: model_type_bytes,
                copy_bytes: model_type_bytes,
            }),
        ])
    }

    fn copy_snapshot_value(
        &self,
        retention: &oi_kit_inference_runtime::execution_control::SnapshotRetention,
    ) -> Result<Self, oi_kit_inference_core::BackendFailure> {
        Ok(Self {
            neural: self.neural.copy_snapshot_value(retention)?,
            overlap: self.overlap.copy_snapshot_value(retention)?,
            config: self.config.clone(),
            batch: self.batch,
        })
    }
}
impl<S, T: Tensor> DecoderState<S, T> {
    /// Branches the caller-owned neural continuation and shares immutable overlap roots.
    /// The supplied operation must isolate every mutable neural cache component.
    pub fn try_branch<E>(&self, branch: impl FnOnce(&S) -> Result<S, E>) -> Result<Self, E> {
        Ok(Self {
            neural: branch(&self.neural)?,
            overlap: self.overlap.clone(),
            config: self.config.clone(),
            batch: self.batch,
        })
    }

    /// Current spectral finite-stream lifecycle.
    pub fn phase(&self) -> StreamPhase {
        self.overlap.phase()
    }
    /// Borrows the concrete neutral-contract neural state.
    pub fn neural(&self) -> &S {
        &self.neural
    }
    /// Parameter-free sample/envelope roots retained in addition to neural state.
    pub fn overlap_values(&self) -> impl Iterator<Item = &T> {
        self.overlap.retained_values()
    }
}

/// Resident composition of declared LiquidCodec units with caller-owned state.
/// This does not select application tasks, distributed placement or residency.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct NeuralCodec<B: NeuralBackend> {
    frontend: Vec<Conv<B::Tensor>>,
    encoder: Vec<BackboneBlock<B>>,
    encoder_norm: B::Normalization,
    to_quantizer: B::Linear,
    quantizer: ScalarEncoder<B>,
    decoder: NeuralDecoder<B>,
    #[parameter(skip)]
    declaration: Declaration,
    #[parameter(skip)]
    analysis: Analysis<B::Tensor>,
}

/// Resident LiquidCodec speech synthesis with only the decoder parameters.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct NeuralDecoder<B: NeuralBackend> {
    decoder: Vec<BackboneBlock<B>>,
    decoder_norm: B::Normalization,
    from_quantizer: B::Linear,
    quantizer: ScalarDecoder<B>,
    polar: B::Linear,
    window: Parameter<B::Tensor>,
    #[parameter(skip)]
    config: Config,
    #[parameter(skip)]
    state_layout: StateLayout,
    #[parameter(skip)]
    synthesis: Synthesis<B>,
}

/// Finite audio-tokenizer adapter and streaming convenience calls over the same
/// neural codec. The caller supplies a neutral state factory; no backend or
/// artifact discovery is performed by this adapter.
#[derive(Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct Tokenizer<B: NeuralBackend, F: oi_kit_inference_runtime::ArchitectureStateFactory<B>> {
    model: NeuralCodec<B>,
    #[parameter(skip)]
    factory: F,
    #[parameter(skip)]
    stream: Option<DecoderState<F::State, B::Tensor>>,
}
impl<B, F> Tokenizer<B, F>
where
    B: NeuralBackend,
    F: oi_kit_inference_runtime::ArchitectureStateFactory<B>,
    F::State: LayerRuntimeState<B>,
    <F::State as LayerRuntimeState<B>>::LayerState:
        AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    F::Error: std::error::Error + Send + Sync + 'static,
{
    /// Composes an already bound neural codec with its concrete state realization.
    pub fn new(model: NeuralCodec<B>, factory: F) -> Self {
        Self {
            model,
            factory,
            stream: None,
        }
    }
    /// Borrows neural composition for explicit caller-owned state operations.
    pub fn model_mut(&mut self) -> &mut NeuralCodec<B> {
        &mut self.model
    }
    fn realize(&mut self, decoder: bool) -> Result<F::State, Error> {
        let layout = if decoder {
            self.model.declaration.decoder_state_layout()
        } else {
            self.model.declaration.encoder_state_layout()
        };
        self.factory
            .realize(layout)
            .map_err(|e| Error::Compute(oi_kit_inference_nn::Error::backend_source(e)))
    }
    /// Starts a new independent output stream, discarding any previous stream.
    pub fn start_decode_stream(&mut self, batch: i32) -> Result<(), Error> {
        let neural = self.realize(true)?;
        let state = self.model.decoder_state(neural, batch)?;
        self.stream = Some(state);
        Ok(())
    }
    /// Decodes a caller-advanced stream. `None` can flush once after preparation.
    /// Finite convenience decode uses the same neural and spectral equations.
    pub fn decode_chunk(
        &mut self,
        codes: Option<&B::Tensor>,
        finalize: bool,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let state = self
            .stream
            .as_mut()
            .ok_or_else(|| invalid("prepare a LiquidCodec decode stream before advancement"))?;
        let result = self.model.decode_chunk(codes, state, finalize, ctx);
        if result.is_err() {
            self.stream = None;
        }
        result
    }
}
impl<B, F> crate::AudioTokenizer for Tokenizer<B, F>
where
    B: NeuralBackend,
    F: oi_kit_inference_runtime::ArchitectureStateFactory<B>,
    F::State: LayerRuntimeState<B>,
    <F::State as LayerRuntimeState<B>>::LayerState:
        AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    F::Error: std::error::Error + Send + Sync + 'static,
{
    type Tensor = B::Tensor;
    fn config(&self) -> crate::AudioTokenizerConfig {
        let c = &self.model.declaration.config;
        crate::AudioTokenizerConfig {
            sample_rate: f64::from(c.sampling_rate),
            frame_rate: f64::from(c.sampling_rate)
                / (f64::from(c.stft_hop_length) * f64::from(c.stft_frame_stack)),
            channels: 1,
            codebooks: c.n_q,
            cardinality: c.codebook_size().expect("validated codec cardinality"),
        }
    }
    fn encode(
        &mut self,
        pcm: &Self::Tensor,
        ctx: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let mut state = self.realize(false)?;
        self.model.encode(pcm, &mut state, ctx)
    }
    fn decode(
        &mut self,
        codes: &Self::Tensor,
        ctx: &<Self::Tensor as Tensor>::Context,
    ) -> Result<Self::Tensor, Error> {
        let mut state = self.realize(true)?;
        self.model.decode(codes, &mut state, ctx)
    }
}
impl<B: NeuralBackend> NeuralCodec<B> {
    /// Retained source and state declaration, without reopening artifacts.
    pub fn declaration(&self) -> &Declaration {
        &self.declaration
    }

    /// Builds unloaded units from retained source geometry; no artifact is opened.
    pub fn new(
        declaration: &Declaration,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        B::require_operator_capabilities(
            "LiquidCodec neural codec",
            Analysis::<B::Tensor>::required_capabilities()
                .union(oi_kit_inference_nn::NeuralOperatorCapabilities::SIGMOID),
        )?;
        let d = declaration;
        Ok(Self {
            frontend: d
                .frontend
                .iter()
                .cloned()
                .map(|s| Conv::new(s, ctx))
                .collect::<Result<_, _>>()?,
            encoder: d
                .encoder
                .iter()
                .cloned()
                .map(|s| BackboneBlock::from_spec(s, None, ctx))
                .collect::<Result<_, _>>()?,
            encoder_norm: B::normalization(d.encoder_norm.clone(), ctx)?,
            to_quantizer: B::linear(d.to_quantizer.clone(), ctx)?,
            quantizer: ScalarEncoder::new(&d.quantizer, ctx)?,
            analysis: Analysis::new(&d.config, ctx)?,
            decoder: NeuralDecoder::new(d, ctx)?,
            declaration: d.clone(),
        })
    }

    /// Computes trained encoder latents from finite PCM using an empty encoder state.
    pub fn encode_latents<S>(
        &mut self,
        pcm: &B::Tensor,
        state: &mut S,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        if pcm.shape().len() != 3 || pcm.dim(0) <= 0 || pcm.dim(1) != 1 || pcm.dim(2) <= 0 {
            return Err(invalid(
                "LiquidCodec analysis requires nonempty mono [batch,1,samples]",
            ));
        }
        let frame = self.declaration.config.frame_samples()?;
        let frames = pcm
            .dim(2)
            .checked_add(frame - 1)
            .ok_or_else(|| invalid("LiquidCodec padded waveform exceeds I32"))?
            / frame;
        validate_state(state, self.declaration.encoder_state_layout(), frames, true)?;
        let f = self.analysis.features(pcm, ctx)?;
        let h = B::silu(self.frontend[0].forward(&f, ctx)?, ctx)?;
        let n = h.dim(2);
        let h = self.frontend[1]
            .forward(&h, ctx)?
            .index(&[Index::Full, Index::Full, Index::Range(0, n)], ctx)?;
        let h = B::silu(h, ctx)?;
        let mut h = self.frontend[2]
            .forward(&h, ctx)?
            .transpose_axes(&[0, 2, 1], ctx)?;
        for (i, b) in self.encoder.iter_mut().enumerate() {
            h = b.forward(&h, state.layer(i)?, ctx)?;
        }
        let h = self.encoder_norm.forward(&h, ctx)?;
        Ok(self
            .to_quantizer
            .forward(&h, ctx)?
            .transpose_axes(&[0, 2, 1], ctx)?)
    }
    /// Encodes finite mono PCM to exact I32 codebooks using caller-owned fresh state.
    pub fn encode<S>(
        &mut self,
        pcm: &B::Tensor,
        state: &mut S,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let latents = self.encode_latents(pcm, state, ctx)?;
        self.quantizer.encode(&latents, ctx)
    }
    /// Decodes complete codebooks with a fresh decoder state and symmetric endpoints.
    pub fn decode<S>(
        &mut self,
        codes: &B::Tensor,
        state: &mut S,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        self.decoder.decode(codes, state, ctx)
    }

    /// Pairs a fresh caller-realized neural state with bounded spectral carry.
    pub fn decoder_state<S>(
        &self,
        neural: S,
        batch: i32,
    ) -> Result<DecoderState<S, B::Tensor>, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: RuntimeStateComponents<B>,
    {
        self.decoder.decoder_state(neural, batch)
    }

    /// Advances synthesis with caller-owned state. Empty input can flush once.
    pub fn decode_chunk<S>(
        &mut self,
        codes: Option<&B::Tensor>,
        state: &mut DecoderState<S, B::Tensor>,
        finalize: bool,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        self.decoder.decode_chunk(codes, state, finalize, ctx)
    }
}

fn validate_state<B, S>(
    state: &mut S,
    expected: &StateLayout,
    tokens: i32,
    fresh: bool,
) -> Result<(), Error>
where
    B: NeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: RuntimeStateComponents<B>,
{
    if state.optional_layout() != Some(expected) {
        return Err(invalid(
            "LiquidCodec state belongs to a different backbone layout",
        ));
    }
    let mut frontier = None;
    for i in 0..LAYERS {
        let position = state.layer(i)?.position();
        if position < 0
            || frontier.is_some_and(|n| n != position)
            || (fresh && position != 0)
            || position.checked_add(tokens).is_none_or(|n| n > CONTEXT)
        {
            return Err(invalid(
                "LiquidCodec state frontier is inconsistent, nonempty or exceeds context",
            ));
        }
        frontier = Some(position);
    }
    Ok(())
}

impl<B: NeuralBackend> NeuralDecoder<B> {
    /// Constructs only the synthesis graph from retained codec geometry.
    pub fn new(
        declaration: &Declaration,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        B::require_operator_capabilities(
            "LiquidCodec neural decoder",
            oi_kit_inference_nn::NeuralOperatorCapabilities::SIGMOID,
        )?;
        let d = declaration;
        Ok(Self {
            decoder: d
                .decoder
                .iter()
                .cloned()
                .map(|s| BackboneBlock::from_spec(s, Some(d.config.decoder_window), ctx))
                .collect::<Result<_, _>>()?,
            decoder_norm: B::normalization(d.decoder_norm.clone(), ctx)?,
            from_quantizer: B::linear(d.from_quantizer.clone(), ctx)?,
            quantizer: ScalarDecoder::new(&d.quantizer, ctx)?,
            polar: B::linear(d.polar.clone(), ctx)?,
            window: Parameter::unloaded(d.window.clone(), &[d.config.stft_n_fft], ctx)?,
            config: d.config.clone(),
            state_layout: d.decoder_state.clone(),
            synthesis: Synthesis::new(&d.config, ctx)?,
        })
    }

    fn decode_spectrum<S>(
        &mut self,
        codes: &B::Tensor,
        state: &mut S,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, B::Tensor), Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let time = spectrum_time::<B, S>(&self.config, &self.state_layout, codes, state)?;
        let latents = self
            .quantizer
            .decode(codes, ctx)?
            .transpose_axes(&[0, 2, 1], ctx)?;
        let h = self.from_quantizer.forward(&latents, ctx)?;
        let mut h = expand_frames(&h, self.config.stft_frame_stack, time, ctx)?;
        for (i, b) in self.decoder.iter_mut().enumerate() {
            h = b.forward(&h, state.layer(i)?, ctx)?;
        }
        let h = self.decoder_norm.forward(&h, ctx)?;
        let polar = self
            .polar
            .forward(&h, ctx)?
            .transpose_axes(&[0, 2, 1], ctx)?;
        polar_parts(&polar, self.config.stft_n_fft, ctx)
    }
    /// Decodes complete codebooks with a fresh decoder state and symmetric endpoints.
    pub fn decode<S>(
        &mut self,
        codes: &B::Tensor,
        state: &mut S,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        validate_state(state, &self.state_layout, 0, true)?;
        if codes.shape().len() == 3
            && codes.dim(0) > 0
            && codes.dim(1) == self.config.n_q
            && codes.dim(2) == 0
            && codes.element_type() == Some(TensorElementType::I32)
        {
            return Ok(B::Tensor::full_f32(0.0, &[codes.dim(0), 1, 0], ctx)?);
        }
        let (magnitude, angle) = self.decode_spectrum(codes, state, ctx)?;
        self.synthesis.set_window(self.window.as_ref(), ctx)?;
        let pcm = self.synthesis.reconstruct(&magnitude, &angle, ctx)?;
        pcm.require_finite(ctx)?;
        Ok(pcm)
    }
    /// Pairs a fresh caller-realized neural state with bounded spectral carry.
    pub fn decoder_state<S>(
        &self,
        neural: S,
        batch: i32,
    ) -> Result<DecoderState<S, B::Tensor>, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: RuntimeStateComponents<B>,
    {
        decoder_state::<B, S>(&self.config, &self.state_layout, neural, batch)
    }
    /// Advances the shared neural decoder and overlap-add state. Empty input can
    /// flush once; it never advances convolution or KV frontiers.
    pub fn decode_chunk<S>(
        &mut self,
        codes: Option<&B::Tensor>,
        state: &mut DecoderState<S, B::Tensor>,
        finalize: bool,
        ctx: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let config = self.config.clone();
        advance_chunk(&config, codes, state, finalize, ctx, |codes, neural| {
            let (magnitude, angle) = self.decode_spectrum(codes, neural, ctx)?;
            self.synthesis.set_window(self.window.as_ref(), ctx)?;
            self.synthesis.overlap_add(&magnitude, &angle, ctx)
        })
    }
}

fn spectrum_time<B, S>(
    config: &Config,
    layout: &StateLayout,
    codes: &B::Tensor,
    state: &mut S,
) -> Result<i32, Error>
where
    B: NeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: RuntimeStateComponents<B>,
{
    if codes.shape().len() != 3
        || codes.dim(0) <= 0
        || codes.dim(1) != config.n_q
        || codes.dim(2) <= 0
    {
        return Err(invalid(
            "LiquidCodec decoding requires complete nonempty codebooks",
        ));
    }
    let time = codes
        .dim(2)
        .checked_mul(config.stft_frame_stack)
        .ok_or_else(|| invalid("codec spectral frame count overflow"))?;
    validate_state(state, layout, time, false)?;
    Ok(time)
}

fn expand_frames<T: Tensor>(h: &T, stack: i32, time: i32, ctx: &T::Context) -> Result<T, Error> {
    Ok(h.expand_dims(2, ctx)?
        .broadcast_to(&[h.dim(0), h.dim(1), stack, WIDTH], ctx)?
        .reshape(&[h.dim(0), time, WIDTH], ctx)?)
}

fn polar_parts<T: Tensor>(polar: &T, fft: i32, ctx: &T::Context) -> Result<(T, T), Error> {
    let bins = fft / 2 + 1;
    Ok((
        polar.index(&[Index::Full, Index::Range(0, bins), Index::Full], ctx)?,
        polar.index(
            &[Index::Full, Index::Range(bins, 2 * bins), Index::Full],
            ctx,
        )?,
    ))
}

fn decoder_state<B, S>(
    config: &Config,
    layout: &StateLayout,
    mut neural: S,
    batch: i32,
) -> Result<DecoderState<S, B::Tensor>, Error>
where
    B: NeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: RuntimeStateComponents<B>,
{
    validate_state(&mut neural, layout, 0, true)?;
    Ok(DecoderState {
        neural,
        overlap: OverlapAddStream::new(batch, config.stft_n_fft, config.stft_hop_length)?,
        config: config.clone(),
        batch,
    })
}

fn advance_chunk<T: Tensor, S>(
    config: &Config,
    codes: Option<&T>,
    state: &mut DecoderState<S, T>,
    finalize: bool,
    ctx: &T::Context,
    run: impl FnOnce(&T, &mut S) -> Result<crate::spectral::OverlapAddOutput<T>, Error>,
) -> Result<T, Error> {
    if state.phase() == StreamPhase::Finished {
        return Err(Error::StreamFinished);
    }
    if &state.config != config {
        return Err(invalid(
            "LiquidCodec stream belongs to a different configuration",
        ));
    }
    let raw = if let Some(codes) = codes {
        if codes.shape().len() != 3
            || codes.dim(0) != state.batch
            || codes.dim(1) != state.config.n_q
            || codes.element_type() != Some(TensorElementType::I32)
        {
            return Err(invalid("LiquidCodec stream code geometry changed"));
        }
        if codes.dim(2) == 0 {
            None
        } else {
            Some(run(codes, &mut state.neural)?)
        }
    } else {
        None
    };
    let pcm = state.overlap.push(raw, finalize, ctx)?;
    pcm.require_finite(ctx)?;
    Ok(pcm)
}
