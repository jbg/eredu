//! Bidirectional codebook scoring, masked refinement and speech feedback.

use super::super::{
    block::{normalization_spec, ReplicatedBlock},
    config::{model_args_for_attention, OperatorPolicy},
    declarations::BlockParameters,
};
use oi_kit_inference_checkpoint::{
    recipe::DerivedWeightRecipe,
    schema::{
        CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
        StoredDtypeConstraint,
    },
    store::TensorSelection,
    validation::ResolvedCheckpointPlan,
    LinearFormat,
};
use oi_kit_inference_core::AttentionPolicy;
use oi_kit_inference_nn::EmbeddingOperator;
use oi_kit_inference_nn::{
    DeclareLogicalParameters, Error, Index, LinearArithmetic, LinearFormatSpec, LinearOperator,
    LinearSpec, LogicalParameterDeclaration, LogicalParameterRole, NeuralBackend,
    NeuralOperatorCapabilities, NormalizationConstructionSpec, NormalizationOperator, Parameter,
    ParameterSpec, Parameterized, Tensor, TensorElementType,
};
use serde_json::Value;
use std::collections::BTreeMap;

const ROOT: &str = "model.depth_decoder";
const FEEDBACK: &str = "model.codebook_embedding.weight";
const PLAN: &str = "LFM3 Audio speech output";

fn invalid(message: impl Into<String>) -> Error {
    Error::backend(message.into())
}

fn parameter(name: impl Into<String>) -> Result<ParameterSpec, Error> {
    ParameterSpec::trainable(name.into()).map_err(Error::backend)
}

/// Independent logical ownership of the speech-output parameters.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum DepthUnit {
    /// Projects the language hidden state and supplies the learned mask vector.
    Conditioning,
    /// One tied codebook embedding, score head and head normalization.
    Codebook(usize),
    /// One bidirectional LFM3 attention block.
    Block(usize),
    /// Depth trunk final normalization.
    Normalization,
    /// Separate codebook table used as feedback by the language model.
    Feedback,
}

#[derive(Debug, Clone)]
struct CodebookSpec {
    table: oi_kit_inference_nn::EmbeddingSpec,
    scale: ParameterSpec,
}

/// Retained configuration and parameter scopes for speech output.
#[derive(Debug, Clone)]
pub struct DepthDeclaration {
    projection: LinearSpec,
    mask: ParameterSpec,
    blocks: Vec<BlockParameters>,
    final_norm: NormalizationConstructionSpec,
    codebooks: Vec<CodebookSpec>,
    feedback: oi_kit_inference_nn::EmbeddingSpec,
    vocabulary: i32,
    width: i32,
    eos: i32,
    schedule: Vec<usize>,
}

impl DepthDeclaration {
    pub(in crate::lfm3) fn select_formats(
        &mut self,
        formats: &std::collections::BTreeMap<String, oi_kit_inference_checkpoint::LinearFormat>,
    ) -> Result<(), Error> {
        let format = |name: &str| {
            formats
                .get(name)
                .copied()
                .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense)
        };
        for spec in [&mut self.projection] {
            spec.format = crate::linear_format::project_matrix_format(
                &spec.weight,
                &spec.format,
                format(spec.weight.id.as_str()),
            )?;
        }
        for table in self
            .codebooks
            .iter_mut()
            .map(|book| &mut book.table)
            .chain(std::iter::once(&mut self.feedback))
        {
            table.format = crate::linear_format::project_matrix_format(
                &table.weight,
                &table.format,
                format(table.weight.id.as_str()),
            )?;
        }
        self.blocks = self
            .blocks
            .iter()
            .cloned()
            .map(|block| block.select_formats(format))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Normalizes the released training-export or typed Audio configuration.
    pub fn from_config(config: &Value) -> Result<Self, Error> {
        if config["model_type"] != "lfm3_audio" {
            return Err(invalid("speech depth requires an LFM3 Audio configuration"));
        }
        Self::from_speech_config(config)
    }

    pub(in crate::lfm3) fn from_speech_config(config: &Value) -> Result<Self, Error> {
        let legacy = config.get("lfm").is_some();
        let (text, depth, books_key, vocab_key) = if legacy {
            (
                &config["lfm"],
                &config["depthformer"],
                "codebooks",
                "audio_vocab_size",
            )
        } else {
            (
                &config["text_config"],
                &config["depth_config"],
                "num_codebooks",
                "codebook_size",
            )
        };
        let integer = |value: &Value, key: &str, default: Option<i32>| {
            match value.get(key) {
                Some(v) => v.as_i64().and_then(|n| i32::try_from(n).ok()),
                None => default,
            }
            .ok_or_else(|| invalid(format!("invalid LFM3 speech setting {key}")))
        };
        let books = integer(config, books_key, Some(12))?;
        let vocabulary = integer(config, vocab_key, Some(2017))?;
        let eos = if legacy && config.get(vocab_key).is_some() {
            vocabulary
                .checked_sub(1)
                .ok_or_else(|| invalid("invalid speech vocabulary"))?
        } else {
            integer(config, "audio_eos_code", Some(2016))?
        };
        if (books, vocabulary, eos) != (12, 2017, 2016) {
            return Err(invalid("LFM3 Audio speech output requires twelve LiquidCodec codebooks and the released EOS code"));
        }
        let input = integer(text, "hidden_size", None)?;
        let args = model_args_for_attention(depth, false).map_err(Error::backend_source)?;
        if input <= 0
            || args.max_position_embeddings < books
            || args.weight_quantization.is_some()
            || args
                .layer_schedule
                .iter()
                .any(|p| p.operator != OperatorPolicy::SelfAttention(AttentionPolicy::Full))
        {
            return Err(invalid(
                "LFM3 Audio depth requires dense bidirectional full attention over the codebooks",
            ));
        }
        let schedule = match config.get("maskgit_schedule").filter(|v| !v.is_null()) {
            Some(value) => serde_json::from_value::<Vec<usize>>(value.clone())
                .map_err(Error::backend_source)?,
            None => {
                let passes = integer(config, "maskgit_steps", Some(3))?;
                if !(1..=books).contains(&passes) {
                    return Err(invalid("LFM3 Audio refinement pass count is out of range"));
                }
                let mut schedule = vec![(books / passes) as usize; passes as usize];
                schedule[passes as usize - 1] += (books % passes) as usize;
                schedule
            }
        };
        if schedule.contains(&0)
            || schedule
                .iter()
                .try_fold(0usize, |sum, count| sum.checked_add(*count))
                != Some(books as usize)
        {
            return Err(invalid(
                "LFM3 Audio refinement must reveal every codebook exactly once",
            ));
        }

        let width = args.hidden_size;
        let projection = LinearSpec {
            input,
            output: books
                .checked_mul(width)
                .ok_or_else(|| invalid("depth projection width overflowed"))?,
            weight: parameter(format!("{ROOT}.depth_linear.weight"))?,
            bias: Some(parameter(format!("{ROOT}.depth_linear.bias"))?),
            // Accumulate the projection and bias before rounding to the activation dtype.
            format: LinearFormatSpec::unscaled(LinearFormat::Dense)?
                .with_arithmetic(LinearArithmetic::RowMajorAffine)?,
        };
        let blocks = (0..args.layer_schedule.len())
            .map(|i| BlockParameters::at(&args, i, &format!("{ROOT}.model.layers.{i}")))
            .collect::<Result<Vec<_>, _>>()?;
        let codebooks = (0..books)
            .map(|i| {
                let root = format!("{ROOT}.depth_embeddings.{i}");
                Ok(CodebookSpec {
                    table: oi_kit_inference_nn::EmbeddingSpec {
                        vocabulary,
                        dimensions: width,
                        weight: parameter(format!("{root}.embedding.weight"))?,
                        format: LinearFormatSpec::unscaled(LinearFormat::Dense)?,
                    },
                    scale: parameter(format!("{root}.embedding_norm.weight"))?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let declaration = Self {
            projection,
            mask: parameter(format!("{ROOT}.mask_embedding"))?,
            final_norm: normalization_spec(
                &args,
                &format!("{ROOT}.model.embedding_norm.weight"),
                width,
            )?,
            blocks,
            codebooks,
            feedback: oi_kit_inference_nn::EmbeddingSpec {
                vocabulary: books * vocabulary,
                dimensions: input,
                weight: parameter(FEEDBACK)?,
                format: LinearFormatSpec::unscaled(LinearFormat::Dense)?,
            },
            vocabulary,
            width,
            eos,
            schedule,
        };
        oi_kit_inference_nn::validate_logical_parameter_topology(
            &declaration.logical_parameters()?,
        )
        .map_err(Error::backend_source)?;
        Ok(declaration)
    }

    /// Number of new codebooks to reveal per complete depth pass.
    pub fn schedule(&self) -> &[usize] {
        &self.schedule
    }

    pub(super) fn matches_gguf_execution(&self) -> bool {
        self.schedule == [4, 4, 4]
            && self.final_norm.epsilon == 1e-5
            && self.blocks.iter().all(|block| {
                matches!(
                    &block.mixer,
                    super::super::declarations::MixerParameters::Attention(attention, AttentionPolicy::Full)
                        if attention.rotary.base == 1_000_000.0
                            && attention.rotary.algorithm == (oi_kit_inference_nn::RotaryAlgorithm::ZeroTail { rotary_fraction: 1.0 })
                )
            })
    }

    /// Vocabulary size including the speech end code.
    pub fn vocabulary(&self) -> i32 {
        self.vocabulary
    }

    /// Speech end code, outside the LiquidCodec synthesis vocabulary.
    pub fn eos_code(&self) -> i32 {
        self.eos
    }

    /// Parameter ownership scopes, with tied tables listed once.
    pub fn units(&self) -> impl Iterator<Item = DepthUnit> {
        std::iter::once(DepthUnit::Conditioning)
            .chain((0..self.blocks.len()).map(DepthUnit::Block))
            .chain(std::iter::once(DepthUnit::Normalization))
            .chain((0..self.codebooks.len()).map(DepthUnit::Codebook))
            .chain(std::iter::once(DepthUnit::Feedback))
    }

    /// Declared parameters for one scope.
    pub fn unit_parameters(
        &self,
        unit: DepthUnit,
    ) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        match unit {
            DepthUnit::Conditioning => {
                let mut parameters = self.projection.logical_parameters()?;
                parameters.push(LogicalParameterDeclaration::new(
                    &self.mask,
                    &[self.width],
                    LogicalParameterRole::Embedding,
                )?);
                Ok(parameters)
            }
            DepthUnit::Codebook(i) => {
                let spec = self
                    .codebooks
                    .get(i)
                    .ok_or_else(|| invalid("unknown speech codebook"))?;
                Ok(vec![
                    LogicalParameterDeclaration::new(
                        &spec.table.weight,
                        &[self.vocabulary, self.width],
                        LogicalParameterRole::Codebook,
                    )?
                    .with_linear_format(&spec.table.format)?,
                    LogicalParameterDeclaration::new(
                        &spec.scale,
                        &[self.width],
                        LogicalParameterRole::Normalization,
                    )?,
                ])
            }
            DepthUnit::Block(i) => self
                .blocks
                .get(i)
                .ok_or_else(|| invalid("unknown speech depth block"))?
                .logical_parameters(),
            DepthUnit::Normalization => self.final_norm.logical_parameters(),
            DepthUnit::Feedback => Ok(vec![LogicalParameterDeclaration::new(
                &self.feedback.weight,
                &[self.feedback.vocabulary, self.feedback.dimensions],
                LogicalParameterRole::Codebook,
            )?
            .with_linear_format(&self.feedback.format)?]),
        }
    }

    /// Admits canonical and released SafeTensors names for the speech output path.
    pub fn safetensors_plan(&self) -> Result<SafetensorsCheckpointPlan, Error> {
        let tensors = self
            .logical_parameters()?
            .into_iter()
            .map(|p| {
                let name = p.parameter.id.to_string();
                let alias = released_alias(&name);
                SafetensorsTensorConstraint::required(
                    name,
                    p.shape,
                    StoredDtypeConstraint::Floating,
                )
                .with_aliases(alias)
            })
            .collect();
        let mut catalog = CatalogPolicy::non_strict();
        // The publisher ignores these redundant tied-head tensors when loading.
        catalog.explicitly_allowed_keys.extend(
            (0..self.codebooks.len()).map(|i| format!("depth_embeddings.{i}.to_logits.weight")),
        );
        SafetensorsCheckpointPlan::new(PLAN, tensors, vec![], catalog)
            .map_err(Error::backend_source)
    }

    /// Maps admitted aliases to canonical destinations without opening payloads.
    pub fn safetensors_recipes(
        &self,
        resolution: &ResolvedCheckpointPlan,
    ) -> Result<BTreeMap<String, DerivedWeightRecipe>, Error> {
        if resolution.identity() != PLAN {
            return Err(invalid(
                "checkpoint resolution does not belong to LFM3 speech output",
            ));
        }
        let mut recipes = BTreeMap::new();
        for parameter in self.logical_parameters()? {
            let name = parameter.parameter.id.to_string();
            if !resolution.source_keys().contains(&name) {
                let source = released_alias(&name)
                    .filter(|alias| resolution.source_keys().contains(alias))
                    .ok_or_else(|| invalid(format!("no admitted LFM3 speech source for {name}")))?;
                recipes.insert(
                    name,
                    DerivedWeightRecipe::source(source, TensorSelection::Full),
                );
            }
        }
        Ok(recipes)
    }

    /// Starts one frame using a permutation drawn by the request's sampling owner.
    pub fn begin_frame(&self, order: &[usize]) -> Result<DepthFrame, Error> {
        let count = self.codebooks.len();
        let mut seen = vec![false; count];
        if order.len() != count
            || order
                .iter()
                .any(|&index| index >= count || std::mem::replace(&mut seen[index], true))
        {
            return Err(invalid(
                "depth order must be a permutation of all codebooks",
            ));
        }
        Ok(DepthFrame {
            order: order.to_vec(),
            codes: vec![0; count],
            masked: vec![1; count],
            schedule: self.schedule.clone(),
            vocabulary: self.vocabulary,
            eos: self.eos,
            pass: 0,
            revealed: 0,
        })
    }
}

fn released_alias(name: &str) -> Option<String> {
    if name == FEEDBACK {
        return Some("codebook_embedding.weight".into());
    }
    let suffix = name.strip_prefix("model.depth_decoder.")?;
    if let Some(trunk) = suffix.strip_prefix("model.") {
        return Some(format!("depthformer.model.{trunk}"));
    }
    Some(suffix.into())
}

impl DeclareLogicalParameters for DepthDeclaration {
    fn logical_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        let mut parameters = Vec::new();
        for unit in self.units() {
            parameters.extend(self.unit_parameters(unit)?);
        }
        Ok(parameters)
    }
}

/// Mutable state of an unfinished speech frame. Each pass publishes all its slots together.
#[derive(Debug, Clone)]
pub struct DepthFrame {
    order: Vec<usize>,
    codes: Vec<i32>,
    masked: Vec<i32>,
    schedule: Vec<usize>,
    vocabulary: i32,
    eos: i32,
    pass: usize,
    revealed: usize,
}

impl oi_kit_inference_runtime::execution_control::SnapshotValue for DepthFrame {
    fn estimate_snapshot_value(
        &self,
    ) -> Result<
        oi_kit_inference_core::execution_control::SnapshotEstimate,
        oi_kit_inference_core::BackendFailure,
    > {
        oi_kit_inference_runtime::execution_control::snapshot_value_estimate::<Self>([
            self.order.estimate_snapshot_value(),
            self.codes.estimate_snapshot_value(),
            self.masked.estimate_snapshot_value(),
            self.schedule.estimate_snapshot_value(),
        ])
    }

    fn copy_snapshot_value(
        &self,
        retention: &oi_kit_inference_runtime::execution_control::SnapshotRetention,
    ) -> Result<Self, oi_kit_inference_core::BackendFailure> {
        Ok(Self {
            order: self.order.copy_snapshot_value(retention)?,
            codes: self.codes.copy_snapshot_value(retention)?,
            masked: self.masked.copy_snapshot_value(retention)?,
            schedule: self.schedule.copy_snapshot_value(retention)?,
            ..*self
        })
    }
}

/// Complete speech frame, with the EOS decision separated from codec input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletedSpeechFrame<'a> {
    /// Codec codes in codebook order.
    Audio(&'a [i32]),
    /// The publisher ends the segment when any slot predicts EOS.
    End,
}

impl DepthFrame {
    /// Returns the pass index and slots eligible to reveal on this pass.
    pub fn next_pass(&self) -> Option<(usize, &[usize])> {
        let count = *self.schedule.get(self.pass)?;
        Some((self.pass, &self.order[self.revealed..self.revealed + count]))
    }

    /// Commits a complete sample group in the slot order returned by next_pass.
    /// A malformed or stale pass leaves every slot unchanged.
    pub fn reveal(&mut self, pass: usize, sampled: &[i32]) -> Result<(), Error> {
        let Some((current, slots)) = self.next_pass() else {
            return Err(invalid("depth frame is already complete"));
        };
        if pass != current
            || sampled.len() != slots.len()
            || sampled
                .iter()
                .any(|&code| !(0..self.vocabulary).contains(&code))
        {
            return Err(invalid("invalid depth pass or sampled code group"));
        }
        for (&slot, &code) in self.order[self.revealed..self.revealed + sampled.len()]
            .iter()
            .zip(sampled)
        {
            self.codes[slot] = code;
            self.masked[slot] = 0;
        }
        self.revealed += sampled.len();
        self.pass += 1;
        Ok(())
    }

    /// Publishes a frame only after every codebook has been revealed.
    pub fn completed(&self) -> Option<CompletedSpeechFrame<'_>> {
        if self.next_pass().is_some() {
            return None;
        }
        Some(if self.codes.contains(&self.eos) {
            CompletedSpeechFrame::End
        } else {
            CompletedSpeechFrame::Audio(&self.codes)
        })
    }
}

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
struct Codebook<B: NeuralBackend> {
    table: B::Embedding,
    scale: Parameter<B::Tensor>,
}

#[path = "depth_policy.rs"]
mod policy;
pub use policy::{AudioDepth, DepthModule, PolicyDepth, PreparedAudioDepth};

#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
struct Conditioning<B: NeuralBackend> {
    projection: B::Linear,
    mask: Parameter<B::Tensor>,
}

/// Resident speech depth decoder. Each invocation attends across all slots with no KV history.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct DepthDecoder<B: NeuralBackend> {
    units: Vec<DepthModule<B>>,
    #[parameter(skip)]
    declaration: DepthDeclaration,
}

fn lookup_capabilities() -> NeuralOperatorCapabilities {
    NeuralOperatorCapabilities::FULL_I32
        .union(NeuralOperatorCapabilities::EQUAL_I32)
        .union(NeuralOperatorCapabilities::WHERE_CONDITION)
}

impl<B: NeuralBackend> DepthDecoder<B> {
    /// Constructs unloaded resident execution from retained parameter declarations.
    pub fn new(
        declaration: &DepthDeclaration,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Ok(Self {
            units: policy::resident_units(declaration, false, context)?,
            declaration: declaration.clone(),
        })
    }

    /// Scores every codebook over complete bidirectional slot context.
    /// Codes use I32 and the same shape as the boolean mask `[frames, codebooks]`.
    pub fn scores(
        &mut self,
        hidden: &B::Tensor,
        codes: &B::Tensor,
        masked: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let slots = (0..self.declaration.codebooks.len()).collect::<Vec<_>>();
        self.score_slots(hidden, codes, masked, &slots, context)
    }

    fn score_slots(
        &mut self,
        hidden: &B::Tensor,
        codes: &B::Tensor,
        masked: &B::Tensor,
        slots: &[usize],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        policy::scores::<B>(
            &self.declaration,
            hidden,
            codes,
            masked,
            slots,
            false,
            context,
            |owner, operation| self.units[owner].apply(&self.declaration, &operation, context),
        )
    }

    /// Scores the next pass of one unfinished frame without committing any sampled codes.
    pub fn score_frame(
        &mut self,
        hidden: &B::Tensor,
        frame: &DepthFrame,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let (codes, masked) = self.declaration.frame_inputs(frame, context)?;
        self.scores(hidden, &codes, &masked, context)
    }

    /// Scores and commits one pass using the caller's sampling policy.
    /// Sampling errors leave the frame untouched. The sampler owns its own rollback and RNG.
    pub fn advance(
        &mut self,
        hidden: &B::Tensor,
        frame: &mut DepthFrame,
        mut sample: impl FnMut(usize, &B::Tensor) -> Result<i32, Error>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), Error> {
        let (pass, slots) = frame
            .next_pass()
            .ok_or_else(|| invalid("speech depth frame is complete"))?;
        let (codes, masked) = self.declaration.frame_inputs(frame, context)?;
        let logits = self.score_slots(hidden, &codes, &masked, slots, context)?;
        let codes = slots
            .iter()
            .enumerate()
            .map(|(index, &slot)| {
                let row = logits.index(&[Index::At(0), Index::At(index as i32)], context)?;
                sample(slot, &row)
            })
            .collect::<Result<Vec<_>, _>>()?;
        frame.reveal(pass, &codes)
    }
}

impl DepthDeclaration {
    fn frame_inputs<T: Tensor>(
        &self,
        frame: &DepthFrame,
        context: &T::Context,
    ) -> Result<(T, T), Error> {
        if frame.next_pass().is_none()
            || frame.schedule != self.schedule
            || frame.eos != self.eos
            || frame.vocabulary != self.vocabulary
            || frame.codes.len() != self.codebooks.len()
        {
            return Err(invalid(
                "speech refinement frame is complete or incompatible",
            ));
        }
        let shape = [1, frame.codes.len() as i32];
        let codes = T::from_i32_slice(&frame.codes, &shape, context)?;
        let mask = T::from_i32_slice(&frame.masked, &shape, context)?.equal_i32(1, context)?;
        Ok((codes, mask))
    }
}

/// Learned codebook feedback in the language model's embedding space.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct Feedback<B: NeuralBackend> {
    weight: B::Embedding,
    #[parameter(skip)]
    codebooks: i32,
    #[parameter(skip)]
    vocabulary: i32,
}

impl<B: NeuralBackend> Feedback<B> {
    /// Builds the independently bound speech feedback table.
    pub fn new(
        declaration: &DepthDeclaration,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        B::require_operator_capabilities("LFM3 speech feedback", lookup_capabilities())?;
        let codebooks = declaration.codebooks.len() as i32;
        let vocabulary = declaration.vocabulary;
        Ok(Self {
            weight: B::embedding(declaration.feedback.clone(), context)?,
            codebooks,
            vocabulary,
        })
    }

    /// Sums language-width codebook embeddings in each complete I32 frame.
    pub fn embed(
        &mut self,
        codes: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if codes.shape().len() != 2
            || codes.dim(0) <= 0
            || codes.dim(1) != self.codebooks
            || codes.element_type() != Some(TensorElementType::I32)
        {
            return Err(invalid("invalid LFM3 speech feedback codes"));
        }
        let codes = nonnegative_gather_indices(codes, self.vocabulary, context)?;
        let limit = B::Tensor::full_i32(self.vocabulary - 1, &[], context)?;
        let invalid = B::Tensor::full_i32(self.codebooks * self.vocabulary, &[], context)?;
        let embeddings = (0..self.codebooks)
            .map(|slot| {
                let ids = codes.index(&[Index::Full, Index::At(slot)], context)?;
                // Saturation to the upper bound is used only to validate each
                // local code before adding its table's row offset.
                let excess = limit.subtract(&ids, context)?.maximum_i32(0, context)?;
                let valid = ids
                    .add(&excess, context)?
                    .equal_i32(self.vocabulary - 1, context)?;
                let offset = B::Tensor::full_i32(slot * self.vocabulary, &[], context)?;
                let rows = B::Tensor::where_condition(
                    &valid,
                    &B::Tensor::where_condition(
                        &valid,
                        &ids,
                        &B::Tensor::full_i32(0, &[], context)?,
                        context,
                    )?
                    .add(&offset, context)?,
                    &invalid,
                    context,
                )?;
                self.weight.forward(&rows, context)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let embeddings = B::Tensor::stack(&embeddings, 1, context)?;
        match embeddings.element_type() {
            Some(dtype @ (TensorElementType::Bf16 | TensorElementType::F16)) => {
                // Accumulate every codebook contribution before rounding the sum.
                let wide = embeddings.cast_float(TensorElementType::F32, context)?;
                B::Tensor::sum_axis(&wide, 1, false, context)?.cast_float(dtype, context)
            }
            _ => B::Tensor::sum_axis(&embeddings, 1, false, context),
        }
    }
}

// Ordinary gathers allow negative indices to wrap. Route them to the strict
// positive out-of-range sentinel before gathering, including under deferred validation.
fn nonnegative_gather_indices<T: Tensor>(
    codes: &T,
    vocabulary: i32,
    context: &T::Context,
) -> Result<T, Error> {
    let valid = codes
        .subtract(&codes.maximum_i32(0, context)?, context)?
        .equal_i32(0, context)?;
    T::where_condition(
        &valid,
        codes,
        &T::full_i32(vocabulary, &[], context)?,
        context,
    )
}
