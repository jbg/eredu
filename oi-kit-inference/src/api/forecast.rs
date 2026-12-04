//! Request-aware forecasts shared by ordinary and controlled generation.
use super::*;
use oi_kit_inference_core::{CapabilityError, InputTokenCount};
use oi_kit_inference_runtime::memory_forecast::LoadedMemoryProfile;
pub use oi_kit_inference_runtime::memory_forecast::{
    ConditionedAssistantMemoryPlan, ConditionedBlockConvolution, ConditionedContextStorage,
    ConditionedPredictionBody, ConditionedPredictionScoring, ConditionedPredictionTopology,
    ConversionRetentionGroupMemoryPlan, ConversionRetentionMemoryPlan,
    DecodingContinuationMemoryPlan, EmbeddedPredictionMemoryPlan, ForecastCalibration,
    ForecastExecutionContract, GenerationForecastError, GenerationForecastSession,
    ParameterResidencyMemoryBounds, PrefillInputRetention, RefinementMemoryPlan,
    SpeculativeForecastSession, SpeculativeMemoryPlan,
};
use serde::{Deserialize, Serialize};
mod continuation;
pub use continuation::*;

#[cfg(feature = "tensor-capture")]
use oi_kit_inference_runtime::memory_forecast::CaptureMemoryPlan;
pub use oi_kit_inference_runtime::memory_forecast::GenerationForecastOptions;

/// Estimate plus the exact descriptive request and execution contract used for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationForecast {
    /// Full-canvas refinement and causal-append resource facts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement: Option<oi_kit_inference_runtime::memory_forecast::RefinementMemoryPlan>,
    /// Selection geometry and admitted ceilings for capture horizon recomputation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg(feature = "tensor-capture")]
    pub capture: Option<CaptureMemoryPlan>,
    /// Selected speculative resource facts for reproducible phase recomputation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpeculativeMemoryPlan>,
    /// Computed interval and fit verdict.
    pub estimate: GenerationMemoryEstimate,
    /// Descriptive request for recomputation and inspection.
    pub request: GenerationMemoryRequest,
    /// Actual full-pass and vocabulary projection contract.
    pub execution: ForecastExecutionContract,
    /// Requested maximum positions per prefill invocation.
    pub requested_chunk_tokens: u64,
}

impl GenerationForecast {
    /// Recomputes an output allowance, retaining both speculative models and
    /// their transaction/scheduler limits when present.
    pub fn with_max_output_tokens(&self, tokens: u64) -> Result<Self, GenerationForecastError> {
        let mut candidate = self.clone();
        candidate.request.max_output_tokens = Some(tokens);
        candidate.request.forecast_output_tokens = tokens;
        if let Some(draft) = candidate
            .speculative
            .as_mut()
            .and_then(|p| p.draft.as_mut())
        {
            draft.max_output_tokens = Some(tokens);
            draft.forecast_output_tokens = tokens;
        }
        candidate.reestimate()?;
        Ok(candidate)
    }

    /// Recomputes a chunk alternative only when the actual request can be chunked.
    pub fn with_prefill_chunk(&self, tokens: u64) -> Result<Self, GenerationForecastError> {
        if tokens == 0 {
            return Err(CapabilityError::InvalidConfiguration {
                field: "prefill_chunk_tokens",
                detail: "expected a positive chunk size".into(),
            }
            .into());
        }
        let mut candidate = self.clone();
        candidate.requested_chunk_tokens = tokens;
        if candidate.execution.full_pass_reason.is_none() {
            candidate.request.prefill_chunk_tokens = tokens;
        }
        candidate.reestimate()?;
        Ok(candidate)
    }

    fn reestimate(&mut self) -> Result<(), GenerationForecastError> {
        #[cfg(feature = "tensor-capture")]
        if let Some(plan) = &self.capture {
            let tokens = self
                .request
                .max_output_tokens
                .unwrap_or(self.request.forecast_output_tokens);
            plan.apply(&mut self.request, tokens)?;
        }
        let mut estimate = match &self.speculative {
            Some(plan) => {
                oi_kit_inference_runtime::memory_forecast::estimate_source_generation_memory(
                    &self.request,
                    plan,
                    self.refinement.as_ref(),
                )?
            }
            None => match &self.refinement {
                Some(plan) => {
                    oi_kit_inference_runtime::memory_forecast::estimate_refinement_memory(
                        &self.request,
                        plan,
                    )?
                }
                None => oi_kit_inference_runtime::memory_estimation::estimate_generation_memory(
                    &self.request,
                )?,
            },
        };
        for assumption in &self.estimate.assumptions {
            if !estimate.assumptions.contains(assumption) {
                estimate.assumptions.push(assumption.clone());
            }
        }
        self.estimate = estimate;
        Ok(())
    }
}

pub(super) fn speculative_forecast_settings(
    mut settings: PreparedChatGenerationSettings,
) -> (PreparedChatGenerationSettings, DecodingMode) {
    let mode = settings.decoding_mode.unwrap_or_default();
    // Draft storage is projected separately. Size the base target in the
    // requested score mode even when its trained default is different.
    settings.decoding_mode = Some(match mode {
        DecodingMode::SelfSpeculation(_) => DecodingMode::Autoregressive,
        mode => mode,
    });
    (settings, mode)
}

fn failure(error: impl std::fmt::Display) -> GenerationForecastError {
    CapabilityError::Observation(error.to_string()).into()
}
fn chunk_tokens(policy: oi_kit_inference_core::PrefillChunkPolicy, positions: u64) -> u64 {
    match policy {
        oi_kit_inference_core::PrefillChunkPolicy::Unchunked => positions.max(1),
        bounded => bounded.unresolved_limit().get() as u64,
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: GenerationForecastSession<B> + oi_kit_inference_core::TextExecutionSession<B>,
    > LoadedModel<B, S>
{
    /// Forecasts a raw-token speculative lane with its actual selected drafter.
    /// Uses the same accounting as prepared ordinary and controlled requests.
    pub fn forecast_speculative_token_ids<D>(
        &self,
        token_ids: &[u32],
        settings: PreparedChatGenerationSettings,
        drafting: &oi_kit_inference_core::SpeculativeDraft<'_, D>,
        options: &GenerationForecastOptions,
    ) -> Result<GenerationForecast, GenerationForecastError>
    where
        S: SpeculativeForecastSession<B, D>,
    {
        let (settings, mode) = speculative_forecast_settings(settings);
        let mut forecast = self.forecast_token_ids(token_ids, settings, options)?;
        self.project_speculation(&mut forecast, drafting, mode, options, None)?;
        Ok(forecast)
    }

    pub(super) fn project_speculation<D>(
        &self,
        forecast: &mut GenerationForecast,
        drafting: &oi_kit_inference_core::SpeculativeDraft<'_, D>,
        mode: DecodingMode,
        options: &GenerationForecastOptions,
        limits: Option<SpeculationOptions>,
    ) -> Result<(), GenerationForecastError>
    where
        S: SpeculativeForecastSession<B, D>,
    {
        let speculative = match mode {
            DecodingMode::SelfSpeculation(options) => options,
            _ => limits.unwrap_or_default(),
        };
        if let DecodingMode::SelfSpeculation(options) = mode {
            let shared = matches!(
                drafting,
                oi_kit_inference_core::SpeculativeDraft::SharedBackbone
            ) || matches!(drafting, oi_kit_inference_core::SpeculativeDraft::Target)
                && self.runtime.session().decoding_capabilities().speculation;
            if !shared
                && (options.request().draft_adapter || options.request().refinement.is_some())
            {
                return Err(failure(
                    "masked refinement and draft adapters require a shared-backbone source",
                ));
            }
        }
        let Some(profile) = S::speculative_memory_profile(&self.runtime, drafting)? else {
            return mark_speculative_forecast(forecast);
        };
        self.project_speculation_profile(
            forecast,
            profile,
            S::speculative_target_memory_profile(&self.runtime)?,
            speculative,
            mode,
            options,
        )
    }

    fn project_speculation_profile(
        &self,
        forecast: &mut GenerationForecast,
        profile: oi_kit_inference_runtime::memory_forecast::SpeculativeMemoryProfile,
        target_profile: LoadedMemoryProfile,
        speculative: SpeculationOptions,
        mode: DecodingMode,
        options: &GenerationForecastOptions,
    ) -> Result<(), GenerationForecastError> {
        if matches!(mode, DecodingMode::SelfSpeculation(_))
            && speculative.request().max_draft_tokens.get() as u64 > profile.proposal_capacity
        {
            return Err(failure(
                "forecast proposal width exceeds the selected drafter capacity",
            ));
        }
        forecast.execution = ForecastExecutionContract {
            input_retention: forecast.execution.input_retention,
            full_pass_reason: Some(
                "selected speculative transaction uses full-pass prefill".into(),
            ),
            logits: LogitsWorkspace::EveryPosition,
        };
        // Speculative lanes have isolated target state, even if an unrelated
        // ordinary session has advanced. Observe that exact lane selection.
        let target = loaded_forecast(
            target_profile,
            forecast.request.input,
            forecast
                .request
                .max_output_tokens
                .unwrap_or(forecast.request.forecast_output_tokens),
            oi_kit_inference_core::PrefillChunkPolicy::Unchunked,
            forecast.execution.clone(),
            options,
        )?;
        forecast.request = target.request;
        forecast
            .estimate
            .assumptions
            .extend(target.estimate.assumptions);
        forecast.request.prefill_chunk_tokens = forecast.request.input.model_positions.max(1);
        for domain in &mut forecast.request.domains {
            for execution in &mut domain.executions {
                execution.logits = LogitsWorkspace::EveryPosition;
            }
        }
        let ordinary_draft = profile
            .draft
            .map(|profile| {
                loaded_forecast(
                    profile,
                    forecast.request.input,
                    forecast
                        .request
                        .max_output_tokens
                        .unwrap_or(forecast.request.forecast_output_tokens),
                    oi_kit_inference_core::PrefillChunkPolicy::Unchunked,
                    forecast.execution.clone(),
                    options,
                )
            })
            .transpose()?;
        if let Some(draft) = &ordinary_draft {
            forecast
                .estimate
                .assumptions
                .extend(draft.estimate.assumptions.clone());
        }
        let (draft, conditioned) =
            match profile.conditioned {
                Some(assistant) => {
                    if ordinary_draft.is_some() {
                        return Err(oi_kit_inference_core::CapabilityError::InvalidConfiguration {
                        field: "speculative memory",
                        detail:
                            "conditioned and autoregressive draft owners are mutually exclusive"
                                .into(),
                    }
                    .into());
                    }
                    let (request, plan) = assistant.into_request(
                        forecast.request.input,
                        forecast
                            .request
                            .max_output_tokens
                            .unwrap_or(forecast.request.forecast_output_tokens),
                        options,
                    )?;
                    (Some(request), Some(plan))
                }
                None => (ordinary_draft.map(|f| f.request), None),
            };
        let mut embedded = profile
            .embedded
            .as_ref()
            .map(|topology| {
                oi_kit_inference_runtime::memory_forecast::EmbeddedPredictionMemoryPlan::from_topology(
                    topology,
                    &forecast.request,
                    &options.calibration,
                )
            })
            .transpose()?;
        if let Some(embedded) = embedded.as_mut() {
            forecast.estimate.assumptions.extend(
                oi_kit_inference_runtime::memory_forecast::apply_embedded_parameter_conversion_credit(
                    &mut forecast.request,
                    embedded,
                    profile.parameter_conversions.as_deref(),
                )?,
            );
        }
        forecast.speculative = Some(SpeculativeMemoryPlan {
            conditioned,
            shared_backbone: profile.shared_backbone.map(|mut shared| { if !matches!(mode, DecodingMode::SelfSpeculation(options) if options.request().draft_adapter) { shared.adapter = None; } shared }),
            embedded,
            draft,
            auxiliary_bytes_per_position: profile.auxiliary_bytes_per_position,
            sampling_bytes_per_vocabulary_entry: profile.sampling_bytes_per_vocabulary_entry,
            max_draft_tokens: if matches!(mode, DecodingMode::SelfSpeculation(_)) { speculative.request().max_draft_tokens.get() as u64 } else { 0 },
            scheduler: oi_kit_inference_core::GenerationRequestConfig { decoding_mode: mode, ..Default::default() }.scheduler_options(speculative.request().scheduler),
            shared_allocator: profile.shared_allocator,
        });
        if let DecodingMode::Diffusion { policy } = mode {
            match S::refinement_memory_plan(&self.runtime, policy)? {
                Some(plan) => forecast.refinement = Some(plan),
                None => mark_specialized(
                    forecast,
                    "complete refinement invocation and finalization storage is not projected",
                )?,
            }
        }
        forecast.reestimate()
    }

    pub(super) fn forecast_input(
        &self,
        input: &PreparedChatInput<'_, S::Prompt>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        instrumented: bool,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        input
            .validate_session(&self.session_identity)
            .map_err(|error| CapabilityError::Observation(error.to_string()))?;
        let count = match input {
            PreparedChatInput::SessionBound { payload, .. } => payload.count(),
            PreparedChatInput::RenderedPrompt(chat) => self.count_prepared_chat(chat)?,
            PreparedChatInput::TokenIds { token_ids, .. } => self.count_token_ids(token_ids)?,
            PreparedChatInput::PreparedInput { prompt, .. } => self.count_prepared_input(prompt)?,
        };
        self.forecast_count(
            count,
            input.prepared_prompt(),
            settings,
            options,
            instrumented,
        )
    }

    /// Forecasts an encoded ordinary request using checkpoint-resolved output
    /// limits and the same settings as ordinary or controlled generation.
    ///
    /// Call on fresh/reset request state; use a controlled continuation forecast
    /// for an existing request. Reads current conversion claims without settling,
    /// allocating execution resources, trimming or consuming observation budgets.
    /// After trim, query again to remove released bindings' cast credit. Retained
    /// conversions are already part of resident parameters, while possible new
    /// retention is a subset of pending workspace. A retention ceiling does not
    /// clamp temporary casts or turn missing native facts into finite bounds.
    pub fn forecast_token_ids(
        &self,
        token_ids: &[u32],
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        self.forecast_count(
            self.count_token_ids(token_ids)?,
            None,
            settings,
            options,
            false,
        )
    }

    /// Forecasts a prepared observed request before uninterrupted execution or
    /// `start_controlled_*`. Trace-only requests preserve ordinary chunking.
    /// Instrumented requests project admitted selections where native costs are known,
    /// falling back to admitted logical storage limits otherwise. Both allow one
    /// retained record history and one compact JSON trace. Extra application
    /// copies, snapshots and branches need separate allowances; unrelated unknown
    /// costs remain unknown. Forecasting does not consume capture/trace budgets.
    #[cfg(feature = "tensor-capture")]
    pub fn forecast_observed_generation(
        &self,
        prepared: &PreparedObservedGeneration<S::Prompt>,
        options: &GenerationForecastOptions,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        if prepared.session_identity != self.session_identity {
            return Err(failure(
                "prepared forecast request belongs to a different loaded session",
            ));
        }
        let instrumented = !prepared.capture_plan().is_empty() || prepared.intervention.is_some();
        let mut result = self.forecast_count(
            match prepared.prompt.as_ref() {
                Some(prompt) => self.count_prepared_input(prompt)?,
                None => self.count_token_ids(&prepared.prompt_token_ids)?,
            },
            prepared.prompt.as_ref(),
            prepared.settings,
            options,
            instrumented,
        )?;
        if instrumented {
            // The prediction projection counts one prefill record batch. Split
            // prefill can emit and charge multiple batches at prediction zero.
            let plain_tokens = prepared.prompt.as_ref().map_or_else(
                || Some(prepared.prompt_token_ids.len()),
                S::plain_text_prefill_tokens,
            );
            let may_split = self
                .runtime
                .session()
                .text_prefill_chunking_support()
                .is_ok()
                && plain_tokens.is_some_and(|tokens| {
                    let policy = prepared.settings.prefill;
                    let chunk = policy.automatic_reserve_bytes().map_or_else(
                        || policy.unresolved_limit(),
                        |reserve| S::automatic_prefill_chunk(&self.runtime, tokens, 0, reserve),
                    );
                    tokens > chunk.get()
                });
            let projection = if may_split {
                None
            } else {
                S::capture_memory_projection(
                    &self.runtime,
                    prepared.capture_plan(),
                    prepared.intervention.as_ref(),
                    0,
                )?
            };
            result.capture = Some(CaptureMemoryPlan::new(
                &result.request,
                prepared.capture_plan(),
                prepared.intervention.as_ref(),
                prepared.trace_limits,
                S::capture_transforms_complete_per_step(&self.runtime),
                projection,
            ));
            result.reestimate()?;
        }
        Ok(result)
    }

    fn forecast_count(
        &self,
        input: InputTokenCount,
        prompt: Option<&S::Prompt>,
        settings: PreparedChatGenerationSettings,
        options: &GenerationForecastOptions,
        instrumented: bool,
    ) -> Result<GenerationForecast, GenerationForecastError> {
        let (_, output) =
            self.resolve_text_generation_settings(settings, || Ok(input.model_positions))?;
        let profile = S::loaded_memory_profile(&self.runtime)?;
        let contract = S::forecast_execution_contract(&self.runtime, prompt, instrumented);
        let prefill = match settings.prefill.automatic_reserve_bytes() {
            Some(reserve)
                if !instrumented
                    && contract.full_pass_reason.is_none()
                    && input.media_positions == 0
                    && prompt
                        .is_none_or(|prompt| S::plain_text_prefill_tokens(prompt).is_some()) =>
            {
                let tokens = usize::try_from(input.text_tokens).map_err(failure)?;
                oi_kit_inference_core::PrefillChunkPolicy::Bounded(S::automatic_prefill_chunk(
                    &self.runtime,
                    tokens,
                    0,
                    reserve,
                ))
            }
            _ => settings.prefill,
        };
        let target_profile = profile.clone();
        let mut forecast = loaded_forecast(
            profile,
            input,
            output.get() as u64,
            prefill,
            contract,
            options,
        )?;
        if let Some(DecodingMode::SelfSpeculation(speculative)) = settings.decoding_mode {
            match S::shared_backbone_memory_profile(&self.runtime)? {
                Some(profile) => self.project_speculation_profile(
                    &mut forecast,
                    profile,
                    target_profile,
                    speculative,
                    DecodingMode::SelfSpeculation(speculative),
                    options,
                )?,
                None => mark_speculative_forecast(&mut forecast)?,
            }
        } else if matches!(
            settings
                .decoding_mode
                .unwrap_or_else(|| self.runtime.session().default_decoding_mode()),
            DecodingMode::Diffusion { .. }
        ) {
            let policy = match settings.decoding_mode {
                Some(DecodingMode::Diffusion { policy }) => policy,
                _ => None,
            };
            match S::refinement_memory_plan(&self.runtime, policy)? {
                Some(plan) => {
                    forecast.refinement = Some(plan);
                    forecast.reestimate()?;
                }
                None => mark_specialized(
                    &mut forecast,
                    "complete refinement invocation and finalization storage is not projected",
                )?,
            }
        }
        Ok(forecast)
    }
}

/// Marks a target-only forecast incomplete when concurrent speculative resources
/// have not been projected. Used by planned raw-token consumers as well.
pub fn mark_speculative_forecast(
    forecast: &mut GenerationForecast,
) -> Result<(), GenerationForecastError> {
    mark_specialized(
        forecast,
        "speculative draft and verification state overlap is not projected",
    )
}

fn mark_specialized(
    forecast: &mut GenerationForecast,
    reason: &str,
) -> Result<(), GenerationForecastError> {
    forecast.execution.full_pass_reason = Some(reason.into());
    forecast.speculative = None;
    forecast.refinement = None;
    forecast.execution.logits = LogitsWorkspace::EveryPosition;
    forecast.request.prefill_chunk_tokens = forecast.request.input.model_positions.max(1);
    for domain in &mut forecast.request.domains {
        domain.staging.upper_bytes = None;
        domain.staging.detail = format!("{}; {reason}", domain.staging.detail);
        for execution in &mut domain.executions {
            execution.logits = LogitsWorkspace::EveryPosition;
        }
    }
    forecast.reestimate()?;
    Ok(())
}

pub(super) fn loaded_forecast(
    profile: LoadedMemoryProfile,
    input: InputTokenCount,
    output: u64,
    prefill: oi_kit_inference_core::PrefillChunkPolicy,
    contract: ForecastExecutionContract,
    options: &GenerationForecastOptions,
) -> Result<GenerationForecast, GenerationForecastError> {
    let (request, assumptions) =
        oi_kit_inference_runtime::memory_forecast::loaded_generation_request(
            profile,
            input,
            output,
            prefill,
            contract.clone(),
            options,
        )?;
    let mut estimate =
        oi_kit_inference_runtime::memory_estimation::estimate_generation_memory(&request)?;
    estimate.assumptions.extend(assumptions);
    estimate.assumptions.push("Loaded request: loading is excluded; only declared resident parameter bytes are deducted, never process-global active allocation counters.".into());
    Ok(GenerationForecast {
        refinement: None,
        #[cfg(feature = "tensor-capture")]
        capture: None,
        speculative: None,
        request,
        estimate,
        execution: contract,
        requested_chunk_tokens: chunk_tokens(prefill, input.model_positions),
    })
}

#[cfg(test)]
mod tests;

/// Forecasts retained cold selection with the library's shared calibration.
pub fn forecast_inspected_generation(
    inspection: &oi_kit_inference_architectures::ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
    calibration: &ForecastCalibration,
) -> Result<GenerationForecast, GenerationForecastError> {
    let mut request = inspected_generation_memory_request(inspection, options)?;
    let selected = inspection
        .selected()
        .ok_or_else(|| failure("cold execution selection unavailable"))?;
    let full_pass_reason = selected
        .preparation()
        .prefill_chunking_support()
        .err()
        .map(str::to_owned)
        .or_else(|| {
            (options.input.model_positions != options.input.text_tokens
                && selected
                    .preparation()
                    .execution()
                    .text_realization()
                    .requirements()
                    .prefill_input_retention()
                    == oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::TokenIds)
                .then(|| "prepared media input requires a complete prefill pass".into())
        });
    let modeled_final_position = full_pass_reason.is_none()
        && request
            .domains
            .iter()
            .flat_map(|d| &d.executions)
            .all(|e| e.execution_topology.is_some());
    let execution = ForecastExecutionContract {
        input_retention: selected
            .preparation()
            .execution()
            .text_realization()
            .requirements()
            .prefill_input_retention(),
        full_pass_reason,
        logits: if modeled_final_position {
            LogitsWorkspace::FinalPosition
        } else {
            LogitsWorkspace::EveryPosition
        },
    };
    for domain in &mut request.domains {
        for e in &mut domain.executions {
            e.logits = execution.logits;
        }
    }
    calibration.apply(&mut request)?;
    let mut estimate =
        oi_kit_inference_runtime::memory_estimation::estimate_generation_memory(&request)?;
    estimate.assumptions.extend(
        oi_kit_inference_architectures::memory_estimation::generation_memory_geometry(
            selected.inspection().architecture_plan(),
        )?
        .assumptions,
    );
    Ok(GenerationForecast {
        #[cfg(feature = "tensor-capture")]
        capture: None,
        speculative: None,
        refinement: None,
        request,
        estimate,
        execution,
        requested_chunk_tokens: options.prefill_chunk_tokens,
    })
}
