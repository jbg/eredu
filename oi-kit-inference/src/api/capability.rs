//! Facade composition of portable capability policy and backend observations.

use oi_kit_inference_core::{
    apply_admission_policy, AdmissionRequest, AdmissionResult, AvailableMemory, CapabilityError,
    InputTokenCount, ModelCapabilities, ModelCapabilitySession, RuntimeStateEstimate,
    StaticMemoryReport,
};

use super::LoadedModel;
use crate::runtime::chat::PreparedChat;

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B> + ModelCapabilitySession<B>,
    > LoadedModel<B, S>
{
    /// Returns backend-independent capabilities derived from validated loaded state.
    pub fn capabilities(&self) -> Result<ModelCapabilities, CapabilityError> {
        S::model_capabilities(&self.runtime)
    }

    /// Counts an ordinary encoded prompt exactly.
    pub fn count_token_ids(&self, token_ids: &[u32]) -> Result<InputTokenCount, CapabilityError> {
        let tokens =
            u64::try_from(token_ids.len()).map_err(|_| CapabilityError::ArithmeticOverflow {
                operation: "token-id length",
            })?;
        Ok(InputTokenCount::text(tokens))
    }

    /// Tokenizes and counts a rendered text prompt exactly.
    pub fn count_text(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<InputTokenCount, CapabilityError> {
        let ids = self
            .encode(text, add_special_tokens)
            .map_err(|error| CapabilityError::Observation(error.to_string()))?;
        self.count_token_ids(&ids)
    }

    /// Counts the exact rendered prompt stored in a prepared chat.
    pub fn count_prepared_chat(
        &self,
        chat: &PreparedChat,
    ) -> Result<InputTokenCount, CapabilityError> {
        self.count_text(chat.rendered_prompt(), false)
    }

    /// Counts text IDs and actual model positions in a backend-prepared input.
    pub fn count_prepared_input(
        &self,
        input: &S::Prompt,
    ) -> Result<InputTokenCount, CapabilityError> {
        S::count_prepared_input(&self.runtime, input)
    }

    /// Estimates persistent request state and prepared-media execution workspace.
    pub fn estimate_runtime_state(
        &self,
        input: InputTokenCount,
        max_output_tokens: u64,
        batch_size: u64,
    ) -> Result<RuntimeStateEstimate, CapabilityError> {
        S::estimate_runtime_state(&self.runtime, input, max_output_tokens, batch_size)
    }

    /// Reports logical checkpoint/residency accounting and backend allocator observations.
    pub fn static_memory(&self) -> Result<StaticMemoryReport, CapabilityError> {
        S::static_memory(&self.runtime)
    }

    /// Applies portable context and memory policy without allocating a model cache.
    pub fn admit(
        &self,
        request: AdmissionRequest,
        available: Option<&AvailableMemory>,
    ) -> Result<AdmissionResult, CapabilityError> {
        let capabilities = self.capabilities()?;
        let state = self.estimate_runtime_state(
            request.input,
            request.max_output_tokens,
            request.batch_size,
        )?;
        apply_admission_policy(&capabilities, request, state, available)
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B> + ModelCapabilitySession<B>,
    > LoadedModel<B, S>
{
    /// Reads this execution's conversion-retention budgets without evaluating,
    /// settling, or changing request state. Embedded owners share these budgets.
    ///
    /// Reports requested/effective policy, eligibility, scope and current retained
    /// plus reserved payload. Use the effective policy rather than assuming the
    /// load request was eligible. An unavailable/unsupported observation is not
    /// zero usage. Retained payload is already a subset of resident parameters;
    /// reservations are admission usage, not proof of materialized storage.
    /// Reset preserves claims; [`Self::trim_parameter_conversions`] releases them.
    pub fn parameter_conversion_retention(
        &self,
    ) -> Result<
        oi_kit_inference_core::Observed<
            Vec<oi_kit_inference_core::residency::ParameterConversionRetentionReport>,
        >,
        oi_kit_inference_core::BackendFailure,
    > {
        S::parameter_conversion_retention(&self.runtime)
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B> + ModelCapabilitySession<B>,
        D: oi_kit_inference_core::residency::ParameterConversionRetentionObserver,
    > super::PlannedModel<B, S, oi_kit_inference_core::RealizedDrafting<D>>
{
    /// Reports every loaded participant's retention budget. External drafting
    /// has an independent allowance; embedded owners are included in the target.
    /// Queries never settle, evaluate, reserve, or advance execution.
    /// Group usage is admission accounting, not an additive physical-residency
    /// total: separate groups can claim the same allocation independently.
    pub fn parameter_conversion_retention(
        &self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionReport,
        oi_kit_inference_core::BackendFailure,
    > {
        Ok(
            oi_kit_inference_core::residency::ExecutionConversionRetentionReport {
                target: self.model().parameter_conversion_retention()?,
                external_drafter: match self.drafting() {
                    oi_kit_inference_core::RealizedDrafting::External(draft) => {
                        Some(draft.parameter_conversion_retention()?)
                    }
                    _ => None,
                },
            },
        )
    }
}

impl<
        B: oi_kit_inference_core::TextGenerationBackend,
        S: oi_kit_inference_core::TextExecutionSession<B> + ModelCapabilitySession<B>,
        D: oi_kit_inference_core::residency::ParameterConversionRetentionTrimmer,
    > super::PlannedModel<B, S, oi_kit_inference_core::RealizedDrafting<D>>
{
    /// Releases optional conversions for the target and separately loaded drafter.
    /// Each participant establishes its ordinary settled boundary; no request
    /// state, sampling state or allocator-cache policy is changed.
    /// Results describe released claims, not bytes returned to the OS. Repeated
    /// trimming is idempotent, and future inference can admit conversions again.
    /// The target is trimmed first; a subsequent drafter error does not undo that
    /// release. Re-query usage after an error rather than assuming an atomic trim
    /// across participants.
    pub fn trim_parameter_conversions(
        &mut self,
    ) -> Result<
        oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        let (model, drafting) = self.parts_mut();
        let target = model.trim_parameter_conversions()?;
        let external_drafter = match drafting {
            oi_kit_inference_core::RealizedDrafting::External(draft) => {
                Some(draft.trim_parameter_conversions()?)
            }
            _ => None,
        };
        Ok(
            oi_kit_inference_core::residency::ExecutionConversionRetentionTrimReport {
                target,
                external_drafter,
            },
        )
    }
}
