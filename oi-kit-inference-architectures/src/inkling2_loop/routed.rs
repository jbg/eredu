//! Local routed construction over independently installed expert storage.

use std::marker::PhantomData;

use oi_kit_inference_core::{residency::ParameterConversionRetentionTrimReport, BackendFailure};
use oi_kit_inference_nn::{Error, GroupedNeuralBackend, Tensor};
use oi_kit_inference_runtime::{
    executable_binding::routed_session::RoutedStorage, ActivationObserver, BoundLocalComponent,
    ExpertPass, LayerRuntimeState, LocalComponentMechanisms, LocalComponentPolicy,
    ParameterBankLoadOptions, ParameterProvider,
};

use crate::{decoder::LayeredInput, routed_text::PlannedAddressableGatedProduct};

use super::{PreparedDecoder, TextComponent};

/// Ordinary bound Inkling 2 decoder and its exact independently installed expert provider.
pub struct BoundInkling2RoutedText<B, S, D, P> {
    pub(super) component: D,
    provider: P,
    types: PhantomData<fn(B, S)>,
}

type InstalledExperts<B, V> = PlannedAddressableGatedProduct<
    B,
    <V as RoutedStorage<B>>::Bank,
    <V as RoutedStorage<B>>::Movement,
>;

impl PreparedDecoder {
    /// Binds one local causal decoder with selected ordinary and expert residency.
    /// Repeated visits reuse the provider's physical bank identities.
    pub fn bind_local_routed_text<B, S, L, V>(
        &self,
        fingerprint: String,
        ordinary: LocalComponentPolicy,
        experts: ParameterBankLoadOptions,
        local: &L,
        banks: &V,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        BoundInkling2RoutedText<B, S, L::Local<TextComponent<B::Tensor>>, InstalledExperts<B, V>>,
        BackendFailure,
    >
    where
        B: GroupedNeuralBackend,
        S: LayerRuntimeState<B>,
        S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>,
        L: LocalComponentMechanisms<B, S>,
        V: RoutedStorage<B>,
    {
        let (prepared, bank) = self
            .prepare_cached_text::<B>(fingerprint, ordinary, context)
            .map_err(BackendFailure::from_error)?;
        let component = prepared.bind(local, context)?;
        let provider = bank.bind::<B, V>(experts, banks)?;
        Ok(BoundInkling2RoutedText::new(component, provider))
    }
}

impl<B, S, D, P> BoundInkling2RoutedText<B, S, D, P>
where
    B: GroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    D: BoundLocalComponent<TextComponent<B::Tensor>, B, S>,
    P: ParameterProvider<B>,
    P::Error: std::fmt::Display,
{
    pub(super) fn new(component: D, provider: P) -> Self {
        Self {
            component,
            provider,
            types: PhantomData,
        }
    }

    /// Provisions independent per-visit KV and convolution state.
    pub fn fresh_state(&self) -> Result<S, BackendFailure> {
        self.component.fresh_state()
    }

    /// Executes a text chunk through the selected parameter cache and ordinary shared driver.
    pub fn execute(
        &mut self,
        input: LayeredInput<'_, B::Tensor>,
        state: &mut S,
        pass: ExpertPass,
        observer: &mut dyn ActivationObserver<B::Tensor, Error>,
    ) -> Result<B::Tensor, Error> {
        self.component
            .execute_routed(input.into(), state, pass, &mut self.provider, observer)
    }

    /// Releases retained ordinary parameter conversions at a settled boundary.
    pub fn trim_conversions(
        &self,
    ) -> Result<
        Vec<ParameterConversionRetentionTrimReport>,
        oi_kit_inference_core::residency::ParameterConversionTrimError,
    > {
        self.component.trim_conversions()
    }
}
