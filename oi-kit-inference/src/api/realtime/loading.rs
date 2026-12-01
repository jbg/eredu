//! Protocol-specific options for architecture-dispatched realtime loading.

use oi_kit_inference_architectures::voicechat::component_residency::VoiceChatResidencyPolicy;
use oi_kit_inference_runtime::{CacheResidencyPolicy, NormalizedLoadRequest};

use super::VoiceChatStartOptions;

/// Host and resource policy for a PCM speech conversation.
#[derive(Debug, Clone)]
pub struct SpeechSessionOptions {
    /// Eligible matrix transformations, realized through bounded prepared storage.
    pub quantization:
        oi_kit_inference_architectures::voicechat::quantization::SpeechQuantizationPolicy,
    /// Conversation, queue, sampling and recorded-time controls.
    pub conversation: VoiceChatStartOptions,
    /// Exact independent parameter pools for the selected speech graph.
    pub parameters: VoiceChatResidencyPolicy,
    /// Requested realization of both backbone and TTS attention state.
    pub state: CacheResidencyPolicy,
    /// Maximum storage and temporary bytes for one unpublished neural branch.
    pub max_branch_bytes: u64,
    /// Cumulative copy budget shared by isolated descendants.
    pub max_total_copy_bytes: u64,
    /// Seed for the shared speech sampler. Phrase streams have separate seeds.
    pub seed: u64,
}

/// Required input protocol and its policy. Artifact discovery chooses the family;
/// an incompatible protocol fails before native resources are allocated.
#[derive(Debug, Clone)]
pub enum RealtimeLoadOptions {
    /// Categorical text/audio-code frames, including Moshi and PersonaPlex.
    Categorical(NormalizedLoadRequest),
    /// PCM input with speech, transcription, text and conversational tool events.
    Speech(SpeechSessionOptions),
}

impl RealtimeLoadOptions {
    pub(super) fn protocol(&self) -> &'static str {
        match self {
            Self::Categorical(_) => "categorical",
            Self::Speech(_) => "PCM conversation",
        }
    }
}
