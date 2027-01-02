use uzu_engine_macros::uzu_config;

use crate::{encodable_block::sampling::SamplingMethod, utils::strict_serde::Unsupported};

#[uzu_config]
pub struct GenerationConfig {
    pub stop_token_ids: Box<[u64]>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub banned_tokens: Option<Unsupported>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<Unsupported>,
    pub frequency_penalty: Option<Unsupported>,
    pub suffix_repetition_length: Option<u32>,
}

/// How many of the last tokens a repetition penalty looks at when the checkpoint does not say.
const DEFAULT_SUFFIX_REPETITION_LENGTH: u32 = 64;

impl GenerationConfig {
    /// Checkpoints write `top_k = 0` for "no limit", and a zero temperature or `top_p` for greedy decoding. The sampler
    /// has no such special values: it would reject every token or divide by zero. A repetition penalty of 1 changes
    /// nothing, and a checkpoint can have a penalty without saying how far back it looks.
    pub fn default_sampling_method(&self) -> SamplingMethod {
        if self.temperature == Some(0.0) || self.top_p == Some(0.0) {
            return SamplingMethod::Greedy;
        }
        let repetition_penalty = self.repetition_penalty.filter(|penalty| *penalty != 1.0);
        let suffix_repetition_length = self.suffix_repetition_length.filter(|length| *length > 0);
        SamplingMethod::Stochastic {
            temperature: self.temperature,
            top_k: self.top_k.filter(|top_k| *top_k > 0),
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty,
            suffix_repetition_length: repetition_penalty
                .map(|_| suffix_repetition_length.unwrap_or(DEFAULT_SUFFIX_REPETITION_LENGTH)),
        }
    }
}

#[cfg(test)]
#[path = "../../../unit/config/model/generation_test.rs"]
mod tests;
