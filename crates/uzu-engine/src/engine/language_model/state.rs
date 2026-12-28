use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    encodable_block::{draft::common::DraftState, sampling::PRng, transformer::TransformerState},
    engine::language_model::{LanguageModel, demotion::KVDemotionPolicy},
};

pub struct LanguageModelState<B: Backend> {
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DraftState<B>>,
    pub(super) max_context_length: Option<u32>,
    pub(super) kv_demotion_policy: Option<KVDemotionPolicy>,
    /// No stream is open and the last one closed cleanly, so no GPU work uses this state.
    pub(super) is_settled: bool,
}

impl<B: Backend> LanguageModelState<B> {
    /// Whether the last stream closed cleanly, so the state holds exactly the tokens that were returned.
    pub fn is_settled(&self) -> bool {
        self.is_settled
    }

    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn set_sampling_seed(
        &mut self,
        sampling_seed: u64,
    ) {
        self.prng = PRng::new(sampling_seed);
    }
}

#[derive(Debug, Error)]
pub enum LanguageModelCreateEmptyStateError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Requested context length {requested} exceeds the model limit of {limit}")]
    ContextLengthExceeded {
        requested: u32,
        limit: u32,
    },
}

impl<B: Backend> LanguageModel<B> {
    pub fn create_empty_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        let model_limit = self.max_context_length();
        if let (Some(requested), Some(limit)) = (requested_context_length, model_limit)
            && requested > limit
        {
            return Err(LanguageModelCreateEmptyStateError::ContextLengthExceeded {
                requested,
                limit,
            });
        }

        let max_context_length = if self.speculator.is_some() {
            requested_context_length.or(model_limit)
        } else {
            requested_context_length
        };
        let tokens = Vec::new();

        let prng = PRng::new(sampling_seed);

        let transformer_state = self
            .decoder
            .create_empty_state(max_context_length, &self.engine.context)
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        let speculator_state = self
            .speculator
            .as_ref()
            .zip(max_context_length)
            .map(|(speculator, capacity)| speculator.empty_state(capacity))
            .transpose()
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        Ok(LanguageModelState {
            tokens,
            prng,
            transformer_state,
            speculator_state,
            max_context_length,
            kv_demotion_policy: KVDemotionPolicy::from_env(),
            is_settled: true,
        })
    }
}
