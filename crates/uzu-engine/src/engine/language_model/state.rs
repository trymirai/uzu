use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    encodable_block::{draft::common::DraftState, sampling::PRng, transformer::TransformerState},
    engine::language_model::LanguageModel,
};

pub struct LanguageModelState<B: Backend> {
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DraftState<B>>,
    pub(super) max_context_length: Option<u32>,
    pub(crate) mongrelkv_isolation_salt: Option<String>,
    pub(crate) mongrelkv_hydrated_tokens: u32,
}

impl<B: Backend> LanguageModelState<B> {
    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn context_length(&self) -> u32 {
        self.transformer_state.context_length()
    }

    pub fn mongrelkv_isolation_salt(&self) -> Option<&str> {
        self.mongrelkv_isolation_salt.as_deref()
    }

    pub fn is_mongrelkv_hydrated(&self) -> bool {
        self.mongrelkv_isolation_salt.is_some()
    }

    pub fn mongrelkv_hydrated_tokens(&self) -> u32 {
        self.mongrelkv_hydrated_tokens
    }

    pub(crate) fn max_context_length(&self) -> Option<u32> {
        self.max_context_length
    }

    pub(crate) fn transformer_state_mut(&mut self) -> &mut TransformerState<B> {
        &mut self.transformer_state
    }

    pub(crate) fn mark_mongrelkv_hydrated(
        &mut self,
        isolation_salt: String,
        hydrated_tokens: u32,
    ) {
        // Hydrated KV/recurrent pages do not carry draft hidden features for DFlash/DFlare;
        // disabling speculation on hydrated states prevents stale draft-state drift or rollback.
        self.speculator_state = None;
        self.mongrelkv_isolation_salt = Some(isolation_salt);
        self.mongrelkv_hydrated_tokens = self.mongrelkv_hydrated_tokens.saturating_add(hydrated_tokens);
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
            mongrelkv_isolation_salt: None,
            mongrelkv_hydrated_tokens: 0,
        })
    }
}
