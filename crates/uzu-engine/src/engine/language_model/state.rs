use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
    encodable_block::{draft::common::DraftState, sampling::PRng, transformer::TransformerState},
    engine::language_model::LanguageModel,
};

pub struct LanguageModelState<B: Backend> {
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DraftState<B>>,
    pub(super) max_context_length: Option<u32>,
    /// Number of `tokens` before the last snapshot.
    pub(super) snapshot_position: Option<usize>,
}

impl<B: Backend> LanguageModelState<B> {
    /// Only plain attention and delta net layers support snapshots.
    pub fn snapshot_supported(&self) -> bool {
        self.transformer_state.snapshot_supported()
            && self.speculator_state.as_ref().is_none_or(DraftState::snapshot_supported)
    }

    pub(super) fn encode_snapshot(
        &mut self,
        command_buffer: &mut B::Encoder,
    ) {
        self.transformer_state.encode_snapshot(command_buffer);
        if let Some(speculator_state) = &mut self.speculator_state {
            speculator_state.encode_snapshot(command_buffer);
        }
        self.snapshot_position = Some(self.tokens.len());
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
            snapshot_position: None,
        })
    }

    /// Returns `state` to its last snapshot if `tokens` start with the tokens before it. Returns how many those are.
    pub async fn rewind(
        &self,
        state: &mut LanguageModelState<B>,
        tokens: &[u64],
    ) -> Result<Option<usize>, B::Error> {
        let Some(position) = state.snapshot_position.filter(|&position| tokens.starts_with(&state.tokens[..position]))
        else {
            return Ok(None);
        };

        let mut command_buffer = self.engine.context.create_command_buffer(Some("rewind"), None)?;
        state.transformer_state.encode_restore(&mut command_buffer);
        if let Some(speculator_state) = &mut state.speculator_state {
            speculator_state.encode_restore(&mut command_buffer);
        }
        command_buffer.end_encoding().submit().wait_until_completed().await?;

        state.tokens.truncate(position);
        Ok(Some(position))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/rewind_test.rs"]
mod tests;
