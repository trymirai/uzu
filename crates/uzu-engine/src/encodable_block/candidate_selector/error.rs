use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    encodable_block::linear::{LinearBlockError, LinearEncodeError},
    safetensors::ParameterLoaderError,
};

#[derive(Debug, Error)]
pub enum CandidateSelectorNewError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("parameter error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error(
        "selector for model dim {model_dim} and vocabulary {vocab_size} doesn't fit the draft's {draft_model_dim} and {draft_vocab_size}"
    )]
    DraftMismatch {
        model_dim: u32,
        vocab_size: u32,
        draft_model_dim: u32,
        draft_vocab_size: u32,
    },
}

#[derive(Debug, Error)]
pub enum CandidateSelectorEncodeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
}
