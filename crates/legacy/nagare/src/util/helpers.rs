use std::pin::Pin;

use futures::{Stream, stream};
use shoji::{
    traits::backend::chat_message::Output,
    types::model::{Checkpoint, Model},
};

use crate::chat::ChatSessionError;

pub fn error_stream<'a>(
    err: ChatSessionError
) -> Pin<Box<dyn Stream<Item = Result<Output, ChatSessionError>> + Send + 'a>> {
    Box::pin(stream::once(async move { Err(err) }))
}

/// What a backend opens: the checkpoint directory for on-device models, the identifier otherwise.
pub fn model_reference(
    model: &Model,
    checkpoint: Option<&Checkpoint>,
) -> String {
    match checkpoint {
        Some(checkpoint) => checkpoint.path().to_string_lossy().into_owned(),
        None => model.identifier.clone(),
    }
}
