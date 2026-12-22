use std::sync::Arc;

use shoji::{
    traits::{
        Backend,
        backend::{chat_message::Instance as ChatMessageInstance, chat_token::Instance as ChatTokenInstance},
    },
    types::{
        model::{Checkpoint, Model},
        session::chat::ChatConfig,
    },
};
#[cfg(not(target_family = "wasm"))]
use tracing::instrument::WithSubscriber;

use crate::{
    chat::{ChatSessionError, message, token},
    util::helpers::model_reference,
};

#[derive(Clone)]
pub enum ChatInstanceKind {
    Token(Arc<dyn ChatTokenInstance>),
    Message(Arc<dyn ChatMessageInstance>),
}

/// A loaded chat backend instance (model weights, tokenizer, configuration).
/// Cloning is cheap and shares the underlying instance, so multiple [`ChatSession`]s
/// can be created from one [`ChatInstance`] without loading the model again.
#[mirai_bindings::export(Class)]
#[derive(Clone)]
pub struct ChatInstance {
    kind: ChatInstanceKind,
    model: Model,
    reference: String,
    checkpoint: Option<Checkpoint>,
}

impl ChatInstance {
    pub async fn new(
        backend: Arc<dyn Backend>,
        config: ChatConfig,
        model: Model,
        checkpoint: Option<Checkpoint>,
    ) -> Result<Self, ChatSessionError> {
        if !model.is_chat_capable() {
            return Err(ChatSessionError::UnsupportedModel {});
        }
        let reference = model_reference(&model, checkpoint.as_ref());

        let kind_future = {
            let reference = reference.clone();
            async move {
                if let Some(token_backend) = backend.as_chat_via_token_capable() {
                    token::Session::create_instance(token_backend, config, reference).await.map(ChatInstanceKind::Token)
                } else if let Some(message_backend) = backend.as_chat_via_message_capable() {
                    message::Session::create_instance(message_backend, config, reference)
                        .await
                        .map(ChatInstanceKind::Message)
                } else {
                    Err(ChatSessionError::UnsupportedModel {})
                }
            }
        };
        #[cfg(not(target_family = "wasm"))]
        let kind = tokio::spawn(kind_future.with_current_subscriber()).await.map_err(ChatSessionError::backend)??;
        #[cfg(target_family = "wasm")]
        let kind = kind_future.await?;

        Ok(Self {
            kind,
            model,
            reference,
            checkpoint,
        })
    }

    pub fn kind(&self) -> ChatInstanceKind {
        self.kind.clone()
    }

    pub fn reference(&self) -> String {
        self.reference.clone()
    }

    pub fn checkpoint(&self) -> Option<Checkpoint> {
        self.checkpoint.clone()
    }
}

#[mirai_bindings::export(Implementation)]
impl ChatInstance {
    #[mirai_bindings::export(Method(Getter))]
    pub fn model(&self) -> Model {
        self.model.clone()
    }
}
