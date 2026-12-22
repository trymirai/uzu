#[mirai_bindings::export(Error)]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum EngineError {
    #[error("Tokio error: {message}")]
    TokioError {
        message: String,
    },
    #[error(transparent)]
    Storage(#[from] crate::storage::StorageError),
    #[error(transparent)]
    Registry(#[from] crate::registry::RegistryError),
    #[error("Unable to create backend")]
    UnableToCreateBackend {},
    #[error("Backend not found")]
    BackendNotFound {},
    #[error("Ambiguous model reference `{reference}`: {message}")]
    AmbiguousModel {
        reference: String,
        message: String,
    },
    #[error(transparent)]
    ChatSession(#[from] nagare::chat::ChatSessionError),
    #[cfg(not(target_family = "wasm"))]
    #[error(transparent)]
    ClassificationSession(#[from] nagare::classification::ClassificationSessionError),
    #[error(transparent)]
    DecisionSession(#[from] nagare::decision::DecisionSessionError),
    #[cfg(not(target_family = "wasm"))]
    #[error(transparent)]
    TextToSpeechSession(#[from] nagare::text_to_speech::TextToSpeechSessionError),
    #[error("Unable to read model configuration: {message}")]
    ModelConfig {
        message: String,
    },
}
