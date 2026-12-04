use std::{io, path::PathBuf};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppCoreError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error(transparent)]
    Engine(#[from] uzu::engine::EngineError),
    #[error(transparent)]
    Storage(#[from] uzu::storage::StorageError),
    #[error(transparent)]
    ChatSession(#[from] nagare::chat::ChatSessionError),
    #[error(transparent)]
    ClassificationSession(#[from] nagare::classification::ClassificationSessionError),
    #[error(transparent)]
    DecisionSession(#[from] nagare::decision::DecisionSessionError),
    #[error("unable to resolve application directory: {kind}")]
    MissingDirectory {
        kind: &'static str,
    },
    #[error("invalid path `{path}`: {reason}")]
    InvalidPath {
        path: String,
        reason: &'static str,
    },
    #[error("model `{reference}` was not found")]
    ModelNotFound {
        reference: String,
    },
    #[error("model `{reference}` is not a {expected} model")]
    UnsupportedModelKind {
        reference: String,
        expected: &'static str,
    },
    #[error("model `{reference}` is not downloaded")]
    ModelNotDownloaded {
        reference: String,
    },
    #[error("conversation `{id}` was not found")]
    ConversationNotFound {
        id: String,
    },
    #[error("attachment `{hash}` was not found")]
    AttachmentNotFound {
        hash: String,
    },
    #[error("corrupt settings moved to backup `{backup_path}`: {source}")]
    CorruptSettings {
        backup_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid {field}: {reason}")]
    InvalidInput {
        field: &'static str,
        reason: String,
    },
    #[error("no active run with id `{run_id}`")]
    NoActiveRun {
        run_id: String,
    },
    #[error("insufficient disk space: available {available_bytes} bytes, required {required_bytes} bytes")]
    InsufficientDiskSpace {
        available_bytes: u64,
        required_bytes: u64,
    },
    #[error("authorization failed: {0}")]
    Authorization(String),
}

pub type AppCoreResult<T> = Result<T, AppCoreError>;
