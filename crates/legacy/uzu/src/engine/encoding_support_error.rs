use hanashi::chat::Error as EncodingError;
use thiserror::Error;

use crate::engine::EngineError;

#[derive(Debug, Error)]
pub enum EncodingSupportError {
    #[error("Parse error: {0}")]
    Parse(#[from] serde_json::Error),
    #[error("Encoding error: {0}")]
    Encoding(#[from] EncodingError),
}

impl From<EncodingSupportError> for EngineError {
    fn from(error: EncodingSupportError) -> Self {
        EngineError::ModelConfig {
            message: error.to_string(),
        }
    }
}
