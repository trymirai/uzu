use std::{
    pin::Pin,
    sync::{Arc, Mutex},
};

use tokenizers::Tokenizer;

use crate::{
    traits::backend::{Error, Instance as InstanceTrait},
    types::{
        basic::SamplingParameters,
        session::{
            chat::{ChatConfig, ChatReplyConfig},
            vision::VisionImage,
        },
    },
};

pub enum TokenStreamOutput {
    LimitReached, // This should be just end of stream
    Token {
        id: u64,
        /// True only on the last token, after the backend has accepted the
        /// entire emitted prefix and completed any speculative work.
        prefix_committed: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct TokenStreamMetrics {
    pub num_prefill_forward_passes: usize,
    pub num_decode_forward_passes: usize,
    pub num_tokens_prefilled: usize,
    pub num_tokens_proposed: usize,
    pub num_tokens_accepted: usize,
    pub num_tokens_returned: usize,
}

pub struct StreamConfig {
    pub reply: ChatReplyConfig,
    /// Generated marker after which grammar constraints apply; absent means immediate enforcement.
    pub grammar_trigger: Option<String>,
}

/// The encoded bytes are immutable so preflight and streaming can share a
/// decode, including EXIF orientation and platform-specific image formats.
pub struct StreamImage {
    bytes: Vec<u8>,
    prepared: Mutex<Option<Result<VisionImage, String>>>,
}

impl From<Vec<u8>> for StreamImage {
    fn from(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            prepared: Mutex::default(),
        }
    }
}

impl StreamImage {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn prepare<T>(
        &self,
        decode: impl FnOnce(&[u8]) -> Result<VisionImage, String>,
        inspect: impl FnOnce(&VisionImage) -> T,
    ) -> Result<T, String> {
        let mut prepared = self.prepared.lock().unwrap();
        prepared.get_or_insert_with(|| decode(&self.bytes)).as_ref().map(inspect).map_err(Clone::clone)
    }

    /// Transfer ownership to the engine so idle sessions don't retain pixels.
    pub fn take_or_decode(
        &self,
        decode: impl FnOnce(&[u8]) -> Result<VisionImage, String>,
    ) -> Result<VisionImage, String> {
        self.prepared.lock().unwrap().take().unwrap_or_else(|| decode(&self.bytes))
    }
}

#[derive(Default)]
pub struct StreamInput {
    pub tokens: Vec<u64>,
    pub images: Vec<StreamImage>,
}
pub type StreamOutput = TokenStreamOutput;
pub type StreamMetrics = Option<TokenStreamMetrics>;

pub trait Backend: Send + Sync {
    fn instance<'a>(
        &'a self,
        reference: String,
        config: ChatConfig,
    ) -> Pin<Box<dyn Future<Output = Result<Box<dyn Instance>, Error>> + Send + 'a>>;
}

pub trait Instance:
    InstanceTrait<
        StreamConfig = StreamConfig,
        StreamInput = StreamInput,
        StreamOutput = StreamOutput,
        StreamMetrics = StreamMetrics,
    >
{
    fn with_config(
        &self,
        config: ChatConfig,
    ) -> Box<dyn Instance>;

    fn with_image_pad_token_id(
        &self,
        image_pad_token_id: u64,
    ) -> Result<Box<dyn Instance>, Error> {
        Err(format!("Backend does not support image pad token {image_pad_token_id}").into())
    }

    /// Physical positions for one image, including its placeholder. Backends
    /// without an exact preflight leave this unknown.
    fn image_token_count(
        &self,
        _image: &StreamImage,
    ) -> Option<usize> {
        None
    }

    fn tokenizer(&self) -> Arc<Tokenizer>;

    fn max_context_length(&self) -> Option<usize>;

    fn stop_token_ids(&self) -> Option<Box<[u64]>>;

    fn sampling_defaults(&self) -> SamplingParameters;
}
