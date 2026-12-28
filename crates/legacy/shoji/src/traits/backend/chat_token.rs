use std::{ops::Range, pin::Pin, sync::Arc};

use tokenizers::Tokenizer;

use crate::{
    traits::backend::{Error, Instance as InstanceTrait},
    types::{
        basic::SamplingParameters,
        session::chat::{ChatConfig, ChatReplyConfig},
    },
};

pub enum TokenStreamOutput {
    LimitReached, // This should be just end of stream
    Token(u64),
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

pub struct StreamImage {
    pub bytes: Vec<u8>,
}

/// What a span of tokens holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenClass {
    /// A user message, which starts a new turn.
    User,
    Reasoning,
    ToolResult,
    /// Assistant text and tool calls.
    Answer,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSpan {
    pub range: Range<u32>,
    pub class: TokenClass,
}

/// Classes of the tokens of a whole dialogue: the cached ones and the new input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenLayout {
    /// Number of tokens described.
    pub length: usize,
    /// Sorted and disjoint. Tokens outside of them, like system messages, have no class.
    pub spans: Vec<TokenSpan>,
}

#[derive(Default)]
pub struct StreamInput {
    pub tokens: Vec<u64>,
    pub images: Vec<StreamImage>,
    /// Filled when [`Instance::uses_token_layout`] asks for it and the classes are known.
    pub layout: Option<TokenLayout>,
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

    /// Whether [`StreamInput::layout`] is of any use to this instance.
    fn uses_token_layout(&self) -> bool {
        false
    }

    fn tokenizer(&self) -> Arc<Tokenizer>;

    fn max_context_length(&self) -> Option<usize>;

    fn stop_token_ids(&self) -> Option<Box<[u64]>>;

    fn sampling_defaults(&self) -> SamplingParameters;
}
