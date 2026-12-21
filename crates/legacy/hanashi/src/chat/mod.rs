mod config;
mod context;
mod error;
pub mod hanashi;
#[cfg(not(target_family = "wasm"))]
pub mod harmony;
mod history;
mod state;

pub use config::EncodingConfig;
pub use context::TokenizerLocation;
pub use error::Error;
pub use hanashi::renderer::strftime_now;
use shoji::types::{
    basic::{Token, TokenId},
    session::chat::ChatMessage,
};
pub use state::{State, SynchronizationError, SynchronizationResult};

#[cfg(not(target_family = "wasm"))]
use crate::chat::harmony::HarmonyEncodingImpl;
use crate::{Encoding as EncodingTrait, chat::hanashi::HanashiEncodingImpl};

macro_rules! dispatch {
    ($self:expr, $method:ident $(, $arg:expr)*) => {
        match $self {
            Encoding::Hanashi(inner) => inner.$method($($arg),*).map_err(Into::into),
            #[cfg(not(target_family = "wasm"))]
            Encoding::Harmony(inner) => inner.$method($($arg),*).map_err(Into::into),
        }
    };
    (infallible $self:expr, $method:ident $(, $arg:expr)*) => {
        match $self {
            Encoding::Hanashi(inner) => inner.$method($($arg),*),
            #[cfg(not(target_family = "wasm"))]
            Encoding::Harmony(inner) => inner.$method($($arg),*),
        }
    };
}

/// Why the backend committed the previous reply. An open parser by itself
/// cannot distinguish an output limit from interrupted generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Stop,
    Length,
}

/// A verified splice, borrowed until the caller accepts or rejects it.
pub struct AppendPlan<'a> {
    cached: &'a [Token],
    full: &'a [Token],
    cut: usize,
}

impl AppendPlan<'_> {
    pub fn suffix(&self) -> &[Token] {
        &self.full[self.cut..]
    }

    pub fn canonical_len(&self) -> usize {
        self.full.len()
    }

    pub fn exact_prefix(&self) -> bool {
        self.cut == self.cached.len() && self.full.starts_with(self.cached)
    }
}

pub enum Encoding {
    Hanashi(HanashiEncodingImpl),
    #[cfg(not(target_family = "wasm"))]
    Harmony(HarmonyEncodingImpl),
}

impl Encoding {
    pub fn grammar_trigger(&self) -> Option<&str> {
        dispatch!(infallible self, grammar_trigger)
    }

    pub fn image_pad_token_id(&self) -> Option<TokenId> {
        match self {
            Self::Hanashi(inner) => inner.image_pad_token_id(),
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(_) => None,
        }
    }

    pub fn ordered_messages<'a>(
        &self,
        messages: &'a [ChatMessage],
    ) -> Vec<&'a ChatMessage> {
        match self {
            Self::Hanashi(inner) => inner.ordered_messages(messages),
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(_) => messages.iter().collect(),
        }
    }

    /// Encode once. Prepare any image attachments and check capacity in
    /// the callback. Returning None installs the same full encoding on a miss.
    pub fn encode_next<T>(
        &mut self,
        messages: &[ChatMessage],
        prior: Option<Completion>,
        prepare: impl FnOnce(AppendPlan<'_>) -> Option<T>,
    ) -> Result<Option<T>, Error> {
        match self {
            Self::Hanashi(live) => {
                let (mut full, cut) = live.plan_append(messages, prior)?;
                let input = cut.and_then(|cut| {
                    let input = prepare(AppendPlan {
                        cached: &live.state().tokens,
                        full: &full.state().tokens,
                        cut,
                    })?;
                    live.commit_append(&mut full, cut);
                    Some(input)
                });
                *live = full;
                Ok(input)
            },
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(live) => {
                let cached = &live.state().tokens;
                let mut full = live.empty_copy()?;
                full.encode(messages.to_vec())?;
                let plan = AppendPlan {
                    cached,
                    full: &full.state().tokens,
                    cut: cached.len(),
                };
                let input = if let Some(reason) = prior
                    && live.can_continue(reason)
                    && !cached.is_empty()
                    && plan.exact_prefix()
                    && !plan.suffix().is_empty()
                    && history::compatible(&live.state().messages, messages, reason, false)
                {
                    prepare(plan)
                } else {
                    None
                };
                *live = full;
                Ok(input)
            },
        }
    }

    pub fn try_append(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Option<Vec<TokenId>>, Error> {
        match self {
            Self::Hanashi(inner) => inner.try_append(messages).map_err(Into::into),
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(_) => Ok(None),
        }
    }

    /// A terminal flush may publish partial text while disqualifying reuse.
    pub fn decoder_clean(&self) -> bool {
        match self {
            Self::Hanashi(inner) => inner.decoder_clean(),
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(_) => true,
        }
    }

    pub fn flush(&mut self) -> Result<bool, Error> {
        match self {
            Self::Hanashi(inner) => inner.flush().map_err(Into::into),
            #[cfg(not(target_family = "wasm"))]
            Self::Harmony(_) => Ok(false),
        }
    }

    pub fn tokenize(
        &self,
        text: &str,
    ) -> Result<Vec<TokenId>, Error> {
        dispatch!(self, tokenize, text)
    }
}

impl EncodingTrait for Encoding {
    type Config = EncodingConfig;
    type Input = Vec<ChatMessage>;
    type Output = Vec<TokenId>;
    type State = State;
    type Error = Error;

    fn state(&self) -> &Self::State {
        dispatch!(infallible self, state)
    }

    fn reset(&mut self) -> Result<(), Self::Error> {
        dispatch!(self, reset)
    }

    fn encode(
        &mut self,
        value: Self::Input,
    ) -> Result<(), Self::Error> {
        dispatch!(self, encode, value)
    }

    fn decode(
        &mut self,
        value: Self::Output,
    ) -> Result<(), Self::Error> {
        dispatch!(self, decode, value)
    }

    fn supports_tool_calls(&self) -> bool {
        dispatch!(infallible self, supports_tool_calls)
    }

    fn supports_multiple_tool_calls(&self) -> bool {
        dispatch!(infallible self, supports_multiple_tool_calls)
    }
}
