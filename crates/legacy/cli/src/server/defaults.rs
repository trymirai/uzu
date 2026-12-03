//! Server-wide defaults, set from the command line (llama-server style flags).
//!
//! Every field is optional; `ServerDefaults::default()` changes nothing, which is what the stock
//! `cli server` uses.

use uzu::types::basic::{Grammar, ReasoningEffort, SamplingPolicy};

#[derive(Clone, Debug, Default)]
pub struct ServerDefaults {
    /// Sampling configured by flags such as `--temp`; `Default` means "no flags given".
    pub sampling: SamplingPolicy,
    /// Token limit for requests that do not set `max_tokens`.
    pub n_predict: Option<u32>,
    /// Applied to requests that do not carry a `response_format`.
    pub grammar: Option<Grammar>,
    /// Applied to requests that do not choose a reasoning effort or `enable_thinking`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Reject request fields the engine cannot honour (presence/frequency penalty, logit_bias, n > 1)
    /// instead of silently ignoring them.
    pub strict: bool,
}
