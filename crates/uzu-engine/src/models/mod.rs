//! Top-level definitions of Large Language Models.
//!
//! LLMs are described by implementing the [`Model`] trait. The idea is that each concrete struct
//! should describe whatever amount of structure is relevant. It is expected that the top-level
//! implementation of models should be mostly calling shared helpers that handle different
//! assembelies of components from [`crate::nn`].
//!
//! Generally, it is better to try to keep the most amount of structure for a model staticly
//! represented in the type system, since we can always loosen it to be handled in shared code.
//! But, really, there is no level of specificity prescribed for implementors. It is up to the
//! programer's discretion. E.g., when we add support for Qwen3 a natural choice would be having a
//! `Qwen3` struct, but maybe we prefer having a `Qwen3Small` and `Qwen3Big` if we want to focus on
//! different kinds of optimization for low-end devices. Maybe for other LLM families can have just
//! one ultra dynamic struct if we just want to support it for completeness but we don't need to
//! hyper-optimize it.

use crate::backends::Backend;

mod qwen4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(transparent)]
pub struct Token(u32);

/// An LLM implementation.
///
/// Each call takes tokens as input. At the start, these are essentially prefill
/// tokens. To do an autoregressive decoding loop, it is expected to pass in
/// the generated tokens as input again. When the model receives the generated
/// tokens back as input, it is considered as "commiting" said tokens. If they
/// don't match, the model should effectively discard state associated with the
/// uncommited tokens and generate new tokens with the given inputs (or raise
/// an error).
pub trait Model<B: Backend> {
    type Speculator;
    type State;

    /// Generate a token autoregressively.
    fn generate(
        &self,
        input: &[Token],
        state: &mut Self::State,
        command_buffer: &mut B::Encoder,
    ) -> impl Future<Output = Result<Token, B::Error>> + Send;

    /// Speculate tokens and generate multiple tokens in one pass, to better use up memory bandwith. I.e., specdec.
    fn gen_speculative(
        &self,
        input: &[Token],
        speculator: &mut Self::Speculator,
        state: &mut Self::State,
    ) -> impl Future<Output = Box<[Token]>> + Send;

    /// Indicates that the callee should start discarding state immediately, because we intend to
    /// send non-matching tokens (generally because a turn has ended).
    fn trim_state(
        &self,
        state: &mut Self::State,
    ) -> Result<(), B::Error> {
        Ok(())
    }
}

pub struct Session<B: Backend, M: Model<B>> {
    model: M,
    state: M::State,
}

impl<B: Backend, M: Model<B>> Session<B, M> {
    pub async fn generate(
        &mut self,
        input: &[Token],
        command_buffer: &mut B::Encoder,
    ) -> Result<Token, B::Error> {
        self.model.generate(input, &mut self.state, command_buffer).await
    }

    pub async fn gen_speculative(
        &mut self,
        input: &[Token],
        command_buffer: &mut B::Encoder,
    ) -> Result<Token, B::Error> {
        todo!()
    }
}

pub enum DynModelSession<B: Backend> {
    Qwen4(Session<B, qwen4::Qwen4<B>>),
}
