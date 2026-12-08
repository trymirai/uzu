use std::collections::VecDeque;

use super::{Model, Token};
use crate::{
    backends::{
        Backend,
        common::{Buffer, CommandBufferEncoding, Encoder},
    },
    nn::embedding::{self, Embedding},
};

pub struct Qwen4<B: Backend> {
    embedding: embedding::Untied<B>,
    // residual: GatedResidualHead<B>,
    // pre_ngram_layer: DeltaNetLayer<B>,
    // ngram_layer: NGramDeltaNetLayer<B>,
    // post_ngram_layers: Box<[Qwen4HybridBlock]>,
}

pub struct Qwen4HybridBlock {
    // deltas: [Layer<B, mixer::DeltaNet, Mlp, Res>; 3],
    // attention: Latyer<B, mixer::Attn, Mlp, Res>,
}

pub struct Qwen4State {
    pending_tokens: VecDeque<Token>,
}

impl<B: Backend> Model<B> for Qwen4<B> {
    // TODO: This should be DFlash? Or DFlashTfm
    type Speculator = !;
    type State = Qwen4State;

    async fn generate(
        &self,
        input: &[Token],
        state: &mut Self::State,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Token, B::Error> {
        let readout_batch = if !state.pending_tokens.iter().take(input.len()).eq(input) {
            todo!("Discard state if necessary and do prefill except last");
            todo!("last prefill batch") as &[Token]
        } else {
            // TODO: Should we force the input at compile-time to have at least one element?
            &[*input.last().unwrap()]
        };

        let input_buffer = command_buffer.allocate_constant_from_slice(readout_batch)?;
        let input_embedding = self.embedding.embed(&input_buffer, command_buffer)?;
        let output_embedding = self.forward(input_embedding);

        let sampled = todo!("Do sampling");

        Ok(sampled)
    }

    async fn gen_speculative(
        &self,
        input: &[Token],
        _speculator: &mut Self::Speculator,
        _state: &mut Self::State,
    ) -> Box<[Token]> {
        unreachable!()
    }
}

impl<B: Backend> Qwen4<B> {
    fn prefill_chunks(input: &[Token]) -> impl Iterator<Item = &[Token]> {
        // TODO: Actually do proper chunking
        input.chunks(4096)
    }

    fn forward(
        &self,
        input: Embedding<impl Buffer<B>>,
    ) -> Embedding<impl Buffer<B>> {
        todo!("Do layer 0");
        todo!("Do ngrams");
        todo!("Do rest of layers");

        // TODO: return actual output
        Ok(input)
    }
}
