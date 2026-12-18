use std::collections::VecDeque;

use super::{Model, Token};
use crate::{
    backends::{
        Backend,
        common::{Buffer, CommandBufferEncoding, GpuBuffer},
    },
    nn::{
        Encode, Fresh,
        algebra::{Add, AddClaim as _, OrZero, Outer, zero_like},
        embedding::{self, Embedding},
        linear::MatmulClaim as _,
        norm::RmsNormClaim as _,
        residual::{
            self,
            gated::{GatedResidualExpandExec, GatedResidualStream},
        },
        weights::{
            FullPrecision,
            quant::{Affine, Diagonal, Hadamard, InputOutputRotated},
        },
    },
};

pub struct Qwen4<B: Backend> {
    embedding: embedding::Untied<B>,
    residual_head: residual::gated::Head<B>,
    pre_ngram_layer: Qwen4DeltaNetLayer<B>,
    // ngram_layer: NGramDeltaNetLayer<B>,
    // post_ngram_layers: Box<[Qwen4HybridBlock]>,
    kernels: Qwen4Kernels<B>,
}

pub struct Qwen4Kernels<B: Backend> {
    gated_residual_expand: GatedResidualExpandExec<B>,
}

pub struct Qwen4DeltaNetLayer<B: Backend> {
    mixer_connection: Qwen4Connection<B>,
    mlp_connection: Qwen4Connection<B>,
    // mixer: DeltaNet
    // mlp: MoE
}

// XXX: Should this just be an enum instead of using `OrZero`?
type GatedResidual<'a, B: Backend> = Add<&'a GatedResidualStream<B>, OrZero<Outer<TODO, TODO>>>;

pub struct Qwen4Connection<B: Backend> {
    reader_norm_epsilon: f32,
    reader_scale: Diagonal<B>,
    reader_down: InputOutputRotated<Affine<B>, Hadamard<B>>,
    reader_up: InputOutputRotated<Affine<B>, Hadamard<B>>,
    injection: FullPrecision<B>,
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
        command_buffer: &mut B::Encoder,
    ) -> Result<Token, B::Error> {
        // XXX: Wrong logic
        let readout_batch = if !state.pending_tokens.iter().take(input.len()).eq(input) {
            todo!("Discard state if necessary and do prefill except last");
            todo!("last prefill batch") as &[Token]
        } else {
            // TODO: Should we force the input at compile-time to have at least one element?
            &[*input.last().unwrap()]
        };

        let input_buffer = command_buffer.allocate_constant_from_slice(readout_batch)?;
        let input_embedding = self.embedding.embed(&input_buffer, command_buffer)?;
        let output_embedding = self.forward(input_embedding, command_buffer);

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
        input: Embedding<impl GpuBuffer<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Embedding<impl Buffer<B>>, B::Error> {
        let stream =
            self.residual_head.expand(input).encode_expr(Fresh, command_buffer, &self.kernels.gated_residual_expand)?;

        self.pre_ngram_layer.encode((&stream).add(zero_like(&stream)), command_buffer)?;

        todo!("Do ngrams");
        todo!("Do rest of layers");

        // TODO: return actual output
        Ok(input)
    }
}

// XXX: remove
struct TODO;
impl crate::nn::vectors::Vectors for TODO {
    fn shape(&self) -> crate::nn::vectors::Shape {
        todo!()
    }
}
impl crate::nn::algebra::Matrix for TODO {}

impl<B: Backend> Qwen4DeltaNetLayer<B> {
    fn encode(
        &self,
        stream: GatedResidual<'_, B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let inv_streams = 1.0 / stream.left().stream_count() as f32;

        let conn = &self.mixer_connection;
        let normed = (&conn.reader_scale).matmul(stream.rms_norm(conn.reader_norm_epsilon));

        todo!()
    }
}

mod yo {
    use super::TODO;
    use crate::{
        backends::Backend,
        nn::{
            algebra::{Add, Outer},
            residual::gated::GatedResidualStream,
            vectors::Vectors,
        },
    };

    fn probe<T: Vectors>() {}

    fn prob<B: Backend>() {
        probe::<Add<GatedResidualStream<B>, Outer<TODO, TODO>>>()
    }
}
