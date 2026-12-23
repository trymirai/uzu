use std::collections::VecDeque;

use super::{Model, Token};
use crate::{
    backends::{
        Backend,
        common::{Buffer, CommandBufferEncoding, GpuBuffer},
    },
    nn::{
        Encode, Fresh,
        activations::{SigmoidClaim as _, SiluClaim as _},
        algebra::{AddClaim as _, MeanGroupsClaim as _, MulClaim as _, OrZero, Outer, ScaleClaim as _, zero_like},
        embedding::{self, Embedding},
        linear::MatmulClaim as _,
        norm::RmsNormClaim as _,
        residual::{
            self,
            gated::{GatedResidualExpandExec, GatedResidualReadExec, GatedResidualStream},
        },
        vectors::ReshapeClaim as _,
        weights::{
            FullPrecision,
            quant::{Affine, Diagonal, Hadamard, InputOutputRotated, InputRotated},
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
    mlp_connection_read: GatedResidualReadExec<B>,
}

pub struct Qwen4DeltaNetLayer<B: Backend> {
    mixer_connection: Qwen4Connection<B>,
    mlp_connection: Qwen4Connection<B>,
    // mixer: DeltaNet
    // XXX: `TODO` stands for the MoE's weights.
    mlp: InputRotated<TODO, Hadamard<B>>,
}

// XXX: Doc. What a sublayer adds to the stream: its output, scaled for each stream by the write
// gates. The next read adds it, so between sublayers the residual is the stream plus this. Zero
// before the first sublayer. The `TODO`s stand for the write gates and the sublayer's output.
// XXX: Should this just be an enum instead of using `OrZero`?
type Contribution = OrZero<Outer<TODO, TODO>>;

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
        let mut stream =
            self.residual_head.expand(input).encode_expr(Fresh, command_buffer, &self.kernels.gated_residual_expand)?;

        let contribution = zero_like(&stream);
        let contribution = self.pre_ngram_layer.encode(&mut stream, contribution, command_buffer, &self.kernels)?;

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
        stream: &mut GatedResidualStream<B>,
        contribution: Contribution,
        command_buffer: &mut B::Encoder,
        kernels: &Qwen4Kernels<B>,
    ) -> Result<Contribution, B::Error> {
        let stream_count = stream.stream_count();
        let inv_streams = 1.0 / stream_count as f32;

        // MoE kernel rotation encoded separately.
        let (moe, moe_input_rotation) = self.mlp.split();

        let mixer_conn = &self.mixer_connection;
        let (contents, buffer) = stream.parts();
        let flat = (&mixer_conn.reader_scale)
            .matmul(contents.add(&contribution).rms_norm(mixer_conn.reader_norm_epsilon).concat_groups(stream_count));

        let hidden = (&mixer_conn.reader_down).matmul(flat.clone()).scale(inv_streams).silu();
        let mix_gates = (&mixer_conn.reader_up).matmul(hidden).sigmoid();
        let mlp_input =
            moe_input_rotation.matmul(flat.clone().mul(mix_gates).split_groups(stream_count).mean_groups(stream_count));

        let write_gates = (&mixer_conn.injection).matmul(flat).scale(inv_streams).sigmoid().scale(2.0);

        let (mlp_input, write_gates) =
            (mlp_input, write_gates).encode_expr(buffer, command_buffer, &kernels.mlp_connection_read)?;

        // let update = moe.forward(mlp_input).encode_expr(Fresh, command_buffer, &kernels.moe)?;

        // XXX: The `TODO`s stand for `write_gates` and `update`, which need `Vectors` types first.
        Ok(OrZero::NonZero(Outer::new(TODO, TODO)))
    }
}

mod yo {
    use crate::nn::vectors::Vectors;

    fn probe<T: Vectors>(t: T) -> T {
        t
    }
}
