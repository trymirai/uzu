use crate::{
    backends::{
        Backend,
        common::{Buffer, BufferMut, CommandBufferEncoding, GpuBuffer, Kernels, kernel::GatedResidualExpandKernel},
    },
    nn::{
        self,
        activations::{Sigmoid, Silu},
        algebra::{Add, MeanGroups, Mul, OrIdentity, OrZero, Outer, Scale},
        embedding::Embedding,
        linear::Matmul,
        norm::RmsNorm,
        vectors::{Reshape, Shape, Vectors},
        weights::{
            FullPrecision,
            quant::{Affine, Diagonal, Hadamard, InputOutputRotated},
        },
    },
};

// TODO: Seems unecessary as a concept.
pub struct Head<B: Backend> {
    stream_count: u32,
    _marker: std::marker::PhantomData<B>,
}

/// Like [`super::Stream`], but has multiple streams per token.
pub struct GatedResidualStream<B: Backend> {
    /// Shape: `[len, stream_count, model_dim]`
    data: B::ScratchBuffer,
    dim: GatedResidualDim,
}

#[derive(Debug, Clone, Copy)]
pub struct GatedResidualDim {
    pub(in crate::nn) len: u32,
    pub(in crate::nn) stream_count: u32,
    pub(in crate::nn) model_dim: u32,
}

impl GatedResidualDim {
    fn shape(&self) -> Shape {
        Shape {
            len: self.len * self.stream_count,
            width: self.model_dim,
        }
    }
}

// XXX: Doc. The vectors a stream holds right now, as an operand of an expression. Say that it
// carries the stream's dimensions and not its buffer: an expression only describes values, and the
// buffer goes to the encode that rewrites it. Say that it keeps the stream borrowed, so nothing
// else can change the stream before that encode.
#[derive(Debug, Clone, Copy)]
pub struct StreamContents<'a> {
    pub(in crate::nn) dim: &'a GatedResidualDim,
}

impl Vectors for StreamContents<'_> {
    fn shape(&self) -> Shape {
        self.dim.shape()
    }
}

impl<B: Backend> GatedResidualStream<B> {
    pub fn stream_count(&self) -> u32 {
        self.dim.stream_count
    }

    // XXX: Doc. Splits the stream into what an expression reads and what an encode rewrites.
    pub fn parts(&mut self) -> (StreamContents<'_>, &mut B::ScratchBuffer) {
        (
            StreamContents {
                dim: &self.dim,
            },
            &mut self.data,
        )
    }
}

impl<B: Backend> Vectors for GatedResidualStream<B> {
    fn shape(&self) -> Shape {
        self.dim.shape()
    }
}

pub struct GatedResidualExpandExec<B: Backend>(<B::Kernels as Kernels<B>>::GatedResidualExpandKernel);

#[must_use]
#[derive(Debug, Clone)]
pub struct GatedResidualExpand<Embeddings> {
    embeddings: Embeddings,
    stream_count: u32,
}

impl<B: Backend> Head<B> {
    pub fn expand<Buf: Buffer<B>>(
        &self,
        embeddings: Embedding<Buf>,
    ) -> GatedResidualExpand<Embedding<Buf>> {
        GatedResidualExpand {
            stream_count: self.stream_count,
            embeddings,
        }
    }
}

impl<B, Buf> nn::Encode<B, GatedResidualExpandExec<B>> for GatedResidualExpand<Embedding<Buf>>
where
    B: Backend,
    Buf: GpuBuffer<B>,
{
    type Output = GatedResidualStream<B>;

    fn encode_expr(
        self,
        _: nn::Fresh,
        command_buffer: &mut B::Encoder,
        kernel: &GatedResidualExpandExec<B>,
    ) -> Result<Self::Output, B::Error> {
        let mut output = command_buffer
            .allocate_scratch((self.embeddings.len * self.embeddings.model_dim * self.stream_count) as usize)?;

        kernel.0.encode(
            &self.embeddings.data,
            &mut output,
            // self.embeddings.model_dim,
            // self.stream_count,
            self.embeddings.len,
            command_buffer,
        );

        Ok(GatedResidualStream {
            data: output,
            dim: GatedResidualDim {
                len: self.embeddings.len,
                stream_count: self.stream_count,
                model_dim: self.embeddings.model_dim,
            },
        })
    }
}

pub struct GatedResidualReadExec<B: Backend>(<B::Kernels as Kernels<B>>::GatedResidualReadKernel);

// The expression the fused read computes. `G` and `U` are the write gates and the update of the
// contribution that hasn't been added to the stream yet.

type Residual<'e, G, U> = Add<StreamContents<'e>, &'e OrZero<Outer<G, U>>>;

// XXX: Doc. The streams of each token, normalized, scaled and laid end to end.
type Normed<'e, B, G, U> = Matmul<&'e Diagonal<B>, Reshape<RmsNorm<Residual<'e, G, U>>>>;

type ReaderProjection<B> = InputOutputRotated<Affine<B>, Hadamard<B>>;

type MixGates<'e, B, G, U> =
    Sigmoid<Matmul<&'e ReaderProjection<B>, Silu<Scale<Matmul<&'e ReaderProjection<B>, Normed<'e, B, G, U>>>>>>;

// XXX: Doc. The sublayer's input, in the basis given by the rotation.
type Mixed<'e, B, G, U> =
    Matmul<&'e OrIdentity<Hadamard<B>>, MeanGroups<Reshape<Mul<Normed<'e, B, G, U>, MixGates<'e, B, G, U>>>>>;

type WriteGates<'e, B, G, U> = Scale<Sigmoid<Scale<Matmul<&'e FullPrecision<B>, Normed<'e, B, G, U>>>>>;

// XXX: Doc. Say that `Out` is the stream's buffer: the read leaves the residual there, with the
// contribution added, and returns the sublayer's input and the write gates in fresh buffers.
impl<'e, B, G, U, Out> nn::Encode<B, GatedResidualReadExec<B>, Out> for (Mixed<'e, B, G, U>, WriteGates<'e, B, G, U>)
where
    B: Backend,
    Out: BufferMut<B>,
{
    // XXX: The two buffers are the sublayer's input and the write gates. They need types.
    type Output = (B::ScratchBuffer, B::ScratchBuffer);

    fn encode_expr(
        self,
        stream: Out,
        command_buffer: &mut B::Encoder,
        kernel: &GatedResidualReadExec<B>,
    ) -> Result<Self::Output, B::Error> {
        let (mixed, write_gates) = self;

        // All three branches hold a clone of the same `Normed`. This reads the one in the mix.
        let normed = mixed.vectors.vectors.vectors.left;
        let residual = &normed.vectors.vectors.vectors;

        // XXX: Nothing is encoded yet. This has to allocate the two outputs and call
        // `kernel.0.encode` with `stream`, `residual.right` and the weights of both branches.
        let (input, write_gates) = todo!("encode the gated read");

        Ok((input, write_gates))
    }
}
