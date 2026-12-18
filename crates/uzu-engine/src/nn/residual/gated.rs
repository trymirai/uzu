use crate::{
    backends::{
        Backend,
        common::{Buffer, CommandBufferEncoding, GpuBuffer, Kernels, kernel::GatedResidualExpandKernel},
    },
    nn::{
        self,
        embedding::Embedding,
        vectors::{Shape, Vectors},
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
    pub(in crate::nn) len: u32,
    pub(in crate::nn) stream_count: u32,
    pub(in crate::nn) model_dim: u32,
}

impl<B: Backend> GatedResidualStream<B> {
    pub fn stream_count(&self) -> u32 {
        self.stream_count
    }
}

impl<B: Backend> Vectors for GatedResidualStream<B> {
    fn shape(&self) -> Shape {
        Shape {
            len: self.len * self.stream_count,
            width: self.model_dim,
        }
    }
}

pub struct GatedResidualExpandExec<B: Backend>(<B::Kernels as Kernels<B>>::GatedResidualExpandKernel);

#[must_use]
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
            len: self.embeddings.len,
            stream_count: self.stream_count,
            model_dim: self.embeddings.model_dim,
        })
    }
}
