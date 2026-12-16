use crate::{
    backends::{
        Backend,
        common::{Buffer, CommandBufferEncoding, Encoder, GpuBuffer, Kernels, kernel::GatedResidualExpandKernel},
    },
    nn::{self, embedding::Embedding},
};

pub struct Head<B: Backend> {
    exec: GatedResidualExpandExec<B>,
    stream_count: u32,
}

pub struct Stream<B: Backend> {
    /// Shape: `[len, stream_count, model_dim]`
    data: B::ScratchBuffer,
    pub(in crate::nn) len: u32,
    pub(in crate::nn) stream_count: u32,
    pub(in crate::nn) model_dim: u32,
}

pub struct GatedResidualExpandExec<B: Backend>(<B::Kernels as Kernels<B>>::GatedResidualExpandKernel);

pub struct GatedResidualExpandExpr<'a, B: Backend, Embeddings> {
    exec: &'a GatedResidualExpandExec<B>,
    stream_count: u32,
    embeddings: Embeddings,
}

impl<B: Backend> Head<B> {
    pub fn expand<Buf: Buffer<B>>(
        &self,
        embeddings: Embedding<Buf>,
    ) -> GatedResidualExpandExpr<'_, B, Embedding<Buf>> {
        GatedResidualExpandExpr {
            exec: &self.exec,
            stream_count: self.stream_count,
            embeddings,
        }
    }
}

impl<B, Buf> nn::Encode<B> for GatedResidualExpandExpr<'_, B, Embedding<Buf>>
where
    B: Backend,
    Buf: GpuBuffer<B>,
{
    type Output = Stream<B>;

    fn encode_expr(
        self,
        _: nn::Fresh,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let mut output = command_buffer.allocate_scratch(self.embeddings.data.size() * self.stream_count as usize)?;

        self.exec.0.encode(
            &self.embeddings.data,
            &mut output,
            self.embeddings.model_dim,
            self.stream_count,
            self.embeddings.len,
            command_buffer,
        );

        Ok(Stream {
            data: output,
            len: self.embeddings.len,
            stream_count: self.stream_count,
            model_dim: self.embeddings.model_dim,
        })
    }
}
