mod read;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualWriteKernel, PoolingMeanKernel,
            gated_residual::GatedResidualPendingWrite,
        },
    },
    config::residual::gated::GatedResidualConfig,
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        normalization::Normalization,
        residual::{
            ResidualConnection, ResidualEncodeError, ResidualHead, ResidualNewError, ResidualStream, SublayerInput,
            encode_post_norm, gated::read::GatedResidualRead,
        },
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

struct PendingGatedWrite<B: Backend> {
    write_gates: B::ScratchBuffer,
    update: B::ScratchBuffer,
}

pub struct GatedResidualStream<B: Backend> {
    pub stream: B::ScratchBuffer,
    pending: Option<PendingGatedWrite<B>>,
    write_gates: Option<B::ScratchBuffer>,
}

impl<B: Backend> GatedResidualStream<B> {
    pub fn new(stream: B::ScratchBuffer) -> Self {
        Self {
            stream,
            pending: None,
            write_gates: None,
        }
    }

    pub fn flush(
        &mut self,
        write: &<B::Kernels as Kernels<B>>::GatedResidualWriteKernel,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) {
        debug_assert!(self.write_gates.is_none());
        if let Some(p) = self.pending.take() {
            write.encode(&mut self.stream, &p.write_gates, &p.update, batch_dim, command_buffer);
        }
    }
}

impl<B: Backend> ResidualStream<B> for GatedResidualStream<B> {}

pub struct GatedResidualConnection<B: Backend> {
    read: GatedResidualRead<B>,
}

impl<B: Backend> GatedResidualConnection<B> {
    pub async fn new(
        model_dim: u32,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let read = GatedResidualRead::new(
            model_dim,
            config,
            input_rht,
            &parameter_tree.subtree("reader"),
            Some(&parameter_tree.subtree("injection")),
            context,
        )
        .await?;
        Ok(Self {
            read,
        })
    }
}

impl<B: Backend> ResidualConnection<B> for GatedResidualConnection<B> {
    fn read(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>> {
        assert!(pre_norm.is_none());
        let stream = stream.downcast_mut::<GatedResidualStream<B>>();
        debug_assert!(stream.write_gates.is_none());
        let pending = stream.pending.take();
        let pending_ref = pending.as_ref().map(|p| GatedResidualPendingWrite {
            write_gates: &p.write_gates,
            update: &p.update,
        });
        let (mixed, write_gates) = self.read.encode(&mut stream.stream, pending_ref, row_count, command_buffer)?;
        stream.write_gates = write_gates;
        Ok(SublayerInput::Single(mixed))
    }

    fn write(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, ResidualEncodeError<B>> {
        let mut stream = stream.downcast::<GatedResidualStream<B>>();
        let update = encode_post_norm(post_norm, update, row_count, command_buffer)?;
        stream.pending = Some(PendingGatedWrite {
            write_gates: stream.write_gates.take().unwrap(),
            update,
        });
        Ok(stream)
    }
}

pub struct GatedResidualHead<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    read: GatedResidualRead<B>,
    write: <B::Kernels as Kernels<B>>::GatedResidualWriteKernel,
    expand: <B::Kernels as Kernels<B>>::GatedResidualExpandKernel,
    mean_pool: <B::Kernels as Kernels<B>>::PoolingMeanKernel,
}

impl<B: Backend> GatedResidualHead<B> {
    pub async fn new(
        model_dim: u32,
        config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            read: GatedResidualRead::new(model_dim, config, None, &parameter_tree.subtree("reader"), None, context)
                .await?,
            write: <B::Kernels as Kernels<B>>::GatedResidualWriteKernel::new(context, model_dim, config.stream_count)
                .map_err(ResidualNewError::Backend)?,
            expand: <B::Kernels as Kernels<B>>::GatedResidualExpandKernel::new(context, model_dim, config.stream_count)
                .map_err(ResidualNewError::Backend)?,
            mean_pool: <B::Kernels as Kernels<B>>::PoolingMeanKernel::new(context, DataType::BF16)
                .map_err(ResidualNewError::Backend)?,
        })
    }
}

impl<B: Backend> ResidualHead<B> for GatedResidualHead<B> {
    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, B::Error> {
        let mut stream = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.stream_count, self.model_dim], DataType::BF16)?;
        self.expand.encode(&embeddings, &mut stream, batch_dim, command_buffer);
        Ok(Box::new(GatedResidualStream::new(stream)))
    }

    fn capture_hidden_feature(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let stream = stream.downcast_mut::<GatedResidualStream<B>>();
        stream.flush(&self.write, batch_dim, command_buffer);
        let mut features = command_buffer.allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)?;
        self.mean_pool.encode(
            &stream.stream,
            &mut features,
            self.stream_count,
            self.model_dim,
            batch_dim,
            command_buffer,
        );
        Ok(features)
    }

    fn readout(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        batch_offset: u32,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>> {
        let GatedResidualStream {
            mut stream,
            pending,
            write_gates,
        } = *stream.downcast::<GatedResidualStream<B>>();
        debug_assert!(write_gates.is_none());
        let row_bytes = size_for_shape(&[self.stream_count, self.model_dim], DataType::BF16);
        let start = batch_offset as usize * row_bytes;
        let end = start + batch_dim as usize * row_bytes;
        let pending_ref = pending.as_ref().map(|p| {
            let gate_row_bytes = size_for_shape(&[self.stream_count], DataType::F32);
            let upd_row_bytes = size_for_shape(&[self.model_dim], DataType::BF16);
            GatedResidualPendingWrite {
                write_gates: (&p.write_gates).subrange(
                    batch_offset as usize * gate_row_bytes..(batch_offset + batch_dim) as usize * gate_row_bytes,
                ),
                update: (&p.update).subrange(
                    batch_offset as usize * upd_row_bytes..(batch_offset + batch_dim) as usize * upd_row_bytes,
                ),
            }
        });
        let (mixed, _) =
            self.read.encode((&mut stream).subrange_mut(start..end), pending_ref, batch_dim, command_buffer)?;
        Ok((mixed, 0))
    }
}
