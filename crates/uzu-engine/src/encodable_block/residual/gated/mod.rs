mod read;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, Encoder, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualWriteKernel, PoolingMeanKernel,
            gated_residual::GatedResidualPendingWrite,
        },
    },
    config::residual::gated::GatedResidualConfig,
    data_type::DataType,
    encodable_block::{
        linear::InputRhtParameters,
        residual::{
            PendingGatedWrite, ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput,
            gated::read::GatedResidualRead,
        },
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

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

    pub fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        batch_dim: u32,
        sublayer_body: impl FnOnce(SublayerInput<B>, &mut Encoder<B>) -> Result<B::ScratchBuffer, E>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<ResidualStream<B>, E> {
        let ResidualStream::Gated {
            mut stream,
            pending,
        } = stream
        else {
            unreachable!();
        };
        let pending_ref = pending.as_ref().map(|p| GatedResidualPendingWrite {
            write_gates: &p.write_gates,
            update: &p.update,
        });
        let (mixed, write_gates) = self.read.encode(&mut stream, pending_ref, batch_dim, command_buffer)?;
        drop(pending);
        let update = sublayer_body(SublayerInput::Single(mixed), command_buffer)?;
        Ok(ResidualStream::Gated {
            stream,
            pending: Some(PendingGatedWrite {
                write_gates: write_gates.unwrap(),
                update,
            }),
        })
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

    pub fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<ResidualStream<B>, B::Error> {
        let mut stream = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.stream_count, self.model_dim], DataType::BF16)?;
        self.expand.encode(&embeddings, &mut stream, batch_dim, command_buffer);
        Ok(ResidualStream::Gated {
            stream,
            pending: None,
        })
    }

    pub fn average_residuals(
        &self,
        stream: &mut ResidualStream<B>,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let ResidualStream::Gated {
            stream,
            pending,
        } = stream
        else {
            unreachable!();
        };
        if let Some(p) = pending.take() {
            self.write.encode(&mut *stream, &p.write_gates, &p.update, batch_dim, command_buffer);
        }
        let mut features = command_buffer.allocate_scratch_for_shape(&[batch_dim, self.model_dim], DataType::BF16)?;
        self.mean_pool.encode(&*stream, &mut features, self.stream_count, self.model_dim, batch_dim, command_buffer);
        Ok(features)
    }

    pub fn readout(
        &self,
        stream: ResidualStream<B>,
        batch_offset: u32,
        batch_dim: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let ResidualStream::Gated {
            mut stream,
            pending,
        } = stream
        else {
            unreachable!();
        };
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
        Ok(mixed)
    }
}
