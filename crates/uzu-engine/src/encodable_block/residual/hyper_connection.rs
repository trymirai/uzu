use super::{
    AdditiveResidualStream, ResidualConnection, ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput,
    encode_pre_norm,
};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Kernels,
        gpu_types::hyper_connection::{HYPER_CONNECTION_ROUTES, HYPER_CONNECTION_STREAMS},
        kernel::{GatedResidualExpandKernel, HyperConnectionReadKernel, HyperConnectionWriteKernel, PoolingMeanKernel},
    },
    config::residual::hyper_connection::{HyperConnectionConfig, HyperConnectionResidualConfig},
    data_type::DataType,
    encodable_block::normalization::Normalization,
    safetensors::ParameterTree,
    utils::maybe_owned::MaybeOwned,
};

pub struct HyperConnection<B: Backend> {
    model_dim: u32,
    sinkhorn_iterations: u32,
    router_weights: B::GlobalGpuBuffer,
    router_biases: B::GlobalGpuBuffer,
    open_streams: Option<<B::Kernels as Kernels<B>>::GatedResidualExpandKernel>,
    read: <B::Kernels as Kernels<B>>::HyperConnectionReadKernel,
    write: <B::Kernels as Kernels<B>>::HyperConnectionWriteKernel,
    close_streams: Option<<B::Kernels as Kernels<B>>::PoolingMeanKernel>,
}

impl<B: Backend> HyperConnection<B> {
    pub(super) async fn new(
        model_dim: u32,
        config: &HyperConnectionResidualConfig,
        connection_config: &HyperConnectionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        assert_eq!(config.stream_count, HYPER_CONNECTION_STREAMS);
        let router = parameter_tree.subtree("router");
        let open_streams = connection_config
            .opens_streams
            .then(|| {
                <B::Kernels as Kernels<B>>::GatedResidualExpandKernel::new(context, model_dim, HYPER_CONNECTION_STREAMS)
            })
            .transpose()
            .map_err(ResidualNewError::Backend)?;
        let close_streams = connection_config
            .closes_streams
            .then(|| <B::Kernels as Kernels<B>>::PoolingMeanKernel::new(context, DataType::BF16))
            .transpose()
            .map_err(ResidualNewError::Backend)?;
        Ok(Self {
            model_dim,
            sinkhorn_iterations: config.sinkhorn_iterations,
            router_weights: router
                .read_buffer("weights", &[HYPER_CONNECTION_ROUTES, HYPER_CONNECTION_STREAMS * model_dim], DataType::F32)
                .await?,
            router_biases: router.read_buffer("biases", &[HYPER_CONNECTION_ROUTES], DataType::F32).await?,
            open_streams,
            read: <B::Kernels as Kernels<B>>::HyperConnectionReadKernel::new(context, model_dim)
                .map_err(ResidualNewError::Backend)?,
            write: <B::Kernels as Kernels<B>>::HyperConnectionWriteKernel::new(context, model_dim)
                .map_err(ResidualNewError::Backend)?,
            close_streams,
        })
    }

    fn allocate_rows(
        &self,
        row_count: u32,
        stream_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        command_buffer
            .allocate_scratch_for_shape(&[row_count, stream_count, self.model_dim], DataType::BF16)
            .map_err(ResidualEncodeError::Backend)
    }
}

impl<B: Backend> ResidualConnection<B> for HyperConnection<B> {
    fn read(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>> {
        let stream = stream.downcast_mut::<AdditiveResidualStream<B>>();
        if let Some(open_streams) = &self.open_streams {
            let mut streams = self.allocate_rows(row_count, HYPER_CONNECTION_STREAMS, command_buffer)?;
            open_streams.encode(&stream.hidden, &mut streams, row_count, command_buffer);
            stream.hidden = streams;
        }
        let mut input = self.allocate_rows(row_count, 1, command_buffer)?;
        let mut routing = command_buffer
            .allocate_scratch_for_shape(&[row_count, HYPER_CONNECTION_ROUTES], DataType::F32)
            .map_err(ResidualEncodeError::Backend)?;
        self.read.encode(
            &stream.hidden,
            &self.router_weights,
            &self.router_biases,
            &mut input,
            &mut routing,
            self.sinkhorn_iterations,
            row_count,
            command_buffer,
        );
        stream.routing = Some(routing);
        Ok(SublayerInput::Single(encode_pre_norm(pre_norm, MaybeOwned::Owned(input), row_count, command_buffer)?))
    }

    fn write(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, ResidualEncodeError<B>> {
        assert!(post_norm.is_none());
        let mut stream = stream.downcast::<AdditiveResidualStream<B>>();
        let routing = stream.routing.take().unwrap();
        self.write.encode(&mut stream.hidden, &routing, &update, row_count, command_buffer);
        if let Some(close_streams) = &self.close_streams {
            let mut hidden = self.allocate_rows(row_count, 1, command_buffer)?;
            close_streams.encode(
                &stream.hidden,
                &mut hidden,
                HYPER_CONNECTION_STREAMS,
                self.model_dim,
                row_count,
                command_buffer,
            );
            stream.hidden = hidden;
        }
        Ok(stream)
    }
}
