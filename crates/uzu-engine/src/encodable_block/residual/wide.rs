use std::sync::Arc;

use super::{ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Kernels,
        kernel::{WideResidualExpandKernel, WideResidualStepKernel},
    },
    config::residual::wide::WideResidualConfig,
    data_type::DataType,
    encodable_block::normalization::Normalization,
    safetensors::ParameterTree,
};

/// A sublayer's output that the next read of the streams still has to add.
pub struct PendingWideWrite<B: Backend> {
    update: B::ScratchBuffer,
    gains: Arc<WideWriteGains<B>>,
}

struct WideWriteGains<B: Backend> {
    keep: B::GlobalGpuBuffer,
    gain: B::GlobalGpuBuffer,
}

/// Mixes the streams into one input with learned per-stream weights.
pub struct WideResidualRead<B: Backend> {
    model_dim: u32,
    weights: B::GlobalGpuBuffer,
    read: <B::Kernels as Kernels<B>>::WideResidualStepKernel,
    write_read: <B::Kernels as Kernels<B>>::WideResidualStepKernel,
}

impl<B: Backend> WideResidualRead<B> {
    pub async fn new(
        model_dim: u32,
        stream_count: u32,
        normalizes: bool,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let kernel = |has_update| {
            <B::Kernels as Kernels<B>>::WideResidualStepKernel::new(
                context,
                model_dim,
                stream_count,
                has_update,
                normalizes,
            )
            .map_err(ResidualNewError::Backend)
        };
        Ok(Self {
            model_dim,
            weights: parameter_tree.read_buffer("read", &[stream_count], DataType::F32).await?,
            read: kernel(false)?,
            write_read: kernel(true)?,
        })
    }

    fn encode(
        &self,
        stream: &mut B::ScratchBuffer,
        pending: Option<PendingWideWrite<B>>,
        norm: Option<&Normalization<B>>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut mixed = command_buffer.allocate_scratch_for_shape(&[row_count, self.model_dim], DataType::BF16)?;
        let kernel = if pending.is_some() {
            &self.write_read
        } else {
            &self.read
        };
        let (scales, epsilon) = norm.map(Normalization::rms_parameters).unzip();
        kernel.encode(
            stream,
            pending.as_ref().map(|write| &write.update),
            pending.as_ref().map(|write| &write.gains.keep),
            pending.as_ref().map(|write| &write.gains.gain),
            &self.weights,
            scales,
            &mut mixed,
            epsilon.unwrap_or(0.0),
            row_count,
            command_buffer,
        );
        Ok(mixed)
    }

    /// Reads the streams as they were before the pending write.
    pub fn encode_before_pending(
        &self,
        stream: &mut ResidualStream<B>,
        norm: &Normalization<B>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let ResidualStream::Wide {
            stream,
            ..
        } = stream
        else {
            unreachable!("shortcut reads require a wide residual")
        };
        self.encode(stream, None, Some(norm), row_count, command_buffer)
    }
}

pub struct WideResidualConnection<B: Backend> {
    read: WideResidualRead<B>,
    gains: Arc<WideWriteGains<B>>,
}

impl<B: Backend> WideResidualConnection<B> {
    pub(super) async fn new(
        model_dim: u32,
        config: &WideResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(Self {
            read: WideResidualRead::new(model_dim, config.stream_count, true, parameter_tree, context).await?,
            gains: Arc::new(WideWriteGains {
                keep: parameter_tree.read_buffer("keep", &[config.stream_count], DataType::F32).await?,
                gain: parameter_tree.read_buffer("gain", &[config.stream_count], DataType::F32).await?,
            }),
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        row_count: u32,
        pre_norm: &Normalization<B>,
        command_buffer: &mut B::Encoder,
        body: impl FnOnce(SublayerInput<B>, &mut B::Encoder) -> Result<B::ScratchBuffer, E>,
    ) -> Result<ResidualStream<B>, E> {
        let ResidualStream::Wide {
            mut stream,
            pending,
        } = stream
        else {
            unreachable!("wide residual connections require a wide stream")
        };
        let input = self
            .read
            .encode(&mut stream, pending, Some(pre_norm), row_count, command_buffer)
            .map_err(ResidualEncodeError::Backend)?;
        let update = body(SublayerInput::Single(input), command_buffer)?;
        Ok(ResidualStream::Wide {
            stream,
            pending: Some(PendingWideWrite {
                update,
                gains: self.gains.clone(),
            }),
        })
    }
}

pub struct WideResidualHead<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    expand: <B::Kernels as Kernels<B>>::WideResidualExpandKernel,
    read: WideResidualRead<B>,
}

impl<B: Backend> WideResidualHead<B> {
    pub(super) async fn new(
        model_dim: u32,
        config: &WideResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            expand: <B::Kernels as Kernels<B>>::WideResidualExpandKernel::new(context)
                .map_err(ResidualNewError::Backend)?,
            read: WideResidualRead::new(model_dim, config.stream_count, false, parameter_tree, context).await?,
        })
    }

    pub(super) fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<ResidualStream<B>, B::Error> {
        let mut stream = command_buffer
            .allocate_scratch_for_shape(&[row_count, self.stream_count, self.model_dim], DataType::F32)?;
        self.expand.encode(&embeddings, &mut stream, self.model_dim, self.stream_count, row_count, command_buffer);
        Ok(ResidualStream::Wide {
            stream,
            pending: None,
        })
    }

    pub(super) fn readout(
        &self,
        stream: ResidualStream<B>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let ResidualStream::Wide {
            mut stream,
            pending,
        } = stream
        else {
            unreachable!("wide residual heads require a wide stream")
        };
        self.read.encode(&mut stream, pending, None, row_count, command_buffer)
    }
}
