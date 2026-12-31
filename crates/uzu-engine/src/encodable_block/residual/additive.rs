use crate::{
    backends::common::{Backend, Buffer, CommandBufferEncoding, Kernels, kernel::TensorAddScaleKernel},
    data_type::DataType,
    encodable_block::{
        normalization::Normalization,
        residual::{
            ResidualConnection, ResidualEncodeError, ResidualHead, ResidualStream, SublayerInput, encode_pre_norm,
        },
    },
    utils::maybe_owned::MaybeOwned,
};

pub struct AdditiveResidualStream<B: Backend>(pub B::ScratchBuffer);

impl<B: Backend> ResidualStream<B> for AdditiveResidualStream<B> {}

pub struct AdditiveResidualConnection<B: Backend> {
    model_dim: u32,
    residual_add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
}

impl<B: Backend> AdditiveResidualConnection<B> {
    pub(super) fn new(
        model_dim: u32,
        context: &B::Context,
        data_type: DataType,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            model_dim,
            residual_add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, false, true)?,
        })
    }
}

impl<B: Backend> ResidualConnection<B> for AdditiveResidualConnection<B> {
    type Stream = AdditiveResidualStream<B>;

    fn read(
        &self,
        stream: &mut AdditiveResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>> {
        let stream = &stream.0;
        let input = encode_pre_norm(pre_norm, MaybeOwned::Borrowed(stream), row_count, command_buffer)?;
        Ok(SublayerInput::Single(input))
    }

    fn write(
        &self,
        stream: Box<AdditiveResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<AdditiveResidualStream<B>>, ResidualEncodeError<B>> {
        let stream = stream.0;
        let output = if let Some(post_norm) = post_norm {
            post_norm
                .encode(&update, 0, row_count, None, Some(stream), command_buffer)
                .map_err(ResidualEncodeError::Backend)?
        } else {
            let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;
            // TODO(perf): we can defer this add to compute fused with the next layer's pre-norm.
            let elements = row_count * self.model_dim;
            self.residual_add.encode(
                Some(&stream),
                Some(&update),
                &mut output,
                elements,
                elements,
                1.0,
                command_buffer,
            );
            output
        };
        Ok(Box::new(AdditiveResidualStream(output)))
    }
}

pub struct AdditiveResidualHead;

impl<B: Backend> ResidualHead<B> for AdditiveResidualHead {
    type Stream = AdditiveResidualStream<B>;

    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        _row_count: u32,
        _command_buffer: &mut B::Encoder,
    ) -> Result<Box<AdditiveResidualStream<B>>, B::Error> {
        Ok(Box::new(AdditiveResidualStream(embeddings)))
    }

    fn capture_hidden_feature(
        &self,
        stream: &mut AdditiveResidualStream<B>,
        _row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let stream = &stream.0;
        let mut copy = command_buffer.allocate_scratch(stream.size())?;
        command_buffer.encode_copy(stream, &mut copy);
        Ok(copy)
    }

    fn readout(
        &self,
        stream: Box<AdditiveResidualStream<B>>,
        row_offset: u32,
        _row_count: u32,
        _command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>> {
        Ok((stream.0, row_offset))
    }
}
