use super::{ResidualEncodeError, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBufferEncoding, Encoder, Kernels, kernel::TensorAddScaleKernel,
    },
    data_type::DataType,
    encodable_block::normalization::Normalization,
    utils::maybe_owned::MaybeOwned,
};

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

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        output_rows: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut Encoder<B>,
        sublayer_body: impl FnOnce(SublayerInput<B>, &mut Encoder<B>) -> Result<Option<B::ScratchBuffer>, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let input = encode_pre_norm(pre_norm, MaybeOwned::Borrowed(&stream), row_count, command_buffer)?;
        let Some(update) = sublayer_body(SublayerInput::Single(input), command_buffer)? else {
            return Ok(stream);
        };

        let suffix = stream.subrange(stream.size() / row_count as usize * (row_count - output_rows) as usize..);
        let mut output = command_buffer.allocate_scratch(suffix.size()).map_err(ResidualEncodeError::Backend)?;

        // TODO(perf): we can defer this add to compute fused with the next layer's pre-norm.
        let elements = output_rows * self.model_dim;
        self.residual_add.encode(Some(suffix), Some(&update), &mut output, elements, elements, 1.0, command_buffer);
        Ok(output)
    }
}
