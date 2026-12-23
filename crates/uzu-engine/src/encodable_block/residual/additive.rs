use super::{ResidualEncodeError, SublayerInput, encode_pre_norm};
use crate::{
    backends::common::{Backend, Buffer, CommandBufferEncoding, Kernels, kernel::TensorAddScaleKernel},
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
        pre_norm: Option<&Normalization<B>>,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
        sublayer_body: impl FnOnce(SublayerInput<B>, &mut B::Encoder) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let input = encode_pre_norm(pre_norm, MaybeOwned::Borrowed(&stream), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        if let Some(post_norm) = post_norm {
            return post_norm
                .encode(&update, 0, row_count, None, Some(stream), command_buffer)
                .map_err(|err| E::from(ResidualEncodeError::Backend(err)));
        }

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;

        // TODO(perf): we can defer this add to compute fused with the next layer's pre-norm.
        let elements = row_count * self.model_dim;
        self.residual_add.encode(Some(&stream), Some(&update), &mut output, elements, elements, 1.0, command_buffer);
        Ok(output)
    }
}
