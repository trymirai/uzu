use crate::{
    backends::common::{Backend, CommandBuffer, CommandBufferEncoding, Kernels, kernel::VisionHeadPaddingKernel},
    data_type::DataType,
    encodable_block::linear::{Linear, LinearEncodeError, LinearInput},
};

/// Quantized matmuls are fastest on whole blocks of this many rows
const LINEAR_ROW_BLOCK: u32 = 64;

pub fn linear_rows_count(rows: u32) -> u32 {
    rows.next_multiple_of(LINEAR_ROW_BLOCK)
}

pub enum PaddedSide {
    Input,
    Output,
}

/// Projection whose heads are narrower in the checkpoint than the attention kernels need
pub struct HeadPaddedLinear<B: Backend> {
    projection: Box<dyn Linear<B>>,
    head_padding: <B::Kernels as Kernels<B>>::VisionHeadPaddingKernel,
    head_count: u32,
    head_dim: u32,
    padded_head_dim: u32,
    padded_side: PaddedSide,
    data_type: DataType,
}

impl<B: Backend> HeadPaddedLinear<B> {
    pub fn new(
        projection: Box<dyn Linear<B>>,
        head_count: u32,
        head_dim: u32,
        padded_head_dim: u32,
        padded_side: PaddedSide,
        data_type: DataType,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let head_padding = <B::Kernels as Kernels<B>>::VisionHeadPaddingKernel::new(context, data_type)?;
        Ok(Self {
            projection,
            head_padding,
            head_count,
            head_dim,
            padded_head_dim,
            padded_side,
            data_type,
        })
    }
}

impl<B: Backend> Linear<B> for HeadPaddedLinear<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer<B>>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let linear_rows = linear_rows_count(batch_dim);
        match self.padded_side {
            PaddedSide::Input => {
                let LinearInput::<B>::FullPrecision {
                    values: padded,
                    offset: 0,
                } = input
                else {
                    return Err(LinearEncodeError::UnsupportedInput("head padding takes full-precision input"));
                };

                let width = self.head_count * self.head_dim;
                let mut heads = command_buffer
                    .allocate_scratch_for_shape(&[linear_rows, width], self.data_type)
                    .map_err(LinearEncodeError::Backend)?;
                command_buffer.encode_fill(&mut heads, 0);
                self.head_padding.encode(
                    &padded,
                    &mut heads,
                    self.padded_head_dim,
                    self.head_dim,
                    batch_dim * width,
                    command_buffer,
                );
                self.projection.encode(heads, linear_rows, command_buffer)
            },
            PaddedSide::Output => {
                let heads = self.projection.encode_input(input, linear_rows, command_buffer)?;
                let padded_width = self.head_count * self.padded_head_dim;
                let mut padded = command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, padded_width], self.data_type)
                    .map_err(LinearEncodeError::Backend)?;
                self.head_padding.encode(
                    &heads,
                    &mut padded,
                    self.head_dim,
                    self.padded_head_dim,
                    batch_dim * padded_width,
                    command_buffer,
                );
                Ok(padded)
            },
        }
    }
}
