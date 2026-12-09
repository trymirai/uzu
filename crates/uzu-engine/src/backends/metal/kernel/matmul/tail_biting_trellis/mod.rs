use std::sync::OnceLock;

use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef,
        kernel::matmul::tail_biting_trellis::{TailBitingTrellisKernel, TailBitingTrellisMatrix, input_block},
    },
    metal::{
        Metal,
        command_buffer::MetalCommandBufferEncoding,
        context::MetalContext,
        error::MetalError,
        kernel::{
            TailBitingTrellisDecodeMetalKernel, TailBitingTrellisRotateInputMetalKernel,
            TailBitingTrellisRotateOutputMetalKernel,
        },
    },
};

type GlobalGpuBuffer = <Metal as Backend>::GlobalGpuBuffer;

const MIN_BLOCK: u32 = 128;

pub struct MetalTailBitingTrellisKernel {
    rotate_input: [OnceLock<TailBitingTrellisRotateInputMetalKernel>; 6],
    rotate_output: TailBitingTrellisRotateOutputMetalKernel,
    decode: [OnceLock<TailBitingTrellisDecodeMetalKernel>; 7],
}

impl TailBitingTrellisKernel for MetalTailBitingTrellisKernel {
    type Backend = Metal;

    fn new(context: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            rotate_input: Default::default(),
            rotate_output: TailBitingTrellisRotateOutputMetalKernel::new(context, false)?,
            decode: Default::default(),
        })
    }

    fn encode_rotate_input(
        &self,
        input: impl BufferRef<Backend = Metal>,
        signs: impl BufferRef<Backend = Metal>,
        rotated: impl BufferMut<Backend = Metal>,
        sums: impl BufferMut<Backend = Metal>,
        rows: u32,
        columns: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let block = input_block(columns);
        assert!(block >= MIN_BLOCK);
        let context = command_buffer.context.clone();
        let index = (block / MIN_BLOCK).trailing_zeros() as usize;
        let kernel = self.rotate_input[index].get_or_init(|| {
            TailBitingTrellisRotateInputMetalKernel::new(&context, block, false, true)
                .expect("Failed to create tail-biting trellis input rotation")
        });
        kernel.encode(input, signs, None::<&GlobalGpuBuffer>, rotated, Some(sums), rows, columns, command_buffer);
        Ok(())
    }

    fn encode_gemv(
        &self,
        _matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Metal>>,
        _rotated: impl BufferRef<Backend = Metal>,
        _sums: impl BufferRef<Backend = Metal>,
        _output: impl BufferMut<Backend = Metal>,
        _rows: u32,
        _row_stride: u32,
        _command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        unimplemented!("the Metal tail-biting trellis GEMV lands in the next change")
    }

    fn encode_decode(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Metal>>,
        weights: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let context = command_buffer.context.clone();
        let code = matrix.code as u32;
        let kernel = self.decode[code as usize].get_or_init(|| {
            TailBitingTrellisDecodeMetalKernel::new(&context, code)
                .expect("Failed to create tail-biting trellis decode")
        });
        let tiles = (matrix.rows / 16) * (matrix.columns / 16);
        kernel.encode(
            matrix.codes,
            matrix.row_scales,
            weights,
            matrix.columns,
            tiles,
            matrix.code_scale,
            command_buffer,
        );
        Ok(())
    }

    fn encode_rotate_output(
        &self,
        values: impl BufferMut<Backend = Metal>,
        signs: impl BufferRef<Backend = Metal>,
        rows: u32,
        columns: u32,
        row_stride: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        assert!(columns.is_multiple_of(128));
        self.rotate_output.encode(values, signs, None::<&GlobalGpuBuffer>, rows, columns, row_stride, command_buffer);
        Ok(())
    }
}
