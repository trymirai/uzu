use std::sync::OnceLock;

use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef,
        kernel::matmul::tail_biting_trellis::{
            GEMV_MAX_ROWS, TailBitingTrellisKernel, TailBitingTrellisMatrix, input_block,
        },
    },
    metal::{
        Metal,
        command_buffer::MetalCommandBufferEncoding,
        context::MetalContext,
        error::MetalError,
        kernel::{
            TailBitingTrellisDecodeMetalKernel, TailBitingTrellisGemvMetalKernel,
            TailBitingTrellisRotateInputMetalKernel, TailBitingTrellisRotateOutputMetalKernel,
        },
    },
};

type GlobalGpuBuffer = <Metal as Backend>::GlobalGpuBuffer;

const MIN_BLOCK: u32 = 128;

/// `(input rows, output rows, reduction lanes, simdgroups)` of a GEMV threadgroup. Must agree with
/// `tail_biting_trellis_gemv.metal`'s CONSTRAINT.
const GEMV_GEOMETRIES: [(u32, u32, u32, u32); 6] =
    [(1, 8, 32, 8), (2, 8, 32, 8), (4, 16, 32, 8), (1, 16, 8, 2), (2, 16, 8, 2), (8, 16, 8, 2)];

/// Measured on a whole Qwen4 decode step: M rounds up to 1, 2, 4 or 8; M <= 4 runs on 32 reduction lanes when 512
/// divides K; everything else on the eight-lane family.
fn gemv_geometry(
    rows: u32,
    columns: u32,
) -> usize {
    assert!((1..=GEMV_MAX_ROWS).contains(&rows));
    let batch = rows.next_power_of_two();
    match (batch, columns.is_multiple_of(512)) {
        (1, true) => 0,
        (2, true) => 1,
        (4, true) => 2,
        (1, false) => 3,
        (2 | 4, false) => 4,
        (8, _) => 5,
        _ => unreachable!(),
    }
}

pub struct MetalTailBitingTrellisKernel {
    rotate_input: [OnceLock<TailBitingTrellisRotateInputMetalKernel>; 6],
    rotate_output: TailBitingTrellisRotateOutputMetalKernel,
    decode: [OnceLock<TailBitingTrellisDecodeMetalKernel>; 7],
    gemv: [[OnceLock<TailBitingTrellisGemvMetalKernel>; GEMV_GEOMETRIES.len()]; 7],
}

impl TailBitingTrellisKernel for MetalTailBitingTrellisKernel {
    type Backend = Metal;

    fn new(context: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            rotate_input: Default::default(),
            rotate_output: TailBitingTrellisRotateOutputMetalKernel::new(context, false)?,
            decode: Default::default(),
            gemv: Default::default(),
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
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Metal>>,
        rotated: impl BufferRef<Backend = Metal>,
        sums: impl BufferRef<Backend = Metal>,
        output: impl BufferMut<Backend = Metal>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let geometry = gemv_geometry(rows, matrix.columns);
        let (input_rows, output_rows, lanes, simdgroups) = GEMV_GEOMETRIES[geometry];
        assert!(matrix.rows.is_multiple_of(output_rows) && matrix.columns.is_multiple_of(16 * lanes));
        let context = command_buffer.context.clone();
        let code = matrix.code as u32;
        let kernel = self.gemv[code as usize][geometry].get_or_init(|| {
            TailBitingTrellisGemvMetalKernel::new(&context, code, input_rows, output_rows, lanes, simdgroups)
                .expect("Failed to create tail-biting trellis GEMV")
        });
        kernel.encode(
            matrix.codes,
            matrix.row_scales,
            rotated,
            sums,
            output,
            matrix.columns,
            matrix.rows,
            row_stride,
            rows,
            matrix.code_scale,
            command_buffer,
        );
        Ok(())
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
