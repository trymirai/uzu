use std::sync::OnceLock;

use crate::backends::{
    common::{
        Backend, BufferMut, BufferRef,
        kernel::{
            kernel_cache::get_or_try_init,
            matmul::tail_biting_trellis::{
                GEMV_MAX_ROWS, TailBitingTrellisCode, TailBitingTrellisKernel, TailBitingTrellisMatrix, input_block,
            },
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

const MIN_BLOCK: u32 = 128;

// `(input_rows, output_rows, reduction_lanes, simdgroups)`; must match `tail_biting_trellis_gemv.metal`.
const GEMV_GEOMETRIES: [(u32, u32, u32, u32); 6] =
    [(1, 8, 32, 8), (2, 8, 32, 8), (4, 16, 32, 8), (1, 16, 8, 2), (2, 16, 8, 2), (8, 16, 8, 2)];

fn gemv_geometry(
    rows: u32,
    columns: u32,
) -> usize {
    assert!((1..=GEMV_MAX_ROWS).contains(&rows));
    match (rows.next_power_of_two(), columns.is_multiple_of(512)) {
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
    decode: [OnceLock<TailBitingTrellisDecodeMetalKernel>; TailBitingTrellisCode::ALL.len()],
    gemv: [[OnceLock<TailBitingTrellisGemvMetalKernel>; GEMV_GEOMETRIES.len()]; TailBitingTrellisCode::ALL.len()],
}

impl TailBitingTrellisKernel<Metal> for MetalTailBitingTrellisKernel {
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
        input: impl BufferRef<Metal>,
        signs: impl BufferRef<Metal>,
        rotated: impl BufferMut<Metal>,
        sums: impl BufferMut<Metal>,
        rows: u32,
        columns: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let block = input_block(columns);
        assert!(block >= MIN_BLOCK);
        let index = (block / MIN_BLOCK).trailing_zeros() as usize;
        let kernel = get_or_try_init(&self.rotate_input[index], || {
            TailBitingTrellisRotateInputMetalKernel::new(&command_buffer.context, block, false, true)
        })?;
        kernel.encode(
            input,
            signs,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            rotated,
            Some(sums),
            rows,
            columns,
            command_buffer,
        );
        Ok(())
    }

    fn encode_gemv(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Metal>>,
        rotated: impl BufferRef<Metal>,
        sums: impl BufferRef<Metal>,
        output: impl BufferMut<Metal>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let geometry = gemv_geometry(rows, matrix.columns);
        let (input_rows, output_rows, lanes, simdgroups) = GEMV_GEOMETRIES[geometry];
        assert!(matrix.rows.is_multiple_of(output_rows) && matrix.columns.is_multiple_of(16 * lanes));
        let code = matrix.code as u32;
        let kernel = get_or_try_init(&self.gemv[code as usize][geometry], || {
            TailBitingTrellisGemvMetalKernel::new(
                &command_buffer.context,
                code,
                input_rows,
                output_rows,
                lanes,
                simdgroups,
            )
        })?;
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
        matrix: TailBitingTrellisMatrix<impl BufferRef<Metal>>,
        weights: impl BufferMut<Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let code = matrix.code as u32;
        let kernel = get_or_try_init(&self.decode[code as usize], || {
            TailBitingTrellisDecodeMetalKernel::new(&command_buffer.context, code)
        })?;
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
        values: impl BufferMut<Metal>,
        signs: impl BufferRef<Metal>,
        rows: u32,
        columns: u32,
        row_stride: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        assert!(columns.is_multiple_of(128));
        self.rotate_output.encode(
            values,
            signs,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            rows,
            columns,
            row_stride,
            command_buffer,
        );
        Ok(())
    }
}
