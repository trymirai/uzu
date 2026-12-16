use std::sync::OnceLock;

use crate::backends::{
    common::{
        BufferMut, BufferRef,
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
            TailBitingTrellisDecodeMetalKernel, TailBitingTrellisGemvMetalKernel, TailBitingTrellisMmaBatchMetalKernel,
            TailBitingTrellisMmaMetalKernel, TailBitingTrellisRotateInputMetalKernel,
            TailBitingTrellisRotateOutputMetalKernel,
        },
    },
};

const MIN_BLOCK: u32 = 128;

// With an MXU, GEMVs of this many rows and up run on it; above 16 rows the batch kernel also rotates the output.
const MMA_MIN_ROWS: u32 = 3;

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
    supports_mxu: bool,
    rotate_input: [OnceLock<TailBitingTrellisRotateInputMetalKernel>; 6],
    rotate_output: TailBitingTrellisRotateOutputMetalKernel,
    decode: [OnceLock<TailBitingTrellisDecodeMetalKernel>; TailBitingTrellisCode::ALL.len()],
    gemv: [[OnceLock<TailBitingTrellisGemvMetalKernel>; GEMV_GEOMETRIES.len()]; TailBitingTrellisCode::ALL.len()],
    mma: [OnceLock<TailBitingTrellisMmaMetalKernel>; TailBitingTrellisCode::ALL.len()],
    mma_batch: [OnceLock<TailBitingTrellisMmaBatchMetalKernel>; TailBitingTrellisCode::ALL.len()],
}

impl TailBitingTrellisKernel<Metal> for MetalTailBitingTrellisKernel {
    fn new(context: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            supports_mxu: context.supports_mxu,
            rotate_input: Default::default(),
            rotate_output: TailBitingTrellisRotateOutputMetalKernel::new(context)?,
            decode: Default::default(),
            gemv: Default::default(),
            mma: Default::default(),
            mma_batch: Default::default(),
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
            TailBitingTrellisRotateInputMetalKernel::new(&command_buffer.context, block, true)
        })?;
        kernel.encode(input, signs, rotated, Some(sums), rows, columns, command_buffer);
        Ok(())
    }

    fn gemv_takes_any_rows(
        &self,
        columns: u32,
    ) -> bool {
        self.supports_mxu && columns.is_multiple_of(256)
    }

    fn encode_gemv(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Metal>>,
        rotated: impl BufferRef<Metal>,
        sums: impl BufferRef<Metal>,
        output_signs: impl BufferRef<Metal>,
        mut output: impl BufferMut<Metal>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        assert!(matrix.rows.is_multiple_of(128));
        let code = matrix.code as u32;
        let mxu = self.gemv_takes_any_rows(matrix.columns);
        if mxu && rows > 16 {
            let kernel = get_or_try_init(&self.mma_batch[code as usize], || {
                TailBitingTrellisMmaBatchMetalKernel::new(&command_buffer.context, code)
            })?;
            kernel.encode(
                matrix.codes,
                matrix.row_scales,
                rotated,
                sums,
                output_signs,
                output,
                matrix.columns,
                matrix.rows,
                row_stride,
                rows,
                matrix.code_scale,
                command_buffer,
            );
            return Ok(());
        }
        if mxu && rows >= MMA_MIN_ROWS {
            let kernel = get_or_try_init(&self.mma[code as usize], || {
                TailBitingTrellisMmaMetalKernel::new(&command_buffer.context, code)
            })?;
            kernel.encode(
                matrix.codes,
                matrix.row_scales,
                rotated,
                sums,
                output.reborrow(),
                matrix.columns,
                matrix.rows,
                row_stride,
                rows,
                matrix.code_scale,
                command_buffer,
            );
        } else {
            let geometry = gemv_geometry(rows, matrix.columns);
            let (input_rows, output_rows, lanes, simdgroups) = GEMV_GEOMETRIES[geometry];
            assert!(matrix.rows.is_multiple_of(output_rows) && matrix.columns.is_multiple_of(16 * lanes));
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
                output.reborrow(),
                matrix.columns,
                matrix.rows,
                row_stride,
                rows,
                matrix.code_scale,
                command_buffer,
            );
        }
        self.rotate_output.encode(output, output_signs, rows, matrix.rows, row_stride, command_buffer);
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
        self.rotate_output.encode(values, signs, rows, columns, row_stride, command_buffer);
        Ok(())
    }
}
