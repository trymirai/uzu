use half::{bf16, f16};

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef,
            kernel::matmul::tail_biting_trellis::{
                OUTPUT_BLOCK, TailBitingTrellisKernel, TailBitingTrellisMatrix, decode_matrix, input_block,
            },
        },
        cpu::{
            Cpu, buffer::CpuBufferExt, command_buffer::CpuCommandBufferEncoding, context::CpuContext, error::CpuError,
            kernel::activation_transform::hadamard_transform,
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

/// Tail-biting trellis matrices on the CPU, decoded straight from the format: the oracle the Metal kernels are tested against.
pub struct CpuTailBitingTrellisKernel;

fn read<T>(buffer: impl BufferRef<Backend = Cpu>) -> SendPtr<T> {
    let (buffer, range) = buffer.parts();
    SendPtr(buffer.cpu_address().as_ptr().cast::<T>().cast_const().wrapping_byte_add(range.start))
}

fn write<T>(buffer: impl BufferMut<Backend = Cpu>) -> SendPtrMut<T> {
    let (buffer, range) = buffer.parts();
    SendPtrMut(buffer.cpu_address().as_ptr().cast::<T>().wrapping_byte_add(range.start))
}

fn sign(
    signs: &[u32],
    column: usize,
) -> f32 {
    if (signs[column / 32] >> (column % 32)) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// `H_block(s_in * x)` for the input Hadamard block of `x.len()`, rounded to bf16 as the input rotation stores it.
pub(crate) fn rotate_input(
    x: &[f32],
    signs: &[u32],
) -> Vec<f32> {
    let mut values: Vec<f32> = x.iter().enumerate().map(|(column, value)| value * sign(signs, column)).collect();
    values.chunks_exact_mut(input_block(x.len() as u32) as usize).for_each(hadamard_transform);
    values.iter_mut().for_each(|value| *value = bf16::from_f32(*value).to_f32());
    values
}

/// `y = s_out * H_128(y)` in place.
pub(crate) fn rotate_output(
    y: &mut [f32],
    signs: &[u32],
) {
    y.as_chunks_mut::<{ OUTPUT_BLOCK as usize }>().0.iter_mut().for_each(|block| hadamard_transform(block));
    y.iter_mut().enumerate().for_each(|(column, value)| *value *= sign(signs, column));
}

/// A command that decodes the whole matrix when it runs.
fn decoder(matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Cpu>>) -> Box<dyn FnOnce() -> Vec<f32> + Send> {
    let (codes, row_scales) = (read::<u32>(matrix.codes), read::<f16>(matrix.row_scales));
    let (code, code_scale, rows, columns) = (matrix.code, matrix.code_scale, matrix.rows, matrix.columns);
    Box::new(move || {
        let codes = unsafe { std::slice::from_raw_parts(codes.as_ptr(), code.matrix_words(rows, columns) as usize) };
        let row_scales = unsafe { std::slice::from_raw_parts(row_scales.as_ptr(), rows as usize) };
        decode_matrix(code, codes, row_scales, code_scale, rows, columns)
    })
}

impl TailBitingTrellisKernel for CpuTailBitingTrellisKernel {
    type Backend = Cpu;

    fn new(_context: &CpuContext) -> Result<Self, CpuError> {
        Ok(Self)
    }

    fn encode_rotate_input(
        &self,
        input: impl BufferRef<Backend = Cpu>,
        signs: impl BufferRef<Backend = Cpu>,
        rotated: impl BufferMut<Backend = Cpu>,
        _sums: impl BufferMut<Backend = Cpu>,
        rows: u32,
        columns: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let (rows, columns) = (rows as usize, columns as usize);
        let (input, signs, rotated) = (read::<bf16>(input), read::<u32>(signs), write::<bf16>(rotated));
        command_buffer.push_command(move || {
            let input = unsafe { std::slice::from_raw_parts(input.as_ptr(), rows * columns) };
            let signs = unsafe { std::slice::from_raw_parts(signs.as_ptr(), columns / 32) };
            let rotated = unsafe { std::slice::from_raw_parts_mut(rotated.as_ptr(), rows * columns) };
            for (source, target) in input.chunks_exact(columns).zip(rotated.chunks_exact_mut(columns)) {
                let x: Vec<f32> = source.iter().map(|value| value.to_f32()).collect();
                for (target, value) in target.iter_mut().zip(rotate_input(&x, signs)) {
                    *target = bf16::from_f32(value);
                }
            }
        });
        Ok(())
    }

    fn encode_gemv(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Cpu>>,
        rotated: impl BufferRef<Backend = Cpu>,
        _sums: impl BufferRef<Backend = Cpu>,
        output: impl BufferMut<Backend = Cpu>,
        rows: u32,
        row_stride: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let (output_rows, columns) = (matrix.rows as usize, matrix.columns as usize);
        let weights = decoder(matrix);
        let (rotated, output) = (read::<bf16>(rotated), write::<bf16>(output));
        let (rows, row_stride) = (rows as usize, row_stride as usize);
        command_buffer.push_command(move || {
            let weights = weights();
            let rotated = unsafe { std::slice::from_raw_parts(rotated.as_ptr(), rows * columns) };
            let output =
                unsafe { std::slice::from_raw_parts_mut(output.as_ptr(), (rows - 1) * row_stride + output_rows) };
            for (row, x) in rotated.chunks_exact(columns).enumerate() {
                for (n, weights) in weights.chunks_exact(columns).enumerate() {
                    let dot: f32 = weights.iter().zip(x).map(|(weight, value)| weight * value.to_f32()).sum();
                    output[row * row_stride + n] = bf16::from_f32(dot);
                }
            }
        });
        Ok(())
    }

    fn encode_decode(
        &self,
        matrix: TailBitingTrellisMatrix<impl BufferRef<Backend = Cpu>>,
        weights: impl BufferMut<Backend = Cpu>,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let decode = decoder(matrix);
        let target = write::<bf16>(weights);
        command_buffer.push_command(move || {
            let values = decode();
            let target = unsafe { std::slice::from_raw_parts_mut(target.as_ptr(), values.len()) };
            for (target, value) in target.iter_mut().zip(&values) {
                *target = bf16::from_f32(*value);
            }
        });
        Ok(())
    }

    fn encode_rotate_output(
        &self,
        values: impl BufferMut<Backend = Cpu>,
        signs: impl BufferRef<Backend = Cpu>,
        rows: u32,
        columns: u32,
        row_stride: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let (rows, columns, row_stride) = (rows as usize, columns as usize, row_stride as usize);
        assert!(columns.is_multiple_of(OUTPUT_BLOCK as usize));
        let (values, signs) = (write::<bf16>(values), read::<u32>(signs));
        command_buffer.push_command(move || {
            let values = unsafe { std::slice::from_raw_parts_mut(values.as_ptr(), (rows - 1) * row_stride + columns) };
            let signs = unsafe { std::slice::from_raw_parts(signs.as_ptr(), columns / 32) };
            for row in 0..rows {
                let target = &mut values[row * row_stride..row * row_stride + columns];
                let mut rotated: Vec<f32> = target.iter().map(|value| value.to_f32()).collect();
                rotate_output(&mut rotated, signs);
                for (target, value) in target.iter_mut().zip(&rotated) {
                    *target = bf16::from_f32(*value);
                }
            }
        });
        Ok(())
    }
}
