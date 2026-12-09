use half::{bf16, f16};

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef,
            kernel::matmul::tail_biting_trellis::{
                OUTPUT_BLOCK, TailBitingTrellisCode, TailBitingTrellisKernel, TailBitingTrellisMatrix, input_block,
            },
        },
        cpu::{
            Cpu, buffer::CpuBufferExt, command_buffer::CpuCommandBufferEncoding, context::CpuContext, error::CpuError,
            kernel::activation_transform::hadamard_transform,
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

const HASH_MULTIPLIERS: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const SPLIT_MULTIPLIERS_0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const SPLIT_MULTIPLIERS_1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// MSB-first stream bit `x` of a circular stream of `bits` bits.
fn stream_bit(
    words: &[u32],
    bits: i64,
    x: i64,
) -> u32 {
    let x = x.rem_euclid(bits);
    (words[(x >> 5) as usize] >> (31 - (x & 31))) & 1
}

/// The four `q` of step `t` of a 256-value tile, packed little-endian.
fn step_word(
    code: TailBitingTrellisCode,
    tile: &[u32],
    t: u32,
) -> u32 {
    let spec = code.spec();
    let bits = i64::from(64 * spec.coarse_bits);
    let end = i64::from((t + 1) * spec.coarse_bits);
    let x = (end - i64::from(spec.l)..end).fold(0u32, |s, b| (s << 1) | stream_bit(tile, bits, b));
    let phase = (t & 3) as usize;
    if spec.fine_bits == 0 {
        let r1 = x.wrapping_mul(HASH_MULTIPLIERS[phase]);
        return (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1);
    }
    let a = x.wrapping_mul(SPLIT_MULTIPLIERS_0[phase]);
    let mut coarse = (a & 0x0F0F_0F0F) + ((a >> 4) & 0x0F0F_0F0F);
    if !spec.one_multiply {
        coarse += x.wrapping_mul(SPLIT_MULTIPLIERS_1[phase]) & 0x0F0F_0F0F;
    }
    let fine_words = &tile[spec.coarse_words() as usize..];
    let t = t as usize;
    let fine = match spec.fine_bits {
        2 => (fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        3 => {
            let [u0, u1, u2] = [fine_words[3 * (t >> 3)], fine_words[3 * (t >> 3) + 1], fine_words[3 * (t >> 3) + 2]];
            match t & 7 {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        },
        4 => (fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        bits => panic!("no tail-biting trellis code has {bits} fine bits"),
    };
    spec.coarse_scale.wrapping_mul(coarse).wrapping_add(spec.fine_scale.wrapping_mul(fine))
}

/// The 256 `q` of one tile in tile order (row-major).
pub fn decode_tile(
    code: TailBitingTrellisCode,
    tile: &[u32],
) -> [u8; 256] {
    assert_eq!(tile.len(), code.spec().words() as usize);
    let mut q = [0u8; 256];
    for t in 0..64u32 {
        q[4 * t as usize..4 * t as usize + 4].copy_from_slice(&step_word(code, tile, t).to_le_bytes());
    }
    q
}

/// The `[n][k]` stored-basis weights of an `n x k` matrix: `((q - centre) * code_scale) * row_scale`, in f32.
pub fn decode_matrix(
    code: TailBitingTrellisCode,
    codes: &[u32],
    row_scales: &[f16],
    code_scale: f32,
    n: u32,
    k: u32,
) -> Vec<f32> {
    let words = code.spec().words() as usize;
    let tiles_per_row = (k / 16) as usize;
    assert_eq!(codes.len() as u64, code.matrix_words(n, k));
    assert_eq!(row_scales.len(), n as usize);
    let centre = code.spec().centre256 as f32 / 256.0;
    let mut weights = vec![0f32; (n * k) as usize];
    for (index, tile) in codes.chunks_exact(words).enumerate() {
        let (i, j) = (index / tiles_per_row, index % tiles_per_row);
        for (p, &q) in decode_tile(code, tile).iter().enumerate() {
            let row = 16 * i + p / 16;
            weights[row * k as usize + 16 * j + p % 16] =
                (f32::from(q) - centre) * code_scale * row_scales[row].to_f32();
        }
    }
    weights
}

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
