use std::slice::from_raw_parts;

use half::f16;
use num_traits::AsPrimitive;

use crate::{
    backends::{
        common::{
            BufferRef,
            gpu_types::trellis_open::OpenTrellisCodebook,
            kernel::matmul::{MatmulB, OpenTrellisLayout, QuantParamsStrides, TailBitingEncoding, TrellisEncoding},
        },
        cpu::{
            Cpu,
            command_buffer::CpuCommandBufferEncoding,
            kernel::{matmul::MatmulCpuError, trellis_tail_biting},
        },
    },
    data_type::DataType,
    utils::{dispatch_dtype::dispatch_dtype, pointers::SendPtr},
};

pub(super) enum WeightData {
    FullPrecision {
        ptr: SendPtr<u8>,
        leading_dimension: usize,
        transpose: bool,
    },
    /// Trellis codes of `rows` weight rows, decoded by `decode_trellis` when the matmul runs.
    OpenTrellis {
        codes: SendPtr<u8>,
        row_scales: SendPtr<f32>,
        rows: usize,
        format: OpenTrellisLayout,
        codebook: OpenTrellisCodebook,
    },
    TailBiting {
        codes: SendPtr<u32>,
        row_scales: SendPtr<f16>,
        rows: usize,
        encoding: TailBitingEncoding,
    },
    Quantized {
        weights: SendPtr<u8>,
        scales: SendPtr<u8>,
        zero_points: Option<(SendPtr<u8>, QuantParamsStrides)>,
        biases: Option<SendPtr<u8>>,
        scale_strides: QuantParamsStrides,
        bits: usize,
        group_size: usize,
        signed_codes: bool,
    },
}

impl WeightData {
    pub(super) fn from_b(
        b: MatmulB<Cpu, impl BufferRef<Cpu>>,
        b_leading_dimension: Option<u32>,
        b_transpose: bool,
        k: usize,
        weight_rows: usize,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<Self, MatmulCpuError> {
        fn buffer_ptr(
            view: impl BufferRef<Cpu>,
            command_buffer: &mut CpuCommandBufferEncoding,
        ) -> SendPtr<u8> {
            let (buffer, range) = view.parts();
            SendPtr(
                command_buffer
                    .retain_and_address(buffer)
                    .as_ptr()
                    .cast::<u8>()
                    .cast_const()
                    .wrapping_byte_add(range.start),
            )
        }
        match b {
            MatmulB::FullPrecision {
                values: weights,
                ..
            } => {
                let leading_dimension = b_leading_dimension.map(|ld| ld as usize).unwrap_or(if b_transpose {
                    k
                } else {
                    weight_rows
                });
                Ok(Self::FullPrecision {
                    ptr: buffer_ptr(weights, command_buffer),
                    leading_dimension,
                    transpose: b_transpose,
                })
            },
            MatmulB::Trellis {
                codes,
                row_scales,
                encoding: TrellisEncoding::Open(encoding),
            } => {
                if !b_transpose || b_leading_dimension.is_some() {
                    return Err(MatmulCpuError::UnsupportedLayout {
                        path: "CpuMatmul",
                    });
                }
                Ok(Self::OpenTrellis {
                    codes: buffer_ptr(codes, command_buffer),
                    row_scales: SendPtr(buffer_ptr(row_scales, command_buffer).as_ptr().cast()),
                    rows: weight_rows,
                    format: encoding.layout,
                    codebook: encoding.codebook,
                })
            },
            MatmulB::Trellis {
                codes,
                row_scales,
                encoding: TrellisEncoding::TailBiting(encoding),
            } => {
                if !b_transpose || b_leading_dimension.is_some() || !k.is_multiple_of(16) {
                    return Err(MatmulCpuError::UnsupportedLayout {
                        path: "CpuMatmul",
                    });
                }
                Ok(Self::TailBiting {
                    codes: SendPtr(buffer_ptr(codes, command_buffer).as_ptr().cast()),
                    row_scales: SendPtr(buffer_ptr(row_scales, command_buffer).as_ptr().cast()),
                    rows: weight_rows,
                    encoding,
                })
            },
            MatmulB::Affine {
                codes,
                quantization,
                ..
            } => Ok(Self::Quantized {
                weights: buffer_ptr(codes, command_buffer),
                scales: buffer_ptr(quantization.scales, command_buffer),
                zero_points: quantization
                    .offset
                    .zero_points()
                    .map(|values| (buffer_ptr(values, command_buffer), quantization.zero_point_strides())),
                biases: quantization.offset.biases().map(|b| buffer_ptr(b, command_buffer)),
                scale_strides: quantization.params.scale_strides(),
                bits: quantization.bits() as usize,
                group_size: quantization.group_size as usize,
                signed_codes: quantization.signed_codes,
            }),
        }
    }

    /// Row-major `[rows][k]` trellis weights, empty for other weights; open trellis weights are
    /// `W = row_scale * (codebook.scale * level + codebook.offsets[k % 4])`. A matmul decodes when it runs, so only
    /// one decoded matrix is in memory at a time.
    pub fn decode_trellis(
        &self,
        k: usize,
    ) -> Vec<f32> {
        match *self {
            Self::OpenTrellis {
                codes,
                row_scales,
                rows,
                format,
                codebook,
            } => {
                let row_bytes = format.code_row_bytes(k as u32) as usize;
                // SAFETY: the slices cover the codes and row_scales buffers, which stay alive until the matmul runs.
                let (codes, row_scales) = unsafe {
                    (from_raw_parts(codes.as_ptr(), rows * row_bytes), from_raw_parts(row_scales.as_ptr(), rows))
                };
                codes
                    .chunks_exact(row_bytes)
                    .zip(row_scales)
                    .flat_map(move |(row, &row_scale)| {
                        (0..k).map(move |column| {
                            let level = decode_level(format, row, k, column) as f32;
                            row_scale * (codebook.scale * level + codebook.offsets[column % 4])
                        })
                    })
                    .collect()
            },
            Self::TailBiting {
                codes,
                row_scales,
                rows,
                encoding,
            } => {
                let words = encoding.layout.code_words(rows as u32, k as u32) as usize;
                // SAFETY: the slices cover the codes and row_scales buffers, which stay alive until the matmul runs.
                let (codes, scales) =
                    unsafe { (from_raw_parts(codes.as_ptr(), words), from_raw_parts(row_scales.as_ptr(), rows)) };
                trellis_tail_biting::decode(codes, scales, k, encoding)
            },
            Self::FullPrecision {
                ..
            }
            | Self::Quantized {
                ..
            } => Vec::new(),
        }
    }
}

// Tape 2: each block's bits reversed, LSB first; state i is the LE 16-bit field at bit B - 16 - i*T.
fn decode_state(
    format: OpenTrellisLayout,
    row: &[u8],
    columns: usize,
    column: usize,
) -> u16 {
    let (width, transition_bits) = (format.vector_width as usize, format.transition_bits as usize);
    let block_columns = format.restart_columns.map_or(columns, |restart| restart as usize);
    let block_bits = 16 + (block_columns / width - 1) * transition_bits;
    let start_bit = (column / block_columns + 1) * block_bits - 16 - column % block_columns / width * transition_bits;
    (start_bit..start_bit + 16).rev().fold(0u32, |state, bit| (state << 1) | u32::from(row[bit / 8] >> (bit % 8) & 1))
        as u16
}

fn decode_level(
    format: OpenTrellisLayout,
    row: &[u8],
    columns: usize,
    column: usize,
) -> i32 {
    let state = u32::from(decode_state(format, row, columns, column));
    let hash = state.wrapping_mul(0xCFCC_B83F).wrapping_add(0x584B_4AA3);
    let hash = (hash ^ hash >> 16).wrapping_mul(0x85EB_CA6B);
    let hash_byte = ((hash ^ hash >> 16) >> (8 * (column % format.vector_width as usize))) & 0xFF;
    let field_sum: u32 = (0..4).map(|field| (hash_byte >> (2 * field)) & 3).sum();
    (8 * field_sum + ((3 * (hash_byte & 15)) & 15)) as i32 - 54
}

#[inline]
pub(super) unsafe fn load(
    base: *const u8,
    data_type: DataType,
    index: usize,
) -> f32 {
    dispatch_dtype!(|(T: data_type)| unsafe { (*base.cast::<T>().add(index)).as_() })
}

#[inline]
pub(super) unsafe fn store(
    base: *mut u8,
    data_type: DataType,
    index: usize,
    value: f32,
) {
    dispatch_dtype!(|(T: data_type)| unsafe { *base.cast::<T>().add(index) = value.as_() })
}
