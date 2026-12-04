use num_traits::AsPrimitive;

use crate::{
    backends::{
        common::{
            BufferRef,
            gpu_types::trellis::TrellisCodebook,
            kernel::matmul::{MatmulB, QuantParamsStrides, TrellisFormat},
        },
        cpu::{Cpu, buffer::CpuBufferExt, kernel::matmul::MatmulCpuError},
    },
    data_type::DataType,
    utils::{dispatch_dtype::dispatch_dtype, pointers::SendPtr},
};

pub enum WeightData {
    FullPrecision {
        ptr: SendPtr<u8>,
        leading_dimension: usize,
        transpose: bool,
    },
    /// Trellis codes of `rows` weight rows, decoded per column by `decode_column` when the matmul runs.
    Trellis {
        codes: SendPtr<u8>,
        row_scales: SendPtr<f32>,
        rows: usize,
        format: TrellisFormat,
        codebook: TrellisCodebook,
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
    pub fn from_b(
        b: MatmulB<impl BufferRef<Backend = Cpu>>,
        b_leading_dimension: Option<u32>,
        b_transpose: bool,
        k: usize,
        n: usize,
    ) -> Result<Self, MatmulCpuError> {
        fn buffer_ptr(view: impl BufferRef<Backend = Cpu>) -> SendPtr<u8> {
            let (buffer, range) = view.parts();
            SendPtr(buffer.cpu_address().as_ptr().cast::<u8>().cast_const().wrapping_byte_add(range.start))
        }
        match b {
            MatmulB::FullPrecision {
                b: weights,
                ..
            } => {
                let leading_dimension = b_leading_dimension.map(|ld| ld as usize).unwrap_or(if b_transpose {
                    k
                } else {
                    n
                });
                Ok(WeightData::FullPrecision {
                    ptr: buffer_ptr(weights),
                    leading_dimension,
                    transpose: b_transpose,
                })
            },
            MatmulB::Trellis {
                codes,
                row_scales,
                codebook,
                format,
            } => {
                if !b_transpose || b_leading_dimension.is_some() {
                    return Err(MatmulCpuError::UnsupportedLayout {
                        path: "CpuMatmul",
                    });
                }
                // Gathered matmuls index weight rows past `n`, so take every row the codes buffer holds.
                let rows = codes.size() / format.code_row_bytes(k as u32) as usize;
                assert!(
                    row_scales.size() >= rows * size_of::<f32>(),
                    "{rows} rows of trellis codes, but row scales for {}",
                    row_scales.size() / size_of::<f32>()
                );
                Ok(WeightData::Trellis {
                    rows,
                    codes: buffer_ptr(codes),
                    row_scales: SendPtr(buffer_ptr(row_scales).as_ptr().cast::<f32>()),
                    format,
                    codebook,
                })
            },
            MatmulB::Quantized(quantized) => Ok(WeightData::Quantized {
                weights: buffer_ptr(quantized.codes),
                scales: buffer_ptr(quantized.scales),
                zero_points: quantized.zero_points().map(|values| (buffer_ptr(values), quantized.zero_point_strides())),
                biases: quantized.biases().map(buffer_ptr),
                scale_strides: quantized.params.scale_strides(),
                bits: quantized.bits() as usize,
                group_size: quantized.group_size as usize,
                signed_codes: quantized.signed_codes,
            }),
        }
    }

    /// Decodes column `b_col` (`0..k` elements) of B into `out`.
    pub unsafe fn decode_column(
        &self,
        b_col: usize,
        k: usize,
        weights_data_type: DataType,
        out: &mut [f32],
    ) {
        debug_assert_eq!(out.len(), k);
        match self {
            Self::FullPrecision {
                ptr,
                leading_dimension,
                transpose,
            } => {
                for (inner, slot) in out.iter_mut().enumerate() {
                    let index = if *transpose {
                        b_col * leading_dimension + inner
                    } else {
                        inner * leading_dimension + b_col
                    };
                    *slot = unsafe { load(ptr.as_ptr(), weights_data_type, index) };
                }
            },
            Self::Trellis {
                codes,
                row_scales,
                rows,
                format,
                codebook,
            } => {
                assert!(b_col < *rows, "trellis row {b_col} exceeds {rows}");
                let row_bytes = format.code_row_bytes(k as u32) as usize;
                // SAFETY: caller ensures the codes and row_scales buffers stay alive until completion.
                let row = unsafe { std::slice::from_raw_parts(codes.as_ptr().add(b_col * row_bytes), row_bytes) };
                let row_scale = unsafe { *row_scales.as_ptr().add(b_col) };
                for (column, slot) in out.iter_mut().enumerate() {
                    let level = decode_level(*format, row, k, column) as f32;
                    *slot = row_scale * (codebook.scale * level + codebook.offsets[column % 4]);
                }
            },
            Self::Quantized {
                weights,
                scales,
                zero_points,
                biases,
                scale_strides,
                bits,
                group_size,
                signed_codes,
            } => {
                let pack_factor = 32 / *bits;
                let code_mask = (1u32 << bits) - 1;
                let midpoint = (1u32 << (bits - 1)) as f32;
                let sign_xor = if *signed_codes {
                    1u8 << (bits - 1)
                } else {
                    0
                };
                let weights_words = weights.as_ptr() as *const u32;
                let row_linear_base = b_col * k;
                for (group_index, group_out) in out.chunks_mut(*group_size).enumerate() {
                    let metadata_index = b_col * scale_strides.output_stride as usize
                        + group_index * scale_strides.group_stride as usize;
                    let scale = unsafe { load(scales.as_ptr(), weights_data_type, metadata_index) };
                    let zero_point = zero_points.as_ref().map(|(zp, strides)| unsafe {
                        let zero_point_index =
                            b_col * strides.output_stride as usize + group_index * strides.group_stride as usize;
                        if *bits == 4 {
                            let byte_value = *zp.as_ptr().add(zero_point_index / 2);
                            if zero_point_index.is_multiple_of(2) {
                                (byte_value & 0x0F) as f32
                            } else {
                                ((byte_value >> 4) & 0x0F) as f32
                            }
                        } else {
                            *zp.as_ptr().add(zero_point_index) as f32
                        }
                    });
                    let bias_term = if let Some(zp) = zero_point {
                        -scale * zp
                    } else if let Some(b) = biases {
                        unsafe { load(b.as_ptr(), weights_data_type, metadata_index) }
                    } else {
                        -scale * midpoint
                    };
                    let group_base = row_linear_base + group_index * *group_size;
                    for (offset, slot) in group_out.iter_mut().enumerate() {
                        let linear_index = group_base + offset;
                        let word = unsafe { weights_words.add(linear_index / pack_factor).read_unaligned() };
                        let bit_offset = (linear_index % pack_factor) * *bits;
                        let weight_code = (((word >> bit_offset) & code_mask) as u8) ^ sign_xor;
                        *slot = scale * f32::from(weight_code) + bias_term;
                    }
                }
            },
        }
    }
}

// Tape 2: each block's bits reversed, LSB first; state i is the LE 16-bit field at bit B - 16 - i*T.
fn decode_state(
    format: TrellisFormat,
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
    format: TrellisFormat,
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
pub unsafe fn load(
    base: *const u8,
    data_type: DataType,
    index: usize,
) -> f32 {
    dispatch_dtype!(|(T: data_type)| unsafe { (*base.cast::<T>().add(index)).as_() })
}

#[inline]
pub unsafe fn store(
    base: *mut u8,
    data_type: DataType,
    index: usize,
    value: f32,
) {
    dispatch_dtype!(|(T: data_type)| unsafe { *base.cast::<T>().add(index) = value.as_() })
}
