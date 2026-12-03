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

pub(super) enum WeightData {
    FullPrecision {
        ptr: SendPtr<u8>,
        leading_dimension: usize,
        transpose: bool,
    },
    /// Trellis codes of `rows` weight rows, decoded by `decode_trellis` when the matmul runs.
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
    pub(super) fn from_b(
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

    /// Row-major `[rows][k]` trellis weights, `W = row_scale * (codebook.scale * level + codebook.offsets[k % 4])`;
    /// empty for other weights. A matmul decodes when it runs, so only one decoded matrix is in memory at a time.
    pub fn decode_trellis(
        &self,
        k: usize,
    ) -> Vec<f32> {
        let &WeightData::Trellis {
            codes,
            row_scales,
            rows,
            format,
            codebook,
        } = self
        else {
            return Vec::new();
        };
        let row_bytes = format.code_row_bytes(k as u32) as usize;
        // SAFETY: the slices cover the codes and row_scales buffers, which stay alive until the matmul runs.
        let (codes, row_scales) = unsafe {
            (
                std::slice::from_raw_parts(codes.as_ptr(), rows * row_bytes),
                std::slice::from_raw_parts(row_scales.as_ptr(), rows),
            )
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
