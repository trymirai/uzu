use std::ops::Range;

use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};

use crate::{
    backends::{
        common::{
            Backend, Context, Kernels,
            gpu_types::trellis_open::OpenTrellisCodebook,
            kernel::matmul::{
                MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput,
                OpenTrellisEncoding, OpenTrellisLayout, TrellisEncoding,
            },
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{buffer_to_vec, create_buffer_with_data, create_context, submit_command_buffer},
    },
};

pub const V4_T8: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 4,
    transition_bits: 8,
    restart_columns: Some(64),
};
pub const V2_T6: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 2,
    transition_bits: 6,
    restart_columns: None,
};
pub const V2_T4: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 2,
    transition_bits: 4,
    restart_columns: None,
};
pub const V4_T6: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 4,
    transition_bits: 6,
    restart_columns: Some(64),
};
pub const V4_T7: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 4,
    transition_bits: 7,
    restart_columns: Some(64),
};
pub const V4_T6_R40: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 4,
    transition_bits: 6,
    restart_columns: Some(40),
};
pub const V4_T8_NO_RESTART: OpenTrellisLayout = OpenTrellisLayout {
    vector_width: 4,
    transition_bits: 8,
    restart_columns: None,
};

const CODEBOOK: OpenTrellisCodebook = OpenTrellisCodebook {
    scale: 0.0123,
    offsets: [0.3, -0.25, 0.125, -0.0625],
};
const PADDING: usize = 24;
const SENTINEL: u16 = 0x7F7F;
const RELATIVE_TOLERANCE: f64 = 1e-2;
/// Host-side operands. Every backend uploads the same values, so the CPU reference sees exactly the GPU inputs.
pub struct OpenTrellisOperands {
    format: OpenTrellisLayout,
    m: usize,
    n: usize,
    k: usize,
    activations: Vec<i8>,
    group_sums: Vec<f32>,
    activation_scales: Vec<f32>,
    codes: Vec<u8>,
    row_scales: Vec<f32>,
    gather: Option<(Vec<u32>, Range<u32>)>,
}

pub struct OpenTrellisBuffers<B: Backend> {
    activations: B::GlobalGpuBuffer,
    group_sums: B::GlobalGpuBuffer,
    activation_scales: B::GlobalGpuBuffer,
    codes: B::GlobalGpuBuffer,
    row_scales: B::GlobalGpuBuffer,
    gather_indices: Option<B::GlobalGpuBuffer>,
    pub output: B::GlobalGpuBuffer,
}

impl OpenTrellisOperands {
    /// With `gathered_rows`, the weights hold only that window of rows and every output element gathers a random row
    /// from in and around it.
    pub fn new(
        format: OpenTrellisLayout,
        dimensions: (usize, usize, usize),
        gathered_rows: Option<Range<u32>>,
    ) -> Self {
        let (m, n, k) = dimensions;
        let weight_rows = gathered_rows.as_ref().map_or(n, |rows| rows.len());
        let mut rng = SmallRng::seed_from_u64((m * k + n) as u64);
        let row_bytes = format.code_row_bytes(k as u32) as usize;
        let codes: Vec<u8> = (0..weight_rows * row_bytes).map(|_| rng.random()).collect();
        let row_scales: Vec<f32> = (0..weight_rows).map(|_| rng.random_range(0.001..0.01)).collect();
        let mut activations: Vec<i8> = (0..m * k).map(|_| rng.random_range(-127..=127)).collect();
        if m > 1 {
            // Exercise the zero-activation path in the epilogue.
            activations[k..2 * k].fill(0);
        }
        if m > 3 {
            for (column, value) in activations[3 * k..4 * k].iter_mut().enumerate() {
                *value = if column % 2 == 0 {
                    -128
                } else {
                    127
                };
            }
        }
        let group_sums: Vec<f32> = activations
            .chunks_exact(k)
            .flat_map(|row| {
                (0..4).map(|group| row.iter().skip(group).step_by(4).fold(0.0, |sum, &value| sum + f32::from(value)))
            })
            .collect();
        let activation_scales: Vec<f32> = (0..m).map(|_| rng.random_range(0.001..0.01)).collect();
        let gather = gathered_rows.map(|rows| {
            let indices: Vec<u32> = (0..m * n).map(|_| rng.random_range(0..rows.end + rows.start)).collect();
            (indices, rows)
        });
        Self {
            format,
            m,
            n,
            k,
            activations,
            group_sums,
            activation_scales,
            codes,
            row_scales,
            gather,
        }
    }

    pub fn allocate<B: Backend>(
        &self,
        context: &B::Context,
    ) -> OpenTrellisBuffers<B> {
        OpenTrellisBuffers {
            activations: create_buffer_with_data::<B, i8>(context, &self.activations),
            group_sums: create_buffer_with_data::<B, f32>(context, &self.group_sums),
            activation_scales: create_buffer_with_data::<B, f32>(context, &self.activation_scales),
            codes: create_buffer_with_data::<B, u8>(context, &self.codes),
            row_scales: create_buffer_with_data::<B, f32>(context, &self.row_scales),
            gather_indices: self
                .gather
                .as_ref()
                .map(|(indices, _)| create_buffer_with_data::<B, u32>(context, indices)),
            output: create_buffer_with_data::<B, bf16>(
                context,
                &vec![bf16::from_bits(SENTINEL); self.m * (self.n + PADDING)],
            ),
        }
    }

    pub fn arguments<'a, B: Backend>(
        &self,
        buffers: &'a mut OpenTrellisBuffers<B>,
    ) -> MatmulArguments<
        'a,
        B,
        &'a B::GlobalGpuBuffer,
        &'a B::GlobalGpuBuffer,
        &'a mut B::GlobalGpuBuffer,
        &'a B::GlobalGpuBuffer,
    > {
        let OpenTrellisBuffers {
            activations,
            group_sums,
            activation_scales,
            codes,
            row_scales,
            gather_indices,
            output,
        } = buffers;
        MatmulArguments {
            a: MatmulA::OpenTrellis {
                values: &*activations,
                column_group_sums: &*group_sums,
                scales: &*activation_scales,
            },
            b: MatmulB::Trellis {
                codes: &*codes,
                row_scales: &*row_scales,
                encoding: TrellisEncoding::Open(OpenTrellisEncoding {
                    layout: self.format,
                    codebook: CODEBOOK,
                }),
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput {
                values: output,
                row_stride: Some((self.n + PADDING) as u32),
                ops: MatmulDOps::none(),
            },
            gather: self.gather.as_ref().zip(gather_indices.as_ref()).map(|((_, rows), indices)| MatmulGather {
                indices,
                first_row: rows.start,
                row_count: rows.len() as u32,
            }),
            m: self.m as u32,
            n: self.n as u32,
            k: self.k as u32,
        }
    }
}

pub fn run_backend<B: Backend>(
    context: &B::Context,
    operands: &OpenTrellisOperands,
) -> Vec<bf16> {
    let mut buffers = operands.allocate::<B>(context);
    let matmul = <B::Kernels as Kernels<B>>::MatmulKernel::new(context, DataType::BF16, DataType::BF16, DataType::BF16)
        .expect("MatmulKernel");
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    matmul.encode(operands.arguments(&mut buffers), &mut command_buffer).unwrap();
    submit_command_buffer(command_buffer);
    buffer_to_vec::<B, bf16>(context, &buffers.output)
}

pub fn run_cpu(operands: &OpenTrellisOperands) -> Vec<bf16> {
    run_backend::<Cpu>(&create_context::<Cpu>(), operands)
}

pub fn assert_matches_cpu(
    label: &str,
    expected: &[bf16],
    actual: &[bf16],
) {
    // Unwritten elements hold SENTINEL; leave them out of the RMS.
    let written: Vec<f64> =
        expected.iter().filter(|value| value.to_bits() != SENTINEL).map(|value| f64::from(value.to_f32())).collect();
    // The absolute floor scales with the output RMS, so near-zero outputs from cancellation are not compared relatively.
    let rms = (written.iter().map(|value| value * value).sum::<f64>() / written.len() as f64).sqrt();
    assert_parity(label, expected, actual, RELATIVE_TOLERANCE, RELATIVE_TOLERANCE * rms);
}
