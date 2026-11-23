use std::ops::Range;

use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, Context, Kernels,
            gpu_types::trellis::TrellisCodebook,
            kernel::matmul::{
                MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput, MatmulShape,
                TrellisFormat,
            },
        },
        cpu::Cpu,
        metal::{
            Metal,
            context::MetalContext,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::{GemmKernel, MatmulOutputWork, gemm::GemmEngine},
        },
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{buffer_to_vec, create_buffer_with_data, create_context, submit_command_buffer},
        util::shared_metal_context,
    },
};

const V4_T8: TrellisFormat = TrellisFormat {
    vector_width: 4,
    transition_bits: 8,
    restart_columns: Some(64),
};
const V2_T6: TrellisFormat = TrellisFormat {
    vector_width: 2,
    transition_bits: 6,
    restart_columns: None,
};
const V2_T4: TrellisFormat = TrellisFormat {
    vector_width: 2,
    transition_bits: 4,
    restart_columns: None,
};
const V4_T6: TrellisFormat = TrellisFormat {
    vector_width: 4,
    transition_bits: 6,
    restart_columns: Some(64),
};
const V4_T7: TrellisFormat = TrellisFormat {
    vector_width: 4,
    transition_bits: 7,
    restart_columns: Some(64),
};
const V4_T6_R40: TrellisFormat = TrellisFormat {
    vector_width: 4,
    transition_bits: 6,
    restart_columns: Some(40),
};
const V4_T8_NO_RESTART: TrellisFormat = TrellisFormat {
    vector_width: 4,
    transition_bits: 8,
    restart_columns: None,
};

const CODEBOOK: TrellisCodebook = TrellisCodebook {
    scale: 0.0123,
    offsets: [0.3, -0.25, 0.125, -0.0625],
};
const PADDING: usize = 24;
const SENTINEL: u16 = 0x7F7F;
const RELATIVE_TOLERANCE: f64 = 1e-2;
// Cases are ordered as (m, n, k).
const CASES: [(usize, usize, usize); 16] = [
    (1, 1, 64),
    (1, 1, 512),
    (1, 1, 2048),
    (1, 1, 320),
    (1, 85, 512),
    (1, 33, 2048),
    (1, 17, 5120),
    (1, 80, 5120),
    (7, 80, 5120),
    (17, 80, 5120),
    (512, 80, 5120),
    (16, 4096, 2048),
    (16, 128, 64),
    (32, 128, 64),
    (1, 6, 64),
    (2048, 2048, 128),
];

/// Host-side operands. Every backend uploads the same values, so the CPU reference sees exactly the Metal inputs.
struct TrellisOperands {
    format: TrellisFormat,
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

struct TrellisBuffers<B: Backend> {
    activations: B::GlobalGpuBuffer,
    group_sums: B::GlobalGpuBuffer,
    activation_scales: B::GlobalGpuBuffer,
    codes: B::GlobalGpuBuffer,
    row_scales: B::GlobalGpuBuffer,
    gather_indices: Option<B::GlobalGpuBuffer>,
    output: B::GlobalGpuBuffer,
}

impl TrellisOperands {
    /// With `gathered_rows`, the weights hold only that window of rows and every output element gathers a random row
    /// from in and around it.
    fn new(
        format: TrellisFormat,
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

    fn allocate<B: Backend>(
        &self,
        context: &B::Context,
    ) -> TrellisBuffers<B> {
        TrellisBuffers {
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

    fn arguments<'a, B: Backend>(
        &self,
        buffers: &'a mut TrellisBuffers<B>,
    ) -> MatmulArguments<
        'a,
        B,
        &'a B::GlobalGpuBuffer,
        &'a B::GlobalGpuBuffer,
        &'a mut B::GlobalGpuBuffer,
        &'a B::GlobalGpuBuffer,
    > {
        let TrellisBuffers {
            activations,
            group_sums,
            activation_scales,
            codes,
            row_scales,
            gather_indices,
            output,
        } = buffers;
        MatmulArguments {
            a: MatmulA::Trellis {
                values: &*activations,
                column_group_sums: &*group_sums,
                scales: &*activation_scales,
            },
            b: MatmulB::Trellis {
                codes: &*codes,
                row_scales: &*row_scales,
                codebook: CODEBOOK,
                format: self.format,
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

fn run_cpu(operands: &TrellisOperands) -> Vec<bf16> {
    let context = create_context::<Cpu>();
    let mut buffers = operands.allocate::<Cpu>(&context);
    let mut matmul = <<Cpu as Backend>::Kernels as Kernels>::MatmulKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .expect("MatmulKernel");
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    matmul.encode(operands.arguments(&mut buffers), &mut command_buffer).unwrap();
    submit_command_buffer(command_buffer);
    buffer_to_vec::<Cpu, bf16>(&context, &buffers.output)
}

fn run_metal(
    context: &MetalContext,
    operands: &TrellisOperands,
    forced_plan: Option<(GemmTiling, u32)>,
) -> Vec<bf16> {
    let mut buffers = operands.allocate::<Metal>(context);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let arguments = operands.arguments(&mut buffers);
    if let Some((tiling, split_k)) = forced_plan {
        let shape = MatmulShape::from_arguments(&arguments);
        let mut gemm = GemmKernel::new(DataType::BF16, DataType::BF16, DataType::BF16);
        let engine = if tiling.is_mxu_variant() {
            GemmEngine::Mxu
        } else {
            GemmEngine::Simdgroup
        };
        let mut plan = gemm.select_plan_for_engine(&shape, engine, context).unwrap();
        plan.tiling = tiling;
        plan.split_k = split_k;
        let output_work = MatmulOutputWork::new(context, DataType::BF16, DataType::BF16).unwrap();
        gemm.encode_plan(arguments, plan, &output_work, &mut command_buffer).unwrap();
    } else {
        let mut matmul =
            <MetalMatmul as MatmulKernel>::new(context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap();
        matmul.encode(arguments, &mut command_buffer).unwrap();
    }
    submit_command_buffer(command_buffer);
    buffer_to_vec::<Metal, bf16>(context, &buffers.output)
}

type MetalMatmul = <<Metal as Backend>::Kernels as Kernels>::MatmulKernel;

fn run_matmul(
    context: &MetalContext,
    format: TrellisFormat,
    dimensions: (usize, usize, usize),
    gathered_rows: Option<Range<u32>>,
    forced_plan: Option<(GemmTiling, u32)>,
) {
    let operands = TrellisOperands::new(format, dimensions, gathered_rows);
    let expected = run_cpu(&operands);
    let actual = run_metal(context, &operands, forced_plan);
    // Unwritten elements hold SENTINEL; leave them out of the RMS.
    let written: Vec<f64> =
        expected.iter().filter(|value| value.to_bits() != SENTINEL).map(|value| f64::from(value.to_f32())).collect();
    // The absolute floor scales with the output RMS, so near-zero outputs from cancellation are not compared relatively.
    let rms = (written.iter().map(|value| value * value).sum::<f64>() / written.len() as f64).sqrt();
    assert_parity(
        &format!("{format:?} {dimensions:?} metal vs cpu"),
        &expected,
        &actual,
        RELATIVE_TOLERANCE,
        RELATIVE_TOLERANCE * rms,
    );
}

#[rstest]
#[test_attr(uzu_test)]
#[case::v4_t8(V4_T8)]
#[case::v2_t6(V2_T6)]
#[case::v2_t4(V2_T4)]
#[case::v4_t6(V4_T6)]
#[case::v4_t7(V4_T7)]
#[case::v4_t6_r40(V4_T6_R40)]
#[case::v4_t8_no_restart(V4_T8_NO_RESTART)]
#[case::v2_t1(TrellisFormat { transition_bits: 1, ..V2_T4 })]
#[case::v4_t1(TrellisFormat { transition_bits: 1, ..V4_T8_NO_RESTART })]
#[case::v4_t2(TrellisFormat { transition_bits: 2, ..V4_T8_NO_RESTART })]
fn trellis_projection_matches_cpu_reference(#[case] format: TrellisFormat) {
    let context = shared_metal_context();
    // A projection's K is a whole number of restart blocks.
    let whole_blocks = |k: usize| k.is_multiple_of(format.restart_columns.unwrap_or(1) as usize);
    for dimensions in CASES.into_iter().filter(|&(_, _, k)| whole_blocks(k)) {
        run_matmul(&context, format, dimensions, None, None);
    }
    // Simdgroup plans with m up to 8 run the decode kernel. K fits every restart size.
    for m in 1..=8 {
        run_matmul(&context, format, (m, 37, 4160), None, Some((GemmTiling::Tile16x32x32_Simdgroups2x1, 1)));
    }
    // Gathered rows are decoded per output element. K fits every restart size.
    for (m, n) in [(1, 512), (4, 512), (3, 37)] {
        run_matmul(&context, format, (m, n, 4160), Some(24..88), None);
    }
    // The forced plans' K are whole 64-column blocks.
    if whole_blocks(64) {
        for k in [512, 2048] {
            run_matmul(&context, format, (1, 1, k), None, Some((GemmTiling::Tile16x32x32_Simdgroups2x1, 1)));
            if context.supports_mxu {
                run_matmul(&context, format, (1, 1, k), None, Some((GemmTiling::Tile16x32x256_Simdgroups1x1, 1)));
            }
        }
        if context.supports_mxu {
            run_matmul(&context, format, (129, 132, 1024), None, Some((GemmTiling::Tile128x128x256_Simdgroups4x4, 1)));
            run_matmul(&context, format, (129, 132, 64), None, Some((GemmTiling::Tile128x128x256_Simdgroups4x4, 1)));
            run_matmul(&context, format, (17, 80, 192), None, Some((GemmTiling::Tile32x64x256_Simdgroups2x2, 1)));
            run_matmul(&context, format, (17, 80, 192), None, Some((GemmTiling::Tile16x32x256_Simdgroups1x1, 1)));
            run_matmul(&context, format, (7, 80, 192), None, Some((GemmTiling::Tile16x32x256_Simdgroups1x1, 1)));
        }
        run_matmul(&context, format, (9, 68, 6144), None, Some((GemmTiling::Tile16x32x32_Simdgroups2x1, 4)));
        run_matmul(&context, format, (33, 68, 6144), None, Some((GemmTiling::Tile32x32x32_Simdgroups2x2, 4)));
        run_matmul(&context, format, (65, 68, 6144), None, Some((GemmTiling::Tile64x64x32_Simdgroups2x2, 4)));
    }
}
