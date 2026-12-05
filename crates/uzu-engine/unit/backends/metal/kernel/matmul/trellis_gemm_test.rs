use half::bf16;
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Context,
            kernel::matmul::{MatmulShape, TrellisFormat},
        },
        metal::{
            Metal,
            context::MetalContext,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::{GemmKernel, MatmulOutputWork, gemm::GemmEngine},
        },
    },
    data_type::DataType,
    tests::{
        helpers::{buffer_to_vec, submit_command_buffer},
        matmul::trellis::{
            TrellisOperands, V2_T4, V2_T6, V4_T6, V4_T6_R40, V4_T7, V4_T8, V4_T8_NO_RESTART, assert_matches_cpu,
            run_cpu,
        },
        util::shared_metal_context,
    },
};

fn run_metal_forced(
    context: &MetalContext,
    operands: &TrellisOperands,
    tiling: GemmTiling,
    split_k: u32,
) -> Vec<bf16> {
    let mut buffers = operands.allocate::<Metal>(context);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let arguments = operands.arguments(&mut buffers);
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
    submit_command_buffer(command_buffer);
    buffer_to_vec::<Metal, bf16>(context, &buffers.output)
}

fn run_forced(
    context: &MetalContext,
    format: TrellisFormat,
    dimensions: (usize, usize, usize),
    tiling: GemmTiling,
    split_k: u32,
) {
    let operands = TrellisOperands::new(format, dimensions, None);
    let expected = run_cpu(&operands);
    let actual = run_metal_forced(context, &operands, tiling, split_k);
    assert_matches_cpu(&format!("{format:?} {dimensions:?} forced {tiling:?} metal vs cpu"), &expected, &actual);
}

// The forced Metal plans cover the simdgroup and MXU GEMM kernels that the default plan does not reach here.
fn run_forced_plans(format: TrellisFormat) {
    let context = shared_metal_context();
    let whole_blocks = |k: usize| k.is_multiple_of(format.restart_columns.unwrap_or(1) as usize);
    // Simdgroup plans with m up to 8 run the decode kernel. K fits every restart size.
    for m in 1..=8 {
        run_forced(&context, format, (m, 37, 4160), GemmTiling::Tile16x32x32_Simdgroups2x1, 1);
    }
    // The forced plans' K are whole 64-column blocks.
    if whole_blocks(64) {
        for k in [512, 2048] {
            run_forced(&context, format, (1, 1, k), GemmTiling::Tile16x32x32_Simdgroups2x1, 1);
            if context.supports_mxu {
                run_forced(&context, format, (1, 1, k), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
            }
        }
        if context.supports_mxu {
            run_forced(&context, format, (129, 132, 1024), GemmTiling::Tile128x128x256_Simdgroups4x4, 1);
            run_forced(&context, format, (129, 132, 64), GemmTiling::Tile128x128x256_Simdgroups4x4, 1);
            run_forced(&context, format, (17, 80, 192), GemmTiling::Tile32x64x256_Simdgroups2x2, 1);
            run_forced(&context, format, (17, 80, 192), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
            run_forced(&context, format, (7, 80, 192), GemmTiling::Tile16x32x256_Simdgroups1x1, 1);
        }
        run_forced(&context, format, (9, 68, 6144), GemmTiling::Tile16x32x32_Simdgroups2x1, 4);
        run_forced(&context, format, (33, 68, 6144), GemmTiling::Tile32x32x32_Simdgroups2x2, 4);
        run_forced(&context, format, (65, 68, 6144), GemmTiling::Tile64x64x32_Simdgroups2x2, 4);
    }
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
#[case::v2_t9(TrellisFormat { transition_bits: 9, ..V2_T4 })]
#[case::v2_t10(TrellisFormat { transition_bits: 10, ..V2_T4 })]
#[case::v4_t1(TrellisFormat { transition_bits: 1, ..V4_T8_NO_RESTART })]
#[case::v4_t2(TrellisFormat { transition_bits: 2, ..V4_T8_NO_RESTART })]
fn trellis_forced_plans_match_cpu_reference(#[case] format: TrellisFormat) {
    run_forced_plans(format);
}
