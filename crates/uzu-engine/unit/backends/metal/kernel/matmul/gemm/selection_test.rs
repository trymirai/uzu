use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Context,
            gpu_types::{gemm::GemmDTransform, quantization_method::QuantizationMethod},
            kernel::matmul::{AffineFormat, MatmulKernel, MatmulShape, QuantParamsLayout, WeightFormat},
        },
        metal::{
            context::MetalContext,
            gpu_types::gemm::GemmTiling,
            kernel::matmul::{
                MatmulMetalKernel,
                gemm::{GemmEngine, GemmPlanError, GemmProblem},
            },
        },
    },
    data_type::DataType,
    tests::{
        formal::formal_vectors,
        matmul::{a8_format, matmul_shape as shape, quantized_matmul_shape},
    },
};

fn quant(mut shape: MatmulShape) -> MatmulShape {
    shape.b = WeightFormat::Affine(AffineFormat {
        method: QuantizationMethod::ScaleSymmetric,
        bits: 4,
        group_size: 64,
        signed_codes: true,
        params_layout: QuantParamsLayout::OutputGroup,
    });
    shape
}

fn problem(
    shape: MatmulShape,
    output_data_type: DataType,
) -> GemmProblem {
    GemmProblem::new(shape, DataType::BF16, output_data_type, true, 40)
}

#[uzu_test]
fn illegal_layouts_fall_back() {
    let mut invalid_layout = quant(shape(64, 4096, 4096));
    invalid_layout.b_transpose = false;
    assert_eq!(problem(invalid_layout, DataType::BF16).select_plan().engine, GemmEngine::Simdgroup);
    invalid_layout.a = a8_format();
    assert_eq!(problem(invalid_layout, DataType::BF16).select_plan().engine, GemmEngine::Mxu);
    assert_eq!(problem(quant(shape(64, 4096, 4095)), DataType::BF16).select_plan().engine, GemmEngine::Simdgroup);
}

#[uzu_test]
fn rejects_unavailable_engine_and_invalid_layout() {
    let huge = shape(u32::MAX, u32::MAX, u32::MAX);
    assert_eq!(
        GemmProblem::new(huge, DataType::BF16, DataType::BF16, false, 40).validate_engine(GemmEngine::Mxu),
        Err(GemmPlanError::MxuUnavailable)
    );

    let mut invalid_layout = quant(huge);
    invalid_layout.b_transpose = false;
    assert_eq!(
        problem(invalid_layout, DataType::BF16).validate_engine(GemmEngine::Mxu),
        Err(GemmPlanError::UnsupportedLayout("quantized weights require transposed contiguous B"))
    );
}

#[uzu_test]
fn int8_activations_require_mxu_tiled_weights() {
    let context = block_on(MetalContext::new()).expect("Metal context");
    if !context.supports_mxu {
        return;
    }
    let kernel =
        MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).expect("matmul kernel");
    for (n, k, bits, expected) in [
        (96, 256, 4, true),
        (72, 256, 4, false),
        (64, 40960, 4, true),
        (64, 41088, 4, false),
        (64, 20480, 8, true),
        (64, 20608, 8, false),
    ] {
        let shape = quantized_matmul_shape(16, n, k, bits, 64);
        assert_eq!(kernel.select_activation_quantization(&shape, &context).is_some(), expected, "n={n} k={k} W{bits}");
    }
}

#[uzu_test]
fn simdgroup_quant_tile_matches_formal_model() {
    for vector in formal_vectors("tile") {
        let batch = vector[0][0] as u32;
        assert_eq!(u64::from(super::policy::simdgroup_quant_tile(batch).block_m()), vector[1][0], "M={batch}");
    }
}

#[uzu_test]
fn wide_quantized_batches_use_the_16_row_tile() {
    let plan = |m, n, k, bits, cores| {
        let shape = quantized_matmul_shape(m, n, k, bits, 64);
        let plan = GemmProblem::new(shape, DataType::BF16, DataType::BF16, false, cores).select_plan();
        (plan.tiling, plan.split_k)
    };
    let tile16 = GemmTiling::Tile16x32x32_Simdgroups2x1;
    for m in 9..=16 {
        assert_eq!(plan(m, 4096, 1024, 4, 80), (tile16, 8));
        assert_eq!(plan(m, 65536, 4096, 8, 80), (tile16, 8));
    }
    // The largest even split up to 8.
    assert_eq!(plan(16, 4096, 12 * 128, 4, 80), (tile16, 6));
    for (m, n, k, bits, cores) in [
        (8, 4096, 1024, 4, 80),
        (17, 4096, 1024, 4, 80),
        (16, 4064, 1024, 4, 80),
        (16, 4096, 1024, 4, 76),
        (16, 4096, 1024, 2, 80),
        // The reduce costs more than the second pass over the weights.
        (16, 131072, 1024, 4, 80),
        // K has 9 steps of 128: the largest even split up to 8 is 3, which is too few.
        (16, 4096, 9 * 128, 4, 80),
    ] {
        assert_ne!(plan(m, n, k, bits, cores).0, tile16, "m={m} n={n} k={k} W{bits} cores={cores}");
    }

    let mut rht = quantized_matmul_shape(16, 4096, 1024, 4, 64);
    rht.d_transform = GemmDTransform::RHT;
    let plan = GemmProblem::new(rht, DataType::BF16, DataType::BF16, false, 80).select_plan();
    assert_ne!(plan.tiling, tile16);
}
