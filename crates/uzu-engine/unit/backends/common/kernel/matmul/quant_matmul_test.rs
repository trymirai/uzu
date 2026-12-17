use half::bf16;
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, Kernels,
        gpu_types::quantization_method::QuantizationMethod,
        kernel::matmul::{ActivationFormat, MatmulKernel},
    },
    data_type::DataType,
    tests::{
        assert::assert_parity,
        helpers::{create_context, for_each_non_cpu_backend},
        matmul::{
            QuantBuffers, QuantInput, production_quant_input, quant::run_quant_cpu_fp32_output, quant_tolerance,
            run_quant_cpu, run_quant_with,
        },
    },
};

const SCHEMES: [(u32, QuantizationMethod); 4] = [
    (4, QuantizationMethod::ScaleBias),
    (4, QuantizationMethod::ScaleZeroPoint),
    (8, QuantizationMethod::ScaleSymmetric),
    (8, QuantizationMethod::ScaleBias),
];

#[rstest]
#[test_attr(uzu_test)]
fn quant_matmul_bf16(
    #[values(1, 2, 3, 4, 5, 8, 16, 40, 64, 128)] m: u32,
    #[values((256, 64), (256, 72), (1024, 200))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        for group_size in [32, 64] {
            for (bits, method) in SCHEMES {
                let input = QuantInput::<bf16>::new(m, k, n, group_size, bits, method, 0);
                let expected = run_quant_cpu(&input);
                let (rel_tol, abs_tol) = quant_tolerance(ActivationFormat::Bf16, &expected);
                let mut buffers = QuantBuffers::<B, bf16>::allocate(&context, &input);
                let actual = run_quant_with::<B, bf16>(&context, &mut buffers, &input);
                let backend = std::any::type_name::<B>();
                let label = format!("{backend} m={m} k={k} n={n} gs={group_size} bits={bits} {method:?}");
                assert_parity(&label, &expected, &actual, rel_tol, abs_tol);
            }
        }
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn quant_matmul_u2_bf16(
    #[values(1, 2, 3, 4)] m: u32,
    #[values((1024, 200), (4096, 96))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        // Checkpoints store 2-bit weights with scale and bias, read by the GEMV.
        for group_size in [128, k] {
            let mut input =
                QuantInput::<bf16>::new(m, k, n, group_size, 2, QuantizationMethod::ScaleBias, 0).with_group_output();
            // Biases large enough that a dropped or misgrouped bias exceeds the tolerance.
            input.biases =
                input.biases.map(|biases| biases.into_iter().map(|bias| bias * bf16::from_f32(20.0)).collect());
            let expected = run_quant_cpu(&input);
            let (rel_tol, abs_tol) = quant_tolerance(ActivationFormat::Bf16, &expected);
            let mut buffers = QuantBuffers::<B, bf16>::allocate(&context, &input);
            let actual = run_quant_with::<B, bf16>(&context, &mut buffers, &input);
            let backend = std::any::type_name::<B>();
            let label = format!("{backend} m={m} k={k} n={n} gs={group_size} bits=2");
            assert_parity(&label, &expected, &actual, rel_tol, abs_tol);
        }
    });
}

#[rstest]
#[test_attr(uzu_test)]
fn quant_matmul_a8_bf16(
    #[values(1, 3, 5, 8, 16, 24, 40, 64, 128)] m: u32,
    #[values((256, 64), (256, 72), (1024, 200), (6144, 64))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    for_each_non_cpu_backend!(|B| quant_matmul_a8_bf16_impl::<B>(m, k, n, &[32, 64], &SCHEMES));
}

// From 8 rows Metal picks bf16 activations for these 2-bit shapes and has no kernel for them.
#[rstest]
#[test_attr(uzu_test)]
fn quant_matmul_a8_u2_bf16(
    #[values(1, 3)] m: u32,
    #[values((1024, 200), (4096, 96))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    for_each_non_cpu_backend!(|B| quant_matmul_a8_bf16_impl::<B>(
        m,
        k,
        n,
        &[128],
        &[(2, QuantizationMethod::ScaleBias)]
    ));
}

#[rstest]
#[test_attr(uzu_test)]
fn quant_matmul_a8_narrow_bf16(
    #[values(12, 16, 32)] m: u32,
    #[values((4096, 5120), (5120, 6144), (17408, 5120))] k_n: (u32, u32),
) {
    let (k, n) = k_n;
    for_each_non_cpu_backend!(|B| quant_matmul_a8_bf16_impl::<B>(m, k, n, &[32, 64], &SCHEMES));
}

#[cfg(backend = "metal")]
#[rstest]
#[test_attr(uzu_test)]
#[case::w4_g64_split_k(32, 8192, 256, 64, 4, QuantizationMethod::ScaleSymmetric)]
#[case::w2_g128_direct_tail(67, 256, 96, 128, 2, QuantizationMethod::ScaleBias)]
#[case::w8_g64_stage(64, 256, 512, 64, 8, QuantizationMethod::ScaleSymmetric)]
fn quant_matmul_a8_rht_bias_bf16(
    #[case] m: u32,
    #[case] k: u32,
    #[case] n: u32,
    #[case] group_size: u32,
    #[case] bits: u32,
    #[case] method: QuantizationMethod,
) {
    use crate::backends::metal::Metal;

    let context = create_context::<Metal>();
    let matmul = <<Metal as Backend>::Kernels as Kernels<Metal>>::MatmulKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .expect("MatmulKernel");
    let input = QuantInput::<bf16>::new(m, k, n, group_size, bits, method, 0).with_group_output().with_output_rht(true);
    let (input, format, mut buffers) = production_quant_input::<Metal, bf16>(&context, &matmul, input);
    let expected = run_quant_cpu_fp32_output(&input);
    let actual = run_quant_with::<Metal, bf16>(&context, &mut buffers, &input);
    let (rel_tol, abs_tol) = quant_tolerance(format, &expected);
    assert_parity("A8 biased output RHT", &expected, &actual, rel_tol, abs_tol);
}

fn quant_matmul_a8_bf16_impl<B: Backend>(
    m: u32,
    k: u32,
    n: u32,
    group_sizes: &[u32],
    schemes: &[(u32, QuantizationMethod)],
) {
    let context = create_context::<B>();
    let matmul = <<B as Backend>::Kernels as Kernels<B>>::MatmulKernel::new(
        &context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .expect("MatmulKernel");
    for &group_size in group_sizes {
        for &(bits, method) in schemes {
            let input = QuantInput::<bf16>::new(m, k, n, group_size, bits, method, 0).with_group_output();
            let input = if n.is_multiple_of(32) && method != QuantizationMethod::ScaleSymmetric {
                input.with_output_rht(method == QuantizationMethod::ScaleZeroPoint)
            } else {
                input
            };
            let (input, format, mut buffers) = production_quant_input::<B, bf16>(&context, &matmul, input);
            let expected = if B::NAME == "metal" && input.output_rht_factors.is_some() {
                run_quant_cpu_fp32_output(&input)
            } else {
                run_quant_cpu(&input)
            };
            let (rel_tol, abs_tol) = quant_tolerance(format, &expected);
            let actual = run_quant_with::<B, bf16>(&context, &mut buffers, &input);
            let backend = std::any::type_name::<B>();
            let label = format!("{format:?} {backend} m={m} k={k} n={n} gs={group_size} bits={bits} {method:?}");
            assert_parity(&label, &expected, &actual, rel_tol, abs_tol);
        }
    }
}
