use std::cell::LazyCell;

use criterion::{BenchmarkId, Criterion, Throughput};
use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend,
            gpu_types::quantization_method::QuantizationMethod,
            kernel::{Kernels, matmul::MatmulKernel},
        },
        metal::{Metal, kernel::matmul::gemm::GemmEngine},
    },
    data_type::DataTypeRepr,
    tests::{
        matmul::{QuantBuffers, QuantInput, bench_quant_gemm_shapes, iter_encode_loop, quant_arguments},
        util::type_short_name,
    },
};

fn bench_unified_quant_typed<T: DataTypeRepr + Float>(
    c: &mut Criterion,
    label: &str,
    group_size: u32,
    bits: u32,
    quant_method: QuantizationMethod,
) {
    let context = &crate::tests::util::shared_metal_context();
    let engines: &[(&str, GemmEngine)] = if context.supports_mxu {
        &[("Simdgroup", GemmEngine::Simdgroup), ("Mxu", GemmEngine::Mxu)]
    } else {
        &[("Simdgroup", GemmEngine::Simdgroup)]
    };

    for shape in bench_quant_gemm_shapes(bits) {
        let (m, k, n) = (shape.m, shape.k, shape.n);
        let mut fixture = LazyCell::new(|| {
            let input = QuantInput::<T>::new(m, k, n, group_size, bits, quant_method, 42);
            let buffers = QuantBuffers::<Metal, T>::allocate(context, &input);
            let matmul = <<Metal as Backend>::Kernels as Kernels<Metal>>::MatmulKernel::new(
                context,
                T::data_type(),
                T::data_type(),
                T::data_type(),
            )
            .unwrap();

            (input, buffers, matmul)
        });
        for &(path_label, engine) in engines {
            let mut group = c.benchmark_group(format!(
                "{}/Kernel/UnifiedQuantizedGemm/{}/{}",
                type_short_name::<Metal>(),
                path_label,
                label
            ));
            group.throughput(Throughput::Elements(u64::from(m) * u64::from(n) * u64::from(k)));
            group.bench_function(BenchmarkId::from_parameter(shape.to_string()), |b| {
                let (input, buffers, matmul) = LazyCell::force_mut(&mut fixture);
                iter_encode_loop::<Metal, _>(context, b, |command_buffer| {
                    matmul
                        .encode_with_gemm_engine(quant_arguments(buffers, input), engine, command_buffer)
                        .expect("encode unified quant matmul");
                });
            });
            drop(group);
        }
    }
}

#[uzu_bench]
fn bench_unified_quantized_gemm(mut c: Criterion) {
    bench_unified_quant_typed::<bf16>(&mut c, "ScaleBias_BF16_gs64", 64, 4, QuantizationMethod::ScaleBias);
    bench_unified_quant_typed::<bf16>(&mut c, "ZP_BF16_gs64", 64, 4, QuantizationMethod::ScaleZeroPoint);
}
