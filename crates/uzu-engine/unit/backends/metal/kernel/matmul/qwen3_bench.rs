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
        metal::Metal,
    },
    data_type::DataTypeRepr,
    tests::{
        cold_pool::ColdPool,
        matmul::{QuantBuffers, QuantInput, iter_encode_loop, quant_arguments, qwen3_layer_shapes},
        util::type_short_name,
    },
};

fn bench_qwen3_layers_typed<T: DataTypeRepr + Float>(
    c: &mut Criterion,
    label: &str,
    group_size: u32,
    bits: u32,
    quant_method: QuantizationMethod,
) {
    let context = &LazyCell::new(crate::tests::util::shared_metal_context);
    let mut group = c.benchmark_group(format!("{}/Kernel/Qwen3Layers/{}", type_short_name::<Metal>(), label));
    for (layer, shape) in qwen3_layer_shapes(bits) {
        let (m, k, n) = (shape.m, shape.k, shape.n);
        let input = LazyCell::new(|| QuantInput::<T>::new(m, k, n, group_size, bits, quant_method, 42));
        let mut buffers = LazyCell::new(|| {
            ColdPool::new(input.weight_buffer_bytes(), || QuantBuffers::<Metal, T>::allocate(context, &input))
        });
        let matmul = LazyCell::new(|| {
            <<Metal as Backend>::Kernels as Kernels<Metal>>::MatmulKernel::new(
                context,
                T::data_type(),
                T::data_type(),
                T::data_type(),
            )
            .unwrap()
        });

        group.throughput(Throughput::Elements(u64::from(m) * u64::from(n) * u64::from(k)));
        group.bench_function(BenchmarkId::from_parameter(format!("{layer}_{shape}")), |b| {
            let buffers = LazyCell::force_mut(&mut buffers);
            buffers.prepare();
            iter_encode_loop::<Metal, _>(context, b, |command_buffer| {
                matmul.encode(quant_arguments(buffers.next_mut(), &input), command_buffer).expect("encode qwen3 layer");
            });
        });
    }
}

#[uzu_bench]
fn bench_qwen3_layers(mut c: Criterion) {
    bench_qwen3_layers_typed::<bf16>(&mut c, "ScaleBias_BF16_gs64_4b", 64, 4, QuantizationMethod::ScaleBias);
    bench_qwen3_layers_typed::<bf16>(&mut c, "ZP_BF16_gs64_4b", 64, 4, QuantizationMethod::ScaleZeroPoint);
}
