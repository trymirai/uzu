use std::cell::LazyCell;

use criterion::{BenchmarkId, Criterion, Throughput};
use half::{bf16, f16};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend,
            gpu_types::{gemm::GemmDTransform, trellis_open::OpenTrellisCodebook},
            kernel::matmul::{
                ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel,
                MatmulOutput, MatmulShape, OpenTrellisEncoding, OpenTrellisLayout, TailBitingEncoding, TrellisEncoding,
                WeightFormat,
            },
        },
        metal::{Metal, kernel::matmul::MatmulMetalKernel},
    },
    data_type::DataType,
    tests::{
        cold_pool::ColdPool,
        helpers::{create_buffer, create_buffer_with_data},
        matmul::{Shape, iter_encode_loop_named},
        util::shared_metal_context,
    },
};

const DENSE_SHAPES: [(u32, u32); 4] = [
    (2048, 4096),  // Attention gate
    (2048, 5120),  // Attention QKV
    (2048, 12288), // DeltaNet QKVZ
    (4096, 2048),  // Mixer output
];

#[uzu_bench]
fn bench_qwen4_s2(mut c: Criterion) {
    let context = LazyCell::new(shared_metal_context);
    const GROUP: &str = "Metal/Kernel/TailBiting/Qwen4S2";
    let mut group = c.benchmark_group(GROUP);
    let encoding = TailBitingEncoding::joined(5.0, 0.033_017_49).unwrap();
    let kernel =
        LazyCell::new(|| MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap());

    for (k, n) in DENSE_SHAPES {
        let words = encoding.layout.code_words(n, k) as usize;
        let mut rng = SmallRng::seed_from_u64(42);
        let mut weights = ColdPool::new(words * size_of::<u32>() + n as usize * size_of::<f16>(), || {
            let mut codes = vec![0u32; words];
            rng.fill(&mut codes[..]);
            let scales: Vec<_> = (0..n).map(|_| f16::from_f32(rng.random_range(0.01..0.05))).collect();
            (
                create_buffer_with_data::<Metal, _>(&context, &codes),
                create_buffer_with_data::<Metal, _>(&context, &scales),
            )
        });
        for m in [8, 1024] {
            let shape = Shape::new(m, k, n);
            let mut buffers = LazyCell::new(|| {
                let problem = MatmulShape {
                    m,
                    n,
                    k,
                    a: ActivationFormat::Bf16,
                    b: WeightFormat::Trellis(TrellisEncoding::TailBiting(encoding).layout()),
                    b_transpose: true,
                    b_leading_dimension: None,
                    gathered: false,
                    d_transform: GemmDTransform::empty(),
                };
                let layout = Default::default();
                let prepared = kernel.activation_preparation(&problem, layout, &context);
                let format = kernel.select_activation_format(&problem, layout, prepared, &context);
                let x: Vec<_> = (0..m * k).map(|i| (i % 13) as i8 - 6).collect();
                let input = if let ActivationFormat::Int8(quantization) = format {
                    let sums: Vec<i32> =
                        x.chunks_exact(k as usize).map(|row| row.iter().copied().map(i32::from).sum()).collect();
                    MatmulA::Int8Symmetric {
                        values: create_buffer_with_data::<Metal, _>(&context, &x),
                        scales: create_buffer_with_data::<Metal, _>(&context, &vec![0.1f32; m as usize]),
                        group_sums: Some(create_buffer_with_data::<Metal, _>(&context, &sums)),
                        quantization,
                    }
                } else {
                    let values: Vec<_> = x.iter().map(|&v| bf16::from_f32(f32::from(v) * 0.1)).collect();
                    MatmulA::full_precision(create_buffer_with_data::<Metal, _>(&context, &values))
                };
                let output = create_buffer::<Metal, bf16>(&context, (m * n) as usize);
                (input, output)
            });
            group.throughput(Throughput::Elements(u64::from(m) * u64::from(n) * u64::from(k)));
            let name = format!("{shape}_5bpw");
            group.bench_function(BenchmarkId::from_parameter(&name), |b| {
                let (input, output) = LazyCell::force_mut(&mut buffers);

                iter_encode_loop_named::<Metal, _>(&context, b, &format!("{GROUP}/{name}"), |cb| {
                    let (codes, scales) = &*weights.next_mut();
                    let args = MatmulArguments {
                        a: input.as_ref(),
                        b: MatmulB::Trellis {
                            codes,
                            row_scales: scales,
                            encoding: TrellisEncoding::TailBiting(encoding),
                        },
                        b_leading_dimension: None,
                        b_transpose: true,
                        output: MatmulOutput::new(&mut *output, MatmulDOps::none()),
                        gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                        m,
                        n,
                        k,
                    };
                    kernel.encode(args, cb).unwrap();
                });
            });
        }
    }
}

#[uzu_bench]
fn bench_qwen4_s1(mut c: Criterion) {
    const ENCODING: OpenTrellisEncoding = OpenTrellisEncoding {
        layout: OpenTrellisLayout {
            vector_width: 2,
            transition_bits: 10,
            restart_columns: None,
        },
        codebook: OpenTrellisCodebook {
            scale: 0.052_127_663,
            offsets: [-0.082_201_93, -0.077_723_004, -0.082_201_93, -0.077_723_004],
        },
    };
    let context = LazyCell::new(shared_metal_context);
    const GROUP: &str = "Metal/Kernel/Trellis/Qwen4S1";
    let mut group = c.benchmark_group(GROUP);
    let kernel =
        LazyCell::new(|| MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap());

    for (k, n) in DENSE_SHAPES {
        let bytes = (n * ENCODING.layout.code_row_bytes(k)) as usize;
        let mut rng = SmallRng::seed_from_u64(42);
        let mut weights = ColdPool::new(bytes + n as usize * size_of::<f32>(), || {
            let mut codes = vec![0u8; bytes];
            rng.fill(&mut codes[..]);
            let scales: Vec<f32> = (0..n).map(|_| rng.random_range(0.01..0.05)).collect();
            (
                create_buffer_with_data::<Metal, _>(&context, &codes),
                create_buffer_with_data::<Metal, _>(&context, &scales),
            )
        });
        for m in [8, 1024] {
            let shape = Shape::new(m, k, n);
            let mut buffers = LazyCell::new(|| {
                let x: Vec<_> = (0..m * k).map(|i| (i % 13) as i8 - 6).collect();
                let sums: Vec<f32> = x
                    .chunks_exact(k as usize)
                    .flat_map(|row| (0..4).map(|i| row[i..].iter().step_by(4).map(|&x| f32::from(x)).sum::<f32>()))
                    .collect();
                let input = create_buffer_with_data::<Metal, _>(&context, &x);
                let sums = create_buffer_with_data::<Metal, _>(&context, &sums);
                let scales = create_buffer_with_data::<Metal, _>(&context, &vec![0.1f32; m as usize]);
                let output = create_buffer::<Metal, bf16>(&context, (m * n) as usize);
                (input, sums, scales, output)
            });
            group.throughput(Throughput::Elements(u64::from(m) * u64::from(n) * u64::from(k)));
            let name = format!("{shape}_5bpw");
            group.bench_function(BenchmarkId::from_parameter(&name), |b| {
                let (input, sums, scales, output) = LazyCell::force_mut(&mut buffers);

                iter_encode_loop_named::<Metal, _>(&context, b, &format!("{GROUP}/{name}"), |cb| {
                    let (codes, row_scales) = &*weights.next_mut();
                    let args = MatmulArguments {
                        a: MatmulA::OpenTrellis {
                            values: &*input,
                            column_group_sums: &*sums,
                            scales: &*scales,
                        },
                        b: MatmulB::Trellis {
                            codes,
                            row_scales,
                            encoding: TrellisEncoding::Open(ENCODING),
                        },
                        b_leading_dimension: None,
                        b_transpose: true,
                        output: MatmulOutput::new(&mut *output, MatmulDOps::none()),
                        gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                        m,
                        n,
                        k,
                    };
                    kernel.encode(args, cb).unwrap();
                });
            });
        }
    }
}
