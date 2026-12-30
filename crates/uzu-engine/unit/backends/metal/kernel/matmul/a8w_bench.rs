use std::{cell::LazyCell, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput};
use half::bf16;
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBuffer, CommandBufferEncoding,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, quantization::QuantizationMode,
                quantization_method::QuantizationMethod,
            },
            kernel::{
                ActivationFormat, ActivationQuantization, ActivationTransform, Kernels,
                activation_transform::ACTIVATION_SCALE_GROUP_SIZE,
                matmul::{
                    AffineOffset, AffineQuantization, Int8CodeLayout, MatmulA, MatmulArguments, MatmulB, MatmulDOps,
                    MatmulKernel, MatmulOutput, QuantParams, QuantParamsLayout,
                },
            },
        },
        metal::{Metal, context::MetalContext, gpu_types::gemm::GemmBLayout, kernel::matmul::gemm::GemmEngine},
    },
    data_type::DataType,
    tests::{
        helpers::{create_buffer, create_buffer_with_data, create_sign_buffer},
        matmul::{QuantInput, iter_encode_loop_named, qwen3_layer_shapes, transpose_metadata},
        util::{shared_metal_context, type_short_name},
    },
};

type MetalMatmul = <<Metal as Backend>::Kernels as Kernels<Metal>>::MatmulKernel;

#[derive(Clone, Copy)]
enum BenchPath {
    A8GemmMxu,
    Bf16GemmMxu,
    Bf16Routed,
}

impl BenchPath {
    fn label(self) -> &'static str {
        match self {
            BenchPath::A8GemmMxu => "a8_gemm_mxu",
            BenchPath::Bf16GemmMxu => "abf16_gemm_mxu",
            BenchPath::Bf16Routed => "abf16_routed",
        }
    }
}

struct BenchmarkData {
    unsigned_weights: <Metal as Backend>::GlobalGpuBuffer,
    a8_weights: <Metal as Backend>::GlobalGpuBuffer,
    weight_scales: <Metal as Backend>::GlobalGpuBuffer,
    /// The `[G, N]` scale plane the A8 MXU route reads.
    group_major_weight_scales: <Metal as Backend>::GlobalGpuBuffer,
    activations: <Metal as Backend>::GlobalGpuBuffer,
    rht_factors: <Metal as Backend>::GlobalGpuBuffer,
    a_working: <Metal as Backend>::GlobalGpuBuffer,
    a_int8: <Metal as Backend>::GlobalGpuBuffer,
    a_scales: <Metal as Backend>::GlobalGpuBuffer,
    m: u32,
    k: u32,
    n: u32,
    group_size: u32,
    mode: QuantizationMode,
}

impl BenchmarkData {
    fn new(
        context: &MetalContext,
        m: u32,
        k: u32,
        n: u32,
        bits: u32,
        group_size: u32,
        seed: u64,
    ) -> Self {
        let input = QuantInput::<bf16>::new(m, k, n, group_size, bits, QuantizationMethod::ScaleSymmetric, seed);
        let input = input.with_prepared_a(ACTIVATION_SCALE_GROUP_SIZE, None);

        let unsigned_weights = create_buffer_with_data::<Metal, u32>(context, &input.w_packed);
        let a8_weights = input.weights_for_upload();
        let a8_weights = create_buffer_with_data::<Metal, u32>(context, &a8_weights);
        let weight_scales = create_buffer_with_data::<Metal, bf16>(context, &input.scales);
        let mut group_major_weight_scales = input.scales.clone();
        transpose_metadata(bytemuck::cast_slice_mut(&mut group_major_weight_scales), n, k.div_ceil(group_size), 16);
        let group_major_weight_scales = create_buffer_with_data::<Metal, bf16>(context, &group_major_weight_scales);
        let activations = create_buffer_with_data::<Metal, bf16>(context, &input.x);
        let rht: Vec<i32> = (0..k)
            .map(|index| {
                if index % 3 == 0 {
                    -1
                } else {
                    1
                }
            })
            .collect();
        let rht_factors = create_sign_buffer::<Metal>(context, &rht);

        let groups = k / group_size;
        Self {
            unsigned_weights,
            a8_weights,
            weight_scales,
            group_major_weight_scales,
            activations,
            rht_factors,
            a_working: create_buffer::<Metal, bf16>(context, (m * k) as usize),
            a_int8: create_buffer::<Metal, i8>(context, (m * k) as usize),
            a_scales: create_buffer::<Metal, f32>(context, (m * groups) as usize),
            m,
            k,
            n,
            group_size,
            mode: if bits == 4 {
                QuantizationMode::U4
            } else {
                QuantizationMode::U8
            },
        }
    }

    fn bf16_arguments<'a, D: BufferMut<Metal>>(
        &'a self,
        output: D,
    ) -> MatmulArguments<
        'a,
        Metal,
        &'a <Metal as Backend>::GlobalGpuBuffer,
        &'a <Metal as Backend>::GlobalGpuBuffer,
        D,
        &'a <Metal as Backend>::GlobalGpuBuffer,
    > {
        MatmulArguments {
            a: MatmulA::full_precision(&self.a_working),
            b: MatmulB::Affine {
                codes: &self.unsigned_weights,
                quantization: AffineQuantization {
                    scales: &self.weight_scales,
                    offset: AffineOffset::Symmetric,
                    params: QuantParams::new(QuantParamsLayout::OutputGroup, self.n, self.k.div_ceil(self.group_size)),
                    mode: self.mode,
                    group_size: self.group_size,
                    signed_codes: false,
                },
                weights_layout: GemmBLayout::RowMajor,
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput::new(output, MatmulDOps::none()),
            gather: None,
            m: self.m,
            n: self.n,
            k: self.k,
        }
    }
}

fn encode_step(
    path: BenchPath,
    data: &mut BenchmarkData,
    output: impl BufferMut<Metal>,
    prepare: &ActivationTransform<Metal>,
    hadamard: &ActivationTransform<Metal>,
    matmul: &MetalMatmul,
    command_buffer: &mut <<Metal as Backend>::CommandBuffer as CommandBuffer<Metal>>::Encoding,
) {
    match path {
        BenchPath::A8GemmMxu => {
            let ActivationFormat::Int8(quantization) = prepare.format() else {
                unreachable!("A8 benchmark requires Int8 activation preparation")
            };
            prepare.encode_quantize(
                &data.activations,
                &mut data.a_int8,
                &mut data.a_scales,
                None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                Some(&data.rht_factors),
                data.m,
                data.k,
                command_buffer,
            );
            let args = MatmulArguments::<
                Metal,
                _,
                &<Metal as Backend>::GlobalGpuBuffer,
                _,
                &<Metal as Backend>::GlobalGpuBuffer,
            > {
                a: MatmulA::Int8Symmetric {
                    values: &data.a_int8,
                    scales: &data.a_scales,
                    group_sums: None,
                    quantization,
                },
                b: MatmulB::Affine {
                    codes: &data.a8_weights,
                    quantization: AffineQuantization {
                        scales: &data.group_major_weight_scales,
                        offset: AffineOffset::Symmetric,
                        params: QuantParams::new(
                            QuantParamsLayout::GroupOutput,
                            data.n,
                            data.k.div_ceil(data.group_size),
                        ),
                        mode: data.mode,
                        group_size: data.group_size,
                        signed_codes: !matches!(data.mode, QuantizationMode::U4),
                    },
                    weights_layout: GemmBLayout::RowMajor,
                },
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(output, MatmulDOps::none()),
                gather: None,
                m: data.m,
                n: data.n,
                k: data.k,
            };
            matmul.encode_with_gemm_engine(args, GemmEngine::Mxu, command_buffer).expect("a8 gemm mxu encode");
        },
        BenchPath::Bf16GemmMxu => {
            command_buffer.encode_copy(&data.activations, &mut data.a_working);
            hadamard.encode_fp_in_place(
                &mut data.a_working,
                Some(&data.rht_factors),
                None,
                data.m,
                data.k,
                command_buffer,
            );
            let args = data.bf16_arguments(output);
            matmul.encode_with_gemm_engine(args, GemmEngine::Mxu, command_buffer).expect("bf16 gemm mxu encode");
        },
        BenchPath::Bf16Routed => {
            command_buffer.encode_copy(&data.activations, &mut data.a_working);
            hadamard.encode_fp_in_place(
                &mut data.a_working,
                Some(&data.rht_factors),
                None,
                data.m,
                data.k,
                command_buffer,
            );
            let args = data.bf16_arguments(output);
            matmul.encode(args, command_buffer).expect("routed bf16 matmul encode");
        },
    }
}

#[uzu_bench]
fn bench_a8w(mut c: Criterion) {
    let context = &shared_metal_context();
    if !context.supports_mxu {
        return;
    }
    let bits = 8;
    let kernels = LazyCell::new(|| {
        let hadamard =
            ActivationTransform::<Metal>::input_rht(context, DataType::BF16, HADAMARD_TRANSFORM_BLOCK_SIZE, true)
                .expect("hadamard kernel");

        let prepare = ActivationTransform::<Metal>::quantize(
            context,
            DataType::BF16,
            HADAMARD_TRANSFORM_BLOCK_SIZE,
            ActivationFormat::Int8(
                ActivationQuantization::new(
                    128,
                    128,
                    false,
                    Int8CodeLayout::for_right_bits(bits).expect("W8 benchmark"),
                )
                .expect("supported activation quantization"),
            ),
        )
        .expect("prepare kernel");
        let matmul = <MetalMatmul as MatmulKernel<Metal>>::new(context, DataType::BF16, DataType::BF16, DataType::BF16)
            .expect("matmul kernel");
        (prepare, hadamard, matmul)
    });
    let mut group = c.benchmark_group(format!("{}/Kernel/A8W/w{bits}", type_short_name::<Metal>()));
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(100));
    group.measurement_time(Duration::from_millis(800));

    for (layer, shape) in qwen3_layer_shapes(bits) {
        let (m, k, n) = (shape.m, shape.k, shape.n);
        let mut buffers = LazyCell::new(|| {
            let data = BenchmarkData::new(
                context,
                m,
                k,
                n,
                bits,
                HADAMARD_TRANSFORM_BLOCK_SIZE,
                0xA8_00 ^ u64::from(bits) ^ k as u64 ^ n as u64,
            );
            let output = create_buffer::<Metal, bf16>(context, (m * n) as usize);

            (data, output)
        });
        let shape_label = format!("{layer}_m{m}_k{k}_n{n}");

        let paths = [BenchPath::A8GemmMxu, BenchPath::Bf16GemmMxu, BenchPath::Bf16Routed];

        group.throughput(Throughput::Elements(u64::from(m) * u64::from(k) * u64::from(n)));
        for path in paths {
            group.bench_function(BenchmarkId::new(path.label(), &shape_label), |bench| {
                let (data, output) = LazyCell::force_mut(&mut buffers);
                let (prepare, hadamard, matmul) = &*kernels;
                let benchmark_path =
                    format!("{}/Kernel/A8W/w{bits}/{}/{shape_label}", type_short_name::<Metal>(), path.label());
                iter_encode_loop_named::<Metal, _>(context, bench, &benchmark_path, |command_buffer| {
                    encode_step(path, data, &mut *output, prepare, hadamard, matmul, command_buffer);
                });
            });
        }
    }
    group.finish();
}
