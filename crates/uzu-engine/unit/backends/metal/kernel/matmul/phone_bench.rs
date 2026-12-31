//! GPU time of one Nanbeige layer's matrices (3072 wide): plain 2 bits (Dash) and every trellis rate.
use std::iter::repeat_with;

use futures::executor::block_on;
use half::{bf16, f16};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBuffer, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context,
            gpu_types::{gemm::GemmDTransform, quantization_method::QuantizationMethod},
            kernel::matmul::{
                ActivationFormat, MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulKernel,
                MatmulOutput, MatmulShape, TailBitingEncoding, TrellisEncoding, WeightFormat,
            },
        },
        metal::{Metal, context::MetalContext, kernel::matmul::MatmulMetalKernel},
    },
    data_type::DataType,
    tests::{
        cold_pool::ColdPool,
        helpers::{create_buffer, create_buffer_with_data},
        matmul::{QuantInput, production_quant_input, quant_arguments},
        util::shared_metal_context,
    },
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;

const MATRICES: [(&str, u32, u32); 4] =
    [("q", 3072, 6144), ("o", 6144, 3072), ("gate_up", 3072, 21504), ("down", 10752, 3072)];
const TRELLIS_RATES: [f32; 7] = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0];
const SAMPLES: usize = 9;

fn median_gpu_ms(
    context: &MetalContext,
    repeats: u32,
    mut encode: impl FnMut(&mut <<Metal as Backend>::CommandBuffer as CommandBuffer<Metal>>::Encoding),
) -> f64 {
    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut command_buffer = context.create_command_buffer(Some("phone"), None).unwrap();
            for _ in 0..repeats {
                encode(&mut command_buffer);
            }
            let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
            completed.gpu_execution_time().unwrap().as_secs_f64() * 1e3 / f64::from(repeats)
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[SAMPLES / 2]
}

/// Plain 2-bit weights with one scale and one bias per row.
fn dash_gpu_ms(
    context: &MetalContext,
    kernel: &MatmulMetalKernel,
    (m, k, n): (u32, u32, u32),
    repeats: u32,
) -> f64 {
    let mut pool = ColdPool::new((n * k / 4) as usize, || {
        let input = QuantInput::<bf16>::new(m, k, n, 128, 2, QuantizationMethod::ScaleBias, 42)
            .with_group_output()
            .with_one_group_per_row();
        production_quant_input::<Metal, bf16>(context, kernel, input)
    });
    pool.prepare();
    median_gpu_ms(context, repeats, |command_buffer| {
        let (input, _, buffers) = pool.next_mut();
        kernel.encode(quant_arguments(buffers, input), command_buffer).unwrap();
    })
}

fn trellis_gpu_ms(
    context: &MetalContext,
    kernel: &MatmulMetalKernel,
    bits: f32,
    (m, k, n): (u32, u32, u32),
    repeats: u32,
) -> f64 {
    let trellis = TailBitingEncoding::joined(bits, 0.033).unwrap();
    let encoding = TrellisEncoding::TailBiting(trellis);
    let words = trellis.layout.code_words(n, k) as usize;
    let mut rng = SmallRng::seed_from_u64(42);
    let mut pool = ColdPool::new(words * size_of::<u32>(), || {
        let codes: Vec<u32> = repeat_with(|| rng.random()).take(words).collect();
        let row_scales = vec![f16::from_f32(0.02); n as usize];
        (
            create_buffer_with_data::<Metal, _>(context, &codes),
            create_buffer_with_data::<Metal, _>(context, &row_scales),
        )
    });
    pool.prepare();

    let shape = MatmulShape {
        m,
        n,
        k,
        a: ActivationFormat::Bf16,
        b: WeightFormat::Trellis(encoding.layout()),
        b_transpose: true,
        b_leading_dimension: None,
        gathered: false,
        d_transform: GemmDTransform::empty(),
    };
    let values: Vec<i8> = (0..m * k).map(|i| (i % 13) as i8 - 6).collect();
    let prepared = kernel.activation_preparation(&shape, Default::default(), context);
    let input: MatmulA<Buffer> = match kernel.select_activation_format(&shape, Default::default(), prepared, context) {
        ActivationFormat::Int8(quantization) => {
            let sums: Vec<i32> =
                values.chunks_exact(k as usize).map(|row| row.iter().copied().map(i32::from).sum()).collect();
            MatmulA::Int8Symmetric {
                values: create_buffer_with_data::<Metal, _>(context, &values),
                scales: create_buffer_with_data::<Metal, _>(context, &vec![0.1f32; m as usize]),
                group_sums: Some(create_buffer_with_data::<Metal, _>(context, &sums)),
                quantization,
            }
        },
        _ => {
            let values: Vec<bf16> = values.iter().map(|&value| bf16::from_f32(f32::from(value) * 0.1)).collect();
            MatmulA::full_precision(create_buffer_with_data::<Metal, _>(context, &values))
        },
    };
    let mut output = create_buffer::<Metal, bf16>(context, (m * n) as usize);

    median_gpu_ms(context, repeats, |command_buffer| {
        let (codes, row_scales) = &*pool.next_mut();
        let arguments = MatmulArguments {
            a: input.as_ref(),
            b: MatmulB::Trellis {
                codes,
                row_scales,
                encoding,
            },
            b_leading_dimension: None,
            b_transpose: true,
            output: MatmulOutput::new(&mut output, MatmulDOps::none()),
            gather: None::<MatmulGather<&Buffer>>,
            m,
            n,
            k,
        };
        kernel.encode(arguments, command_buffer).unwrap();
    })
}

#[uzu_test]
#[ignore]
fn phone_layer_gpu_time() {
    let context = shared_metal_context();
    let kernel = MatmulMetalKernel::new(&context, DataType::BF16, DataType::BF16, DataType::BF16).unwrap();
    for (m, repeats) in [(1, 300), (2, 200), (8, 100), (16, 100), (512, 10)] {
        let print = |format: String, times: [f64; 4]| {
            let parts = MATRICES.iter().zip(times).map(|((name, ..), ms)| format!("{name} {ms:.4}"));
            println!(
                "m={m} {format} layer {:.4} ms: {}",
                times.iter().sum::<f64>(),
                parts.collect::<Vec<_>>().join(", ")
            );
        };
        print("dash".into(), MATRICES.map(|(_, k, n)| dash_gpu_ms(&context, &kernel, (m, k, n), repeats)));
        for bits in TRELLIS_RATES {
            print(
                format!("bits={bits}"),
                MATRICES.map(|(_, k, n)| trellis_gpu_ms(&context, &kernel, bits, (m, k, n), repeats)),
            );
        }
    }
}
