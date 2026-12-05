use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBuffer, Context, Kernels,
        gpu_types::activation_transform::ActivationTransformOp,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel,
        },
    },
    data_type::DataType,
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

const ROWS: usize = 3;
const STREAM_COUNT: usize = 4;
const MODEL_DIM: usize = 40;
const LOW_RANK_DIM: usize = 24;
const EPSILON: f32 = 2e-2;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn values(
    count: usize,
    seed: usize,
) -> Vec<bf16> {
    (0..count).map(|index| bf16::from_f32(((index * 37 + seed * 11) % 97) as f32 * 0.04 - 1.9)).collect()
}

fn run<B: Backend>(
    context: &B::Context,
    encode: impl FnOnce(&mut <B::CommandBuffer as CommandBuffer>::Encoding),
) {
    let mut command_buffer = context.create_command_buffer(None, None).expect("Failed to create command buffer");
    encode(&mut command_buffer);
    submit_command_buffer(command_buffer);
}

#[uzu_test]
fn test_gated_residual_expand_bf16() {
    let input = values(ROWS * MODEL_DIM, 0);
    let expected: Vec<bf16> = (0..ROWS * STREAM_COUNT * MODEL_DIM)
        .map(|position| input[(position / (STREAM_COUNT * MODEL_DIM)) * MODEL_DIM + position % MODEL_DIM])
        .collect();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel = <<B as Backend>::Kernels as Kernels>::GatedResidualExpandKernel::new(&context, DataType::BF16)
            .expect("Failed to create GatedResidualExpandKernel");
        let input_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
        let mut output_buffer = create_buffer::<B, bf16>(&context, expected.len());
        run::<B>(&context, |command_buffer| {
            kernel.encode(
                &input_buffer,
                &mut output_buffer,
                MODEL_DIM as u32,
                STREAM_COUNT as u32,
                expected.len() as u32,
                command_buffer,
            )
        });
        let actual = buffer_to_vec::<B, bf16>(&context, &output_buffer);
        assert_eq!(actual, expected);
    });
}

#[uzu_test]
fn test_gated_residual_low_rank_activation_bf16() {
    let input = values(ROWS * LOW_RANK_DIM, 6);
    let expected: Vec<bf16> = input
        .iter()
        .map(|value| {
            let x = value.to_f32() / STREAM_COUNT as f32;
            bf16::from_f32(x * sigmoid(x))
        })
        .collect();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel = <<B as Backend>::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(
            &context,
            DataType::BF16,
            ActivationTransformOp::InputRht,
            0,
            false,
            0,
            false,
        )
        .expect("Failed to create GatedResidualLowRankActivationKernel");
        let mut values_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
        run::<B>(&context, |command_buffer| {
            kernel.encode(
                &mut values_buffer,
                None::<&<B as Backend>::GlobalGpuBuffer>,
                None,
                None::<&mut <B as Backend>::GlobalGpuBuffer>,
                None::<&mut <B as Backend>::GlobalGpuBuffer>,
                None::<&mut <B as Backend>::GlobalGpuBuffer>,
                None::<&<B as Backend>::GlobalGpuBuffer>,
                STREAM_COUNT as u32,
                LOW_RANK_DIM as u32,
                input.len() as u32,
                command_buffer,
            )
        });
        let actual = buffer_to_vec::<B, bf16>(&context, &values_buffer);
        assert_eq_float(&expected, &actual, EPSILON, std::any::type_name::<B>());
    });
}

/// The fused activation (summing three split-K partials, then writing the up projection's H32-rotated int8 input)
/// equals the plain activation followed by the up projection's ActivationTransform, bit for bit.
#[cfg(backend = "metal")]
#[uzu_test]
fn test_gated_residual_low_rank_activation_fused() {
    use crate::backends::{
        common::kernel::{ActivationFormat, ActivationQuantization, ActivationTransform, matmul::Int8CodeLayout},
        metal::Metal as B,
    };
    type Buffer = <B as Backend>::GlobalGpuBuffer;
    let context = create_context::<B>();
    let (dim, partitions) = (256, 3);
    let length = ROWS * dim;
    let partials: Vec<f32> = values(partitions * length, 5).iter().map(|value| value.to_f32()).collect();
    let down: Vec<bf16> =
        (0..length).map(|i| bf16::from_f32((0..partitions).map(|p| partials[p * length + i]).sum())).collect();
    let signs: Vec<i32> = (0..dim).map(|index| 1 - 2 * ((index * 7) % 5 / 3) as i32).collect();
    let (partials, signs) =
        (create_buffer_with_data::<B, f32>(&context, &partials), create_buffer_with_data::<B, i32>(&context, &signs));
    let int8_buffers = || {
        (
            create_buffer::<B, i8>(&context, length),
            create_buffer::<B, f32>(&context, length / 128),
            create_buffer::<B, i32>(&context, length / 64),
        )
    };
    let (mut activated, mut unread) =
        (create_buffer_with_data::<B, bf16>(&context, &down), create_buffer::<B, bf16>(&context, length));
    let ((mut codes, mut scales, mut sums), (mut fused_codes, mut fused_scales, mut fused_sums)) =
        (int8_buffers(), int8_buffers());
    let kernel = |ops, hadamard_size, sums_partials| {
        <<B as Backend>::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(
            &context,
            DataType::BF16,
            ops,
            hadamard_size,
            true,
            64,
            sums_partials,
        )
        .unwrap()
    };
    run::<B>(&context, |command_buffer| {
        kernel(ActivationTransformOp::QuantizeWithGroupSums, 32, true).encode(
            &mut unread,
            Some(&partials),
            Some(partitions as u32),
            Some(&mut fused_codes),
            Some(&mut fused_scales),
            Some(&mut fused_sums),
            Some(&signs),
            STREAM_COUNT as u32,
            dim as u32,
            length as u32,
            command_buffer,
        );
        kernel(ActivationTransformOp::InputRht, 0, false).encode(
            &mut activated,
            None::<&Buffer>,
            None,
            None::<&mut Buffer>,
            None::<&mut Buffer>,
            None::<&mut Buffer>,
            None::<&Buffer>,
            STREAM_COUNT as u32,
            dim as u32,
            length as u32,
            command_buffer,
        );
        let int8 = ActivationFormat::Int8(
            ActivationQuantization::new(128, 64, true, Int8CodeLayout::GroupedByNibble).unwrap(),
        );
        ActivationTransform::<B>::quantize(&context, DataType::BF16, 32, int8).unwrap().encode_quantize(
            &activated,
            &mut codes,
            &mut scales,
            Some(&mut sums),
            Some(&signs),
            ROWS as u32,
            dim as u32,
            command_buffer,
        );
    });
    assert_eq!(buffer_to_vec::<B, i8>(&context, &fused_codes), buffer_to_vec::<B, i8>(&context, &codes));
    assert_eq!(buffer_to_vec::<B, f32>(&context, &fused_scales), buffer_to_vec::<B, f32>(&context, &scales));
    assert_eq!(buffer_to_vec::<B, i32>(&context, &fused_sums), buffer_to_vec::<B, i32>(&context, &sums));
}

fn test_mix(
    model_dim: usize,
    hadamard_size: usize,
) {
    let streams = values(ROWS * STREAM_COUNT * model_dim, 1);
    let logits = values(ROWS * STREAM_COUNT * model_dim, 2);
    let signs =
        (hadamard_size != 0).then(|| [-1, -1, -1, 1, 1, 1, 1].into_iter().cycle().take(model_dim).collect::<Vec<_>>());
    let length = ROWS * model_dim - usize::from(hadamard_size == 0);
    let mixed: Vec<f32> = (0..length)
        .map(|position| {
            let (row, channel) = (position / model_dim, position % model_dim);
            let sum: f32 = (0..STREAM_COUNT)
                .map(|stream| {
                    let index = (row * STREAM_COUNT + stream) * model_dim + channel;
                    sigmoid(logits[index].to_f32()) * streams[index].to_f32()
                })
                .sum();
            sum / STREAM_COUNT as f32
        })
        .collect();
    let expected: Vec<bf16> = (0..mixed.len())
        .map(|position| {
            let Some(signs) = &signs else {
                return bf16::from_f32(mixed[position]);
            };
            let lane = position % hadamard_size;
            let start = position - lane;
            let sum = (0..hadamard_size)
                .map(|j| {
                    let parity = (lane & j).count_ones() as usize % 2;
                    mixed[start + j] * (signs[(start + j) % model_dim] * [1, -1][parity]) as f32
                })
                .sum::<f32>();
            bf16::from_f32(sum / (hadamard_size as f32).sqrt())
        })
        .collect();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel = <<B as Backend>::Kernels as Kernels>::GatedResidualMixKernel::new(
            &context,
            DataType::BF16,
            hadamard_size as u32,
        )
        .expect("Failed to create GatedResidualMixKernel");
        let streams_buffer = create_buffer_with_data::<B, bf16>(&context, &streams);
        let logits_buffer = create_buffer_with_data::<B, bf16>(&context, &logits);
        let signs_buffer = signs.as_ref().map(|signs| create_buffer_with_data::<B, i32>(&context, signs));
        let mut output_buffer = create_buffer::<B, bf16>(&context, expected.len());
        run::<B>(&context, |command_buffer| {
            kernel.encode(
                &streams_buffer,
                &logits_buffer,
                signs_buffer.as_ref(),
                &mut output_buffer,
                model_dim as u32,
                STREAM_COUNT as u32,
                expected.len() as u32,
                command_buffer,
            )
        });
        let actual = buffer_to_vec::<B, bf16>(&context, &output_buffer);
        let message = format!(
            "GatedResidualMix hadamard_size={hadamard_size} failed with backend={}",
            std::any::type_name::<B>()
        );
        assert_eq_float(&expected, &actual, EPSILON, &message);
    });
}

#[uzu_test]
fn test_gated_residual_update_bf16() {
    let streams = values(ROWS * STREAM_COUNT * MODEL_DIM, 3);
    let injection_logits = values(ROWS * STREAM_COUNT, 4);
    let update = values(ROWS * MODEL_DIM, 5);
    let expected: Vec<bf16> = (0..ROWS * STREAM_COUNT * MODEL_DIM)
        .map(|position| {
            let row_stream = position / MODEL_DIM;
            let (row, channel) = (row_stream / STREAM_COUNT, position % MODEL_DIM);
            let weight = 2.0 * sigmoid(injection_logits[row_stream].to_f32() / STREAM_COUNT as f32);
            bf16::from_f32(streams[position].to_f32() + weight * update[row * MODEL_DIM + channel].to_f32())
        })
        .collect();

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let kernel = <<B as Backend>::Kernels as Kernels>::GatedResidualUpdateKernel::new(&context, DataType::BF16)
            .expect("Failed to create GatedResidualUpdateKernel");
        let streams_buffer = create_buffer_with_data::<B, bf16>(&context, &streams);
        let injection_buffer = create_buffer_with_data::<B, bf16>(&context, &injection_logits);
        let update_buffer = create_buffer_with_data::<B, bf16>(&context, &update);
        let mut output_buffer = create_buffer::<B, bf16>(&context, expected.len());
        run::<B>(&context, |command_buffer| {
            kernel.encode(
                &streams_buffer,
                &injection_buffer,
                &update_buffer,
                &mut output_buffer,
                MODEL_DIM as u32,
                STREAM_COUNT as u32,
                expected.len() as u32,
                command_buffer,
            )
        });
        let actual = buffer_to_vec::<B, bf16>(&context, &output_buffer);
        assert_eq_float(&expected, &actual, EPSILON, std::any::type_name::<B>());
    });
}

#[uzu_test]
fn test_gated_residual_mix_bf16() {
    test_mix(MODEL_DIM, 0);
    test_mix(96, 32);
    test_mix(384, 128);
}
