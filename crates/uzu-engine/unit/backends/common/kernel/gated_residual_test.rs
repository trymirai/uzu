use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBuffer, Context, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel, NormalizationKernel,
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
        let kernel =
            <<B as Backend>::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(&context, DataType::BF16)
                .expect("Failed to create GatedResidualLowRankActivationKernel");
        let mut values_buffer = create_buffer_with_data::<B, bf16>(&context, &input);
        run::<B>(&context, |command_buffer| {
            kernel.encode(&mut values_buffer, STREAM_COUNT as u32, input.len() as u32, command_buffer)
        });
        let actual = buffer_to_vec::<B, bf16>(&context, &values_buffer);
        assert_eq_float(&expected, &actual, EPSILON, std::any::type_name::<B>());
    });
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
fn test_gated_add_normalization_matches_update_then_norm() {
    let (rows, stream_count, model_dim) = (3, 4, 2048);
    let streams = values(rows * stream_count * model_dim, 8);
    let injection_logits = values(rows * stream_count, 9);
    let update = values(rows * model_dim, 10);
    let scales: Vec<f32> = (0..stream_count * model_dim).map(|i| 0.75 + (i % 17) as f32 * 0.015).collect();
    let length = (rows * stream_count * model_dim) as u32;
    let flat_rows = (rows * stream_count) as u32;

    for_each_backend!(|B| {
        let context = create_context::<B>();
        let streams_buffer = create_buffer_with_data::<B, bf16>(&context, &streams);
        let logits_buffer = create_buffer_with_data::<B, bf16>(&context, &injection_logits);
        let update_buffer = create_buffer_with_data::<B, bf16>(&context, &update);
        let scales_buffer = create_buffer_with_data::<B, f32>(&context, &scales);

        let update_kernel =
            <<B as Backend>::Kernels as Kernels>::GatedResidualUpdateKernel::new(&context, DataType::BF16)
                .expect("Failed to create GatedResidualUpdateKernel");
        let mut updated_streams = create_buffer::<B, bf16>(&context, streams.len());
        run::<B>(&context, |command_buffer| {
            update_kernel.encode(
                &streams_buffer,
                &logits_buffer,
                &update_buffer,
                &mut updated_streams,
                model_dim as u32,
                stream_count as u32,
                length,
                command_buffer,
            )
        });

        let normalizer = |gated_add| {
            <<B as Backend>::Kernels as Kernels>::NormalizationKernel::new(
                &context,
                DataType::BF16,
                DataType::F32,
                DataType::BF16,
                DataType::F32,
                false,
                false,
                true,
                gated_add,
                gated_add,
                gated_add,
                false,
                32,
                false,
                true,
            )
            .expect("Failed to create NormalizationKernel")
        };
        let standalone_norm = normalizer(false);
        let gated_norm = normalizer(true);
        let mut standalone_output = create_buffer::<B, bf16>(&context, streams.len());
        run::<B>(&context, |command_buffer| {
            standalone_norm.encode(
                Some(&updated_streams),
                Some(&scales_buffer),
                None::<&<B as Backend>::GlobalGpuBuffer>,
                &mut standalone_output,
                None::<&mut <B as Backend>::GlobalGpuBuffer>,
                None::<&<B as Backend>::GlobalGpuBuffer>,
                None::<&<B as Backend>::GlobalGpuBuffer>,
                flat_rows,
                model_dim as u32,
                1e-6,
                1.0,
                stream_count as u32,
                command_buffer,
            )
        });

        let mut gated_streams = create_buffer_with_data::<B, bf16>(&context, &streams);
        let mut gated_output = create_buffer::<B, bf16>(&context, streams.len());
        run::<B>(&context, |command_buffer| {
            gated_norm.encode(
                Some(&update_buffer),
                Some(&scales_buffer),
                None::<&<B as Backend>::GlobalGpuBuffer>,
                &mut gated_output,
                Some(&mut gated_streams),
                Some(&logits_buffer),
                None::<&<B as Backend>::GlobalGpuBuffer>,
                flat_rows,
                model_dim as u32,
                1e-6,
                1.0,
                stream_count as u32,
                command_buffer,
            )
        });

        let updated_stream_bits =
            buffer_to_vec::<B, bf16>(&context, &updated_streams).into_iter().map(bf16::to_bits).collect::<Vec<_>>();
        let gated_stream_bits =
            buffer_to_vec::<B, bf16>(&context, &gated_streams).into_iter().map(bf16::to_bits).collect::<Vec<_>>();
        assert_eq!(updated_stream_bits, gated_stream_bits, "updated streams on {}", std::any::type_name::<B>());
        let standalone_output_bits =
            buffer_to_vec::<B, bf16>(&context, &standalone_output).into_iter().map(bf16::to_bits).collect::<Vec<_>>();
        let gated_output_bits =
            buffer_to_vec::<B, bf16>(&context, &gated_output).into_iter().map(bf16::to_bits).collect::<Vec<_>>();
        assert_eq!(standalone_output_bits, gated_output_bits, "normalized streams on {}", std::any::type_name::<B>());
    });
}

#[uzu_test]
fn test_gated_residual_mix_bf16() {
    test_mix(MODEL_DIM, 0);
    test_mix(96, 32);
    test_mix(384, 128);
}
