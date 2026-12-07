use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBuffer, Context, Kernels,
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
fn test_gated_residual_mix_bf16() {
    test_mix(MODEL_DIM, 0);
    test_mix(96, 32);
    test_mix(384, 128);
}

#[uzu_test]
fn test_gated_residual_read_fused() {
    use crate::backends::common::{
        gpu_types::gated_residual::GatedResidualReadWeights, kernel::gated_residual::GatedResidualReadKernel,
    };

    fn h32_inplace(slice: &mut [f32]) {
        assert_eq!(slice.len() % 32, 0);
        let inv_sqrt = 1.0f32 / 32.0f32.sqrt();
        for blk in slice.as_chunks_mut::<32>().0 {
            let mut stride = 1;
            while stride < 32 {
                for base in (0..32).step_by(stride * 2) {
                    for i in 0..stride {
                        let a = blk[base + i];
                        let b = blk[base + i + stride];
                        blk[base + i] = a + b;
                        blk[base + i + stride] = a - b;
                    }
                }
                stride *= 2;
            }
            for x in blk.iter_mut() {
                *x *= inv_sqrt;
            }
        }
    }

    fn verify_case(
        model_dim: usize,
        stream_count: usize,
        low_rank_dim: usize,
        has_injection: bool,
        has_mix_rht: bool,
        row_offset: usize,
        row_count: usize,
    ) {
        let stream_dim = stream_count * model_dim;
        let total_rows = row_offset + row_count;
        let epsilon = 1e-6f32;
        let scale_offset = 1.0f32;

        let stream: Vec<bf16> =
            (0..total_rows * stream_dim).map(|i| bf16::from_f32((((i * 19 + 7) % 97) as f32 - 48.0) / 31.0)).collect();
        let norm_scales: Vec<f32> = (0..stream_dim).map(|i| (((i * 13 + 3) % 41) as f32 - 20.0) / 40.0).collect();
        let mix_rht_signs: Vec<i32> = (0..model_dim)
            .map(|i| {
                if (i * 37 + 31) % 2 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();

        let down_w: Vec<bf16> = (0..low_rank_dim * stream_dim)
            .map(|i| bf16::from_f32((((i * 7 + 5) % 53) as f32 - 26.0) / 512.0))
            .collect();
        let up_w: Vec<bf16> = (0..stream_dim * low_rank_dim)
            .map(|i| bf16::from_f32((((i * 11 + 3) % 47) as f32 - 23.0) / 128.0))
            .collect();
        let inj_w: Vec<bf16> = (0..stream_count * stream_dim)
            .map(|i| bf16::from_f32((((i * 17 + 9) % 43) as f32 - 21.0) / 256.0))
            .collect();

        // CPU reference
        let mut expected_mixed = vec![bf16::ZERO; row_count * model_dim];
        let mut expected_inj = vec![bf16::ZERO; row_count * stream_count];
        for t in 0..row_count {
            let mut norm = vec![0.0f32; stream_dim];
            for s in 0..stream_count {
                let base = ((row_offset + t) * stream_count + s) * model_dim;
                let sum_sq: f32 = (0..model_dim)
                    .map(|c| {
                        let v = stream[base + c].to_f32();
                        v * v
                    })
                    .sum();
                let rms_inv = 1.0f32 / (sum_sq / model_dim as f32 + epsilon).sqrt();
                for c in 0..model_dim {
                    let v = stream[base + c].to_f32() * rms_inv * (norm_scales[s * model_dim + c] + scale_offset);
                    norm[s * model_dim + c] = bf16::from_f32(v).to_f32();
                }
            }
            if has_injection {
                for s in 0..stream_count {
                    let dot: f32 = (0..stream_dim).map(|k| norm[k] * inj_w[s * stream_dim + k].to_f32()).sum();
                    expected_inj[t * stream_count + s] = bf16::from_f32(dot);
                }
            }
            let mut lr = vec![0.0f32; low_rank_dim];
            for r in 0..low_rank_dim {
                let dot: f32 = (0..stream_dim).map(|k| norm[k] * down_w[r * stream_dim + k].to_f32()).sum();
                let x = bf16::from_f32(dot).to_f32() / stream_count as f32;
                lr[r] = bf16::from_f32(x * sigmoid(x)).to_f32();
            }
            let mut mix_logits = vec![0.0f32; stream_dim];
            for r in 0..stream_dim {
                mix_logits[r] = (0..low_rank_dim).map(|k| lr[k] * up_w[r * low_rank_dim + k].to_f32()).sum();
            }
            let mut mixed = vec![0.0f32; model_dim];
            for c in 0..model_dim {
                let mut sum = 0.0f32;
                for s in 0..stream_count {
                    let g = bf16::from_f32(mix_logits[s * model_dim + c]).to_f32();
                    sum += norm[s * model_dim + c] * sigmoid(g);
                }
                mixed[c] = sum / stream_count as f32;
            }
            if has_mix_rht {
                for c in 0..model_dim {
                    mixed[c] *= mix_rht_signs[c] as f32;
                }
                h32_inplace(&mut mixed);
            }
            for c in 0..model_dim {
                expected_mixed[t * model_dim + c] = bf16::from_f32(mixed[c]);
            }
        }

        fn run_on_backend<B: Backend>(
            model_dim: usize,
            stream_count: usize,
            low_rank_dim: usize,
            has_injection: bool,
            has_mix_rht: bool,
            row_offset: usize,
            row_count: usize,
            epsilon: f32,
            scale_offset: f32,
            stream: &[bf16],
            norm_scales: &[f32],
            down_w: &[bf16],
            up_w: &[bf16],
            inj_w: &[bf16],
            mix_rht_signs: &[i32],
            expected_mixed: &[bf16],
            expected_inj: &[bf16],
        ) {
            let context = create_context::<B>();
            if !<<B as Backend>::Kernels as Kernels>::GatedResidualReadKernel::supported(
                &context,
                model_dim as u32,
                stream_count as u32,
                low_rank_dim as u32,
            )
            .expect("supported failed")
            {
                return;
            }
            let kernel = <<B as Backend>::Kernels as Kernels>::GatedResidualReadKernel::new(
                &context,
                model_dim as u32,
                stream_count as u32,
                low_rank_dim as u32,
                has_injection,
                has_mix_rht,
                epsilon,
                scale_offset,
            )
            .expect("new failed");

            let stream_buf = create_buffer_with_data::<B, bf16>(&context, stream);
            let norm_scales_buf = create_buffer_with_data::<B, f32>(&context, norm_scales);
            let mut down_w_buf = create_buffer_with_data::<B, bf16>(&context, down_w);
            let mut up_w_buf = create_buffer_with_data::<B, bf16>(&context, up_w);
            futures::executor::block_on(kernel.prepare_weights(&mut down_w_buf, &mut up_w_buf, &context))
                .expect("prepare_weights failed");
            let inj_w_buf = has_injection.then(|| create_buffer_with_data::<B, bf16>(&context, inj_w));
            let mix_rht_buf = has_mix_rht.then(|| create_buffer_with_data::<B, i32>(&context, mix_rht_signs));

            let mut mixed_out = create_buffer::<B, bf16>(&context, row_count * model_dim);
            let mut inj_out = has_injection.then(|| create_buffer::<B, bf16>(&context, row_count * stream_count));

            let weights = GatedResidualReadWeights {
                norm_scales: &norm_scales_buf,
                down_weights: &down_w_buf,
                up_weights: &up_w_buf,
                injection_weights: inj_w_buf.as_ref(),
                mix_rht_signs: mix_rht_buf.as_ref(),
            };
            run::<B>(&context, |cb| {
                kernel
                    .encode(
                        &stream_buf,
                        weights,
                        &mut mixed_out,
                        inj_out.as_mut(),
                        row_offset as u32,
                        row_count as u32,
                        cb,
                    )
                    .expect("encode failed");
            });

            let actual_mixed = buffer_to_vec::<B, bf16>(&context, &mixed_out);
            let label = format!(
                "GatedResidualRead D={model_dim} S={stream_count} R={low_rank_dim} inj={has_injection} rht={has_mix_rht} off={row_offset} b={row_count}"
            );
            assert_eq_float(expected_mixed, &actual_mixed, 2e-2, &label);
            if let Some(inj_buf) = inj_out {
                let actual_inj = buffer_to_vec::<B, bf16>(&context, &inj_buf);
                assert_eq_float(expected_inj, &actual_inj, 2e-2, &format!("{label} injection"));
            }
        }

        for_each_backend!(|B| {
            run_on_backend::<B>(
                model_dim,
                stream_count,
                low_rank_dim,
                has_injection,
                has_mix_rht,
                row_offset,
                row_count,
                epsilon,
                scale_offset,
                &stream,
                &norm_scales,
                &down_w,
                &up_w,
                &inj_w,
                &mix_rht_signs,
                &expected_mixed,
                &expected_inj,
            );
        });
    }

    for b in [1, 2, 4, 8, 16, 21] {
        verify_case(128, 4, 64, true, true, 0, b);
    }
    verify_case(128, 4, 64, false, false, 3, 5);
    verify_case(128, 2, 64, true, false, 0, 4);
    for b in [1, 2, 4, 8, 9, 16, 35] {
        verify_case(2048, 4, 256, true, true, 0, b);
    }
}
