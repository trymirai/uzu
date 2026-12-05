use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, Buffer, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context,
            gpu_types::gated_residual::GatedResidualReadWeights,
            kernel::{Kernels, gated_residual::GatedResidualReadKernel},
        },
        metal::Metal,
    },
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer_with_data},
        measurement::FlopsAndBytes,
        util::shared_metal_context,
    },
};

type GpuBuffer = <Metal as Backend>::GlobalGpuBuffer;

fn rand_bf16(
    rng: &mut SmallRng,
    len: usize,
    scale: f32,
) -> Vec<bf16> {
    (0..len).map(|_| bf16::from_f32(rng.random_range(-scale..scale))).collect()
}

fn rand_f32(
    rng: &mut SmallRng,
    len: usize,
    scale: f32,
) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn rand_signs(
    rng: &mut SmallRng,
    len: usize,
) -> Vec<i32> {
    (0..len)
        .map(|_| {
            if rng.random_bool(0.5) {
                1
            } else {
                -1
            }
        })
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn hadamard_32(data: &mut [f32]) {
    let scale = 1.0f32 / 32.0f32.sqrt();
    for block in data.as_chunks_mut::<32>().0 {
        let mut step = 1;
        while step < 32 {
            for base in (0..32).step_by(step * 2) {
                for i in 0..step {
                    let (a, b) = (block[base + i], block[base + i + step]);
                    block[base + i] = a + b;
                    block[base + i + step] = a - b;
                }
            }
            step *= 2;
        }
        for x in block.iter_mut() {
            *x *= scale;
        }
    }
}

/// Textbook CPU reference for `GatedResidualRead` (RMSNorm -> Down -> LowRankAct -> Up -> Mix + MixRHT, plus Injection).
fn reference_gated_residual_read(
    stream: &[bf16],
    norm_scales: &[f32],
    down_w: &[bf16],
    up_w: &[bf16],
    inj_w: &[bf16],
    mix_rht_signs: &[i32],
    batch: usize,
    model_dim: usize,
    stream_count: usize,
    low_rank_dim: usize,
    epsilon: f32,
    scale_offset: f32,
) -> (Vec<bf16>, Vec<bf16>) {
    let stream_dim = stream_count * model_dim;
    let inv_streams = 1.0 / stream_count as f32;
    let down_f32: Vec<f32> = down_w.iter().map(|x| x.to_f32()).collect();
    let up_f32: Vec<f32> = up_w.iter().map(|x| x.to_f32()).collect();
    let inj_f32: Vec<f32> = inj_w.iter().map(|x| x.to_f32()).collect();

    let mut expected_mixed = vec![bf16::ZERO; batch * model_dim];
    let mut expected_inj = vec![bf16::ZERO; batch * stream_count];
    let mut norm = vec![0.0f32; stream_dim];
    let mut low_rank = vec![0.0f32; low_rank_dim];
    let mut mixed = vec![0.0f32; model_dim];

    for t in 0..batch {
        // 1. Per-stream RMSNorm
        for s in 0..stream_count {
            let src = &stream[(t * stream_count + s) * model_dim..(t * stream_count + s + 1) * model_dim];
            let mean_sq = src.iter().map(|x| x.to_f32().powi(2)).sum::<f32>() / model_dim as f32;
            let rms_inv = 1.0 / (mean_sq + epsilon).sqrt();
            for c in 0..model_dim {
                let sc = norm_scales[s * model_dim + c] + scale_offset;
                norm[s * model_dim + c] = bf16::from_f32(src[c].to_f32() * rms_inv * sc).to_f32();
            }
        }

        // 2. Injection projection
        for out_s in 0..stream_count {
            let row = &inj_f32[out_s * stream_dim..(out_s + 1) * stream_dim];
            let dot = norm.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
            expected_inj[t * stream_count + out_s] = bf16::from_f32(dot);
        }

        // 3. Down projection + LowRankActivation: x = down / S, y = x * sigmoid(x)
        for r in 0..low_rank_dim {
            let row = &down_f32[r * stream_dim..(r + 1) * stream_dim];
            let dot = norm.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
            let x = bf16::from_f32(dot).to_f32() * inv_streams;
            low_rank[r] = bf16::from_f32(x * sigmoid(x)).to_f32();
        }

        // 4. Up projection + gated stream mix + H32 input rotation
        mixed.fill(0.0);
        for s in 0..stream_count {
            for c in 0..model_dim {
                let row = &up_f32[(s * model_dim + c) * low_rank_dim..(s * model_dim + c + 1) * low_rank_dim];
                let logit = bf16::from_f32(low_rank.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()).to_f32();
                mixed[c] += norm[s * model_dim + c] * sigmoid(logit);
            }
        }
        for c in 0..model_dim {
            mixed[c] = mixed[c] * inv_streams * mix_rht_signs[c] as f32;
        }
        hadamard_32(&mut mixed);
        for c in 0..model_dim {
            expected_mixed[t * model_dim + c] = bf16::from_f32(mixed[c]);
        }
    }

    (expected_mixed, expected_inj)
}

struct WeightSet {
    norm_scales: GpuBuffer,
    down_weights: GpuBuffer,
    up_weights: GpuBuffer,
    injection_weights: GpuBuffer,
    mix_rht_signs: GpuBuffer,
}

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_gated_residual(c: &mut Criterion<FlopsAndBytes>) {
    let context = shared_metal_context();
    let model_dim = 2048usize;
    let stream_count = 4usize;
    let low_rank_dim = 256usize;
    let stream_dim = stream_count * model_dim;
    let epsilon = 1e-6f32;
    let scale_offset = 1.0f32;

    let kernel = <<Metal as Backend>::Kernels as Kernels>::GatedResidualReadKernel::new(
        &context,
        model_dim as u32,
        stream_count as u32,
        low_rank_dim as u32,
        true,
        true,
        epsilon,
        scale_offset,
    )
    .unwrap();

    let mut rng = SmallRng::seed_from_u64(404);
    let norm_scales = rand_f32(&mut rng, stream_dim, 0.5);
    let down_w = rand_bf16(&mut rng, low_rank_dim * stream_dim, 1.0 / 64.0);
    let up_w = rand_bf16(&mut rng, stream_dim * low_rank_dim, 1.0 / 64.0);
    let inj_w = rand_bf16(&mut rng, stream_count * stream_dim, 1.0 / 64.0);
    let mix_rht_signs = rand_signs(&mut rng, model_dim);

    // Prepare one reference weight set on GPU, then GPU-blit into 4 GiB of distinct cold buffers in one command buffer.
    let template_norm = create_buffer_with_data::<Metal, _>(&context, &norm_scales);
    let mut template_down = create_buffer_with_data::<Metal, _>(&context, &down_w);
    let mut template_up = create_buffer_with_data::<Metal, _>(&context, &up_w);
    let template_inj = create_buffer_with_data::<Metal, _>(&context, &inj_w);
    let template_rht = create_buffer_with_data::<Metal, _>(&context, &mix_rht_signs);
    block_on(kernel.prepare_weights(&mut template_down, &mut template_up, &context)).unwrap();

    let weight_bytes =
        norm_scales.len() * size_of::<f32>() + (down_w.len() + up_w.len() + inj_w.len()) * size_of::<bf16>();
    const COLD_BYTES: usize = 4usize << 30;
    let copies = COLD_BYTES.div_ceil(weight_bytes).max(2);

    let mut sets = Vec::with_capacity(copies);
    let mut blit_cb = context.create_command_buffer(Some("populate 4GiB cold pool"), None).unwrap();
    for _ in 0..copies {
        let mut ns = context.create_buffer_gpu(template_norm.size()).unwrap();
        let mut dw = context.create_buffer_gpu(template_down.size()).unwrap();
        let mut uw = context.create_buffer_gpu(template_up.size()).unwrap();
        let mut iw = context.create_buffer_gpu(template_inj.size()).unwrap();
        let mut rs = context.create_buffer_gpu(template_rht.size()).unwrap();
        blit_cb.encode_copy(&template_norm, &mut ns);
        blit_cb.encode_copy(&template_down, &mut dw);
        blit_cb.encode_copy(&template_up, &mut uw);
        blit_cb.encode_copy(&template_inj, &mut iw);
        blit_cb.encode_copy(&template_rht, &mut rs);
        sets.push(WeightSet {
            norm_scales: ns,
            down_weights: dw,
            up_weights: uw,
            injection_weights: iw,
            mix_rht_signs: rs,
        });
    }
    block_on(blit_cb.end_encoding().submit().wait_until_completed()).unwrap();

    // Randomize access order across all 4 GiB copies so hardware prefetchers cannot predict the next weight set.
    let mut order: Vec<usize> = (0..copies).collect();
    order.shuffle(&mut rng);

    let weights = |i: usize| GatedResidualReadWeights {
        norm_scales: &sets[i].norm_scales,
        down_weights: &sets[i].down_weights,
        up_weights: &sets[i].up_weights,
        injection_weights: Some(&sets[i].injection_weights),
        mix_rht_signs: Some(&sets[i].mix_rht_signs),
    };

    let flops_per_token = 2 * (2 * low_rank_dim * stream_dim + stream_count * stream_dim);
    let group_name = "Metal/Kernel/GatedResidual/Qwen4-BF16";
    let mut group = c.benchmark_group(group_name);
    const DISPATCHES_PER_CB: u64 = 16;

    for batch in [1usize, 2, 4, 6, 8, 9, 16, 64, 256, 512] {
        let stream_data = rand_bf16(&mut rng, batch * stream_dim, 1.0);
        let stream_buf = create_buffer_with_data::<Metal, _>(&context, &stream_data);
        let mut mixed_out = context.create_buffer_gpu(batch * model_dim * size_of::<bf16>()).unwrap();
        let mut inj_out = context.create_buffer_gpu(batch * stream_count * size_of::<bf16>()).unwrap();

        // Untimed correctness check against textbook CPU reference (runs 2 consecutive calls to exercise both ping-pong slots).
        let (expected_mixed, expected_inj) = reference_gated_residual_read(
            &stream_data,
            &norm_scales,
            &down_w,
            &up_w,
            &inj_w,
            &mix_rht_signs,
            batch,
            model_dim,
            stream_count,
            low_rank_dim,
            epsilon,
            scale_offset,
        );
        for check_idx in 0..2usize {
            let mut cb = context.create_command_buffer(Some("verify GatedResidual"), None).unwrap();
            kernel
                .encode(
                    &stream_buf,
                    weights(order[check_idx]),
                    &mut mixed_out,
                    Some(&mut inj_out),
                    0,
                    batch as u32,
                    &mut cb,
                )
                .unwrap();
            block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
            let actual_mixed = buffer_to_vec::<Metal, bf16>(&context, &mixed_out);
            let actual_inj = buffer_to_vec::<Metal, bf16>(&context, &inj_out);
            assert_eq_float(&expected_mixed, &actual_mixed, 2e-2, &format!("b={batch} call={check_idx} mixed"));
            assert_eq_float(&expected_inj, &actual_inj, 2e-2, &format!("b={batch} call={check_idx} injection"));
        }

        group.throughput(Throughput::ElementsAndBytes {
            elements: (batch * flops_per_token) as u64,
            bytes: weight_bytes as u64,
        });

        let mut step = 0usize;
        group.bench_function(BenchmarkId::from_parameter(batch), |b| {
            b.iter_custom(|mut iters| {
                let mut total = Duration::ZERO;
                while iters > 0 {
                    let count = iters.min(DISPATCHES_PER_CB);
                    let mut cb = context.create_command_buffer(Some(group_name), None).unwrap();
                    for _ in 0..count {
                        let idx = order[step % order.len()];
                        kernel
                            .encode(
                                &stream_buf,
                                weights(idx),
                                &mut mixed_out,
                                Some(&mut inj_out),
                                0,
                                batch as u32,
                                &mut cb,
                            )
                            .unwrap();
                        step += 1;
                    }
                    let completed = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
                    total += completed.gpu_execution_time().unwrap();
                    iters -= count;
                }
                total
            });
        });
    }
    group.finish();
}
