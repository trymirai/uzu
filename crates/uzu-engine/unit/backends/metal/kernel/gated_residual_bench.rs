use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context,
            capture_matcher::CAPTURE_MATCHER,
            gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
            kernel::{
                GatedResidualWriteKernel, Kernels,
                gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
            },
        },
        metal::Metal,
    },
    tests::{
        cold_pool::ColdPool, helpers::create_buffer_with_data, measurement::FlopsAndBytes, util::shared_metal_context,
    },
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;

const MODEL_DIM: u32 = 2048;
const STREAM_COUNT: u32 = 4;
const LOW_RANK_DIM: u32 = 256;
const NORM_EPSILON: f32 = 1e-6;
const NORM_SCALE_OFFSET: f32 = 1.0;
const DISPATCHES_PER_COMMAND_BUFFER: usize = 16;

struct WeightSet {
    norm_scales: Buffer,
    down_weights: Buffer,
    down_scales: Option<Buffer>,
    down_input_signs: Option<Buffer>,
    down_output_signs: Option<Buffer>,
    up_weights: Buffer,
    up_scales: Option<Buffer>,
    up_input_signs: Option<Buffer>,
    up_output_signs: Option<Buffer>,
    write_weights: Buffer,
    output_rht_signs: Buffer,
}

impl WeightSet {
    fn weights(&self) -> GatedResidualReadWeights<'_, Metal> {
        GatedResidualReadWeights {
            norm_scales: &self.norm_scales,
            down_weights: &self.down_weights,
            down_scales: self.down_scales.as_ref(),
            down_input_signs: self.down_input_signs.as_ref(),
            down_output_signs: self.down_output_signs.as_ref(),
            up_weights: &self.up_weights,
            up_scales: self.up_scales.as_ref(),
            up_input_signs: self.up_input_signs.as_ref(),
            up_output_signs: self.up_output_signs.as_ref(),
            write_weights: Some(&self.write_weights),
            output_rht_signs: Some(&self.output_rht_signs),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    ReadOnly,
    WriteReadUnfused,
    WriteReadFused,
}

fn bench_format(
    c: &mut Criterion<FlopsAndBytes>,
    name: &str,
    format: GatedResidualWeightsFormat,
    mode: BenchMode,
) {
    let with_write = mode != BenchMode::ReadOnly;
    let context = shared_metal_context();
    let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::GatedResidualReadKernel::new(
        &context,
        MODEL_DIM,
        STREAM_COUNT,
        LOW_RANK_DIM,
        NORM_EPSILON,
        NORM_SCALE_OFFSET,
        true,
        true,
        format,
    )
    .expect("GatedResidualReadKernel::new");
    let write_kernel = (mode == BenchMode::WriteReadUnfused).then(|| {
        <<Metal as Backend>::Kernels as Kernels<Metal>>::GatedResidualWriteKernel::new(
            &context,
            MODEL_DIM,
            STREAM_COUNT,
        )
        .expect("GatedResidualWriteKernel::new")
    });

    let stream_dim = (STREAM_COUNT * MODEL_DIM) as usize;
    let low_rank = LOW_RANK_DIM as usize;
    let model_dim = MODEL_DIM as usize;
    let stream_count = STREAM_COUNT as usize;

    let mut rng = SmallRng::seed_from_u64(0x6174_6564);
    let random_signs = |rng: &mut SmallRng, len: usize| -> Vec<u32> { (0..len / 32).map(|_| rng.random()).collect() };

    let norm_scales_data: Vec<f32> = (0..stream_dim).map(|_| rng.random_range(-0.3f32..0.3)).collect();
    let (down_w_data, down_s_data, down_in_data, down_out_data, up_w_data, up_s_data, up_in_data, up_out_data) =
        match format {
            GatedResidualWeightsFormat::Bf16 => {
                let down_w: Vec<u8> = (0..low_rank * stream_dim)
                    .flat_map(|_| bf16::from_f32(rng.random_range(-0.04f32..0.04)).to_le_bytes())
                    .collect();
                let up_w: Vec<u8> = (0..stream_dim * low_rank)
                    .flat_map(|_| bf16::from_f32(rng.random_range(-0.15f32..0.15)).to_le_bytes())
                    .collect();
                (down_w, None, None, None, up_w, None, None, None)
            },
            GatedResidualWeightsFormat::Int8H32 => {
                let down_w: Vec<u8> = (0..low_rank * stream_dim).map(|_| rng.random_range(1u8..=255)).collect();
                let down_s: Vec<bf16> = (0..stream_dim.div_ceil(64) * low_rank)
                    .map(|_| bf16::from_f32(rng.random_range(1e-4f32..5e-4)))
                    .collect();
                let down_in = random_signs(&mut rng, stream_dim);
                let down_out = random_signs(&mut rng, low_rank);
                let up_w: Vec<u8> = (0..stream_dim * low_rank).map(|_| rng.random_range(1u8..=255)).collect();
                let up_s: Vec<bf16> = (0..low_rank.div_ceil(64) * stream_dim)
                    .map(|_| bf16::from_f32(rng.random_range(5e-4f32..2e-3)))
                    .collect();
                let up_in = random_signs(&mut rng, low_rank);
                let up_out = random_signs(&mut rng, stream_dim);
                (down_w, Some(down_s), Some(down_in), Some(down_out), up_w, Some(up_s), Some(up_in), Some(up_out))
            },
        };
    let write_weights_data: Vec<bf16> =
        (0..stream_count * stream_dim).map(|_| bf16::from_f32(rng.random_range(-0.04f32..0.04))).collect();
    let output_rht_data = random_signs(&mut rng, model_dim);

    let weight_bytes = norm_scales_data.len() * size_of::<f32>()
        + down_w_data.len()
        + down_s_data.as_ref().map_or(0, |v| v.len() * size_of::<bf16>())
        + down_in_data.as_ref().map_or(0, |v| v.len() * size_of::<u32>())
        + down_out_data.as_ref().map_or(0, |v| v.len() * size_of::<u32>())
        + up_w_data.len()
        + up_s_data.as_ref().map_or(0, |v| v.len() * size_of::<bf16>())
        + up_in_data.as_ref().map_or(0, |v| v.len() * size_of::<u32>())
        + up_out_data.as_ref().map_or(0, |v| v.len() * size_of::<u32>())
        + write_weights_data.len() * size_of::<bf16>()
        + output_rht_data.len() * size_of::<u32>();

    let mut sets = ColdPool::new(weight_bytes, || {
        let mut down_weights = create_buffer_with_data::<Metal, u8>(&context, &down_w_data);
        let mut up_weights = create_buffer_with_data::<Metal, u8>(&context, &up_w_data);
        block_on(kernel.prepare_weights(&mut down_weights, &mut up_weights, &context)).unwrap();
        WeightSet {
            norm_scales: create_buffer_with_data::<Metal, f32>(&context, &norm_scales_data),
            down_weights,
            down_scales: down_s_data.as_deref().map(|v| create_buffer_with_data::<Metal, bf16>(&context, v)),
            down_input_signs: down_in_data.as_deref().map(|v| create_buffer_with_data::<Metal, u32>(&context, v)),
            down_output_signs: down_out_data.as_deref().map(|v| create_buffer_with_data::<Metal, u32>(&context, v)),
            up_weights,
            up_scales: up_s_data.as_deref().map(|v| create_buffer_with_data::<Metal, bf16>(&context, v)),
            up_input_signs: up_in_data.as_deref().map(|v| create_buffer_with_data::<Metal, u32>(&context, v)),
            up_output_signs: up_out_data.as_deref().map(|v| create_buffer_with_data::<Metal, u32>(&context, v)),
            write_weights: create_buffer_with_data::<Metal, bf16>(&context, &write_weights_data),
            output_rht_signs: create_buffer_with_data::<Metal, u32>(&context, &output_rht_data),
        }
    });

    // Useful FLOPs per token: down_proj (2*R*K) + up_proj (2*K*R) + write_gate (2*S*K) [+ write FMA (2*K)].
    let flops_per_token = 2 * low_rank * stream_dim
        + 2 * stream_dim * low_rank
        + 2 * stream_count * stream_dim
        + if with_write {
            2 * stream_dim
        } else {
            0
        };
    // Minimum logical activation traffic for a fused write+read:
    // read stream + write stream + read prev_update + read prev_gates + write output + write gates.
    let activation_bytes_per_token =
        (stream_dim * size_of::<bf16>() + model_dim * size_of::<bf16>() + stream_count * size_of::<f32>())
            * if with_write {
                2
            } else {
                1
            };

    let op_name = match mode {
        BenchMode::ReadOnly => "GatedResidualRead",
        BenchMode::WriteReadUnfused => "GatedResidualWriteReadUnfused",
        BenchMode::WriteReadFused => "GatedResidualWriteRead",
    };
    let group_name = format!("Metal/Kernel/{op_name}/{name}");
    let mut group = c.benchmark_group(&group_name);
    let pool = context.create_allocation_pool();

    for batch in (1..=32).chain([64, 256, 512, 1024, 2048, 4096]) {
        let stream_data: Vec<bf16> =
            (0..batch as usize * stream_dim).map(|i| bf16::from_f32(((i * 31) % 97) as f32 * 0.03 - 1.5)).collect();
        let mut streams = ColdPool::new(size_of_val(stream_data.as_slice()), || {
            create_buffer_with_data::<Metal, bf16>(&context, &stream_data)
        });
        let update_data: Vec<bf16> =
            (0..batch as usize * model_dim).map(|i| bf16::from_f32(((i * 43) % 71) as f32 * 0.02 - 0.7)).collect();
        let mut updates = with_write.then(|| {
            ColdPool::new(size_of_val(update_data.as_slice()), || {
                create_buffer_with_data::<Metal, bf16>(&context, &update_data)
            })
        });
        // Alternate +g / -g across dispatches so in-place stream += g * update stays bounded in bf16.
        let prev_gates_pos: Vec<f32> =
            (0..batch as usize * stream_count).map(|i| 0.25 + ((i * 29) % 41) as f32 * 0.01).collect();
        let prev_gates_neg: Vec<f32> = prev_gates_pos.iter().map(|v| -v).collect();
        let prev_gates_bufs = with_write.then(|| {
            [
                create_buffer_with_data::<Metal, f32>(&context, &prev_gates_pos),
                create_buffer_with_data::<Metal, f32>(&context, &prev_gates_neg),
            ]
        });
        let mut output =
            pool.allocate(batch as usize * model_dim * size_of::<bf16>(), |s| context.create_buffer_gpu(s)).unwrap();
        let mut write_gates =
            pool.allocate(batch as usize * stream_count * size_of::<f32>(), |s| context.create_buffer_gpu(s)).unwrap();

        group.throughput(Throughput::ElementsAndBytes {
            elements: batch as u64 * flops_per_token as u64,
            bytes: (weight_bytes + batch as usize * activation_bytes_per_token) as u64,
        });

        let id = BenchmarkId::from_parameter(batch);
        let bench_name = format!("{group_name}/{batch}");
        let mut sign_phase = 0usize;
        group.bench_function(id, |b| {
            streams.prepare();
            if let Some(updates) = &mut updates {
                updates.prepare();
            }
            sets.prepare();
            b.iter_custom(|mut iters| {
                let mut total = Duration::ZERO;
                while iters > 0 {
                    let count = iters.min(DISPATCHES_PER_COMMAND_BUFFER as u64);
                    let _capture = CAPTURE_MATCHER.capture::<Metal>(&context, &bench_name).unwrap();
                    let mut cb = context.create_command_buffer(Some(&bench_name), None).unwrap();
                    for _ in 0..count {
                        let stream_buf = streams.next_mut();
                        let pending = if let (Some(updates), Some(prev_gates_bufs)) = (&mut updates, &prev_gates_bufs) {
                            let prev_gates = &prev_gates_bufs[sign_phase & 1];
                            sign_phase = sign_phase.wrapping_add(1);
                            let upd_buf = &*updates.next_mut();
                            if let Some(write_kernel) = &write_kernel {
                                write_kernel.encode(&mut *stream_buf, prev_gates, upd_buf, batch, &mut cb);
                                None
                            } else {
                                Some(GatedResidualPendingWrite {
                                    write_gates: prev_gates,
                                    update: upd_buf,
                                })
                            }
                        } else {
                            None
                        };
                        kernel
                            .encode(
                                &mut *stream_buf,
                                pending,
                                batch,
                                sets.next_mut().weights(),
                                &mut output,
                                Some(&mut write_gates),
                                &mut cb,
                            )
                            .unwrap();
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

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_gated_residual_read_qwen4_int8(c: &mut Criterion<FlopsAndBytes>) {
    bench_format(c, "Qwen4-35B-A3B/INT8H32G64", GatedResidualWeightsFormat::Int8H32, BenchMode::ReadOnly);
}

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_gated_residual_read_qwen4_bf16(c: &mut Criterion<FlopsAndBytes>) {
    bench_format(c, "Qwen4-35B-A3B/BF16", GatedResidualWeightsFormat::Bf16, BenchMode::ReadOnly);
}

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_gated_residual_write_read_qwen4_int8(c: &mut Criterion<FlopsAndBytes>) {
    bench_format(c, "Qwen4-35B-A3B/INT8H32G64", GatedResidualWeightsFormat::Int8H32, BenchMode::WriteReadFused);
}

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_gated_residual_write_read_unfused_qwen4_int8(c: &mut Criterion<FlopsAndBytes>) {
    bench_format(c, "Qwen4-35B-A3B/INT8H32G64", GatedResidualWeightsFormat::Int8H32, BenchMode::WriteReadUnfused);
}
