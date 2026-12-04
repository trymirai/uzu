use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use half::bf16;
use ndarray::{Array2, ArrayView2};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, CpuBuffer,
            capture_matcher::CAPTURE_MATCHER,
            gpu_types::moe::{MoeRoutingMode, MoeWeights},
            kernel::{
                Kernels,
                moe::{MoeExpertActivation, MoeKernel},
            },
        },
        metal::Metal,
    },
    tests::{helpers::create_buffer_with_data, util::shared_metal_context},
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;
type ScratchBuffer = <Metal as Backend>::ScratchBuffer;

struct MoeShape {
    name: &'static str,
    model_dim: u32,
    hidden_dim: u32,
    shared: u32,
    routed: u32,
    top_k: u32,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    weight_scale: f32,
    activation: MoeExpertActivation,
}

const QWEN_SHAPE: MoeShape = MoeShape {
    name: "Qwen3.5-35B-A3B",
    model_dim: 2048,
    hidden_dim: 512,
    shared: 1,
    routed: 256,
    top_k: 8,
    has_router_bias: false,
    routing_mode: MoeRoutingMode::Softmax,
    weight_scale: 1.0,
    activation: MoeExpertActivation::SWIGLU,
};

const INKLING_SHAPE: MoeShape = MoeShape {
    name: "Inkling-2-Mini",
    model_dim: 2304,
    hidden_dim: 1152,
    shared: 0,
    routed: 128,
    top_k: 8,
    has_router_bias: false,
    routing_mode: MoeRoutingMode::SigmoidBiasGating,
    weight_scale: 8.0,
    activation: MoeExpertActivation {
        gate_soft_cap: Some(4.0),
        up_soft_cap: Some(25.0),
        ..MoeExpertActivation::SWIGLU
    },
};

const QWEN38_FLASH_NEXT_SHAPE: MoeShape = MoeShape {
    name: "Qwen3.8-Flash-Next",
    model_dim: 2560,
    hidden_dim: 640,
    shared: 1,
    routed: 512,
    top_k: 10,
    has_router_bias: false,
    routing_mode: MoeRoutingMode::Softmax,
    weight_scale: 1.0,
    activation: MoeExpertActivation::SWIGLU,
};

fn rand_bf16(
    rng: &mut SmallRng,
    count: usize,
    scale: f32,
) -> Vec<bf16> {
    (0..count).map(|_| bf16::from_f32(rng.random_range(-scale..scale))).collect()
}

fn rand_u8(
    rng: &mut SmallRng,
    count: usize,
) -> Vec<u8> {
    (0..count).map(|_| rng.random()).collect()
}

fn rand_signs(
    rng: &mut SmallRng,
    count: usize,
) -> Vec<i32> {
    (0..count)
        .map(|_| {
            if rng.random::<bool>() {
                1
            } else {
                -1
            }
        })
        .collect()
}

#[uzu_bench]
fn bench_moe(c: &mut Criterion) {
    for shape in [&QWEN_SHAPE, &INKLING_SHAPE, &QWEN38_FLASH_NEXT_SHAPE] {
        bench_moe_shape(c, shape);
    }
}

fn bench_moe_shape(
    c: &mut Criterion,
    shape: &MoeShape,
) {
    let context = shared_metal_context();
    let model_dim = shape.model_dim as usize;
    let hidden_dim = shape.hidden_dim as usize;
    let up_n = 2 * hidden_dim;
    let num_shared = shape.shared as usize;
    let num_routed = shape.routed as usize;
    let has_shared_gate = shape.shared > 0;
    let up_groups = model_dim.div_ceil(64);
    let padded_up_n = up_n.div_ceil(4) * 4;
    let down_groups = hidden_dim.div_ceil(64);
    let padded_down_n = model_dim.div_ceil(4) * 4;

    let mut rng = SmallRng::seed_from_u64(303);
    let router_weights = rand_bf16(&mut rng, num_routed * model_dim, 1.0 / 64.0);
    let router_bias = shape.has_router_bias.then(|| rand_bf16(&mut rng, num_routed, 1.0 / 16.0));
    let has_expert_bias = matches!(
        shape.routing_mode,
        MoeRoutingMode::SigmoidBiasGating | MoeRoutingMode::SigmoidBiasWeights | MoeRoutingMode::SigmoidBiasBoth
    );
    let expert_bias =
        has_expert_bias.then(|| (0..num_routed).map(|_| rng.random_range(-1e-3f32..1e-3f32)).collect::<Vec<_>>());
    let gate_w = has_shared_gate.then(|| rand_u8(&mut rng, model_dim / 2));
    let gate_s = has_shared_gate.then(|| rand_bf16(&mut rng, up_groups * 4, 1.0 / 64.0));
    let gate_zp = has_shared_gate.then(|| rand_u8(&mut rng, up_groups * 2));

    let routed_up_w = rand_u8(&mut rng, num_routed * up_n * (model_dim / 2));
    let routed_up_s = rand_bf16(&mut rng, num_routed * up_groups * padded_up_n, 1.0 / 256.0);
    let routed_up_zp = rand_u8(&mut rng, num_routed * up_groups * (padded_up_n / 2));
    let routed_down_w = rand_u8(&mut rng, num_routed * model_dim * (hidden_dim / 2));
    let routed_down_s = rand_bf16(&mut rng, num_routed * down_groups * padded_down_n, 1.0 / 256.0);
    let routed_down_zp = rand_u8(&mut rng, num_routed * down_groups * (padded_down_n / 2));

    let shared_up_w = (num_shared > 0).then(|| rand_u8(&mut rng, num_shared * up_n * (model_dim / 2)));
    let shared_up_s = (num_shared > 0).then(|| rand_bf16(&mut rng, num_shared * up_groups * padded_up_n, 1.0 / 256.0));
    let shared_up_zp = (num_shared > 0).then(|| rand_u8(&mut rng, num_shared * up_groups * (padded_up_n / 2)));
    let shared_down_w = (num_shared > 0).then(|| rand_u8(&mut rng, num_shared * model_dim * (hidden_dim / 2)));
    let shared_down_s =
        (num_shared > 0).then(|| rand_bf16(&mut rng, num_shared * down_groups * padded_down_n, 1.0 / 256.0));
    let shared_down_zp = (num_shared > 0).then(|| rand_u8(&mut rng, num_shared * down_groups * (padded_down_n / 2)));
    let up_signs = rand_signs(&mut rng, up_n);
    let down_in_signs = rand_signs(&mut rng, hidden_dim);
    let down_out_signs = rand_signs(&mut rng, model_dim);

    struct WeightsSet {
        router: Buffer,
        router_bias: Option<Buffer>,
        expert_bias: Option<Buffer>,
        gate_w: Option<Buffer>,
        gate_s: Option<Buffer>,
        gate_zp: Option<Buffer>,
        routed_up_w: Buffer,
        routed_up_s: Buffer,
        routed_up_zp: Buffer,
        routed_down_w: Buffer,
        routed_down_s: Buffer,
        routed_down_zp: Buffer,
        shared_up_w: Option<Buffer>,
        shared_up_s: Option<Buffer>,
        shared_up_zp: Option<Buffer>,
        shared_down_w: Option<Buffer>,
        shared_down_s: Option<Buffer>,
        shared_down_zp: Option<Buffer>,
    }
    let gate_bytes = if has_shared_gate {
        model_dim / 2 + up_groups * 4 * size_of::<bf16>() + up_groups * 2
    } else {
        0
    };
    let router_bytes = (num_routed * model_dim + router_bias.as_ref().map_or(0, Vec::len)) * size_of::<bf16>()
        + expert_bias.as_ref().map_or(0, Vec::len) * size_of::<f32>()
        + gate_bytes;
    let up_expert_bytes = up_n * (model_dim / 2) + up_groups * padded_up_n * 2 + up_groups * (padded_up_n / 2);
    let down_expert_bytes =
        model_dim * (hidden_dim / 2) + down_groups * padded_down_n * 2 + down_groups * (padded_down_n / 2);
    let expert_bytes = up_expert_bytes + down_expert_bytes;
    let kernel = <<Metal as Backend>::Kernels as Kernels>::MoeKernel::new(
        &context,
        shape.model_dim,
        shape.hidden_dim,
        shape.shared,
        shape.routed,
        shape.top_k,
        has_shared_gate,
        shape.has_router_bias,
        shape.routing_mode,
        shape.weight_scale,
        shape.activation,
    )
    .unwrap();

    // Every dispatch reads the router and the shared experts of its layer. Rotate enough layer copies that one is
    // read again only after it has left the system cache, as in a model of many layers, and rotate inputs to
    // exercise different expert routes.
    const COLD_BYTES: usize = 128 << 20;
    let decode_bytes = router_bytes + (shape.shared + shape.top_k) as usize * expert_bytes;
    let weight_sets: Vec<WeightsSet> = (0..COLD_BYTES.div_ceil(decode_bytes).max(2))
        .map(|_| {
            let mut router = create_buffer_with_data::<Metal, _>(&context, &router_weights);
            let mut routed_up_weights = create_buffer_with_data::<Metal, _>(&context, &routed_up_w);
            let mut routed_down_weights = create_buffer_with_data::<Metal, _>(&context, &routed_down_w);
            let mut shared_up_weights = shared_up_w.as_ref().map(|w| create_buffer_with_data::<Metal, _>(&context, w));
            let mut shared_down_weights =
                shared_down_w.as_ref().map(|w| create_buffer_with_data::<Metal, _>(&context, w));
            block_on(kernel.prepare_weights(
                &mut router,
                &mut routed_up_weights,
                &mut routed_down_weights,
                shared_up_weights.as_mut(),
                shared_down_weights.as_mut(),
                &context,
            ))
            .unwrap();
            WeightsSet {
                router,
                router_bias: router_bias.as_ref().map(|bias| create_buffer_with_data::<Metal, _>(&context, bias)),
                expert_bias: expert_bias.as_ref().map(|bias| create_buffer_with_data::<Metal, _>(&context, bias)),
                gate_w: gate_w.as_ref().map(|w| create_buffer_with_data::<Metal, _>(&context, w)),
                gate_s: gate_s.as_ref().map(|s| create_buffer_with_data::<Metal, _>(&context, s)),
                gate_zp: gate_zp.as_ref().map(|z| create_buffer_with_data::<Metal, _>(&context, z)),
                routed_up_w: routed_up_weights,
                routed_up_s: create_buffer_with_data::<Metal, _>(&context, &routed_up_s),
                routed_up_zp: create_buffer_with_data::<Metal, _>(&context, &routed_up_zp),
                routed_down_w: routed_down_weights,
                routed_down_s: create_buffer_with_data::<Metal, _>(&context, &routed_down_s),
                routed_down_zp: create_buffer_with_data::<Metal, _>(&context, &routed_down_zp),
                shared_up_w: shared_up_weights,
                shared_up_s: shared_up_s.as_ref().map(|s| create_buffer_with_data::<Metal, _>(&context, s)),
                shared_up_zp: shared_up_zp.as_ref().map(|z| create_buffer_with_data::<Metal, _>(&context, z)),
                shared_down_w: shared_down_weights,
                shared_down_s: shared_down_s.as_ref().map(|s| create_buffer_with_data::<Metal, _>(&context, s)),
                shared_down_zp: shared_down_zp.as_ref().map(|z| create_buffer_with_data::<Metal, _>(&context, z)),
            }
        })
        .collect();
    let gpu_up_signs = create_buffer_with_data::<Metal, _>(&context, &up_signs);
    let gpu_down_in_signs = create_buffer_with_data::<Metal, _>(&context, &down_in_signs);
    let gpu_down_out_signs = create_buffer_with_data::<Metal, _>(&context, &down_out_signs);

    let weights = |index: usize| MoeWeights {
        router_weights: &weight_sets[index].router,
        router_bias: weight_sets[index].router_bias.as_ref(),
        expert_bias: weight_sets[index].expert_bias.as_ref(),
        gate_weights: weight_sets[index].gate_w.as_ref(),
        gate_scales: weight_sets[index].gate_s.as_ref(),
        gate_zero_points: weight_sets[index].gate_zp.as_ref(),
        routed_up_weights: &weight_sets[index].routed_up_w,
        routed_up_scales: &weight_sets[index].routed_up_s,
        routed_up_zero_points: &weight_sets[index].routed_up_zp,
        routed_down_weights: &weight_sets[index].routed_down_w,
        routed_down_scales: &weight_sets[index].routed_down_s,
        routed_down_zero_points: &weight_sets[index].routed_down_zp,
        shared_up_weights: weight_sets[index].shared_up_w.as_ref(),
        shared_up_scales: weight_sets[index].shared_up_s.as_ref(),
        shared_up_zero_points: weight_sets[index].shared_up_zp.as_ref(),
        shared_down_weights: weight_sets[index].shared_down_w.as_ref(),
        shared_down_scales: weight_sets[index].shared_down_s.as_ref(),
        shared_down_zero_points: weight_sets[index].shared_down_zp.as_ref(),
        up_output_signs: &gpu_up_signs,
        down_input_signs: &gpu_down_in_signs,
        down_output_signs: &gpu_down_out_signs,
        gate_input_signs: None,
    };

    let shared = shape.shared as usize;
    let router = ArrayView2::from_shape((num_routed, model_dim), &router_weights).unwrap().mapv(bf16::to_f32);
    let count_experts = |input: &ScratchBuffer| {
        let tokens = input.as_slice::<bf16>();
        let tokens = ArrayView2::from_shape((tokens.len() / model_dim, model_dim), tokens).unwrap().mapv(bf16::to_f32);
        let logits: Array2<f32> = tokens.dot(&router.t());
        let mut selected = vec![false; num_routed];
        for row in logits.rows() {
            let mut scores: Vec<_> = row
                .iter()
                .enumerate()
                .map(|(e, &logit)| {
                    let logit = logit + router_bias.as_ref().map_or(0.0, |bias| bias[e].to_f32());
                    let score = match shape.routing_mode {
                        MoeRoutingMode::SigmoidBiasGating | MoeRoutingMode::SigmoidBiasBoth => {
                            1.0 / (1.0 + (-logit).exp()) + expert_bias.as_ref().unwrap()[e]
                        },
                        _ => logit,
                    };
                    (e, score)
                })
                .collect();
            let top_k = shape.top_k as usize;
            scores.select_nth_unstable_by(top_k - 1, |(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
            for &(expert, _) in &scores[..top_k] {
                selected[expert] = true;
            }
        }
        shared + selected.iter().filter(|&&used| used).count()
    };

    let group_name = format!("Metal/Kernel/Moe/{}", shape.name);
    let mut group = c.benchmark_group(&group_name);
    let batches = [1usize, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 1024];
    for batch in batches {
        let input_count = if batch <= 16 {
            32
        } else {
            4
        };
        let pool = context.create_allocation_pool();
        let allocate =
            || pool.allocate(batch * model_dim * size_of::<bf16>(), |size| context.create_buffer_gpu(size)).unwrap();
        let gpu_inputs: Vec<ScratchBuffer> = (0..input_count)
            .map(|_| {
                let mut scratch = allocate();
                scratch.copyin(&rand_bf16(&mut rng, batch * model_dim, 1.0 / 32.0));
                scratch
            })
            .collect();
        let mut output = allocate();
        let distinct_experts: usize = gpu_inputs.iter().map(count_experts).sum();
        let expert_bytes_per_batch = (distinct_experts * expert_bytes + input_count / 2) / input_count;
        group.throughput(Throughput::BytesDecimal((router_bytes + expert_bytes_per_batch) as u64));

        let id = BenchmarkId::from_parameter(batch);
        let bench_name = format!("{group_name}/{batch}");
        let mut step = 0usize;
        group.bench_function(id, |b| {
            b.iter_custom(|mut iters| {
                let mut total = Duration::ZERO;
                while iters > 0 {
                    let count = iters.min(16);
                    let _capture = CAPTURE_MATCHER.capture::<Metal>(&context, &bench_name).unwrap();
                    let mut cb = context.create_command_buffer(Some(&bench_name), None).unwrap();
                    for _ in 0..count {
                        let w = step % weight_sets.len();
                        let inp = &gpu_inputs[step % gpu_inputs.len()];
                        step += 1;
                        kernel.encode(inp, weights(w), &mut output, batch as u32, &mut cb).unwrap();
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
