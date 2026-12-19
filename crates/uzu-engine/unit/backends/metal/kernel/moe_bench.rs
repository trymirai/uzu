use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput};
use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context, CpuBuffer,
            capture_matcher::CAPTURE_MATCHER,
            gpu_types::moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            kernel::{
                Kernels,
                matmul::TailBitingEncoding,
                moe::{
                    MoeExpertActivation, MoeExpertConfig, MoeKernel, MoeProjectionConfig, MoeTreeSet,
                    MoeTreeSetParameters,
                },
            },
        },
        metal::Metal,
    },
    tests::{
        helpers::{create_buffer_with_data, create_sign_buffer},
        measurement::FlopsAndBytes,
        moe::{ProjectionBuffers, ProjectionParameters},
        util::shared_metal_context,
    },
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;
type ScratchBuffer = <Metal as Backend>::ScratchBuffer;

struct MoeShape {
    name: &'static str,
    routing_workload: RoutingWorkload,
    model_dim: u32,
    hidden_dim: u32,
    shared: u32,
    routed: u32,
    top_k: u32,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    weight_scale: f32,
    activation: MoeExpertActivation,
    expert_format: MoeExpertFormat,
}

const QWEN4_M_SHAPE: MoeShape = MoeShape {
    name: "Qwen4-35B-A3B-M",
    routing_workload: RoutingWorkload::Qwen4,
    model_dim: 2048,
    hidden_dim: 512,
    shared: 1,
    routed: 256,
    top_k: 8,
    has_router_bias: false,
    routing_mode: MoeRoutingMode::Softmax,
    weight_scale: 1.0,
    activation: MoeExpertActivation::SWIGLU,
    expert_format: MoeExpertFormat::MiraiM,
};

const QWEN4_S_SHAPE: MoeShape = MoeShape {
    name: "Qwen4-35B-A3B-S",
    expert_format: MoeExpertFormat::MiraiS,
    ..QWEN4_M_SHAPE
};

const INKLING_SHAPE: MoeShape = MoeShape {
    routing_workload: RoutingWorkload::Independent,
    name: "Inkling-2-Mini-NVFP4",
    model_dim: 2304,
    hidden_dim: 1152,
    shared: 0,
    routed: 128,
    top_k: 8,
    has_router_bias: false,
    routing_mode: MoeRoutingMode::SigmoidBiasGating,
    weight_scale: 8.0,
    expert_format: MoeExpertFormat::Nvfp4,
    activation: MoeExpertActivation {
        gate_soft_cap: Some(4.0),
        up_soft_cap: Some(25.0),
        ..MoeExpertActivation::SWIGLU
    },
};

const QWEN38_FLASH_NEXT_SHAPE: MoeShape = MoeShape {
    routing_workload: RoutingWorkload::Independent,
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
    expert_format: MoeExpertFormat::MiraiM,
};

#[derive(Clone, Copy)]
enum RoutingWorkload {
    Independent,
    Qwen4,
}

impl RoutingWorkload {
    // Shared input channels give related tokens similar logits while keeping the router dense.
    const SHARED_CHANNELS: usize = 64;

    fn weights(
        self,
        rng: &mut SmallRng,
        experts: usize,
        model_dim: usize,
    ) -> Vec<bf16> {
        let mut weights = rand_bf16(rng, experts * model_dim, 1.0 / 64.0);
        if let Self::Qwen4 = self {
            let gain = ((model_dim - Self::SHARED_CHANNELS) as f32 / Self::SHARED_CHANNELS as f32).sqrt();
            for (expert, row) in weights.chunks_exact_mut(model_dim).enumerate() {
                // Some experts are rarely selected even over a full prefill chunk.
                if expert % 8 == 0 {
                    for w in &mut *row {
                        *w = bf16::from_f32(w.to_f32() * 0.45);
                    }
                }
                for w in &mut row[..Self::SHARED_CHANNELS] {
                    *w = bf16::from_f32(w.to_f32() * gain);
                }
            }
        }
        weights
    }

    fn input(
        self,
        rng: &mut SmallRng,
        batch: usize,
        model_dim: usize,
        index: usize,
        samples: usize,
    ) -> Vec<bf16> {
        match self {
            Self::Independent => rand_bf16(rng, batch * model_dim, 1.0 / 32.0),
            Self::Qwen4 => {
                // Nested batches use the same token rows for each sample.
                let mut rng = SmallRng::seed_from_u64(index as u64);
                let mut input = rand_bf16(&mut rng, batch * model_dim, 1.0 / 32.0);
                // Across the three Benchman oneoffs, verifier batches of 8 and 64 touch 28 and 65 routed experts
                // on average. Prefill batches of 128 and 1024 touch 123 and 190.
                // Wider trees and longer stretches of a prompt touch more distinct experts.
                let (strength, spread) = if batch <= 64 {
                    (1.65 - 0.0025 * batch as f32, 0.50)
                } else {
                    (0.93 - 0.04 * (batch as f32 / 128.0).log2(), 0.24)
                };
                let quantile = 2.0 * (index as f32 + 0.5) / samples as f32 - 1.0;
                let gain = strength * (spread * quantile).exp();
                let shared = input[..Self::SHARED_CHANNELS]
                    .iter()
                    .map(|w| bf16::from_f32(w.to_f32() * gain))
                    .collect::<Vec<_>>();
                for row in input.chunks_exact_mut(model_dim) {
                    row[..Self::SHARED_CHANNELS].copy_from_slice(&shared);
                }
                input
            },
        }
    }
}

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

#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_moe(c: &mut Criterion<FlopsAndBytes>) {
    for shape in [&QWEN4_M_SHAPE, &QWEN4_S_SHAPE, &INKLING_SHAPE, &QWEN38_FLASH_NEXT_SHAPE] {
        bench_moe_shape(c, shape, None);
    }
}

/// A verification pass under the tree expert rule (`MoeKernel::encode_tree_set`), or the same batches without it.
struct TreeSetVariant {
    name: &'static str,
    parameters: Option<MoeTreeSetParameters>,
}

/// Acceptance probabilities of the nodes of a speculation tree: the root, then falling as in the release tree of
/// Qwen4-35B-A3B-M (they sum to about 2.9 accepted tokens at 8 nodes).
fn tree_node_weights(batch: usize) -> Vec<f32> {
    const REACH: [f32; 16] =
        [1.0, 0.62, 0.38, 0.27, 0.2, 0.17, 0.14, 0.12, 0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04];
    REACH[..batch].to_vec()
}

/// `Metal/Kernel/MoeTreeSet/<model>/<variant>/<batch>`: the MoE layer of a tree verification pass without the rule,
/// with the set chosen and counted but the routes kept (`measure`: the cost of choosing) and with it applied, for both
/// rules. A threshold of 0 grows the set to its cap and an infinite one stops at k experts; a floor of 0 stops at the
/// first expert and a floor of 1 at the union of the nodes' own top-k (about 28 experts at 8 nodes). `measure` variants
/// at these ends separate the cost of a greedy step from the fixed cost of the rule.
#[uzu_bench(measurement = FlopsAndBytes)]
fn bench_moe_tree_set(c: &mut Criterion<FlopsAndBytes>) {
    let variant = |name, parameters| TreeSetVariant {
        name,
        parameters: Some(parameters),
    };
    let off = || TreeSetVariant {
        name: "off",
        parameters: None,
    };
    for variant in [
        off(),
        variant("measure-steps8", MoeTreeSetParameters::thresholds(f32::INFINITY, 64, false)),
        variant("measure-steps24", MoeTreeSetParameters::thresholds(0.0, 24, false)),
        variant("measure-0.01", MoeTreeSetParameters::thresholds(0.01, 64, false)),
        variant("apply-0.01", MoeTreeSetParameters::thresholds(0.01, 64, true)),
        variant("measure-floor0", MoeTreeSetParameters::mass_floor(0.0, false)),
        variant("measure-floor1", MoeTreeSetParameters::mass_floor(1.0, false)),
        variant("measure-floor0.9", MoeTreeSetParameters::mass_floor(0.9, false)),
        variant("apply-floor0.9", MoeTreeSetParameters::mass_floor(0.9, true)),
        variant("apply-floor0.7", MoeTreeSetParameters::mass_floor(0.7, true)),
        // Sets of a fixed size (a threshold of 0 never stops S): the pass time against the set size.
        variant("apply-steps8", MoeTreeSetParameters::thresholds(0.0, 8, true)),
        variant("apply-steps12", MoeTreeSetParameters::thresholds(0.0, 12, true)),
        variant("apply-steps16", MoeTreeSetParameters::thresholds(0.0, 16, true)),
        variant("apply-floor0.8", MoeTreeSetParameters::mass_floor(0.8, true)),
        variant("apply-floor0.95", MoeTreeSetParameters::mass_floor(0.95, true)),
        // The mass-floor rule's parts: the floor with linear gains, and logarithmic gains without a floor.
        variant(
            "measure-floor0.9-linear",
            MoeTreeSetParameters {
                log_gain: false,
                ..MoeTreeSetParameters::mass_floor(0.9, false)
            },
        ),
        variant(
            "measure-steps8-log",
            MoeTreeSetParameters {
                log_gain: true,
                ..MoeTreeSetParameters::thresholds(f32::INFINITY, 64, false)
            },
        ),
        // One step with linear gains (against measure-floor0: one step with logarithmic ones), and sets of 8 with
        // each part of the mass-floor rule alone (against apply-steps8).
        variant(
            "measure-steps1",
            MoeTreeSetParameters {
                min_size: Some(1),
                ..MoeTreeSetParameters::thresholds(f32::INFINITY, 64, false)
            },
        ),
        variant(
            "apply-steps8-log",
            MoeTreeSetParameters {
                log_gain: true,
                ..MoeTreeSetParameters::thresholds(0.0, 8, true)
            },
        ),
        variant(
            "apply-floor0.9-linear",
            MoeTreeSetParameters {
                log_gain: false,
                ..MoeTreeSetParameters::mass_floor(0.9, true)
            },
        ),
    ] {
        bench_moe_shape(c, &QWEN4_M_SHAPE, Some(variant));
    }
    for variant in [
        off(),
        variant("measure-0.01", MoeTreeSetParameters::thresholds(0.01, 64, false)),
        variant("apply-0.01", MoeTreeSetParameters::thresholds(0.01, 64, true)),
        variant("measure-floor0.9", MoeTreeSetParameters::mass_floor(0.9, false)),
        variant("apply-floor0.9", MoeTreeSetParameters::mass_floor(0.9, true)),
    ] {
        bench_moe_shape(c, &QWEN4_S_SHAPE, Some(variant));
    }
}

fn bench_moe_shape(
    c: &mut Criterion<FlopsAndBytes>,
    shape: &MoeShape,
    tree_set: Option<TreeSetVariant>,
) {
    let context = shared_metal_context();
    let model_dim = shape.model_dim as usize;
    let hidden_dim = shape.hidden_dim as usize;
    let up_n = 2 * hidden_dim;
    let num_shared = shape.shared as usize;
    let num_routed = shape.routed as usize;
    let has_shared_gate = shape.shared > 0;
    let mut rng = SmallRng::seed_from_u64(303);
    let router_weights = shape.routing_workload.weights(&mut rng, num_routed, model_dim);
    let router_bias = shape.has_router_bias.then(|| rand_bf16(&mut rng, num_routed, 1.0 / 16.0));
    let has_expert_bias = matches!(
        shape.routing_mode,
        MoeRoutingMode::SigmoidBiasGating | MoeRoutingMode::SigmoidBiasWeights | MoeRoutingMode::SigmoidBiasBoth
    );
    let expert_bias =
        has_expert_bias.then(|| (0..num_routed).map(|_| rng.random_range(-1e-3f32..1e-3f32)).collect::<Vec<_>>());
    let gate_w = has_shared_gate.then(|| rand_bf16(&mut rng, model_dim, 1.0 / 64.0));
    let expert_format = shape.expert_format;
    let (shared_experts, routed_experts): (Vec<MoeExpertConfig>, Vec<MoeExpertConfig>) = match expert_format {
        MoeExpertFormat::MiraiM => {
            (vec![MoeExpertConfig::MIRAI_M; num_shared], vec![MoeExpertConfig::MIRAI_M; num_routed])
        },
        MoeExpertFormat::MiraiS => {
            // Matches Qwen4-35B-A3B-S bit-width distribution (shared 5.0 bpw; routed mostly 2.0-3.0 bpw).
            let routed_up_rate = |e: usize| match (e * 100) / num_routed {
                0..71 => 2.0,
                71..95 => 2.5,
                95..99 => 3.0,
                _ => 3.5,
            };
            let routed_down_rate = |e: usize| match (e * 100) / num_routed {
                0..29 => 2.0,
                29..76 => 2.5,
                76..95 => 3.0,
                _ => 3.5,
            };
            let shared = (0..num_shared)
                .map(|_| {
                    MoeExpertConfig::mirai_s(
                        TailBitingEncoding::new(5.0, 0.033).unwrap(),
                        TailBitingEncoding::new(5.0, 0.033).unwrap(),
                    )
                })
                .collect();
            let routed = (0..num_routed)
                .map(|e| {
                    MoeExpertConfig::mirai_s(
                        TailBitingEncoding::new(routed_up_rate(e), 0.025).unwrap(),
                        TailBitingEncoding::new(routed_down_rate(e), 0.025).unwrap(),
                    )
                })
                .collect();
            (shared, routed)
        },
        MoeExpertFormat::Nvfp4 => (vec![MoeExpertConfig::NVFP4; num_shared], vec![MoeExpertConfig::NVFP4; num_routed]),
    };
    let mut projection =
        |configs: &[MoeExpertConfig], pick: fn(&MoeExpertConfig) -> MoeProjectionConfig, rows, cols| {
            if expert_format == MoeExpertFormat::MiraiS {
                let encodings: Vec<TailBitingEncoding> = configs
                    .iter()
                    .map(|c| match pick(c) {
                        MoeProjectionConfig::MiraiS(enc) => enc,
                        _ => unreachable!(),
                    })
                    .collect();
                ProjectionParameters::mirai_s(&mut rng, rows, cols, &encodings)
            } else {
                let experts = configs.len();
                (
                    rand_u8(&mut rng, experts * rows * (cols / 2)),
                    ProjectionParameters::random(&mut rng, expert_format, experts, rows, cols),
                )
            }
        };
    let (routed_up_w, routed_up_params) = projection(&routed_experts, |e| e.up, up_n, model_dim);
    let (routed_down_w, routed_down_params) = projection(&routed_experts, |e| e.down, model_dim, hidden_dim);
    let (shared_up_w, shared_up_params) =
        (num_shared > 0).then(|| projection(&shared_experts, |e| e.up, up_n, model_dim)).unzip();
    let (shared_down_w, shared_down_params) =
        (num_shared > 0).then(|| projection(&shared_experts, |e| e.down, model_dim, hidden_dim)).unzip();
    let sign_rows = if expert_format == MoeExpertFormat::MiraiS {
        num_shared + num_routed
    } else {
        1
    };
    let gpu_up_in_signs = (expert_format == MoeExpertFormat::MiraiS)
        .then(|| create_sign_buffer::<Metal>(&context, &rand_signs(&mut rng, model_dim)));
    let mut expert_signs = |n| {
        matches!(expert_format, MoeExpertFormat::MiraiM | MoeExpertFormat::MiraiS)
            .then(|| create_sign_buffer::<Metal>(&context, &rand_signs(&mut rng, n)))
    };
    let gpu_up_signs = expert_signs(sign_rows * up_n);
    let gpu_down_in_signs = expert_signs(sign_rows * hidden_dim);
    let gpu_down_out_signs = expert_signs(sign_rows * model_dim);

    struct WeightsSet {
        router: Buffer,
        router_bias: Option<Buffer>,
        expert_bias: Option<Buffer>,
        gate_w: Option<Buffer>,
        routed_up_w: Buffer,
        routed_up_params: ProjectionBuffers<Metal>,
        routed_down_w: Buffer,
        routed_down_params: ProjectionBuffers<Metal>,
        shared_up_w: Option<Buffer>,
        shared_up_params: Option<ProjectionBuffers<Metal>>,
        shared_down_w: Option<Buffer>,
        shared_down_params: Option<ProjectionBuffers<Metal>>,
    }
    let gate_bytes = gate_w.as_ref().map_or(0, Vec::len) * size_of::<bf16>();
    let router_bytes = (num_routed * model_dim + router_bias.as_ref().map_or(0, Vec::len)) * size_of::<bf16>()
        + expert_bias.as_ref().map_or(0, Vec::len) * size_of::<f32>()
        + gate_bytes;
    let expert_bytes_table: Vec<usize> = shared_experts
        .iter()
        .chain(&routed_experts)
        .map(|cfg| match (cfg.up, cfg.down) {
            (MoeProjectionConfig::MiraiS(up), MoeProjectionConfig::MiraiS(down)) => {
                up.layout.code_words(up_n as u32, model_dim as u32) as usize * size_of::<u32>()
                    + up_n * size_of::<half::f16>()
                    + down.layout.code_words(model_dim as u32, hidden_dim as u32) as usize * size_of::<u32>()
                    + model_dim * size_of::<half::f16>()
            },
            _ => {
                (routed_up_w.len() + routed_down_w.len() + routed_up_params.bytes() + routed_down_params.bytes())
                    / num_routed
            },
        })
        .collect();
    let shared_bytes: usize = expert_bytes_table[..num_shared].iter().sum();
    let routed_avg_bytes: usize = expert_bytes_table[num_shared..].iter().sum::<usize>() / num_routed;
    // Two FLOPs per multiply-add in the router, optional shared gate, and each active expert's gate, up and down.
    let router_flops = 2 * model_dim * (num_routed + usize::from(has_shared_gate));
    let expert_flops = 6 * model_dim * hidden_dim;
    let flops_per_token = router_flops + (num_shared + shape.top_k as usize) * expert_flops;
    let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::MoeKernel::new(
        &context,
        shape.model_dim,
        shape.hidden_dim,
        &shared_experts,
        &routed_experts,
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
    let decode_bytes = router_bytes + shared_bytes + shape.top_k as usize * routed_avg_bytes;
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
                routed_up_w: routed_up_weights,
                routed_up_params: routed_up_params.upload::<Metal>(&context),
                routed_down_w: routed_down_weights,
                routed_down_params: routed_down_params.upload::<Metal>(&context),
                shared_up_w: shared_up_weights,
                shared_up_params: shared_up_params.as_ref().map(|p| p.upload::<Metal>(&context)),
                shared_down_w: shared_down_weights,
                shared_down_params: shared_down_params.as_ref().map(|p| p.upload::<Metal>(&context)),
            }
        })
        .collect();

    let weights = |index: usize| MoeWeights {
        router_weights: &weight_sets[index].router,
        router_bias: weight_sets[index].router_bias.as_ref(),
        expert_bias: weight_sets[index].expert_bias.as_ref(),
        gate_weights: weight_sets[index].gate_w.as_ref(),
        routed_up_weights: &weight_sets[index].routed_up_w,
        routed_up_scales: &weight_sets[index].routed_up_params.scales,
        routed_up_zero_points: weight_sets[index].routed_up_params.zero_points.as_ref(),
        routed_up_global_scales: weight_sets[index].routed_up_params.global_scales.as_ref(),
        routed_down_weights: &weight_sets[index].routed_down_w,
        routed_down_scales: &weight_sets[index].routed_down_params.scales,
        routed_down_zero_points: weight_sets[index].routed_down_params.zero_points.as_ref(),
        routed_down_global_scales: weight_sets[index].routed_down_params.global_scales.as_ref(),
        shared_up_weights: weight_sets[index].shared_up_w.as_ref(),
        shared_up_scales: weight_sets[index].shared_up_params.as_ref().map(|p| &p.scales),
        shared_up_zero_points: weight_sets[index].shared_up_params.as_ref().and_then(|p| p.zero_points.as_ref()),
        shared_up_global_scales: weight_sets[index].shared_up_params.as_ref().and_then(|p| p.global_scales.as_ref()),
        shared_down_weights: weight_sets[index].shared_down_w.as_ref(),
        shared_down_scales: weight_sets[index].shared_down_params.as_ref().map(|p| &p.scales),
        shared_down_zero_points: weight_sets[index].shared_down_params.as_ref().and_then(|p| p.zero_points.as_ref()),
        shared_down_global_scales: weight_sets[index]
            .shared_down_params
            .as_ref()
            .and_then(|p| p.global_scales.as_ref()),
        up_input_signs: gpu_up_in_signs.as_ref(),
        up_output_signs: gpu_up_signs.as_ref(),
        down_input_signs: gpu_down_in_signs.as_ref(),
        down_output_signs: gpu_down_out_signs.as_ref(),
    };

    let group_name = match &tree_set {
        Some(variant) => format!("Metal/Kernel/MoeTreeSet/{}/{}", shape.name, variant.name),
        None => format!("Metal/Kernel/Moe/{}", shape.name),
    };
    let mut group = c.benchmark_group(&group_name);
    let batches: &[usize] = match &tree_set {
        Some(_) => &[8],
        None => &[1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    };
    for &batch in batches {
        let node_weights = create_buffer_with_data::<Metal, _>(&context, &tree_node_weights(batch.min(16)));
        let mut tree_set_stats = create_buffer_with_data::<Metal, u32>(&context, &[0; 4]);
        let input_count = match shape.routing_workload {
            RoutingWorkload::Qwen4 => 64,
            RoutingWorkload::Independent if batch <= 16 => 32,
            RoutingWorkload::Independent => 4,
        };
        let pool = context.create_allocation_pool();
        let allocate =
            || pool.allocate(batch * model_dim * size_of::<bf16>(), |size| context.create_buffer_gpu(size)).unwrap();
        let mut gpu_inputs: Vec<ScratchBuffer> = (0..input_count)
            .map(|index| {
                let mut scratch = allocate();
                scratch.copyin(&shape.routing_workload.input(&mut rng, batch, model_dim, index, input_count));
                scratch
            })
            .collect();
        if matches!(shape.routing_workload, RoutingWorkload::Qwen4) {
            gpu_inputs.shuffle(&mut rng);
        }
        let mut output = allocate();
        let ids_per_input = batch * (num_shared + shape.top_k as usize);
        let id_bytes = ids_per_input * size_of::<u32>();
        let id_range = |i: usize| i * id_bytes..(i + 1) * id_bytes;
        let mut expert_ids = context.create_buffer_gpu(input_count * id_bytes).unwrap();
        let tree_set_parameters = tree_set.as_ref().and_then(|variant| variant.parameters);
        let mut encode = |step: usize, expert_ids: &mut Buffer, cb: &mut _| {
            let i = step % gpu_inputs.len();
            kernel
                .encode_routed(
                    &gpu_inputs[i],
                    weights(step % weight_sets.len()),
                    &mut output,
                    batch as u32,
                    expert_ids.subrange_mut(id_range(i)),
                    tree_set_parameters.map(|parameters| MoeTreeSet {
                        node_weights: &node_weights,
                        stats: &mut tree_set_stats,
                        parameters,
                    }),
                    cb,
                )
                .unwrap();
        };

        // Measure which experts the timed inputs select. Count each expert's weights once per dispatch.
        const DISPATCHES_PER_COMMAND_BUFFER: usize = 16;
        for start in (0..input_count).step_by(DISPATCHES_PER_COMMAND_BUFFER) {
            let mut cb = context.create_command_buffer(Some(&group_name), None).unwrap();
            for i in start..(start + DISPATCHES_PER_COMMAND_BUFFER).min(input_count) {
                encode(i, &mut expert_ids, &mut cb);
            }
            block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        }
        let distinct_bytes: usize = expert_ids
            .as_slice::<u32>()
            .chunks_exact(ids_per_input)
            .map(|ids| {
                let mut used = vec![false; num_shared + num_routed];
                for &expert in ids {
                    used[expert as usize] = true;
                }
                used.into_iter()
                    .enumerate()
                    .filter_map(|(e, seen)| seen.then_some(expert_bytes_table[e]))
                    .sum::<usize>()
            })
            .sum();
        let expert_bytes_per_batch = (distinct_bytes + input_count / 2) / input_count;
        group.throughput(Throughput::ElementsAndBytes {
            elements: batch as u64 * flops_per_token as u64,
            bytes: (router_bytes + expert_bytes_per_batch) as u64,
        });

        let id = BenchmarkId::from_parameter(batch);
        let bench_name = format!("{group_name}/{batch}");
        let mut step = 0usize;
        group.bench_function(id, |b| {
            b.iter_custom(|mut iters| {
                let mut total = Duration::ZERO;
                while iters > 0 {
                    let count = iters.min(DISPATCHES_PER_COMMAND_BUFFER as u64);
                    let _capture = CAPTURE_MATCHER.capture::<Metal>(&context, &bench_name).unwrap();
                    let mut cb = context.create_command_buffer(Some(&bench_name), None).unwrap();
                    for _ in 0..count {
                        encode(step, &mut expert_ids, &mut cb);
                        step += 1;
                    }
                    let completed = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
                    total += completed.gpu_execution_time().unwrap();
                    iters -= count;
                }
                total
            });
        });
        // The rule's own counts over every dispatch above (the dispatches have all completed).
        if tree_set_parameters.is_some() {
            let stats = tree_set_stats.as_slice::<u32>();
            let dispatches = f64::from(stats[3].max(1));
            eprintln!(
                "{bench_name}: mean set {:.2}, own union {:.2}, routed experts read {:.2}",
                f64::from(stats[0]) / dispatches,
                f64::from(stats[1]) / dispatches,
                expert_bytes_per_batch as f64 / routed_avg_bytes as f64,
            );
        }
    }
    group.finish();
}
