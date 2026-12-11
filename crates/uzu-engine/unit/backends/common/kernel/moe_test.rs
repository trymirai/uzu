use futures::executor::block_on;
use half::bf16;
use proptest::prelude::*;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rstest::rstest;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel, MoeTreeSet, MoeTreeSetParameters},
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::{
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend,
            submit_command_buffer,
        },
        moe::{ProjectionParameters, trellis_codebooks},
        proptest::{ComparableTestResults, TestContextes, TestResults, for_each_context},
    },
};

struct MoeTestResults(Vec<bf16>);

impl ComparableTestResults for MoeTestResults {
    fn compare(
        backend: &str,
        actual: &MoeTestResults,
        reference: &MoeTestResults,
    ) -> Result<(), TestCaseError> {
        prop_assert_eq!(actual.0.len(), reference.0.len(), "{} output length mismatch", backend);
        let atol = 2e-2f32;
        let rtol = 2e-2f32;
        for (i, (&got, &expected)) in actual.0.iter().zip(reference.0.iter()).enumerate() {
            let g = got.to_f32();
            let e = expected.to_f32();
            let err = (g - e).abs();
            prop_assert!(err.is_finite(), "{} non-finite output at {}: got={} expected={}", backend, i, g, e);
            let limit = atol + rtol * e.abs();
            prop_assert!(
                err <= limit,
                "{} doesn't match cpu at {}: got={} expected={} err={} limit={}",
                backend,
                i,
                g,
                e,
                err,
                limit
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct MoeCase {
    model_dim: u32,
    hidden_dim: u32,
    num_shared_experts: u32,
    num_routed_total_experts: u32,
    num_routed_active_experts: u32,
    has_shared_gate: bool,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    weight_scale: f32,
    activation: MoeExpertActivation,
    expert_format: MoeExpertFormat,
    batch_dim: u32,
    seed: u64,
}

struct ExpertData {
    up_weights: Vec<u8>,
    up_params: ProjectionParameters,
    down_weights: Vec<u8>,
    down_params: ProjectionParameters,
}

struct MoeTestData {
    input: Vec<bf16>,
    router_weights: Vec<bf16>,
    router_bias: Option<Vec<bf16>>,
    expert_bias: Option<Vec<f32>>,
    gate: Option<Vec<bf16>>,
    routed: ExpertData,
    shared: Option<ExpertData>,
    up_output_signs: Vec<i32>,
    down_input_signs: Vec<i32>,
    down_output_signs: Vec<i32>,
    input_signs: Option<Vec<i32>>,
}

fn rand_bf16(
    rng: &mut SmallRng,
    len: usize,
    scale: f32,
) -> Vec<bf16> {
    (0..len).map(|_| bf16::from_f32(rng.random_range(-1.0f32..1.0f32) * scale)).collect()
}

fn rand_u8(
    rng: &mut SmallRng,
    len: usize,
) -> Vec<u8> {
    (0..len).map(|_| rng.random::<u8>()).collect()
}

fn rand_signs(
    rng: &mut SmallRng,
    len: usize,
) -> Vec<i32> {
    (0..len)
        .map(|_| {
            if rng.random::<bool>() {
                1
            } else {
                -1
            }
        })
        .collect()
}

fn generate_experts(
    rng: &mut SmallRng,
    num_experts: usize,
    format: MoeExpertFormat,
    model_dim: usize,
    hidden_dim: usize,
    shared: bool,
) -> ExpertData {
    let up_n = 2 * hidden_dim;
    if format == MoeExpertFormat::MiraiS {
        let bits = |offset: usize| {
            move |expert: usize| {
                if shared {
                    10
                } else {
                    3 + ((expert + offset) % 8) as u32
                }
            }
        };
        let (up_weights, up_params) =
            ProjectionParameters::trellis_projection(rng, num_experts, up_n, model_dim, 0.02, bits(0));
        let (down_weights, down_params) =
            ProjectionParameters::trellis_projection(rng, num_experts, model_dim, hidden_dim, 0.1, bits(3));
        return ExpertData {
            up_weights,
            up_params,
            down_weights,
            down_params,
        };
    }
    ExpertData {
        up_weights: rand_u8(rng, num_experts * up_n * (model_dim / 2)),
        up_params: ProjectionParameters::random(rng, format, num_experts, up_n, model_dim),
        down_weights: rand_u8(rng, num_experts * model_dim * (hidden_dim / 2)),
        down_params: ProjectionParameters::random(rng, format, num_experts, model_dim, hidden_dim),
    }
}

fn generate_data(case: &MoeCase) -> MoeTestData {
    let mut rng = SmallRng::seed_from_u64(case.seed);
    let batch = case.batch_dim as usize;
    let model_dim = case.model_dim as usize;
    let hidden_dim = case.hidden_dim as usize;
    let num_shared = case.num_shared_experts as usize;
    let num_routed = case.num_routed_total_experts as usize;

    let router_weights = rand_bf16(&mut rng, num_routed * model_dim, 1.0 / 64.0);
    let router_bias = case.has_router_bias.then(|| rand_bf16(&mut rng, num_routed, 1.0 / 16.0));
    let has_expert_bias = matches!(
        case.routing_mode,
        MoeRoutingMode::SigmoidBiasGating | MoeRoutingMode::SigmoidBiasWeights | MoeRoutingMode::SigmoidBiasBoth
    );
    let expert_bias =
        has_expert_bias.then(|| (0..num_routed).map(|_| rng.random_range(-0.5f32..0.5f32)).collect::<Vec<_>>());
    let gate = case.has_shared_gate.then(|| rand_bf16(&mut rng, model_dim, 1.0 / 16.0));
    MoeTestData {
        input: rand_bf16(&mut rng, batch * model_dim, 1.0 / 32.0),
        router_weights,
        router_bias,
        expert_bias,
        gate,
        routed: generate_experts(&mut rng, num_routed, case.expert_format, model_dim, hidden_dim, false),
        shared: (num_shared > 0)
            .then(|| generate_experts(&mut rng, num_shared, case.expert_format, model_dim, hidden_dim, true)),
        up_output_signs: rand_signs(&mut rng, 2 * hidden_dim),
        down_input_signs: rand_signs(&mut rng, hidden_dim),
        down_output_signs: rand_signs(&mut rng, model_dim),
        input_signs: (case.expert_format == MoeExpertFormat::MiraiS).then(|| rand_signs(&mut rng, model_dim)),
    }
}

fn run_moe_backend<B: Backend>(
    context: &B::Context,
    case: &MoeCase,
    data: &MoeTestData,
) -> Result<MoeTestResults, TestCaseError> {
    run_moe_backend_with::<B>(context, case, data, None).map(|(output, _)| output)
}

/// [`run_moe_backend`] that encodes through [`MoeKernel::encode_tree_set`] when given the rows' acceptance weights and
/// the rule's parameters; also returns the rule's counters (zeros without it).
fn run_moe_backend_with<B: Backend>(
    context: &B::Context,
    case: &MoeCase,
    data: &MoeTestData,
    tree_set: Option<(&[f32], MoeTreeSetParameters)>,
) -> Result<(MoeTestResults, Vec<u32>), TestCaseError> {
    let kernel = <B::Kernels as Kernels>::MoeKernel::new(
        context,
        case.model_dim,
        case.hidden_dim,
        case.num_shared_experts,
        case.num_routed_total_experts,
        case.num_routed_active_experts,
        case.has_shared_gate,
        case.has_router_bias,
        case.routing_mode,
        case.weight_scale,
        case.activation,
        case.expert_format,
    )
    .map_err(|e| TestCaseError::fail(format!("MoeKernel::new failed: {e}")))?;

    let mut router_weights = create_buffer_with_data::<B, _>(context, &data.router_weights);
    let router_bias = data.router_bias.as_ref().map(|b| create_buffer_with_data::<B, _>(context, b));
    let expert_bias = data.expert_bias.as_ref().map(|b| create_buffer_with_data::<B, _>(context, b));
    let gate = data.gate.as_ref().map(|g| create_buffer_with_data::<B, _>(context, g));

    let mut routed_up_weights = create_buffer_with_data::<B, _>(context, &data.routed.up_weights);
    let routed_up = data.routed.up_params.upload::<B>(context);
    let mut routed_down_weights = create_buffer_with_data::<B, _>(context, &data.routed.down_weights);
    let routed_down = data.routed.down_params.upload::<B>(context);

    let mut shared = data.shared.as_ref().map(|s| {
        (
            create_buffer_with_data::<B, _>(context, &s.up_weights),
            s.up_params.upload::<B>(context),
            create_buffer_with_data::<B, _>(context, &s.down_weights),
            s.down_params.upload::<B>(context),
        )
    });
    let nvfp4 = case.expert_format == MoeExpertFormat::Nvfp4;
    let up_output_signs = create_buffer_with_data::<B, _>(context, &data.up_output_signs);
    let down_input_signs = create_buffer_with_data::<B, _>(context, &data.down_input_signs);
    let down_output_signs = create_buffer_with_data::<B, _>(context, &data.down_output_signs);
    let mirai_m = case.expert_format == MoeExpertFormat::MiraiM;
    let input_signs = data.input_signs.as_ref().map(|signs| create_buffer_with_data::<B, _>(context, signs));
    let codebooks = input_signs.is_some().then(|| create_buffer_with_data::<B, _>(context, &trellis_codebooks()));

    let (shared_up_mut, shared_down_mut) = match shared.as_mut() {
        Some(s) => (Some(&mut s.0), Some(&mut s.2)),
        None => (None, None),
    };
    block_on(kernel.prepare_weights(
        &mut router_weights,
        &mut routed_up_weights,
        &mut routed_down_weights,
        shared_up_mut,
        shared_down_mut,
        context,
    ))
    .map_err(|e| TestCaseError::fail(format!("prepare_weights failed: {e}")))?;

    let input_global = create_buffer_with_data::<B, _>(context, &data.input);
    let decoy_input: Vec<bf16> = data.input.iter().rev().copied().collect();
    let decoy_global = create_buffer_with_data::<B, _>(context, &decoy_input);
    let mut output_global = create_buffer::<B, bf16>(context, (case.batch_dim * case.model_dim) as usize);

    let mut cb = context.create_command_buffer(None, None).unwrap();
    let mut scratch_in = cb.allocate_scratch_for_shape(&[case.batch_dim, case.model_dim], DataType::BF16).unwrap();
    let mut scratch_decoy = cb.allocate_scratch_for_shape(&[case.batch_dim, case.model_dim], DataType::BF16).unwrap();
    let mut scratch_out = cb.allocate_scratch_for_shape(&[case.batch_dim, case.model_dim], DataType::BF16).unwrap();
    cb.encode_copy(&input_global, &mut scratch_in);
    cb.encode_copy(&decoy_global, &mut scratch_decoy);

    let weights = || MoeWeights {
        router_weights: &router_weights,
        router_bias: router_bias.as_ref(),
        expert_bias: expert_bias.as_ref(),
        gate_weights: gate.as_ref(),
        routed_up_weights: &routed_up_weights,
        routed_up_scales: &routed_up.scales,
        routed_up_zero_points: routed_up.zero_points.as_ref(),
        routed_up_global_scales: routed_up.global_scales.as_ref(),
        routed_down_weights: &routed_down_weights,
        routed_down_scales: &routed_down.scales,
        routed_down_zero_points: routed_down.zero_points.as_ref(),
        routed_down_global_scales: routed_down.global_scales.as_ref(),
        shared_up_weights: shared.as_ref().map(|s| &s.0),
        shared_up_scales: shared.as_ref().map(|s| &s.1.scales),
        shared_up_zero_points: shared.as_ref().and_then(|s| s.1.zero_points.as_ref()),
        shared_up_global_scales: shared.as_ref().and_then(|s| s.1.global_scales.as_ref()),
        shared_down_weights: shared.as_ref().map(|s| &s.2),
        shared_down_scales: shared.as_ref().map(|s| &s.3.scales),
        shared_down_zero_points: shared.as_ref().and_then(|s| s.3.zero_points.as_ref()),
        shared_down_global_scales: shared.as_ref().and_then(|s| s.3.global_scales.as_ref()),
        up_output_signs: mirai_m.then_some(&up_output_signs),
        down_input_signs: (!nvfp4).then_some(&down_input_signs),
        down_output_signs: mirai_m.then_some(&down_output_signs),
        input_signs: input_signs.as_ref(),
        codebooks: codebooks.as_ref(),
    };
    let node_weights = tree_set.map(|(weights, _)| create_buffer_with_data::<B, f32>(context, weights));
    let mut stats = create_buffer_with_data::<B, u32>(context, &[0; 4]);
    // The kernel must not depend on what an earlier dispatch left in the scratch memory it gets back from the pool.
    for input in [&scratch_decoy, &scratch_in] {
        match (tree_set, &node_weights) {
            (Some((_, parameters)), Some(node_weights)) => kernel.encode_tree_set(
                input,
                weights(),
                &mut scratch_out,
                case.batch_dim,
                Some(MoeTreeSet {
                    node_weights,
                    stats: &mut stats,
                    parameters,
                }),
                &mut cb,
            ),
            _ => kernel.encode(input, weights(), &mut scratch_out, case.batch_dim, &mut cb),
        }
        .map_err(|e| TestCaseError::fail(format!("MoeKernel::encode failed: {e}")))?;
    }
    cb.encode_copy(&scratch_out, &mut output_global);
    submit_command_buffer(cb);

    Ok((MoeTestResults(buffer_to_vec::<B, bf16>(context, &output_global)), buffer_to_vec::<B, u32>(context, &stats)))
}

fn check_case(
    contextes: &TestContextes,
    case: &MoeCase,
) -> Result<(), TestCaseError> {
    let data = generate_data(case);
    for_each_context!(contextes, |context: C| run_moe_backend::<<C as Context>::Backend>(context, case, &data))
        .compare_results()
}

#[rstest]
#[test_attr(uzu_test)]
#[case::qwen4_35b_a3b_m(2048, 512, 1, 256, 8, true, false, MoeRoutingMode::Softmax, 1.0, &[1, 2, 3, 4, 5, 16])]
#[case::inkling_2_mini_mirai_m(2304, 1152, 0, 128, 8, false, false, MoeRoutingMode::SigmoidBiasGating, 8.0, &[1, 2, 5, 16])]
#[case::qwen3_8_flash_next(2560, 640, 1, 512, 10, true, false, MoeRoutingMode::Softmax, 1.0, &[1, 3, 8])]
#[case::lfm2_moe(2048, 512, 0, 32, 4, false, false, MoeRoutingMode::SigmoidBiasGating, 1.0, &[1, 5])]
#[case::gpt_oss_linear_bias(288, 96, 0, 32, 4, false, true, MoeRoutingMode::Softmax, 1.0, &[1, 5, 17])]
#[case::flint_sigmoid(288, 128, 2, 64, 6, false, false, MoeRoutingMode::Sigmoid, 1.0, &[1, 5])]
#[case::sigmoid_bias_weights(288, 64, 1, 20, 4, true, false, MoeRoutingMode::SigmoidBiasWeights, 1.0, &[1, 5])]
#[case::sigmoid_bias_both(288, 64, 1, 20, 4, false, false, MoeRoutingMode::SigmoidBiasBoth, 2.5, &[1, 5])]
#[case::single_hidden_hadamard_block(288, 32, 2, 20, 4, true, true, MoeRoutingMode::Softmax, 1.0, &[1, 2, 3, 4, 5, 21])]
#[case::min_routed_count(288, 32, 1, 1, 1, true, false, MoeRoutingMode::Softmax, 1.0, &[1, 3, 5])]
#[case::many_shared_experts(288, 32, 36, 16, 4, false, false, MoeRoutingMode::Sigmoid, 1.0, &[1, 8])]
#[case::many_active_small_routed(288, 32, 2, 48, 40, true, false, MoeRoutingMode::SigmoidBiasGating, 1.5, &[1, 5])]
#[case::many_active_large_routed(288, 32, 2, 300, 40, false, true, MoeRoutingMode::Softmax, 1.0, &[1, 5])]
#[case::max_active_experts(288, 32, 40, 256, 216, true, false, MoeRoutingMode::Sigmoid, 1.0, &[1, 5])]
#[case::max_batch_1024(288, 32, 1, 16, 2, true, false, MoeRoutingMode::Softmax, 1.0, &[1024])]
#[case::max_batch_4096(320, 64, 1, 16, 2, true, false, MoeRoutingMode::Softmax, 1.0, &[4096])]
#[case::ragged_nax_panels(2016, 128, 1, 62, 2, true, true, MoeRoutingMode::SigmoidBiasGating, 8.0, &[21])]
#[case::large_routed_count(1152, 64, 3, 1004, 8, false, true, MoeRoutingMode::SigmoidBiasBoth, 1.0, &[1, 3])]
fn test_moe_shapes(
    #[case] model_dim: u32,
    #[case] hidden_dim: u32,
    #[case] num_shared_experts: u32,
    #[case] num_routed_total_experts: u32,
    #[case] num_routed_active_experts: u32,
    #[case] has_shared_gate: bool,
    #[case] has_router_bias: bool,
    #[case] routing_mode: MoeRoutingMode,
    #[case] weight_scale: f32,
    #[case] batches: &[u32],
) {
    let contextes = TestContextes::new();
    for (idx, &batch_dim) in batches.iter().enumerate() {
        let case = MoeCase {
            model_dim,
            hidden_dim,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation: MoeExpertActivation::SWIGLU,
            expert_format: MoeExpertFormat::MiraiM,
            batch_dim,
            seed: 1000 + idx as u64,
        };
        check_case(&contextes, &case).unwrap();
    }
}

#[uzu_test]
fn test_moe_nvfp4() {
    let contexts = TestContextes::new();
    for batch_dim in [1, 3, 8, 32, 67] {
        let case = MoeCase {
            model_dim: 352,
            hidden_dim: 96,
            num_shared_experts: 0,
            num_routed_total_experts: 8,
            num_routed_active_experts: 2,
            has_shared_gate: false,
            has_router_bias: false,
            routing_mode: MoeRoutingMode::SigmoidBiasGating,
            weight_scale: 8.0,
            expert_format: MoeExpertFormat::Nvfp4,
            activation: MoeExpertActivation {
                gate_soft_cap: Some(4.0),
                up_soft_cap: Some(25.0),
                ..MoeExpertActivation::SWIGLU
            },
            batch_dim,
            seed: 1901 + u64::from(batch_dim),
        };
        check_case(&contexts, &case).unwrap();
        check_case(
            &contexts,
            &MoeCase {
                num_shared_experts: 1,
                has_shared_gate: true,
                ..case
            },
        )
        .unwrap();
    }
}

#[uzu_test]
fn test_nvfp4_weight_encoding() {
    let contexts = TestContextes::new();
    let case = MoeCase {
        model_dim: 288,
        hidden_dim: 32,
        num_shared_experts: 0,
        num_routed_total_experts: 2,
        num_routed_active_experts: 1,
        has_shared_gate: false,
        has_router_bias: false,
        routing_mode: MoeRoutingMode::Softmax,
        weight_scale: 1.0,
        expert_format: MoeExpertFormat::Nvfp4,
        activation: MoeExpertActivation {
            act_type: ActivationType::IDENTITY,
            ..MoeExpertActivation::SWIGLU
        },
        batch_dim: 1,
        seed: 2026,
    };
    let mut data = generate_data(&case);
    data.input.fill(bf16::ZERO);
    for (k, v) in [(0, 1.), (1, 2.), (16, 1.)] {
        data.input[k] = bf16::from_f32(v);
    }
    data.router_weights.fill(bf16::ZERO);
    data.router_weights[1] = -bf16::ONE;
    data.router_weights[288 + 1] = bf16::ONE;

    let expert = &mut data.routed;
    expert.up_weights.fill(0);
    expert.down_weights.fill(0);
    expert.up_params.scales.fill(0);
    expert.down_params.scales.fill(0);
    expert.up_params.global_scales.as_mut().unwrap()[1] = 0.5;
    expert.down_params.global_scales.as_mut().unwrap()[1] = 1. / 128.;

    // Expert 1 sees raw (1, 2, ..., 1). Its up and gate values are both exactly one.
    let up = &mut expert.up_weights[64 * 144..];
    up[0] = 0xb7; // (6, -1.5)
    up[8] = 4; // 2 in the second scale group
    up[32 * 144] = 2; // gate, 1
    let scales = &mut expert.up_params.scales[64 * 18..];
    scales[0] = 0x30; // 0.5
    scales[1] = 0x28; // 0.25
    scales[32 * 18] = 0x40; // 2

    let down = &mut expert.down_weights[288 * 16..];
    down[0] = 13; // -3
    down[16] = 6; // 4
    let scales = &mut expert.down_params.scales[288 * 2..];
    scales[0] = 0x7e; // 448
    scales[2] = 1; // 2^-9
    let check = |result: MoeTestResults| {
        assert_eq!(result.0[0], bf16::from_f32(-10.5));
        assert_eq!(result.0[1], bf16::from_f32(4. / (512. * 128.)));
        assert!(result.0[2..].iter().all(|&v| v == bf16::ZERO));
    };
    check(run_moe_backend::<Cpu>(&contexts.cpu, &case, &data).unwrap());
    for_each_non_cpu_backend!(|B| check(run_moe_backend::<B>(&create_context::<B>(), &case, &data).unwrap()));
}

#[rstest]
#[test_attr(uzu_test)]
#[case::silu(ActivationType::SILU, None, -1.5 / (1.0 + 3.0_f32.exp()))]
#[case::capped_silu(ActivationType::SILU, Some(0.5), 0.5 * (-3.0_f32).tanh() / (1.0 + 3.0_f32.exp()))]
#[case::gelu_exact(ActivationType::GELUExact, None, -0.1002108)]
#[case::gelu_approx(ActivationType::GELUApprox, None, -0.10042842)]
#[case::identity(ActivationType::IDENTITY, None, -1.5)]
#[case::sigmoid(ActivationType::SIGMOID, None, 1.0 / (1.0 + 1.5_f32.exp()))]
fn test_moe_expert_activation(
    #[case] act_type: ActivationType,
    #[case] gate_soft_cap: Option<f32>,
    #[case] expected_gate: f32,
) {
    let contexts = TestContextes::new();
    let case = MoeCase {
        model_dim: 288,
        hidden_dim: 32,
        num_shared_experts: 1,
        num_routed_total_experts: 1,
        num_routed_active_experts: 1,
        has_shared_gate: true,
        has_router_bias: false,
        routing_mode: MoeRoutingMode::SigmoidBiasGating,
        weight_scale: 2.0,
        expert_format: MoeExpertFormat::MiraiM,
        activation: MoeExpertActivation {
            act_type,
            alpha: 2.0,
            gate_clipping: Some((-1.5, f32::INFINITY)),
            up_clipping: Some((f32::NEG_INFINITY, 1.0)),
            gate_soft_cap,
            up_soft_cap: Some(0.75),
        },
        batch_dim: 5,
        seed: 0,
    };
    let mut data = generate_data(&case);
    data.input.fill(bf16::ZERO);
    for row in data.input.chunks_exact_mut(case.model_dim as usize) {
        row[0] = bf16::ONE;
    }
    let gate = data.gate.as_mut().unwrap();
    gate.fill(bf16::ZERO);
    gate[0] = bf16::from_f32(-1.5);
    data.router_weights.fill(bf16::ZERO);
    data.expert_bias.as_mut().unwrap().fill(16_777_216.0);
    data.up_output_signs.fill(1);
    data.up_output_signs[case.hidden_dim as usize..].fill(-1);
    data.down_input_signs.fill(1);
    data.down_output_signs.fill(1);
    for experts in [&mut data.routed, data.shared.as_mut().unwrap()] {
        experts.up_weights.fill(0);
        experts.up_weights[0] = 8;
        experts.up_weights[case.hidden_dim as usize * case.model_dim as usize / 2] = 12;
        experts.down_weights.fill(0);
        experts.down_weights[0] = 1;
        experts.up_params.scales.as_chunks_mut::<2>().0.fill(bf16::ONE.to_le_bytes());
        experts.down_params.scales.as_chunks_mut::<2>().0.fill(bf16::ONE.to_le_bytes());
        experts.up_params.zero_points.as_mut().unwrap().fill(0);
        experts.down_params.zero_points.as_mut().unwrap().fill(0);
    }

    // NOTE: H32 spreads the two projection values across each hidden row. After clipping they are 1 and -1.5.
    let capped_up = 0.75 * (1.0_f32 / 0.75).tanh();
    // The gate and the input share a basis: dot(e0, gate) = -1.5.
    let shared_score = 1.0 / (1.0 + 1.5_f32.exp());
    let expected = capped_up * expected_gate * (shared_score + 2.0 * 0.5 / (0.5 + 1e-6));
    let check = |result: MoeTestResults| {
        for row in result.0.chunks_exact(case.model_dim as usize) {
            for (i, value) in row.iter().enumerate() {
                let target = if i < 32 {
                    expected
                } else {
                    0.0
                };
                assert!(
                    (value.to_f32() - target).abs() <= 0.01 * target.abs() + 1e-6,
                    "channel {i}: {value} vs {target}"
                );
            }
        }
    };
    check(run_moe_backend::<Cpu>(&contexts.cpu, &case, &data).unwrap());
    for_each_non_cpu_backend!(|B| check(run_moe_backend::<B>(&create_context::<B>(), &case, &data).unwrap()));
}

fn moe_case() -> impl Strategy<Value = MoeCase> {
    const MAX_WEIGHT_ELEMENTS: u64 = 96 * 1024 * 1024;
    const MAX_CPU_WORK: u64 = 64 * 1024 * 1024;

    let routing_mode = prop_oneof![
        Just(MoeRoutingMode::Softmax),
        Just(MoeRoutingMode::Sigmoid),
        Just(MoeRoutingMode::SigmoidBiasGating),
        Just(MoeRoutingMode::SigmoidBiasWeights),
        Just(MoeRoutingMode::SigmoidBiasBoth),
    ];
    let weight_scale = prop_oneof![Just(1.0f32), Just(2.5f32), Just(8.0f32)];
    let num_shared = prop_oneof![
        8 => 0u32..=3,
        1 => 33u32..=40,
    ];
    let num_routed = prop_oneof![1u32..=64, 65u32..=256, 257u32..=1024];
    let batch_dim = prop_oneof![Just(1u32), 2u32..=4, 5u32..=32, 33u32..=128, 129u32..=1024];

    (
        num_shared,
        num_routed,
        any::<bool>(),
        any::<bool>(),
        routing_mode,
        weight_scale,
        batch_dim,
        any::<u64>().no_shrink(),
    )
        .prop_flat_map(
            |(
                num_shared_experts,
                num_routed_total_experts,
                shared_gate_coin,
                has_router_bias,
                routing_mode,
                weight_scale,
                batch_dim,
                seed,
            )| {
                let has_shared_gate = num_shared_experts > 0 && shared_gate_coin;
                let max_active = num_routed_total_experts.min(256 - num_shared_experts).min(64);
                let num_active = if max_active > 8 {
                    prop_oneof![1u32..=8, 9u32..=max_active].boxed()
                } else {
                    (1u32..=max_active).boxed()
                };
                num_active.prop_flat_map(move |num_routed_active_experts| {
                    let num_total = (num_shared_experts + num_routed_total_experts) as u64;
                    let active = (num_shared_experts + num_routed_active_experts) as u64;
                    let max_product = (MAX_WEIGHT_ELEMENTS / num_total).min(MAX_CPU_WORK / (batch_dim as u64 * active));
                    let max_m_blocks = ((max_product / 32) / 32).clamp(1, 128) as u32;
                    (1u32..=max_m_blocks).prop_flat_map(move |m_blocks| {
                        let model_dim = m_blocks * 32;
                        let max_h_blocks = ((max_product / model_dim as u64) / 32).clamp(1, 64) as u32;
                        (1u32..=max_h_blocks).prop_map(move |h_blocks| MoeCase {
                            model_dim,
                            hidden_dim: h_blocks * 32,
                            num_shared_experts,
                            num_routed_total_experts,
                            num_routed_active_experts,
                            has_shared_gate,
                            has_router_bias,
                            routing_mode,
                            weight_scale,
                            activation: MoeExpertActivation::SWIGLU,
                            expert_format: MoeExpertFormat::MiraiM,
                            batch_dim,
                            seed,
                        })
                    })
                })
            },
        )
        .prop_filter("supported router shape", |case| {
            case.model_dim > 256 && case.num_shared_experts + case.num_routed_total_experts > 1
        })
}

#[uzu_test]
fn test_moe_prop() {
    let contextes = TestContextes::new();
    let cases = std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(16);

    proptest!(ProptestConfig::with_cases(cases), |(case in moe_case())| {
        check_case(&contextes, &case)?;
    });
}

/// Checked against the CPU reference within 2% of each token's largest output.
#[uzu_test]
fn test_moe_mirai_s() {
    for_each_non_cpu_backend!(|B| check_mirai_s::<B>());
}

fn check_mirai_s<B: Backend>() {
    let contextes = TestContextes::new();
    let context = create_context::<B>();
    for (idx, batch_dim) in [1, 2, 4, 5, 8, 16, 64, 512].into_iter().enumerate() {
        let case = MoeCase {
            model_dim: 2048,
            hidden_dim: 512,
            num_shared_experts: 1,
            num_routed_total_experts: 256,
            num_routed_active_experts: 8,
            has_shared_gate: true,
            has_router_bias: false,
            routing_mode: MoeRoutingMode::Softmax,
            weight_scale: 1.0,
            activation: MoeExpertActivation::SWIGLU,
            expert_format: MoeExpertFormat::MiraiS,
            batch_dim,
            seed: 3000 + idx as u64,
        };
        let data = generate_data(&case);
        let cpu = run_moe_backend::<Cpu>(contextes.cpu.as_ref(), &case, &data).unwrap();
        let actual = run_moe_backend::<B>(&context, &case, &data).unwrap();
        for (token, (got, expected)) in
            actual.0.as_chunks::<2048>().0.iter().zip(cpu.0.as_chunks::<2048>().0).enumerate()
        {
            let limit = 2e-2 * expected.iter().map(|v| v.to_f32().abs()).fold(0.0, f32::max);
            for (column, (g, e)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (g.to_f32() - e.to_f32()).abs() <= limit,
                    "batch {batch_dim} token {token} column {column}: {g} vs {e}, limit {limit}"
                );
            }
        }
    }
}

struct MoeTreeSetResults {
    output: MoeTestResults,
    stats: Vec<u32>,
}

impl ComparableTestResults for MoeTreeSetResults {
    fn compare(
        backend: &str,
        actual: &MoeTreeSetResults,
        reference: &MoeTreeSetResults,
    ) -> Result<(), TestCaseError> {
        // Set size, union of own top-k, distinct routed experts and passes: integers, equal when the sets are.
        prop_assert_eq!(&actual.stats, &reference.stats, "{} tree rule counters differ from cpu", backend);
        MoeTestResults::compare(backend, &actual.output, &reference.output)
    }
}

/// Qwen4-35B-A3B's MoE layer with router logits spread like a trained router's (random data gives near-equal logits).
fn qwen4_tree_case(
    batch_dim: u32,
    seed: u64,
) -> (MoeCase, MoeTestData) {
    qwen4_tree_case_with(batch_dim, seed, MoeExpertFormat::MiraiM)
}

fn qwen4_tree_case_with(
    batch_dim: u32,
    seed: u64,
    expert_format: MoeExpertFormat,
) -> (MoeCase, MoeTestData) {
    let case = MoeCase {
        model_dim: 2048,
        hidden_dim: 512,
        num_shared_experts: 1,
        num_routed_total_experts: 256,
        num_routed_active_experts: 8,
        has_shared_gate: true,
        has_router_bias: false,
        routing_mode: MoeRoutingMode::Softmax,
        weight_scale: 1.0,
        activation: MoeExpertActivation::SWIGLU,
        expert_format,
        batch_dim,
        seed,
    };
    let mut data = generate_data(&case);
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x5eed);
    data.router_weights = rand_bf16(&mut rng, 256 * 2048, 1.0);
    (case, data)
}

fn tree_weights(
    batch_dim: u32,
    seed: u64,
) -> Vec<f32> {
    let mut rng = SmallRng::seed_from_u64(seed);
    // The root is certain, the last row is padding, the rest spread over (0, 1).
    (0..batch_dim)
        .map(|row| match row {
            0 => 1.0,
            row if row + 1 == batch_dim => 0.0,
            _ => rng.random_range(0.0f32..1.0).powi(2),
        })
        .collect()
}

fn tree_set_results(
    contextes: &TestContextes,
    case: &MoeCase,
    data: &MoeTestData,
    weights: &[f32],
    parameters: MoeTreeSetParameters,
) -> Result<TestResults<MoeTreeSetResults>, TestCaseError> {
    Ok(for_each_context!(contextes, |context: C| {
        run_moe_backend_with::<<C as Context>::Backend>(context, case, data, Some((weights, parameters))).map(
            |(output, stats)| MoeTreeSetResults {
                output,
                stats,
            },
        )
    }))
}

/// Under the tree rule the Metal kernel chooses the same sets as the CPU reference (equal counters) and computes the
/// same outputs; the counters also check that the rule ran in both and that rows routed only inside the set.
#[uzu_test]
fn test_moe_tree_set_matches_cpu() {
    let contextes = TestContextes::new();
    for (index, batch_dim) in [5u32, 8, 12, 16].into_iter().enumerate() {
        let (case, data) = qwen4_tree_case(batch_dim, 2000 + index as u64);
        let weights = tree_weights(batch_dim, 3000 + index as u64);
        for (threshold, max_set) in [(0.0025f32, 64u32), (0.01, 64), (0.05, 64), (0.0, 20)] {
            let parameters = MoeTreeSetParameters {
                threshold,
                max_set,
                apply: true,
            };
            let results = tree_set_results(&contextes, &case, &data, &weights, parameters).unwrap();
            let [size, _, routed, passes] = results.cpu.stats[..] else {
                unreachable!()
            };
            // Rows route inside the set, which never exceeds the cap.
            assert_eq!(passes, 2, "two dispatches");
            assert!(routed <= size && size <= 2 * max_set, "batch {batch_dim}: set {size}, routed {routed}");
            results.compare_results().unwrap();
        }
    }
}

/// Counted but not applied, the rule leaves every row its own top-k: the output equals the plain kernel's up to the
/// order of the float atomics that accumulate the down projection (it depends on scheduling, so bitwise equality is not
/// guaranteed even between two plain dispatches). Rows of bf16 outputs differ by at most about one bf16 step (2^-8
/// relative) of the largest value; another route would change them by the order of the values themselves.
#[uzu_test]
fn test_moe_tree_set_measure_keeps_routes() {
    let (case, data) = qwen4_tree_case(8, 2100);
    let weights = tree_weights(8, 3100);
    let parameters = MoeTreeSetParameters {
        threshold: 0.01,
        max_set: 64,
        apply: false,
    };
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let plain = run_moe_backend::<B>(&context, &case, &data).unwrap();
        let (measured, stats) =
            run_moe_backend_with::<B>(&context, &case, &data, Some((&weights, parameters))).unwrap();
        let largest = plain.0.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
        let difference =
            plain.0.iter().zip(&measured.0).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        assert!(largest > 0.0);
        assert!(difference <= largest / 128.0, "measured routes changed the output: {difference} of {largest}");
        assert_eq!(stats[1], stats[2], "without the rule the rows read exactly the union of their own top-k");
        assert_eq!(stats[3], 2, "two dispatches counted");
    });
}

/// The tree rule with trellis experts (Mirai S): same sets as the CPU reference, same outputs.
#[uzu_test]
fn test_moe_tree_set_matches_cpu_mirai_s() {
    let contextes = TestContextes::new();
    for (index, batch_dim) in [5u32, 8].into_iter().enumerate() {
        let (case, data) = qwen4_tree_case_with(batch_dim, 2200 + index as u64, MoeExpertFormat::MiraiS);
        let weights = tree_weights(batch_dim, 3200 + index as u64);
        for threshold in [0.0025f32, 0.01] {
            let parameters = MoeTreeSetParameters {
                threshold,
                max_set: 64,
                apply: true,
            };
            tree_set_results(&contextes, &case, &data, &weights, parameters).unwrap().compare_results().unwrap();
        }
    }
}
