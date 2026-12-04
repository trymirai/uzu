use futures::executor::block_on;
use half::bf16;
use proptest::prelude::*;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rstest::rstest;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::Metal;
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                moe::{MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::{
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
        proptest::{ComparableTestResults, TestContextes},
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
    batch_dim: u32,
    seed: u64,
}

struct GateData {
    weights: Vec<u8>,
    scales: Vec<bf16>,
    zero_points: Vec<u8>,
}

struct ExpertData {
    up_weights: Vec<u8>,
    up_scales: Vec<bf16>,
    up_zero_points: Vec<u8>,
    down_weights: Vec<u8>,
    down_scales: Vec<bf16>,
    down_zero_points: Vec<u8>,
}

struct MoeTestData {
    input: Vec<bf16>,
    router_weights: Vec<bf16>,
    router_bias: Option<Vec<bf16>>,
    expert_bias: Option<Vec<f32>>,
    gate: Option<GateData>,
    bf16_gate: Option<(Vec<bf16>, Vec<i32>)>,
    routed: ExpertData,
    shared: Option<ExpertData>,
    up_output_signs: Vec<i32>,
    down_input_signs: Vec<i32>,
    down_output_signs: Vec<i32>,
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
    model_dim: usize,
    hidden_dim: usize,
) -> ExpertData {
    let up_n = 2 * hidden_dim;
    let up_groups = model_dim.div_ceil(64);
    let padded_up_n = up_n.div_ceil(4) * 4;
    let down_groups = hidden_dim.div_ceil(64);
    let padded_down_n = model_dim.div_ceil(4) * 4;

    ExpertData {
        up_weights: rand_u8(rng, num_experts * up_n * (model_dim / 2)),
        up_scales: rand_bf16(rng, num_experts * up_groups * padded_up_n, 1.0 / 256.0),
        up_zero_points: rand_u8(rng, num_experts * up_groups * (padded_up_n / 2)),
        down_weights: rand_u8(rng, num_experts * model_dim * (hidden_dim / 2)),
        down_scales: rand_bf16(rng, num_experts * down_groups * padded_down_n, 1.0 / 256.0),
        down_zero_points: rand_u8(rng, num_experts * down_groups * (padded_down_n / 2)),
    }
}

fn generate_data(case: &MoeCase) -> MoeTestData {
    let mut rng = SmallRng::seed_from_u64(case.seed);
    let batch = case.batch_dim as usize;
    let model_dim = case.model_dim as usize;
    let hidden_dim = case.hidden_dim as usize;
    let num_shared = case.num_shared_experts as usize;
    let num_routed = case.num_routed_total_experts as usize;
    let up_groups = model_dim.div_ceil(64);

    let router_weights = rand_bf16(&mut rng, num_routed * model_dim, 1.0 / 64.0);
    let router_bias = case.has_router_bias.then(|| rand_bf16(&mut rng, num_routed, 1.0 / 16.0));
    let has_expert_bias = matches!(
        case.routing_mode,
        MoeRoutingMode::SigmoidBiasGating | MoeRoutingMode::SigmoidBiasWeights | MoeRoutingMode::SigmoidBiasBoth
    );
    let expert_bias =
        has_expert_bias.then(|| (0..num_routed).map(|_| rng.random_range(-0.5f32..0.5f32)).collect::<Vec<_>>());
    let gate = case.has_shared_gate.then(|| GateData {
        weights: rand_u8(&mut rng, model_dim / 2),
        scales: rand_bf16(&mut rng, up_groups * 4, 1.0 / 64.0),
        zero_points: rand_u8(&mut rng, up_groups * 2),
    });

    MoeTestData {
        input: rand_bf16(&mut rng, batch * model_dim, 1.0 / 32.0),
        router_weights,
        router_bias,
        expert_bias,
        gate,
        bf16_gate: None,
        routed: generate_experts(&mut rng, num_routed, model_dim, hidden_dim),
        shared: (num_shared > 0).then(|| generate_experts(&mut rng, num_shared, model_dim, hidden_dim)),
        up_output_signs: rand_signs(&mut rng, 2 * hidden_dim),
        down_input_signs: rand_signs(&mut rng, hidden_dim),
        down_output_signs: rand_signs(&mut rng, model_dim),
    }
}

fn run_moe_backend<B: Backend>(
    context: &B::Context,
    case: &MoeCase,
    data: &MoeTestData,
) -> Result<MoeTestResults, TestCaseError> {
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
    )
    .map_err(|e| TestCaseError::fail(format!("MoeKernel::new failed: {e}")))?;

    let mut router_weights = create_buffer_with_data::<B, _>(context, &data.router_weights);
    let router_bias = data.router_bias.as_ref().map(|b| create_buffer_with_data::<B, _>(context, b));
    let expert_bias = data.expert_bias.as_ref().map(|b| create_buffer_with_data::<B, _>(context, b));
    let gate = data.gate.as_ref().map(|g| {
        (
            create_buffer_with_data::<B, _>(context, &g.weights),
            create_buffer_with_data::<B, _>(context, &g.scales),
            create_buffer_with_data::<B, _>(context, &g.zero_points),
        )
    });
    let bf16_gate = data.bf16_gate.as_ref().map(|(w, signs)| {
        (create_buffer_with_data::<B, _>(context, w), create_buffer_with_data::<B, _>(context, signs))
    });

    let mut routed_up_weights = create_buffer_with_data::<B, _>(context, &data.routed.up_weights);
    let routed_up_scales = create_buffer_with_data::<B, _>(context, &data.routed.up_scales);
    let routed_up_zero_points = create_buffer_with_data::<B, _>(context, &data.routed.up_zero_points);
    let mut routed_down_weights = create_buffer_with_data::<B, _>(context, &data.routed.down_weights);
    let routed_down_scales = create_buffer_with_data::<B, _>(context, &data.routed.down_scales);
    let routed_down_zero_points = create_buffer_with_data::<B, _>(context, &data.routed.down_zero_points);

    let mut shared = data.shared.as_ref().map(|s| {
        (
            create_buffer_with_data::<B, _>(context, &s.up_weights),
            create_buffer_with_data::<B, _>(context, &s.up_scales),
            create_buffer_with_data::<B, _>(context, &s.up_zero_points),
            create_buffer_with_data::<B, _>(context, &s.down_weights),
            create_buffer_with_data::<B, _>(context, &s.down_scales),
            create_buffer_with_data::<B, _>(context, &s.down_zero_points),
        )
    });
    let up_output_signs = create_buffer_with_data::<B, _>(context, &data.up_output_signs);
    let down_input_signs = create_buffer_with_data::<B, _>(context, &data.down_input_signs);
    let down_output_signs = create_buffer_with_data::<B, _>(context, &data.down_output_signs);

    let (shared_up_mut, shared_down_mut) = match shared.as_mut() {
        Some(s) => (Some(&mut s.0), Some(&mut s.3)),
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
        gate_weights: gate.as_ref().map(|g| &g.0).or(bf16_gate.as_ref().map(|g| &g.0)),
        gate_scales: gate.as_ref().map(|g| &g.1),
        gate_zero_points: gate.as_ref().map(|g| &g.2),
        routed_up_weights: &routed_up_weights,
        routed_up_scales: &routed_up_scales,
        routed_up_zero_points: &routed_up_zero_points,
        routed_down_weights: &routed_down_weights,
        routed_down_scales: &routed_down_scales,
        routed_down_zero_points: &routed_down_zero_points,
        shared_up_weights: shared.as_ref().map(|s| &s.0),
        shared_up_scales: shared.as_ref().map(|s| &s.1),
        shared_up_zero_points: shared.as_ref().map(|s| &s.2),
        shared_down_weights: shared.as_ref().map(|s| &s.3),
        shared_down_scales: shared.as_ref().map(|s| &s.4),
        shared_down_zero_points: shared.as_ref().map(|s| &s.5),
        up_output_signs: &up_output_signs,
        down_input_signs: &down_input_signs,
        down_output_signs: &down_output_signs,
        gate_input_signs: bf16_gate.as_ref().map(|g| &g.1),
    };
    // The kernel must not depend on what an earlier dispatch left in the scratch memory it gets back from the pool.
    for input in [&scratch_decoy, &scratch_in] {
        kernel
            .encode(input, weights(), &mut scratch_out, case.batch_dim, &mut cb)
            .map_err(|e| TestCaseError::fail(format!("MoeKernel::encode failed: {e}")))?;
    }
    cb.encode_copy(&scratch_out, &mut output_global);
    submit_command_buffer(cb);

    Ok(MoeTestResults(buffer_to_vec::<B, bf16>(context, &output_global)))
}

fn check_case(
    contextes: &TestContextes,
    case: &MoeCase,
) -> Result<(), TestCaseError> {
    let data = generate_data(case);
    let cpu = run_moe_backend::<Cpu>(contextes.cpu.as_ref(), case, &data)?;
    #[cfg(backend = "metal")]
    {
        let metal = run_moe_backend::<Metal>(contextes.metal.as_ref(), case, &data)?;
        MoeTestResults::compare("metal", &metal, &cpu)?;
    }
    #[cfg(not(backend = "metal"))]
    let _ = cpu;
    Ok(())
}

#[rstest]
#[test_attr(uzu_test)]
#[case::qwen3_5_35b_a3b(2048, 512, 1, 256, 8, true, false, MoeRoutingMode::Softmax, 1.0, &[1, 2, 5, 16])]
#[case::inkling_2_mini(2304, 1152, 0, 128, 8, false, false, MoeRoutingMode::SigmoidBiasGating, 8.0, &[1, 2, 5, 16])]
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
            batch_dim,
            seed: 1000 + idx as u64,
        };
        check_case(&contextes, &case).unwrap();
    }
}

#[uzu_test]
fn test_moe_bf16_shared_gate() {
    let contextes = TestContextes::new();
    for batch_dim in [1, 3, 64] {
        let ungated = MoeCase {
            model_dim: 2048,
            hidden_dim: 512,
            num_shared_experts: 1,
            num_routed_total_experts: 256,
            num_routed_active_experts: 8,
            has_shared_gate: false,
            has_router_bias: false,
            routing_mode: MoeRoutingMode::Softmax,
            weight_scale: 1.0,
            activation: MoeExpertActivation::SWIGLU,
            batch_dim,
            seed: 2000,
        };
        let model_dim = ungated.model_dim as usize;
        let mut rng = SmallRng::seed_from_u64(7);
        let x = rand_bf16(&mut rng, batch_dim as usize * model_dim, 1.0 / 32.0);
        let w = rand_bf16(&mut rng, model_dim, 4.0);
        let signs = rand_signs(&mut rng, model_dim);
        let mut data = generate_data(&ungated);
        // The pre-norm hands the MoE H32(signs * x) per 32-block, H32 being the normalized Sylvester Hadamard.
        data.input = (0..x.len())
            .map(|i| {
                let block = i / 32 * 32;
                let sum: f32 = (0..32)
                    .map(|k| {
                        let v = x[block + k].to_f32() * signs[(block + k) % model_dim] as f32;
                        if (i & k).count_ones() % 2 == 0 {
                            v
                        } else {
                            -v
                        }
                    })
                    .sum();
                bf16::from_f32(sum / 32f32.sqrt())
            })
            .collect();
        // With the routed experts zeroed, the gated output is the shared expert's output times the gate score.
        data.routed.down_scales.fill(bf16::ZERO);
        let shared = run_moe_backend::<Cpu>(contextes.cpu.as_ref(), &ungated, &data).unwrap();
        data.bf16_gate = Some((w.clone(), signs));
        let gated = MoeCase {
            has_shared_gate: true,
            ..ungated
        };
        let check = |out: MoeTestResults| {
            for (t, (got, base)) in out.0.chunks_exact(model_dim).zip(shared.0.chunks_exact(model_dim)).enumerate() {
                let logit: f32 =
                    x[t * model_dim..][..model_dim].iter().zip(&w).map(|(a, b)| a.to_f32() * b.to_f32()).sum();
                let score = 1.0 / (1.0 + (-logit).exp());
                let limit = 2e-2 * score * base.iter().map(|v| v.to_f32().abs()).fold(0.0, f32::max);
                for (g, b) in got.iter().zip(base) {
                    let expected = score * b.to_f32();
                    assert!((g.to_f32() - expected).abs() <= limit, "batch {batch_dim} row {t}: {g} vs {expected}");
                }
            }
        };
        check(run_moe_backend::<Cpu>(contextes.cpu.as_ref(), &gated, &data).unwrap());
        #[cfg(backend = "metal")]
        check(run_moe_backend::<Metal>(contextes.metal.as_ref(), &gated, &data).unwrap());
    }
}

#[rstest]
#[test_attr(uzu_test)]
#[case::silu(ActivationType::SILU, None, -1.5 / (1.0 + 3.0_f32.exp()))]
#[case::capped_silu(ActivationType::SILU, Some(0.5), 0.5 * (-3.0_f32).tanh() / (1.0 + 3.0_f32.exp()))]
#[case::gelu_exact(ActivationType::GELUExact, None, -0.10021080)]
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
        has_shared_gate: false,
        has_router_bias: false,
        routing_mode: MoeRoutingMode::SigmoidBiasGating,
        weight_scale: 2.0,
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
        experts.up_scales.fill(bf16::ONE);
        experts.down_scales.fill(bf16::ONE);
        experts.up_zero_points.fill(0);
        experts.down_zero_points.fill(0);
    }

    // NOTE: H32 spreads the two projection values across each hidden row. After clipping they are 1 and -1.5.
    let capped_up = 0.75 * (1.0_f32 / 0.75).tanh();
    let expected = capped_up * expected_gate * (1.0 + 2.0 * 0.5 / (0.5 + 1e-6));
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
    #[cfg(backend = "metal")]
    check(run_moe_backend::<Metal>(&contexts.metal, &case, &data).unwrap());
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
