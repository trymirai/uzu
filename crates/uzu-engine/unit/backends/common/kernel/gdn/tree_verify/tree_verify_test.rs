use half::bf16;
use num_traits::Float;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, Context, Kernels,
            gpu_types::{
                activation_type::ActivationType,
                gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
                trie::TrieNode,
            },
            kernel::{
                ActivationFormat, ActivationQuantization, ActivationTransform, ConvStateAdvanceKernel,
                DeltaNetConvUpdateKernel, DeltaNetUpdateKernel, TreeVerifyKernel,
                delta_net_tree_verify::DeltaNetTreeVerify, matmul::Int8CodeLayout,
            },
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::{
        assert::{assert_eq_float, assert_parity},
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend,
            submit_command_buffer,
        },
    },
};

const K_HEADS: usize = 2;
const V_HEADS: usize = 6;
const DIM: usize = 128;
const KEY_DIM: usize = K_HEADS * DIM;
const VALUE_DIM: usize = V_HEADS * DIM;
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
const HADAMARD_SIZE: u32 = 32;
const PROJ_DIM: usize = CONV_DIM + VALUE_DIM + 2 * V_HEADS;

fn wave<T: Float>(
    len: usize,
    step: f32,
    amplitude: f32,
    bias: f32,
) -> Vec<T> {
    (0..len).map(|i| T::from((i as f32 * step).sin() * amplitude + bias).unwrap()).collect()
}

fn trie_nodes(
    n: u32,
    branching: bool,
) -> Vec<TrieNode> {
    // In preorder, odd rows are leaves off the even-row spine.
    (0..n)
        .map(|row| {
            let parent = if branching && row > 0 {
                ((row - 1) & !1) as i32
            } else {
                row as i32 - 1
            };
            TrieNode {
                trie_start: row,
                trie_end: if branching && row % 2 == 1 {
                    row
                } else {
                    n - 1
                },
                height: if branching {
                    row.div_ceil(2)
                } else {
                    row
                },
                parent,
            }
        })
        .collect()
}

fn verify<B: Backend>(
    nodes: &[TrieNode],
    has_bias: bool,
    act: ActivationType,
) -> [Vec<f32>; 5] {
    let n = nodes.len();
    let context = create_context::<B>();
    let kernel = <B::Kernels as Kernels>::TreeVerifyKernel::new(
        &context,
        DataType::BF16,
        if n <= 8 {
            8
        } else {
            16
        },
        has_bias,
        act,
        HADAMARD_SIZE,
    )
    .unwrap();
    let buffer = |values: Vec<f32>| create_buffer_with_data::<B, f32>(&context, &values);
    let mut in_proj = create_buffer_with_data::<B, bf16>(&context, &wave(n * PROJ_DIM, 0.031, 1.5, -0.1));
    let conv_weight = buffer(wave(CONV_DIM * CONV_KERNEL_SIZE as usize, 0.37, 0.5, 0.05));
    let bias = buffer(wave(CONV_DIM, 0.11, 0.3, 0.02));
    let mut base_state = buffer(wave(CONV_DIM * CONV_STATE_TAPS as usize, 0.29, 0.8, 0.1));
    let a_log = buffer(wave(V_HEADS, 0.9, 0.5, -0.2));
    let dt_bias = buffer(wave(V_HEADS, 1.3, 0.4, 0.1));
    let mut h0 = buffer(wave(VALUE_DIM * DIM, 0.007, 0.05, -0.01));
    let norm_weight = buffer(wave(DIM, 0.05, 0.2, 1.0));
    let trie = create_buffer_with_data::<B, u32>(&context, bytemuck::cast_slice(nodes));
    let [mut o, mut k, mut v] =
        [VALUE_DIM, KEY_DIM, VALUE_DIM].map(|width| create_buffer::<B, bf16>(&context, n * width));
    let [mut beta, mut decay] = [(); 2].map(|()| create_buffer::<B, f32>(&context, n * V_HEADS));
    let [mut codes, mut expected_codes] = [(); 2].map(|()| create_buffer::<B, i8>(&context, n * VALUE_DIM));
    let [mut scales, mut expected_scales] = [(); 2].map(|()| create_buffer::<B, f32>(&context, n * V_HEADS));
    let signs = create_buffer_with_data::<B, i32>(
        &context,
        &(0..VALUE_DIM as i32).map(|i| 1 - 2 * (i % 3 % 2)).collect::<Vec<_>>(),
    );

    let mut cmd = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &in_proj,
        &conv_weight,
        has_bias.then_some(&bias),
        &base_state,
        &a_log,
        &dt_bias,
        &trie,
        &h0,
        &norm_weight,
        &mut o,
        &mut k,
        &mut v,
        &mut beta,
        &mut decay,
        Some(&mut codes),
        Some(&mut scales),
        Some(&signs),
        1e-6,
        1.0,
        n as u32,
        K_HEADS as u32,
        V_HEADS as u32,
        DIM as u32,
        &mut cmd,
    );
    let quantization =
        ActivationQuantization::new(DIM as u32, DIM as u32, false, Int8CodeLayout::for_right_bits(8).unwrap()).unwrap();
    ActivationTransform::<B>::quantize(&context, DataType::BF16, HADAMARD_SIZE, ActivationFormat::Int8(quantization))
        .unwrap()
        .encode_quantize(
            &o,
            &mut expected_codes,
            &mut expected_scales,
            None::<&mut B::GlobalGpuBuffer>,
            Some(&signs),
            n as u32,
            VALUE_DIM as u32,
            &mut cmd,
        );
    submit_command_buffer(cmd);
    if <<B::Kernels as Kernels>::DeltaNetTreeVerify as DeltaNetTreeVerify>::writes_out_input() {
        assert_eq!(buffer_to_vec::<B, i8>(&context, &codes), buffer_to_vec::<B, i8>(&context, &expected_codes));
        assert_eq!(buffer_to_vec::<B, f32>(&context, &scales), buffer_to_vec::<B, f32>(&context, &expected_scales));
    }
    let [o, k, v] =
        [o, k, v].map(|buf| buffer_to_vec::<B, bf16>(&context, &buf).into_iter().map(f32::from).collect::<Vec<_>>());

    let is_chain = nodes.last().is_some_and(|node| node.height as usize + 1 == n);
    if is_chain && n > 1 {
        let conv_update =
            <B::Kernels as Kernels>::DeltaNetConvUpdateKernel::new(&context, DataType::BF16, has_bias).unwrap();
        let update =
            <B::Kernels as Kernels>::DeltaNetUpdateKernel::new(&context, DataType::BF16, DIM as u32, act).unwrap();
        let mut flat = create_buffer::<B, bf16>(&context, n * VALUE_DIM);
        let [projection_bytes, value_bytes] = [PROJ_DIM, VALUE_DIM].map(|dim| dim * size_of::<bf16>());
        let mut cmd = context.create_command_buffer(None, None).unwrap();
        for token in 0..n {
            let mut projected_row =
                (&mut in_proj).subrange_mut(token * projection_bytes..(token + 1) * projection_bytes);
            conv_update.encode(
                &conv_weight,
                has_bias.then_some(&bias),
                projected_row.reborrow(),
                &mut base_state,
                CONV_KERNEL_SIZE,
                CONV_DIM as u32,
                CONV_STATE_TAPS,
                &mut cmd,
            );
            update.encode(
                projected_row.as_ref(),
                &a_log,
                &dt_bias,
                &norm_weight,
                &mut h0,
                (&mut flat).subrange_mut(token * value_bytes..(token + 1) * value_bytes),
                V_HEADS as u32,
                K_HEADS as u32,
                DIM as u32,
                KEY_DIM as u32,
                VALUE_DIM as u32,
                1e-6,
                1.0,
                &mut cmd,
            );
        }
        submit_command_buffer(cmd);
        let flat: Vec<_> = buffer_to_vec::<B, bf16>(&context, &flat).into_iter().map(f32::from).collect();
        // The verifier and sequential update round at different points.
        assert_parity(&format!("{} chain n={n} vs. sequential decode", B::NAME), &flat, &o, 1.5e-2, 1.6e-2);
    }

    [o, k, v, buffer_to_vec::<B, f32>(&context, &beta), buffer_to_vec::<B, f32>(&context, &decay)]
}

#[uzu_test]
fn test_tree_verify() {
    use ActivationType::{SIGMOID, SILU};
    let cases = [
        (1, false, SILU, false),
        (5, false, SIGMOID, true),
        (8, true, SILU, true),
        (9, true, SIGMOID, false),
        (16, false, SILU, true),
    ];
    for (n, branching, act, has_bias) in cases {
        let nodes = trie_nodes(n, branching);
        let cpu = verify::<Cpu>(&nodes, has_bias, act);
        for_each_non_cpu_backend!(|B| {
            let gpu = verify::<B>(&nodes, has_bias, act);
            for (name, (cpu, gpu)) in ["o", "k", "v", "beta", "decay"].into_iter().zip(cpu.iter().zip(&gpu)) {
                let message = format!("{} {name} n={n} branching={branching} {act:?}", B::NAME);
                assert_eq_float(cpu, gpu, 1.6e-2, &message);
            }
        });
    }
}

fn advance_conv_state<B: Backend>(path: &[u32]) -> Vec<f32> {
    let context = create_context::<B>();
    let kernel = <B::Kernels as Kernels>::ConvStateAdvanceKernel::new(&context, DataType::BF16).unwrap();
    let rows = wave::<bf16>(9 * PROJ_DIM, 0.031, 1.5, -0.1);
    let initial_state = wave::<f32>(CONV_DIM * CONV_STATE_TAPS as usize, 0.29, 0.8, 0.1);
    let in_proj = create_buffer_with_data::<B, _>(&context, &rows);
    let accepted = create_buffer_with_data::<B, _>(&context, path);
    let mut state = create_buffer_with_data::<B, _>(&context, &initial_state);
    let mut cmd = context.create_command_buffer(None, None).unwrap();
    kernel.encode(&in_proj, &accepted, &mut state, path.len() as u32, PROJ_DIM as u32, CONV_DIM as u32, &mut cmd);
    submit_command_buffer(cmd);
    buffer_to_vec::<B, f32>(&context, &state)
}

#[uzu_test]
fn test_conv_state_advance() {
    let path = [0, 2, 4, 6, 8];
    for len in 1..=path.len() {
        let prefix = &path[..len];
        let cpu = advance_conv_state::<Cpu>(prefix);
        for_each_non_cpu_backend!(|B| {
            assert_eq!(cpu, advance_conv_state::<B>(prefix), "{} accept {prefix:?}", B::NAME);
        });
    }
}
