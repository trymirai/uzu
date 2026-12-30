#![cfg(backend = "metal")]

use std::{
    cell::LazyCell,
    time::{Duration, Instant},
};

use criterion::Criterion;
use half::bf16;
use uzu_engine_macros::uzu_bench;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context, CpuBuffer, Kernels, gpu_types::activation_type::ActivationType,
            kernel::delta_net_tree_verify::DeltaNetTreeVerify,
        },
        metal::Metal,
    },
    data_type::DataType,
    encodable_block::mixer::delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
    tests::{helpers::create_buffer_with_data, matmul::iter_encode_loop_named, measurement::with_setup},
};

#[uzu_bench]
fn bench_delta_net_tree_verify(mut c: Criterion) {
    const K_HEADS: usize = 16;
    const V_HEADS: usize = 48;
    const HEAD_DIM: usize = 128;
    let arguments = TreeVerifyNewArguments {
        data_type: DataType::BF16,
        num_k_heads: K_HEADS as u32,
        num_v_heads: V_HEADS as u32,
        head_v_dim: HEAD_DIM as u32,
        has_conv_bias: false,
        act_type: ActivationType::SILU,
        output_hadamard_size: 0,
    };
    let pipeline = LazyCell::new(|| {
        let context = crate::tests::util::shared_metal_context();
        let started = Instant::now();
        let tree_verify =
            <<Metal as Backend>::Kernels as Kernels<Metal>>::DeltaNetTreeVerify::new(context.as_ref(), &arguments)
                .unwrap();
        eprintln!("GDN tree verification PSO construction: {:.2} ms", started.elapsed().as_secs_f64() * 1e3);

        (context, tree_verify)
    });
    let mut group = c.benchmark_group("Metal/Kernel/GDNTreeVerify");
    group.sample_size(20).warm_up_time(Duration::from_millis(300)).measurement_time(Duration::from_secs(1));

    for tree_size in [8usize, 16] {
        group.bench_function(
            format!("T{tree_size}"),
            with_setup(|| {
                let (context, tree_verify) = &*pipeline;
                let h0 = create_buffer_with_data::<Metal, f32>(context, &vec![0.001; V_HEADS * HEAD_DIM * HEAD_DIM]);
                let norm_weight = create_buffer_with_data::<Metal, f32>(context, &vec![1.0; HEAD_DIM]);
                const CONV_DIM: usize = 2 * K_HEADS * HEAD_DIM + V_HEADS * HEAD_DIM;
                const TOTAL_PROJ_DIM: usize = CONV_DIM + V_HEADS * HEAD_DIM + 2 * V_HEADS;
                let conv_weight = create_buffer_with_data::<Metal, f32>(context, &vec![0.1; CONV_DIM * 4]);
                let conv_state = create_buffer_with_data::<Metal, f32>(context, &vec![0.0; CONV_DIM * 3]);
                let a_log = create_buffer_with_data::<Metal, f32>(context, &[0.0; V_HEADS]);
                let dt_bias = create_buffer_with_data::<Metal, f32>(context, &[0.0; V_HEADS]);
                let mut command_buffer = context.create_command_buffer(None, None).unwrap();
                let mut in_proj =
                    command_buffer.allocate_scratch(tree_size * TOTAL_PROJ_DIM * size_of::<bf16>()).unwrap();
                in_proj.copyin(&vec![bf16::from_f32(0.04); tree_size * TOTAL_PROJ_DIM]);
                let trie_nodes = (0..tree_size as u32)
                    // (trie_start, trie_end, height, parent, acceptance_probability)
                    .flat_map(|node| [node, tree_size as u32 - 1, node, node.wrapping_sub(1), 1.0f32.to_bits()])
                    .collect::<Vec<_>>();
                let trie = create_buffer_with_data::<Metal, u32>(context, &trie_nodes);
                let mut k =
                    command_buffer.allocate_scratch(tree_size * K_HEADS * HEAD_DIM * size_of::<bf16>()).unwrap();
                let mut v =
                    command_buffer.allocate_scratch(tree_size * V_HEADS * HEAD_DIM * size_of::<bf16>()).unwrap();
                let mut log_decay = command_buffer.allocate_scratch(tree_size * V_HEADS * size_of::<f32>()).unwrap();
                let mut beta = command_buffer.allocate_scratch(tree_size * V_HEADS * size_of::<f32>()).unwrap();
                let benchmark_path = format!("Metal/Kernel/GDNTreeVerify/T{tree_size}");
                move |bencher: &mut criterion::Bencher| {
                    iter_encode_loop_named::<Metal, _>(context.as_ref(), bencher, &benchmark_path, |command_buffer| {
                        tree_verify
                            .encode(
                                TreeVerifyEncodeArguments {
                                    in_proj: &in_proj,
                                    conv_weight: &conv_weight,
                                    conv_bias: None,
                                    conv_state: &conv_state,
                                    a_log: &a_log,
                                    dt_bias: &dt_bias,
                                    trie: &trie,
                                    k: &mut k,
                                    v: &mut v,
                                    log_decay: &mut log_decay,
                                    beta: &mut beta,
                                    h0: &h0,
                                    norm_weight: &norm_weight,
                                    norm_epsilon: 1e-6,
                                    activation_alpha: 1.0,
                                    tree_size: tree_size as u32,
                                    output_codes: None,
                                    output_scales: None,
                                    output_signs: None,
                                },
                                command_buffer,
                            )
                            .unwrap();
                    })
                }
            }),
        );
    }
}
