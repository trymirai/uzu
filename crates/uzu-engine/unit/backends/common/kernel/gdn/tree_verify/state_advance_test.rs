#[cfg(backend = "metal")]
use std::time::Duration;

#[cfg(backend = "metal")]
use criterion::Criterion;
use futures::executor::block_on;
use half::bf16;
use num_traits::Float;
#[cfg(backend = "metal")]
use uzu_engine_macros::uzu_bench;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::{
    backends::metal::Metal,
    data_type::DataType,
    tests::{cold_pool::ColdPool, helpers::buffer_size_bytes, matmul::iter_encode_loop_named, measurement::with_setup},
};
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::gdn_conv::CONV_STATE_TAPS, kernel::StateAdvanceKernel,
        },
        cpu::Cpu,
    },
    data_type::DataTypeRepr,
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer_with_data, for_each_non_cpu_backend},
    },
};

const TREE_SIZE: usize = 128;
const HEAD_DIM: usize = 128;
const PATH: &[u32] = &[0, 1, 3, 7, 15, 31, 47, 63, 79, 95, 111, 119, 123, 125, 126, 127];
const TEST_NUM_V_HEADS: usize = 6;
const TEST_NUM_K_HEADS: usize = 2;
// Past one grid stride (TEST_NUM_V_HEADS * 8 * 128 threads) so the conv channel loop wraps.
const TEST_CONV_DIM: usize = 6144 + 100;
const TEST_PROJ_DIM: usize = TEST_CONV_DIM + 7;

fn run<B: Backend, T: DataTypeRepr + Float>(accepted_indices: &[u32]) -> Vec<f32> {
    let context = block_on(B::Context::new()).expect("context");
    let kernel = <<B as Backend>::Kernels as Kernels<B>>::StateAdvanceKernel::new(
        &context,
        T::data_type(),
        HEAD_DIM as u32,
        TEST_NUM_V_HEADS as u32,
        TEST_NUM_K_HEADS as u32,
    )
    .expect("kernel");
    let key_len = TREE_SIZE * TEST_NUM_K_HEADS * HEAD_DIM;
    let value_len = TREE_SIZE * TEST_NUM_V_HEADS * HEAD_DIM;
    let scalar_len = TREE_SIZE * TEST_NUM_V_HEADS;
    let state_len = TEST_NUM_V_HEADS * HEAD_DIM * HEAD_DIM;
    let k_norm = (0..key_len).map(|i| T::from((i % 17) as f32 * 0.002 - 0.016).unwrap()).collect::<Vec<_>>();
    let v = (0..value_len).map(|i| T::from((i % 19) as f32 * 0.003 - 0.027).unwrap()).collect::<Vec<_>>();
    let log_decay = (0..scalar_len).map(|i| -0.01 - (i % 7) as f32 * 0.002).collect::<Vec<_>>();
    let beta = (0..scalar_len).map(|i| 0.2 + (i % 5) as f32 * 0.03).collect::<Vec<_>>();
    let initial_state = (0..state_len).map(|i| (i % 23) as f32 * 0.001 - 0.011).collect::<Vec<_>>();
    let in_proj =
        (0..TREE_SIZE * TEST_PROJ_DIM).map(|i| T::from((i % 29) as f32 * 0.01 - 0.14).unwrap()).collect::<Vec<_>>();
    let initial_conv_state =
        (0..TEST_CONV_DIM * CONV_STATE_TAPS as usize).map(|i| (i % 31) as f32 * 0.1 - 1.5).collect::<Vec<_>>();

    let k_norm = create_buffer_with_data::<B, T>(&context, &k_norm);
    let v = create_buffer_with_data::<B, T>(&context, &v);
    let log_decay = create_buffer_with_data::<B, f32>(&context, &log_decay);
    let beta = create_buffer_with_data::<B, f32>(&context, &beta);
    let accepted_len = accepted_indices.len();
    let accepted_indices = create_buffer_with_data::<B, u32>(&context, accepted_indices);
    let mut committed_state = create_buffer_with_data::<B, f32>(&context, &initial_state);
    let in_proj = create_buffer_with_data::<B, T>(&context, &in_proj);
    let mut conv_state = create_buffer_with_data::<B, f32>(&context, &initial_conv_state);

    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    kernel.encode(
        &k_norm,
        &v,
        &log_decay,
        &beta,
        &accepted_indices,
        &mut committed_state,
        &in_proj,
        &mut conv_state,
        accepted_len as u32,
        TEST_PROJ_DIM as u32,
        TEST_CONV_DIM as u32,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let mut result = buffer_to_vec(&*context, &committed_state);
    result.extend(buffer_to_vec::<B, f32>(&context, &conv_state));
    result
}

#[uzu_test]
fn test_state_advance() {
    for path in [&PATH[..1], &PATH[..2], &PATH[..3], &PATH[..8], PATH] {
        for_each_non_cpu_backend!(|B| {
            assert_eq_float(&run::<Cpu, f32>(path), &run::<B, f32>(path), 2e-5, "F32 state");
            assert_eq_float(&run::<Cpu, bf16>(path), &run::<B, bf16>(path), 2e-5, "BF16 state");
        });
    }
}

#[cfg(backend = "metal")]
#[uzu_bench]
fn bench_state_advance(mut c: Criterion) {
    const NUM_V_HEADS: usize = 48;
    const NUM_K_HEADS: usize = 16;
    const CONV_DIM: usize = (2 * NUM_K_HEADS + NUM_V_HEADS) * HEAD_DIM;
    const BENCHMARK: &str = "Metal/Kernel/GDNTreeVerify/StateAdvance";

    let mut group = c.benchmark_group(BENCHMARK);
    group.sample_size(30).warm_up_time(Duration::from_millis(300)).measurement_time(Duration::from_secs(1));

    for accepted_len in [1usize, 4, 8, 16] {
        group.bench_function(
            format!("L{accepted_len}"),
            with_setup(|| {
                let context = crate::tests::util::shared_metal_context();
                let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::StateAdvanceKernel::new(
                    &context,
                    DataType::BF16,
                    HEAD_DIM as u32,
                    NUM_V_HEADS as u32,
                    NUM_K_HEADS as u32,
                )
                .expect("kernel");
                let k_norm = create_buffer_with_data::<Metal, bf16>(
                    &context,
                    &vec![bf16::from_f32(0.001); TREE_SIZE * NUM_K_HEADS * HEAD_DIM],
                );
                let v = create_buffer_with_data::<Metal, bf16>(
                    &context,
                    &vec![bf16::from_f32(0.01); TREE_SIZE * NUM_V_HEADS * HEAD_DIM],
                );
                let log_decay = create_buffer_with_data::<Metal, f32>(&context, &vec![-0.01; TREE_SIZE * NUM_V_HEADS]);
                let beta = create_buffer_with_data::<Metal, f32>(&context, &vec![0.2; TREE_SIZE * NUM_V_HEADS]);
                let initial_state = vec![0.01; NUM_V_HEADS * HEAD_DIM * HEAD_DIM];
                let pool_context = context.clone();
                let in_proj =
                    create_buffer_with_data::<Metal, bf16>(&context, &vec![bf16::from_f32(0.01); TREE_SIZE * CONV_DIM]);
                let mut conv_state =
                    create_buffer_with_data::<Metal, f32>(&context, &vec![0.01; CONV_DIM * CONV_STATE_TAPS as usize]);
                let accepted_indices = create_buffer_with_data::<Metal, u32>(&context, &PATH[..accepted_len]);
                let mut committed_states = ColdPool::new(buffer_size_bytes::<f32>(initial_state.len()), move || {
                    create_buffer_with_data::<Metal, f32>(&pool_context, &initial_state)
                });
                move |bencher: &mut criterion::Bencher| {
                    iter_encode_loop_named::<Metal, _>(
                        &context,
                        bencher,
                        &format!("{BENCHMARK}/L{accepted_len}"),
                        |command_buffer| {
                            kernel.encode(
                                &k_norm,
                                &v,
                                &log_decay,
                                &beta,
                                &accepted_indices,
                                committed_states.next_mut(),
                                &in_proj,
                                &mut conv_state,
                                accepted_len as u32,
                                CONV_DIM as u32,
                                CONV_DIM as u32,
                                command_buffer,
                            );
                        },
                    );
                }
            }),
        );
    }
}
