#[cfg(backend = "metal")]
use std::time::{Duration, Instant};

#[cfg(backend = "metal")]
use criterion::Criterion;
use futures::executor::block_on;
use half::bf16;
#[cfg(backend = "metal")]
use uzu_engine_macros::uzu_bench;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::{
    backends::{common::CommandBufferCompleted, metal::Metal},
    tests::{matmul::iter_encode_loop_named, measurement::with_setup, util::shared_metal_context},
};
use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::radix_top_k_small::RadixTopKSmall,
        },
        cpu::Cpu,
    },
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

const TARGET_COLUMNS: usize = 248_320;
const TARGET_K: usize = 512;

fn values(
    rows: usize,
    columns: usize,
) -> Vec<f32> {
    (0..rows * columns).map(|index| ((index * 37 % 101) as f32).sin()).collect()
}

fn radix_top_k_small<B: Backend>(
    input: &[bf16],
    rows: usize,
    columns: usize,
    k: usize,
    sorted: bool,
) -> (Vec<u32>, Vec<f32>) {
    let context = create_context::<B>();
    let input = create_buffer_with_data::<B, bf16>(&context, input);
    let mut ids = create_buffer::<B, u32>(&context, rows * k);
    let mut scores = create_buffer::<B, f32>(&context, rows * k);
    let kernel = <B::Kernels as Kernels<B>>::RadixTopKSmall::new(&context).unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel
        .encode(&input, &mut ids, &mut scores, rows as u32, columns as u32, k as u32, sorted, &mut command_buffer)
        .unwrap();
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (buffer_to_vec(&*context, &ids), buffer_to_vec(&*context, &scores))
}

fn reference(
    input: &[f32],
    rows: usize,
    columns: usize,
    k: usize,
    sorted: bool,
) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(rows * k);
    let mut scores = Vec::with_capacity(rows * k);
    for values in input.chunks_exact(columns) {
        let mut row = (0..columns).collect::<Vec<_>>();
        row.sort_unstable_by(|&left, &right| values[right].total_cmp(&values[left]).then_with(|| left.cmp(&right)));
        row.truncate(k);
        if !sorted {
            row.sort_unstable();
        }
        for index in row {
            ids.push(index as u32);
            scores.push(values[index]);
        }
    }
    (ids, scores)
}

fn assert_output(
    actual: &(Vec<u32>, Vec<f32>),
    expected: &(Vec<u32>, Vec<f32>),
    shape: (usize, usize, usize),
) {
    assert_eq!(actual.0, expected.0, "shape={shape:?}");
    assert!(
        actual.1.iter().map(|value| value.to_bits()).eq(expected.1.iter().map(|value| value.to_bits())),
        "shape={shape:?}",
    );
}

#[uzu_test]
fn radix_top_k_small_matches_cpu() {
    for shape @ (rows, columns, k) in [
        (1, 1, 1),
        (1, 8, 8),
        (1, 81, 1),
        (3, 1025, 1),
        (3, 1025, TARGET_K - 1),
        (3, 1025, TARGET_K),
        (1, 262_145, TARGET_K),
        (15, TARGET_COLUMNS, TARGET_K),
    ] {
        let mut input = values(rows, columns).into_iter().map(bf16::from_f32).collect::<Vec<_>>();
        let special = [
            bf16::INFINITY,
            bf16::NEG_INFINITY,
            bf16::NEG_ZERO,
            bf16::ZERO,
            bf16::ONE,
            bf16::ONE,
            bf16::from_bits(0x7fc1),
            bf16::from_bits(0xffc1),
        ];
        let special_count = special.len().min(input.len());
        input[..special_count].copy_from_slice(&special[..special_count]);
        for sorted in [true, false] {
            let expected =
                reference(&input.iter().map(|value| value.to_f32()).collect::<Vec<_>>(), rows, columns, k, sorted);
            assert_output(&radix_top_k_small::<Cpu>(&input, rows, columns, k, sorted), &expected, shape);
            for_each_non_cpu_backend!(|B| {
                let actual = radix_top_k_small::<B>(&input, rows, columns, k, sorted);
                assert_output(&actual, &expected, shape);
                if columns == TARGET_COLUMNS {
                    for _ in 0..2 {
                        assert_output(&radix_top_k_small::<B>(&input, rows, columns, k, sorted), &expected, shape);
                    }
                }
            });
        }
    }
}

#[cfg(backend = "metal")]
#[uzu_bench]
fn bench_radix_top_k_small(mut c: Criterion) {
    // The weaver readout: fifteen rows of vocabulary scores, the best 512 of each.
    const ROWS: usize = 15;
    const BENCHMARK: &str = "Metal/Kernel/RadixTopKSmall/WeaverReadout";

    let mut group = c.benchmark_group(BENCHMARK);
    group.sample_size(20).warm_up_time(Duration::from_millis(300)).measurement_time(Duration::from_secs(2));
    group.bench_function(
        "sorted",
        with_setup(|| {
            let context = shared_metal_context();
            let input = create_buffer_with_data::<Metal, bf16>(
                &context,
                &values(ROWS, TARGET_COLUMNS).into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
            );
            let mut ids = create_buffer::<Metal, u32>(&context, ROWS * TARGET_K);
            let mut scores = create_buffer::<Metal, f32>(&context, ROWS * TARGET_K);
            let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::RadixTopKSmall::new(&context).unwrap();
            move |bencher: &mut criterion::Bencher| {
                iter_encode_loop_named::<Metal, _>(
                    &context,
                    bencher,
                    &format!("{BENCHMARK}/sorted"),
                    |command_buffer| {
                        kernel
                            .encode(
                                &input,
                                &mut ids,
                                &mut scores,
                                ROWS as u32,
                                TARGET_COLUMNS as u32,
                                TARGET_K as u32,
                                true,
                                command_buffer,
                            )
                            .unwrap();
                    },
                );
            }
        }),
    );
}

#[cfg(backend = "metal")]
#[uzu_test]
#[ignore]
fn benchmark_radix_top_k_small() {
    const ROWS: usize = 15;
    const SAMPLES: usize = 50;
    const BATCH: u32 = 16;

    let context = create_context::<Metal>();
    let input = create_buffer_with_data::<Metal, bf16>(
        &context,
        &values(ROWS, TARGET_COLUMNS).into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
    );
    let mut ids = create_buffer::<Metal, u32>(&context, ROWS * TARGET_K);
    let mut scores = create_buffer::<Metal, f32>(&context, ROWS * TARGET_K);
    let kernel = <<Metal as Backend>::Kernels as Kernels<Metal>>::RadixTopKSmall::new(&context).unwrap();
    let mut run = || {
        let start = Instant::now();
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        for _ in 0..BATCH {
            kernel
                .encode(
                    &input,
                    &mut ids,
                    &mut scores,
                    ROWS as u32,
                    TARGET_COLUMNS as u32,
                    TARGET_K as u32,
                    true,
                    &mut command_buffer,
                )
                .unwrap();
        }
        let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        (completed.gpu_execution_time().unwrap().div_f64(BATCH as f64), start.elapsed().div_f64(BATCH as f64))
    };
    for _ in 0..5 {
        run();
    }
    let (mut gpu, mut wall): (Vec<_>, Vec<_>) = (0..SAMPLES).map(|_| run()).unzip();
    gpu.sort_unstable();
    wall.sort_unstable();
    eprintln!("radix_top_k_small gpu={:?} wall={:?}", gpu[SAMPLES / 2], wall[SAMPLES / 2]);
}
