use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, Context, Kernels,
            kernel::{HyperConnectionReadKernel, HyperConnectionWriteKernel},
        },
        cpu::Cpu,
    },
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            for_each_non_cpu_backend, submit_command_buffer,
        },
    },
};

fn pattern(
    count: u32,
    step: u32,
    period: u32,
    offset: f32,
    divisor: f32,
) -> Vec<f32> {
    (0..count).map(|i| ((i * step % period) as f32 - offset) / divisor).collect()
}

fn rounded(values: Vec<f32>) -> Vec<bf16> {
    values.into_iter().map(bf16::from_f32).collect()
}

/// The sublayer input and the streams after the write.
fn run<B: Backend>(
    model_dim: u32,
    row_count: u32,
    router_weights: &[f32],
) -> (Vec<bf16>, Vec<bf16>) {
    let context = create_context::<B>();
    let read = <B::Kernels as Kernels<B>>::HyperConnectionReadKernel::new(&context, model_dim).unwrap();
    let write = <B::Kernels as Kernels<B>>::HyperConnectionWriteKernel::new(&context, model_dim).unwrap();
    let weights = create_buffer_with_data::<B, f32>(&context, router_weights);
    let biases = create_buffer_with_data::<B, f32>(&context, &pattern(8, 3, 7, 3.0, 4.0));
    let update =
        create_buffer_with_data::<B, bf16>(&context, &rounded(pattern(row_count * model_dim, 3, 11, 5.0, 2.0)));
    let mut streams =
        create_buffer_with_data::<B, bf16>(&context, &rounded(pattern(2 * row_count * model_dim, 7, 23, 11.0, 4.0)));
    let mut input = create_buffer::<B, bf16>(&context, (row_count * model_dim) as usize);
    let mut routing = create_buffer::<B, f32>(&context, row_count as usize * 8);

    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    read.encode(&streams, &weights, &biases, &mut input, &mut routing, 20, row_count, &mut command_buffer);
    write.encode(&mut streams, &routing, &update, row_count, &mut command_buffer);
    submit_command_buffer::<B, _>(command_buffer);
    (buffer_to_vec::<B, bf16>(&context, &input), buffer_to_vec::<B, bf16>(&context, &streams))
}

/// Expected values come from the router of SenseNova Loop's PyTorch code.
#[uzu_test]
fn test_hyper_connection_matches_pytorch() {
    let expected_input = [-2.988561, -0.767736, 1.45309, 1.367901, 0.588611, 1.915676, -1.117615, 0.20945];
    let expected_streams = [
        -4.305333, -1.068336, 2.168661, 1.159879, -6.976542, -2.494414, 1.987714, 4.965621, -2.470542, 1.001485,
        -1.273084, 2.198943, 0.073745, 2.461816, -0.903518, 1.484553,
    ];
    for_each_backend!(|B| {
        let name = std::any::type_name::<B>();
        let (input, streams) = run::<B>(4, 2, &pattern(64, 5, 17, 8.0, 16.0));
        assert_eq_float(&expected_input.map(bf16::from_f32), &input, 1.6e-2, name);
        assert_eq_float(&expected_streams.map(bf16::from_f32), &streams, 3.2e-2, name);
    });
}

#[uzu_test]
fn test_hyper_connection_matches_cpu() {
    for (model_dim, row_count) in [(1024, 1), (4096, 1), (4096, 37)] {
        let weights = pattern(16 * model_dim, 5, 17, 8.0, 512.0);
        let (expected_input, expected_streams) = run::<Cpu>(model_dim, row_count, &weights);
        for_each_non_cpu_backend!(|B| {
            let name = std::any::type_name::<B>();
            let (input, streams) = run::<B>(model_dim, row_count, &weights);
            assert_eq_float(&expected_input, &input, 3.2e-2, name);
            assert_eq_float(&expected_streams, &streams, 6.3e-2, name);
        });
    }
}
