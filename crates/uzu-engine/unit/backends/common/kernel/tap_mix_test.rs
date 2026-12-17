use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        kernel::TapMixKernel,
    },
    data_type::DataType,
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend},
    },
};

const ROWS: usize = 3;
const TAPS: usize = 4;
const MODEL_DIM: usize = 96;

fn mix<B: Backend>(
    taps: &[bf16],
    tap_weights: &[f32],
) -> Vec<f32> {
    let context = block_on(B::Context::new()).unwrap();
    let kernel = <B::Kernels as Kernels<B>>::TapMixKernel::new(&context, DataType::BF16).unwrap();
    let taps = create_buffer_with_data::<B, bf16>(&context, taps);
    let tap_weights = create_buffer_with_data::<B, f32>(&context, tap_weights);
    let mut output = create_buffer::<B, f32>(&context, ROWS * MODEL_DIM);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &taps,
        &tap_weights,
        &mut output,
        TAPS as u32,
        MODEL_DIM as u32,
        (ROWS * MODEL_DIM / 4) as u32,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    buffer_to_vec::<B, f32>(&context, &output)
}

#[uzu_test]
fn test_tap_mix_weights_each_channel() {
    let taps = (0..ROWS * TAPS * MODEL_DIM).map(|i| bf16::from_f32((i % 37) as f32 * 0.25 - 4.0)).collect::<Vec<_>>();
    let tap_weights = (0..TAPS * MODEL_DIM).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect::<Vec<_>>();
    let expected = (0..ROWS * MODEL_DIM)
        .map(|position| {
            let row = position / MODEL_DIM;
            let channel = position % MODEL_DIM;
            (0..TAPS)
                .map(|tap| {
                    taps[(row * TAPS + tap) * MODEL_DIM + channel].to_f32() * tap_weights[tap * MODEL_DIM + channel]
                })
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    for_each_backend!(|B| {
        assert_eq_float::<f32>(&expected, &mix::<B>(&taps, &tap_weights), 1e-5, std::any::type_name::<B>());
    });
}
