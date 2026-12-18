use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context, Kernels, kernel::VisionHeadPaddingKernel},
    data_type::DataType,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

fn check_head_padding<B: Backend>() {
    const HEAD_DIM: usize = 4;
    const PADDED_HEAD_DIM: usize = 8;
    // Two rows of three heads each
    const HEAD_COUNT: usize = 6;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let heads: Vec<_> = (1..=HEAD_COUNT * HEAD_DIM).map(|i| bf16::from_f32(i as f32)).collect();
    let input = create_buffer_with_data::<B, _>(&ctx, &heads);
    // The padding overwrites whatever the output held
    let mut padded = create_buffer_with_data::<B, _>(&ctx, &[bf16::ONE; HEAD_COUNT * PADDED_HEAD_DIM]);
    let mut restored = create_buffer::<B, bf16>(&ctx, HEAD_COUNT * HEAD_DIM);
    let kernel = <B::Kernels as Kernels<B>>::VisionHeadPaddingKernel::new(&ctx, DataType::BF16).unwrap();
    kernel.encode(
        &input,
        &mut padded,
        HEAD_DIM as u32,
        PADDED_HEAD_DIM as u32,
        (HEAD_COUNT * PADDED_HEAD_DIM) as u32,
        &mut commands,
    );
    kernel.encode(
        &padded,
        &mut restored,
        PADDED_HEAD_DIM as u32,
        HEAD_DIM as u32,
        (HEAD_COUNT * HEAD_DIM) as u32,
        &mut commands,
    );
    submit_command_buffer(commands);

    let expected_padded: Vec<_> = heads
        .as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|head| head.iter().copied().chain([bf16::ZERO; PADDED_HEAD_DIM - HEAD_DIM]))
        .collect();
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &padded), expected_padded);
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &restored), heads);
}

#[uzu_test]
fn vision_head_padding() {
    for_each_backend!(|B| check_head_padding::<B>());
}
