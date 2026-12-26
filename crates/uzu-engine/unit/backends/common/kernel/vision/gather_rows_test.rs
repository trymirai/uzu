use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context, Kernels, kernel::VisionGatherRowsKernel},
    data_type::DataType,
    tests::helpers::{
        buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer,
    },
};

fn check_gather_rows<B: Backend>() {
    const ROW_SIZE: usize = 8;
    let row_indices = [3u32, 0, 4, 2, 1];
    let length = row_indices.len() * ROW_SIZE;
    let ctx = create_context::<B>();
    let mut commands = ctx.create_command_buffer(None, None).unwrap();
    let rows: Vec<_> = (0..length).map(|i| bf16::from_f32(i as f32)).collect();
    let input = create_buffer_with_data::<B, _>(&ctx, &rows);
    let indices = create_buffer_with_data::<B, _>(&ctx, &row_indices);
    let mut output = create_buffer::<B, bf16>(&ctx, length);
    let kernel = <B::Kernels as Kernels<B>>::VisionGatherRowsKernel::new(&ctx, DataType::BF16).unwrap();
    kernel.encode(&input, &indices, &mut output, ROW_SIZE as u32, row_indices.len() as u32, &mut commands);
    submit_command_buffer(commands);

    let expected: Vec<_> =
        row_indices.iter().flat_map(|&row| &rows[row as usize * ROW_SIZE..][..ROW_SIZE]).copied().collect();
    assert_eq!(buffer_to_vec::<B, bf16>(&ctx, &output), expected);
}

#[uzu_test]
fn vision_gather_rows() {
    for_each_backend!(|B| check_gather_rows::<B>());
}
