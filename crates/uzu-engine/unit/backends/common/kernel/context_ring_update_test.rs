use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{Backend, Context, Kernels, kernel::ContextRingUpdateKernel},
    tests::{
        formal::formal_vectors,
        helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_backend, submit_command_buffer},
    },
};

fn check_context_ring_update<B: Backend>() {
    let context = create_context::<B>();
    let kernel = <B::Kernels as Kernels<B>>::ContextRingUpdateKernel::new(&context).unwrap();
    for vector in formal_vectors("ring") {
        let to_u32 = |field: &[u64]| -> Vec<u32> { field.iter().map(|&value| value as u32).collect() };
        let [capacity, offset, length] = to_u32(&vector[0])[..] else {
            panic!("ring vector without capacity, offset and length");
        };
        let tokens = to_u32(&vector[1]);
        let ring: Vec<u32> = [offset, length].into_iter().chain((0..capacity).map(|slot| 900 + slot)).collect();

        // Buffers cannot be empty, and the kernel must not read past `input_length`.
        let input: Vec<u32> = tokens.iter().copied().chain([u32::MAX]).collect();
        let input = create_buffer_with_data::<B, u32>(&context, &input);
        let mut ring = create_buffer_with_data::<B, u32>(&context, &ring);
        let mut commands = context.create_command_buffer(None, None).unwrap();
        kernel.encode(&input, &mut ring, capacity, tokens.len() as u32, &mut commands);
        submit_command_buffer(commands);

        assert_eq!(
            buffer_to_vec::<B, u32>(&context, &ring),
            to_u32(&vector[2]),
            "capacity={capacity}, offset={offset}, length={length}, pushed={}",
            tokens.len(),
        );
    }
}

#[uzu_test]
fn context_ring_update_matches_formal_model() {
    for_each_backend!(|B| check_context_ring_update::<B>());
}
