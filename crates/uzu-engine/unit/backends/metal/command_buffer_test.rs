use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        metal::{Metal, command_buffer::MAX_CACHED_CONSTANT_ALLOCATORS},
    },
    tests::helpers::create_context,
};

#[uzu_test]
fn completed_command_buffer_recycles_constant_allocator() {
    let context = create_context::<Metal>();
    assert_eq!(context.constant_allocator_cache.lock().len(), 0);

    let mut cb1 = context.create_command_buffer(None, None).unwrap();
    drop(cb1.allocate_constant(64).unwrap());
    block_on(cb1.end_encoding().submit().wait_until_completed()).unwrap();
    assert_eq!(context.constant_allocator_cache.lock().len(), 1);

    let mut cb2 = context.create_command_buffer(None, None).unwrap();
    assert_eq!(context.constant_allocator_cache.lock().len(), 0);
    drop(cb2.allocate_constant(64).unwrap());
    block_on(cb2.end_encoding().submit().wait_until_completed()).unwrap();
    assert_eq!(context.constant_allocator_cache.lock().len(), 1);

    let executables = (0..MAX_CACHED_CONSTANT_ALLOCATORS + 2)
        .map(|_| {
            let mut cb = context.create_command_buffer(None, None).unwrap();
            drop(cb.allocate_constant(64).unwrap());
            cb.end_encoding()
        })
        .collect::<Vec<_>>();
    let pendings = executables.into_iter().map(CommandBufferExecutable::submit).collect::<Vec<_>>();
    for pending in pendings {
        block_on(pending.wait_until_completed()).unwrap();
    }
    assert_eq!(context.constant_allocator_cache.lock().len(), MAX_CACHED_CONSTANT_ALLOCATORS);
}
