use std::{
    range::Range,
    time::{Duration, Instant},
};

use futures::executor::block_on;
use metal::MTLDevice;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
            SparseBuffer,
        },
        metal::{Metal, buffer::sparse::MetalSparseBuffer, context::MetalContext},
    },
    tests::helpers::{buffer_readback, buffer_to_vec, create_buffer, create_context, submit_command_buffer},
};

fn fill(
    context: &MetalContext,
    buffer: &mut MetalSparseBuffer,
    range: Range<usize>,
    value: u8,
) {
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    command_buffer.encode_fill((&mut *buffer).subrange_mut(range), value);
    submit_command_buffer::<Metal, _>(command_buffer);
}

fn assert_filled(
    context: &MetalContext,
    buffer: &MetalSparseBuffer,
    range: Range<usize>,
    value: u8,
) {
    let bytes = buffer_to_vec::<Metal, u8>(context, &buffer_readback::<Metal>(context, buffer.subrange(range)));
    assert!(bytes.iter().all(|&byte| byte == value), "bytes {range:?} are not all {value}");
}

#[uzu_test]
fn sparse_hole_survives_growth_and_neighbours_keep_their_data() {
    let context = create_context::<Metal>();
    let mut buffer = context.create_sparse_buffer(1 << 30).unwrap();
    let page = buffer.page_size();

    buffer.map(3 * page).unwrap();
    for index in 0..3 {
        fill(&context, &mut buffer, (index * page..(index + 1) * page).into(), index as u8 + 1);
    }
    buffer.unmap_range((page..2 * page).into());
    assert_eq!(buffer.mapped_bytes(), 2 * page);

    // The hole stays a hole: `map` only grows past the furthest row.
    buffer.map(2 * page + 1).unwrap();
    buffer.map(4 * page).unwrap();
    assert_eq!(buffer.mapped_bytes(), 3 * page);
    fill(&context, &mut buffer, (3 * page..4 * page).into(), 9);
    assert_filled(&context, &buffer, (0..page).into(), 1);
    assert_filled(&context, &buffer, (2 * page..3 * page).into(), 3);
    assert_filled(&context, &buffer, (3 * page..4 * page).into(), 9);

    // Unmapping again is a no-op, and a range can be filled back.
    buffer.unmap_range((page..2 * page).into());
    buffer.map_range((0..4 * page).into()).unwrap();
    assert_eq!(buffer.mapped_bytes(), 4 * page);
    fill(&context, &mut buffer, (page..2 * page).into(), 7);
    assert_filled(&context, &buffer, (0..page).into(), 1);
    assert_filled(&context, &buffer, (page..2 * page).into(), 7);
    assert_filled(&context, &buffer, (2 * page..3 * page).into(), 3);
}

/// Two buffers trade heap pages at random. A page leased twice would show the other buffer's data.
#[uzu_test]
fn sparse_random_ranges_never_share_pages() {
    const PAGES: usize = 24;
    let context = create_context::<Metal>();
    let mut rng = SmallRng::seed_from_u64(7);
    let mut buffers = [(); 2].map(|()| context.create_sparse_buffer(1 << 30).unwrap());
    let page = buffers[0].page_size();
    let mut contents = [[None::<u8>; PAGES]; 2];
    for step in 0..60u32 {
        let index = rng.random_range(0..2usize);
        let start = rng.random_range(0..PAGES);
        let end = rng.random_range(start + 1..=PAGES);
        let bytes: Range<usize> = (start * page..end * page).into();
        if rng.random_range(0..2) == 0 {
            buffers[index].map_range(bytes).unwrap();
            let value = (step % 250) as u8 + 1;
            fill(&context, &mut buffers[index], bytes, value);
            contents[index][start..end].fill(Some(value));
        } else {
            buffers[index].unmap_range(bytes);
            contents[index][start..end].fill(None);
        }
        for (buffer, contents) in buffers.iter().zip(&contents) {
            assert_eq!(buffer.mapped_bytes(), contents.iter().flatten().count() * page);
            for (index, value) in contents.iter().enumerate() {
                if let Some(value) = value {
                    assert_filled(&context, buffer, (index * page..index * page + 1024).into(), *value);
                }
            }
        }
    }
}

/// A dropped stream leaves work running that still reads the cache.
#[uzu_test]
fn sparse_pages_outlive_the_work_submitted_before_unmapping() {
    let context = create_context::<Metal>();
    for drop_buffer in [false, true] {
        let mut buffer = context.create_sparse_buffer(1 << 30).unwrap();
        let size = 256 * buffer.page_size();
        buffer.map(size).unwrap();
        fill(&context, &mut buffer, (0..size).into(), 7);

        let mut copy = create_buffer::<Metal, u8>(&context, size);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        for _ in 0..40 {
            command_buffer.encode_copy(buffer.subrange(0..size), &mut copy);
        }
        let pending = command_buffer.end_encoding().submit();
        if drop_buffer {
            drop(buffer);
        } else {
            buffer.unmap_range((0..size).into());
        }
        block_on(pending.wait_until_completed()).unwrap();
        let bytes = buffer_to_vec::<Metal, u8>(&context, &copy);
        assert!(bytes.iter().all(|&byte| byte == 7), "the copy read unmapped pages");
    }
}

/// Memory goes back to the system by whole heaps, so scattered holes have to empty some.
#[uzu_test]
fn sparse_holes_shrink_device_memory() {
    let context = create_context::<Metal>();
    let mut buffers = [(); 4].map(|()| context.create_sparse_buffer(1 << 30).unwrap());
    let page = buffers[0].page_size();
    let before = context.device.current_allocated_size();
    let held = || context.device.current_allocated_size().saturating_sub(before);
    for buffer in &mut buffers {
        buffer.map(128 * page).unwrap();
    }
    assert!(held() >= 4 * 128 * page);
    for buffer in &mut buffers {
        buffer.unmap_range((0..96 * page).into());
    }
    // Pages come back on a notification from the sparse queue. Half of the holes is a loose bound.
    let start = Instant::now();
    while held() > 4 * 80 * page {
        assert!(start.elapsed() < Duration::from_secs(5), "{} MiB still held", held() >> 20);
        std::thread::sleep(Duration::from_millis(5));
    }
}
