use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, Context, Kernels,
            kernel::{indexer::IndexerKernel, matmul::MatmulKernel},
        },
        metal::{Metal, context::MetalContext, kernel::indexer::IndexerMetalKernel},
    },
    data_type::DataType,
    tests::{
        helpers::{buffer_to_vec, create_buffer},
        matmul::{Case, Shape, deterministic_input, harness::run},
    },
};

const RATIO: u32 = 128;
const ROWS: u32 = 8;

/// The projection output, the draft rows and the counter words (arrivals, expected) of a projection followed by
/// PrepareDraftBlocks; the counter is `None` when no matmul published. `waiting` marks a waiting dispatch ahead of
/// the matmul in the same barrier-free stretch.
fn project(
    context: &MetalContext,
    m: u32,
    overlap: bool,
    waiting: bool,
) -> (Vec<bf16>, Vec<i32>, Option<[u32; 2]>) {
    let mut kernel = <<Metal as Backend>::Kernels as Kernels>::MatmulKernel::new(
        context,
        DataType::BF16,
        DataType::BF16,
        DataType::BF16,
    )
    .unwrap();
    let indexer = IndexerMetalKernel::new(context, 4, 128, RATIO, context.supports_mxu).unwrap();
    let mut rows = create_buffer::<Metal, i32>(context, (ROWS * RATIO) as usize);
    let mut rows_copy = create_buffer::<Metal, i32>(context, (ROWS * RATIO) as usize);
    let mut counter = create_buffer::<Metal, u32>(context, 16);
    let mut published = false;
    let input = deterministic_input::<bf16>(Case::new(Shape {
        m,
        k: 256,
        n: 512,
    }));
    let output = run::<Metal, bf16>(context, &mut kernel, &input, |kernel, args, command_buffer| {
        command_buffer.waiting_dispatch = waiting;
        if overlap {
            command_buffer.overlap_next_matmul();
        }
        kernel.encode(args, command_buffer).unwrap();
        indexer.prepare_draft_blocks(None::<&<Metal as Backend>::GlobalGpuBuffer>, ROWS, 0, &mut rows, command_buffer);
        if let Some((completion, _)) = command_buffer.published_completion.take() {
            published = true;
            // Reading the draft rows waits for both producers; the counter itself is not tracked.
            command_buffer.encode_copy(&rows, &mut rows_copy);
            command_buffer.encode_copy(&completion, &mut counter);
        }
    });
    let words = buffer_to_vec::<Metal, u32>(context, &counter);
    (output, buffer_to_vec::<Metal, i32>(context, &rows), published.then(|| [words[0], words[1]]))
}

/// A publishing Gemm and PrepareDraftBlocks arrive exactly as often as the layer will wait for, and publishing
/// changes no result; a matmul that is not a Gemm publishes nothing.
#[uzu_test]
fn overlap_counts_every_producer() {
    let context = block_on(<Metal as Backend>::Context::new()).expect("Metal context");
    // The overlap is enabled with MXU only.
    if !context.supports_mxu {
        return;
    }
    let (output, draft_rows, _) = project(&context, 64, false, false);
    let (overlapped, overlapped_rows, counter) = project(&context, 64, true, false);
    let [arrived, expected] = counter.expect("a Gemm publishes");
    assert!(expected > 1 && arrived == expected, "arrivals {arrived} of {expected}");
    assert_eq!(output, overlapped);
    assert_eq!(draft_rows, overlapped_rows);
    assert!(project(&context, 1, true, false).2.is_none(), "a Gemv publishes nothing");
    assert!(project(&context, 64, true, true).2.is_none(), "a Gemm behind a waiting dispatch keeps the barrier");
}
