use std::time::Instant;

use futures::executor::block_on;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
        CommandBufferPending, Context, TimestampSpan,
    },
    tests::helpers::{create_context, for_each_non_cpu_backend},
};

const GROUPS: [&str; 3] = ["decoder", "decoder/layer 0", "decoder/layer 1"];

fn record<B: Backend>(mut command_buffer: <B::CommandBuffer as CommandBuffer<B>>::Encoding) -> Box<[TimestampSpan]> {
    {
        let command_buffer = &mut *command_buffer.debug_group("decoder");
        let mut buffer = command_buffer.allocate_scratch(256).unwrap();
        command_buffer.encode_fill(&mut buffer, 7);
        for layer in ["layer 0", "layer 1"] {
            let command_buffer = &mut *command_buffer.debug_group(layer);
            let mut buffer = command_buffer.allocate_scratch(256).unwrap();
            command_buffer.encode_fill(&mut buffer, 7);
        }
    }
    let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    completed.timestamps().into()
}

// Metal's fill is a debug group too, so its spans reach each command.
#[cfg(backend = "metal")]
#[uzu_test]
fn debug_groups_time_their_full_path_down_to_kernels() {
    use crate::backends::metal::Metal;

    let context = create_context::<Metal>();
    let spans = record::<Metal>(context.create_command_buffer(None, None).unwrap().with_timestamps());
    assert_eq!(
        spans.iter().map(|span| span.name.as_str()).collect::<Vec<_>>(),
        [
            "decoder",
            "decoder/BlitFill",
            "decoder/layer 0",
            "decoder/layer 0/BlitFill",
            "decoder/layer 1",
            "decoder/layer 1/BlitFill"
        ]
    );
}

#[uzu_test]
fn only_command_buffers_asked_for_timestamps_record_them() {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let spans = record::<B>(context.create_command_buffer(None, None).unwrap().with_timestamps());
        let groups =
            spans.iter().map(|span| span.name.as_str()).filter(|name| GROUPS.contains(name)).collect::<Vec<_>>();
        assert_eq!(groups, GROUPS);
        for span in &spans {
            assert!(span.start <= span.end, "{} ends before it starts", span.name);
            if let Some((parent_name, _)) = span.name.rsplit_once('/') {
                let parent = spans.iter().find(|parent| parent.name == parent_name).unwrap();
                assert!(parent.start <= span.start && span.end <= parent.end, "{} is outside {parent_name}", span.name);
            }
        }
        assert!(record::<B>(context.create_command_buffer(None, None).unwrap()).is_empty());
    });
}

// CPU spans are compared against these directly in traces, so they must land on the host clock.
#[uzu_test]
fn spans_fall_between_submission_and_completion_on_the_host_clock() {
    for_each_non_cpu_backend!(|B| {
        let context = create_context::<B>();
        let command_buffer = context.create_command_buffer(None, None).unwrap().with_timestamps();
        let submitted = Instant::now();
        let spans = record::<B>(command_buffer);
        let completed = Instant::now();
        for span in &spans {
            assert!(submitted <= span.start, "{} starts {:?} before submission", span.name, submitted - span.start);
            assert!(span.end <= completed, "{} ends {:?} after completion", span.name, span.end - completed);
        }
    });
}
