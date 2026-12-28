use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use criterion::{
    Bencher, Throughput,
    measurement::{Measurement, ValueFormatter, WallTime},
};
use futures::executor::block_on;

use crate::backends::common::{
    Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
    capture_matcher::CAPTURE_MATCHER,
};

/// Time only GPU work. Bound consecutive iterations in a command buffer independently of
/// Criterion's sample size so a longer sample doesn't turn into a longer run of one pipeline.
pub fn iter_encode_batches<B: Backend>(
    context: &B::Context,
    pool: Option<&Arc<B::AllocationPool>>,
    bencher: &mut Bencher<'_, impl Measurement<Value = Duration>>,
    benchmark_path: &str,
    iterations_per_buffer: usize,
    mut encode: impl FnMut(&mut B::Encoder),
) {
    assert!(iterations_per_buffer > 0);
    bencher.iter_custom(|mut remaining| {
        let mut total = Duration::ZERO;
        while remaining > 0 {
            let count = remaining.min(iterations_per_buffer as u64);
            let _capture = CAPTURE_MATCHER
                .capture::<B>(context, benchmark_path)
                .unwrap_or_else(|error| panic!("failed to capture benchmark {benchmark_path}: {error}"));
            let mut cb = context.create_command_buffer(Some(benchmark_path), pool.cloned()).unwrap();
            for _ in 0..count {
                encode(&mut cb);
            }
            let completed = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
            total += completed.gpu_execution_time().unwrap();
            remaining -= count;
        }
        total
    });
}

/// Duration measurement for benchmarks that report useful FLOPs and bytes per iteration.
pub struct FlopsAndBytes;

impl Measurement for FlopsAndBytes {
    type Intermediate = Instant;
    type Value = Duration;

    fn start(&self) -> Instant {
        WallTime.start()
    }

    fn end(
        &self,
        start: Instant,
    ) -> Duration {
        WallTime.end(start)
    }

    fn add(
        &self,
        left: &Duration,
        right: &Duration,
    ) -> Duration {
        WallTime.add(left, right)
    }

    fn zero(&self) -> Duration {
        WallTime.zero()
    }

    fn to_f64(
        &self,
        duration: &Duration,
    ) -> f64 {
        WallTime.to_f64(duration)
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        self
    }
}

impl ValueFormatter for FlopsAndBytes {
    fn scale_values(
        &self,
        typical: f64,
        values: &mut [f64],
    ) -> &'static str {
        WallTime.formatter().scale_values(typical, values)
    }

    fn scale_for_machines(
        &self,
        values: &mut [f64],
    ) -> &'static str {
        WallTime.formatter().scale_for_machines(values)
    }

    fn scale_throughputs(
        &self,
        typical: f64,
        throughput: &Throughput,
        values: &mut [f64],
    ) -> &'static str {
        // Criterion passes durations in nanoseconds. Bytes/ns is GB/s and kilo-ops/ns is TOPS.
        let (quantity, unit) = match *throughput {
            Throughput::Elements(flops)
            | Throughput::ElementsAndBytes {
                elements: flops,
                ..
            } => (flops as f64 / 1_000.0, "TOPS"),
            Throughput::Bytes(bytes) | Throughput::BytesDecimal(bytes) => (bytes as f64, "GB/s"),
            _ => return WallTime.formatter().scale_throughputs(typical, throughput, values),
        };
        for ns in values {
            *ns = quantity / *ns;
        }
        unit
    }
}
