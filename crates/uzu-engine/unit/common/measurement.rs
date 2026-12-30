use std::{
    cell::Cell,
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

/// Criterion calls a selected benchmark repeatedly. Build its fixture once,
/// on the first call, before the bencher starts timing iterations.
pub fn with_setup<M: Measurement, F: FnMut(&mut Bencher<'_, M>)>(
    setup: impl FnOnce() -> F
) -> impl FnMut(&mut Bencher<'_, M>) {
    let mut run = std::cell::LazyCell::new(setup);
    move |bencher| std::cell::LazyCell::force_mut(&mut run)(bencher)
}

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
#[derive(Default)]
pub struct FlopsAndBytes {
    /// Some kernels can count bytes only after inspecting the selected inputs.
    pub measured_bytes: Cell<Option<u64>>,
}

impl Measurement for &FlopsAndBytes {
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
        *self
    }
}

impl ValueFormatter for FlopsAndBytes {
    fn format_throughput(
        &self,
        throughput: &Throughput,
        ns: f64,
    ) -> String {
        let mut value = [ns];
        let unit = self.scale_throughputs(ns, throughput, &mut value);
        let rate = format!("{:.4} {unit}", value[0]);
        if let Some(bytes) = self.measured_bytes.get() {
            format!("{rate} / {:.2} GB/s", bytes as f64 / ns)
        } else {
            rate
        }
    }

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

#[uzu_engine_macros::uzu_test]
fn filtered_bench_skips_setup() {
    let mut criterion = criterion::Criterion::default().with_filter("^Metal/Kernel/Moe/");
    criterion
        .benchmark_group("Metal/Kernel/GDNTreeVerify")
        .bench_function("T8", with_setup(|| -> fn(&mut Bencher) { panic!("a filtered benchmark built its fixture") }));
}

#[uzu_engine_macros::uzu_test]
fn measured_traffic_uses_the_same_sample_as_flops() {
    let measurement = FlopsAndBytes::default();
    let flops = Throughput::Elements(500_000_000);
    assert_eq!(measurement.format_throughput(&flops, 100_000.0), "5.0000 TOPS");
    measurement.measured_bytes.set(Some(54_000_000));
    assert_eq!(measurement.format_throughput(&flops, 100_000.0), "5.0000 TOPS / 540.00 GB/s");
}
