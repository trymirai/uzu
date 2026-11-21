use std::time::{Duration, Instant};

use criterion::{
    Throughput,
    measurement::{Measurement, ValueFormatter, WallTime},
};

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
        // Criterion passes durations in nanoseconds. Bytes/ns is GB/s and kiloFLOPs/ns is TFLOP/s.
        let (quantity, unit) = match *throughput {
            Throughput::Elements(flops)
            | Throughput::ElementsAndBytes {
                elements: flops,
                ..
            } => (flops as f64 / 1_000.0, "TFLOP/s"),
            Throughput::Bytes(bytes) | Throughput::BytesDecimal(bytes) => (bytes as f64, "GB/s"),
            _ => return WallTime.formatter().scale_throughputs(typical, throughput, values),
        };
        for ns in values {
            *ns = quantity / *ns;
        }
        unit
    }
}
