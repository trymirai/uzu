use half::bf16;
use uzu_engine_macros::kernel;

use crate::backends::common::gpu_types::hyper_connection::{HYPER_CONNECTION_ROUTES, HYPER_CONNECTION_STREAMS};

const STREAMS: usize = HYPER_CONNECTION_STREAMS as usize;
const ROUTES: usize = HYPER_CONNECTION_ROUTES as usize;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn log_add_exp(
    a: f32,
    b: f32,
) -> f32 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

#[kernel(HyperConnectionRead)]
pub fn hyper_connection_read(
    streams: *const bf16,
    router_weights: *const f32,
    router_biases: *const f32,
    output: *mut bf16,
    routing: *mut f32,
    #[specialize] model_dim: u32,
    sinkhorn_iterations: u32,
    row_count: u32,
) {
    let model_dim = model_dim as usize;
    let row_size = STREAMS * model_dim;
    let weights = unsafe { std::slice::from_raw_parts(router_weights, ROUTES * row_size) };
    let biases = unsafe { std::slice::from_raw_parts(router_biases, ROUTES) };
    for row in 0..row_count as usize {
        let row_streams = unsafe { std::slice::from_raw_parts(streams.add(row * row_size), row_size) };
        let output = unsafe { std::slice::from_raw_parts_mut(output.add(row * model_dim), model_dim) };
        let routing = unsafe { std::slice::from_raw_parts_mut(routing.add(row * ROUTES), ROUTES) };

        let mean_square = row_streams.iter().map(|x| x.to_f32() * x.to_f32()).sum::<f32>() / row_size as f32;
        let scale = 1.0 / (mean_square + 1e-6).sqrt();
        for ((route, weights), bias) in routing.iter_mut().zip(weights.chunks_exact(row_size)).zip(biases) {
            let dot = row_streams.iter().zip(weights).map(|(x, weight)| x.to_f32() * weight).sum::<f32>();
            *route = dot * scale + bias;
        }

        let (gates, mix) = routing.split_at_mut(2 * STREAMS);
        for gate in gates.iter_mut() {
            *gate = sigmoid(*gate);
        }
        for write_gate in &mut gates[STREAMS..] {
            *write_gate *= 2.0;
        }
        for _ in 0..sinkhorn_iterations {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3)] {
                let sum = log_add_exp(mix[a], mix[b]);
                mix[a] -= sum;
                mix[b] -= sum;
            }
        }
        for weight in mix {
            *weight = weight.exp();
        }

        let (first, second) = row_streams.split_at(model_dim);
        for ((output, first), second) in output.iter_mut().zip(first).zip(second) {
            *output = bf16::from_f32(gates[0] * first.to_f32() + gates[1] * second.to_f32());
        }
    }
}

#[kernel(HyperConnectionWrite)]
pub fn hyper_connection_write(
    streams: *mut bf16,
    routing: *const f32,
    update: *const bf16,
    #[specialize] model_dim: u32,
    row_count: u32,
) {
    let model_dim = model_dim as usize;
    let row_size = STREAMS * model_dim;
    for row in 0..row_count as usize {
        let row_streams = unsafe { std::slice::from_raw_parts_mut(streams.add(row * row_size), row_size) };
        let routing = unsafe { std::slice::from_raw_parts(routing.add(row * ROUTES), ROUTES) };
        let update = unsafe { std::slice::from_raw_parts(update.add(row * model_dim), model_dim) };
        let write_gates = &routing[STREAMS..2 * STREAMS];
        let mix = &routing[2 * STREAMS..];
        let (first, second) = row_streams.split_at_mut(model_dim);
        for ((first, second), update) in first.iter_mut().zip(second).zip(update) {
            let (a, b, update) = (first.to_f32(), second.to_f32(), update.to_f32());
            *first = bf16::from_f32(mix[0] * a + mix[1] * b + write_gates[0] * update);
            *second = bf16::from_f32(mix[2] * a + mix[3] * b + write_gates[1] * update);
        }
    }
}
