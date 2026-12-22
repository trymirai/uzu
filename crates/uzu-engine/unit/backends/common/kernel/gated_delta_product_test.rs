use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::{
                GatedDeltaProductGateNormKernel, GatedDeltaProductScanKernel, WideResidualExpandKernel,
                WideResidualStepKernel,
            },
        },
        cpu::Cpu,
    },
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_non_cpu_backend},
    },
};

const HEADS: usize = 5;
const STEPS: usize = 3;
const HEAD_DIM: usize = 128;
const VALUE_HEAD_DIM: usize = 64;
const TOKENS: usize = 6;
const GATE_OFFSET: usize = HEADS * (HEAD_DIM * (1 + STEPS) + VALUE_HEAD_DIM * STEPS);
const ROW: usize = GATE_OFFSET + HEADS * (VALUE_HEAD_DIM + STEPS + 1);

fn random(
    rng: &mut SmallRng,
    length: usize,
) -> Vec<f32> {
    (0..length).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn random_bf16(
    rng: &mut SmallRng,
    length: usize,
) -> Vec<bf16> {
    random(rng, length).into_iter().map(bf16::from_f32).collect()
}

/// Mixer output and final state after `TOKENS` tokens, scanned in pieces of `chunk` tokens.
fn mix<B: Backend>(chunk: usize) -> (Vec<bf16>, Vec<f32>) {
    let context = block_on(B::Context::new()).unwrap();
    let mut rng = SmallRng::seed_from_u64(7);
    let projected = random_bf16(&mut rng, TOKENS * ROW);
    let a_log = create_buffer_with_data::<B, f32>(&context, &random(&mut rng, HEADS));
    let dt_bias = create_buffer_with_data::<B, f32>(&context, &random(&mut rng, HEADS));
    let scales = create_buffer_with_data::<B, f32>(&context, &random(&mut rng, HEADS * VALUE_HEAD_DIM));
    let mut state = create_buffer_with_data::<B, f32>(&context, &random(&mut rng, HEADS * VALUE_HEAD_DIM * HEAD_DIM));
    let scan = <B::Kernels as Kernels<B>>::GatedDeltaProductScanKernel::new(&context, STEPS as u32).unwrap();
    let gate_norm = <B::Kernels as Kernels<B>>::GatedDeltaProductGateNormKernel::new(&context).unwrap();
    let mut mixed = Vec::new();
    for rows in projected.chunks(chunk * ROW) {
        let tokens = rows.len() / ROW;
        let projected = create_buffer_with_data::<B, bf16>(&context, rows);
        let mut values = create_buffer::<B, f32>(&context, tokens * HEADS * VALUE_HEAD_DIM);
        let mut output = create_buffer::<B, bf16>(&context, tokens * HEADS * VALUE_HEAD_DIM);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        scan.encode(
            &projected,
            &a_log,
            &dt_bias,
            &mut state,
            &mut values,
            HEADS as u32,
            ROW as u32,
            tokens as u32,
            &mut command_buffer,
        );
        gate_norm.encode(
            &values,
            &projected,
            &scales,
            &mut output,
            HEADS as u32,
            VALUE_HEAD_DIM as u32,
            GATE_OFFSET as u32,
            ROW as u32,
            1e-5,
            tokens as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        mixed.extend(buffer_to_vec::<B, bf16>(&context, &output));
    }
    (mixed, buffer_to_vec::<B, f32>(&context, &state))
}

#[uzu_test]
fn gated_delta_product_matches_cpu() {
    let (expected, expected_state) = mix::<Cpu>(TOKENS);
    for_each_non_cpu_backend!(|B| {
        for chunk in [1, 4, TOKENS] {
            let (output, state) = mix::<B>(chunk);
            assert_eq_float::<bf16>(&expected, &output, 0.02, &format!("mixer output, {chunk} tokens at a time"));
            assert_eq_float::<f32>(&expected_state, &state, 1e-3, &format!("state, {chunk} tokens at a time"));
        }
    });
}

/// Streams and mixed output of an expand followed by one step.
fn residual<B: Backend>(
    has_update: bool,
    has_norm: bool,
) -> (Vec<f32>, Vec<bf16>) {
    const MODEL_DIM: usize = 3072;
    const STREAMS: usize = 3;
    const ROWS: usize = 2;
    let context = block_on(B::Context::new()).unwrap();
    let mut rng = SmallRng::seed_from_u64(11);
    let input = create_buffer_with_data::<B, bf16>(&context, &random_bf16(&mut rng, ROWS * MODEL_DIM));
    let update = create_buffer_with_data::<B, bf16>(&context, &random_bf16(&mut rng, ROWS * MODEL_DIM));
    let [keep, gain, read] =
        std::array::from_fn(|_| create_buffer_with_data::<B, f32>(&context, &random(&mut rng, STREAMS)));
    let scales = create_buffer_with_data::<B, f32>(&context, &random(&mut rng, MODEL_DIM));
    let mut stream = create_buffer::<B, f32>(&context, ROWS * STREAMS * MODEL_DIM);
    let mut mixed = create_buffer::<B, bf16>(&context, ROWS * MODEL_DIM);
    let expand = <B::Kernels as Kernels<B>>::WideResidualExpandKernel::new(&context).unwrap();
    let step = <B::Kernels as Kernels<B>>::WideResidualStepKernel::new(
        &context,
        MODEL_DIM as u32,
        STREAMS as u32,
        has_update,
        has_norm,
    )
    .unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    expand.encode(&input, &mut stream, MODEL_DIM as u32, STREAMS as u32, ROWS as u32, &mut command_buffer);
    step.encode(
        &mut stream,
        has_update.then_some(&update),
        has_update.then_some(&keep),
        has_update.then_some(&gain),
        &read,
        has_norm.then_some(&scales),
        &mut mixed,
        1e-5,
        ROWS as u32,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (buffer_to_vec::<B, f32>(&context, &stream), buffer_to_vec::<B, bf16>(&context, &mixed))
}

#[uzu_test]
fn wide_residual_matches_cpu() {
    for (has_update, has_norm) in [(false, true), (true, true), (true, false)] {
        let (expected_stream, expected) = residual::<Cpu>(has_update, has_norm);
        for_each_non_cpu_backend!(|B| {
            let (stream, mixed) = residual::<B>(has_update, has_norm);
            let case = format!("update {has_update}, norm {has_norm}");
            assert_eq_float::<f32>(&expected_stream, &stream, 1e-5, &format!("streams, {case}"));
            assert_eq_float::<bf16>(&expected, &mixed, 0.02, &format!("mixed, {case}"));
        });
    }
}
