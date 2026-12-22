use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::{gdn_conv::CONV_STATE_TAPS, trie::TrieNode},
            kernel::{
                DeltaNetConvUpdateKernel, GatedDeltaProductConvAcceptKernel, GatedDeltaProductGateNormKernel,
                GatedDeltaProductScanKernel, GatedDeltaProductTreeConvKernel, GatedDeltaProductTreeScanKernel,
                WideResidualExpandKernel, WideResidualStepKernel,
            },
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::{
        assert::assert_eq_float,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend, for_each_non_cpu_backend},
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
    let scan = <B::Kernels as Kernels<B>>::GatedDeltaProductScanKernel::new(&context, STEPS as u32, false).unwrap();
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
            Some(&mut values),
            None::<&<B as Backend>::GlobalGpuBuffer>,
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

const PARENTS: [i32; TOKENS] = [-1, 0, 1, 1, 3, 0];
const KERNEL_SIZE: usize = CONV_STATE_TAPS as usize + 1;

/// Inputs of a mixer whose convolution and scan have both seen earlier tokens.
struct Committed<B: Backend> {
    context: std::sync::Arc<B::Context>,
    projected: Vec<bf16>,
    conv_weight: B::GlobalGpuBuffer,
    a_log: B::GlobalGpuBuffer,
    dt_bias: B::GlobalGpuBuffer,
    conv: B::GlobalGpuBuffer,
    state: B::GlobalGpuBuffer,
}

impl<B: Backend> Committed<B> {
    fn new() -> Self {
        let context = block_on(B::Context::new()).unwrap();
        let mut rng = SmallRng::seed_from_u64(13);
        let mut buffer = |length| create_buffer_with_data::<B, f32>(&context, &random(&mut rng, length));
        let conv_weight = buffer(GATE_OFFSET * KERNEL_SIZE);
        let (a_log, dt_bias) = (buffer(HEADS), buffer(HEADS));
        let conv = buffer(GATE_OFFSET * (KERNEL_SIZE - 1));
        let state = buffer(HEADS * VALUE_HEAD_DIM * HEAD_DIM);
        Self {
            projected: random_bf16(&mut rng, TOKENS * ROW),
            context,
            conv_weight,
            a_log,
            dt_bias,
            conv,
            state,
        }
    }

    /// Output of every node, and the conv and recurrent states after accepting `accepted`.
    fn verify_tree(
        mut self,
        accepted: &[u32],
    ) -> [Vec<f32>; 3] {
        let context = &self.context;
        let nodes = PARENTS.map(|parent| TrieNode {
            trie_start: 0,
            trie_end: 0,
            height: 0,
            parent,
        });
        let nodes = create_buffer_with_data::<B, u32>(context, bytemuck::cast_slice(&nodes));
        let projected = create_buffer_with_data::<B, bf16>(context, &self.projected);
        let accepted_rows = create_buffer_with_data::<B, u32>(context, accepted);
        let mut convolved = create_buffer::<B, bf16>(context, TOKENS * ROW);
        let mut values = create_buffer::<B, f32>(context, TOKENS * HEADS * VALUE_HEAD_DIM);
        type K<B> = <B as Backend>::Kernels;
        let conv = <K<B> as Kernels<B>>::GatedDeltaProductTreeConvKernel::new(context).unwrap();
        let scan = <K<B> as Kernels<B>>::GatedDeltaProductTreeScanKernel::new(context, STEPS as u32).unwrap();
        let conv_accept = <K<B> as Kernels<B>>::GatedDeltaProductConvAcceptKernel::new(context).unwrap();
        let accept = <K<B> as Kernels<B>>::GatedDeltaProductScanKernel::new(context, STEPS as u32, true).unwrap();
        let (heads, row, conv_dim, tokens) = (HEADS as u32, ROW as u32, GATE_OFFSET as u32, TOKENS as u32);
        let count = accepted.len() as u32;
        let mut cb = context.create_command_buffer(None, None).unwrap();
        conv.encode(&projected, &nodes, &self.conv_weight, &self.conv, &mut convolved, conv_dim, row, tokens, &mut cb);
        scan.encode(
            &convolved,
            &nodes,
            &self.a_log,
            &self.dt_bias,
            &self.state,
            &mut values,
            heads,
            row,
            tokens,
            &mut cb,
        );
        conv_accept.encode(&projected, &accepted_rows, &mut self.conv, row, count, conv_dim, &mut cb);
        accept.encode(
            &convolved,
            &self.a_log,
            &self.dt_bias,
            &mut self.state,
            None::<&mut <B as Backend>::GlobalGpuBuffer>,
            Some(&accepted_rows),
            heads,
            row,
            count,
            &mut cb,
        );
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        [&values, &self.conv, &self.state].map(|buffer| buffer_to_vec::<B, f32>(context, buffer))
    }

    /// The same for `path` decoded one token at a time.
    fn decode(
        mut self,
        path: &[u32],
    ) -> [Vec<f32>; 3] {
        let context = &self.context;
        type K<B> = <B as Backend>::Kernels;
        let conv = <K<B> as Kernels<B>>::DeltaNetConvUpdateKernel::new(context, DataType::BF16, false).unwrap();
        let scan = <K<B> as Kernels<B>>::GatedDeltaProductScanKernel::new(context, STEPS as u32, false).unwrap();
        let mut outputs = Vec::new();
        for &token in path {
            let mut row = create_buffer_with_data::<B, bf16>(context, &self.projected[token as usize * ROW..][..ROW]);
            let mut values = create_buffer::<B, f32>(context, HEADS * VALUE_HEAD_DIM);
            let mut cb = context.create_command_buffer(None, None).unwrap();
            conv.encode(
                &self.conv_weight,
                None::<&<B as Backend>::GlobalGpuBuffer>,
                &mut row,
                &mut self.conv,
                KERNEL_SIZE as u32,
                GATE_OFFSET as u32,
                CONV_STATE_TAPS,
                &mut cb,
            );
            scan.encode(
                &row,
                &self.a_log,
                &self.dt_bias,
                &mut self.state,
                Some(&mut values),
                None::<&<B as Backend>::GlobalGpuBuffer>,
                HEADS as u32,
                ROW as u32,
                1,
                &mut cb,
            );
            block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
            outputs.extend(buffer_to_vec::<B, f32>(context, &values));
        }
        let [conv, state] = [&self.conv, &self.state].map(|buffer| buffer_to_vec::<B, f32>(context, buffer));
        [outputs, conv, state]
    }
}

#[uzu_test]
fn draft_tree_matches_decoding_each_path() {
    const PATHS: [&[u32]; 4] = [&[0], &[0, 5], &[0, 1, 2], &[0, 1, 3, 4]];
    const VALUES: usize = HEADS * VALUE_HEAD_DIM;
    for path in PATHS {
        let [expected, expected_conv, expected_state] = Committed::<Cpu>::new().decode(path);
        for_each_backend!(|B| {
            let [nodes, conv, state] = Committed::<B>::new().verify_tree(path);
            let outputs: Vec<f32> =
                path.iter().flat_map(|&node| nodes[node as usize * VALUES..][..VALUES].to_vec()).collect();
            assert_eq_float::<f32>(&expected, &outputs, 1e-2, &format!("outputs of {path:?}"));
            assert_eq_float::<f32>(&expected_conv, &conv, 1e-6, &format!("conv state after {path:?}"));
            assert_eq_float::<f32>(&expected_state, &state, 1e-2, &format!("state after {path:?}"));
        });
    }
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
