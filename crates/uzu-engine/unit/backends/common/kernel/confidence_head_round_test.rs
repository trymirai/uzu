use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable,
            CommandBufferPending, Context, Kernels, TimestampSpan,
            gpu_types::{
                confidence_head::{
                    ConfidenceHeadParams, ConfidenceHeadRoundParams, ConfidenceHeadRoundWeight, POOL_FEATURES,
                    SLOT_NUMBERS,
                },
                weaver::{FrontierIdx, MetadataIdx, TreeIdx, WeaverSelectionMode},
            },
            kernel::{
                ConfidenceHeadEdgesKernel, ConfidenceHeadNodesKernel, ConfidenceHeadPoolsKernel,
                ConfidenceHeadRoundKernel, WeaverSelectKernel,
            },
        },
        cpu::Cpu,
    },
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

// The shapes of the Qwen4 head (width 64, pool width 16, edge width 128, 512 candidates) and its weaver shape (4
// children per node, 4 nodes per round), four rounds of a tree of depth 8.
const WIDTH: u32 = 64;
const POOL: u32 = 16;
const HIDDEN: u32 = 128;
const CHILDREN: u32 = 4;
const EXPAND: u32 = 4;
const ROUNDS: u32 = 4;
const SLOTS: u32 = 1 + (ROUNDS - 1) * EXPAND;
const CAPACITY: u32 = SLOTS * CHILDREN;
const STRIDE: u32 = 8;
const DEPTHS: u32 = 8;
const VOCAB: u32 = 65_536;
const NOISE_SCALE: f32 = 0.8;
const ROOT_TOKEN: u32 = 7;
const NONE: u32 = u32::MAX;
const THRASH_BYTES: usize = 64 << 20;

fn values(
    count: usize,
    salt: f32,
    scale: f32,
) -> Vec<f32> {
    (0..count).map(|index| ((index as f32 * 0.731 + salt).sin() * 43758.547).fract() * scale).collect()
}

fn bf16s(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

/// (rows, first slot, next round's rows, next round's first slot) of round `round`, as the weaver schedules them
fn round_shape(round: u32) -> (u32, u32, u32, u32) {
    let (rows, start) = if round == 0 {
        (1, 0)
    } else {
        (EXPAND, 1 + EXPAND * (round - 1))
    };
    let next_start = start + rows;
    (rows, start, if next_start < SLOTS { EXPAND } else { 0 }, next_start)
}

fn head_params(candidates: u32) -> ConfidenceHeadParams {
    ConfidenceHeadParams {
        candidates,
        children: CHILDREN,
        tree_slot_count: SLOTS,
        vocab_size: VOCAB,
        logit_cap: 50.0,
        epsilon: 1e-5,
    }
}

struct Inputs {
    candidates: u32,
    lookahead: u32,
    candidate_logits: Vec<f32>,
    candidate_ids: Vec<u32>,
    depth_seeds: Vec<u64>,
    pool_features: Vec<f32>,
    draft: Vec<bf16>,
    token_features: Vec<bf16>,
    segments: Vec<Vec<bf16>>,
    residuals: Vec<Vec<bf16>>,
}

impl Inputs {
    fn new(
        candidates: u32,
        lookahead: u32,
    ) -> Self {
        let count = (DEPTHS * candidates) as usize;
        let candidate_logits = values(count, 0.3, 6.0);
        let candidate_ids = (0..DEPTHS)
            .flat_map(|depth| (0..candidates).map(move |index| (1000 + depth * 7919 + index * 37) % VOCAB))
            .collect::<Vec<_>>();
        let depth_seeds = vec![0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 7, 9, 11, 13, 17, 19];
        // the pool features as the pools kernel derives them from the pool
        let context = create_context::<Cpu>();
        let mut pool_features = create_buffer_with_data::<Cpu, f32>(
            &context,
            &vec![0.0; (DEPTHS * POOL_FEATURES * candidates) as usize],
        );
        let kernel = <<Cpu as Backend>::Kernels as Kernels>::ConfidenceHeadPoolsKernel::new(&context).unwrap();
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        kernel.encode(
            &create_buffer_with_data::<Cpu, f32>(&context, &candidate_logits),
            &create_buffer_with_data::<Cpu, u32>(&context, &candidate_ids),
            &create_buffer_with_data::<Cpu, u64>(&context, &depth_seeds),
            &mut pool_features,
            head_params(candidates),
            DEPTHS,
            NOISE_SCALE,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        let pool_features = buffer_to_vec::<Cpu, f32>(&context, &pool_features);
        let segments = ConfidenceHeadRoundWeight::ALL
            .iter()
            .enumerate()
            .map(|(index, part)| {
                let size = part.size(WIDTH, POOL, HIDDEN) as usize;
                let mut weights = values(size, 5.0 + index as f32, 0.6);
                if *part == ConfidenceHeadRoundWeight::SlotStats {
                    weights[SLOT_NUMBERS as usize..].copy_from_slice(&[1.0, 1.5, 2.0, 2.5]);
                }
                bf16s(&weights)
            })
            .collect();
        let residuals = (0..ROUNDS)
            .map(|round| bf16s(&values((round_shape(round).0 * candidates) as usize, 1.7 + round as f32, 2.0)))
            .collect();
        Self {
            candidates,
            lookahead,
            candidate_logits,
            candidate_ids,
            depth_seeds,
            pool_features,
            draft: bf16s(&values((DEPTHS * WIDTH) as usize, 2.3, 1.0)),
            token_features: bf16s(&values((VOCAB * WIDTH) as usize, 3.1, 1.0)),
            segments,
            residuals,
        }
    }

    fn packed_weights(&self) -> Vec<bf16> {
        let mut packed = vec![bf16::ZERO; ConfidenceHeadRoundWeight::total(WIDTH, POOL, HIDDEN) as usize];
        for (part, segment) in ConfidenceHeadRoundWeight::ALL.iter().zip(&self.segments) {
            let offset = part.offset(WIDTH, POOL, HIDDEN) as usize;
            packed[offset..offset + segment.len()].copy_from_slice(segment);
        }
        packed
    }
}

/// Every buffer a round reads back or writes, as host vectors.
#[derive(Clone)]
struct State {
    node_metadata: Vec<u32>,
    node_valid: Vec<u32>,
    node_token_ids: Vec<u32>,
    node_ancestor_indices: Vec<u32>,
    node_candidate_ids: Vec<u32>,
    node_candidate_logits: Vec<f32>,
    frontier: Vec<u32>,
    packed_tree: Vec<u32>,
    slot_ancestors: Vec<u32>,
    scores: Vec<f32>,
    nodes: Vec<bf16>,
    node_inputs: Vec<bf16>,
    slot_rows: Vec<u32>,
    row_slots: Vec<u32>,
    child_numbers: Vec<f32>,
    child_pools: Vec<u32>,
    child_inputs: Vec<bf16>,
    arrivals: Vec<u32>,
}

impl State {
    /// The buffers as the weaver initializes them before its first round.
    fn initial(candidates: u32) -> Self {
        let mut packed_tree = vec![0; TreeIdx::COUNT * SLOTS as usize];
        packed_tree[TreeIdx::ParentSlot as usize * SLOTS as usize..][..SLOTS as usize].fill(NONE);
        packed_tree[TreeIdx::TokenId as usize * SLOTS as usize] = ROOT_TOKEN;
        packed_tree[TreeIdx::Valid as usize * SLOTS as usize] = 1;
        let mut node_token_ids = vec![0; EXPAND as usize];
        node_token_ids[0] = ROOT_TOKEN;
        let mut node_valid = vec![0; EXPAND as usize];
        node_valid[0] = 1;
        let width = WIDTH as usize;
        Self {
            node_metadata: vec![0; MetadataIdx::COUNT * EXPAND as usize],
            node_valid,
            node_token_ids,
            node_ancestor_indices: vec![0; (EXPAND * STRIDE) as usize],
            node_candidate_ids: vec![0; (EXPAND * candidates) as usize],
            node_candidate_logits: vec![0.0; (EXPAND * candidates) as usize],
            frontier: vec![0; FrontierIdx::COUNT * CAPACITY as usize],
            packed_tree,
            slot_ancestors: vec![0; (SLOTS * STRIDE) as usize],
            scores: vec![0.0; (SLOTS * 2 * candidates) as usize],
            nodes: vec![bf16::ZERO; SLOTS as usize * width],
            node_inputs: vec![bf16::ZERO; SLOTS as usize * width],
            slot_rows: vec![NONE; SLOTS as usize],
            row_slots: vec![NONE; 1 + CAPACITY as usize],
            child_numbers: vec![0.0; (CAPACITY * SLOT_NUMBERS) as usize],
            child_pools: vec![0; CAPACITY as usize],
            child_inputs: vec![bf16::ZERO; CAPACITY as usize * (width + SLOT_NUMBERS as usize)],
            arrivals: vec![0; 4],
        }
    }

    fn integer_fields(&self) -> Vec<(&'static str, Vec<u32>)> {
        let mut frontier = self.frontier.clone();
        let mut packed_tree = self.packed_tree.clone();
        let capacity = CAPACITY as usize;
        let slots = SLOTS as usize;
        // log-probability fields are compared as floats
        for field in [FrontierIdx::PathLogprobBits, FrontierIdx::EdgeLogprobBits, FrontierIdx::PathScoreKey] {
            frontier[field as usize * capacity..][..capacity].fill(0);
        }
        for field in [TreeIdx::PathLogprobBits, TreeIdx::EdgeLogprobBits] {
            packed_tree[field as usize * slots..][..slots].fill(0);
        }
        vec![
            ("node_metadata", self.node_metadata.clone()),
            ("node_valid", self.node_valid.clone()),
            ("node_token_ids", self.node_token_ids.clone()),
            ("node_ancestor_indices", self.node_ancestor_indices.clone()),
            ("node_candidate_ids", self.node_candidate_ids.clone()),
            ("frontier", frontier),
            ("packed_tree", packed_tree),
            ("slot_ancestors", self.slot_ancestors.clone()),
            ("slot_rows", self.slot_rows.clone()),
            ("row_slots", self.row_slots.clone()),
            ("child_pools", self.child_pools.clone()),
            ("arrivals", self.arrivals.clone()),
        ]
    }

    /// Float outputs with the tolerance of their own rounding relative to the CPU reference: f32 values that went
    /// through a few hundred float operations (log-sum-exp over 512 candidates, layer norms over 196 inputs) carry a
    /// few hundred ulps of 2^-23 at most, so 1e-4 relative; bf16 values one step of 2^-8 relative after their last
    /// rounding, so 2e-2 to allow a neighbouring step after a different summation order; edge log-probabilities go
    /// through three bf16 dense layers whose outputs stay in f32, so 1e-3.
    /// (node_candidate_logits is left out: a round with a head reads a node's candidate logits from the pool at its
    /// depth, which is what the frontier pass copies there, and no longer writes the copy.)
    fn float_fields(&self) -> Vec<(&'static str, Vec<f32>, f32)> {
        let floats = |values: &[bf16]| values.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
        let capacity = CAPACITY as usize;
        let slots = SLOTS as usize;
        let field = |values: &[u32], index: usize, count: usize| {
            values[index * count..][..count].iter().map(|bits| f32::from_bits(*bits)).collect::<Vec<_>>()
        };
        vec![
            ("scores", self.scores.clone(), 1e-4),
            ("nodes", floats(&self.nodes), 2e-2),
            ("node_inputs", floats(&self.node_inputs), 2e-2),
            ("child_numbers", self.child_numbers.clone(), 1e-4),
            ("child_inputs", floats(&self.child_inputs), 2e-2),
            ("frontier path", field(&self.frontier, FrontierIdx::PathLogprobBits as usize, capacity), 1e-3),
            ("frontier edges", field(&self.frontier, FrontierIdx::EdgeLogprobBits as usize, capacity), 1e-3),
            ("tree path", field(&self.packed_tree, TreeIdx::PathLogprobBits as usize, slots), 1e-3),
            ("tree edges", field(&self.packed_tree, TreeIdx::EdgeLogprobBits as usize, slots), 1e-3),
        ]
    }

    fn assert_bitwise_equal(
        &self,
        other: &Self,
        name: &str,
    ) {
        for ((field, actual), (_, expected)) in self.integer_fields().into_iter().zip(other.integer_fields()) {
            assert_eq!(actual, expected, "{name}: {field}");
        }
        for ((field, actual, _), (_, expected, _)) in self.float_fields().into_iter().zip(other.float_fields()) {
            let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&actual), bits(&expected), "{name}: {field}");
        }
        assert_eq!(self.frontier, other.frontier, "{name}: frontier");
        assert_eq!(self.packed_tree, other.packed_tree, "{name}: packed tree");
    }

    fn assert_close(
        &self,
        expected: &Self,
        name: &str,
    ) {
        for ((field, actual), (_, expected)) in self.integer_fields().into_iter().zip(expected.integer_fields()) {
            assert_eq!(actual, expected, "{name}: {field}");
        }
        for ((field, actual, tolerance), (_, expected, _)) in self.float_fields().into_iter().zip(expected.float_fields())
        {
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
                    "{name}: {field}[{index}]: {actual} != {expected}"
                );
            }
        }
    }
}

struct Buffers<B: Backend> {
    node_metadata: B::GlobalGpuBuffer,
    node_valid: B::GlobalGpuBuffer,
    node_token_ids: B::GlobalGpuBuffer,
    node_ancestor_indices: B::GlobalGpuBuffer,
    node_candidate_ids: B::GlobalGpuBuffer,
    node_candidate_logits: B::GlobalGpuBuffer,
    frontier: B::GlobalGpuBuffer,
    packed_tree: B::GlobalGpuBuffer,
    slot_ancestors: B::GlobalGpuBuffer,
    scores: B::GlobalGpuBuffer,
    nodes: B::GlobalGpuBuffer,
    node_inputs: B::GlobalGpuBuffer,
    slot_rows: B::GlobalGpuBuffer,
    row_slots: B::GlobalGpuBuffer,
    child_numbers: B::GlobalGpuBuffer,
    child_pools: B::GlobalGpuBuffer,
    child_inputs: B::GlobalGpuBuffer,
    arrivals: B::GlobalGpuBuffer,
}

impl<B: Backend> Buffers<B> {
    fn new(
        context: &B::Context,
        state: &State,
    ) -> Self {
        Self {
            node_metadata: create_buffer_with_data::<B, u32>(context, &state.node_metadata),
            node_valid: create_buffer_with_data::<B, u32>(context, &state.node_valid),
            node_token_ids: create_buffer_with_data::<B, u32>(context, &state.node_token_ids),
            node_ancestor_indices: create_buffer_with_data::<B, u32>(context, &state.node_ancestor_indices),
            node_candidate_ids: create_buffer_with_data::<B, u32>(context, &state.node_candidate_ids),
            node_candidate_logits: create_buffer_with_data::<B, f32>(context, &state.node_candidate_logits),
            frontier: create_buffer_with_data::<B, u32>(context, &state.frontier),
            packed_tree: create_buffer_with_data::<B, u32>(context, &state.packed_tree),
            slot_ancestors: create_buffer_with_data::<B, u32>(context, &state.slot_ancestors),
            scores: create_buffer_with_data::<B, f32>(context, &state.scores),
            nodes: create_buffer_with_data::<B, bf16>(context, &state.nodes),
            node_inputs: create_buffer_with_data::<B, bf16>(context, &state.node_inputs),
            slot_rows: create_buffer_with_data::<B, u32>(context, &state.slot_rows),
            row_slots: create_buffer_with_data::<B, u32>(context, &state.row_slots),
            child_numbers: create_buffer_with_data::<B, f32>(context, &state.child_numbers),
            child_pools: create_buffer_with_data::<B, u32>(context, &state.child_pools),
            child_inputs: create_buffer_with_data::<B, bf16>(context, &state.child_inputs),
            arrivals: create_buffer_with_data::<B, u32>(context, &state.arrivals),
        }
    }

    /// Copies every buffer of `source` into this one (to repeat a round from the same state).
    fn reset(
        &mut self,
        source: &Self,
        command_buffer: &mut <B::CommandBuffer as crate::backends::common::CommandBuffer>::Encoding,
    ) {
        command_buffer.encode_copy(&source.node_metadata, &mut self.node_metadata);
        command_buffer.encode_copy(&source.node_valid, &mut self.node_valid);
        command_buffer.encode_copy(&source.node_token_ids, &mut self.node_token_ids);
        command_buffer.encode_copy(&source.node_ancestor_indices, &mut self.node_ancestor_indices);
        command_buffer.encode_copy(&source.node_candidate_ids, &mut self.node_candidate_ids);
        command_buffer.encode_copy(&source.node_candidate_logits, &mut self.node_candidate_logits);
        command_buffer.encode_copy(&source.frontier, &mut self.frontier);
        command_buffer.encode_copy(&source.packed_tree, &mut self.packed_tree);
        command_buffer.encode_copy(&source.slot_ancestors, &mut self.slot_ancestors);
        command_buffer.encode_copy(&source.slot_rows, &mut self.slot_rows);
        command_buffer.encode_copy(&source.row_slots, &mut self.row_slots);
        command_buffer.encode_copy(&source.arrivals, &mut self.arrivals);
    }

    fn state(
        &self,
        context: &B::Context,
    ) -> State {
        State {
            node_metadata: buffer_to_vec::<B, u32>(context, &self.node_metadata),
            node_valid: buffer_to_vec::<B, u32>(context, &self.node_valid),
            node_token_ids: buffer_to_vec::<B, u32>(context, &self.node_token_ids),
            node_ancestor_indices: buffer_to_vec::<B, u32>(context, &self.node_ancestor_indices),
            node_candidate_ids: buffer_to_vec::<B, u32>(context, &self.node_candidate_ids),
            node_candidate_logits: buffer_to_vec::<B, f32>(context, &self.node_candidate_logits),
            frontier: buffer_to_vec::<B, u32>(context, &self.frontier),
            packed_tree: buffer_to_vec::<B, u32>(context, &self.packed_tree),
            slot_ancestors: buffer_to_vec::<B, u32>(context, &self.slot_ancestors),
            scores: buffer_to_vec::<B, f32>(context, &self.scores),
            nodes: buffer_to_vec::<B, bf16>(context, &self.nodes),
            node_inputs: buffer_to_vec::<B, bf16>(context, &self.node_inputs),
            slot_rows: buffer_to_vec::<B, u32>(context, &self.slot_rows),
            row_slots: buffer_to_vec::<B, u32>(context, &self.row_slots),
            child_numbers: buffer_to_vec::<B, f32>(context, &self.child_numbers),
            child_pools: buffer_to_vec::<B, u32>(context, &self.child_pools),
            child_inputs: buffer_to_vec::<B, bf16>(context, &self.child_inputs),
            arrivals: buffer_to_vec::<B, u32>(context, &self.arrivals),
        }
    }
}

/// The round as the weaver encoded it before the fused dispatch: the WeaverSelect children pass, ConfidenceHeadNodes,
/// ConfidenceHeadEdges and the WeaverSelect frontier pass for the next round.
fn run_unfused<B: Backend>(
    inputs: &Inputs,
    state: &State,
    round: u32,
    prune_noise_scale: Option<f32>,
) -> State {
    run_unfused_with::<B>(inputs, state, round, prune_noise_scale, 1, 1, false).0
}

/// `iterations` copies of the round in one command buffer, each after a 64 MB copy when `thrash` (to evict the
/// caches as the drafter's layers do between rounds), with the GPU time of every kernel.
fn run_unfused_with<B: Backend>(
    inputs: &Inputs,
    state: &State,
    round: u32,
    prune_noise_scale: Option<f32>,
    iterations: usize,
    repeat: usize,
    thrash: bool,
) -> (State, Vec<TimestampSpan>) {
    let context = create_context::<B>();
    let (rows, start, next_rows, next_start) = round_shape(round);
    let candidates = inputs.candidates;
    let mut b = Buffers::<B>::new(&context, state);
    let pristine = Buffers::<B>::new(&context, state);
    let residual_logits = create_buffer_with_data::<B, bf16>(&context, &inputs.residuals[round as usize]);
    let candidate_logits = create_buffer_with_data::<B, f32>(&context, &inputs.candidate_logits);
    let candidate_ids = create_buffer_with_data::<B, u32>(&context, &inputs.candidate_ids);
    let depth_seeds = create_buffer_with_data::<B, u64>(&context, &inputs.depth_seeds);
    let pool_features = create_buffer_with_data::<B, f32>(&context, &inputs.pool_features);
    let draft = create_buffer_with_data::<B, bf16>(&context, &inputs.draft);
    let token_features = create_buffer_with_data::<B, bf16>(&context, &inputs.token_features);
    let w = inputs.segments.iter().map(|segment| create_buffer_with_data::<B, bf16>(&context, segment)).collect::<Vec<_>>();
    let children = <B::Kernels as Kernels>::WeaverSelectKernel::new(
        &context,
        256,
        WeaverSelectionMode::Children,
        prune_noise_scale.is_some(),
    )
    .unwrap();
    let frontier_select =
        <B::Kernels as Kernels>::WeaverSelectKernel::new(&context, 256, WeaverSelectionMode::Frontier, false).unwrap();
    let nodes = <B::Kernels as Kernels>::ConfidenceHeadNodesKernel::new(&context, WIDTH, POOL).unwrap();
    let edges = <B::Kernels as Kernels>::ConfidenceHeadEdgesKernel::new(&context, WIDTH, HIDDEN, false).unwrap();
    let thrash_source = create_buffer::<B, u8>(&context, THRASH_BYTES);
    let mut thrash_target = create_buffer::<B, u8>(&context, THRASH_BYTES);
    let command_buffer = context.create_command_buffer(None, None).unwrap();
    let mut command_buffer = if iterations > 1 {
        command_buffer.with_timestamps()
    } else {
        command_buffer
    };
    for iteration in 0..iterations * repeat {
    if iteration % repeat == 0 {
        b.reset(&pristine, &mut command_buffer);
        if thrash {
            command_buffer.encode_copy(&thrash_source, &mut thrash_target);
        }
    }
    children.encode(
        Some(&residual_logits),
        Some(&depth_seeds),
        &mut b.frontier,
        &mut b.packed_tree,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        &mut b.node_metadata,
        None::<&mut B::GlobalGpuBuffer>,
        &mut b.node_valid,
        &candidate_ids,
        &candidate_logits,
        &mut b.node_candidate_ids,
        &mut b.node_candidate_logits,
        rows,
        u32::from(start == 0),
        candidates,
        CHILDREN,
        VOCAB,
        CAPACITY,
        SLOTS,
        0,
        next_start,
        STRIDE,
        inputs.lookahead,
        DEPTHS,
        NOISE_SCALE,
        prune_noise_scale,
        &mut command_buffer,
    );
    nodes.encode(
        &residual_logits,
        &candidate_logits,
        &pool_features,
        &b.node_metadata,
        &b.node_valid,
        &draft,
        &w[0],
        &w[1],
        &w[2],
        &w[3],
        &w[4],
        &w[5],
        &mut b.scores,
        &mut b.nodes,
        &mut b.node_inputs,
        head_params(candidates),
        rows,
        &mut command_buffer,
    );
    edges.encode(
        Some(&b.node_metadata),
        Some(&b.node_valid),
        Some(&candidate_ids),
        Some(&pool_features),
        Some(&w[6]),
        &mut b.slot_rows,
        Some(&mut b.row_slots),
        &b.nodes,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        &token_features,
        &mut b.child_numbers,
        &mut b.child_pools,
        &b.scores,
        &mut b.frontier,
        &mut b.packed_tree,
        Some(&mut b.child_inputs),
        &w[7],
        &w[8],
        &w[9],
        &w[10],
        &w[11],
        &w[12],
        &w[13],
        &w[14],
        &w[15],
        &w[16],
        &w[17],
        head_params(candidates),
        rows,
        &mut command_buffer,
    );
    if next_rows != 0 {
        frontier_select.encode(
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            &mut b.frontier,
            &mut b.packed_tree,
            Some(&mut b.slot_ancestors),
            Some(&mut b.node_token_ids),
            &mut b.node_metadata,
            Some(&mut b.node_ancestor_indices),
            &mut b.node_valid,
            &candidate_ids,
            &candidate_logits,
            &mut b.node_candidate_ids,
            &mut b.node_candidate_logits,
            0,
            0,
            candidates,
            CHILDREN,
            VOCAB,
            CAPACITY,
            SLOTS,
            next_rows,
            next_start,
            STRIDE,
            inputs.lookahead,
            DEPTHS,
            NOISE_SCALE,
            None,
            &mut command_buffer,
        );
    }
    }
    let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let spans = if iterations > 1 {
        completed.timestamps().to_vec()
    } else {
        Vec::new()
    };
    (b.state(&context), spans)
}

fn run_round<B: Backend>(
    inputs: &Inputs,
    state: &State,
    round: u32,
) -> State {
    run_round_with::<B>(inputs, state, round, 1, 1, false).0
}

fn run_round_with<B: Backend>(
    inputs: &Inputs,
    state: &State,
    round: u32,
    iterations: usize,
    repeat: usize,
    thrash: bool,
) -> (State, Vec<TimestampSpan>) {
    run_round_warm::<B>(inputs, state, round, iterations, repeat, thrash, false)
}

fn run_round_warm<B: Backend>(
    inputs: &Inputs,
    state: &State,
    round: u32,
    iterations: usize,
    repeat: usize,
    thrash: bool,
    warm_data: bool,
) -> (State, Vec<TimestampSpan>) {
    let context = create_context::<B>();
    let (rows, start, next_rows, next_start) = round_shape(round);
    let candidates = inputs.candidates;
    let mut b = Buffers::<B>::new(&context, state);
    let pristine = Buffers::<B>::new(&context, state);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadRoundKernel::new(&context, WIDTH, POOL, HIDDEN).unwrap();
    let params = ConfidenceHeadRoundParams {
        candidates,
        children: CHILDREN,
        tree_slot_count: SLOTS,
        vocab_size: VOCAB,
        logit_cap: 50.0,
        epsilon: 1e-5,
        noise_scale: NOISE_SCALE,
        children_from_pool: u32::from(start == 0),
        next_rows,
        next_start_slot: next_start,
        ancestor_stride: STRIDE,
        lookahead_count: inputs.lookahead,
        candidate_depth_count: DEPTHS,
        probe: std::env::var("ROUND_PROBE").ok().and_then(|value| value.parse().ok()).unwrap_or(0),
    };
    // inputs stay alive until the command buffer completes
    let residual_logits = create_buffer_with_data::<B, bf16>(&context, &inputs.residuals[round as usize]);
    let candidate_logits = create_buffer_with_data::<B, f32>(&context, &inputs.candidate_logits);
    let candidate_ids = create_buffer_with_data::<B, u32>(&context, &inputs.candidate_ids);
    let depth_seeds = create_buffer_with_data::<B, u64>(&context, &inputs.depth_seeds);
    let pool_features = create_buffer_with_data::<B, f32>(&context, &inputs.pool_features);
    let draft = create_buffer_with_data::<B, bf16>(&context, &inputs.draft);
    let token_features = create_buffer_with_data::<B, bf16>(&context, &inputs.token_features);
    let weights = create_buffer_with_data::<B, bf16>(&context, &inputs.packed_weights());
    let thrash_source = create_buffer::<B, u8>(&context, THRASH_BYTES);
    let mut thrash_target = create_buffer::<B, u8>(&context, THRASH_BYTES);
    let command_buffer = context.create_command_buffer(None, None).unwrap();
    let mut command_buffer = if iterations > 1 {
        command_buffer.with_timestamps()
    } else {
        command_buffer
    };
    for iteration in 0..iterations * repeat {
    if iteration % repeat == 0 {
        b.reset(&pristine, &mut command_buffer);
        if thrash {
            command_buffer.encode_copy(&thrash_source, &mut thrash_target);
        }
        if warm_data {
            // read every input the round reads back into the cache (copies into a scratch buffer), not its code
            for source in [&residual_logits, &candidate_logits, &candidate_ids, &pool_features, &draft, &weights] {
                let mut copy = command_buffer.allocate_scratch(source.size()).unwrap();
                command_buffer.encode_copy(source, &mut copy);
            }
            let mut copy = command_buffer.allocate_scratch((&b.frontier).size()).unwrap();
            command_buffer.encode_copy(&b.frontier, &mut copy);
            let mut copy = command_buffer.allocate_scratch((&b.packed_tree).size()).unwrap();
            command_buffer.encode_copy(&b.packed_tree, &mut copy);
        }
    }
    kernel.encode(
        &residual_logits,
        &candidate_logits,
        &candidate_ids,
        &depth_seeds,
        &pool_features,
        &draft,
        &token_features,
        &weights,
        &mut b.node_metadata,
        &mut b.node_valid,
        &mut b.node_token_ids,
        &mut b.node_ancestor_indices,
        &mut b.node_candidate_ids,
        &mut b.frontier,
        &mut b.packed_tree,
        &mut b.slot_ancestors,
        &mut b.scores,
        &mut b.nodes,
        &mut b.node_inputs,
        &mut b.slot_rows,
        &mut b.row_slots,
        &mut b.child_numbers,
        &mut b.child_pools,
        &mut b.child_inputs,
        &mut b.arrivals,
        params,
        rows,
        &mut command_buffer,
    );
    }
    let completed = block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let spans = if iterations > 1 {
        completed.timestamps().to_vec()
    } else {
        Vec::new()
    };
    (b.state(&context), spans)
}

/// The states before every round of a tree built by the unfused kernels on backend B.
fn round_states<B: Backend>(
    inputs: &Inputs,
    prune_noise_scale: Option<f32>,
) -> Vec<State> {
    let mut states = vec![State::initial(inputs.candidates)];
    for round in 0..ROUNDS {
        let next = run_unfused::<B>(inputs, states.last().unwrap(), round, prune_noise_scale);
        states.push(next);
    }
    states
}

#[uzu_test]
fn round_cpu_matches_the_unfused_cpu_kernels() {
    // Spec: the CPU twin is the four unfused CPU kernels in sequence; this pins the packed weight layout and the
    // round's scheduling (rows, next rows, first slots) on the CPU, bit for bit.
    // a lookahead of 2 leaves the later rounds with rows that are not expanded (their threadgroups only arrive)
    for (candidates, lookahead) in [(512, 7), (300, 2)] {
        let inputs = Inputs::new(candidates, lookahead);
        let states = round_states::<Cpu>(&inputs, None);
        assert!(states[ROUNDS as usize].packed_tree[TreeIdx::Valid as usize * SLOTS as usize..][..SLOTS as usize]
            .iter()
            .all(|valid| *valid == 1));
        for round in 0..ROUNDS {
            let fused = run_round::<Cpu>(&inputs, &states[round as usize], round);
            fused.assert_bitwise_equal(&states[round as usize + 1], &format!("candidates {candidates} lookahead {lookahead} round {round}"));
        }
    }
}

#[uzu_test]
fn round_matches_the_unfused_kernels_bit_for_bit() {
    // Differential, same backend: the fused round performs the same arithmetic as the four kernels it replaces, so
    // every output bit agrees. The children pass of the head arm adds prune noise to the log-probabilities it writes;
    // those are overwritten by the edges stage, so the tree is the same with and without it.
    // a lookahead of 2 leaves the later rounds with rows that are not expanded (their threadgroups only arrive)
    for (candidates, lookahead) in [(512, 7), (300, 2)] {
        let inputs = Inputs::new(candidates, lookahead);
        for_each_non_cpu_backend!(|B| {
            for prune_noise_scale in [Some(1.0 / 1.5), None] {
                let states = round_states::<B>(&inputs, prune_noise_scale);
                for round in 0..ROUNDS {
                    let fused = run_round::<B>(&inputs, &states[round as usize], round);
                    fused.assert_bitwise_equal(
                        &states[round as usize + 1],
                        &format!("candidates {candidates} lookahead {lookahead} prune {prune_noise_scale:?} round {round}"),
                    );
                }
            }
        });
    }
}

#[uzu_test]
fn round_matches_cpu() {
    // Differential against the CPU twin: from the same state before each round, the GPU round selects the same
    // children and next nodes and its float outputs agree within their rounding (tolerances in State::float_fields).
    // a lookahead of 2 leaves the later rounds with rows that are not expanded (their threadgroups only arrive)
    for (candidates, lookahead) in [(512, 7), (300, 2)] {
        let inputs = Inputs::new(candidates, lookahead);
        let states = round_states::<Cpu>(&inputs, None);
        for round in 0..ROUNDS {
            let expected = run_round::<Cpu>(&inputs, &states[round as usize], round);
            for_each_non_cpu_backend!(|B| {
                let actual = run_round::<B>(&inputs, &states[round as usize], round);
                actual.assert_close(&expected, &format!("candidates {candidates} lookahead {lookahead} round {round}"));
            });
        }
    }
}

/// Median GPU time per kernel name of the `index`-th run of each repeat group of `repeat` runs.
fn median_by_kernel(
    spans: &[TimestampSpan],
    repeat: usize,
    index: usize,
) -> Vec<(String, f64, usize)> {
    let mut by_name = std::collections::BTreeMap::<String, Vec<f64>>::new();
    for span in spans {
        let name = span.name.rsplit('/').next().unwrap_or(&span.name).to_string();
        if name != "BlitCopy" {
            by_name.entry(name).or_default().push((span.end - span.start).as_secs_f64() * 1e6);
        }
    }
    by_name
        .into_iter()
        .map(|(name, times)| {
            let per_run = times.len() / (64 * repeat).max(1);
            let mut times = times
                .chunks(per_run.max(1))
                .enumerate()
                .filter(|(position, _)| position % repeat == index)
                .flat_map(|(_, chunk)| chunk.to_vec())
                .collect::<Vec<_>>();
            times.sort_by(f64::total_cmp);
            (name, times[times.len() / 2], times.len())
        })
        .collect()
}

#[uzu_test]
#[ignore]
fn round_timing() {
    // Not a correctness test: GPU time of the unfused kernels and of the fused round (run with --ignored). Each
    // repeat group starts from the same state after a 64 MB copy that evicts the caches (cold); the second run of a
    // group finds them warm.
    let inputs = Inputs::new(512, 7);
    for_each_non_cpu_backend!(|B| {
        let states = round_states::<B>(&inputs, Some(1.0 / 1.5));
        for (round, repeat) in [(1u32, 1usize), (3, 2)] {
            let state = &states[round as usize];
            let (_, unfused) = run_unfused_with::<B>(&inputs, state, round, Some(1.0 / 1.5), 64, repeat, true);
            let (_, fused) = run_round_with::<B>(&inputs, state, round, 64, repeat, true);
            let (_, warmed) = run_round_warm::<B>(&inputs, state, round, 64, 1, true, true);
            for (name, time, count) in median_by_kernel(&warmed, 1, 0) {
                println!("round {round}, data read back into the cache after the copy: {name:<20} {time:7.2} us over {count}");
            }
            for index in 0..repeat {
                println!("round {round} run {index} of {repeat} after the copy");
                for (name, time, count) in
                    median_by_kernel(&unfused, repeat, index).into_iter().chain(median_by_kernel(&fused, repeat, index))
                {
                    println!("  {name:<28} median {time:7.2} us over {count}");
                }
            }
        }
    });
}
