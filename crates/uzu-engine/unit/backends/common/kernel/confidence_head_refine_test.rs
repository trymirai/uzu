use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::{
                confidence_head::{ConfidenceHeadParams, ConfidenceHeadRoundWeight},
                weaver::{FrontierIdx, TreeIdx},
            },
            kernel::{ConfidenceHeadEdgesKernel, ConfidenceHeadRefineKernel},
        },
        cpu::Cpu,
    },
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

// The Qwen4 head's shapes on the five-slot tree of the ConfidenceHeadEdges test.
const NONE: u32 = u32::MAX;
const SLOTS: usize = 5;
const CHILDREN: usize = 4;
const CAPACITY: usize = SLOTS * CHILDREN;
const ROWS: usize = 1 + CAPACITY;
const CANDIDATES: u32 = 512;
const VOCAB: u32 = 65_536;
const WIDTH: u32 = 64;
const POOL: u32 = 16;
const HIDDEN: u32 = 128;
const SLOT_ENTRY: [u32; SLOTS] = [NONE, 1, 2, 5, 13];
const EXPANDED: [bool; SLOTS] = [true, true, false, true, true];
const CHILD_INDEX: [u32; CHILDREN] = [5, 290, 0, 17];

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

fn depth(slot: usize) -> usize {
    match SLOT_ENTRY[slot] {
        NONE => 0,
        entry => 1 + depth(entry as usize / CHILDREN),
    }
}

fn entry_token(entry: usize) -> u32 {
    let (slot, child) = (entry / CHILDREN, entry % CHILDREN);
    1000 + slot as u32 * 7919 + (CHILD_INDEX[child] + slot as u32) * 37
}

/// (frontier, packed tree, slot rows) of the tree
fn tree() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut frontier = vec![0; FrontierIdx::COUNT * CAPACITY];
    for entry in (0..CAPACITY).filter(|entry| EXPANDED[entry / CHILDREN]) {
        frontier[FrontierIdx::TokenId as usize * CAPACITY + entry] = entry_token(entry);
        frontier[FrontierIdx::ParentSlot as usize * CAPACITY + entry] = (entry / CHILDREN) as u32;
        frontier[FrontierIdx::Depth as usize * CAPACITY + entry] = depth(entry / CHILDREN) as u32 + 1;
    }
    let mut packed_tree = vec![0; TreeIdx::COUNT * SLOTS];
    let mut slot_rows = vec![NONE; SLOTS];
    for slot in 0..SLOTS {
        let entry = SLOT_ENTRY[slot];
        let field = |index: TreeIdx| index as usize * SLOTS + slot;
        packed_tree[field(TreeIdx::TokenId)] = if entry == NONE { 7 } else { entry_token(entry as usize) };
        packed_tree[field(TreeIdx::ParentSlot)] = if entry == NONE { NONE } else { entry / CHILDREN as u32 };
        packed_tree[field(TreeIdx::Depth)] = depth(slot) as u32;
        packed_tree[field(TreeIdx::Valid)] = 1;
        if EXPANDED[slot] {
            slot_rows[slot] = if entry == NONE { 0 } else { 1 + entry };
        }
    }
    (frontier, packed_tree, slot_rows)
}

fn params() -> ConfidenceHeadParams {
    ConfidenceHeadParams {
        candidates: CANDIDATES,
        children: CHILDREN as u32,
        tree_slot_count: SLOTS as u32,
        vocab_size: VOCAB,
        logit_cap: 50.0,
        epsilon: 1e-5,
    }
}

/// The edge parameters (segments SlotStats .. ReadoutBiases of the packed layout) and the packed buffer.
fn parameters() -> (Vec<Vec<bf16>>, Vec<bf16>) {
    let mut packed = vec![bf16::ZERO; ConfidenceHeadRoundWeight::total(WIDTH, POOL, HIDDEN) as usize];
    let mut segments = Vec::new();
    for (index, part) in ConfidenceHeadRoundWeight::ALL.iter().enumerate() {
        let size = part.size(WIDTH, POOL, HIDDEN) as usize;
        let segment = bf16s(&values(size, 3.3 + index as f32, 0.6));
        let offset = part.offset(WIDTH, POOL, HIDDEN) as usize;
        packed[offset..offset + size].copy_from_slice(&segment);
        if index >= ConfidenceHeadRoundWeight::SlotStats as usize {
            segments.push(segment);
        }
    }
    (segments, packed)
}

/// (frontier, packed tree) after the refining pass: the new kernel (`packed` true) or ConfidenceHeadEdges.
fn run<B: Backend>(packed: bool) -> (Vec<u32>, Vec<u32>) {
    let context = create_context::<B>();
    let (frontier, packed_tree, slot_rows) = tree();
    let (segments, weights) = parameters();
    let u32s = |data: &[u32]| create_buffer_with_data::<B, u32>(&context, data);
    let f32s = |data: &[f32]| create_buffer_with_data::<B, f32>(&context, data);
    let bf16_buffer = |data: &[f32]| create_buffer_with_data::<B, bf16>(&context, &bf16s(data));
    let width = WIDTH as usize;
    let mut slot_rows = u32s(&slot_rows);
    let nodes = bf16_buffer(&values(SLOTS * width, 1.1, 1.0));
    let node_shifts = bf16_buffer(&values(ROWS * width, 1.3, 0.5));
    let child_shifts = bf16_buffer(&values(ROWS * width, 1.9, 0.5));
    let token_features = bf16_buffer(&values(VOCAB as usize * width, 3.1, 1.0));
    let mut child_numbers = f32s(&values(CAPACITY * 4, 2.7, 1.0));
    let mut child_pools =
        u32s(&(0..CAPACITY).map(|entry| CHILD_INDEX[entry % CHILDREN] + (entry / CHILDREN) as u32).collect::<Vec<_>>());
    let scores = f32s(&values(SLOTS * 2 * CANDIDATES as usize, 0.5, 4.0));
    let mut frontier = u32s(&frontier);
    let mut packed_tree = u32s(&packed_tree);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let w = segments.iter().map(|segment| create_buffer_with_data::<B, bf16>(&context, segment)).collect::<Vec<_>>();
    let packed_weights = create_buffer_with_data::<B, bf16>(&context, &weights);
    if packed {
        let kernel = <B::Kernels as Kernels>::ConfidenceHeadRefineKernel::new(&context, WIDTH, POOL, HIDDEN).unwrap();
        kernel.encode(
            &slot_rows,
            &nodes,
            &node_shifts,
            &child_shifts,
            &token_features,
            &child_numbers,
            &child_pools,
            &scores,
            &mut frontier,
            &mut packed_tree,
            &packed_weights,
            params(),
            SLOTS as u32,
            &mut command_buffer,
        );
    } else {
        let kernel = <B::Kernels as Kernels>::ConfidenceHeadEdgesKernel::new(&context, WIDTH, HIDDEN, true).unwrap();
        kernel.encode(
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            &mut slot_rows,
            None::<&mut B::GlobalGpuBuffer>,
            &nodes,
            Some(&node_shifts),
            Some(&child_shifts),
            &token_features,
            &mut child_numbers,
            &mut child_pools,
            &scores,
            &mut frontier,
            &mut packed_tree,
            None::<&mut B::GlobalGpuBuffer>,
            &w[1],
            &w[2],
            &w[3],
            &w[4],
            &w[5],
            &w[6],
            &w[7],
            &w[8],
            &w[9],
            &w[10],
            &w[11],
            params(),
            SLOTS as u32,
            &mut command_buffer,
        );
    }
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (buffer_to_vec::<B, u32>(&context, &frontier), buffer_to_vec::<B, u32>(&context, &packed_tree))
}

fn edges(
    frontier: &[u32],
    packed_tree: &[u32],
) -> Vec<f32> {
    frontier[FrontierIdx::EdgeLogprobBits as usize * CAPACITY..][..CAPACITY]
        .iter()
        .chain(&packed_tree[TreeIdx::EdgeLogprobBits as usize * SLOTS..][..SLOTS])
        .map(|bits| f32::from_bits(*bits))
        .collect()
}

#[uzu_test]
fn refine_matches_edges_bit_for_bit() {
    // Differential, same backend: the refining pass of ConfidenceHeadEdges with the same arithmetic, so the frontier and
    // the tree agree to the bit (on the CPU the twin is that kernel's twin).
    let cpu = run::<Cpu>(true);
    assert_eq!(cpu, run::<Cpu>(false));
    assert!(edges(&cpu.0, &cpu.1)[..8].iter().all(|edge| *edge < 0.0));
    for_each_non_cpu_backend!(|B| assert_eq!(run::<B>(true), run::<B>(false)));
}

#[uzu_test]
fn refine_matches_cpu() {
    // Differential against the CPU twin, with the tolerance of the ConfidenceHeadEdges test for edge log-probabilities.
    let (frontier, packed_tree) = run::<Cpu>(true);
    let expected = edges(&frontier, &packed_tree);
    for_each_non_cpu_backend!(|B| {
        let (frontier, packed_tree) = run::<B>(true);
        for (index, (a, e)) in edges(&frontier, &packed_tree).iter().zip(&expected).enumerate() {
            assert!((a - e).abs() <= 1e-3 * (1.0 + e.abs()), "edge {index}: {a} != {e}");
        }
    });
}
