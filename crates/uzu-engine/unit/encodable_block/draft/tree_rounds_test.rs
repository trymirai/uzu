use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{TreeRounds, TreeRoundsError, TreeRoundsShape};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::weaver::{FRONTIER_NO_WINNER, FrontierIdx, TreeIdx},
        kernel::{CandidateSelectorResidualsKernel, radix_top_k_small::RadixTopKSmall},
    },
    data_type::DataType,
    encodable_block::{
        draft::candidates::DraftCandidates,
        sampling::{PRng, gumbel_float, revidx},
    },
    tests::helpers::{buffer_to_vec, create_buffer_with_data, for_each_backend},
};

const VOCAB_SIZE: usize = 900;
const DEPTHS: usize = 6;
const RANK: usize = 8;
const POOL: usize = 16;
const ROOT_TOKEN: u32 = 17;

#[derive(Clone, Copy, Debug)]
struct Entry {
    token: u32,
    parent: u32,
    depth: u32,
    path: f32,
    edge: f32,
}

struct Input {
    logits: Vec<bf16>,
    hidden: Vec<bf16>,
    predecessors: Vec<bf16>,
    successors: Vec<bf16>,
    seeds: Vec<u64>,
    shape: TreeRoundsShape,
}

fn shape(
    rounds: u32,
    expand_per_round: u32,
    expand_width: u32,
    max_depth: u32,
    prune_noise_scale: Option<f32>,
) -> TreeRoundsShape {
    TreeRoundsShape {
        tree_budget: 8,
        max_depth,
        dflash_depth: DEPTHS as u32 + 1,
        rounds,
        expand_per_round,
        expand_width,
        noise_scale: 0.7,
        prune_noise_scale,
        vocab_size: VOCAB_SIZE as u32,
    }
}

impl Input {
    fn new(shape: TreeRoundsShape) -> Self {
        let mut rng = SmallRng::seed_from_u64(5);
        let mut weights = |count: usize, bound: f32| {
            (0..count).map(|_| bf16::from_f32(rng.random_range(-bound..bound))).collect::<Vec<_>>()
        };
        Self {
            // Distinct within a depth, so that the pool has one order.
            logits: (0..DEPTHS * VOCAB_SIZE)
                .map(|index| {
                    let (depth, token) = (index / VOCAB_SIZE, index % VOCAB_SIZE);
                    let rank = (token * 641 + depth * 97) % VOCAB_SIZE;
                    bf16::from_f32(if rank < 200 {
                        4.0 - rank as f32 / 32.0
                    } else {
                        -8.0
                    })
                })
                .collect(),
            hidden: weights(DEPTHS * RANK, 1.0),
            predecessors: weights(VOCAB_SIZE * RANK, 1.5),
            successors: weights(VOCAB_SIZE * RANK, 1.5),
            seeds: (0..DEPTHS as u64).map(|depth| PRng::new(42).derive(depth)).collect(),
            shape,
        }
    }

    fn children(
        &self,
        node: Entry,
        slot: u32,
    ) -> Vec<Entry> {
        let depth = node.depth as usize;
        let row = &self.logits[depth * VOCAB_SIZE..(depth + 1) * VOCAB_SIZE];
        let mut pool = (0..VOCAB_SIZE).collect::<Vec<_>>();
        pool.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let scores = pool[..POOL]
            .iter()
            .map(|&token| {
                let residual = (0..RANK)
                    .map(|component| {
                        self.predecessors[node.token as usize * RANK + component].to_f32()
                            * self.hidden[depth * RANK + component].to_f32()
                            * self.successors[token * RANK + component].to_f32()
                    })
                    .sum::<f32>();
                let noise = gumbel_float(self.seeds[depth], revidx(token as u32, VOCAB_SIZE as u32));
                (token as u32, row[token].to_f32() + bf16::from_f32(residual).to_f32(), noise)
            })
            .collect::<Vec<_>>();
        let log_sum = |noise_scale: f32| {
            scores.iter().map(|&(_, logit, noise)| (logit + noise_scale * noise).exp()).sum::<f32>().ln()
        };
        let plain = log_sum(0.0);
        let prune = self.shape.prune_noise_scale.map(|scale| (scale, log_sum(scale)));
        let mut order = scores.clone();
        order.sort_by(|a, b| (b.1 + self.shape.noise_scale * b.2).total_cmp(&(a.1 + self.shape.noise_scale * a.2)));
        order[..self.shape.expand_width as usize]
            .iter()
            .map(|&(token, logit, noise)| Entry {
                token,
                parent: slot,
                depth: node.depth + 1,
                path: node.path + logit - plain,
                edge: prune.map_or(logit - plain, |(scale, total)| logit + scale * noise - total),
            })
            .collect()
    }

    // The definition: every round takes the best nodes of the frontier by their path's probability, nodes that still
    // have a draft row first, and adds the children of those that have one. A round that runs out leaves empty slots.
    fn expected(&self) -> (Vec<Option<Entry>>, Vec<Entry>) {
        let root = Entry {
            token: ROOT_TOKEN,
            parent: FRONTIER_NO_WINNER,
            depth: 0,
            path: 0.0,
            edge: 0.0,
        };
        let expandable = |entry: &Entry| entry.depth < self.shape.max_depth - 1;
        let mut nodes = vec![Some(root)];
        let mut frontier = self.children(root, 0);
        for _ in 1..self.shape.rounds {
            let first = nodes.len();
            for _ in 0..self.shape.expand_per_round {
                let best = (0..frontier.len()).max_by(|&a, &b| {
                    let key = |entry: &Entry| (expandable(entry), entry.path);
                    key(&frontier[a]).partial_cmp(&key(&frontier[b])).unwrap()
                });
                nodes.push(best.map(|index| frontier.remove(index)));
            }
            for slot in first..nodes.len() {
                if let Some(node) = nodes[slot].filter(expandable) {
                    frontier.extend(self.children(node, slot as u32));
                }
            }
        }
        (nodes, frontier)
    }

    fn encode<B: Backend>(&self) -> (Vec<Option<Entry>>, Vec<Entry>) {
        let context = block_on(B::Context::new()).unwrap();
        let top_k = <B::Kernels as Kernels<B>>::RadixTopKSmall::new(&context).unwrap();
        let residuals = <B::Kernels as Kernels<B>>::CandidateSelectorResidualsKernel::new(&context).unwrap();
        let rounds = TreeRounds::<B>::new(DEPTHS as u32, POOL as u32, &context).unwrap();
        let logits = create_buffer_with_data::<B, _>(&context, &self.logits);
        let hidden = create_buffer_with_data::<B, _>(&context, &self.hidden);
        let predecessors = create_buffer_with_data::<B, _>(&context, &self.predecessors);
        let successors = create_buffer_with_data::<B, _>(&context, &self.successors);
        let root_token = create_buffer_with_data::<B, _>(&context, &[ROOT_TOKEN]);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let candidates = DraftCandidates::<B>::encode(
            &top_k,
            &logits,
            DEPTHS as u32,
            VOCAB_SIZE as u32,
            POOL as u32,
            &mut command_buffer,
        )
        .unwrap();
        let tree = rounds
            .encode::<TreeRoundsError<B>>(
                &hidden,
                &candidates,
                &self.seeds,
                &root_token,
                &self.shape,
                None,
                |nodes, command_buffer| {
                    let mut output = command_buffer
                        .allocate_scratch_for_shape(&[nodes.count, POOL as u32], DataType::BF16)
                        .map_err(TreeRoundsError::Backend)?;
                    residuals.encode(
                        &hidden,
                        &predecessors,
                        &successors,
                        nodes.token_ids,
                        nodes.metadata,
                        nodes.candidate_ids,
                        &mut output,
                        nodes.count,
                        POOL as u32,
                        RANK as u32,
                        command_buffer,
                    );
                    Ok(output)
                },
                &mut command_buffer,
            )
            .unwrap();
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

        let slots = self.shape.slot_count() as usize;
        let packed_tree = buffer_to_vec::<B, u32>(&context, &tree.packed_tree);
        let nodes = (0..slots)
            .map(|slot| {
                let field = |field: TreeIdx| packed_tree[field as usize * slots + slot];
                (field(TreeIdx::Valid) != 0).then(|| Entry {
                    token: field(TreeIdx::TokenId),
                    parent: field(TreeIdx::ParentSlot),
                    depth: field(TreeIdx::Depth),
                    path: f32::from_bits(field(TreeIdx::PathLogprobBits)),
                    edge: f32::from_bits(field(TreeIdx::EdgeLogprobBits)),
                })
            })
            .collect();
        let capacity = slots * self.shape.expand_width as usize;
        let frontier = buffer_to_vec::<B, u32>(&context, &tree.frontier);
        let entries = (0..capacity)
            .filter(|slot| frontier[FrontierIdx::Active as usize * capacity + slot] != 0)
            .map(|slot| {
                let field = |field: FrontierIdx| frontier[field as usize * capacity + slot];
                Entry {
                    token: field(FrontierIdx::TokenId),
                    parent: field(FrontierIdx::ParentSlot),
                    depth: field(FrontierIdx::Depth),
                    path: f32::from_bits(field(FrontierIdx::PathLogprobBits)),
                    edge: f32::from_bits(field(FrontierIdx::EdgeLogprobBits)),
                }
            })
            .collect();
        (nodes, entries)
    }
}

fn assert_same(
    expected: &Entry,
    actual: &Entry,
    case: &str,
) {
    let place = |entry: &Entry| (entry.token, entry.parent, entry.depth);
    assert_eq!(place(expected), place(actual), "{case}");
    assert!((expected.path - actual.path).abs() < 1e-3, "{case}: {expected:?} vs {actual:?}");
    assert!((expected.edge - actual.edge).abs() < 1e-3, "{case}: {expected:?} vs {actual:?}");
}

#[uzu_test]
fn rounds_match_the_definition() {
    // Fused selection (up to 4 nodes a round), separate selection, the noise of the final pruning, a round that runs
    // out of nodes with a draft row, a greedy target that adds no noise.
    for (name, shape) in [
        ("fused", shape(8, 4, 4, DEPTHS as u32 + 1, None)),
        ("wide rounds", shape(5, 6, 3, DEPTHS as u32 + 1, None)),
        ("prune noise", shape(8, 4, 4, DEPTHS as u32 + 1, Some(0.7 / 1.5))),
        ("shallow", shape(6, 4, 2, 3, None)),
        ("runs out", shape(5, 4, 1, DEPTHS as u32 + 1, None)),
        ("root only", shape(1, 4, 4, DEPTHS as u32 + 1, None)),
        (
            "greedy",
            TreeRoundsShape {
                noise_scale: 0.0,
                ..shape(8, 4, 4, DEPTHS as u32 + 1, None)
            },
        ),
    ] {
        let input = Input::new(shape);
        let (nodes, mut frontier) = input.expected();
        frontier.sort_by_key(|entry| (entry.parent, entry.token));
        for_each_backend!(|B| {
            let (actual_nodes, mut actual_frontier) = input.encode::<B>();
            let case = format!("{} {name}", std::any::type_name::<B>());
            assert_eq!(nodes.len(), actual_nodes.len(), "{case}");
            for (slot, (expected, actual)) in nodes.iter().zip(&actual_nodes).enumerate() {
                assert_eq!(expected.is_some(), actual.is_some(), "{case} slot {slot}");
                if let (Some(expected), Some(actual)) = (expected, actual) {
                    assert_same(expected, actual, &format!("{case} slot {slot}"));
                }
            }
            actual_frontier.sort_by_key(|entry| (entry.parent, entry.token));
            assert_eq!(frontier.len(), actual_frontier.len(), "{case}");
            for (expected, actual) in frontier.iter().zip(&actual_frontier) {
                assert_same(expected, actual, &format!("{case} frontier"));
            }
        });
    }
}
