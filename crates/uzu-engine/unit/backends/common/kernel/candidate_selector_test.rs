use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::weaver::TreeIdx, kernel::SelectCandidateTreeKernel,
    },
    encodable_block::sampling::{PRng, gumbel_float, revidx},
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend},
};

const VOCAB_SIZE: usize = 5000;
const DEPTH_COUNT: usize = 7;
const TREE_SLOTS: usize = 24;
const ROOT_TOKEN: u32 = 17;

#[derive(Clone, Copy, Debug)]
struct Node {
    token: u32,
    parent: u32,
    depth: u32,
    path: f32,
}

struct Input {
    rank: usize,
    candidates: usize,
    noise_scale: f32,
    hidden: Vec<bf16>,
    predecessors: Vec<bf16>,
    successors: Vec<bf16>,
    ids: Vec<u32>,
    logits: Vec<f32>,
    seeds: Vec<u64>,
}

impl Input {
    fn new(
        rank: usize,
        candidates: usize,
        noise_scale: f32,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(7);
        let mut weights =
            |count: usize| (0..count).map(|_| bf16::from_f32(rng.random_range(-1.0f32..1.0))).collect::<Vec<_>>();
        let (hidden, predecessors, successors) =
            (weights(DEPTH_COUNT * rank), weights(VOCAB_SIZE * rank), weights(VOCAB_SIZE * rank));
        let rows = DEPTH_COUNT * candidates;
        Self {
            rank,
            candidates,
            noise_scale,
            hidden,
            predecessors,
            successors,
            ids: (0..rows).map(|index| ((index * 641 + 3) % VOCAB_SIZE) as u32).collect(),
            logits: (0..rows).map(|_| rng.random_range(-2.0f32..2.0)).collect(),
            seeds: (0..DEPTH_COUNT as u64).map(|depth| PRng::new(42).derive(depth)).collect(),
        }
    }

    fn expected(&self) -> Vec<Node> {
        let mut nodes = vec![Node {
            token: ROOT_TOKEN,
            parent: u32::MAX,
            depth: 0,
            path: 0.0,
        }];
        let mut frontier = Vec::new();
        while nodes.len() < TREE_SLOTS {
            let slot = nodes.len() - 1;
            let node = nodes[slot];
            if (node.depth as usize) < DEPTH_COUNT {
                let depth = node.depth as usize;
                let scores = (depth * self.candidates..(depth + 1) * self.candidates).map(|index| {
                    let token = self.ids[index];
                    let correction = (0..self.rank)
                        .map(|component| {
                            self.predecessors[node.token as usize * self.rank + component].to_f32()
                                * self.hidden[depth * self.rank + component].to_f32()
                                * self.successors[token as usize * self.rank + component].to_f32()
                        })
                        .sum::<f32>();
                    let noise = gumbel_float(self.seeds[depth], revidx(token, VOCAB_SIZE as u32));
                    (token, (self.logits[index] + correction + self.noise_scale * noise).exp())
                });
                let scores = scores.collect::<Vec<_>>();
                let total = scores.iter().map(|(_, score)| score).sum::<f32>();
                frontier.extend(scores.into_iter().map(|(token, score)| Node {
                    token,
                    parent: slot as u32,
                    depth: node.depth + 1,
                    path: node.path + (score / total).ln(),
                }));
            }
            let Some(best) = (0..frontier.len()).max_by(|&a, &b| frontier[a].path.total_cmp(&frontier[b].path)) else {
                break;
            };
            nodes.push(frontier.remove(best));
        }
        nodes
    }

    fn select<B: Backend>(&self) -> Vec<Node> {
        let context = block_on(B::Context::new()).unwrap();
        let kernel = <B::Kernels as Kernels<B>>::SelectCandidateTreeKernel::new(&context).unwrap();
        let hidden = create_buffer_with_data::<B, _>(&context, &self.hidden);
        let predecessors = create_buffer_with_data::<B, _>(&context, &self.predecessors);
        let successors = create_buffer_with_data::<B, _>(&context, &self.successors);
        let ids = create_buffer_with_data::<B, _>(&context, &self.ids);
        let logits = create_buffer_with_data::<B, _>(&context, &self.logits);
        let root_token = create_buffer_with_data::<B, _>(&context, &[ROOT_TOKEN]);
        let seeds = create_buffer_with_data::<B, _>(&context, &self.seeds);
        let mut packed_tree = create_buffer::<B, u32>(&context, TreeIdx::COUNT * TREE_SLOTS);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        kernel.encode(
            &hidden,
            &predecessors,
            &successors,
            &ids,
            &logits,
            &root_token,
            &seeds,
            &mut packed_tree,
            TREE_SLOTS as u32,
            DEPTH_COUNT as u32,
            self.candidates as u32,
            self.rank as u32,
            VOCAB_SIZE as u32,
            self.noise_scale,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        let packed_tree = buffer_to_vec::<B, u32>(&context, &packed_tree);
        let field = |field: TreeIdx, slot: usize| packed_tree[field as usize * TREE_SLOTS + slot];
        (0..TREE_SLOTS)
            .take_while(|&slot| field(TreeIdx::Valid, slot) != 0)
            .map(|slot| Node {
                token: field(TreeIdx::TokenId, slot),
                parent: field(TreeIdx::ParentSlot, slot),
                depth: field(TreeIdx::Depth, slot),
                path: f32::from_bits(field(TreeIdx::PathLogprobBits, slot)),
            })
            .collect()
    }
}

#[uzu_test]
fn select_candidate_tree_matches_reference() {
    for (rank, candidates) in [(256, 16), (40, 50), (8, 1)] {
        for noise_scale in [0.0, 0.7] {
            let input = Input::new(rank, candidates, noise_scale);
            let expected = input.expected();
            for_each_backend!(|B| {
                let actual = input.select::<B>();
                let case =
                    format!("{} rank {rank} candidates {candidates} noise {noise_scale}", std::any::type_name::<B>());
                assert_eq!(expected.len(), actual.len(), "{case}");
                for (expected, actual) in expected.iter().zip(&actual) {
                    assert_eq!(
                        (expected.token, expected.parent, expected.depth),
                        (actual.token, actual.parent, actual.depth),
                        "{case}"
                    );
                    assert!((expected.path - actual.path).abs() < 1e-3, "{case}: {expected:?} vs {actual:?}");
                }
            });
        }
    }
}
