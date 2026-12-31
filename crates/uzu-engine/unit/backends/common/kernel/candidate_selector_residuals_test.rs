use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::weaver::MetadataIdx, kernel::CandidateSelectorResidualsKernel,
    },
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, for_each_backend},
};

const VOCAB_SIZE: usize = 700;
const DEPTH_COUNT: usize = 5;

struct Input {
    rank: usize,
    candidates: usize,
    hidden: Vec<bf16>,
    predecessors: Vec<bf16>,
    successors: Vec<bf16>,
    tokens: Vec<u32>,
    depths: Vec<u32>,
    candidate_ids: Vec<u32>,
}

impl Input {
    fn new(
        rank: usize,
        candidates: usize,
        depths: &[u32],
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(11);
        let mut weights =
            |count: usize| (0..count).map(|_| bf16::from_f32(rng.random_range(-1.0f32..1.0))).collect::<Vec<_>>();
        let (hidden, predecessors, successors) =
            (weights(DEPTH_COUNT * rank), weights(VOCAB_SIZE * rank), weights(VOCAB_SIZE * rank));
        let mut ids = |count: usize| (0..count).map(|_| rng.random_range(0..VOCAB_SIZE as u32)).collect::<Vec<_>>();
        Self {
            rank,
            candidates,
            hidden,
            predecessors,
            successors,
            tokens: ids(depths.len()),
            depths: depths.to_vec(),
            candidate_ids: ids(depths.len() * candidates),
        }
    }

    // The definition, in double precision: sum over the rank of A[token] * h[depth] * B[candidate].
    fn expected(&self) -> Vec<f64> {
        let value = |table: &[bf16], row: u32, component: usize| {
            table[row as usize * self.rank + component].to_f64()
        };
        self.candidate_ids
            .iter()
            .enumerate()
            .map(|(index, &candidate)| {
                let row = index / self.candidates;
                (0..self.rank)
                    .map(|component| {
                        value(&self.predecessors, self.tokens[row], component)
                            * value(&self.hidden, self.depths[row], component)
                            * value(&self.successors, candidate, component)
                    })
                    .sum()
            })
            .collect()
    }

    fn encode<B: Backend>(&self) -> Vec<bf16> {
        let context = block_on(B::Context::new()).unwrap();
        let kernel = <B::Kernels as Kernels<B>>::CandidateSelectorResidualsKernel::new(&context).unwrap();
        let rows = self.depths.len();
        let mut metadata = vec![u32::MAX; MetadataIdx::COUNT * rows];
        let depth_field = MetadataIdx::Depth as usize * rows;
        metadata[depth_field..depth_field + rows].copy_from_slice(&self.depths);
        let hidden = create_buffer_with_data::<B, _>(&context, &self.hidden);
        let predecessors = create_buffer_with_data::<B, _>(&context, &self.predecessors);
        let successors = create_buffer_with_data::<B, _>(&context, &self.successors);
        let tokens = create_buffer_with_data::<B, _>(&context, &self.tokens);
        let metadata = create_buffer_with_data::<B, _>(&context, &metadata);
        let candidate_ids = create_buffer_with_data::<B, _>(&context, &self.candidate_ids);
        let mut residuals = create_buffer::<B, bf16>(&context, rows * self.candidates);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        kernel.encode(
            &hidden,
            &predecessors,
            &successors,
            &tokens,
            &metadata,
            &candidate_ids,
            &mut residuals,
            rows as u32,
            self.candidates as u32,
            self.rank as u32,
            &mut command_buffer,
        );
        block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
        buffer_to_vec::<B, bf16>(&context, &residuals)
    }
}

// The root's round has one node; later rounds have several, of any depth, two of them of the same one.
#[uzu_test]
fn selector_residuals_match_the_definition() {
    for (rank, candidates) in [(256, 16), (40, 50), (8, 1), (32, 512)] {
        for depths in [&[0][..], &[3, 0, 3, 4], &[1, 2, 4, 3, 0, 1, 2]] {
            let input = Input::new(rank, candidates, depths);
            let expected = input.expected();
            for_each_backend!(|B| {
                let actual = input.encode::<B>();
                assert_eq!(expected.len(), actual.len());
                for (index, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
                    // Half a unit of bf16's 8 significant bits, and the f32 sum over the rank.
                    let tolerance = expected.abs() / 256.0 + 1e-5;
                    assert!(
                        (expected - actual.to_f64()).abs() <= tolerance,
                        "{} rank {rank} candidates {candidates} depths {depths:?} entry {index}: {expected} vs {actual}",
                        std::any::type_name::<B>()
                    );
                }
            });
        }
    }
}
