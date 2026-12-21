use uzu_engine_macros::uzu_config;

use crate::{backends::common::gpu_types::trellis_open::OpenTrellisCodebook, config::weight_matrix::Layout};

#[uzu_config(super::WeightMatrixSpec)]
pub struct QtipGaussianSpec {
    pub vector_width: u32,
    pub transition_bits: u32,
    pub restart_columns: u32,
    pub codebook: OpenTrellisCodebook,
    pub layout: Layout,
    pub tape: monostate::MustBe!(2u64),
}

/// The experts of one MoE projection, each a trellis matrix with its own transition width. `codes` holds each expert's
/// `[rows, row bytes]` codes concatenated back-to-back; `scales` is `[experts, rows]`.
#[uzu_config(super::WeightMatrixSpec)]
pub struct QtipGaussianExpertsSpec {
    pub vector_width: u32,
    pub transition_bits: Box<[u32]>,
    pub restart_columns: u32,
    pub codebook: OpenTrellisCodebook,
    pub layout: Layout,
    pub tape: monostate::MustBe!(2u64),
}
