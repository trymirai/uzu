use uzu_engine_macros::uzu_config;

use crate::backends::common::kernel::matmul::tail_biting_trellis::{OUTPUT_BLOCK, TailBitingTrellisCode, input_block};

/// Each 16 x 16 tile is one tail-biting trellis path; a weight is a centered integer code times `code_scales[m]` times
/// its row scale, with sign flips and Hadamard rotations on both sides: `W x = s_out * H_out(W~ H_in(s_in * x))`.
/// One entry of `bits_per_weight` and `code_scales` per stacked matrix: one for a linear, one per expert.
#[uzu_config(super::WeightMatrixSpec)]
pub struct TailBitingTrellisSpec {
    pub input_hadamard_block: u32,
    pub output_hadamard_block: u32,
    pub bits_per_weight: Box<[TailBitingTrellisCode]>,
    pub code_scales: Box<[f32]>,
}

impl TailBitingTrellisSpec {
    /// The kernels hard-code the Hadamard blocks that lalamo derives from the shape.
    // Only the tests check shapes until the loaders land.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn assert_shape(
        &self,
        matrices: usize,
        rows: u32,
        columns: u32,
    ) {
        assert!(self.bits_per_weight.len() == matrices && self.code_scales.len() == matrices, "{self:?}");
        assert!(rows.is_multiple_of(128) && columns.is_multiple_of(128), "{rows} x {columns}");
        assert_eq!(self.input_hadamard_block, input_block(columns), "{columns} columns");
        assert_eq!(self.output_hadamard_block, OUTPUT_BLOCK, "{rows} rows");
    }
}
