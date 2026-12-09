use uzu_engine_macros::uzu_config;

use crate::backends::common::kernel::matmul::tail_biting_trellis::{OUTPUT_BLOCK, TailBitingTrellisCode, input_block};

/// Saved arrays of a tail-biting trellis matrix stack: `codes` (u32, each matrix's tiles back to back), `row_scales`
/// (f16 `[rows]`), `input_signs` (u32 `[columns / 32]`) and `output_signs` (u32 `[rows / 32]`). An expert stack's
/// row scales and signs gain a leading experts axis.
pub const CODES: &str = "codes";
pub const ROW_SCALES: &str = "row_scales";
pub const INPUT_SIGNS: &str = "input_signs";
pub const OUTPUT_SIGNS: &str = "output_signs";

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
