use uzu_engine_macros::uzu_config;

use crate::backends::common::kernel::matmul::tail_biting_trellis::{OUTPUT_BLOCK, TailBitingTrellisCode, input_block};

#[uzu_config(super::WeightMatrixSpec)]
pub struct TailBitingTrellisSpec {
    pub input_hadamard_block: u32,
    pub output_hadamard_block: u32,
    pub bits_per_weight: Box<[TailBitingTrellisCode]>,
    pub code_scales: Box<[f32]>,
}

impl TailBitingTrellisSpec {
    pub fn validate(
        &self,
        matrices: usize,
        rows: u32,
        columns: u32,
    ) -> Result<(), String> {
        if self.bits_per_weight.len() != matrices || self.code_scales.len() != matrices {
            return Err(format!("expected {matrices} entries in {self:?}"));
        }
        if !self.code_scales.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(format!("non-positive or non-finite code_scales in {self:?}"));
        }
        if rows == 0 || columns == 0 || !rows.is_multiple_of(128) || !columns.is_multiple_of(128) {
            return Err(format!("tail-biting trellis shape {rows}x{columns} must be positive multiples of 128"));
        }
        if self.input_hadamard_block != input_block(columns) || self.output_hadamard_block != OUTPUT_BLOCK {
            return Err(format!("unexpected Hadamard blocks in {self:?} for {rows}x{columns}"));
        }
        Ok(())
    }
}
