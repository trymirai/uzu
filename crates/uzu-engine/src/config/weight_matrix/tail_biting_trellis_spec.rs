use uzu_engine_macros::uzu_config;

use crate::{
    backends::common::kernel::matmul::tail_biting_trellis::{HADAMARD_BLOCK, TailBitingTrellisCode},
    config::weight_matrix::{
        AnyWeightMatrixSpec,
        hybrid_spec::{AnyIncoherenceProcessorSpec, HybridSpec, IncoherenceProcessingMode, PackedHadamardSpec},
    },
};

#[uzu_config(super::WeightMatrixSpec)]
pub struct TailBitingTrellisSpec {
    pub bits_per_weight: Box<[TailBitingTrellisCode]>,
    pub code_scales: Box<[f32]>,
}

impl TailBitingTrellisSpec {
    pub fn from_hybrid(spec: &AnyWeightMatrixSpec) -> Option<(&Self, &PackedHadamardSpec)> {
        if let AnyWeightMatrixSpec::HybridSpec(HybridSpec {
            quantization_spec,
            incoherence_spec: Some(AnyIncoherenceProcessorSpec::PackedHadamardSpec(hadamard)),
            ..
        }) = spec
            && let AnyWeightMatrixSpec::TailBitingTrellisSpec(trellis) = &**quantization_spec
        {
            Some((trellis, hadamard))
        } else {
            None
        }
    }

    pub fn validate(
        &self,
        hadamard: &PackedHadamardSpec,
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
        if rows == 0 || columns == 0 || !rows.is_multiple_of(HADAMARD_BLOCK) || !columns.is_multiple_of(HADAMARD_BLOCK)
        {
            return Err(format!(
                "tail-biting trellis shape {rows}x{columns} must be positive multiples of {HADAMARD_BLOCK}"
            ));
        }
        if hadamard.processing_mode != IncoherenceProcessingMode::InputOutput || hadamard.block_size != HADAMARD_BLOCK {
            return Err(format!("unexpected {hadamard:?} for a {rows}x{columns} tail-biting trellis"));
        }
        Ok(())
    }
}
