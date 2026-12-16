use uzu_engine_macros::uzu_config;

use super::{
    AnyWeightMatrixSpec,
    hybrid_spec::{AnyIncoherenceProcessorSpec, HybridSpec, IncoherenceProcessingMode, PackedHadamardSpec},
};
use crate::backends::common::kernel::matmul::tail_biting_trellis::{OUTPUT_BLOCK, TailBitingTrellisCode, input_block};

#[uzu_config(super::WeightMatrixSpec)]
pub struct TailBitingTrellisSpec {
    pub bits_per_weight: Box<[TailBitingTrellisCode]>,
    pub code_scales: Box<[f32]>,
}

impl TailBitingTrellisSpec {
    pub fn from_hybrid(spec: &AnyWeightMatrixSpec) -> Option<(&Self, &PackedHadamardSpec)> {
        match spec {
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                adapter_spec: None,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::PackedHadamardSpec(hadamard)),
                ..
            }) => match &**quantization_spec {
                AnyWeightMatrixSpec::TailBitingTrellisSpec(trellis) => Some((trellis, hadamard)),
                _ => None,
            },
            _ => None,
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
        if rows == 0 || columns == 0 || !rows.is_multiple_of(128) || !columns.is_multiple_of(128) {
            return Err(format!("tail-biting trellis shape {rows}x{columns} must be positive multiples of 128"));
        }
        if hadamard.processing_mode != IncoherenceProcessingMode::InputOutput
            || hadamard.block_size != input_block(columns)
            || hadamard.output_block_size != OUTPUT_BLOCK
        {
            return Err(format!("unexpected {hadamard:?} for a {rows}x{columns} tail-biting trellis"));
        }
        Ok(())
    }
}
