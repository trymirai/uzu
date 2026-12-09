use uzu_engine_macros::{uzu_config, uzu_config_abstract};

pub mod d4s4_spec;
pub mod full_precision_spec;
pub mod hybrid_spec;
pub mod int_spec;
pub mod interleaved_rows_spec;
pub mod microfloat_spec;
pub mod mlx_spec;
pub mod output_stack;
pub mod qtip_gaussian;
pub mod tail_biting_trellis_spec;

#[uzu_config]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    OutputInput,
    InputOutput,
}

#[uzu_config_abstract(
    full_precision_spec::FullPrecisionSpec,
    hybrid_spec::HybridSpec,
    int_spec::IntSpec,
    interleaved_rows_spec::InterleavedRowsSpec,
    mlx_spec::MLXSpec,
    microfloat_spec::MicrofloatSpec,
    d4s4_spec::D4S4Spec,
    d4s4_spec::LatticeSpec,
    qtip_gaussian::QtipGaussianSpec,
    qtip_gaussian::QtipGaussianExpertsSpec,
    tail_biting_trellis_spec::TailBitingTrellisSpec,
    output_stack::OutputStackSpec
)]
pub struct WeightMatrixSpec;
