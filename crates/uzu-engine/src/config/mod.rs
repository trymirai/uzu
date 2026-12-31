pub mod activation;
pub mod candidate_selector;
pub mod classifier;
pub mod clipping;
pub mod confidence_head;
pub mod confidence_head_tree_attention;
pub mod decoder;
pub mod dflare;
pub mod dflash;
pub mod dspark;
pub mod embedding;
pub mod linear;
pub mod mlp;
pub mod model;
pub mod mtp;
pub mod normalization;
pub mod per_layer_embedding;
pub mod residual;
pub mod rope;
pub mod speculator;
pub mod stream_op;
pub mod token_codec;
pub mod token_mixer;
pub mod transformer;
pub mod transformer_layer;
pub mod vision;
pub mod weaver;
pub mod weight_matrix;

#[uzu_engine_macros::uzu_config_abstract(
    weaver::WeaverConfig,
    dspark::DSparkConfig,
    candidate_selector::CandidateSelectorConfig
)]
pub struct DraftAdapterConfig;
