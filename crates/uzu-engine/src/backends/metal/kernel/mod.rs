use crate::backends::{
    common::{
        Kernels, gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, kernel::tree_verify_blocks::TreeVerifyBlocks,
    },
    metal::{
        Metal,
        buffer::MetalBufferExt,
        gpu_types::{
            gemm::{
                gemm_tiling_output_elements, gemm_tiling_simdgroups_per_column, gemm_tiling_simdgroups_per_k,
                gemm_tiling_simdgroups_per_row,
            },
            matmul::{INTERLEAVED_ROWS_RELAYOUT_THREADS, MXU_TILED_PREPARE_THREADS},
        },
    },
};

const METAL_SIMD_SIZE: u32 = 32;

const _: () = {
    assert!(HADAMARD_TRANSFORM_BLOCK_SIZE == METAL_SIMD_SIZE);
};

mod attention;
mod gated_residual;
pub mod gdn;
mod indexer;
pub mod matmul;
mod moe;
mod radix_top_k_small;

include!(concat!(env!("OUT_DIR"), "/metal.rs"));

pub struct MetalKernels;

impl Kernels<Metal> for MetalKernels {
    autogen_kernels!();
    type AttentionKernel = attention::AttentionMetalKernel;
    type IndexerKernel = indexer::IndexerMetalKernel;
    type DeltaNetChunkedPrefill = gdn::chunked::MetalDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Metal>;
    type MatmulKernel = matmul::MatmulMetalKernel;
    type GatedResidualReadKernel = gated_residual::MetalGatedResidualReadKernel;
    type MoeKernel = moe::MetalMoeKernel;
    type RadixTopKSmall = radix_top_k_small::MetalRadixTopKSmall;
}

#[cfg(test)]
#[path = "../../../../unit/backends/metal/kernel/air_model_test.rs"]
mod air_model_test;
#[cfg(test)]
#[path = "../../../../unit/backends/metal/kernel/gated_residual_bench.rs"]
mod gated_residual_bench;
#[cfg(test)]
#[path = "../../../../unit/backends/metal/kernel/moe_bench.rs"]
mod moe_bench;
