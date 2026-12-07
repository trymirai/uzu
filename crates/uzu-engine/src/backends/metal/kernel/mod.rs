use crate::backends::{
    common::{
        Kernels, gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, kernel::tree_verify_blocks::TreeVerifyBlocks,
    },
    metal::{
        Metal,
        buffer::MetalBufferExt,
        gpu_types::{
            gemm::{gemm_tiling_simdgroups_per_column, gemm_tiling_simdgroups_per_k, gemm_tiling_simdgroups_per_row},
            matmul::{INTERLEAVED_ROWS_RELAYOUT_THREADS, MXU_TILED_PREPARE_THREADS},
        },
    },
};

const METAL_SIMD_SIZE: u32 = 32;

const _: () = {
    assert!(HADAMARD_TRANSFORM_BLOCK_SIZE == METAL_SIMD_SIZE);
};

mod attention;
pub mod gdn;
mod indexer;
pub mod matmul;
mod moe;
mod radix_top_k_small;

include!(concat!(env!("OUT_DIR"), "/metal.rs"));

pub struct MetalKernels;

impl Kernels for MetalKernels {
    type Backend = Metal;

    autogen_kernels!();
    type AttentionKernel = attention::AttentionMetalKernel;
    type IndexerKernel = indexer::IndexerMetalKernel;
    type DeltaNetChunkedPrefill = gdn::chunked::MetalDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Metal>;
    type MatmulKernel = matmul::MatmulMetalKernel;
    type MoeKernel = moe::MetalMoeKernel;
    type RadixTopKSmall = radix_top_k_small::MetalRadixTopKSmall;

    fn new_gated_normalization_prepare(
        context: &<Self::Backend as crate::backends::common::Backend>::Context
    ) -> Result<
        Option<Box<dyn crate::backends::common::kernel::GatedNormalizationPrepare<Backend = Self::Backend>>>,
        <Self::Backend as crate::backends::common::Backend>::Error,
    > {
        GatedNormalizationPrepareMetalKernel::new(context).map(|kernel| Some(Box::new(kernel) as _))
    }
}

impl crate::backends::common::kernel::GatedNormalizationPrepare for GatedNormalizationPrepareMetalKernel {
    type Backend = Metal;

    fn encode(
        &self,
        update: &<Metal as crate::backends::common::Backend>::ScratchBuffer,
        gains: &<Metal as crate::backends::common::Backend>::GlobalGpuBuffer,
        signs: &<Metal as crate::backends::common::Backend>::GlobalGpuBuffer,
        normalized: &mut <Metal as crate::backends::common::Backend>::ScratchBuffer,
        codes: &mut <Metal as crate::backends::common::Backend>::ScratchBuffer,
        scales: &mut <Metal as crate::backends::common::Backend>::ScratchBuffer,
        shortcut: &mut <Metal as crate::backends::common::Backend>::ScratchBuffer,
        injection_logits: &<Metal as crate::backends::common::Backend>::ScratchBuffer,
        epsilon: f32,
        scale_offset: f32,
        stream_rows: u32,
        command_buffer: &mut <<Metal as crate::backends::common::Backend>::CommandBuffer as
            crate::backends::common::CommandBuffer>::Encoding,
    ) {
        GatedNormalizationPrepareMetalKernel::encode(
            self,
            update,
            gains,
            signs,
            normalized,
            codes,
            scales,
            shortcut,
            injection_logits,
            epsilon,
            scale_offset,
            stream_rows,
            command_buffer,
        );
    }
}

#[cfg(test)]
#[path = "../../../../unit/backends/metal/kernel/moe_bench.rs"]
mod moe_bench;
