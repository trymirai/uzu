#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
use std::{convert::Infallible, marker::PhantomData};

use crate::backends::common::{Backend, CommandBuffer};

pub mod activation_transform;
pub mod attention;
pub mod delta_net_chunked_prefill;
pub mod delta_net_tree_verify;
pub mod gated_act_mul;
pub mod indexer;
pub mod kv_layout;
pub mod matmul;
pub mod moe;
pub mod radix_top_k_small;
#[cfg(any(backend = "metal", backend = "vulkan"))]
pub mod tree_verify_blocks;
mod trellis;

pub use activation_transform::{ActivationQuantization, ActivationTransform};
pub use attention::{AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig};
pub use gated_act_mul::{GatedActMul, GatedActMulSettings};
pub use matmul::ActivationFormat;

pub use crate::backends::common::kernel::trellis::mixing_dimension;

pub trait GatedNormalizationPrepare: Send + Sync {
    type Backend: Backend;

    fn encode(
        &self,
        update: &<Self::Backend as Backend>::ScratchBuffer,
        gains: &<Self::Backend as Backend>::GlobalGpuBuffer,
        signs: &<Self::Backend as Backend>::GlobalGpuBuffer,
        normalized: &mut <Self::Backend as Backend>::ScratchBuffer,
        codes: &mut <Self::Backend as Backend>::ScratchBuffer,
        scales: &mut <Self::Backend as Backend>::ScratchBuffer,
        shortcut: &mut <Self::Backend as Backend>::ScratchBuffer,
        injection_logits: &<Self::Backend as Backend>::ScratchBuffer,
        epsilon: f32,
        scale_offset: f32,
        stream_rows: u32,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    );
}

include!(concat!(env!("OUT_DIR"), "/traits.rs"));

pub trait Kernels: Sized {
    type Backend: Backend<Kernels = Self>;

    autogen_kernels!();
    type AttentionKernel: attention::AttentionKernel<Backend = Self::Backend>;
    type IndexerKernel: indexer::IndexerKernel<Backend = Self::Backend>;
    type DeltaNetChunkedPrefill: delta_net_chunked_prefill::DeltaNetChunkedPrefill<Backend = Self::Backend>;
    type DeltaNetTreeVerify: delta_net_tree_verify::DeltaNetTreeVerify<Backend = Self::Backend>;
    type MatmulKernel: matmul::MatmulKernel<Backend = Self::Backend>;
    type MoeKernel: moe::MoeKernel<Backend = Self::Backend>;
    type RadixTopKSmall: radix_top_k_small::RadixTopKSmall<Backend = Self::Backend>;

    fn new_gated_normalization_prepare(
        _context: &<Self::Backend as Backend>::Context
    ) -> Result<Option<Box<dyn GatedNormalizationPrepare<Backend = Self::Backend>>>, <Self::Backend as Backend>::Error>
    {
        Ok(None)
    }
}

#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
pub struct Unsupported<B: Backend> {
    never: Infallible,
    _marker: PhantomData<fn() -> B>,
}

#[cfg(test)]
#[path = "../../../../unit/backends/common/kernel/mod.rs"]
mod tests;
