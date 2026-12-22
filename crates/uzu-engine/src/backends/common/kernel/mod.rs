#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
use std::{convert::Infallible, marker::PhantomData};

use crate::backends::common::Backend;

pub mod activation_transform;
pub mod attention;
pub mod delta_net_chunked_prefill;
pub mod delta_net_tree_verify;
pub mod gated_act_mul;
pub mod gated_residual;
pub mod indexer;
#[cfg(any(backend = "metal", backend = "vulkan"))]
pub mod kernel_cache;
pub mod kv_layout;
pub mod matmul;
pub mod moe;
pub mod radix_top_k_small;
#[cfg(any(backend = "metal", backend = "vulkan"))]
pub mod tree_verify_blocks;
mod trellis_open;
pub mod unified_sampling;
pub mod vision_resize;

pub use activation_transform::{ActivationQuantization, ActivationTransform};
pub use attention::{AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig};
pub use gated_act_mul::{GatedActMul, GatedActMulSettings};
pub use matmul::ActivationFormat;

pub use crate::backends::common::kernel::trellis_open::mixing_dimension;

include!(concat!(env!("OUT_DIR"), "/traits.rs"));

pub trait Kernels<B: Backend>: Sized {
    autogen_kernels!();
    type AttentionKernel: attention::AttentionKernel<B>;
    type IndexerKernel: indexer::IndexerKernel<B>;
    type DeltaNetChunkedPrefill: delta_net_chunked_prefill::DeltaNetChunkedPrefill<B>;
    type DeltaNetTreeVerify: delta_net_tree_verify::DeltaNetTreeVerify<B>;
    type MatmulKernel: matmul::MatmulKernel<B>;
    type GatedResidualReadKernel: gated_residual::GatedResidualReadKernel<B>;
    type MoeKernel: moe::MoeKernel<B>;
    type RadixTopKSmall: radix_top_k_small::RadixTopKSmall<B>;
    type UnifiedSampling: unified_sampling::UnifiedSampling<B>;
}

#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan"))]
pub struct Unsupported<B: Backend> {
    never: Infallible,
    _marker: PhantomData<fn() -> B>,
}

#[cfg(test)]
#[path = "../../../../unit/backends/common/kernel/mod.rs"]
mod tests;
