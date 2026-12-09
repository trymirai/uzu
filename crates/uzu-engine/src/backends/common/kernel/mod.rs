#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan", backend = "metal"))]
use std::{convert::Infallible, marker::PhantomData};

use crate::backends::common::Backend;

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

include!(concat!(env!("OUT_DIR"), "/traits.rs"));

pub trait Kernels: Sized {
    type Backend: Backend<Kernels = Self>;

    autogen_kernels!();
    type AttentionKernel: attention::AttentionKernel<Backend = Self::Backend>;
    type IndexerKernel: indexer::IndexerKernel<Backend = Self::Backend>;
    type DeltaNetChunkedPrefill: delta_net_chunked_prefill::DeltaNetChunkedPrefill<Backend = Self::Backend>;
    type DeltaNetTreeVerify: delta_net_tree_verify::DeltaNetTreeVerify<Backend = Self::Backend>;
    type MatmulKernel: matmul::MatmulKernel<Backend = Self::Backend>;
    type TailBitingTrellisKernel: matmul::tail_biting_trellis::TailBitingTrellisKernel<Backend = Self::Backend>;
    type MoeKernel: moe::MoeKernel<Backend = Self::Backend>;
    type RadixTopKSmall: radix_top_k_small::RadixTopKSmall<Backend = Self::Backend>;
}

#[cfg(any(backend = "webgpu", backend = "cpu", backend = "vulkan", backend = "metal"))]
pub struct Unsupported<B: Backend> {
    never: Infallible,
    _marker: PhantomData<fn() -> B>,
}

#[cfg(test)]
#[path = "../../../../unit/backends/common/kernel/mod.rs"]
mod tests;
