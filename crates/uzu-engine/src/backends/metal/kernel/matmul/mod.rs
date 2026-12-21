mod error;
pub mod gemm;
mod gemv;
mod layout;
mod matmul_dispatch;
mod matmul_metal_kernel;
mod weights;

use crate::backends::common::kernel::matmul::AffineFormat;

const U2_BLOCK_K: u32 = 128;

fn weight_block_k(q: AffineFormat) -> u32 {
    if q.bits == 2 {
        U2_BLOCK_K
    } else {
        q.group_size
    }
}

pub use error::MatmulMetalError;
pub use gemm::GemmKernel;
pub use matmul_metal_kernel::MatmulMetalKernel;

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/matmul/mod.rs"]
mod tests;
