mod error;
pub mod gemm;
mod gemv;
mod layout;
mod matmul_dispatch;
mod matmul_metal_kernel;
mod weights;

use crate::backends::common::{gpu_types::quantization_method::QuantizationMethod, kernel::matmul::AffineFormat};

const U2_BLOCK_K: u32 = 128;

fn weight_block_k(q: AffineFormat) -> u32 {
    if q.bits == 2 {
        U2_BLOCK_K
    } else {
        q.group_size
    }
}

/// The affine formats `gemm.metal` and `gemv.metal` compile for every batch size.
/// The 2-bit kernels step the scales every 128 columns, so they need that group size or one group per row.
fn has_affine_kernels(
    q: AffineFormat,
    k: u32,
) -> bool {
    use QuantizationMethod::{ScaleBias, ScaleSymmetric, ScaleZeroPoint};
    match (q.bits, q.method) {
        (2, ScaleBias) => q.group_size == U2_BLOCK_K || q.group_size >= k,
        (4, ScaleBias | ScaleZeroPoint) | (8, ScaleBias | ScaleSymmetric) => matches!(q.group_size, 32 | 64),
        (4, ScaleSymmetric) => q.group_size == 64,
        _ => false,
    }
}

pub use error::MatmulMetalError;
pub use gemm::GemmKernel;
pub use matmul_metal_kernel::MatmulMetalKernel;

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/matmul/mod.rs"]
mod tests;
