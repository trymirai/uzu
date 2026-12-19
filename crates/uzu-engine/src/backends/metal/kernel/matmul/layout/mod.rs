mod interleaved_rows;
mod mxu_tiled;

pub use mxu_tiled::words_per_thread as mxu_tiled_words_per_thread;

use crate::backends::{
    common::{
        Backend,
        kernel::matmul::{MatmulKernel, MatmulShape, QuantParamsLayout, WeightFormat},
    },
    metal::{
        Metal, context::MetalContext, error::MetalError, gpu_types::gemm::GemmBLayout,
        kernel::matmul::MatmulMetalKernel,
    },
};

/// Picks the layout the weights are read in, relays them in place and returns it with their code signedness.
pub fn prepare(
    kernel: &MatmulMetalKernel,
    shape: &MatmulShape,
    weights: &mut <Metal as Backend>::GlobalGpuBuffer,
    context: &MetalContext,
) -> Result<(GemmBLayout, bool), MetalError> {
    let WeightFormat::Affine(q) = shape.b else {
        return Ok((GemmBLayout::RowMajor, false));
    };
    let mut prepared = q;
    prepared.signed_codes |= q.bits == 8;
    let candidate = MatmulShape {
        b: WeightFormat::Affine(prepared),
        ..*shape
    };
    if kernel.select_activation_quantization(&candidate, context).is_some() {
        mxu_tiled::prepare(shape, q.bits, prepared.signed_codes != q.signed_codes, weights, context)?;
        return Ok((GemmBLayout::MxuTiled, prepared.signed_codes));
    }
    if q.params_layout == QuantParamsLayout::GroupOutput && interleaved_rows::prepare(kernel, shape, weights, context)?
    {
        Ok((GemmBLayout::InterleavedRows, q.signed_codes))
    } else {
        Ok((GemmBLayout::RowMajor, q.signed_codes))
    }
}
