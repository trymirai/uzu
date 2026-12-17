//! Schemes for storing weights with less bits while trying to preserve quality.

use crate::{
    backends::{
        Backend,
        common::{gpu_types::trellis::TrellisCodebook, kernel::matmul::TrellisFormat},
    },
    data_type::QuantDataType,
    nn::weights::MatrixDim,
};

pub trait Decompress {
    /// De-quantize into a plain matrix.
    fn decompress(&self) -> DecompressExpr<&Self> {
        DecompressExpr(self)
    }

    fn decompressed_dim(&self) -> MatrixDim;
}

pub struct DecompressExpr<W>(pub(in crate::nn) W);

/// Classic quantization by rounding, with an optional [`Correction`].
pub struct Affine<B: Backend, K> {
    pub(super) codes: B::GlobalGpuBuffer,
    pub(super) scales: B::GlobalGpuBuffer,
    pub(super) correction: Correction<B>,
    dtype: QuantDataType,
    group_size: u32,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub enum Correction<B: Backend> {
    Symmetric,
    ZeroPoints(B::GlobalGpuBuffer),
    Biases(B::GlobalGpuBuffer),
}

pub struct Lattice<B: Backend, K> {
    pub(super) codes: B::GlobalGpuBuffer,
    pub(super) row_scales: B::GlobalGpuBuffer,
    pub(super) ladder_indices: B::GlobalGpuBuffer,
    pub(super) ladder: B::GlobalGpuBuffer,
    pub(super) codebook: B::GlobalGpuBuffer,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub struct Trellis<B: Backend, K> {
    codes: B::GlobalGpuBuffer,
    row_scales: B::GlobalGpuBuffer,
    codebook: TrellisCodebook,
    format: TrellisFormat,
    pub(super) rows: u32,
    pub(super) columns: u32,
    kernel: K,
}

/// De-quantization involves possibly performing a Hadamard rotation (this is useful to more evenly
/// distribute values in a range, losing less precision when quantizing)
pub struct Rotated<W, Buf> {
    weight: W,
    rotation: Option<HadamardRotation<Buf>>,
}

pub struct HadamardRotation<Buf> {
    pub(super) signs: Buf,
}

impl<B: Backend, K> Decompress for Affine<B, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<B: Backend, K> Decompress for Trellis<B, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<B: Backend, K> Decompress for Lattice<B, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<W: Decompress, B: Backend> Decompress for Rotated<W, B> {
    fn decompressed_dim(&self) -> MatrixDim {
        self.weight.decompressed_dim()
    }
}

impl<W: Decompress> super::Matrix for DecompressExpr<&W> {
    fn dim(&self) -> MatrixDim {
        self.0.decompressed_dim()
    }
}
