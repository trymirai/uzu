//! Schemes for storing weights with less bits while trying to preserve quality.

use crate::{
    backends::common::{gpu_types::trellis::TrellisCodebook, kernel::matmul::TrellisFormat},
    data_type::QuantDataType,
    nn::weights::MatrixDim,
};

pub struct Affine<Buf, K> {
    pub(super) codes: Buf,
    pub(super) scales: Buf,
    pub(super) correction: Correction<Buf>,
    dtype: QuantDataType,
    group_size: u32,
    pub(super) rotation: Option<HadamardRotation<Buf>>,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub enum Correction<Buf> {
    Symmetric,
    ZeroPoints(Buf),
    Biases(Buf),
}

pub struct HadamardRotation<Buf> {
    pub(super) signs: Buf,
}

pub struct Lattice<Buf, K> {
    pub(super) codes: Buf,
    pub(super) row_scales: Buf,
    pub(super) ladder_indices: Buf,
    pub(super) ladder: Buf,
    pub(super) codebook: Buf,
    pub(super) rotation: Option<HadamardRotation<Buf>>,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub struct Trellis<Buf, K> {
    codes: Buf,
    row_scales: Buf,
    codebook: TrellisCodebook,
    format: TrellisFormat,
    pub(super) rows: u32,
    pub(super) columns: u32,
    kernel: K,
}

pub trait Decompress {
    /// De-quantize into a plain matrix.
    fn decompress(&self) -> DecompressExpr<'_, Self> {
        DecompressExpr(self)
    }

    fn decompressed_dim(&self) -> MatrixDim;
}

pub struct DecompressExpr<'a, W: ?Sized>(pub(in crate::nn) &'a W);

impl<Buf, K> Decompress for Affine<Buf, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<Buf, K> Decompress for Trellis<Buf, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<Buf, K> Decompress for Lattice<Buf, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<W: Decompress> super::Matrix for DecompressExpr<'_, W> {
    fn dim(&self) -> MatrixDim {
        self.0.decompressed_dim()
    }
}
