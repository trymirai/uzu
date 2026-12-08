//! Schemes for storing weights with less bits while trying to preserve quality.

use crate::{
    backends::common::{gpu_types::trellis::TrellisCodebook, kernel::matmul::TrellisFormat},
    data_type::QuantDataType,
    nn::weights::MatrixDim,
};

pub struct Affine<Buf, K> {
    codes: Buf,
    scales: Buf,
    correction: Correction<Buf>,
    dtype: QuantDataType,
    group_size: u32,
    rotation: Option<HadamardRotation<Buf>>,
    rows: u32,
    columns: u32,
    kernel: K,
}

pub enum Correction<Buf> {
    Symmetric,
    ZeroPoints(Buf),
    Biases(Buf),
}

pub struct HadamardRotation<Buf> {
    signs: Buf,
}

pub struct Lattice<Buf, K> {
    codes: Buf,
    row_scales: Buf,
    ladder_indices: Buf,
    ladder: Buf,
    codebook: Buf,
    rotation: Option<HadamardRotation<Buf>>,
    rows: u32,
    columns: u32,
    kernel: K,
}

pub struct Trellis<Buf, K> {
    codes: Buf,
    row_scales: Buf,
    codebook: TrellisCodebook,
    format: TrellisFormat,
    rows: u32,
    columns: u32,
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
