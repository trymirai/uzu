//! Schemes for storing weights with less bits while trying to preserve quality.

use crate::{
    backends::common::{HasBackend, gpu_types::trellis::TrellisCodebook, kernel::matmul::TrellisFormat},
    data_type::QuantDataType,
    nn::weights::MatrixDim,
};

pub trait DecompressClaim {
    /// De-quantize into a plain matrix.
    fn decompress(&self) -> Decompress<&Self> {
        Decompress(self)
    }

    fn decompressed_dim(&self) -> MatrixDim;
}

pub struct Decompress<W>(pub(in crate::nn) W);

/// Classic quantization by rounding, with an optional [`Correction`].
pub struct Affine<K: HasBackend> {
    pub(super) codes: K::GlobalGpuBuffer,
    pub(super) scales: K::GlobalGpuBuffer,
    pub(super) correction: Correction<K>,
    dtype: QuantDataType,
    group_size: u32,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub enum Correction<K: HasBackend> {
    Symmetric,
    ZeroPoints(K::GlobalGpuBuffer),
    Biases(K::GlobalGpuBuffer),
}

pub struct Lattice<K: HasBackend> {
    pub(super) codes: K::GlobalGpuBuffer,
    pub(super) row_scales: K::GlobalGpuBuffer,
    pub(super) ladder_indices: K::GlobalGpuBuffer,
    pub(super) ladder: K::GlobalGpuBuffer,
    pub(super) codebook: K::GlobalGpuBuffer,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) kernel: K,
}

pub struct Trellis<K: HasBackend> {
    codes: K::GlobalGpuBuffer,
    row_scales: K::GlobalGpuBuffer,
    codebook: TrellisCodebook,
    format: TrellisFormat,
    pub(super) rows: u32,
    pub(super) columns: u32,
    kernel: K,
}

/// De-quantization involves possibly performing a Hadamard rotation (this is useful to more evenly
/// distribute values in a range, losing less precision when quantizing)
pub struct Rotated<W: HasBackend> {
    weight: W,
    rotation: Option<HadamardRotation<W::GlobalGpuBuffer>>,
}

pub struct HadamardRotation<Buf> {
    pub(super) signs: Buf,
}

impl<K: HasBackend> DecompressClaim for Affine<K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<K: HasBackend> DecompressClaim for Trellis<K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<K: HasBackend> DecompressClaim for Lattice<K> {
    fn decompressed_dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

impl<W: DecompressClaim + HasBackend> DecompressClaim for Rotated<W> {
    fn decompressed_dim(&self) -> MatrixDim {
        self.weight.decompressed_dim()
    }
}

impl<W: DecompressClaim> super::Matrix for Decompress<&W> {
    fn dim(&self) -> MatrixDim {
        self.0.decompressed_dim()
    }
}
