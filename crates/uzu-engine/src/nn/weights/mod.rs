//! Representation of matrices and tensors. I.e., the way weights are stored.
//!
//! For each set of weights, there is some kind of computation associated to it (otherwise, why
//! would we need the weight?). This computation is represented by a generic parameter `K`, which
//! is usually a kernel. However, this parameter can be set to [`Fused`] to indicate that its
//! computation is folded in some other computation.
//!
//! Specifically, we can think of each model as having a tree structure. The requirement is that
//! every leaf must be covered by some kernel. A fused kernel, then, is responsible for covering an
//! entire branch.
//!
//! [`Fused`]: crate::nn::Fused
// TODO: Have a nice example diagram of like Qwen4

pub mod quant;

mod stack;
pub use stack::Stack;

pub mod matmul;
pub mod row_gather;

pub struct FullPrecision<Buf, K> {
    data: Buf,
    rows: u32,
    columns: u32,
    kernel: K,
}

pub trait Matrix {
    fn dim(&self) -> MatrixDim;

    fn rows(&self) -> u32 {
        self.dim().rows
    }

    fn columns(&self) -> u32 {
        self.dim().columns
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixDim {
    rows: u32,
    columns: u32,
}

impl From<(u32, u32)> for MatrixDim {
    fn from((rows, columns): (u32, u32)) -> Self {
        Self {
            rows,
            columns,
        }
    }
}

impl<Buf, K> Matrix for FullPrecision<Buf, K> {
    fn dim(&self) -> MatrixDim {
        (self.rows, self.columns).into()
    }
}

pub enum DynQuantMatrix<Buf, K> {
    FullPrecision(FullPrecision<Buf, K>),
    Affine(quant::Affine<Buf, K>),
    Lattice(quant::Lattice<Buf, K>),
    Trellis(quant::Trellis<Buf, K>),
}

impl<Buf, K> quant::Decompress for DynQuantMatrix<Buf, K> {
    fn decompressed_dim(&self) -> MatrixDim {
        match self {
            DynQuantMatrix::FullPrecision(w) => w.dim(),
            DynQuantMatrix::Affine(w) => w.decompressed_dim(),
            DynQuantMatrix::Lattice(w) => w.decompressed_dim(),
            DynQuantMatrix::Trellis(w) => w.decompressed_dim(),
        }
    }
}
