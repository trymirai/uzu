//! Representation of matrices and tensors. I.e., the way weights are stored.
//!
// TODO: Have a nice example diagram of like Qwen4

pub mod quant;

pub mod stack;
pub use stack::Stack;

use crate::{
    backends::common::HasBackend,
    nn::{
        algebra::{Matrix, MatrixDim},
        vectors::{Shape, Vectors},
    },
};

/// A matrix with every entry spelled out in full precision.
pub struct FullPrecision<K: HasBackend> {
    data: K::GlobalGpuBuffer,
    dim: MatrixDim,
}

impl<K: HasBackend> HasBackend for FullPrecision<K> {
    type Backend = K::Backend;
}

impl<K: HasBackend> Vectors for FullPrecision<K> {
    fn shape(&self) -> Shape {
        self.dim.into()
    }
}

impl<K: HasBackend> Matrix for FullPrecision<K> {}
