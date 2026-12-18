use super::vectors::Shape;
use crate::{
    backends::{Backend, common::HasBackend},
    nn::{
        algebra::{Matrix, OrIdentity, Product},
        vectors::Vectors,
        weights::{
            FullPrecision, Stack,
            quant::{Affine, Hadamard, Kronecker, Trellis},
        },
    },
};

/// The standard dynamic matrix quantization to do matmuls with.
///
/// It is stored as a stack with optional input and output rotations. Input rotations are per-part,
/// output rotations are global.
pub struct Linear<B: Backend>(Product<OrIdentity<Hadamard<B>>, Stack<LinearPart<B>>>);

enum LinearPart<B: Backend> {
    FullPrecision(Product<FullPrecision<B>, OrIdentity<Hadamard<B>>>),
    Affine(Product<Affine<B>, OrIdentity<Hadamard<B>>>),
    Trellis(Product<Trellis<B>, Kronecker<B>>),
}

impl<B: Backend> HasBackend for LinearPart<B> {
    type Backend = B;
}

impl<B: Backend> Vectors for Linear<B> {
    fn shape(&self) -> Shape {
        self.0.shape()
    }
}
impl<B: Backend> Matrix for Linear<B> {}

impl<B: Backend> Vectors for LinearPart<B> {
    fn shape(&self) -> Shape {
        match self {
            LinearPart::FullPrecision(w) => w.shape(),
            LinearPart::Affine(w) => w.shape(),
            LinearPart::Trellis(w) => w.shape(),
        }
    }
}
impl<B: Backend> Matrix for LinearPart<B> {}

/// Weights applied to each vector of a set of vectors, i.e., `y_i = W x_i`.
///
/// This is different from [`Product`] in that it is not a `Matrix -> Matrix -> Matrix` map, but rather
/// a `Matrix -> Vectors -> Vectors` map, acting as a matrix doing a broadcasted vector transformation.
/// Neither the input nor the output need to have [matrix semantics](Matrix).
#[must_use]
#[derive(Debug, Clone)]
pub struct Matmul<W, V> {
    pub(in crate::nn) weights: W,
    pub(in crate::nn) vectors: V,
}

impl<W: Matrix, V: Vectors> Matmul<W, V> {
    pub fn new(
        weights: W,
        vectors: V,
    ) -> Self {
        // TODO: Raise error instead
        assert_eq!(vectors.width(), weights.columns());

        Self {
            weights,
            vectors,
        }
    }
}

impl<W: Matrix, V: Vectors> Vectors for Matmul<W, V> {
    fn shape(&self) -> Shape {
        Shape {
            len: self.vectors.len(),
            width: self.weights.rows(),
        }
    }
}

/// Able to act as a linear matrix operator.
pub trait MatmulClaim: Matrix {
    fn matmul<V: Vectors>(
        self,
        vectors: V,
    ) -> Matmul<Self, V>
    where
        Self: Sized,
    {
        Matmul::new(self, vectors)
    }
}

impl<W: Matrix> MatmulClaim for W {}
