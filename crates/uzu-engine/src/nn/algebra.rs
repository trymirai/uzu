//! Nominal representations of algebraic operations on matrices, such as [sums](Add),
//! [inner products](Product), [outer products](Outer), etc.

use thiserror::Error;

use crate::{
    backends::common::HasBackend,
    nn::vectors::{Shape, Vectors},
};

/// A linear operator in R^2.
///
/// Every matrix can be interpreted as a [list of vectors](Vectors), ergo the supertrait.
pub trait Matrix: Vectors {
    fn dim(&self) -> MatrixDim {
        MatrixDim::from_shape(self.shape())
    }

    fn rows(&self) -> u32 {
        self.dim().rows
    }

    fn columns(&self) -> u32 {
        self.dim().columns
    }
}

impl<T: Matrix + ?Sized> Matrix for &T {}
impl<T: Matrix + ?Sized> Matrix for &mut T {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixDim {
    rows: u32,
    columns: u32,
}

// These two are the source of truth for converting between shapes and matrix dims. All other
// conversions should be derived from these two.
impl MatrixDim {
    pub fn from_shape(shape: Shape) -> Self {
        Self {
            rows: shape.len,
            columns: shape.width,
        }
    }

    pub fn as_shape(self) -> Shape {
        Shape {
            len: self.rows,
            width: self.columns,
        }
    }

    pub(super) fn square(diagonal_len: u32) -> MatrixDim {
        MatrixDim {
            rows: diagonal_len,
            columns: diagonal_len,
        }
    }
}

impl From<MatrixDim> for Shape {
    fn from(dim: MatrixDim) -> Self {
        dim.as_shape()
    }
}

// TODO: Consider removing these conversions
impl From<(u32, u32)> for MatrixDim {
    fn from((rows, columns): (u32, u32)) -> Self {
        Self {
            rows,
            columns,
        }
    }
}

impl From<MatrixDim> for (u32, u32) {
    fn from(dim: MatrixDim) -> Self {
        (dim.rows, dim.columns)
    }
}

#[must_use]
#[derive(Debug, Clone)]
pub struct Scale<W> {
    pub(in crate::nn) matrix: W,
    pub(in crate::nn) factor: f32,
}

/// Store a sum of two matrices, `L + R`.
#[must_use]
#[derive(Debug, Clone)]
pub struct Add<L, R> {
    pub(in crate::nn) left: L,
    pub(in crate::nn) right: R,
}

impl<L, R> Add<L, R> {
    #[must_use]
    pub fn split(&self) -> (&L, &R) {
        (&self.left, &self.right)
    }

    #[must_use]
    pub fn left(&self) -> &L {
        &self.left
    }

    #[must_use]
    pub fn right(&self) -> &R {
        &self.right
    }
}

impl<L: Vectors, R: Vectors> Vectors for Add<L, R> {
    fn shape(&self) -> Shape {
        self.left.shape()
    }
}

impl<L: Matrix, R: Matrix> Matrix for Add<L, R> {}

/// Inner product of zipped pairs of vectors. That is, `x_i * y_i`. Not to be
/// confused with [`Product`] nor [`super::linear::Matmul`], more analogous to [`Outer`].
// TODO: It's weird for Matmul to be in another module... Algebra here is *linear* algebra, really.
// A `linear` module is redundant.
#[must_use]
#[derive(Debug, Clone)]
pub struct Mul<L, R> {
    pub(in crate::nn) left: L,
    pub(in crate::nn) right: R,
}

impl<L: Vectors, R: Vectors> Mul<L, R> {
    pub fn new(
        left: L,
        right: R,
    ) -> Self {
        // TODO: Return proper error.
        assert_eq!(left.shape(), right.shape(), "elementwise product of lists with different shapes");

        Self {
            left,
            right,
        }
    }
}

impl<L: Vectors, R: Vectors> Vectors for Mul<L, R> {
    fn shape(&self) -> Shape {
        self.left.shape()
    }
}

/// Takes the mean of `group_size` consecutive vectors, essentially compressing `len` by a factor of `group_size`.
#[must_use]
#[derive(Debug, Clone)]
pub struct MeanGroups<V> {
    pub(in crate::nn) vectors: V,
    pub(in crate::nn) group_size: u32,
}

impl<V: Vectors> Vectors for MeanGroups<V> {
    fn shape(&self) -> Shape {
        Shape {
            len: self.vectors.len() / self.group_size,
            width: self.vectors.width(),
        }
    }
}

/// Store the (inner) product of two matrices, `LR`.
///
/// This is mostly used for storing rotated weight matrices for better quantization. That is, we
/// might want to quantize a matrix `W`, but if we rotate by some matrix `R` then we get better use
/// of the dynamic range of the data type. So, we can store `WR` or `RW`. And, in practice, we can
/// rotate the input or the output instead of the whole matrix to do O(n) computations instead of
/// O(n^2) with the same results, since `(WR) (R^T x) = Wx` and `R^T (RW) x = Wx`.
///
/// See [`InputRotated`] and [`OutputRotated`] to better indicate intent in matmul-style ops.
#[must_use]
#[derive(Debug, Clone)]
pub struct Product<L, R> {
    left: L,
    right: R,
}

impl<L, R> Product<L, R> {
    pub fn new(
        left: L,
        right: R,
    ) -> Result<Self, ProductNewError>
    where
        L: Matrix,
        R: Matrix,
    {
        let dim = ProductNewError::parse(left.dim(), right.dim())?;

        Ok(Self {
            left,
            right,
        })
    }

    #[must_use]
    pub fn split(&self) -> (&L, &R) {
        (&self.left, &self.right)
    }
}

// This has to be defined on L and R as matrices because a "vectors product" is not defined per-se,
// but rather only through the matrix product.
impl<L: Matrix, R: Matrix> Vectors for Product<L, R> {
    fn shape(&self) -> Shape {
        self.dim().as_shape()
    }
}
impl<L: Matrix, R: Matrix> Matrix for Product<L, R> {
    fn dim(&self) -> MatrixDim {
        (self.left.rows(), self.right.columns()).into()
    }
}

#[derive(Debug, Clone, Copy, Error)]
#[error("Incompatible matrix dimensions (trying to multiply dims {lr}x{lc} by {rr}x{rc})")]
pub struct ProductNewError {
    lr: u32,
    lc: u32,
    rr: u32,
    rc: u32,
}

impl ProductNewError {
    // TODO: This should not be a method here
    pub fn parse(
        left: MatrixDim,
        right: MatrixDim,
    ) -> Result<MatrixDim, Self> {
        let (lr, lc) = left.into();
        let (rr, rc) = right.into();

        if lc != rr {
            return Err(Self {
                lr,
                lc,
                rr,
                rc,
            });
        }

        Ok((lr, rc).into())
    }
}

/// Concatenated outer products between zipped pairs of vectors.
///
/// That is, for each `i`, we do `x_i * y_i^T`, and concatenate them together.
///
/// Technically, the result is not a list of vectors, but a list of matrices. For simplicity,
/// we interpret each matrix as a list of vectors though.
// TODO: If we add a `Grouped`, use it here.
#[must_use]
#[derive(Debug, Clone)]
pub struct Outer<L, R> {
    left: L,
    right: R,
}

impl<L: Vectors, R: Vectors> Outer<L, R> {
    pub fn new(
        left: L,
        right: R,
    ) -> Self {
        // TODO: Return proper error.
        assert_eq!(left.len(), right.len(), "outer product of lists with different lengths");

        Self {
            left,
            right,
        }
    }
}

impl<L: Vectors, R: Vectors> Vectors for Outer<L, R> {
    fn shape(&self) -> Shape {
        Shape {
            len: self.left.len() * self.left.width(),
            width: self.right.width(),
        }
    }
}

/// Either `W` or the identity matrix.
///
/// See [`OrZero`] for the additive identity.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum OrIdentity<W> {
    Id {
        shape: Shape,
    },
    NonId(W),
}

impl<W: Vectors> Vectors for OrIdentity<W> {
    fn shape(&self) -> Shape {
        match self {
            Self::Id {
                shape,
            } => *shape,
            Self::NonId(w) => w.shape(),
        }
    }
}
impl<W: Matrix> Matrix for OrIdentity<W> {}

impl<W: HasBackend> HasBackend for OrIdentity<W> {
    type Backend = W::Backend;
}

impl<W> OrIdentity<W> {
    #[must_use]
    pub fn as_non_id(&self) -> Option<&W> {
        match self {
            Self::Id {
                ..
            } => None,
            Self::NonId(w) => Some(w),
        }
    }
}

/// Either `W` or a zero matrx.
pub enum OrZero<W> {
    Zero {
        shape: Shape,
    },
    NonZero(W),
}

impl<W: Vectors> Vectors for OrZero<W> {
    fn shape(&self) -> Shape {
        match self {
            Self::Zero {
                shape,
            } => *shape,
            Self::NonZero(w) => w.shape(),
        }
    }
}
impl<W: Matrix> Matrix for OrZero<W> {}

impl<W: HasBackend> HasBackend for OrZero<W> {
    type Backend = W::Backend;
}

impl<W> OrZero<W> {
    #[must_use]
    pub fn as_nonzero(&self) -> Option<&W> {
        match self {
            Self::Zero {
                ..
            } => None,
            Self::NonZero(w) => Some(w),
        }
    }
}

// `weights` is not `W` to allow inferring a different type.
pub fn zero_like<W>(vectors: &impl Vectors) -> OrZero<W> {
    OrZero::Zero {
        shape: vectors.shape(),
    }
}

// -- Claims

pub trait ScaleClaim {
    fn scale(
        self,
        factor: f32,
    ) -> Scale<Self>
    where
        Self: Sized,
    {
        Scale {
            matrix: self,
            factor,
        }
    }
}

impl<V: Vectors> ScaleClaim for V {}
impl<V: Vectors> Vectors for Scale<V> {
    fn shape(&self) -> Shape {
        self.matrix.shape()
    }
}

pub trait AddClaim {
    fn add<T>(
        self,
        other: T,
    ) -> Add<Self, T>
    where
        Self: Sized,
    {
        Add {
            left: self,
            right: other,
        }
    }
}

impl<T: Vectors> AddClaim for T {}

pub trait MulClaim: Vectors {
    fn mul<T: Vectors>(
        self,
        other: T,
    ) -> Mul<Self, T>
    where
        Self: Sized,
    {
        Mul::new(self, other)
    }
}

impl<T: Vectors> MulClaim for T {}

pub trait MeanGroupsClaim: Vectors {
    fn mean_groups(
        self,
        n: u32,
    ) -> MeanGroups<Self>
    where
        Self: Sized,
    {
        // TODO: Return proper error.
        assert!(self.len().is_multiple_of(n));

        MeanGroups {
            vectors: self,
            group_size: n,
        }
    }
}

impl<T: Vectors> MeanGroupsClaim for T {}
