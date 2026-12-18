/// A list of vectors.
///
/// Not necessarilly a [`Matrix`], since it might lack linear operator semantics. Here, we just
/// have [`Self::len`] vectors of size [`Self::width`] each. Often, operations on [`Vectors`] are
/// defined as being broadcasted in some way (see, for instance, [`crate::nn::algebra::Product`] vs
/// [`crate::nn::algebra::Matmul`]).
///
/// [`Matrix`]: crate::nn::algebra::Matrix
// TODO: Could we have a derive macro for this?
pub trait Vectors {
    fn shape(&self) -> Shape;

    fn len(&self) -> u32 {
        self.shape().len
    }

    fn width(&self) -> u32 {
        self.shape().width
    }
}

impl<T: Vectors + ?Sized> Vectors for &T {
    fn shape(&self) -> Shape {
        (**self).shape()
    }
}

impl<T: Vectors + ?Sized> Vectors for &mut T {
    fn shape(&self) -> Shape {
        (**self).shape()
    }
}

/// The shape of a [`Vectors`]. This is agnostic to orientation
/// as given by a [matrix] in [`MatrixDim`].
///
/// [matrix]: crate::nn::algebra::Matrix
/// [`MatrixDim`]: crate::nn::algebra::MatrixDim
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub len: u32,
    pub width: u32,
}

pub trait ReshapeClaim {
    fn concat_groups(
        self,
        n: u32,
    ) -> Reshape<Self>
    where
        Self: Vectors + Sized,
    {
        assert!(self.len().is_multiple_of(n));
        let shape = Shape {
            len: self.len() / n,
            width: self.width() * n,
        };
        Reshape {
            vectors: self,
            shape,
        }
    }

    fn split_groups(
        self,
        n: u32,
    ) -> Reshape<Self>
    where
        Self: Vectors + Sized,
    {
        assert!(self.width().is_multiple_of(n));
        let shape = Shape {
            len: self.len() * n,
            width: self.width() / n,
        };
        Reshape {
            vectors: self,
            shape,
        }
    }
}

#[must_use]
#[derive(Debug, Clone)]
pub struct Reshape<V> {
    pub(in crate::nn) vectors: V,
    pub(in crate::nn) shape: Shape,
}

impl<V: Vectors> ReshapeClaim for V {}
impl<V: Vectors> Vectors for Reshape<V> {
    fn shape(&self) -> Shape {
        self.shape
    }
}
