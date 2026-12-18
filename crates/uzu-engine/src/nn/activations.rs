use crate::nn::vectors::{Shape, Vectors};

/// Sigmoid linear unit, i.e., `x * sigmoid(x)`.
#[must_use]
#[derive(Debug, Clone)]
pub struct Silu<V> {
    pub(in crate::nn) vectors: V,
}

/// `1 / (1 + exp(-x))`. Compresses (-oo, oo) -> (0, 1).
#[must_use]
#[derive(Debug, Clone)]
pub struct Sigmoid<V> {
    pub(in crate::nn) vectors: V,
}

pub trait SiluClaim {
    fn silu(self) -> Silu<Self>
    where
        Self: Sized,
    {
        Silu {
            vectors: self,
        }
    }
}

impl<V: Vectors> SiluClaim for V {}
impl<V: Vectors> Vectors for Silu<V> {
    fn shape(&self) -> Shape {
        self.vectors.shape()
    }
}

pub trait SigmoidClaim {
    fn sigmoid(self) -> Sigmoid<Self>
    where
        Self: Sized,
    {
        Sigmoid {
            vectors: self,
        }
    }
}

impl<V: Vectors> SigmoidClaim for V {}
impl<V: Vectors> Vectors for Sigmoid<V> {
    fn shape(&self) -> Shape {
        self.vectors.shape()
    }
}
