use crate::{
    backends::{Backend, common::Kernels},
    nn::vectors::{Shape, Vectors},
};

pub struct NormExec<B: Backend>(<B::Kernels as Kernels<B>>::NormalizationKernel);

pub trait RmsNormClaim {
    fn rms_norm(
        self,
        epsilon: f32,
    ) -> RmsNorm<Self>
    where
        Self: Sized,
    {
        RmsNorm {
            vectors: self,
            epsilon,
        }
    }
}

/// Root mean square. For each vector `x`, `x / sqrt(mean(x^2) + epsilon)`
#[must_use]
#[derive(Debug, Clone)]
pub struct RmsNorm<V> {
    pub(in crate::nn) vectors: V,
    pub(in crate::nn) epsilon: f32,
}

impl<T: Vectors> RmsNormClaim for T {}
impl<V: Vectors> Vectors for RmsNorm<V> {
    fn shape(&self) -> Shape {
        self.vectors.shape()
    }
}
