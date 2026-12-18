use crate::{
    backends::{
        Backend,
        common::{HasBackend, Kernels},
    },
    nn::vectors::Vectors,
};

pub struct RowGatherExec<B: Backend>(pub(super) <<B as Backend>::Kernels as Kernels<B>>::InputEmbeddingLookupKernel);

impl<B: Backend> HasBackend for RowGatherExec<B> {
    type Backend = B;
}

/// Able to read rows as concrete vectors.
pub trait RowGatherClaim {
    fn gather_rows<Indices>(
        self,
        indices: Indices,
    ) -> RowGather<Self, Indices>
    where
        Self: Sized,
    {
        RowGather {
            weights: self,
            indices,
        }
    }
}

// TODO: Maybe we should have some kind of `Op` trait to reduce boilerplate?
#[must_use]
#[derive(Debug, Clone)]
pub struct RowGather<W, Indices> {
    pub(in crate::nn) weights: W,
    pub(in crate::nn) indices: Indices,
}

impl<W: Vectors> RowGatherClaim for W {}
