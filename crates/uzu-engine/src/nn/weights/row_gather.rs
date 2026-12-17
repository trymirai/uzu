// use std::mem::size_of;

use crate::backends::{
    Backend,
    common::{HasBackend, Kernels},
};

pub struct RowGatherExec<B: Backend>(pub(super) <<B as Backend>::Kernels as Kernels<B>>::InputEmbeddingLookupKernel);

impl<B: Backend> HasBackend for RowGatherExec<B> {
    type Backend = B;
}

/// Able to read rows as concrete vectors.
pub trait RowGatherClaim {
    fn gather_rows<Indices>(
        &self,
        indices: Indices,
    ) -> RowGather<&Self, Indices> {
        RowGather {
            weights: self,
            indices,
        }
    }
}

// TODO: Maybe we should have some kind of `Op` trait to reduce boilerplate.
pub struct RowGather<W, Indices> {
    pub(in crate::nn) weights: W,
    pub(in crate::nn) indices: Indices,
}

impl<W: super::Matrix> RowGatherClaim for W {}
