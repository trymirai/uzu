// use std::mem::size_of;

use crate::backends::{Backend, common::Kernels};

pub struct RowGatherExec<B: Backend>(pub(super) <<B as Backend>::Kernels as Kernels<B>>::InputEmbeddingLookupKernel);

/// Able to read rows as concrete vectors.
pub trait RowGather {
    fn gather_rows<Indices>(
        &self,
        indices: Indices,
    ) -> RowGatherExpr<'_, Self, Indices> {
        RowGatherExpr {
            weights: self,
            indices,
        }
    }
}

// TODO: Maybe we should have some kind of `Op` trait to reduce boilerplate and make generics less gnarly.
pub struct RowGatherExpr<'a, W: ?Sized, Indices> {
    pub(in crate::nn) weights: &'a W,
    pub(in crate::nn) indices: Indices,
}

impl<W: super::Matrix> RowGather for W {}
