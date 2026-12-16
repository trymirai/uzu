//! Tokens to vectors in embedding space and back to tokens.

use crate::{
    backends::{
        Backend,
        common::{BufferRef, Encoder},
    },
    nn::{
        Encode, Fresh, Fused,
        weights::{
            DynQuantMatrix, Stack,
            quant::Decompress,
            row_gather::{RowGather, RowGatherExec},
        },
    },
};

/// Vectors in a model's embedding space.
pub struct Embedding<Buf> {
    pub(in crate::nn) data: Buf,
    pub(in crate::nn) model_dim: u32,
    pub(in crate::nn) len: u32,
}

/// Distribution of tokens.
pub struct Logits<Buf>(Buf);

pub struct Untied<B: Backend> {
    lookup: Stack<DynQuantMatrix<B::GlobalGpuBuffer, RowGatherExec<B>>, B::GlobalGpuBuffer, Fused>,
    // XXX: todo!()
    readout: (),
}

impl<B: Backend> Untied<B> {
    pub fn embed(
        &self,
        indices: impl BufferRef<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Embedding<B::ScratchBuffer>, B::Error> {
        Ok(self.lookup.decompress().gather_rows(indices).encode_expr(Fresh, command_buffer)?)
    }

    pub fn readout() {}
}

// impl<B: Backend, KL, KR> RowGather for Untied<B, KL, KR> {}
// impl<B: Backend, KL, KR> Matmul for Untied<B, KL, KR> {}

// pub struct Tied<B: Backend, K> {
//     lookup_and_readout: Stack<DynRowGatherMatmulPrimitive<B::ScratchBuffer>, B, K>,
// }

// impl<B: Backend, K> RowGather for Tied<B, K> {}
// impl<B: Backend, K> Matmul for Tied<B, K> {}
