//! Tokens to vectors in embedding space and back to tokens.

use tokenizers::Encoding;

use crate::{
    backends::{
        Backend,
        common::{BufferRef, CommandBufferEncoding, Encoder},
    },
    nn::{
        Encode, Fused,
        weights::{
            DynQuantMatrix, Stack,
            quant::Decompress,
            row_gather::{RowGather, RowGatherExec},
        },
    },
};

/// Vectors in a model's embedding space.
pub struct Embedding<Buf>(Buf);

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
    ) -> Result<Hidden<B::ScratchBuffer>, B::Error> {
        let hidden = command_buffer.allocate_scratch(todo!())?;
        self.lookup.decompress().gather_rows(indices).encode_expr(&mut hidden, command_buffer)?;

        Ok(Embedding(hidden))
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
