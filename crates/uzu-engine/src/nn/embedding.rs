//! Tokens to vectors in embedding space and back to tokens.

use crate::{
    backends::{
        Backend,
        common::{BufferMut, BufferRef, CommandBufferEncoding as _, HasBackend},
    },
    nn::{
        Encode, Fresh,
        algebra::{Matrix, OrIdentity, Product},
        row_gather::{RowGather, RowGatherClaim, RowGatherExec},
        vectors::{Shape, Vectors},
        weights::{
            FullPrecision, Stack,
            quant::{Affine, Hadamard, Lattice},
            stack::StackIndices,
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

enum InputWeight<B: Backend> {
    FullPrecision(FullPrecision<B>),
    Affine(Product<Affine<B>, OrIdentity<Hadamard<B>>>),
    Lattice(Product<Lattice<B>, OrIdentity<Hadamard<B>>>),
    // TODO: In principle we could add Trellis.
}

impl<B: Backend> HasBackend for InputWeight<B> {
    type Backend = B;
}

impl<B: Backend> Vectors for InputWeight<B> {
    fn shape(&self) -> Shape {
        match self {
            InputWeight::FullPrecision(w) => w.shape(),
            InputWeight::Affine(w) => w.shape(),
            InputWeight::Lattice(w) => w.shape(),
        }
    }
}

impl<B: Backend> Matrix for InputWeight<B> {}

pub struct Untied<B: Backend> {
    exec: RowGatherExec<B>,
    lookup: Stack<InputWeight<B>>,
    // XXX: todo!()
    readout: (),
}

impl<B: Backend> Untied<B> {
    pub fn embed(
        &self,
        indices: impl BufferRef<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Embedding<B::ScratchBuffer>, B::Error> {
        Ok((&self.lookup).gather_rows(indices).encode_expr(Fresh, command_buffer, &self.exec)?)
    }

    pub fn readout() {
        todo!()
    }
}

impl<B, Ids> Encode<B, RowGatherExec<B>> for RowGather<&Stack<InputWeight<B>>, Ids>
where
    B: Backend,
    Ids: BufferRef<B>,
{
    type Output = Embedding<B::ScratchBuffer>;

    fn encode_expr(
        self,
        _: Fresh,
        command_buffer: &mut B::Encoder,
        kernel: &RowGatherExec<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGather {
            weights: stack,
            indices,
        } = self;

        let batch = (indices.size() / size_of::<u32>()) as u32;
        let columns = stack.columns();
        let mut out = command_buffer.allocate_scratch_for_shape(&[batch, columns], stack.output_dtype)?;

        let row_positions = stack.row_positions.as_ref();
        let stack_rows: u32 = stack.parts.iter().map(|m| m.rows()).sum();

        let mut first_row = 0;
        for part in &stack.parts {
            let ids = StackIndices {
                indices,
                row_positions,
                stack_rows,
                first_stack_row: first_row,
            };
            part.gather_rows(ids).encode_expr(&mut out, command_buffer, kernel)?;
            first_row += part.rows();
        }

        Ok(Embedding {
            data: out,
            model_dim: stack.columns(),
            len: batch,
        })
    }
}

impl<B, Ids, Out> Encode<B, RowGatherExec<B>, Out> for RowGather<&InputWeight<B>, StackIndices<'_, B, Ids>>
where
    B: Backend,
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();

    fn encode_expr(
        self,
        out: Out,
        command_buffer: &mut B::Encoder,
        kernel: &RowGatherExec<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGather {
            weights: part,
            indices: ids,
        } = self;

        match part {
            InputWeight::FullPrecision(weights) => weights.gather_rows(ids).encode_expr(out, command_buffer, kernel),
            InputWeight::Affine(weights) => weights.gather_rows(ids).encode_expr(out, command_buffer, kernel),
            InputWeight::Lattice(weights) => weights.gather_rows(ids).encode_expr(out, command_buffer, kernel),
        }
    }
}

// impl<B: Backend, KL, KR> RowGather for Untied<B, KL, KR> {}
// impl<B: Backend, KL, KR> Matmul for Untied<B, KL, KR> {}

// pub struct Tied<B: Backend, K> {
//     lookup_and_readout: Stack<DynRowGatherMatmulPrimitive<B::ScratchBuffer>, B, K>,
// }

// impl<B: Backend, K> RowGather for Tied<B, K> {}
// impl<B: Backend, K> Matmul for Tied<B, K> {}
