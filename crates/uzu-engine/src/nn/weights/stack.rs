use super::quant::Decompress;
use crate::{
    backends::{
        Backend,
        common::{BufferMut, BufferRef, Encoder},
    },
    data_type::DataType,
    nn::{
        self, Fused,
        weights::{
            DynQuantMatrix, Matrix,
            quant::{Decompress, DecompressExpr},
            row_gather::{RowGatherExec, RowGatherExpr},
        },
    },
};

/// Scheme for storing different parts of a weight matrix in different precisions.
///
/// Given some reference matrix, we can think of choosing a format for each
/// row, computing some permutation to have all rows with the same format be
/// contiguous, and store each part as its own matrix.
///
/// An example in a diagram:
///
/// ```text
/// reference rows          stacked rows
///
///   0  ........             0  ########  <- ref 1  |
///   1  ########             1  ########  <- ref 4  | format A (8-bit): 3 rows
///   2  ........             2  ########  <- ref 6  |
///   3  ........             3  ........  <- ref 0    |
///   4  ########             4  ........  <- ref 2    |
///   5  ........             5  ........  <- ref 3    | format B (4-bit): 5 rows
///   6  ########             6  ........  <- ref 5    |
///   7  ........             7  ........  <- ref 7    |
///
/// row map = [3, 0, 4, 5, 1, 6, 2, 7]    (reference row -> stacked row)
/// ########: stored in part 0            ........: stored in part 1
///
/// ref 4 -> stacked 1 -> part 0, part row 1 - 0 = 1
/// ref 5 -> stacked 6 -> part 1, part row 6 - 3 = 3
/// ```
///
/// The actual weights stored are the stacked ones.
pub struct Stack<W, Buf, K> {
    // TODO: The convention is that each stack part has weights encoded with
    // different parameters (because it would be stupid to store the same kind
    // of thing twice), but this is not enforced anywhere yet.
    parts: Box<[W]>,

    /// Mapping from reference rows to stacked rows.
    row_positions: Option<RowPositions<Buf, K>>,

    // TODO: Arguably, this should be an encode-time parameter. The problem
    // really is that we need to specialize the kernel when compiling it. So
    // semantically it should be encode-time, but "imperatively" we want to have
    // it at load-time. Matmul has something similar, and the way that works is
    // with an interior-mutability cache that compiles dynamically.
    //
    // My ideal solution would be to do a dry run or something like that to find out
    // exactly what we will need and store exactly that.
    output_dtype: DataType,
}

struct RowPositions<Buf, K> {
    indices: Buf,
    #[expect(dead_code, reason = "this will be used if we have unfused row lookups")]
    kernel: K,
}

impl<W, Buf, K> Decompress for Stack<W, Buf, K> where W: Decompress {}

type GatherStack<B: Backend> = Stack<DynQuantMatrix<B::GlobalGpuBuffer, RowGatherExec<B>>, B::GlobalGpuBuffer, Fused>;

impl<B, Out, Ids> nn::Encode<B, Out> for RowGatherExpr<'_, DecompressExpr<'_, GatherStack<B>>, Ids>
where
    B: Backend,
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();
    fn encode_expr(
        self,
        dest: Out,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let stack = self.weights.0;

        Ok(())
    }
}
