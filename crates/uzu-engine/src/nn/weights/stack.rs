use crate::{
    backends::{
        Backend,
        common::{BufferMut, BufferRef, CommandBufferEncoding, Encoder, kernel::InputEmbeddingLookupKernel},
    },
    data_type::DataType,
    nn::{
        Encode, Fresh, Fused,
        embedding::Embedding,
        weights::{
            DynQuantMatrix, FullPrecision, Matrix, MatrixDim,
            quant::{Affine, Correction, Decompress, DecompressExpr, Lattice},
            row_gather::{RowGather, RowGatherExec, RowGatherExpr},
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

/// Token ids as one part of a [`Stack`] sees them.
pub struct StackIds<'a, Indices, Buf> {
    indices: Indices,
    row_positions: Option<&'a Buf>,
    /// Rows of the whole stack; ids at or past this are left unmapped.
    stack_rows: u32,
    /// First stacked row of the part receiving these ids.
    first_row: u32,
}

impl<W, Buf, K> Decompress for Stack<W, Buf, K>
where
    W: Decompress,
{
    fn decompressed_dim(&self) -> MatrixDim {
        let rows = self.parts.iter().map(|part| part.decompress().rows()).sum();
        let columns = self.parts[0].decompress().columns();

        // Paranoia check
        if cfg!(debug_assertions) {
            for part in &self.parts[1..] {
                assert_eq!(part.decompress().columns(), columns)
            }
        }

        (rows, columns).into()
    }
}

impl<B, Ids> Encode<B>
    for RowGatherExpr<
        '_,
        DecompressExpr<'_, Stack<DynQuantMatrix<B::GlobalGpuBuffer, RowGatherExec<B>>, B::GlobalGpuBuffer, Fused>>,
        Ids,
    >
where
    B: Backend,
    Ids: BufferRef<B>,
{
    type Output = Embedding<B::ScratchBuffer>;

    fn encode_expr(
        self,
        _: Fresh,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGatherExpr {
            weights: &DecompressExpr(stack),
            indices,
        } = self;

        let batch = (indices.size() / size_of::<u32>()) as u32;
        // Every part has the same columns; checked when the stack is loaded.
        let columns = stack.parts[0].decompressed_dim().columns;
        let mut out = command_buffer.allocate_scratch_for_shape(&[batch, columns], stack.output_dtype)?;

        let row_positions = stack.row_positions.as_ref().map(|positions| &positions.indices);
        let stack_rows: u32 = stack.parts.iter().map(|m| m.decompress().rows()).sum();
        // Each part only writes the ids that fall in its rows; the last part also zero-fills ids past the stack.
        let mut first_row = 0;
        for part in &stack.parts {
            let ids = StackIds {
                indices,
                row_positions,
                stack_rows,
                first_row,
            };
            part.decompress().gather_rows(ids).encode_expr(&mut out, command_buffer)?;
            first_row += part.decompress().rows();
        }

        Ok(Embedding {
            data: out,
            model_dim: stack.decompress().columns(),
            len: batch,
        })
    }
}

impl<B: Backend, Ids, Out> Encode<B, Out>
    for RowGatherExpr<
        '_,
        DecompressExpr<'_, DynQuantMatrix<B::GlobalGpuBuffer, RowGatherExec<B>>>,
        StackIds<'_, Ids, B::GlobalGpuBuffer>,
    >
where
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();

    fn encode_expr(
        self,
        out: Out,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGatherExpr {
            weights: &DecompressExpr(part),
            indices: ids,
        } = self;

        match part {
            DynQuantMatrix::FullPrecision(weights) => weights.gather_rows(ids).encode_expr(out, command_buffer),
            DynQuantMatrix::Affine(weights) => weights.decompress().gather_rows(ids).encode_expr(out, command_buffer),
            DynQuantMatrix::Lattice(weights) => weights.decompress().gather_rows(ids).encode_expr(out, command_buffer),
            // TODO: return `Unsupported` once `Encode` has an error type for it.
            DynQuantMatrix::Trellis(_) => unimplemented!("no lookup kernel reads trellis codes"),
        }
    }
}

impl<B: Backend, Ids, Out> Encode<B, Out>
    for RowGatherExpr<'_, FullPrecision<B::GlobalGpuBuffer, RowGatherExec<B>>, StackIds<'_, Ids, B::GlobalGpuBuffer>>
where
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();

    fn encode_expr(
        self,
        out: Out,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGatherExpr {
            weights,
            indices,
        } = self;

        let none = None::<&B::GlobalGpuBuffer>;
        weights.kernel.0.encode(
            indices.indices,
            indices.row_positions,
            &weights.data,
            none,
            none,
            none,
            none,
            none,
            none,
            none,
            out,
            (indices.indices.size() / size_of::<u32>()) as u32,
            weights.rows,
            indices.first_row,
            indices.stack_rows,
            weights.columns,
            1.0,
            command_buffer,
        );
        Ok(())
    }
}

impl<B: Backend, Ids, Out> Encode<B, Out>
    for RowGatherExpr<
        '_,
        DecompressExpr<'_, Affine<B::GlobalGpuBuffer, RowGatherExec<B>>>,
        StackIds<'_, Ids, B::GlobalGpuBuffer>,
    >
where
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();

    fn encode_expr(
        self,
        out: Out,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGatherExpr {
            weights: &DecompressExpr(weights),
            indices,
        } = self;

        let (zero_points, biases) = match &weights.correction {
            Correction::Symmetric => (None, None),
            Correction::ZeroPoints(zero_points) => (Some(zero_points), None),
            Correction::Biases(biases) => (None, Some(biases)),
        };
        let none = None::<&B::GlobalGpuBuffer>;
        weights.kernel.0.encode(
            indices.indices,
            indices.row_positions,
            &weights.codes,
            Some(&weights.scales),
            zero_points,
            biases,
            weights.rotation.as_ref().map(|rotation| &rotation.signs),
            none,
            none,
            none,
            out,
            (indices.indices.size() / size_of::<u32>()) as u32,
            weights.rows,
            indices.first_row,
            indices.stack_rows,
            weights.columns,
            1.0,
            command_buffer,
        );
        Ok(())
    }
}

impl<B: Backend, Ids, Out> Encode<B, Out>
    for RowGatherExpr<
        '_,
        DecompressExpr<'_, Lattice<B::GlobalGpuBuffer, RowGatherExec<B>>>,
        StackIds<'_, Ids, B::GlobalGpuBuffer>,
    >
where
    Ids: BufferRef<B>,
    Out: BufferMut<B>,
{
    type Output = ();

    fn encode_expr(
        self,
        out: Out,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error> {
        let RowGatherExpr {
            weights: &DecompressExpr(weights),
            indices,
        } = self;

        let none = None::<&B::GlobalGpuBuffer>;
        weights.kernel.0.encode(
            indices.indices,
            indices.row_positions,
            &weights.codes,
            Some(&weights.row_scales),
            none,
            none,
            weights.rotation.as_ref().map(|rotation| &rotation.signs),
            Some(&weights.ladder_indices),
            Some(&weights.ladder),
            Some(&weights.codebook),
            out,
            (indices.indices.size() / size_of::<u32>()) as u32,
            weights.rows,
            indices.first_row,
            indices.stack_rows,
            weights.columns,
            1.0,
            command_buffer,
        );
        Ok(())
    }
}
