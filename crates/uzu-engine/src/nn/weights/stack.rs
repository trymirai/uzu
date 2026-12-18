use crate::{
    backends::{
        Backend,
        common::{BufferMut, BufferRef, HasBackend, kernel::InputEmbeddingLookupKernel},
    },
    data_type::DataType,
    nn::{
        Encode,
        algebra::{Matrix, OrIdentity, Product},
        row_gather::{RowGather, RowGatherExec},
        vectors::{Shape, Vectors},
        weights::{
            FullPrecision,
            quant::{Affine, Correction, Hadamard, Lattice},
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
/// ### stored in part 0
/// ... stored in part 1
///
/// row map = [3, 0, 4, 5, 1, 6, 2, 7]    (reference row -> stacked row)
///
///
/// ref 4 -> stacked 1 -> part 0, part row 1 - 0 = 1
/// ref 5 -> stacked 6 -> part 1, part row 6 - 3 = 3
/// ```
///
/// The actual weights stored are the stacked ones.
pub struct Stack<PartW: HasBackend, RowPositions = PartW::GlobalGpuBuffer> {
    // TODO: The convention is that each stack part has weights encoded with
    // different parameters (because it would be stupid to store the same kind
    // of thing twice), but this is not enforced anywhere yet.
    pub(in crate::nn) parts: Box<[PartW]>,

    /// Mapping from reference rows to stacked rows.
    pub(in crate::nn) row_positions: Option<RowPositions>,

    // TODO: Arguably, this should be an encode-time parameter. The problem
    // really is that we need to specialize the kernel when compiling it. So
    // semantically it should be encode-time, but "imperatively" we want to have
    // it at load-time. Matmul has something similar, and the way that works is
    // with an interior-mutability cache that compiles dynamically.
    //
    // My ideal solution would be to do a dry run or something like that to find out
    // exactly what we will need and store exactly that.
    pub(in crate::nn) output_dtype: DataType,
}

impl<PartW: HasBackend + Vectors, RowPositions> Vectors for Stack<PartW, RowPositions> {
    fn shape(&self) -> Shape {
        let len = self.parts.iter().map(|part| part.len()).sum();
        let width = self.parts[0].width();

        // Paranoid check
        if cfg!(debug_assertions) {
            for part in &self.parts[1..] {
                assert_eq!(part.width(), width)
            }
        }

        Shape {
            len,
            width,
        }
    }
}

impl<PartW: HasBackend + Matrix, RowPositions> Matrix for Stack<PartW, RowPositions> {}

pub struct StackIndices<'a, B: HasBackend, Ids> {
    pub(in crate::nn) row_positions: Option<&'a B::GlobalGpuBuffer>,
    pub(in crate::nn) indices: Ids,

    /// The first stack index that we care about. This, plus the number of rows
    /// in the part matrix, gives the range that this stack part owns.
    pub(in crate::nn) first_stack_row: u32,

    /// Number of rows in the stack. This is to check for out-of-bounds.
    // TODO: I feel like this should not be a thing. We should never pass oob indices, right???
    pub(in crate::nn) stack_rows: u32,
}

impl<B, Ids, Out> Encode<B, RowGatherExec<B>, Out> for RowGather<&FullPrecision<B>, StackIndices<'_, B, Ids>>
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
            weights,
            indices,
        } = self;

        let none = None::<&B::GlobalGpuBuffer>;
        kernel.0.encode(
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
            weights.rows(),
            indices.first_stack_row,
            indices.stack_rows,
            weights.columns(),
            1.0,
            command_buffer,
        );
        Ok(())
    }
}

impl<B, Ids, Out> Encode<B, RowGatherExec<B>, Out>
    for RowGather<&Product<Affine<B>, OrIdentity<Hadamard<B>>>, StackIndices<'_, B, Ids>>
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
            weights,
            indices,
        } = self;

        let (weights, rotation) = weights.split();
        let rotation = rotation.as_non_id();

        let (zero_points, biases) = match &weights.correction {
            Correction::Symmetric => (None, None),
            Correction::ZeroPoints(zero_points) => (Some(zero_points), None),
            Correction::Biases(biases) => (None, Some(biases)),
        };
        let none = None::<&B::GlobalGpuBuffer>;
        kernel.0.encode(
            indices.indices,
            indices.row_positions,
            &weights.codes,
            Some(&weights.scales),
            zero_points,
            biases,
            rotation.map(|rotation| &rotation.signs),
            none,
            none,
            none,
            out,
            (indices.indices.size() / size_of::<u32>()) as u32,
            weights.rows(),
            indices.first_stack_row,
            indices.stack_rows,
            weights.width(),
            1.0,
            command_buffer,
        );
        Ok(())
    }
}

// TODO: use rotation aliases here?
impl<B, Ids, Out> Encode<B, RowGatherExec<B>, Out>
    for RowGather<&Product<Lattice<B>, OrIdentity<Hadamard<B>>>, StackIndices<'_, B, Ids>>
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
            weights,
            indices,
        } = self;

        let (weights, rotation) = weights.split();
        let rotation = rotation.as_non_id();

        let none = None::<&B::GlobalGpuBuffer>;
        kernel.0.encode(
            indices.indices,
            indices.row_positions,
            &weights.codes,
            Some(&weights.row_scales),
            none,
            none,
            rotation.map(|rotation| &rotation.signs),
            Some(&weights.ladder_indices),
            Some(&weights.ladder),
            Some(&weights.codebook),
            out,
            (indices.indices.size() / size_of::<u32>()) as u32,
            weights.rows(),
            indices.first_stack_row,
            indices.stack_rows,
            weights.columns(),
            1.0,
            command_buffer,
        );
        Ok(())
    }
}
