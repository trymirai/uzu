//! Components of an LLM.
//!
//! In general, for each operation in an LLM there is a "claim trait", an "expression struct" and an
//! "execution struct" (e.g., [`RowGatherClaim`], [`RowGather`] and [`RowGatherExec`]). The trait
//! is a *claim* that an operation makes sense for a given type. The trait also provides a method
//! to construct the associated expression struct. The trait itself does not have to provide an
//! implementation/proof. Instead, that is provided by an impl of [`Encode`] for the relevant
//! expression structs.
//!
//! Essentially, the idea is that you can scaffold declaratively what operations should be done
//! in what order (chaining expression structs to express fusing, for instance) and calling
//! [`Encode::encode_expr`] when the expression should be realized on the GPU. Then, most of the
//! actual implementation is a matter of filling in the missing [`Encode`] impls. This makes it so
//! that **we never have to implement functionality that we never hit in practice** (e.g., we don't
//! need to implement unfused versions of an operation we always fuse, we don't need to implement ngrams
//! for block attention residuals, etc.).
//!
//! Expressions form a tree, and leaves are always concrete structs (either weights or values).
//!
//! Components should be encapsulated properly. This means that there should be no design decision
//! that is answered by "because the caller expects XYZ". Decisions should be justified at a relatively
//! high level of abstraction.
//!
//! [`RowGather`]: weights::row_gather::RowGather
//! [`RowGatherClaim`]: weights::row_gather::RowGatherClaim
//! [`RowGatherExec`]: weights::row_gather::RowGatherExec

use crate::backends::{Backend, common::Encoder};

pub mod weights;

pub mod embedding;
pub mod mixer;
pub mod mlp;
pub mod residual;

/// Kernel slot of a leaf whose operation is realized by an ancestor's or a descendant's fused kernel instead of its own.
// TODO: list a few examples
pub struct Fused;

#[ambassador::delegatable_trait]
#[diagnostic::on_unimplemented(message = "no executor computes `{Self}` into `{Dest}`")]
pub trait Encode<B: Backend, Dest = Fresh> {
    type Output;

    // TODO: This should just be `encode`, but calling it as a method when it is not implemented
    // makes Rust suggest every single kernel. I would like for the kernels to use a different name.
    // Maybe just `encode_kernel` or `Kernel::encode`.
    fn encode_expr(
        self,
        dest: Dest,
        command_buffer: &mut Encoder<B>,
    ) -> Result<Self::Output, B::Error>;
}

/// Indicates that an [`Encode`] implementation is expected to allocate a new buffer to return its result.
pub struct Fresh;

/// Convenience method for calling [`Encode::encode_expr`] and getting a clear error if it's not
/// implemented. The problem is that this loses the "back link", meaning that you can't do a "go to
/// references" to see where an implementation is called.
pub fn encode<B, E, Dest>(
    expr: E,
    dest: Dest,
    command_buffer: &mut Encoder<B>,
) -> Result<E::Output, B::Error>
where
    B: Backend,
    E: Encode<B, Dest>,
{
    expr.encode_expr(dest, command_buffer)
}
