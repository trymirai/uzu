use super::{MatmulOutput, d_ops::MatmulDOps, matmul_a::MatmulA, matmul_b::MatmulB};
use crate::backends::common::{Backend, BufferMut, BufferRef};

pub struct MatmulArguments<
    'd,
    B: Backend,
    TA: BufferRef<Backend = B>,
    TB: BufferRef<Backend = B>,
    TD: BufferMut<Backend = B>,
    TI: BufferRef<Backend = B>,
> {
    pub a: MatmulA<TA>,
    pub b: MatmulB<TB>,
    pub b_leading_dimension: Option<u32>,
    pub b_transpose: bool,
    pub output: MatmulOutput<'d, B, TD>,
    pub gather: Option<MatmulGather<TI>>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// Fused reader projection and stream mix. `n` describes the up projection; the result is the mixed output.
pub struct MhcReaderUpMixArguments<
    'd,
    B: Backend,
    TA: BufferRef<Backend = B>,
    TB: BufferRef<Backend = B>,
    TS: BufferRef<Backend = B>,
    TR: BufferRef<Backend = B>,
> {
    pub a: MatmulA<TA>,
    pub b: MatmulB<TB>,
    pub d_ops: MatmulDOps<'d, B>,
    pub normalized_streams: TS,
    pub mix_rht_factors: Option<TR>,
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

#[derive(Clone, Copy)]
pub struct MatmulGather<TI> {
    pub indices: TI,
    pub first_row: u32,
    pub row_count: u32,
}
