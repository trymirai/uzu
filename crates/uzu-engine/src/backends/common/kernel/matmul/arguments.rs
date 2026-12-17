use super::{MatmulOutput, matmul_a::MatmulA, matmul_b::MatmulB};
use crate::backends::common::{Backend, BufferMut, BufferRef};

pub struct MatmulArguments<'d, B: Backend, TA: BufferRef<B>, TB: BufferRef<B>, TD: BufferMut<B>, TI: BufferRef<B>> {
    pub a: MatmulA<TA>,
    pub b: MatmulB<B, TB>,
    pub b_leading_dimension: Option<u32>,
    pub b_transpose: bool,
    pub output: MatmulOutput<'d, B, TD>,
    pub gather: Option<MatmulGather<TI>>,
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
