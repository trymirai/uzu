use criterion::Bencher;

use crate::{backends::common::Backend, tests::measurement::iter_encode_batches};

pub fn iter_encode_loop<B: Backend, F>(
    context: &B::Context,
    bencher: &mut Bencher,
    encode: F,
) where
    F: FnMut(&mut B::Encoder),
{
    iter_encode_loop_named::<B, _>(context, bencher, "unnamed_benchmark", encode);
}

pub fn iter_encode_loop_named<B: Backend, F>(
    context: &B::Context,
    bencher: &mut Bencher,
    benchmark_path: &str,
    encode: F,
) where
    F: FnMut(&mut B::Encoder),
{
    iter_encode_batches::<B>(context, None, bencher, benchmark_path, usize::MAX, encode);
}
