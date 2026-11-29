#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

#define BLOCK_SIZE 1024

template <typename SourceT, typename OutputT>
VARIANTS(SourceT, float, half, bfloat)
VARIANTS(OutputT, float, half, bfloat)
PUBLIC KERNEL(AttnResRead)(
    const device SourceT* sources,
    const device float* queries,
    device OutputT* output,
    constant uint& source_row_count,
    constant uint& row_offset,
    constant uint& row_count,
    constant uint& source_count,
    constant uint& model_dim,
    constant float& epsilon,
    const uint query_count SPECIALIZE,
    const uint row GROUPS(row_count),
    const uint thread_in_row THREADS(BLOCK_SIZE)
) {
  // TODO
}

template <typename ReadT, typename T>
VARIANTS(ReadT, float, half, bfloat)
VARIANTS(T, float, half, bfloat)
PUBLIC KERNEL(AttnResMessageGate)(
    const device ReadT* input,
    const device ReadT* message,
    const device T* input_low_rank,
    const device T* message_low_rank,
    const device float* forget_gain,
    device T* output,
    constant uint& row_count,
    constant uint& model_dim,
    constant uint& rank,
    constant uint& input_low_rank_stride,
    const uint position AXIS(row_count * model_dim, 256)
) {
  // TODO
}
