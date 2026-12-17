#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

PUBLIC KERNEL(GatedResidualExpand)(
    const device bfloat* input,
    device bfloat* output,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    constant uint& batch_dim,
    const uint position AXIS(batch_dim * stream_count * model_dim, 256)
) {
  const uint row = position / (stream_count * model_dim);
  const uint channel = position % model_dim;
  output[position] = input[size_t(row) * model_dim + channel];
}
