#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

PUBLIC KERNEL(WideResidualExpand)(
    const device bfloat* input,
    device float* stream,
    constant uint& model_dim,
    constant uint& stream_count,
    constant uint& batch_dim,
    const uint channel AXIS(model_dim, 256),
    const uint row_stream AXIS(batch_dim * stream_count, 1)
) {
  stream[size_t(row_stream) * model_dim + channel] = float(input[size_t(row_stream / stream_count) * model_dim + channel]);
}
