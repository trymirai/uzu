#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

constant uint ELEMENTS_PER_THREAD = 4;

REQUIRE(model_dim % ELEMENTS_PER_THREAD == 0)
PUBLIC KERNEL(GatedResidualWrite)(
    device bfloat* stream,
    const device float* write_gates,
    const device bfloat* update,
    const uint model_dim SPECIALIZE,
    const uint stream_count SPECIALIZE,
    constant uint& batch_dim,
    const uint position AXIS(batch_dim * stream_count * (model_dim / ELEMENTS_PER_THREAD), 256)
) {
  const uint vec_dim = model_dim / ELEMENTS_PER_THREAD;
  const uint row_stream = position / vec_dim;
  const uint row = row_stream / stream_count;
  const uint offset = (position % vec_dim) * ELEMENTS_PER_THREAD;
  const float gate = write_gates[row_stream];
  device bfloat4* dst = reinterpret_cast<device bfloat4*>(stream + size_t(row_stream) * model_dim + offset);
  const float4 cur = float4(*dst);
  const float4 upd = float4(*reinterpret_cast<const device bfloat4*>(update + size_t(row) * model_dim + offset));
  *dst = bfloat4(fma(gate, upd, cur));
}
