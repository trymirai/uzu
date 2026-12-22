#include "../common/dsl.h"
#include "head_state.h"

// Runs a sequence of tokens through the state of every head, or with `accepts` only the rows of a verified draft tree
// that were accepted, whose outputs are already known.
PUBLIC KERNEL(GatedDeltaProductScan)(
    const device bfloat* projected,
    const device float* a_log,
    const device float* dt_bias,
    device float* state,
    device float* output OPTIONAL(!accepts),
    const device uint* accepted OPTIONAL(accepts),
    constant uint& num_heads,
    constant uint& row_stride,
    constant uint& token_count,
    const uint steps SPECIALIZE,
    const bool accepts SPECIALIZE,
    const uint head GROUPS(num_heads),
    const uint lane THREADS(METAL_SIMD_SIZE),
    const uint row_group THREADS(VALUE_HEAD_DIM / ROWS_PER_SIMDGROUP)
) {
  HeadState h = HeadState::load(state, a_log, dt_bias, num_heads, steps, head, row_group, lane);
  for (uint token = 0; token < token_count; ++token) {
    const device bfloat* row = projected + size_t(accepts ? accepted[token] : token) * row_stride;
    h.advance(row);
    if (!accepts) {
      const float4 result = h.read(row);
      if (lane == 0) {
        *reinterpret_cast<device float4*>(
            output + (size_t(token) * num_heads + head) * VALUE_HEAD_DIM + row_group * ROWS_PER_SIMDGROUP
        ) = result;
      }
    }
  }
  h.store(state);
}
