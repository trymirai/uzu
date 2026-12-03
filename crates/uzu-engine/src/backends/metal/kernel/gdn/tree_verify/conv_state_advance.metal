#include <metal_stdlib>
#include "../../common/defines.h"
#include "../../common/dsl.h"
#include "../../generated/gdn_conv.h"

using namespace metal;

using uzu::gdn_conv::CONV_STATE_TAPS;

template <typename T>
VARIANTS(T, bfloat)
PUBLIC KERNEL(ConvStateAdvance)(
    device const T* in_proj,
    device const uint* accepted_indices,
    device float* conv_state,
    constant const uint& accepted_len,
    constant const uint& total_proj_dim,
    constant const uint& conv_dim,
    const uint channel AXIS(conv_dim, 256)
) {
  float old_state[CONV_STATE_TAPS];
  METAL_PRAGMA_UNROLL
  for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
    old_state[tap] = conv_state[channel * CONV_STATE_TAPS + tap];
  }
  for (uint tap = 0; tap < CONV_STATE_TAPS; ++tap) {
    const uint position = accepted_len + tap;
    conv_state[channel * CONV_STATE_TAPS + tap] =
        position < CONV_STATE_TAPS
            ? old_state[position]
            : float(in_proj[accepted_indices[position - CONV_STATE_TAPS] * total_proj_dim + channel]);
  }
}
