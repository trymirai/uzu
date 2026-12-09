#pragma once

#include "../../activation/activations.h"
#include "../../common/defines.h"

template <typename Weights, uint TAPS, uint CHANNELS>
METAL_FUNC float causal_conv_silu(
    Weights weights,
    float bias,
    const thread float (&window)[TAPS][CHANNELS],
    uint channel
) {
  float sum = bias;
  METAL_PRAGMA_UNROLL
  for (uint tap = 0; tap < TAPS; ++tap) {
    sum = fma(weights[tap], window[tap][channel], sum);
  }
  return activate_silu(sum);
}
