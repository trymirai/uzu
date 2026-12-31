#pragma once

#include "../../../generated/trellis_open.h"
#include "../../../common/trellis_joined.h"
#include "../../../generated/trellis_tail_biting.h"
#include "quantized/trellis_open.h"

namespace uzu::gemm::trellis {

using uzu::trellis_open::OpenTrellisCodebook;

UZU_CONST uint K_STEP = 64;

struct Decoder {
  UZU_CONST uint COLUMNS = open::LANE_COLUMNS;

  const device uint8_t* codes;
  open::Layout layout;
  uint k;

  METAL_FUNC uint4 load(uint row, uint column) const {
    return open::decode_biased_weight_quad(layout, codes, row * open::row_bytes(layout, k), column, k);
  }

  template <bool CENTER>
  static METAL_FUNC float4 quad(uint4 window, uint index) {
    return float4(as_type<uchar4>(window[index])) - (CENTER ? float(open::WEIGHT_BIAS) : 0.0f);
  }
};

template <bool TAIL_BITING>
struct Epilogue {
  using Sum = conditional_t<TAIL_BITING, float, int>;
  const constant OpenTrellisCodebook* codebook;
  const device float4* group_sums;
  const device float* activation_scales;
  const device uint8_t* row_scales;

  template <bool BIASED>
  METAL_FUNC float finish(Sum sum, uint token, uint row) const {
    if constexpr (TAIL_BITING) {
      return sum;
    } else {
      const float4 groups = group_sums[token];
      if constexpr (BIASED) {
        sum -= int(open::WEIGHT_BIAS) * int(groups.x + groups.y + groups.z + groups.w);
      }
      const float4 offsets(codebook->offsets[0], codebook->offsets[1], codebook->offsets[2], codebook->offsets[3]);
      const float value = float(sum) * codebook->scale + dot(groups, offsets);
      return value * reinterpret_cast<const device float*>(row_scales)[row] * activation_scales[token];
    }
  }
};

} // namespace uzu::gemm::trellis
