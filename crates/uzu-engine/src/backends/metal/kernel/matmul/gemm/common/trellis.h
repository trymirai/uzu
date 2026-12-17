#pragma once

#include "../../../generated/trellis_open.h"
#include "../../../common/trellis_tail_biting.h"
#include "quantized/trellis_open.h"

namespace uzu::gemm::trellis {

using uzu::trellis_open::OpenTrellisCodebook;
using uzu::trellis_tail_biting::TailBitingParams;

UZU_CONST uint K_STEP = 64;

template <bool TAIL_BITING>
struct Decoder {
  UZU_CONST uint COLUMNS = TAIL_BITING ? 4 : open::LANE_COLUMNS;
  using Window = conditional_t<TAIL_BITING, float4, uint4>;
  using Stage = conditional_t<TAIL_BITING, float, half>;

  const device uint8_t* codes;
  const device uint8_t* row_scales;
  const constant TailBitingParams* tail;
  open::Layout layout;
  uint coarse_bits;
  uint fine_bits;
  uint k;

  METAL_FUNC const device uint* tile(uint row, uint column) const {
    const uint words = 2 * coarse_bits + 8 * fine_bits;
    const uint tile = (row / 16 * (k / 16) + column / 16) * words;
    return reinterpret_cast<const device uint*>(codes) + tile;
  }

  template <bool SCALE = true>
  METAL_FUNC Window load(uint row, uint column) const {
    if constexpr (TAIL_BITING) {
#pragma clang fp reassociate(off)
      const uint step = row % 16 * 4 + column % 16 / 4;
      const uint packed = uzu::trellis_tail_biting::levels(tile(row, column), step, coarse_bits, fine_bits);
      const float4 centered = float4(as_type<uchar4>(packed)) - tail->center;
      if constexpr (SCALE) {
        const float scale = reinterpret_cast<const device half*>(row_scales)[row];
        return centered * tail->code_scale * scale;
      } else {
        return centered;
      }
    } else {
      return open::decode_biased_weight_quad(layout, codes, row * open::row_bytes(layout, k), column, k);
    }
  }

  template <bool CENTER>
  static METAL_FUNC float4 quad(Window window, uint index) {
    if constexpr (TAIL_BITING) {
      return window;
    } else {
      return float4(as_type<uchar4>(window[index])) - (CENTER ? float(open::WEIGHT_BIAS) : 0.0f);
    }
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
