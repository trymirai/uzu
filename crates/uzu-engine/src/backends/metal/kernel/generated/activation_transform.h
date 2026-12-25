// Auto-generated from gpu_types/activation_transform - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::activation_transform {
enum class ActivationTransformOp : uint32_t {
  InputRht = 0,
  OutputRht = 1,
  Quantize = 2,
  QuantizeWithGroupSums = 3,
  PackHalf = 4,
  PairRows = 5,
};

static constant constexpr uint32_t PAIRED_ROWS_SUM_COLUMNS = 512;
} // namespace uzu::activation_transform
