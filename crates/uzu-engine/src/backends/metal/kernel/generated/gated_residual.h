// Auto-generated from gpu_types/gated_residual - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::gated_residual {
typedef struct {
  const device float* _Nonnull norm_scales;
  const device bfloat* _Nonnull down_weights;
  const device bfloat* _Nonnull up_weights;
  const device bfloat* _Nullable injection_weights;
  const device int32_t* _Nullable mix_rht_signs;
} GatedResidualReadWeights;

enum class GatedResidualMatmul : uint32_t {
  Simd = 0,
  Mxu16x16x16 = 1,
  Mxu8x16x16 = 2,
};
} // namespace uzu::gated_residual
