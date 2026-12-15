#pragma once

#include <metal_stdlib>

#include "../../../common/integral_constant.h"
#include "../../../common/nax.h"
#include "../../../common/thread_context.h"

#include "../defines.h"
#include "../loader.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

namespace uzu {
namespace matmul {

UZU_CONST ushort MXU_MMA_ROWS = 16;
UZU_CONST ushort MXU_MMA_COLS = 16;

// RELAXED=false uses the strict MPP layout; it currently performs about the same as simdgroup.
// NARROW (Apple11+, int8 operands only) uses the 8x16x16 tile: 8-row fragments, products on the nax.h intrinsics.
template <bool RELAXED = true, bool NARROW = false>
struct MxuFragmentOps {
  using MatmulMode = mpp::tensor_ops::matmul2d_descriptor::mode;

#include "layout.h"
#include "cooperative_vectors.h"
#include "fragment_matmul.h"
};

using MxuStrictFragmentOps = MxuFragmentOps<false>;

} // namespace matmul
} // namespace uzu
