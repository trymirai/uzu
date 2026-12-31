// Auto-generated from gpu_types/trellis_joined - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::trellis_joined {
// Odd multipliers of the eight quartets in a pair of rows.
static constant constexpr uint32_t FIRST[8] =
    {3458222287, 1691477693, 756931703, 2327636041, 1459520229, 3046148031, 715704945, 3163836113};

static constant constexpr uint32_t SECOND[8] =
    {1394493306, 3666792030, 1061576418, 245113670, 2523816058, 1078384018, 610880898, 2809022570};
} // namespace uzu::trellis_joined
