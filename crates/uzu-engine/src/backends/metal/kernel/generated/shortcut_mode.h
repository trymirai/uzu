// Auto-generated from gpu_types/shortcut_mode - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::shortcut_mode {
enum class ShortcutMode : uint32_t {
  None = 0,
  Copy = 1,
  AddBeforeNorm = 2,
  AddAfterNorm = 3,
};
} // namespace uzu::shortcut_mode
