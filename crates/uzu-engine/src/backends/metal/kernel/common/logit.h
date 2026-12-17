#pragma once

#include <metal_stdlib>

#include "defines.h"

using namespace metal;

struct Logit {
  float value;
  uint32_t index;

  static const constant Logit LOWEST;

  template <typename T>
  static inline Logit load(const device T* logits, uint32_t index) {
    return {.value = float(logits[index]), .index = index};
  }

  inline bool operator>(Logit rhs) const { return value > rhs.value || (value == rhs.value && index < rhs.index); }
};

constexpr constant Logit
    Logit::LOWEST{.value = -numeric_limits<float>::infinity(), .index = numeric_limits<uint32_t>::max()};

struct SimdReduceMaxLogit {
  using value_type = Logit;
  static constant constexpr Logit identity = Logit::LOWEST;

  static Logit simd_reduce(Logit x) {
    const float value = simd_max(x.value);
    return {.value = value, .index = simd_min(x.value == value ? x.index : Logit::LOWEST.index)};
  }
};
