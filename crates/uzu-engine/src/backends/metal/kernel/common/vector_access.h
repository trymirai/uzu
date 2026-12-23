#pragma once

#include <metal_stdlib>

#include "defines.h"

using namespace metal;

template <typename T>
static METAL_FUNC vec<T, 4> load_vec4(const device T* source) {
  return *reinterpret_cast<const device packed_vec<T, 4>*>(source);
}

template <typename T>
static METAL_FUNC vec<T, 4> load_vec4(const threadgroup T* source) {
  return *reinterpret_cast<const threadgroup packed_vec<T, 4>*>(source);
}

template <typename T, typename SourceT>
static METAL_FUNC void store_vec4(device T* destination, const vec<SourceT, 4> source) {
  *reinterpret_cast<device packed_vec<T, 4>*>(destination) = vec<T, 4>(source);
}
