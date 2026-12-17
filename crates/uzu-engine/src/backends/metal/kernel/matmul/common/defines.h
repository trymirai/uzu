#pragma once

#include "../../common/defines.h"
#include <metal_stdlib>

using namespace metal;

namespace uzu {
namespace matmul {

template <typename T>
struct PointerElementTypeImpl {
  using type = T;
};

template <typename T>
struct PointerElementTypeImpl<device T*> {
  using type = T;
};

template <typename T>
struct PointerElementTypeImpl<const device T*> {
  using type = T;
};

template <typename T>
struct PointerElementTypeImpl<threadgroup T*> {
  using type = T;
};

template <typename T>
using PointerElementType = typename PointerElementTypeImpl<T>::type;

} // namespace matmul
} // namespace uzu
