#pragma once
#include <metal_stdlib>

// Apple GPU NAX (MXU) single-instruction matrix multiply-accumulate intrinsics.
// Every specialization lowers to one native hardware instruction with no extra compiler conversions.
//
// Supported since M5 / Apple10:
// - fgemm16x16x16: {F16, BF16, F32} x {F16, BF16, F32} -> F32 (F32 inputs truncate to TF32 toward zero)
// - igemm16x16x16: {i8, u8} x {i8, u8} -> I32 (signed I32 accumulator, optional Saturate)
//
// Supported since M6 / Apple11:
// - fgemm8x16x16, fgemm16x8x16: narrow float tiles at 2x issue rate
// - igemm8x16x16, igemm16x8x16: narrow integer tiles at 2x issue rate
// - igemm16x16x16_fp, igemm8x16x16_fp, igemm16x8x16_fp: fused I32 -> F32 conversion on output
//   (input c is still signed I32; optional Saturate clamps I32 before conversion)

using I32x8 = int __attribute__((ext_vector_type(8)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using F16x8 = half __attribute__((ext_vector_type(8)));
using F16x4 = half __attribute__((ext_vector_type(4)));
using BF16x8 = bfloat __attribute__((ext_vector_type(8)));
using BF16x4 = bfloat __attribute__((ext_vector_type(4)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using F32x4 = float __attribute__((ext_vector_type(4)));

template <typename T>
constant constexpr bool is_nax_float_v8 =
    metal::is_same_v<T, F16x8> || metal::is_same_v<T, BF16x8> || metal::is_same_v<T, F32x8>;

template <typename T>
constant constexpr bool is_nax_float_v4 =
    metal::is_same_v<T, F16x4> || metal::is_same_v<T, BF16x4> || metal::is_same_v<T, F32x4>;

static inline metal::ushort2 nax_16x16x16_element_coordinates(metal::ushort lane, metal::ushort element) {
  return metal::ushort2(
      ((lane & 16) >> 2) + ((lane >> 1) & 3) + (element / 4) * 8,
      (lane & 8) + (lane & 1) * 4 + element % 4
  );
}

static inline metal::ushort2 nax_16x16x16_lane_element(metal::ushort row, metal::ushort col) {
  return metal::ushort2(
      ((row & 4) << 2) | (col & 8) | ((row & 3) << 1) | ((col >> 2) & 1),
      ((row & 8) >> 1) | (col & 3)
  );
}

static inline metal::ushort2 nax_8x16x16_element_coordinates(metal::ushort lane, metal::ushort element) {
  return metal::ushort2(((lane & 16) >> 2) + ((lane >> 1) & 3), (lane & 8) + (lane & 1) * 4 + element);
}

static inline metal::ushort2 nax_8x16x16_lane_element(metal::ushort row, metal::ushort col) {
  return metal::ushort2(((row & 4) << 2) | (col & 8) | ((row & 3) << 1) | ((col >> 2) & 1), col & 3);
}

static inline metal::ushort2 nax_16x8x16_element_coordinates(metal::ushort lane, metal::ushort element) {
  return metal::ushort2((lane & 8) + ((lane & 16) >> 2) + ((lane >> 1) & 3), (lane & 1) * 4 + element);
}

static inline metal::ushort2 nax_16x8x16_lane_element(metal::ushort row, metal::ushort col) {
  return metal::ushort2(((row & 4) << 2) | (row & 8) | ((row & 3) << 1) | ((col >> 2) & 1), col & 3);
}

template <
    bool TransposeA = false,
    bool TransposeB = true,
    typename A,
    typename B,
    metal::enable_if_t<is_nax_float_v8<A> && is_nax_float_v8<B>, int> = 0>
F32x8 fgemm16x16x16(A a, B b, F32x8 c) __attribute__((convergent, const));

template <
    bool TransposeA = false,
    bool TransposeB = true,
    typename A,
    typename B,
    metal::enable_if_t<is_nax_float_v4<A> && is_nax_float_v8<B>, int> = 0>
F32x4 fgemm8x16x16(A a, B b, F32x4 c) __attribute__((convergent, const));

template <
    bool TransposeA = false,
    bool TransposeB = true,
    typename A,
    typename B,
    metal::enable_if_t<is_nax_float_v8<A> && is_nax_float_v4<B>, int> = 0>
F32x4 fgemm16x8x16(A a, B b, F32x4 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
I32x8 igemm16x16x16(metal::uint2 a, metal::uint2 b, I32x8 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
F32x8 igemm16x16x16_fp(metal::uint2 a, metal::uint2 b, I32x8 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
I32x4 igemm8x16x16(uint a, metal::uint2 b, I32x4 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
F32x4 igemm8x16x16_fp(uint a, metal::uint2 b, I32x4 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
I32x4 igemm16x8x16(metal::uint2 a, uint b, I32x4 c) __attribute__((convergent, const));

template <
    bool SignedA = true,
    bool SignedB = true,
    bool TransposeA = false,
    bool TransposeB = true,
    bool Saturate = false>
F32x4 igemm16x8x16_fp(metal::uint2 a, uint b, I32x4 c) __attribute__((convergent, const));
