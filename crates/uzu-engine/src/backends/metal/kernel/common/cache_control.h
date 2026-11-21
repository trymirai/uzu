#pragma once
#include <metal_stdlib>

// Apple GPU per-load / per-store device cache-control intrinsics.
// Supports arithmetic scalars and vectors up to 16 bytes; each call lowers to one native load/store.
//
// Supported since M3 / Apple9 (AGX3):
// - Cached (0): normal L1 + L2 + SLC caching
// - BypassL1 (1): bypass L1, cache in L2 + SLC
// - BypassL1L2 (3): bypass L1 and GPU L2; still hits SoC SLC
//
// Fallback on M1-M2 / Apple7-8 (AGX2):
// - Cached: ordinary load/store
// - BypassL1, BypassL1L2: __builtin_nontemporal_load / __builtin_nontemporal_store
//
// LSU coalescing & usage guidelines (measured on M5 Max):
// - Coalescing and fill granularity is 64 B across L1, L2, SLC, and DRAM; every touched 64 B sector
//   is fetched in full.
// - Use BypassL1L2 for cold streaming reads/writes that consume >=64 B contiguous per stream/row:
//   avoids evicting hot activations/scratch from L1/L2, avoids strided L1 fill/evict stalls, and
//   still hits SLC when the working set fits.
// - Do not use BypassL1L2 on sub-64B strided accesses reused across steps (causes 2-4x 64 B sector
//   amplification without L2 to absorb the rest of the sector) or on L1/L2-hot data (pays SLC latency
//   instead of hitting L1/L2). Use Cached for L1-reused data, or BypassL1 when L2 should coalesce
//   sub-64B steps or hold cross-core shared data without polluting L1.

enum class CachePolicy : metal::ushort { Cached = 0, BypassL1 = 1, BypassL1L2 = 3 };

template <typename T>
constant constexpr bool is_cache_control_v =
    metal::is_arithmetic_v<T> && !metal::is_same_v<T, bool> && !metal::is_volatile_v<T>;

template <typename T, int N>
constant constexpr bool is_cache_control_v<T __attribute__((ext_vector_type(N)))> =
    is_cache_control_v<T> && (N == 2 || N == 3 || N == 4 || N == 8 || N == 16) && sizeof(T) * N <= 16;

constant constexpr int MTL_GPU_FAMILY_APPLE9 = 1009;

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
T load_cache_control_agx3(const device T* p) __attribute__((pure));

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
static inline T load_cache_control_agx2(const device T* p) {
  if constexpr (Policy == CachePolicy::Cached) {
    return *p;
  } else {
    return __builtin_nontemporal_load(p);
  }
}

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
static inline T load_cache_control(const device T* p) {
  if (__metal_supports_family(MTL_GPU_FAMILY_APPLE9)) {
    return load_cache_control_agx3<Policy>(p);
  } else {
    return load_cache_control_agx2<Policy>(p);
  }
}

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
void store_cache_control_agx3(device T* p, T value);

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
static inline void store_cache_control_agx2(device T* p, T value) {
  if constexpr (Policy == CachePolicy::Cached) {
    *p = value;
  } else {
    __builtin_nontemporal_store(value, p);
  }
}

template <CachePolicy Policy, typename T, metal::enable_if_t<is_cache_control_v<T>, int> = 0>
static inline void store_cache_control(device T* p, T value) {
  if (__metal_supports_family(MTL_GPU_FAMILY_APPLE9)) {
    store_cache_control_agx3<Policy>(p, value);
  } else {
    store_cache_control_agx2<Policy>(p, value);
  }
}
