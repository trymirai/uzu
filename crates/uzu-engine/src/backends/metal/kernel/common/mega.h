#pragma once

#include <metal_stdlib>

using namespace metal;

// SIMD-group yielding is available starting with Apple11.
constant constexpr int MTL_GPU_FAMILY_APPLE11 = 1011;

// Grid waits require all producer threadgroups to make progress while consumers are resident.
// Publish after the producing lanes have made their writes visible to the publishing lane.
METAL_FUNC void grid_publish(device atomic_uint* arrived) {
  atomic_fetch_add_explicit(arrived, 1u, memory_order_release, mem_flags::mem_device);
}

// The leader publishes after every thread of its threadgroup has made its writes visible.
METAL_FUNC void threadgroup_publish(device atomic_uint* arrived, bool leader) {
  threadgroup_barrier(mem_flags::mem_device);
  if (leader)
    grid_publish(arrived);
}

// Poll from one lane. Callers consuming the published data supply the acquire fence.
METAL_FUNC void wait_for_count_relaxed(device atomic_uint* count, uint expected) {
  while (atomic_fetch_add_explicit(count, 0u, memory_order_relaxed) < expected) {
  }
}

METAL_FUNC void wait_for_count_native(device atomic_uint* count, uint producers, uint lane) {
  while (simd_broadcast_first(atomic_fetch_add_explicit(count, 0u, memory_order_relaxed)) < producers)
    yield_simdgroup(1);
  if (lane == 0)
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
}

METAL_FUNC void wait_for_count_emulated(device atomic_uint* count, uint producers, uint lane) {
  if (lane == 0) {
    wait_for_count_relaxed(count, producers);
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
}

METAL_FUNC void wait_for_count(device atomic_uint* count, uint producers, uint lane) {
  if (__metal_supports_family(MTL_GPU_FAMILY_APPLE11)) {
    wait_for_count_native(count, producers, lane);
  } else {
    wait_for_count_emulated(count, producers, lane);
  }
}

METAL_FUNC void grid_wait(device atomic_uint* count, uint producers, uint sg, uint lane) {
  if (sg == 0)
    wait_for_count(count, producers, lane);
  threadgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC void simd_wait(device atomic_uint* count, uint producers, uint lane) {
  wait_for_count(count, producers, lane);
  simdgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC bool last_producer(device atomic_uint* count, uint producers, uint lane) {
  bool last = false;
  if (lane == 0) {
    last = atomic_fetch_add_explicit(count, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1 == producers;
  }
  if (!simd_broadcast_first(uint(last)))
    return false;
  simdgroup_barrier(mem_flags::mem_device);
  return true;
}

// Only the last arriving threadgroup resets the counter. Each counter serves one barrier per dispatch.
METAL_FUNC bool arrive_and_reset(device atomic_uint* arrivals, uint count) {
  bool last = atomic_fetch_add_explicit(arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1 == count;
  if (last)
    atomic_store_explicit(arrivals, 0u, memory_order_release, mem_flags::mem_device);
  return last;
}

METAL_FUNC void grid_barrier_native(device atomic_uint* arrivals, uint count, uint lane) {
  bool last = lane == 0 && arrive_and_reset(arrivals, count);
  if (!simd_broadcast_first(uint(last))) {
    while (simd_broadcast_first(atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed)) != 0u)
      yield_simdgroup(1);
    if (lane == 0)
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
}

METAL_FUNC void grid_barrier_emulated(device atomic_uint* arrivals, uint count, uint lane) {
  if (lane == 0 && !arrive_and_reset(arrivals, count)) {
    while (atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed) != 0u) {
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
}

METAL_FUNC void grid_barrier(device atomic_uint* arrivals, uint count, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0) {
    if (__metal_supports_family(MTL_GPU_FAMILY_APPLE11)) {
      grid_barrier_native(arrivals, count, lane);
    } else {
      grid_barrier_emulated(arrivals, count, lane);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC uint
steal_threadgroup_work(device atomic_uint* ctr, threadgroup uint* scratch, uint step, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0)
    *scratch = atomic_fetch_add_explicit(ctr, step, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint next = *scratch;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return next;
}

METAL_FUNC uint steal_simd_work(device atomic_uint* queue, uint step, uint lane) {
  uint next = lane == 0 ? atomic_fetch_add_explicit(queue, step, memory_order_relaxed) : 0;
  return simd_broadcast_first(next);
}

// Each worker owns an initial range. Later ranges come from the shared counter, initially zero.
template <typename Claim, typename Visit>
METAL_FUNC void for_each_work(uint begin, uint end, uint workers, uint worker, uint step, Claim claim, Visit visit) {
  uint initial = workers * step;
  for (uint base = begin + worker * step; base < end;) {
    uint stop = min(base + step, end);
    for (uint i = base; i < stop; ++i)
      visit(i, i == base);
    if (end - begin <= initial)
      break;
    base = begin + initial + claim();
  }
}
