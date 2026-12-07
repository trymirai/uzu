#include "mhc_reader_up_mix.h"

KERNEL(MhcReaderUpMixTail)(
    const device bfloat* b,
    const device bfloat* b_scales,
    const constant bool& signed_codes,
    const device int8_t* a_int8,
    const device float* a_scales,
    const device int32_t* up_rht_factors,
    const device bfloat* streams,
    const device int32_t* mix_rht_factors,
    device bfloat* output,
    const constant uzu::matmul::GemmParams* params,
    const constant uint& group_count_x,
    const constant uint& group_count_y,
    threadgroup bfloat logits_shared[4 * 32 * 32],
    const uint group_x GROUPS(group_count_x),
    const uint group_y GROUPS(group_count_y),
    const uint thread_x THREADS(METAL_SIMD_SIZE),
    const uint thread_y THREADS(2),
    const uint thread_z THREADS(2),
    const ThreadContext thread_context
) {
  (void)thread_x;
  (void)thread_y;
  (void)thread_z;

  reader_up_mix<true, true>(
      b,
      b_scales,
      signed_codes,
      a_int8,
      a_scales,
      up_rht_factors,
      streams,
      mix_rht_factors,
      output,
      params,
      logits_shared,
      group_x,
      group_y,
      thread_context
  );
}

KERNEL(MhcReaderUpMixH0Tail)(
    const device bfloat* b,
    const device bfloat* b_scales,
    const constant bool& signed_codes,
    const device int8_t* a_int8,
    const device float* a_scales,
    const device int32_t* up_rht_factors,
    const device bfloat* streams,
    device bfloat* output,
    const constant uzu::matmul::GemmParams* params,
    const constant uint& group_count_x,
    const constant uint& group_count_y,
    threadgroup bfloat logits_shared[4 * 32 * 32],
    const uint group_x GROUPS(group_count_x),
    const uint group_y GROUPS(group_count_y),
    const uint thread_x THREADS(METAL_SIMD_SIZE),
    const uint thread_y THREADS(2),
    const uint thread_z THREADS(2),
    const ThreadContext thread_context
) {
  (void)thread_x;
  (void)thread_y;
  (void)thread_z;

  reader_up_mix<false, true>(
      b,
      b_scales,
      signed_codes,
      a_int8,
      a_scales,
      up_rht_factors,
      streams,
      nullptr,
      output,
      params,
      logits_shared,
      group_x,
      group_y,
      thread_context
  );
}
