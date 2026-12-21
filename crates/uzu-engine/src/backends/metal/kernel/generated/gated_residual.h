// Auto-generated from gpu_types/gated_residual - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::gated_residual {
enum class GatedResidualWeightsFormat : uint32_t {
  Bf16 = 0,
  Int8H32 = 1,
};

typedef struct {
  // [stream_count, model_dim]
  const device float* _Nonnull norm_scales;
  // [low_rank_dim, (stream_count * model_dim)] (bf16 or u8)
  const device void* _Nonnull down_weights;
  // [(stream_count * model_dim / group_size), low_rank_dim]
  const device bfloat* _Nullable down_scales;
  // [(stream_count * model_dim / 32)] (bitpacked signs)
  const device uint32_t* _Nullable down_input_signs;
  // [(low_rank_dim / 32)] (bitpacked signs)
  const device uint32_t* _Nullable down_output_signs;
  // [(stream_count * model_dim), low_rank_dim] (bf16 or u8)
  const device void* _Nonnull up_weights;
  // [(low_rank_dim / group_size), (stream_count * model_dim)]
  const device bfloat* _Nullable up_scales;
  // [(low_rank_dim / 32)] (bitpacked signs)
  const device uint32_t* _Nullable up_input_signs;
  // [(stream_count * model_dim / 32)] (bitpacked signs)
  const device uint32_t* _Nullable up_output_signs;
  // [stream_count, (stream_count * model_dim)]
  const device bfloat* _Nullable write_weights;
  // [(model_dim / 32)] (bitpacked signs)
  const device uint32_t* _Nullable output_rht_signs;
} GatedResidualReadWeights;

enum class GatedResidualBatchTier : uint32_t {
  Le8 = 0,
  Le16 = 1,
  Le32 = 2,
};

typedef struct {
  // [batch_dim, stream_count, model_dim] unrotated normalized stream (bf16)
  coherent(device) device bfloat* _Nonnull xn;
  // [batch_dim, stream_count, model_dim] input-rotated stream for W_down (int8 on MXU Int8H32, bf16 on Simd)
  coherent(device) device void* _Nullable xn_rot;
  // [batch_dim, (stream_count * model_dim / 64)] per-G64 activation scales for W_down (f32, MXU Int8H32 only)
  coherent(device) device float* _Nullable xn_rot_scales;
  // [batch_dim, low_rank_dim] post-SiLU (+ up input RHT) hidden state (int8 on MXU Int8H32, bf16 otherwise)
  coherent(device) device void* _Nonnull hidden;
  // [batch_dim, low_rank_dim / 32] per-H32 activation scales for W_up (f32, MXU Int8H32 only)
  coherent(device) device float* _Nullable hidden_scales;
  // [low_rank_dim / 32, batch_dim, down_k_splits, 32] W_down deterministic K-split partials (f32)
  coherent(device) device float* _Nullable down_partials;
  // [write_k_splits, batch_dim, stream_count] W_write deterministic K-split partials (f32)
  coherent(device) device float* _Nullable write_partials;
} GatedResidualReadScratch;
} // namespace uzu::gated_residual
