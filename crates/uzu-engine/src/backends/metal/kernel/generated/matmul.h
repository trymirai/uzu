// Auto-generated from gpu_types/matmul - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::matmul {
static constant constexpr uint32_t QUANT_PARAMS_GROUP_OUTPUT_ALIGNMENT = 4;

static constant constexpr uint32_t MXU_TILED_BLOCK_ROWS = 32;

static constant constexpr uint32_t MXU_TILED_W2_BLOCK_ROWS = 16;

static constant constexpr uint32_t MXU_TILED_PREPARE_THREADS = 1024;

static constant constexpr uint32_t INTERLEAVED_ROWS_STRIP_ROWS = 32;

static constant constexpr uint32_t INTERLEAVED_ROWS_LANE_ROWS = 8;

static constant constexpr uint32_t INTERLEAVED_ROWS_RELAYOUT_THREADS = 1024;

enum class MetalMatmul : uint32_t {
  Simd = 0,
  SimdMat8x8x8 = 1,
  Mxu16x16x16 = 2,
  Mxu8x16x16 = 3,
};

typedef struct {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t leading_dimension_a;
  uint32_t leading_dimension_b;
  uint32_t scale_output_stride;
  uint32_t scale_group_stride;
  uint32_t zero_point_output_stride;
  uint32_t zero_point_group_stride;
  uint32_t leading_dimension_d;
  uint32_t threadgroups_per_column;
  uint32_t threadgroups_per_row;
  uint32_t aligned_inner_iterations;
  bool use_morton;
  float ab_scale;
} GemmParams;
} // namespace uzu::matmul
