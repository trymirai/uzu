// Auto-generated from gpu_types/attention_residual - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::attention_residual {
static constant constexpr uint32_t ATTN_RES_MAX_SOURCES = 64;

static constant constexpr uint32_t ATTN_RES_MAX_QUERIES = 3;

static constant constexpr uint32_t ATTN_RES_READ_THREADS = 1024;
} // namespace uzu::attention_residual
