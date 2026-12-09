#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../common/threadgroup_reduce.h"
#include "../generated/attention_residual.h"

using namespace metal;
using namespace uzu::attention_residual;

// `THREADS` can't see gpu_types constants.
#define READ_THREADS 1024
static_assert(READ_THREADS == ATTN_RES_READ_THREADS, "THREADS(READ_THREADS)");

template <typename SourceT, typename OutputT>
VARIANTS(SourceT, bfloat)
VARIANTS(OutputT, float, bfloat)
PUBLIC KERNEL(AttnResRead)(
    const device SourceT* sources,
    const device float* queries,
    device OutputT* output,
    constant uint& source_row_count,
    constant uint& row_offset,
    constant uint& row_count,
    constant uint& source_count,
    constant uint& model_dim,
    constant float& epsilon,
    const uint query_count SPECIALIZE,
    threadgroup float shared_sum[METAL_SIMD_SIZE],
    threadgroup float weights[ATTN_RES_MAX_QUERIES * ATTN_RES_MAX_SOURCES],
    threadgroup float scales[ATTN_RES_MAX_SOURCES],
    const ThreadContext thread_context,
    const uint row GROUPS(row_count),
    const uint thread_in_row THREADS(READ_THREADS)
) {
  const ulong source_stride = ulong(source_row_count) * model_dim;
  const device SourceT* row_sources = sources + ulong(row_offset + row) * model_dim;

  for (uint source = 0; source < source_count; ++source) {
    const device SourceT* values = row_sources + source * source_stride;
    float sum_of_squares = 0.0f;
    float dots[ATTN_RES_MAX_QUERIES] = {};
    for (uint channel = thread_in_row; channel < model_dim; channel += ATTN_RES_READ_THREADS) {
      const float value = float(values[channel]);
      sum_of_squares += value * value;
      for (uint query = 0; query < query_count; ++query) {
        dots[query] += value * queries[query * model_dim + channel];
      }
    }

    const float total_sum_of_squares = threadgroup_cooperative_reduce<SimdReduceSum<float>, ATTN_RES_READ_THREADS>(
        sum_of_squares,
        shared_sum,
        thread_context
    );
    const float scale = rsqrt(total_sum_of_squares / float(model_dim) + epsilon);
    for (uint query = 0; query < query_count; ++query) {
      const float dot = threadgroup_cooperative_reduce<SimdReduceSum<float>, ATTN_RES_READ_THREADS>(
          dots[query],
          shared_sum,
          thread_context
      );
      if (thread_in_row == 0) {
        weights[query * ATTN_RES_MAX_SOURCES + source] = dot * scale;
      }
    }
    if (thread_in_row == 0) {
      scales[source] = scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_in_row < query_count) {
    threadgroup float* query_weights = weights + thread_in_row * ATTN_RES_MAX_SOURCES;
    float maximum = -numeric_limits<float>::infinity();
    for (uint source = 0; source < source_count; ++source) {
      maximum = max(maximum, query_weights[source]);
    }
    float total = 0.0f;
    for (uint source = 0; source < source_count; ++source) {
      query_weights[source] = exp(query_weights[source] - maximum);
      total += query_weights[source];
    }
    // Folding the RMS scale into the weight lets the mix read the raw sources.
    for (uint source = 0; source < source_count; ++source) {
      query_weights[source] *= scales[source] / total;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint channel = thread_in_row; channel < model_dim; channel += ATTN_RES_READ_THREADS) {
    for (uint query = 0; query < query_count; ++query) {
      float mixed = 0.0f;
      for (uint source = 0; source < source_count; ++source) {
        mixed += weights[query * ATTN_RES_MAX_SOURCES + source] * float(row_sources[source * source_stride + channel]);
      }
      output[(ulong(query) * row_count + row) * model_dim + channel] = OutputT(mixed);
    }
  }
}

template <typename ReadT, typename T>
VARIANTS(ReadT, float, bfloat)
VARIANTS(T, bfloat)
PUBLIC KERNEL(AttnResMessageGate)(
    const device ReadT* input,
    const device ReadT* message,
    const device T* input_low_rank,
    const device T* message_low_rank,
    const device float* forget_gain,
    device T* output,
    constant uint& row_count,
    constant uint& model_dim,
    constant uint& rank,
    constant uint& input_low_rank_stride,
    const uint position AXIS(row_count * model_dim, 256)
) {
  const uint row = position / model_dim;
  const uint channel = position % model_dim;
  const device T* row_input_low_rank = input_low_rank + ulong(row) * input_low_rank_stride;
  const device T* row_message_low_rank = message_low_rank + ulong(row) * rank;
  const device float* forget_weights = forget_gain + ulong(channel) * rank;
  const device float* gain_weights = forget_gain + (ulong(model_dim) + channel) * rank;

  float forget = 0.0f;
  float gain = 0.0f;
  for (uint index = 0; index < rank; ++index) {
    const float low_rank = float(row_input_low_rank[index]) + float(row_message_low_rank[index]);
    forget += forget_weights[index] * low_rank;
    gain += gain_weights[index] * low_rank;
  }
  output[position] = T((1.0f - tanh(forget)) * float(input[position]) + tanh(gain) * float(message[position]));
}
