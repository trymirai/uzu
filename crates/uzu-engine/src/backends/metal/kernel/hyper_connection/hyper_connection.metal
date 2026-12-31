#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../common/threadgroup_reduce.h"
#include "../common/vector_access.h"
#include "../generated/hyper_connection.h"

using namespace metal;
using namespace uzu::hyper_connection;

#define READ_THREADS 1024
static_assert(HYPER_CONNECTION_STREAMS == 2 && HYPER_CONNECTION_ROUTES == 8, "two gates and a 2x2 matrix");

METAL_FUNC float2 log_add_exp(float2 a, float2 b) { return max(a, b) + log(1.0f + exp(-abs(a - b))); }

// Router outputs `r = router_weights * rms_norm(streams) + router_biases` per row become the read gates `sigmoid(r[0..2])`,
// the write gates `2 * sigmoid(r[2..4])` and a stream mixing matrix, `exp(r[4..8])` with rows and columns normalized.
REQUIRE(model_dim % 4 == 0)
PUBLIC KERNEL(HyperConnectionRead)(
    const device bfloat* streams,
    const device float* router_weights,
    const device float* router_biases,
    device bfloat* output,
    device float* routing,
    const uint model_dim SPECIALIZE,
    constant uint& sinkhorn_iterations,
    constant uint& row_count,
    threadgroup float4 shared[METAL_SIMD_SIZE],
    threadgroup float shared_squares[METAL_SIMD_SIZE],
    const ThreadContext thread_context,
    const uint row GROUPS(row_count),
    const uint thread_in_row THREADS(READ_THREADS)
) {
  const uint row_size = HYPER_CONNECTION_STREAMS * model_dim;
  const device bfloat* row_streams = streams + size_t(row) * row_size;

  float squares = 0.0f;
  float4 gate_dots = 0.0f;
  float4 mix_dots = 0.0f;
  for (uint first = thread_in_row * 4; first < row_size; first += READ_THREADS * 4) {
    const float4 values = float4(load_vec4(row_streams + first));
    const device float* weights = router_weights + first;
    squares += dot(values, values);
    for (uint route = 0; route < 4; ++route) {
      gate_dots[route] += dot(values, load_vec4(weights + route * row_size));
      mix_dots[route] += dot(values, load_vec4(weights + (route + 4) * row_size));
    }
  }
  using Reduce4 = SimdReduceSum<float4>;
  gate_dots = threadgroup_cooperative_reduce<Reduce4, READ_THREADS>(gate_dots, shared, thread_context);
  mix_dots = threadgroup_cooperative_reduce<Reduce4, READ_THREADS>(mix_dots, shared, thread_context);
  squares =
      threadgroup_cooperative_reduce<SimdReduceSum<float>, READ_THREADS>(squares, shared_squares, thread_context);

  const float scale = rsqrt(squares / float(row_size) + 1e-6f);
  float4 gates = 1.0f / (1.0f + exp(-(gate_dots * scale + load_vec4(router_biases))));
  gates.zw *= 2.0f;

  if (thread_in_row == 0) {
    float4 mix = mix_dots * scale + load_vec4(router_biases + 4);
    for (uint iteration = 0; iteration < sinkhorn_iterations; ++iteration) {
      mix -= log_add_exp(mix.xz, mix.yw).xxyy;
      mix -= log_add_exp(mix.xy, mix.zw).xyxy;
    }
    store_vec4(routing + size_t(row) * HYPER_CONNECTION_ROUTES, gates);
    store_vec4(routing + size_t(row) * HYPER_CONNECTION_ROUTES + 4, exp(mix));
  }

  for (uint first = thread_in_row * 4; first < model_dim; first += READ_THREADS * 4) {
    const float4 values = gates.x * float4(load_vec4(row_streams + first)) +
                          gates.y * float4(load_vec4(row_streams + model_dim + first));
    store_vec4(output + size_t(row) * model_dim + first, values);
  }
}

// Mixes the streams of each row and adds the gated sublayer output to them.
REQUIRE(model_dim % 4 == 0)
PUBLIC KERNEL(HyperConnectionWrite)(
    device bfloat* streams,
    const device float* routing,
    const device bfloat* update,
    const uint model_dim SPECIALIZE,
    constant uint& row_count,
    const uint position AXIS(row_count * (model_dim / 4), 256)
) {
  const uint row = position / (model_dim / 4);
  const uint channel = position % (model_dim / 4) * 4;
  const device float* row_routing = routing + size_t(row) * HYPER_CONNECTION_ROUTES;
  const float2 write_gates = float2(row_routing[2], row_routing[3]);
  const float4 mix = load_vec4(row_routing + 4);

  device bfloat* first = streams + size_t(row) * HYPER_CONNECTION_STREAMS * model_dim + channel;
  device bfloat* second = first + model_dim;
  const float4 a = float4(load_vec4(first));
  const float4 b = float4(load_vec4(second));
  const float4 added = float4(load_vec4(update + size_t(row) * model_dim + channel));
  store_vec4(first, mix.x * a + mix.y * b + write_gates.x * added);
  store_vec4(second, mix.z * a + mix.w * b + write_gates.y * added);
}
