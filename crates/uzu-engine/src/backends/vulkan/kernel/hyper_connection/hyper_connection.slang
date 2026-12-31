import definitions;
import common.workgroup_reduction;
import generated.hyper_connection;

static const uint READ_THREADS = 256;

float2 log_add_exp(float2 a, float2 b) {
  return max(a, b) + log(1.0 + exp(-abs(a - b)));
}

// Router outputs `r = router_weights * rms_norm(streams) + router_biases` per row become the read gates `sigmoid(r[0..2])`,
// the write gates `2 * sigmoid(r[2..4])` and a stream mixing matrix, `exp(r[4..8])` with rows and columns normalized.
[[Kernel]] [[Public]] func HyperConnectionRead(
  Ptr<bf16, Access.Read> streams,
  Ptr<float, Access.Read> router_weights,
  Ptr<float, Access.Read> router_biases,
  Ptr<bf16, Access.ReadWrite> output,
  Ptr<float, Access.ReadWrite> routing,
  [[Specialize]] uint model_dim,
  uint sinkhorn_iterations,
  uint row_count,
  [[Groups("row_count")]] uint row,
  [[Threads("256")]] uint thread_in_row,
) {
  static_assert(HYPER_CONNECTION_STREAMS == 2 && HYPER_CONNECTION_ROUTES == 8, "two gates and a 2x2 matrix");
  let invocation = subgroup_invocation();
  let row_size = HYPER_CONNECTION_STREAMS * model_dim;
  let row_streams = row * row_size;

  var squares = 0.0;
  var gate_dots = float4(0.0);
  var mix_dots = float4(0.0);
  for (uint channel = invocation; channel < row_size; channel += READ_THREADS) {
    let value = streams[row_streams + channel].toFloat();
    squares += value * value;
    [ForceUnroll]
    for (uint route = 0; route < 4; route++) {
      gate_dots[route] += value * router_weights[route * row_size + channel];
      mix_dots[route] += value * router_weights[(route + 4) * row_size + channel];
    }
  }
  gate_dots = workgroup_reduce<VectorSum<4>, READ_THREADS>(gate_dots);
  mix_dots = workgroup_reduce<VectorSum<4>, READ_THREADS>(mix_dots);
  squares = workgroup_reduce<Sum<float>, READ_THREADS>(squares);

  let scale = rsqrt(squares / float(row_size) + 1e-6);
  var gates = float4(0.0);
  var mix = float4(0.0);
  [ForceUnroll]
  for (uint route = 0; route < 4; route++) {
    gates[route] = 1.0 / (1.0 + exp(-(gate_dots[route] * scale + router_biases[route])));
    mix[route] = mix_dots[route] * scale + router_biases[route + 4];
  }
  gates.zw *= 2.0;

  if (invocation == 0) {
    for (uint iteration = 0; iteration < sinkhorn_iterations; iteration++) {
      mix -= log_add_exp(mix.xz, mix.yw).xxyy;
      mix -= log_add_exp(mix.xy, mix.zw).xyxy;
    }
    mix = exp(mix);
    [ForceUnroll]
    for (uint route = 0; route < 4; route++) {
      routing[row * HYPER_CONNECTION_ROUTES + route] = gates[route];
      routing[row * HYPER_CONNECTION_ROUTES + route + 4] = mix[route];
    }
  }

  for (uint channel = invocation; channel < model_dim; channel += READ_THREADS) {
    let first = streams[row_streams + channel].toFloat();
    let second = streams[row_streams + model_dim + channel].toFloat();
    output[row * model_dim + channel] = bf16.fromFloat(gates.x * first + gates.y * second);
  }
}

// Mixes the streams of each row and adds the gated sublayer output to them.
[[Kernel]] [[Public]] func HyperConnectionWrite(
  Ptr<bf16, Access.ReadWrite> streams,
  Ptr<float, Access.Read> routing,
  Ptr<bf16, Access.Read> update,
  [[Specialize]] uint model_dim,
  uint row_count,
  [[Axis("row_count * model_dim", "256")]] uint position,
) {
  let row = position / model_dim;
  let row_routing = row * HYPER_CONNECTION_ROUTES;
  let first = row * HYPER_CONNECTION_STREAMS * model_dim + position % model_dim;
  let second = first + model_dim;
  let a = streams[first].toFloat();
  let b = streams[second].toFloat();
  let added = update[position].toFloat();
  streams[first] =
    bf16.fromFloat(routing[row_routing + 4] * a + routing[row_routing + 5] * b + routing[row_routing + 2] * added);
  streams[second] =
    bf16.fromFloat(routing[row_routing + 6] * a + routing[row_routing + 7] * b + routing[row_routing + 3] * added);
}
