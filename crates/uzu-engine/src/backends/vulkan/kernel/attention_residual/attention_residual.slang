import definitions;
import common.workgroup_reduction;

static const uint ATTN_RES_READ_THREADS = 1024;
// Must match `MAX_SOURCES` in `backends/common/kernel/attention_residual.rs`, which explains the limit.
static const uint ATTN_RES_MAX_SOURCES = 64;
static const uint ATTN_RES_MAX_QUERIES = 3;

groupshared float attn_res_weights[ATTN_RES_MAX_QUERIES * ATTN_RES_MAX_SOURCES];
groupshared float attn_res_scales[ATTN_RES_MAX_SOURCES];

[[Variants("SourceT", "float, half, bf16")]]
[[Variants("OutputT", "float, half, bf16")]]
[[Kernel]] [[Public]]
[[Precondition("new", "(1..=3).contains(&query_count)")]]
func AttnResRead<SourceT: IStorageFloat, OutputT: IStorageFloat>(
  Ptr<SourceT, Access.Read> sources,
  Ptr<float, Access.Read> queries,
  Ptr<OutputT, Access.ReadWrite> output,
  uint source_row_count,
  uint row_offset,
  uint row_count,
  uint source_count,
  uint model_dim,
  float epsilon,
  [[Specialize]] uint query_count,
  [[Groups("row_count")]] uint row,
  [[Threads("1024")]] uint thread_in_row,
) {
  static_assert(ATTN_RES_READ_THREADS == 1024, "Threads(1024)");
  // One lane for the sum of squares plus one per query, so a single reduction per source covers them all.
  static_assert(ATTN_RES_MAX_QUERIES < 4, "partials fit a float4");
  let invocation = subgroup_invocation();
  let source_stride = source_row_count * model_dim;
  let row_start = (row_offset + row) * model_dim;

  for (uint source = 0; source < source_count; source++) {
    let values = row_start + source * source_stride;
    // x: sum of squares, then one dot product per query.
    var partial = float4(0.0);
    for (uint channel = invocation; channel < model_dim; channel += ATTN_RES_READ_THREADS) {
      let value = sources[values + channel].toFloat();
      partial.x += value * value;
      [ForceUnroll]
      for (uint query = 0; query < ATTN_RES_MAX_QUERIES; query++) {
        if (query < query_count) {
          partial[query + 1] += value * queries[query * model_dim + channel];
        }
      }
    }

    let total = workgroup_reduce<VectorSum<4>, ATTN_RES_READ_THREADS>(partial);
    let scale = rsqrt(total.x / float(model_dim) + epsilon);
    if (invocation == 0) {
      [ForceUnroll]
      for (uint query = 0; query < ATTN_RES_MAX_QUERIES; query++) {
        if (query < query_count) {
          attn_res_weights[query * ATTN_RES_MAX_SOURCES + source] = total[query + 1] * scale;
        }
      }
      attn_res_scales[source] = scale;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  if (invocation < query_count) {
    let weights = invocation * ATTN_RES_MAX_SOURCES;
    var maximum = NEGATIVE_INFINITY;
    for (uint source = 0; source < source_count; source++) {
      maximum = max(maximum, attn_res_weights[weights + source]);
    }
    var total = 0.0;
    for (uint source = 0; source < source_count; source++) {
      let weight = exp(attn_res_weights[weights + source] - maximum);
      attn_res_weights[weights + source] = weight;
      total += weight;
    }
    // Folding the RMS scale into the weight lets the mix read the raw sources.
    for (uint source = 0; source < source_count; source++) {
      attn_res_weights[weights + source] *= attn_res_scales[source] / total;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  for (uint channel = invocation; channel < model_dim; channel += ATTN_RES_READ_THREADS) {
    float mixed[ATTN_RES_MAX_QUERIES] = {};
    for (uint source = 0; source < source_count; source++) {
      let value = sources[row_start + source * source_stride + channel].toFloat();
      [ForceUnroll]
      for (uint query = 0; query < ATTN_RES_MAX_QUERIES; query++) {
        if (query < query_count) {
          mixed[query] += attn_res_weights[query * ATTN_RES_MAX_SOURCES + source] * value;
        }
      }
    }
    [ForceUnroll]
    for (uint query = 0; query < ATTN_RES_MAX_QUERIES; query++) {
      if (query < query_count) {
        output[(query * row_count + row) * model_dim + channel] = OutputT.fromFloat(mixed[query]);
      }
    }
  }
}

// Blends a message from the previous loop pass into a sublayer input, per row and channel:
// `output = (1 - tanh(forget)) * input + tanh(gain) * message`, where
// `[forget, gain] = forget_gain · (input_low_rank + message_low_rank)` contracted over `rank`.
//
// `input`, `message` and `output` are `[row_count, model_dim]`.
// `input_low_rank` is `[row_count, input_low_rank_stride]` and only its first `rank` columns are
// read, so one gate can read its slice of a projection fused across gates.
// `message_low_rank` is `[row_count, rank]`. `forget_gain` is `[2, model_dim, rank]`.
[[Variants("ReadT", "float, half, bf16")]]
[[Variants("T", "float, half, bf16")]]
[[Kernel]] [[Public]]
func AttnResMessageGate<ReadT: IStorageFloat, T: IStorageFloat>(
  Ptr<ReadT, Access.Read> input,
  Ptr<ReadT, Access.Read> message,
  Ptr<T, Access.Read> input_low_rank,
  Ptr<T, Access.Read> message_low_rank,
  Ptr<float, Access.Read> forget_gain,
  Ptr<T, Access.ReadWrite> output,
  uint row_count,
  uint model_dim,
  uint rank,
  uint input_low_rank_stride,
  [[Axis("row_count * model_dim", "256")]] uint position,
) {
  let row = position / model_dim;
  let channel = position % model_dim;
  let input_low_rank_row = row * input_low_rank_stride;
  let message_low_rank_row = row * rank;
  let forget_row = channel * rank;
  let gain_row = (model_dim + channel) * rank;

  var forget = 0.0;
  var gain = 0.0;
  for (uint index = 0; index < rank; index++) {
    let low_rank =
      input_low_rank[input_low_rank_row + index].toFloat() + message_low_rank[message_low_rank_row + index].toFloat();
    forget += forget_gain[forget_row + index] * low_rank;
    gain += forget_gain[gain_row + index] * low_rank;
  }
  output[position] =
    T.fromFloat((1.0 - tanh(forget)) * input[position].toFloat() + tanh(gain) * message[position].toFloat());
}
