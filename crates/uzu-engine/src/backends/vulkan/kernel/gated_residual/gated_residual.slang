import definitions;
import common.activation;
import common.hadamard;
import generated.activation_transform;

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func GatedResidualExpand<T: IStorageFloat>(
  Ptr<T, Access.Read> input,
  Ptr<T, Access.ReadWrite> output,
  uint model_dim,
  uint stream_count,
  uint length,
  [[Axis("length", "256")]] uint position,
) {
  let row = position / (stream_count * model_dim);
  output[position] = input[row * model_dim + position % model_dim];
}

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]]
[[Precondition("new", "ops == ActivationTransformOp::InputRht && hadamard_size == 0 && !sums_partials")]]
func GatedResidualLowRankActivation<T: IStorageFloat>(
  Ptr<T, Access.ReadWrite> values,
  [[Optional("sums_partials")]] Ptr<float, Access.Read> partial_sums,
  [[Optional("sums_partials")]] uint partition_count,
  [[Optional("ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums")]]
  Ptr<int8_t, Access.ReadWrite> codes,
  [[Optional("ops == ActivationTransformOp::Quantize || ops == ActivationTransformOp::QuantizeWithGroupSums")]]
  Ptr<float, Access.ReadWrite> scales,
  [[Optional("ops == ActivationTransformOp::QuantizeWithGroupSums")]] Ptr<int, Access.ReadWrite> group_sums,
  [[Optional("hadamard_size != 0")]] Ptr<int, Access.Read> hadamard_factors,
  uint stream_count,
  uint element_count,
  uint length,
  [[Axis("length", "256")]] uint position,
  [[Specialize]] ActivationTransformOp ops,
  [[Specialize]] uint hadamard_size,
  [[Specialize]] bool grouped_by_weight_nibble,
  [[Specialize]] uint sum_group_size,
  [[Specialize]] bool sums_partials,
) {
  let x = values[position].toFloat() / float(stream_count);
  values[position] = T.fromFloat(x * sigmoid(x));
}

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func GatedResidualMix<T: IStorageFloat>(
  Ptr<T, Access.Read> streams,
  Ptr<T, Access.Read> logits,
  [[Optional("hadamard_size != 0")]] Ptr<int, Access.Read> rht_factors,
  Ptr<T, Access.ReadWrite> output,
  uint model_dim,
  uint stream_count,
  uint length,
  [[Groups("length.div_ceil(256).min(32768)")]] uint tile_x,
  [[Groups("length.div_ceil(256 * 32768)")]] uint tile_y,
  [[Threads("256")]] uint tid,
  [[Specialize]] uint hadamard_size,
) {
  // Fold large dispatches across two dimensions, as Axis does.
  let first = (tile_y * 32768 + tile_x) * 256;
  if (first >= length) {
    return;
  }
  let position = first + (hadamard_size == 0 ? tid : subgroup_invocation());
  let active = position < length;
  var value = 0.0;
  if (active) {
    let channel = position % model_dim;
    let row_offset = position / model_dim * stream_count * model_dim + channel;
    var sum = 0.0;
    for (uint stream = 0; stream < stream_count; stream++) {
      let index = row_offset + stream * model_dim;
      sum += streams[index].toFloat() * sigmoid(logits[index].toFloat());
    }
    value = sum / float(stream_count);
    if (hadamard_size != 0) {
      value = value * float(rht_factors[channel]);
    }
  }
  if (hadamard_size != 0) {
    // Every invocation participates in the workgroup transform.
    value = hadamard_transform<256>(value, hadamard_size, hadamard_size);
  }
  if (active) {
    output[position] = T.fromFloat(value);
  }
}

[[Variants("T", "bf16")]]
[[Kernel]] [[Public]] func GatedResidualUpdate<T: IStorageFloat>(
  Ptr<T, Access.Read> streams,
  Ptr<T, Access.Read> injection_logits,
  Ptr<T, Access.Read> update,
  Ptr<T, Access.ReadWrite> output,
  uint model_dim,
  uint stream_count,
  uint length,
  [[Axis("length", "256")]] uint position,
) {
  let row_stream = position / model_dim;
  let weight = 2.0 * sigmoid(injection_logits[row_stream].toFloat() / float(stream_count));
  let update_value = update[row_stream / stream_count * model_dim + position % model_dim].toFloat();
  output[position] = T.fromFloat(streams[position].toFloat() + weight * update_value);
}
