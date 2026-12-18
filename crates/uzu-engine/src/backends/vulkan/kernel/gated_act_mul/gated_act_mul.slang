import definitions;
import common.activation;
import common.activation_quantization;
import common.hadamard;
import generated.activation_type;
import generated.gated_act_mul;

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
[[Precondition("new", "ops != GatedActMulOp::PackHalf")]]
[[Precondition("new", "hadamard_size.is_power_of_two() && hadamard_size <= 128")]]
[[Precondition("new", "ops == GatedActMulOp::FullPrecision || activation_scale_group_size.is_power_of_two() && activation_scale_group_size <= 128")]]
[[Precondition("new", "ops != GatedActMulOp::QuantizeWithGroupSums || sum_group_size.is_power_of_two() && sum_group_size <= 128")]]
[[Precondition("encode", "!clip_gate || gate_clip_min <= gate_clip_max")]]
[[Precondition("encode", "!clip_value || value_clip_min <= value_clip_max")]]
func GatedActMul<T: IStorageFloat>(
  Ptr<T, Access.Read> act_operand,
  [[Optional("!interleaved")]] Ptr<T, Access.Read> value_operand,
  [[Optional("ops == GatedActMulOp::FullPrecision")]] Ptr<T, Access.ReadWrite> fp_out,
  [[Optional("ops == GatedActMulOp::Quantize || ops == GatedActMulOp::QuantizeWithGroupSums")]]
  Ptr<int8_t, Access.ReadWrite> q_out,
  [[Optional("ops == GatedActMulOp::Quantize || ops == GatedActMulOp::QuantizeWithGroupSums")]]
  Ptr<float, Access.ReadWrite> scales_out,
  [[Optional("ops == GatedActMulOp::QuantizeWithGroupSums")]] Ptr<int, Access.ReadWrite> group_sums_out,
  [[Optional("use_hadamard")]] Ptr<uint, Access.Read> hadamard_factors,
  uint gated_dim,
  uint batch_dim,
  uint value_offset,
  uint value_row_stride,
  [[Optional("custom_activation_alpha")]] float activation_alpha,
  [[Optional("clip_gate")]] float gate_clip_min,
  [[Optional("clip_gate")]] float gate_clip_max,
  [[Optional("clip_value")]] float value_clip_min,
  [[Optional("clip_value")]] float value_clip_max,
  [[Optional("ops == GatedActMulOp::PackHalf")]] Ptr<uint, Access.ReadWrite> packed_half_out,
  [[Groups("gated_dim.div_ceil(128)")]] uint tile,
  [[Groups("batch_dim")]] uint batch,
  [[Threads("128")]] uint tid,
  [[Specialize]] GatedActMulOp ops,
  [[Specialize]] bool grouped_by_weight_nibble,
  [[Specialize]] bool interleaved,
  [[Specialize]] bool use_hadamard,
  [[Specialize]] uint hadamard_size,
  [[Specialize]] uint activation_scale_group_size,
  [[Specialize]] uint sum_group_size,
  [[Specialize]] uint weight_bits,
  [[Specialize]] bool custom_activation_alpha,
  [[Specialize]] bool clip_gate,
  [[Specialize]] bool clip_value,
  [[Specialize]] ActivationType act_type,
) {
  static_assert(ACTIVATION_QUANTIZATION_TILE == 128, "one tile per workgroup");
  let column = tile * ACTIVATION_QUANTIZATION_TILE + subgroup_invocation();
  let active = column < gated_dim;
  float result = 0.0;
  if (active) {
    T value;
    T gate;
    if (interleaved) {
      let base = batch * 2 * gated_dim;
      value = act_operand[base + column];
      gate = act_operand[base + gated_dim + column];
    } else {
      value = value_operand[batch * value_row_stride + value_offset + column];
      gate = act_operand[batch * gated_dim + column];
    }
    if (clip_gate) {
      gate = T.fromFloat(clamp(gate.toFloat(), gate_clip_min, gate_clip_max));
    }
    let alpha = custom_activation_alpha ? activation_alpha : 1.0;
    let activated = T.fromFloat(activate(gate.toFloat(), act_type, alpha));
    if (clip_value) {
      value = T.fromFloat(clamp(value.toFloat(), value_clip_min, value_clip_max));
    }
    result = T.fromFloat(value.toFloat() * activated.toFloat()).toFloat();
    if (use_hadamard) {
      result = result * hadamard_sign(hadamard_factors, column);
    }
  }
  if (use_hadamard) {
    result = hadamard_transform<ACTIVATION_QUANTIZATION_TILE>(result, hadamard_size, hadamard_size);
  }
  if (ops == GatedActMulOp.FullPrecision) {
    if (active) {
      fp_out[batch * gated_dim + column] = T.fromFloat(result);
    }
  } else {
    quantize_activation(
      result,
      batch,
      column,
      gated_dim,
      q_out,
      scales_out,
      group_sums_out,
      activation_scale_group_size,
      sum_group_size,
      ops == GatedActMulOp.QuantizeWithGroupSums,
      grouped_by_weight_nibble
    );
  }
}
