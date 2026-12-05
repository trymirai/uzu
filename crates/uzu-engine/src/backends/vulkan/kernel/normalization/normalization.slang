import definitions;
import common.activation;
import common.hadamard;
import common.workgroup_reduction;

static const uint NORMALIZATION_THREADS = 1024;

uint injection_dot_simdgroups(uint element_count) {
  return (min(element_count, NORMALIZATION_THREADS * 4) + 127) / 128;
}

[[Variants("InputT", "float, half, bf16")]]
[[Variants("AffineT", "float, half, bf16")]]
[[Variants("OutputT", "float, half, bf16")]]
[[Variants("AccumT", "float")]]
[[Kernel]] [[Public]]
[[Precondition("new", "hadamard_size.is_power_of_two() && hadamard_size <= 128")]]
[[Precondition("new", "!in_place || InputT == OutputT")]]
[[Precondition("new", "!prepare_input")]]
func Normalization<
  InputT: IStorageFloat,
  AffineT: IStorageFloat,
  OutputT: IStorageFloat,
  AccumT: IStorageFloat
>(
  [[Optional("!in_place")]] Ptr<InputT, Access.Read> input,
  [[Optional("has_scales")]] Ptr<AffineT, Access.Read> scales,
  [[Optional("has_biases")]] Ptr<AffineT, Access.Read> biases,
  Ptr<OutputT, Access.ReadWrite> output,
  [[Optional("copy_to_shortcut")]] Ptr<InputT, Access.ReadWrite> shortcut,
  [[Optional("gated_add && !gate_from_dots")]] Ptr<InputT, Access.Read> injection_logits,
  [[Optional("gated_add && gate_from_dots")]] Ptr<float, Access.Read> update_logits,
  [[Optional("injection_dot")]] Ptr<InputT, Access.Read> injection_weights,
  [[Optional("injection_dot")]] Ptr<float, Access.ReadWrite> injection_dots,
  [[Optional("prepare_input")]] Ptr<int8_t, Access.ReadWrite> prepared_codes,
  [[Optional("prepare_input")]] Ptr<float, Access.ReadWrite> prepared_scales,
  [[Optional("prepare_input && sum_group_size != 0")]] Ptr<int, Access.ReadWrite> prepared_group_sums,
  [[Optional("use_hadamard")]] Ptr<int, Access.Read> hadamard_factors,
  uint batch_size,
  uint element_count,
  float epsilon,
  float scale_offset,
  uint mixture_size,
  [[Groups("batch_size")]] uint batch_idx,
  [[Threads("1024")]] uint tid,
  [[Specialize]] bool in_place,
  [[Specialize]] bool subtract_mean,
  [[Specialize]] bool full_layer,
  [[Specialize]] bool copy_to_shortcut,
  [[Specialize]] bool residual_add,
  [[Specialize]] bool gated_add,
  [[Specialize]] bool injection_dot,
  [[Specialize]] bool gate_from_dots,
  [[Specialize]] bool use_hadamard,
  [[Specialize]] uint hadamard_size,
  [[Specialize]] bool has_biases,
  [[Specialize]] bool has_scales,
  [[Specialize]] bool prepare_input,
  [[Specialize]] bool grouped_by_weight_nibble,
  [[Specialize]] uint sum_group_size,
) {
  static_assert(NORMALIZATION_THREADS == 1024, "Threads(1024)");
  let row = batch_idx * element_count;
  let affine_row = (batch_idx % mixture_size) * element_count;
  let input_row = gated_add ? batch_idx / mixture_size * element_count : row;
  float gate = 0.0;
  if (gated_add && !gate_from_dots) {
    gate = 2.0 * sigmoid(injection_logits[batch_idx].toFloat() / float(mixture_size));
  }
  if (gated_add && gate_from_dots) {
    let partials = mixture_size * injection_dot_simdgroups(element_count);
    let first = batch_idx / mixture_size * partials * 4 + batch_idx % mixture_size;
    float logit = 0.0;
    for (uint partial = 0; partial < partials; ++partial) {
      logit += update_logits[first + partial * 4];
    }
    gate = 2.0 * sigmoid(round_to<InputT>(logit) / float(mixture_size));
  }
  let invocation = subgroup_invocation();

  float sum = 0.0;
  float squares = 0.0;
  for (uint i = invocation; i < element_count; i += NORMALIZATION_THREADS) {
    InputT value;
    if (in_place) {
      value = InputT.fromFloat(output[row + i].toFloat());
    } else {
      value = input[input_row + i];
    }
    if (copy_to_shortcut) {
      if (gated_add) {
        value = InputT.fromFloat(shortcut[row + i].toFloat() + gate * value.toFloat());
      } else if (residual_add) {
        value = InputT.fromFloat(value.toFloat() + shortcut[row + i].toFloat());
      }
      shortcut[row + i] = value;
    }
    let x = value.toFloat();
    if (subtract_mean) {
      sum += x;
    }
    squares += x * x;
  }

  float mean = 0.0;
  if (subtract_mean) {
    mean = workgroup_reduce<Sum<float>, NORMALIZATION_THREADS>(sum) / float(element_count);
  }
  let variance = workgroup_reduce<Sum<float>, NORMALIZATION_THREADS>(squares) / float(element_count) - mean * mean;
  let rms_inv = rsqrt(variance + epsilon);

  float4 dots = 0.0;
  for (uint base = 0; base < element_count; base += NORMALIZATION_THREADS) {
    let i = base + invocation;
    let active = i < element_count;
    var value = 0.0;
    if (active) {
      let x = residual_add ? shortcut[row + i].toFloat() : in_place_load(input, output, row + i, in_place);
      value = (x - mean) * rms_inv;
      if (has_scales) {
        let scale = scales[affine_row + i].toFloat() + scale_offset;
        value = full_layer ? value * scale : round_to<OutputT>(round_to<OutputT>(value) * round_to<OutputT>(scale));
      }
      // The input Hadamard transform rotates the unrounded values.
      if (!use_hadamard) {
        value = round_to<OutputT>(value);
      }
      if (has_biases) {
        value += biases[affine_row + i].toFloat();
      }
    }
    if (use_hadamard) {
      let factored = active ? value * float(hadamard_factors[i]) : 0.0;
      value = hadamard_transform<NORMALIZATION_THREADS>(factored, hadamard_size, hadamard_size);
    }
    if (active) {
      output[row + i] = OutputT.fromFloat(value);
      if (injection_dot) {
        let rounded = round_to<OutputT>(value);
        for (uint output_index = 0; output_index < 4; ++output_index) {
          dots[output_index] += rounded * injection_weights[output_index * mixture_size * element_count + affine_row + i].toFloat();
        }
      }
    }
  }
  // Same layout as the Metal kernel's per-simdgroup partials: the total goes to the first, the rest are 0.
  if (injection_dot) {
    let simdgroups = injection_dot_simdgroups(element_count);
    for (uint output_index = 0; output_index < 4; ++output_index) {
      let total = workgroup_reduce<Sum<float>, NORMALIZATION_THREADS>(dots[output_index]);
      for (uint partial = invocation; partial < simdgroups; partial += NORMALIZATION_THREADS) {
        injection_dots[(batch_idx * simdgroups + partial) * 4 + output_index] = partial == 0 ? total : 0.0;
      }
    }
  }
}
