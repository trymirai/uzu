import definitions;
import common.workgroup_reduction;
import generated.constants;
import generated.gdn_conv;

static const uint STATE_ADVANCE_THREADS = 128;
static const uint STATE_ADVANCE_HEAD_V_DIM = DELTA_NET_HEAD_K_DIM;
static const uint STATE_ADVANCE_ROWS = 4;
static const uint STATE_ADVANCE_ROW_GROUPS = 8;

// Keeps the latest raw inputs after accept.
func advance_conv_state<T: IStorageFloat>(
  Ptr<T, Access.Read> in_proj,
  Ptr<uint, Access.Read> accepted_indices,
  Ptr<float, Access.ReadWrite> conv_state,
  uint accepted_len,
  uint total_proj_dim,
  uint conv_dim,
  uint first_channel,
  uint channel_stride,
) {
  for (uint channel = first_channel; channel < conv_dim; channel += channel_stride) {
    float old_state[CONV_STATE_TAPS];
    [unroll]
    for (uint tap = 0; tap < CONV_STATE_TAPS; tap++) {
      old_state[tap] = conv_state[channel * CONV_STATE_TAPS + tap];
    }
    [unroll]
    for (uint tap = 0; tap < CONV_STATE_TAPS; tap++) {
      let position = accepted_len + tap;
      conv_state[channel * CONV_STATE_TAPS + tap] = position < CONV_STATE_TAPS
        ? old_state[position]
        : in_proj[accepted_indices[position - CONV_STATE_TAPS] * total_proj_dim + channel].toFloat();
    }
  }
}

[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]]
[[Precondition("new", "HEAD_K_DIM == crate::backends::vulkan::gpu_types::constants::DELTA_NET_HEAD_K_DIM")]]
[[Precondition("new", "num_k_heads != 0 && num_v_heads >= num_k_heads")]]
func StateAdvance<T: IStorageFloat>(
  Ptr<T, Access.Read> k_norm,
  Ptr<T, Access.Read> v,
  Ptr<float, Access.Read> log_decay_buf,
  Ptr<float, Access.Read> beta_buf,
  Ptr<uint, Access.Read> accepted_indices,
  Ptr<float, Access.ReadWrite> state,
  Ptr<T, Access.Read> in_proj,
  Ptr<float, Access.ReadWrite> conv_state,
  uint accepted_len,
  uint total_proj_dim,
  uint conv_dim,
  [[Groups("if accepted_len == 0 { 0 } else { num_v_heads }")]] uint hv,
  [[Groups("8")]] uint row_group,
  [[Threads("128")]] uint thread_idx,
  [[Specialize]] uint HEAD_K_DIM,
  [[Specialize]] uint num_v_heads,
  [[Specialize]] uint num_k_heads,
) {
  static_assert(STATE_ADVANCE_THREADS == 128, "Threads(128)");
  static_assert(STATE_ADVANCE_ROW_GROUPS == 8, "Groups(8)");
  let invocation = subgroup_invocation();
  let simdgroups = STATE_ADVANCE_THREADS / SIMD_SIZE;
  let hk = hv / (num_v_heads / num_k_heads);
  let dv = (row_group * simdgroups + invocation / SIMD_SIZE) * STATE_ADVANCE_ROWS;
  let dk = invocation % SIMD_SIZE * 4;
  let key_dim = num_k_heads * DELTA_NET_HEAD_K_DIM;
  let value_dim = num_v_heads * STATE_ADVANCE_HEAD_V_DIM;
  let tile = (hv * STATE_ADVANCE_HEAD_V_DIM + dv) * DELTA_NET_HEAD_K_DIM + dk;
  float4 rows[STATE_ADVANCE_ROWS];
  for (uint r = 0; r < STATE_ADVANCE_ROWS; r++) {
    rows[r] = load_aligned<float4, 16>(state, tile + r * DELTA_NET_HEAD_K_DIM);
  }
  uint i = 0;
  do {
    let t = accepted_indices[i];
    let lane = t * num_v_heads + hv;
    let decay = exp(log_decay_buf[lane]);
    let k_offset = t * key_dim + hk * DELTA_NET_HEAD_K_DIM + dk;
    let k = load_float4(k_norm, k_offset);
    var kv = float4(0.0);
    for (uint r = 0; r < STATE_ADVANCE_ROWS; r++) {
      rows[r] *= decay;
      kv[r] = dot(rows[r], k);
    }
    kv = segment_reduce<VectorSum<4>, STATE_ADVANCE_THREADS>(kv, SIMD_SIZE);
    let v_row = t * value_dim + hv * STATE_ADVANCE_HEAD_V_DIM + dv;
    let value = load_float4(v, v_row);
    let delta = beta_buf[lane] * (value - kv);
    for (uint r = 0; r < STATE_ADVANCE_ROWS; r++) {
      rows[r] += k * delta[r];
    }
    i++;
  } while (i < accepted_len);
  for (uint r = 0; r < STATE_ADVANCE_ROWS; r++) {
    store_aligned<16>(state, tile + r * DELTA_NET_HEAD_K_DIM, rows[r]);
  }
  advance_conv_state(
    in_proj,
    accepted_indices,
    conv_state,
    accepted_len,
    total_proj_dim,
    conv_dim,
    (hv * STATE_ADVANCE_ROW_GROUPS + row_group) * STATE_ADVANCE_THREADS + thread_idx,
    num_v_heads * STATE_ADVANCE_ROW_GROUPS * STATE_ADVANCE_THREADS,
  );
}
