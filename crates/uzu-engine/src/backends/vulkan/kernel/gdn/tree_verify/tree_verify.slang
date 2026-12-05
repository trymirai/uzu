import definitions;
import common.activation;
import generated.activation_type;
import generated.constants;
import generated.gdn_conv;
import generated.trie;

static const uint TREE_VERIFY_THREADS = 256;
static const uint TREE_VERIFY_HEAD_DIM = DELTA_NET_HEAD_K_DIM;
static const uint TREE_VERIFY_MAX_TOKENS = TREE_VERIFY_TOKEN_BLOCK;

groupshared float tree_verify_q[TREE_VERIFY_MAX_TOKENS * TREE_VERIFY_HEAD_DIM];
groupshared float tree_verify_k[TREE_VERIFY_MAX_TOKENS * TREE_VERIFY_HEAD_DIM];
groupshared float tree_verify_v[TREE_VERIFY_MAX_TOKENS * TREE_VERIFY_HEAD_DIM];
groupshared float tree_verify_a[TREE_VERIFY_MAX_TOKENS * TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_qkd[TREE_VERIFY_MAX_TOKENS * TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_q_scale[TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_k_scale[TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_beta[TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_log_decay[TREE_VERIFY_MAX_TOKENS];
groupshared float tree_verify_prefix[TREE_VERIFY_MAX_TOKENS];
groupshared uint tree_verify_start[TREE_VERIFY_MAX_TOKENS];
groupshared uint tree_verify_end[TREE_VERIFY_MAX_TOKENS];
groupshared int tree_verify_parent[TREE_VERIFY_MAX_TOKENS];

struct TreeVerifyConv<T: IStorageFloat> {
  Ptr<T, Access.Read> in_proj;
  Ptr<float, Access.Read> weight;
  Ptr<float, Access.Read> bias;
  Ptr<float, Access.Read> state;
  uint total_proj_dim;
  bool has_bias;

  float apply(uint channel, uint token) {
    int rows[CONV_KERNEL_SIZE];
    rows[CONV_STATE_TAPS] = int(token);
    [unroll]
    for (uint tap = CONV_STATE_TAPS; tap > 0; tap--) {
      let row = rows[tap];
      if (row >= 0) {
        rows[tap - 1] = tree_verify_parent[row];
      } else {
        rows[tap - 1] = row - 1;
      }
    }
    var sum = 0.0;
    if (has_bias) {
      sum = bias[channel];
    }
    [unroll]
    for (uint tap = 0; tap < CONV_KERNEL_SIZE; tap++) {
      let row = rows[tap];
      var input = 0.0;
      if (row >= 0) {
        input = in_proj[uint(row) * total_proj_dim + channel].toFloat();
      } else {
        input = state[channel * CONV_STATE_TAPS + uint(int(CONV_STATE_TAPS) + row)];
      }
      sum = fma(weight[channel * CONV_KERNEL_SIZE + tap], input, sum);
    }
    return round_to<T>(activate(sum, ActivationType.SILU));
  }
}

float tree_verify_dot(uint left, uint right, bool left_is_query) {
  var sum = 0.0;
  for (uint d = 0; d < TREE_VERIFY_HEAD_DIM; d++) {
    let lhs = left_is_query ? tree_verify_q[left + d] : tree_verify_k[left + d];
    sum = fma(lhs, tree_verify_k[right + d], sum);
  }
  return sum;
}

[[Variants("T", "bf16")]]
[[Variants("TOKENS", "8, 16")]]
[[Kernel]] [[Public]]
[[Precondition("encode", "tree_size <= TOKENS && head_v_dim == crate::backends::vulkan::gpu_types::constants::DELTA_NET_HEAD_K_DIM")]]
[[Precondition("encode", "num_k_heads != 0 && num_v_heads.is_multiple_of(num_k_heads)")]]
func TreeVerify<T: IStorageFloat, let TOKENS: uint>(
  Ptr<T, Access.Read> in_proj,
  Ptr<float, Access.Read> conv_weight,
  [[Optional("has_bias")]] Ptr<float, Access.Read> bias,
  Ptr<float, Access.Read> base_state,
  Ptr<float, Access.Read> a_log,
  Ptr<float, Access.Read> dt_bias,
  Ptr<TrieNode, Access.Read> trie,
  Ptr<float, Access.Read> h0,
  Ptr<float, Access.Read> norm_weight,
  Ptr<T, Access.ReadWrite> o,
  Ptr<T, Access.ReadWrite> k_out,
  Ptr<T, Access.ReadWrite> v_out,
  Ptr<float, Access.ReadWrite> beta_out,
  Ptr<float, Access.ReadWrite> log_decay_out,
  [[Optional("hadamard_size != 0")]] Ptr<int8_t, Access.ReadWrite> q_out,
  [[Optional("hadamard_size != 0")]] Ptr<float, Access.ReadWrite> scales_out,
  [[Optional("hadamard_size != 0")]] Ptr<int, Access.Read> rht_factors,
  float norm_epsilon,
  float activation_alpha,
  uint tree_size,
  uint num_k_heads,
  uint num_v_heads,
  uint head_v_dim,
  [[Groups("num_v_heads")]] uint hv,
  [[Threads("256")]] uint thread_idx,
  [[Specialize]] bool has_bias,
  [[Specialize]] ActivationType act_type,
  [[Specialize]] uint hadamard_size,
  [[Specialize]] bool grouped_by_weight_nibble,
) {
  static_assert(TREE_VERIFY_THREADS == 256, "Threads(256)");
  static_assert(TOKENS <= TREE_VERIFY_MAX_TOKENS && TREE_VERIFY_THREADS == 2 * TREE_VERIFY_HEAD_DIM, "tile shape");
  let i = thread_idx;
  let hk = hv / (num_v_heads / num_k_heads);
  let key_dim = num_k_heads * TREE_VERIFY_HEAD_DIM;
  let value_dim = num_v_heads * TREE_VERIFY_HEAD_DIM;
  let conv_dim = 2 * key_dim + value_dim;
  let total_proj_dim = conv_dim + value_dim + 2 * num_v_heads;
  let value_base = hv * TREE_VERIFY_HEAD_DIM;

  if (i < TOKENS) {
    let valid = i < tree_size;
    tree_verify_start[i] = valid ? trie[i].trie_start : 1;
    tree_verify_end[i] = valid ? trie[i].trie_end : 0;
    tree_verify_parent[i] = valid ? trie[i].parent : -1;
  }
  GroupMemoryBarrierWithGroupSync();

  let conv = TreeVerifyConv<T>(in_proj, conv_weight, bias, base_state, total_proj_dim, has_bias);
  let key_base = hk * TREE_VERIFY_HEAD_DIM;
  for (uint e = i; e < TOKENS * TREE_VERIFY_HEAD_DIM; e += TREE_VERIFY_THREADS) {
    let token = e / TREE_VERIFY_HEAD_DIM;
    let channel = e % TREE_VERIFY_HEAD_DIM;
    var q = 0.0;
    var k = 0.0;
    var v = 0.0;
    if (token < tree_size) {
      q = conv.apply(key_base + channel, token);
      k = conv.apply(key_dim + key_base + channel, token);
      v = conv.apply(2 * key_dim + value_base + channel, token);
      v_out[token * value_dim + value_base + channel] = T.fromFloat(v);
    }
    tree_verify_q[e] = q;
    tree_verify_k[e] = k;
    tree_verify_v[e] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  if (i < TOKENS) {
    var q_squares = 0.0;
    var k_squares = 0.0;
    for (uint d = 0; d < TREE_VERIFY_HEAD_DIM; d++) {
      let q = tree_verify_q[i * TREE_VERIFY_HEAD_DIM + d];
      let k = tree_verify_k[i * TREE_VERIFY_HEAD_DIM + d];
      q_squares = fma(q, q, q_squares);
      k_squares = fma(k, k, k_squares);
    }
    tree_verify_q_scale[i] = rsqrt(q_squares + 1e-6) * rsqrt(float(TREE_VERIFY_HEAD_DIM));
    tree_verify_k_scale[i] = rsqrt(k_squares + 1e-6);
    var beta = 0.0;
    var log_decay = 0.0;
    if (i < tree_size) {
      let gates = i * total_proj_dim + conv_dim + value_dim;
      let dt = in_proj[gates + num_v_heads + hv].toFloat() + dt_bias[hv];
      beta = sigmoid(in_proj[gates + hv].toFloat());
      log_decay = -exp(a_log[hv]) * activate(dt, ActivationType.SOFTPLUS);
      beta_out[i * num_v_heads + hv] = beta;
      log_decay_out[i * num_v_heads + hv] = log_decay;
    }
    tree_verify_beta[i] = beta;
    tree_verify_log_decay[i] = log_decay;
  }
  GroupMemoryBarrierWithGroupSync();

  let writes_key = hv % (num_v_heads / num_k_heads) == 0;
  for (uint e = i; e < TOKENS * TREE_VERIFY_HEAD_DIM; e += TREE_VERIFY_THREADS) {
    let token = e / TREE_VERIFY_HEAD_DIM;
    let channel = e % TREE_VERIFY_HEAD_DIM;
    let k = round_to<T>(tree_verify_k[e] * tree_verify_k_scale[token]);
    tree_verify_q[e] = round_to<T>(tree_verify_q[e] * tree_verify_q_scale[token]);
    tree_verify_k[e] = k;
    if (writes_key && token < tree_size) {
      k_out[token * key_dim + key_base + channel] = T.fromFloat(k);
    }
  }
  if (i < TOKENS) {
    var prefix = 0.0;
    for (uint col = 0; col < TOKENS; col++) {
      if (i >= tree_verify_start[col] && i <= tree_verify_end[col]) {
        prefix += tree_verify_log_decay[col];
      }
    }
    tree_verify_prefix[i] = i < tree_size ? prefix : 0.0;
  }
  GroupMemoryBarrierWithGroupSync();

  if (i < TOKENS * TOKENS) {
    let row = i / TOKENS;
    let col = i % TOKENS;
    var a = 0.0;
    var qkd = 0.0;
    if (row < tree_size && row >= tree_verify_start[col] && row <= tree_verify_end[col]) {
      let decay = exp(tree_verify_prefix[row] - tree_verify_prefix[col]);
      let row_offset = row * TREE_VERIFY_HEAD_DIM;
      let col_offset = col * TREE_VERIFY_HEAD_DIM;
      qkd = decay * tree_verify_dot(row_offset, col_offset, true);
      if (row != col) {
        a = tree_verify_beta[row] * decay * tree_verify_dot(row_offset, col_offset, false);
      }
    }
    tree_verify_a[row * TREE_VERIFY_MAX_TOKENS + col] = a;
    tree_verify_qkd[row * TREE_VERIFY_MAX_TOKENS + col] = qkd;
  }

  let dv = i % TREE_VERIFY_HEAD_DIM;
  let first_token = i / TREE_VERIFY_HEAD_DIM;
  float kh0[TREE_VERIFY_MAX_TOKENS / 2];
  float qh0[TREE_VERIFY_MAX_TOKENS / 2];
  [unroll]
  for (uint j = 0; j < TOKENS / 2; j++) {
    kh0[j] = 0.0;
    qh0[j] = 0.0;
  }
  let h0_row = (value_base + dv) * TREE_VERIFY_HEAD_DIM;
  for (uint d = 0; d < TREE_VERIFY_HEAD_DIM; d++) {
    let h = h0[h0_row + d];
    [unroll]
    for (uint j = 0; j < TOKENS / 2; j++) {
      let at = (first_token + 2 * j) * TREE_VERIFY_HEAD_DIM + d;
      kh0[j] = fma(tree_verify_k[at], h, kh0[j]);
      qh0[j] = fma(tree_verify_q[at], h, qh0[j]);
    }
  }
  [unroll]
  for (uint j = 0; j < TOKENS / 2; j++) {
    let token = first_token + 2 * j;
    let at = token * TREE_VERIFY_HEAD_DIM + dv;
    tree_verify_v[at] = token < tree_size
      ? tree_verify_beta[token] * (tree_verify_v[at] - exp(tree_verify_prefix[token]) * kh0[j])
      : 0.0;
  }
  GroupMemoryBarrierWithGroupSync();

  if (i < TREE_VERIFY_HEAD_DIM) {
    for (uint row = 1; row < TOKENS; row++) {
      let a_row = row * TREE_VERIFY_MAX_TOKENS;
      var sum = 0.0;
      for (uint col = 0; col < row; col++) {
        sum = fma(tree_verify_a[a_row + col], tree_verify_v[col * TREE_VERIFY_HEAD_DIM + dv], sum);
      }
      tree_verify_v[row * TREE_VERIFY_HEAD_DIM + dv] -= sum;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint j = 0; j < TOKENS / 2; j++) {
    let token = first_token + 2 * j;
    let qkd_row = token * TREE_VERIFY_MAX_TOKENS;
    var value = exp(tree_verify_prefix[token]) * qh0[j];
    for (uint col = 0; col < TOKENS; col++) {
      value = fma(tree_verify_qkd[qkd_row + col], tree_verify_v[col * TREE_VERIFY_HEAD_DIM + dv], value);
    }
    tree_verify_q[token * TREE_VERIFY_HEAD_DIM + dv] = round_to<T>(value);
  }
  GroupMemoryBarrierWithGroupSync();

  if (i < TOKENS) {
    var squares = 0.0;
    for (uint d = 0; d < TREE_VERIFY_HEAD_DIM; d++) {
      let value = tree_verify_q[i * TREE_VERIFY_HEAD_DIM + d];
      squares = fma(value, value, squares);
    }
    tree_verify_q_scale[i] = rsqrt(squares / float(TREE_VERIFY_HEAD_DIM) + norm_epsilon);
  }
  GroupMemoryBarrierWithGroupSync();

  for (uint e = i; e < tree_size * TREE_VERIFY_HEAD_DIM; e += TREE_VERIFY_THREADS) {
    let token = e / TREE_VERIFY_HEAD_DIM;
    let channel = e % TREE_VERIFY_HEAD_DIM;
    let z = in_proj[token * total_proj_dim + conv_dim + value_base + channel].toFloat();
    let gate = activate(z, act_type, activation_alpha);
    let normalized = tree_verify_q[e] * tree_verify_q_scale[token] * norm_weight[channel] * gate;
    o[token * value_dim + value_base + channel] = T.fromFloat(normalized);
  }
}
