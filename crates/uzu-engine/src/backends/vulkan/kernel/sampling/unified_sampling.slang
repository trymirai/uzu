import definitions;
import generated.sampling;
import common.ranking;
import common.sampling;
import common.workgroup_reduction;

static const uint UNIFIED_SAMPLING_THREADS = 1024;
static const uint UNIFIED_SAMPLING_ITERATIONS = 64;

uint unified_sampling_key(float value) {
  let bits = asuint(value);
  let magnitude = bits & 0x7fffffffu;
  return magnitude > 0x7f800000u ? 0u : float_order_key(magnitude == 0 ? 0u : bits);
}

float unified_sampling_value<T : IStorageFloat>(
  Ptr<T, Access.Read> logits,
  uint logits_offset,
  Ptr<uint, Access.Read> mask,
  uint mask_offset,
  uint token,
  float inverse_temperature,
  bool has_bitmask,
  bool has_temperature,
) {
  var value = logits[logits_offset + token].toFloat();
  if (has_bitmask) {
    let word = mask[mask_offset + token / 32];
    if ((word & (1u << (token & 31u))) == 0) {
      value = NEGATIVE_INFINITY;
    }
  }
  return has_temperature ? value * inverse_temperature : value;
}

void unified_sampling_sweep<T : IStorageFloat>(
  Ptr<T, Access.Read> logits,
  uint logits_offset,
  Ptr<uint, Access.Read> mask,
  uint mask_offset,
  uint vocab_size,
  uint tid,
  uint2 seed,
  uint2 rank,
  float maximum,
  float inverse_temperature,
  bool first,
  bool is_stochastic,
  bool has_bitmask,
  bool has_temperature,
  bool has_top_p,
  out uint2 best,
  out float2 statistics,
  out uint count,
) {
  best = uint2(0, 0xffffffffu);
  statistics = float2(NEGATIVE_INFINITY, 0.0);
  count = 0;
  let negative_infinity_key = unified_sampling_key(NEGATIVE_INFINITY);
  for (uint tile = 0; tile < vocab_size; tile += 4096) {
    let column = tile + tid;
    if (column >= vocab_size) {
      break;
    }
    float values[4];
    var competing = 0u;
    for (uint word = 0; word < 4; word++) {
      let token = column + word * 1024;
      values[word] = 0.0;
      if (token >= vocab_size) {
        continue;
      }
      let value = unified_sampling_value(logits, logits_offset, mask, mask_offset, token, inverse_temperature,
                                         has_bitmask, has_temperature);
      values[word] = value;
      let key = unified_sampling_key(value);
      if (first) {
        if (key != negative_infinity_key) {
          let previous = statistics.x;
          if (key > unified_sampling_key(previous)) {
            statistics.x = value;
          }
          if (has_top_p) {
            statistics.y = statistics.y * exp(previous - statistics.x) + exp(value - statistics.x);
          }
        }
      }
      if (!(key > rank.x || (key == rank.x && token < rank.y))) {
        continue;
      }
      competing |= 1u << word;
      if (!first) {
        count += 1;
        if (has_top_p) {
          statistics.y += exp(value - maximum);
        }
      }
    }
    if (competing == 0) {
      continue;
    }
    var words = uint4(0);
    if (is_stochastic) {
      words = sampling_words(seed, sampling_index(column, vocab_size).x);
    }
    for (uint word = 0; word < 4; word++) {
      if (((competing >> word) & 1u) == 0) {
        continue;
      }
      let token = column + word * 1024;
      let score = is_stochastic ? values[word] + sampling_noise(sampling_uniform(words[word])) : values[word];
      best = Argmax.combine(best, uint2(unified_sampling_key(score), token));
    }
  }
}

public interface IPartial {
  uint2 words();
  static This from_words(uint2 words);
}

extension float : IPartial {
  uint2 words() { return uint2(asuint(this), 0); }
  static float from_words(uint2 words) { return asfloat(words.x); }
}

extension uint : IPartial {
  uint2 words() { return uint2(this, 0); }
  static uint from_words(uint2 words) { return words.x; }
}

extension uint2 : IPartial {
  uint2 words() { return this; }
  static uint2 from_words(uint2 words) { return words; }
}

R.Value row_reduce<R : IReduction, let THREADGROUPS_PER_ROW : uint>(
    R.Value value, Ptr<uint, Access.ReadWrite> sync_scratch, uint row, uint split, uint tid, inout uint sync_round)
    where R.Value : IPartial {
  if (THREADGROUPS_PER_ROW == 1) {
    return workgroup_reduce<R, UNIFIED_SAMPLING_THREADS>(value);
  }
  let lanes = WaveGetLaneCount();
  let subgroups = (UNIFIED_SAMPLING_THREADS + lanes - 1) / lanes;
  let slot = row * ROW_SYNC_SCRATCH_WORDS + ROW_ARRIVAL_COUNTER_WORDS + (sync_round % 2) * ROW_PARTIALS_WORDS;
  let partial = R.subgroup(value);
  if (WaveIsFirstLane()) {
    let words = partial.words();
    let index = slot + ((split * (UNIFIED_SAMPLING_THREADS / THREADGROUPS_PER_ROW) + tid) / lanes) * 2;
    sync_scratch[index] = words.x;
    sync_scratch[index + 1] = words.y;
  }
  DeviceMemoryBarrierWithGroupSync();
  sync_round += 1;
  if (tid == 0) {
    uint previous;
    InterlockedAdd(sync_scratch[row * ROW_SYNC_SCRATCH_WORDS], 1u, previous);
    uint arrived = 0;
    while (arrived < sync_round * THREADGROUPS_PER_ROW) {
      InterlockedAdd(sync_scratch[row * ROW_SYNC_SCRATCH_WORDS], 0u, arrived);
    }
  }
  DeviceMemoryBarrierWithGroupSync();
  let lane = WavePrefixCountBits(true);
  var total = R.identity();
  if (lane < subgroups) {
    total = R.Value.from_words(uint2(sync_scratch[slot + lane * 2], sync_scratch[slot + lane * 2 + 1]));
  }
  for (uint entry = lane + lanes; entry < subgroups; entry += lanes) {
    total = R.combine(
        total, R.Value.from_words(uint2(sync_scratch[slot + entry * 2], sync_scratch[slot + entry * 2 + 1])));
  }
  return R.subgroup(total);
}

[[Variants("T", "float, bf16")]]
[[Variants("THREADGROUPS_PER_ROW", "1, 4")]]
[[Kernel]] [[Public]] [[Precondition("encode", "vocab_size > 0")]]
public func UnifiedSampling<T : IStorageFloat, let THREADGROUPS_PER_ROW : uint>(
  Ptr<T, Access.Read> logits,
  Ptr<uint, Access.ReadWrite> output,
  [[Optional("is_stochastic")]] Ptr<uint, Access.Read> seeds,
  [[Optional("has_bitmask")]] Ptr<uint, Access.Read> bitmask,
  [[Optional("has_temperature")]] float temperature,
  [[Optional("has_top_k")]] uint top_k,
  [[Optional("has_top_p")]] float top_p,
  [[Optional("has_min_p")]] float min_p,
  uint vocab_size,
  uint batch_size,
  [[Optional("THREADGROUPS_PER_ROW > 1")]] Ptr<uint, Access.ReadWrite> sync_scratch,
  [[Specialize]] bool is_stochastic,
  [[Specialize]] bool has_bitmask,
  [[Specialize]] bool has_temperature,
  [[Specialize]] bool has_top_k,
  [[Specialize]] bool has_top_p,
  [[Specialize]] bool has_min_p,
  [[Groups("batch_size * THREADGROUPS_PER_ROW")]] uint group,
  [[Threads("1024 / THREADGROUPS_PER_ROW")]] uint local_tid,
) {
  static_assert(UNIFIED_SAMPLING_THREADS == 1024, "1024 invocations sweep the 1024 columns of 4096-token tiles");
  static_assert(THREADGROUPS_PER_ROW == 1 || THREADGROUPS_PER_ROW == THREADGROUPS_PER_SPLIT_ROW, "");
  let row = group / THREADGROUPS_PER_ROW;
  let split = group % THREADGROUPS_PER_ROW;
  let tid = local_tid + split * (UNIFIED_SAMPLING_THREADS / THREADGROUPS_PER_ROW);
  var sync_round = 0u;
  let inverse_temperature = has_temperature ? 1.0 / temperature : 1.0;
  let log_min_p = has_min_p ? log(min_p) : 0.0;
  let logits_offset = row * vocab_size;
  let mask_offset = (vocab_size + 31) / 32 * row;
  var seed = uint2(0, 0);
  if (is_stochastic) {
    seed = uint2(seeds[row * 2], seeds[row * 2 + 1]);
  }
  uint2 best;
  float2 statistics;
  uint count;
  unified_sampling_sweep(logits, logits_offset, bitmask, mask_offset, vocab_size, tid, seed, uint2(0, 0), 0.0,
                         inverse_temperature, true, is_stochastic, has_bitmask, has_temperature, has_top_p, best,
                         statistics, count);
  var candidate = row_reduce<Argmax, THREADGROUPS_PER_ROW>(best, sync_scratch, row, split, local_tid, sync_round);
  var maximum = NEGATIVE_INFINITY;
  if (has_top_p || has_min_p) {
    maximum = row_reduce<Max<float>, THREADGROUPS_PER_ROW>(statistics.x, sync_scratch, row, split, local_tid, sync_round);
  }
  var norm = 0.0;
  if (has_top_p) {
    if (statistics.y != 0.0) {
      statistics.y *= exp(statistics.x - maximum);
    }
    norm = row_reduce<Sum<float>, THREADGROUPS_PER_ROW>(statistics.y, sync_scratch, row, split, local_tid, sync_round);
  }
  let threshold_key = unified_sampling_key(maximum + log_min_p);
  let empty = (has_top_k && top_k == 0) || (has_top_p && top_p <= 0.0) ||
              (has_min_p && threshold_key > unified_sampling_key(maximum));
  var chosen = 0u;
  if (!(has_top_k || has_top_p || has_min_p)) {
    chosen = candidate.x != 0 ? candidate.y : 0u;
  } else if (!empty) {
    for (uint iteration = 0; candidate.x != 0; iteration++) {
      if (iteration == UNIFIED_SAMPLING_ITERATIONS - 1) {
        chosen = candidate.y;
        break;
      }
      let value = unified_sampling_value(logits, logits_offset, bitmask, mask_offset, candidate.y, inverse_temperature,
                                         false, has_temperature);
      let rank = uint2(unified_sampling_key(value), candidate.y);
      unified_sampling_sweep(logits, logits_offset, bitmask, mask_offset, vocab_size, tid, seed, rank, maximum,
                             inverse_temperature, false, is_stochastic, has_bitmask, has_temperature, has_top_p, best,
                             statistics, count);
      let next = row_reduce<Argmax, THREADGROUPS_PER_ROW>(best, sync_scratch, row, split, local_tid, sync_round);
      var passed = !(has_min_p && rank.x < threshold_key);
      if (has_top_k) {
        let above = row_reduce<Sum<uint>, THREADGROUPS_PER_ROW>(count, sync_scratch, row, split, local_tid, sync_round);
        passed = passed && above < top_k;
      }
      if (has_top_p) {
        let mass = row_reduce<Sum<float>, THREADGROUPS_PER_ROW>(statistics.y, sync_scratch, row, split, local_tid,
                                                                  sync_round) / norm;
        passed = passed && !(mass >= top_p);
      }
      if (passed) {
        chosen = candidate.y;
        break;
      }
      candidate = next;
    }
  }
  if (tid == 0) {
    output[row] = chosen;
  }
}
