import definitions;
import common.sampling;
import common.workgroup_reduction;
import generated.weaver;

static const uint SELECTOR_THREADS = 256;

groupshared float selector_frontier[FRONTIER_MAX_SLOTS];

[[Kernel]] [[Public]]
func SelectCandidateTree(
  Ptr<bf16, Access.Read> hidden,
  Ptr<bf16, Access.Read> predecessor_codebook,
  Ptr<bf16, Access.Read> successor_codebook,
  Ptr<uint, Access.Read> candidate_ids,
  Ptr<float, Access.Read> candidate_logits,
  Ptr<uint, Access.Read> root_token,
  Ptr<uint, Access.Read> depth_seeds,
  Ptr<uint, Access.ReadWrite> packed_tree,
  uint tree_slot_count,
  uint depth_count,
  uint candidates,
  uint rank,
  uint vocab_size,
  float noise_scale,
  [[Groups("1")]] uint group,
  [[Threads("256")]] uint tid,
) {
  let invocation = subgroup_invocation();
  var token = root_token[0];
  var parent = FRONTIER_NO_WINNER;
  var depth = 0u;
  var path = 0.0;
  var edge = 0.0;
  var valid = true;
  for (uint slot = 0; slot < tree_slot_count; slot++) {
    if (invocation == 0) {
      packed_tree[uint(TreeIdx.TokenId) * tree_slot_count + slot] = token;
      packed_tree[uint(TreeIdx.ParentSlot) * tree_slot_count + slot] = parent;
      packed_tree[uint(TreeIdx.Depth) * tree_slot_count + slot] = depth;
      packed_tree[uint(TreeIdx.PathLogprobBits) * tree_slot_count + slot] = asuint(path);
      packed_tree[uint(TreeIdx.EdgeLogprobBits) * tree_slot_count + slot] = asuint(edge);
      packed_tree[uint(TreeIdx.Valid) * tree_slot_count + slot] = valid ? 1u : 0u;
    }
    let base = slot * candidates;
    if (valid && depth < depth_count) {
      let seed = uint2(depth_seeds[2 * depth], depth_seeds[2 * depth + 1]);
      for (uint candidate = 0; candidate < candidates; candidate++) {
        let child = candidate_ids[depth * candidates + candidate];
        var correction = 0.0;
        for (uint component = invocation; component < rank; component += SELECTOR_THREADS) {
          correction += predecessor_codebook[token * rank + component].toFloat() *
            hidden[depth * rank + component].toFloat() * successor_codebook[child * rank + component].toFloat();
        }
        correction = workgroup_reduce<Sum<float>, SELECTOR_THREADS>(correction);
        if (invocation == 0) {
          let index = sampling_index(child, vocab_size);
          let noise = sampling_noise(sampling_uniform(sampling_words(seed, index.x)[index.y]));
          selector_frontier[base + candidate] =
            candidate_logits[depth * candidates + candidate] + correction + noise_scale * noise;
        }
      }
      GroupMemoryBarrierWithGroupSync();
      var maximum = NEGATIVE_INFINITY;
      for (uint candidate = invocation; candidate < candidates; candidate += SELECTOR_THREADS) {
        maximum = max(maximum, selector_frontier[base + candidate]);
      }
      maximum = workgroup_reduce<Max<float>, SELECTOR_THREADS>(maximum);
      var total = 0.0;
      for (uint candidate = invocation; candidate < candidates; candidate += SELECTOR_THREADS) {
        total += exp(selector_frontier[base + candidate] - maximum);
      }
      total = workgroup_reduce<Sum<float>, SELECTOR_THREADS>(total);
      for (uint candidate = invocation; candidate < candidates; candidate += SELECTOR_THREADS) {
        selector_frontier[base + candidate] = path + selector_frontier[base + candidate] - maximum - log(total);
      }
    } else {
      for (uint candidate = invocation; candidate < candidates; candidate += SELECTOR_THREADS) {
        selector_frontier[base + candidate] = NEGATIVE_INFINITY;
      }
    }
    GroupMemoryBarrierWithGroupSync();
    path = NEGATIVE_INFINITY;
    var best = FRONTIER_NO_WINNER;
    for (uint entry = invocation; entry < (slot + 1) * candidates; entry += SELECTOR_THREADS) {
      if (selector_frontier[entry] > path) {
        path = selector_frontier[entry];
        best = entry;
      }
    }
    let local_path = path;
    path = workgroup_reduce<Max<float>, SELECTOR_THREADS>(local_path);
    best = ~workgroup_reduce<Max<uint>, SELECTOR_THREADS>(local_path == path ? ~best : ~FRONTIER_NO_WINNER);
    valid = best != FRONTIER_NO_WINNER;
    AllMemoryBarrierWithGroupSync();
    if (valid) {
      parent = best / candidates;
      depth = packed_tree[uint(TreeIdx.Depth) * tree_slot_count + parent] + 1;
      token = candidate_ids[(depth - 1) * candidates + best % candidates];
      edge = path - asfloat(packed_tree[uint(TreeIdx.PathLogprobBits) * tree_slot_count + parent]);
      if (invocation == 0) {
        selector_frontier[best] = NEGATIVE_INFINITY;
      }
    }
  }
}

// The selector's corrections of every node's candidates: the node's token, the draft row of its depth and the
// candidate, multiplied and summed over the rank.
[[Kernel]] [[Public]]
func CandidateSelectorResiduals(
  Ptr<bf16, Access.Read> hidden,
  Ptr<bf16, Access.Read> predecessor_codebook,
  Ptr<bf16, Access.Read> successor_codebook,
  Ptr<uint, Access.Read> node_token_ids,
  Ptr<uint, Access.Read> node_metadata,
  Ptr<uint, Access.Read> candidate_ids,
  Ptr<bf16, Access.ReadWrite> residual_logits,
  uint rows,
  uint candidates,
  uint rank,
  [[Groups("rows")]] uint row,
  [[Threads("256")]] uint tid,
) {
  let invocation = subgroup_invocation();
  let token = node_token_ids[row];
  let depth = node_metadata[uint(MetadataIdx.Depth) * rows + row];
  for (uint candidate = 0; candidate < candidates; candidate++) {
    let index = row * candidates + candidate;
    let child = candidate_ids[index];
    var residual = 0.0;
    for (uint component = invocation; component < rank; component += SELECTOR_THREADS) {
      residual += predecessor_codebook[token * rank + component].toFloat() *
        hidden[depth * rank + component].toFloat() * successor_codebook[child * rank + component].toFloat();
    }
    residual = workgroup_reduce<Sum<float>, SELECTOR_THREADS>(residual);
    if (invocation == 0) {
      residual_logits[index] = bf16.fromFloat(residual);
    }
  }
}
