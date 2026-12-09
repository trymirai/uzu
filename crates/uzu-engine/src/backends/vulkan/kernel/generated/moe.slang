enum MoeExpertFormat : uint32_t {
  MiraiM = 0,
  MiraiS = 1,
  Nvfp4 = 2,
  // Tail-biting trellis experts: `load_tail_biting_projection` in `encodable_block/mlp/moe.rs` has the buffers.
  TailBitingTrellis = 3,
};

enum MoeRoutingMode : uint32_t {
  Softmax = 0,
  Sigmoid = 1,
  SigmoidBiasGating = 2,
  SigmoidBiasWeights = 3,
  SigmoidBiasBoth = 4,
};