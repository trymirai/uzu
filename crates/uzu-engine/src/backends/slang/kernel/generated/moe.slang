enum MoeExpertFormat : uint32_t {
  MiraiM = 0,
  Nvfp4 = 1,
};

enum MoeRoutingMode : uint32_t {
  Softmax = 0,
  Sigmoid = 1,
  SigmoidBiasGating = 2,
  SigmoidBiasWeights = 3,
  SigmoidBiasBoth = 4,
};