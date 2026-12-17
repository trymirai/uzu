struct MoeTailBitingExpert {
  uint code_offset_words;
  uint bits;
  float center;
  float code_scale;
};

enum MoeExpertFormat : uint32_t {
  MiraiM = 0,
  MiraiS = 1,
  Nvfp4 = 2,
};

enum MoeRoutingMode : uint32_t {
  Softmax = 0,
  Sigmoid = 1,
  SigmoidBiasGating = 2,
  SigmoidBiasWeights = 3,
  SigmoidBiasBoth = 4,
};