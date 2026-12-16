struct LogScalingParams {
  uint position_offset;
  float alpha;
  uint position_floor;
};

struct RelativeBiasParams {
  uint extent;
  float clip_threshold;
  float clip_epsilon;
};