enum ActivationTransformOp : uint32_t {
  InputRht = 0,
  OutputRht = 1,
  Quantize = 2,
  QuantizeWithGroupSums = 3,
  PackHalf = 4,
  PairRows = 5,
};

static const uint PAIRED_ROWS_SUM_COLUMNS = 512;