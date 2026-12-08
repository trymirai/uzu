// Storage format used by the input embedding lookup kernel.
enum EmbeddingTableKind : uint32_t {
  Dense = 0,
  Quantized = 1,
  D4S4 = 2,
};