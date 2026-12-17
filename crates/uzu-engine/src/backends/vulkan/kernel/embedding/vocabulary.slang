import definitions;

[[Public]] [[Kernel]] func MapTokenIds(
  Ptr<uint, Access.Read> ids,
  Ptr<uint, Access.Read> mapping,
  Ptr<uint, Access.ReadWrite> output,
  uint count,
  uint vocab_size,
  [[Axis("count", "256")]] uint i,
) {
  let id = ids[i];
  output[i] = id < vocab_size ? mapping[id] : id;
}

[[Variants("T", "float, bf16")]]
[[Public]] [[Kernel]] func GatherVocabularyLogits<T: IStorageFloat>(
  Ptr<T, Access.Read> packed,
  Ptr<uint, Access.Read> row_positions,
  Ptr<T, Access.ReadWrite> output,
  uint vocab_size,
  uint columns,
  uint batch_size,
  [[Axis("columns", "256")]] uint token,
  [[Axis("batch_size", "1")]] uint batch,
) {
  output[batch * columns + token] = packed[batch * vocab_size + row_positions[token]];
}
