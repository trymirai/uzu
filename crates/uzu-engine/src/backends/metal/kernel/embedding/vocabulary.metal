#include "../common/dsl.h"

PUBLIC KERNEL(MapTokenIds)(
    const device uint* ids,
    const device uint* mapping,
    device uint* output,
    constant uint& count,
    constant uint& vocab_size,
    uint i AXIS(count, 256)
) {
  const uint id = ids[i];
  output[i] = id < vocab_size ? mapping[id] : id;
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(GatherVocabularyLogits)(
    const device T* packed,
    const device uint* row_positions,
    device T* output,
    constant uint& vocab_size,
    constant uint& columns,
    constant uint& batch_size,
    uint token AXIS(columns, 256),
    uint batch AXIS(batch_size, 1)
) {
  output[batch * columns + token] = packed[batch * vocab_size + row_positions[token]];
}
