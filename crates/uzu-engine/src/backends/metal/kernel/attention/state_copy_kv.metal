#include "../common/dsl.h"
#include "kv_layout.h"

KERNEL(StateCopyKV)(
    const device uchar* src,
    device uchar* dst,
    constant uint& first,
    constant uint& rows,
    constant uint& head_dim,
    constant uint& heads,
    constant uint& layout,
    constant uint& scales,
    constant uint& values,
    constant uint& restore,
    const uint row GROUPS(rows),
    const uint thread_index THREADS(128)
) {
  const uzu::kv_layout::KVShape shape{head_dim, heads, static_cast<uzu::kv_layout::KVLayout>(layout)};
  const uint width = scales ? sizeof(bfloat) : head_dim;
  for (uint i = thread_index; i < heads * width; i += 128) {
    const uint head = i / width;
    const uint channel = i % width;
    const size_t physical = scales ? size_t(shape.scale_index(first + row, head)) * sizeof(bfloat) + channel
                                   : values ? shape.v_code_index(first + row, head, channel)
                                            : shape.k_code_index(first + row, head, channel);
    const size_t packed = size_t(row) * heads * width + i;
    dst[restore ? physical : packed] = src[restore ? packed : physical];
  }
}
