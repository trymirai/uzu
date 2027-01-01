#pragma once

#include <metal_stdlib>

#include "../../../../common/cache_control.h"
#include "../../../../common/thread_context.h"
#include "../../../../generated/gemm.h"
#include "../../../common/fragment.h"
#include "../../../common/quant_pack.h"
#include "../../../common/quant_unpack.h"
#include "../../../layout/mxu_tiled_layout.h"
#include "../schedules/tile_context.h"

using namespace metal;

namespace uzu {
namespace gemm {
namespace quantized {

namespace {

template <typename Fragment, typename Visitor>
static METAL_FUNC void for_each_fragment_row(Visitor visitor) {
  using Ops = typename Fragment::FragmentOpsType;
  METAL_PRAGMA_UNROLL
  for (ushort fragment_row = 0; fragment_row < Fragment::ROW_FRAGMENTS; ++fragment_row) {
    METAL_PRAGMA_UNROLL
    for (ushort row_slot = 0; row_slot < Ops::THREAD_ELEMENT_ROWS; ++row_slot) {
      const short row_offset =
          short(fragment_row * Ops::FRAGMENT_ROWS) + short(row_slot * Ops::THREAD_ELEMENT_ROW_STRIDE);
      visitor(fragment_row, row_slot, row_offset);
    }
  }
}

template <bool ALIGNED>
static METAL_FUNC short clamp_to_live_row(const short row_offset, const short row_limit) {
  return ALIGNED ? row_offset : min(row_offset, short(row_limit - 1));
}
} // namespace

template <typename T>
static METAL_FUNC T load_weight(const device T* ptr, bool stream) {
  return stream ? load_cache_control<CachePolicy::BypassL1L2>(ptr) : *ptr;
}

template <typename Fragment, bool ALIGNED, bool CODES_GROUPED_BY_NIBBLE>
METAL_FUNC Fragment
load_int8_tile(const device int8_t* src, const int row_stride, const short simdgroup_limit, const ushort simd_lane_id) {
  Fragment tile;
  if constexpr (CODES_GROUPED_BY_NIBBLE) {
    using Ops = typename Fragment::FragmentOpsType;
    const short2 position = Ops::get_position(simd_lane_id);
    const device int8_t* base = src + int(position.y) * row_stride + int(get_pack_factor<W4_BITS>()) * int(position.x);
    const short row_limit = simdgroup_limit - position.y;
    for_each_fragment_row<Fragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
      const vec<uint, Fragment::COL_FRAGMENTS> packed_chunk =
          *reinterpret_cast<const device vec<uint, Fragment::COL_FRAGMENTS>*>(
              base + int(clamp_to_live_row<ALIGNED>(row_offset, row_limit)) * row_stride
          );
      METAL_PRAGMA_UNROLL
      for (ushort fragment_column = 0; fragment_column < Fragment::COL_FRAGMENTS; ++fragment_column) {
        reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, fragment_column))[row_slot] =
            packed_chunk[fragment_column];
      }
    });
  } else {
    using Ops = typename Fragment::FragmentOpsType;
    static_assert(
        Ops::THREAD_ELEMENT_COLS == 4 && sizeof(packed_char4) == 4 && alignof(packed_char4) == 1,
        "INT8 fragments require four-byte, byte-aligned loads"
    );
    const short2 position = Ops::get_position(simd_lane_id);
    const device int8_t* base = src + int(position.y) * row_stride + int(position.x);
    const short row_limit = simdgroup_limit - position.y;
    for_each_fragment_row<Fragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
      METAL_PRAGMA_UNROLL
      for (ushort fragment_column = 0; fragment_column < Fragment::COL_FRAGMENTS; ++fragment_column) {
        const char4 codes = *reinterpret_cast<const device packed_char4*>(
            base + int(clamp_to_live_row<ALIGNED>(row_offset, row_limit)) * row_stride +
            int(fragment_column) * Ops::FRAGMENT_COLS
        );
        reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, fragment_column))[row_slot] =
            as_type<uint>(codes);
      }
    });
  }
  return tile;
}

template <typename Fragment, bool ALIGNED, bool CODES_GROUPED_BY_NIBBLE>
struct Int8Cursor {
  using Ops = typename Fragment::FragmentOpsType;
  UZU_CONST short BLOCK_K = short(Fragment::COL_FRAGMENTS * Ops::FRAGMENT_ROWS);

  struct PackedChunk {};

  const device int8_t* address;
  int row_stride;
  short simdgroup_limit;
  ushort simd_lane_id;
  GemmBLayout gemm_b_layout;
  uint chunk_stride;
  bool stream_weights;

  METAL_FUNC Fragment load(const uint chunk) const thread {
    const device int8_t* chunk_address = address + chunk * chunk_stride;
    if (gemm_b_layout == GemmBLayout::MxuTiled) {
      Fragment tile;
      const auto ptr = reinterpret_cast<const device uint4*>(chunk_address);
      uint4 low, high;
      if (stream_weights) {
        // Each lane owns two consecutive 16-byte packets. Lanes eight
        // apart are 16 packets apart. Exchange the middle two so each
        // streaming load reads complete 64-byte sectors.
        const bool upper = (simd_lane_id & 8u) != 0;
        const auto base = ptr - (upper ? 15u : 0u);
        const uint4 a = load_cache_control<CachePolicy::BypassL1L2>(base);
        const uint4 b = load_cache_control<CachePolicy::BypassL1L2>(base + 16u);
        const uint4 other = simd_shuffle_xor(upper ? a : b, 8);
        low = upper ? other : a;
        high = upper ? b : other;
      } else {
        low = ptr[0];
        high = ptr[1];
      }
      const uint words[8] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
      for_each_fragment_row<Fragment>([&](ushort fragment_row, ushort row_slot, short) {
        METAL_PRAGMA_UNROLL
        for (ushort fragment_column = 0; fragment_column < Fragment::COL_FRAGMENTS; ++fragment_column) {
          reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, fragment_column))[row_slot] =
              words[(fragment_row * Ops::THREAD_ELEMENT_ROWS + row_slot) * Fragment::COL_FRAGMENTS + fragment_column];
        }
      });
      return tile;
    }
    return load_int8_tile<Fragment, ALIGNED, CODES_GROUPED_BY_NIBBLE>(
        chunk_address,
        row_stride,
        simdgroup_limit,
        simd_lane_id
    );
  }

  METAL_FUNC void advance(const uint chunks) thread { address += chunks * chunk_stride; }

  METAL_FUNC void begin_k_group(const uint) thread {}
};

template <typename Fragment, typename Operand, bool ALIGNED>
struct PackedCursor {
  using Ops = typename Fragment::FragmentOpsType;
  UZU_CONST ushort BITS = Operand::BITS;
  UZU_CONST uint CODE_MASK = ((1u << BITS) - 1) * 0x01010101u;
  UZU_CONST short BLOCK_K = short(Fragment::COL_FRAGMENTS * Ops::FRAGMENT_ROWS);
  UZU_CONST bool HAS_ZERO_POINTS = Operand::SCHEME == GemmBPrologueKind::ScaleZeroPointDequant;

  UZU_CONST uint CHUNK_BYTES = uint(BLOCK_K) * uint(get_bytes_per_pack<BITS>()) / uint(get_pack_factor<BITS>());

  struct PackedChunk {
    UZU_CONST ushort WORD_COUNT = Fragment::ROW_FRAGMENTS * Ops::THREAD_ELEMENT_ROWS;
    uint words[WORD_COUNT];

    static constexpr ushort word_index(const ushort fragment_row, const ushort row_slot) {
      return fragment_row * Ops::THREAD_ELEMENT_ROWS + row_slot;
    }
  };

  const device uint8_t* current;
  int row_stride_bytes;
  short tile_row_limit;
  short2 position;
  bool signed_codes;
  const device uint8_t* zero_points;
  uint zero_point_group_stride_bytes;
  GemmBLayout gemm_b_layout;
  uint chunk_stride;
  bool stream_weights;

  METAL_FUNC PackedChunk fetch(const uint chunk_index) const thread {
    if (gemm_b_layout == GemmBLayout::MxuTiled) {
      if constexpr (BITS == 2) {
        const device uint8_t* lane_vector = current + (chunk_index & ~1u) * chunk_stride;
        const uint block_stride = MxuTiledLayout<BITS>::BLOCK_ROWS * uint(row_stride_bytes);
        PackedChunk packed_chunk;
        METAL_PRAGMA_UNROLL
        for (ushort fragment_row = 0; fragment_row < Fragment::ROW_FRAGMENTS; ++fragment_row) {
          const auto ptr = reinterpret_cast<const device uint4*>(lane_vector + fragment_row * block_stride);
          const uint4 vector = load_weight(ptr, stream_weights);
          const uint2 words = chunk_index % 2 ? vector.zw : vector.xy;
          packed_chunk.words[PackedChunk::word_index(fragment_row, 0)] = words.x;
          packed_chunk.words[PackedChunk::word_index(fragment_row, 1)] = words.y;
        }
        return packed_chunk;
      }
      const auto ptr = reinterpret_cast<const device uint4*>(current + chunk_index * chunk_stride);
      const uint4 words = load_weight(ptr, stream_weights);
      return {{words.x, words.y, words.z, words.w}};
    }
    // Padding decodes to zero after the optional sign flip and code-origin adjustment.
    const uint padding_word = (Operand::CODE_ORIGIN == 0) == signed_codes ? W4_SIGN_MASK : 0u;
    const device uint8_t* base =
        current + chunk_index * CHUNK_BYTES + int(position.y) * row_stride_bytes + int(position.x);
    const short row_limit = tile_row_limit - position.y;
    PackedChunk packed_chunk;
    for_each_fragment_row<Fragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
      uint word = padding_word;
      if (ALIGNED || row_offset < row_limit) {
        word = *reinterpret_cast<const device uint*>(base + int(row_offset) * row_stride_bytes);
      }
      packed_chunk.words[PackedChunk::word_index(fragment_row, row_slot)] = word;
    });
    return packed_chunk;
  }

  METAL_FUNC Fragment decode(const thread PackedChunk& packed_chunk) const thread {
    Fragment tile;
    for_each_fragment_row<Fragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
      const uint word =
          packed_chunk.words[PackedChunk::word_index(fragment_row, row_slot)] ^ (signed_codes ? W4_SIGN_MASK : 0u);
      if constexpr (BITS == 2) {
        METAL_PRAGMA_UNROLL
        for (ushort fragment_column = 0; fragment_column < Fragment::COL_FRAGMENTS; ++fragment_column) {
          reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, fragment_column))[row_slot] =
              (word >> (BITS * fragment_column)) & CODE_MASK;
        }
        return;
      }
      uint low = word & W4_NIBBLE_MASK;
      uint high = (word >> W4_BITS) & W4_NIBBLE_MASK;
      if constexpr (HAS_ZERO_POINTS) {
        const uint column = uint(position.y + row_offset);
        uint zero_point = 0;
        if (ALIGNED || short(column) < tile_row_limit) {
          // Hoisting these loads introduces register spills in the M5 fused-RHT specialization.
          const device volatile uint8_t* group = zero_points;
          zero_point = decode_zero_point<W4_BITS>(group[column / get_pack_factor<W4_BITS>()], column);
        }
        const uint origin_offset = (symmetric_zero_point<8>() - zero_point) * 0x01010101u;
        low = (low + origin_offset) ^ W8_SIGN_MASK;
        high = (high + origin_offset) ^ W8_SIGN_MASK;
      } else if constexpr (Operand::CODE_ORIGIN != 0) {
        low = as_type<uint>(as_type<char4>(low) - char4(char(Operand::CODE_ORIGIN)));
        high = as_type<uint>(as_type<char4>(high) - char4(char(Operand::CODE_ORIGIN)));
      }
      reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, 0))[row_slot] = low;
      reinterpret_cast<thread uint*>(&tile.fragment_at(fragment_row, 1))[row_slot] = high;
    });
    return tile;
  }

  METAL_FUNC Fragment load(const uint chunk) const thread { return decode(fetch(chunk)); }

  METAL_FUNC void advance(const uint chunks) thread { current += chunks * chunk_stride; }

  METAL_FUNC void begin_k_group(const uint k_offset) thread {
    if constexpr (HAS_ZERO_POINTS) {
      if (k_offset != 0) {
        zero_points += zero_point_group_stride_bytes;
      }
    }
  }
};

template <typename Core, typename LeftOperand, bool ALIGNED>
static METAL_FUNC auto make_left_cursor(
    const typename Core::LeftStorage source,
    const constant uzu::matmul::GemmParams* params,
    const schedules::TileContext tile,
    const thread ThreadContext& thread_context
) {
  using Fragment = uzu::matmul::Fragment<int8_t, Core::TILES_M, Core::TILES_K, typename Core::FragmentOps>;
  const device int8_t* origin = source.codes + size_t(tile.abs_row_base) * params->leading_dimension_a + tile.k_offset;
  return Int8Cursor<Fragment, ALIGNED, LeftOperand::GROUPED_BY_NIBBLE>{
      origin,
      int(params->leading_dimension_a),
      tile.simdgroup_limit_m,
      ushort(thread_context.simd_lane_id),
      GemmBLayout::RowMajor,
      uint(Int8Cursor<Fragment, ALIGNED, LeftOperand::GROUPED_BY_NIBBLE>::BLOCK_K),
      false
  };
}

template <typename Core, typename Operand, bool ALIGNED>
static METAL_FUNC auto make_right_cursor(
    const typename Core::RightStorage source,
    const constant uzu::matmul::GemmParams* params,
    const schedules::TileContext tile,
    const thread ThreadContext& thread_context
) {
  using Ops = uzu::matmul::MxuFragmentOps<>;
  using Fragment = uzu::matmul::Fragment<int8_t, Core::TILES_N, Core::TILES_K, Ops, uzu::matmul::ReadDirect, true>;
  const int row_stride_bytes =
      int(uint(params->K) * uint(get_bytes_per_pack<Operand::BITS>()) / uint(get_pack_factor<Operand::BITS>()));
  const device uint8_t* current =
      source.codes + size_t(tile.block_col + tile.tile_col_offset) * size_t(row_stride_bytes) +
      size_t(tile.k_offset) * size_t(get_bytes_per_pack<Operand::BITS>()) / size_t(get_pack_factor<Operand::BITS>());
  using Layout = MxuTiledLayout<Operand::BITS>;
  static_assert(Core::SIMDGROUP_BLOCK_N % Layout::BLOCK_ROWS == 0, "a simdgroup tile covers whole MxuTiled blocks");
  if (source.gemm_b_layout == GemmBLayout::MxuTiled) {
    constexpr uint LANE_VECTOR_K = Layout::LANE_VECTOR_CHUNKS * Operand::MMA_BLOCK_K;
    current = source.codes + size_t(tile.block_col + tile.tile_col_offset) * size_t(row_stride_bytes) +
              size_t(tile.k_offset / LANE_VECTOR_K) * Layout::BLOCK_CHUNK_BYTES +
              thread_context.simd_lane_id * Layout::LANE_BYTES;
  }

  if constexpr (Operand::BITS == 2 || Operand::BITS == 4) {
    static_assert(Core::TILES_K == get_pack_factor<Operand::BITS>(), "packed codes need one K fragment per code");
    using Cursor = PackedCursor<Fragment, Operand, ALIGNED>;
    const device uint8_t* zero_points = nullptr;
    const uint zero_point_group_stride_bytes = params->zero_point_group_stride / get_pack_factor<W4_BITS>();
    if constexpr (Cursor::HAS_ZERO_POINTS) {
      zero_points = source.zp() + (tile.k_offset / Operand::GROUP_SIZE) * zero_point_group_stride_bytes +
                    tile.absolute_column_base() / get_pack_factor<W4_BITS>();
    }
    return Cursor{
        current,
        row_stride_bytes,
        tile.simdgroup_limit_n,
        Ops::get_position(thread_context.simd_lane_id),
        source.signed_codes,
        zero_points,
        zero_point_group_stride_bytes,
        source.gemm_b_layout,
        source.gemm_b_layout == GemmBLayout::MxuTiled ? Layout::BLOCK_CHUNK_BYTES / Layout::LANE_VECTOR_CHUNKS
                                                      : Cursor::CHUNK_BYTES,
        source.stream_weights
    };
  } else {
    static_assert(Operand::BITS == 8, "integer tile cursors support 2-bit, 4-bit and 8-bit codes");
    const device int8_t* origin_int8 = reinterpret_cast<const device int8_t*>(current);
    using Cursor = Int8Cursor<Fragment, ALIGNED, false>;
    return Cursor{
        origin_int8,
        row_stride_bytes,
        tile.simdgroup_limit_n,
        ushort(thread_context.simd_lane_id),
        source.gemm_b_layout,
        source.gemm_b_layout == GemmBLayout::MxuTiled ? Layout::BLOCK_CHUNK_BYTES : uint(Cursor::BLOCK_K),
        source.stream_weights
    };
  }
}

} // namespace quantized
} // namespace gemm
} // namespace uzu
