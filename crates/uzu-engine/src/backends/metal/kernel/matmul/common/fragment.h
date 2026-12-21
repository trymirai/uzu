#pragma once

#include <metal_stdlib>

#include "../../common/integral_constant.h"
#include "../../common/thread_context.h"
#include "defines.h"

using namespace metal;

namespace uzu {
namespace matmul {

template <typename Ptr>
struct FragmentSource {
  Ptr base;
  int row_stride;
  int col_stride;
  short row_bound;
  short col_bound;
  bool ragged;

  METAL_FUNC FragmentSource advanced(int elements) const thread {
    FragmentSource out = *this;
    out.base += elements;
    return out;
  }

  METAL_FUNC FragmentSource bounded(short rows, short cols) const thread {
    FragmentSource out = *this;
    out.row_bound = rows;
    out.col_bound = cols;
    out.ragged = true;
    return out;
  }
};

template <typename Ptr>
METAL_FUNC FragmentSource<Ptr> fragment_source(Ptr base, int row_stride, int col_stride = 1) {
  return FragmentSource<Ptr>{base, row_stride, col_stride, 0, 0, false};
}

struct ReadDirect {};
struct ReadTranspose {};

template <
    typename T,
    ushort ROW_FRAGMENTS_,
    ushort COL_FRAGMENTS_,
    class Ops,
    class ReadPolicy = ReadDirect,
    bool MMA_TRANSPOSE_ = false>
struct Fragment {
  using FragmentOpsType = Ops;
  using ElementType = T;
  using ThreadVectorType = typename Ops::template ThreadVector<T>;

  static_assert(
      Ops::FRAGMENT_ROWS > 0 && Ops::FRAGMENT_COLS > 0,
      "Ops must expose positive FRAGMENT_ROWS/FRAGMENT_COLS"
  );
  static_assert(
      Ops::ELEMENTS_PER_THREAD == (Ops::FRAGMENT_ROWS * Ops::FRAGMENT_COLS) / METAL_SIMD_SIZE,
      "Ops::ELEMENTS_PER_THREAD must equal "
      "(FRAGMENT_ROWS * FRAGMENT_COLS) / METAL_SIMD_SIZE"
  );
  static_assert(
      sizeof(ThreadVectorType) == Ops::ELEMENTS_PER_THREAD * sizeof(T),
      "Ops::ThreadVector<T> must be tightly packed "
      "(elements() relies on it)"
  );

  UZU_CONST ushort ROW_FRAGMENTS = ROW_FRAGMENTS_;
  UZU_CONST ushort COL_FRAGMENTS = COL_FRAGMENTS_;

  UZU_CONST ushort FRAGMENT_ROWS = Ops::FRAGMENT_ROWS;
  UZU_CONST ushort FRAGMENT_COLS = Ops::FRAGMENT_COLS;

  UZU_CONST ushort NUM_FRAGS = ROW_FRAGMENTS * COL_FRAGMENTS;
  UZU_CONST ushort ELEMENTS_PER_FRAGMENT = NUM_FRAGS * Ops::ELEMENTS_PER_THREAD;
  UZU_CONST ushort ROW_REDUCE_LANE_XOR_0 = 1;
  UZU_CONST ushort ROW_REDUCE_LANE_XOR_1 = 8;
  UZU_CONST bool MMA_TRANSPOSE = MMA_TRANSPOSE_;

  ThreadVectorType fragment_data[NUM_FRAGS];

  METAL_FUNC static constexpr short2 get_position(const ushort simd_lane_id) { return Ops::get_position(simd_lane_id); }

  METAL_FUNC constexpr void clear() thread {
    METAL_PRAGMA_UNROLL
    for (ushort index = 0; index < NUM_FRAGS; ++index) {
      fragment_data[index] = ThreadVectorType(0);
    }
  }

  METAL_FUNC constexpr thread ThreadVectorType& fragment_at(const ushort row_index, const ushort col_index) thread {
    return fragment_data[row_index * COL_FRAGMENTS + col_index];
  }

  template <bool transpose>
  METAL_FUNC constexpr thread ThreadVectorType& fragment_at(
      const ushort row_index,
      const ushort col_index,
      metal::bool_constant<transpose>
  ) thread {
    if constexpr (transpose) {
      return fragment_at(col_index, row_index);
    } else {
      return fragment_at(row_index, col_index);
    }
  }

  METAL_FUNC thread ElementType* elements() thread { return reinterpret_cast<thread ElementType*>(fragment_data); }

  template <class Fn>
  METAL_FUNC void map(Fn fn) thread {
    thread ElementType* data = elements();
    METAL_PRAGMA_UNROLL
    for (ushort i = 0; i < ELEMENTS_PER_FRAGMENT; i++) {
      data[i] = ElementType(fn(data[i]));
    }
  }

  template <class Fn>
  METAL_FUNC void map_coords(const ushort simd_lane_id, Fn fn) thread {
    thread ElementType* data = elements();
    const short2 position = get_position(simd_lane_id);
    for_each_fragment([&](auto fragment_row, auto fragment_col) {
      const ushort frag_base = (fragment_row.value * COL_FRAGMENTS + fragment_col.value) * Ops::ELEMENTS_PER_THREAD;
      const short row_base = position.y + fragment_row.value * FRAGMENT_ROWS;
      const short col_base = position.x + fragment_col.value * FRAGMENT_COLS;
      METAL_PRAGMA_UNROLL
      for (ushort element_index = 0; element_index < Ops::ELEMENTS_PER_THREAD; ++element_index) {
        const short2 element_offset = Ops::get_element_offset(element_index);
        const short row = row_base + element_offset.y;
        const short col = col_base + element_offset.x;
        thread ElementType& value = data[frag_base + element_index];
        value = ElementType(fn(row, col, value));
      }
    });
  }

  template <class Fn, class... Fragments>
  METAL_FUNC static void zip_for_each_coord(const ushort simd_lane_id, Fn fn, thread Fragments&... fragments) {
    static_assert(sizeof...(Fragments) > 0, "zip_for_each_coord needs at least one fragment");
    static_assert(
        ((Fragments::ROW_FRAGMENTS == ROW_FRAGMENTS && Fragments::COL_FRAGMENTS == COL_FRAGMENTS &&
          metal::is_same_v<typename Fragments::FragmentOpsType, Ops>) &&
         ...),
        "zipped fragments must share this fragment's layout"
    );

    const short2 position = get_position(simd_lane_id);
    for_each_fragment([&](auto fragment_row, auto fragment_col) {
      const ushort frag_base = (fragment_row.value * COL_FRAGMENTS + fragment_col.value) * Ops::ELEMENTS_PER_THREAD;
      const short row_base = position.y + fragment_row.value * FRAGMENT_ROWS;
      const short col_base = position.x + fragment_col.value * FRAGMENT_COLS;
      METAL_PRAGMA_UNROLL
      for (ushort element_index = 0; element_index < Ops::ELEMENTS_PER_THREAD; ++element_index) {
        const short2 element_offset = Ops::get_element_offset(element_index);
        const short row = row_base + element_offset.y;
        const short col = col_base + element_offset.x;
        const ushort index = frag_base + element_index;
        fn(row, col, fragments.elements()[index]...);
      }
    });
  }

  // Indices address each lane's rows and columns.
  template <class Fn, class... Fragments>
  METAL_FUNC void for_each_lane(Fn fn, thread Fragments&... fragments) thread {
    static_assert(
        ((Fragments::ROW_FRAGMENTS == ROW_FRAGMENTS && Fragments::COL_FRAGMENTS == COL_FRAGMENTS &&
          metal::is_same_v<typename Fragments::FragmentOpsType, Ops>) &&
         ...),
        "zipped fragments must share this fragment's layout"
    );
    static_assert(Ops::THREAD_ELEMENT_ROWS * Ops::THREAD_ELEMENT_COLS == Ops::ELEMENTS_PER_THREAD);
    METAL_PRAGMA_UNROLL
    for (ushort tr = 0; tr < ROW_FRAGMENTS; ++tr) {
      METAL_PRAGMA_UNROLL
      for (ushort tc = 0; tc < COL_FRAGMENTS; ++tc) {
        METAL_PRAGMA_UNROLL
        for (ushort e = 0; e < Ops::ELEMENTS_PER_THREAD; ++e) {
          const ushort row = tr * Ops::THREAD_ELEMENT_ROWS + e / Ops::THREAD_ELEMENT_COLS;
          const ushort col = tc * Ops::THREAD_ELEMENT_COLS + e % Ops::THREAD_ELEMENT_COLS;
          const ushort index = (tr * COL_FRAGMENTS + tc) * Ops::ELEMENTS_PER_THREAD + e;
          fn(row, col, elements()[index], fragments.elements()[index]...);
        }
      }
    }
  }

  // Row lanes differ in bits {0,3} for both simdgroup and MXU layouts.
  template <typename Acc, class Fn>
  METAL_FUNC void row_reduce(thread Acc* out, const Acc identity, Fn op) thread {
    thread ElementType* data = elements();
    METAL_PRAGMA_UNROLL
    for (ushort tr = 0; tr < ROW_FRAGMENTS; ++tr) {
      METAL_PRAGMA_UNROLL
      for (ushort i = 0; i < Ops::THREAD_ELEMENT_ROWS; ++i) {
        Acc acc = identity;
        METAL_PRAGMA_UNROLL
        for (ushort tc = 0; tc < COL_FRAGMENTS; ++tc) {
          const ushort frag_base = (tr * COL_FRAGMENTS + tc) * Ops::ELEMENTS_PER_THREAD;
          METAL_PRAGMA_UNROLL
          for (ushort j = 0; j < Ops::THREAD_ELEMENT_COLS; ++j) {
            acc = op(acc, Acc(data[frag_base + i * Ops::THREAD_ELEMENT_COLS + j]));
          }
        }
        acc = op(acc, simd_shuffle_xor(acc, ROW_REDUCE_LANE_XOR_0));
        acc = op(acc, simd_shuffle_xor(acc, ROW_REDUCE_LANE_XOR_1));
        out[tr * Ops::THREAD_ELEMENT_ROWS + i] = acc;
      }
    }
  }

  template <typename Acc, class Fn>
  METAL_FUNC void map_rows(const thread Acc* row_vals, Fn fn) thread {
    thread ElementType* data = elements();
    METAL_PRAGMA_UNROLL
    for (ushort tr = 0; tr < ROW_FRAGMENTS; ++tr) {
      METAL_PRAGMA_UNROLL
      for (ushort i = 0; i < Ops::THREAD_ELEMENT_ROWS; ++i) {
        const Acc rv = row_vals[tr * Ops::THREAD_ELEMENT_ROWS + i];
        METAL_PRAGMA_UNROLL
        for (ushort tc = 0; tc < COL_FRAGMENTS; ++tc) {
          const ushort frag_base = (tr * COL_FRAGMENTS + tc) * Ops::ELEMENTS_PER_THREAD;
          METAL_PRAGMA_UNROLL
          for (ushort j = 0; j < Ops::THREAD_ELEMENT_COLS; ++j) {
            const ushort e = frag_base + i * Ops::THREAD_ELEMENT_COLS + j;
            data[e] = ElementType(fn(Acc(data[e]), rv));
          }
        }
      }
    }
  }

  template <class Ptr>
  METAL_FUNC void load_from(const ushort simd_lane_id, FragmentSource<Ptr> src) thread {
    if constexpr (metal::is_same_v<ReadPolicy, ReadTranspose> && Ops::READ_TRANSPOSE_SWAPS_SOURCE_STRIDES) {
      const int row_stride = src.row_stride;
      src.row_stride = src.col_stride;
      src.col_stride = row_stride;
      const short row_bound = src.row_bound;
      src.row_bound = src.col_bound;
      src.col_bound = row_bound;
    }

    if (src.ragged) {
      transfer<LOAD, SAFE>(
          simd_lane_id,
          src.base,
          src.row_stride,
          src.col_stride,
          src.row_bound,
          src.col_bound,
          Int<1>{},
          Int<1>{}
      );
    } else {
      transfer<LOAD, UNSAFE>(
          simd_lane_id,
          src.base,
          src.row_stride,
          src.col_stride,
          Int<0>{},
          Int<0>{},
          Int<1>{},
          Int<1>{}
      );
    }
  }

  template <
      class Ptr,
      class RowStride,
      class ColStride = Int<1>,
      class FragmentRowStride = Int<1>,
      class FragmentColStride = Int<1>>
  METAL_FUNC void store(
      const ushort simd_lane_id,
      Ptr destination,
      RowStride row_stride,
      ColStride col_stride = {},
      FragmentRowStride fragment_row_stride = {},
      FragmentColStride fragment_col_stride = {}
  ) thread {
    transfer<STORE, UNSAFE>(
        simd_lane_id,
        destination,
        row_stride,
        col_stride,
        Int<0>{},
        Int<0>{},
        fragment_row_stride,
        fragment_col_stride
    );
  }

  template <
      bool ALIGNED_M = false,
      bool ALIGNED_N = false,
      class Ptr,
      class FragmentRowStride = Int<1>,
      class FragmentColStride = Int<1>,
      class ColStride = Int<1>>
  METAL_FUNC void store_safe(
      const ushort simd_lane_id,
      Ptr destination,
      const int row_stride,
      const short2 tile_dimensions,
      FragmentRowStride fragment_row_stride = {},
      FragmentColStride fragment_col_stride = {},
      ColStride col_stride = {}
  ) thread {
    transfer<STORE, SAFE, ALIGNED_M, ALIGNED_N>(
        simd_lane_id,
        destination,
        row_stride,
        col_stride,
        tile_dimensions.y,
        tile_dimensions.x,
        fragment_row_stride,
        fragment_col_stride
    );
  }

  // Single-line load. `bounded` = true when the tile lies fully in the buffer, so
  // the load takes the fast path with no per-element clamping; false clamps to
  // (row_bound, col_bound).
  template <class Ptr>
  METAL_FUNC void load_maybe_bounded(
      const ushort simd_lane_id,
      Ptr base,
      int row_stride,
      bool bounded,
      short row_bound,
      short col_bound
  ) thread {
    FragmentSource<Ptr> src = fragment_source(base, row_stride);
    if (!bounded) {
      src = src.bounded(row_bound, col_bound);
    }
    load_from(simd_lane_id, src);
  }

  // Single-line store mirroring `load`: `bounded` = true stores the full tile;
  // false clamps to `tile_dimensions`.
  template <class Ptr>
  METAL_FUNC void store_maybe_bounded(
      const ushort simd_lane_id,
      Ptr destination,
      const int leading_dimension,
      bool bounded,
      const short2 tile_dimensions
  ) thread {
    if (!bounded) {
      store_safe(simd_lane_id, destination, leading_dimension, tile_dimensions);
    } else {
      store(simd_lane_id, destination, leading_dimension);
    }
  }

  template <ushort K_SLICES, ushort OUTPUT_GROUPS>
  METAL_FUNC bool reduce_k_slices(
      threadgroup ElementType* partials,
      const thread ThreadContext& thread_context,
      const bool half_m = false
  ) thread {
    if constexpr (K_SLICES == 1) {
      return true;
    } else {
      constexpr ushort ELEMENTS_PER_ROW = COL_FRAGMENTS * Ops::ELEMENTS_PER_THREAD;
      static_assert(ELEMENTS_PER_ROW % 2 == 0, "K-slice partials are stored as 2- or 4-wide vectors");
      constexpr ushort WIDTH = ELEMENTS_PER_ROW % 4 == 0 ? 4 : 2;
      constexpr ushort VECTORS_PER_ROW = ELEMENTS_PER_ROW / WIDTH;
      using Vector = metal::vec<ElementType, WIDTH>;
      const ushort k_slice = ushort(thread_context.simdgroup_index) / OUTPUT_GROUPS;
      const ushort output_group = ushort(thread_context.simdgroup_index) % OUTPUT_GROUPS;
      const ushort lane = ushort(thread_context.simd_lane_id);
      threadgroup Vector* group_partials = reinterpret_cast<threadgroup Vector*>(partials) +
                                           output_group * (K_SLICES - 1) * VECTORS_PER_ROW * METAL_SIMD_SIZE + lane;
      thread Vector* values = reinterpret_cast<thread Vector*>(elements());
      const ushort active_rows = (ROW_FRAGMENTS > 1 && half_m) ? ROW_FRAGMENTS / 2 : ROW_FRAGMENTS;
      METAL_PRAGMA_UNROLL
      for (ushort r = 0; r < active_rows; ++r) {
        if (r > 0) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const ushort base = r * VECTORS_PER_ROW;
        if (k_slice != 0) {
          METAL_PRAGMA_UNROLL
          for (ushort v = 0; v < VECTORS_PER_ROW; ++v) {
            if (ROW_FRAGMENTS == 1 && half_m && (v & 1) != 0)
              continue;
            group_partials[((k_slice - 1) * VECTORS_PER_ROW + v) * METAL_SIMD_SIZE] = values[base + v];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_slice == 0) {
          METAL_PRAGMA_UNROLL
          for (ushort slice = 1; slice < K_SLICES; ++slice) {
            METAL_PRAGMA_UNROLL
            for (ushort v = 0; v < VECTORS_PER_ROW; ++v) {
              if (ROW_FRAGMENTS == 1 && half_m && (v & 1) != 0)
                continue;
              values[base + v] += group_partials[((slice - 1) * VECTORS_PER_ROW + v) * METAL_SIMD_SIZE];
            }
          }
        }
      }
      return k_slice == 0;
    }
  }

private:
  UZU_CONST bool LOAD = true;
  UZU_CONST bool STORE = false;
  UZU_CONST bool SAFE = true;
  UZU_CONST bool UNSAFE = false;

  template <class Fn>
  METAL_FUNC static void for_each_fragment(Fn fn) {
    const_for_loop<0, ROW_FRAGMENTS, 1>([&](auto row_index) {
      const_for_loop<0, COL_FRAGMENTS, 1>([&](auto col_index) { fn(row_index, col_index); });
    });
  }

  template <
      bool IS_LOAD,
      bool IS_SAFE,
      bool ALIGNED_M = false,
      bool ALIGNED_N = false,
      class Ptr,
      class RowStride,
      class ColStride,
      class RowLimit,
      class ColLimit,
      class FragmentRowStride,
      class FragmentColStride>
  METAL_FUNC void transfer(
      const ushort simd_lane_id,
      Ptr ptr,
      RowStride row_stride,
      ColStride col_stride,
      RowLimit row_limit,
      ColLimit col_limit,
      FragmentRowStride fragment_row_stride,
      FragmentColStride fragment_col_stride
  ) thread {
    using U = PointerElementType<Ptr>;
    constexpr bool col_stride_is_one = metal::is_same_v<ColStride, Int<1>>;
    const short2 position = get_position(simd_lane_id);
    ptr += position.y * row_stride + position.x * col_stride;
    const auto local_row_limit = row_limit - position.y;
    const auto local_col_limit = col_limit - position.x;

    for_each_fragment([&](auto fragment_row, auto fragment_col) {
      thread auto& frag = fragment_at(fragment_row.value, fragment_col.value);
      const auto row_base = fragment_row.value * FRAGMENT_ROWS * fragment_row_stride;
      const auto col_base = fragment_col.value * FRAGMENT_COLS * fragment_col_stride;

      METAL_PRAGMA_UNROLL
      for (ushort element_index = 0; element_index < Ops::ELEMENTS_PER_THREAD; element_index++) {
        const short2 element_offset = Ops::get_element_offset(element_index);
        const auto row = row_base + element_offset.y;
        const auto col = col_base + element_offset.x;
        const auto offset = col_stride_is_one ? (row * row_stride + col) : (row * row_stride + col * col_stride);

        if constexpr (IS_LOAD) {
          if constexpr (IS_SAFE) {
            const bool in_bounds = (ALIGNED_M || row < local_row_limit) && (ALIGNED_N || col < local_col_limit);
            frag[element_index] = in_bounds ? static_cast<T>(ptr[offset]) : T(0);
          } else {
            frag[element_index] = static_cast<T>(ptr[offset]);
          }
        } else {
          if constexpr (IS_SAFE) {
            if ((ALIGNED_M || row < local_row_limit) && (ALIGNED_N || col < local_col_limit)) {
              ptr[offset] = static_cast<U>(frag[element_index]);
            }
          } else {
            ptr[offset] = static_cast<U>(frag[element_index]);
          }
        }
      }
    });
  }
};

template <typename T, ushort ROWS, ushort COLS, class Ops, class Generator>
struct GeneratedFragment {
  using ElementType = T;
  using FragmentOpsType = Ops;
  using ThreadVectorType = typename Ops::template ThreadVector<T>;
  UZU_CONST ushort ROW_FRAGMENTS = ROWS;
  UZU_CONST ushort COL_FRAGMENTS = COLS;
  UZU_CONST bool MMA_TRANSPOSE = false;
  Generator generator;

  METAL_FUNC ThreadVectorType fragment_at(const ushort row, const ushort col) const thread {
    return generator(row, col);
  }
};

template <class Ops, class Read>
struct OperandFragmentTraits {
  UZU_CONST bool READ_TRANSPOSE = metal::is_same_v<Read, ReadTranspose>;
  UZU_CONST bool MMA_TRANSPOSE = READ_TRANSPOSE && !Ops::READ_TRANSPOSE_SWAPS_SOURCE_STRIDES;
};

template <typename T, ushort ROW_FRAGMENTS, ushort COL_FRAGMENTS, class Ops, class Read = ReadDirect>
using OperandFragment = Fragment<
    T,
    OperandFragmentTraits<Ops, Read>::MMA_TRANSPOSE ? COL_FRAGMENTS : ROW_FRAGMENTS,
    OperandFragmentTraits<Ops, Read>::MMA_TRANSPOSE ? ROW_FRAGMENTS : COL_FRAGMENTS,
    Ops,
    Read,
    OperandFragmentTraits<Ops, Read>::MMA_TRANSPOSE>;

template <class OutputFragment, class LeftFragment, class RightFragment>
METAL_FUNC void fragment_mma(thread OutputFragment& output, thread LeftFragment& left, thread RightFragment& right) {
  static_assert(
      metal::is_same_v<typename OutputFragment::FragmentOpsType, typename LeftFragment::FragmentOpsType> &&
          metal::is_same_v<typename OutputFragment::FragmentOpsType, typename RightFragment::FragmentOpsType>,
      "fragment_mma requires output, left, and right fragments to use the same FragmentOps"
  );
  OutputFragment::FragmentOpsType::template fragment_mma<LeftFragment::MMA_TRANSPOSE, RightFragment::MMA_TRANSPOSE>(
      output,
      left,
      right
  );
}

} // namespace matmul
} // namespace uzu
