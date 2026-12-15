#pragma once

#include "../common/conversion.h"
#include "../common/thread_context.h"
#include "../generated/attention.h"
#include "../generated/trie.h"
#include "../matmul/common/fragment.h"
#include "kv_layout.h"
#include "mask.h"
#include "matrix_layout.h"
#include "rotated_output.h"

using namespace uzu::matmul;

template <class Ops, int DEPTH_FRAGMENTS>
METAL_FUNC void prepare_queries(
    const device int8_t* query_codes,
    threadgroup uint4* staged_query,
    uint query_row_base,
    uint query_row_step,
    uint num_query_rows,
    uint query_row_stride,
    uint lane,
    uint channel_slice
) {
  // Padding rows reread the last real row.
  const short2 query_position = Ops::get_position(lane);
  const uint query_row = query_row_base + uint(query_position.y) * query_row_step;
  const uint last_query_row = num_query_rows - 1u;
  const device int8_t* query_row0 =
      query_codes + size_t(min(query_row, last_query_row)) * query_row_stride + uint(query_position.x);
  const device int8_t* query_row1 =
      query_codes +
      size_t(min(query_row + uint(Ops::THREAD_ELEMENT_ROW_STRIDE) * query_row_step, last_query_row)) *
          query_row_stride +
      uint(query_position.x);
  constexpr int SLICE_PAIRS = DEPTH_FRAGMENTS / 2;
  METAL_PRAGMA_UNROLL
  for (int slice_pair = 0; slice_pair < SLICE_PAIRS; ++slice_pair) {
    const int query_fragment = (int(channel_slice) * SLICE_PAIRS + slice_pair) * 2;
    uint4 packed_queries;
    packed_queries.x = *reinterpret_cast<const device uint*>(query_row0 + query_fragment * int(Ops::FRAGMENT_COLS));
    // The narrow tile has no second row: its two fragments are x and y.
    if constexpr (Ops::THREAD_ELEMENT_ROWS == 1) {
      packed_queries.y =
          *reinterpret_cast<const device uint*>(query_row0 + (query_fragment + 1) * int(Ops::FRAGMENT_COLS));
    } else {
      packed_queries.y = *reinterpret_cast<const device uint*>(query_row1 + query_fragment * int(Ops::FRAGMENT_COLS));
      packed_queries.z =
          *reinterpret_cast<const device uint*>(query_row0 + (query_fragment + 1) * int(Ops::FRAGMENT_COLS));
      packed_queries.w =
          *reinterpret_cast<const device uint*>(query_row1 + (query_fragment + 1) * int(Ops::FRAGMENT_COLS));
    }
    staged_query[(int(channel_slice) * SLICE_PAIRS + slice_pair) * METAL_SIMD_SIZE] = packed_queries;
  }
}

template <class OutputFragment>
struct AttentionMatrixSoftmax {
  using AccumType = typename OutputFragment::ElementType;
  UZU_CONST int ROWS_PER_LANE = OutputFragment::FragmentOpsType::THREAD_ELEMENT_ROWS;
  // Lazy rescale (FlashAttention-4): raise the running max only after an increase of 8 (2^8).
  UZU_CONST AccumType RESCALE_THRESHOLD = 8.0f;

  OutputFragment output;
  AccumType running_max[2] = {metal::numeric_limits<AccumType>::lowest(), metal::numeric_limits<AccumType>::lowest()};
  AccumType denominator[2] = {};
  AccumType value_bias[2] = {};

  // Row 1 is padding; its state is never updated.
  bool skip_padding;

  METAL_FUNC AttentionMatrixSoftmax(bool skip_padding) thread : skip_padding(skip_padding) { output.clear(); }

  METAL_FUNC void rescale(const threadgroup float4* slot_stats, uint blocks_in_step, uint stat_rows) thread {
    AccumType step_max[2] = {running_max[0], running_max[1]};
    for (uint published_block = 0; published_block < blocks_in_step; ++published_block) {
      const float4 block_stats = slot_stats[published_block * stat_rows];
      step_max[0] = metal::max(step_max[0], block_stats.x);
      if (!skip_padding)
        step_max[ROWS_PER_LANE - 1] = metal::max(step_max[ROWS_PER_LANE - 1], block_stats.z);
    }
    if (step_max[0] > running_max[0] + RESCALE_THRESHOLD || step_max[1] > running_max[1] + RESCALE_THRESHOLD) {
      AccumType rescale[ROWS_PER_LANE];
      METAL_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_LANE; ++row) {
        const AccumType next_max =
            step_max[row] > running_max[row] + RESCALE_THRESHOLD ? step_max[row] : running_max[row];
        rescale[row] = fast::exp2(running_max[row] - next_max);
        running_max[row] = next_max;
        denominator[row] *= rescale[row];
        value_bias[row] *= rescale[row];
      }
      output.map_rows(rescale, [](AccumType value, AccumType factor) UZU_ALWAYS_INLINE { return value * factor; });
    }
  }
};

template <
    typename ScaleType,
    uint HEAD_DIM,
    uint NUM_SIMDGROUPS,
    bool IS_SPARSE,
    bool NARROW,
    typename SelectedBlocks,
    typename WaitForSelection>
METAL_FUNC void attention_matrix_mxu(
    const device int8_t* query_codes,
    const device ScaleType* query_scales,
    const device int8_t* key_codes,
    const device ScaleType* key_scales,
    const device uchar* value_codes,
    const device ScaleType* value_scales,
    const device uzu::trie::TrieNode* trie,
    const constant uzu::ring::RingParams& ring_params,
    const constant uint& sliding_window_size,
    bool is_causal,
    bool is_kv_cache_ring,
    bool is_sliding_window,
    device bfloat* partial_values,
    device float* partial_maxima,
    device float* partial_denominators,
    device bfloat* output,
    const device bfloat* gate,
    uint gate_row_stride,
    const device bfloat* sinks,
    const constant uzu::attention::AttnParams& params,
    uint query_tiles,
    uint num_splits,
    uint split_base,
    uint trie_nodes,
    bool mask_free,
    bool is_trie,
    bool is_split,
    bool has_gate,
    bool has_sinks,
    SelectedBlocks selected_blocks,
    uint blocks_per_query,
    uint compression_ratio,
    bool skip_padding,
    uint num_kv_heads,
    threadgroup float* probability_exchange,
    threadgroup uint2* row_windows,
    threadgroup uint4* tile_scratch,
    ThreadContext thread_context,
    uint tile_split_index,
    uint kv_head_index,
    bool score_partial_first,
    WaitForSelection wait_for_selection
) {
  using Layout = AttentionMatrixLayout<
      uzu::kv_layout::TILE_KEYS,
      HEAD_DIM,
      HEAD_DIM / uzu::kv_layout::SLICE_DIMS,
      true,
      NUM_SIMDGROUPS>;
  using Scratch = AttentionMatrixScratch<HEAD_DIM, true, NUM_SIMDGROUPS>;
  // NARROW (skip_padding, Apple11+): queries and scores on the 8-row tile; keys and values keep their 16x16 fragments.
  using KeyOps = typename Layout::Ops;
  using Ops = metal::conditional_t<NARROW, MxuFragmentOps<true, true>, KeyOps>;
  using AccumType = float;

  constexpr uint DEPTH_SLICES = HEAD_DIM / uzu::kv_layout::SLICE_DIMS;

  constexpr int KEY_FRAGMENTS = int(uzu::kv_layout::TILE_KEYS) / Ops::FRAGMENT_COLS;
  constexpr int DEPTH_FRAGMENTS = Layout::SLICE_COLS / Ops::FRAGMENT_COLS;
  constexpr int VALUE_FRAGMENTS = Layout::SLICE_COLS / Ops::FRAGMENT_COLS;
  constexpr int FRAGMENTS_PER_PANEL = 2;
  constexpr int VALUE_PANELS = VALUE_FRAGMENTS / FRAGMENTS_PER_PANEL;
  constexpr int ROWS_PER_LANE = Ops::THREAD_ELEMENT_ROWS;
  constexpr int KEYS_PER_LANE = KEY_FRAGMENTS * Ops::THREAD_ELEMENT_COLS;
  constexpr uint STAT_ROWS = uint(Ops::FRAGMENT_ROWS / ROWS_PER_LANE);

  static_assert(KEY_FRAGMENTS == 2, "probabilities pack two key fragments");
  static_assert(ROWS_PER_LANE == (NARROW ? 1 : 2), "stats pack two rows per lane");
  static_assert(!NARROW || IS_SPARSE, "the narrow tile holds the GQA rows of a sparse tile");
  constexpr int PADDING_ROW = 1;
  static_assert(Ops::THREAD_ELEMENT_ROW_STRIDE * ROWS_PER_LANE == Ops::FRAGMENT_ROWS, "row 1 must be the second half");

  // P is stored as u8: p_code = rint(255 * exp2(scores - block_max)), so p = p_code / 255.
  constexpr AccumType PROBABILITY_CODE_MAX = static_cast<AccumType>(metal::numeric_limits<uchar>::max());

  using ScoreFragment = Fragment<AccumType, 1, KEY_FRAGMENTS, Ops>;
  using ProbabilityFragment = Fragment<uchar, 1, KEY_FRAGMENTS, Ops>;

  const ushort lane = ushort(thread_context.simd_lane_id);
  const ushort query_band = ushort(thread_context.simdgroup_index) / ushort(DEPTH_SLICES);
  const ushort channel_slice = ushort(thread_context.simdgroup_index) % ushort(DEPTH_SLICES);

  const uint query_tile_index = tile_split_index % query_tiles;
  const uint split_index = split_base + tile_split_index / query_tiles;

  const uint query_row_step = IS_SPARSE ? params.q_len : 1u;
  const uint num_query_rows =
      IS_SPARSE ? (params.gqa_factor - 1u) * params.q_len + query_tile_index + 1u : params.gqa_factor * params.q_len;
  const uint query_row_base =
      IS_SPARSE ? query_tile_index
                : query_tile_index * uint(Layout::BLOCK_ROWS) + uint(query_band) * uint(Layout::TILE_ROWS);

  const uint channel_offset = uint(channel_slice) * uint(Layout::SLICE_COLS);

  const size_t query_group_offset = size_t(kv_head_index) * params.q_strides[1];
  query_codes += query_group_offset;

  AttentionMatrixSoftmax<Fragment<AccumType, 1, VALUE_FRAGMENTS, Ops>> softmax(skip_padding);

  const uint prefix_length = params.q_off;
  const uint key_length = params.k_len;
  const short2 score_position = ScoreFragment::get_position(lane);
  const uint lane_rows[2] = {
      uint(score_position.y) * query_row_step,
      (uint(score_position.y) + uint(Ops::THREAD_ELEMENT_ROW_STRIDE)) * query_row_step
  };
  const uint lane_key = uzu::kv_layout::column_key(uint(score_position.x));
  auto lane_column_key = [&](uint lane_col) UZU_ALWAYS_INLINE {
    return lane_key + uzu::kv_layout::column_key(
                          lane_col / Ops::THREAD_ELEMENT_COLS * Ops::FRAGMENT_COLS + lane_col % Ops::THREAD_ELEMENT_COLS
                      );
  };
  const uint query_band_offset = uint(query_band) * uint(Layout::TILE_ROWS);
  const uint ring_offset = is_kv_cache_ring ? ring_params.ring_offset : 0u;
  const KeyWindow window = KeyWindow::make(is_causal, is_sliding_window, sliding_window_size);
  if (!IS_SPARSE && !mask_free && score_position.x == 0) {
    METAL_PRAGMA_UNROLL
    for (ushort row = 0; row < ROWS_PER_LANE; ++row) {
      const uint query_index = (query_row_base + lane_rows[row]) % params.q_len;
      const uint position = is_trie && is_sliding_window ? trie[query_index].height : query_index;
      row_windows[query_band_offset + lane_rows[row]] =
          uint2(window.oldest_visible(prefix_length, position), query_index);
    }
  }

  const SparseKeys<SelectedBlocks> sparse_keys(
      selected_blocks,
      blocks_per_query,
      compression_ratio,
      trie,
      trie_nodes,
      prefix_length,
      query_tile_index,
      IS_SPARSE && is_trie
  );
  const uint tile_first_row = query_tile_index * uint(Layout::BLOCK_ROWS);
  const uint tile_last_row = min(tile_first_row + uint(Layout::BLOCK_ROWS) - 1u, num_query_rows - 1u);
  constexpr uint BLOCK_KEYS = uzu::kv_layout::TILE_KEYS;
  const VisibleKeyBlocks visible = VisibleKeyBlocks::make<BLOCK_KEYS>(
      window,
      is_causal,
      prefix_length,
      ring_offset,
      IS_SPARSE || !(is_kv_cache_ring || is_sliding_window),
      tile_query_range(tile_first_row, tile_last_row, params.q_len, is_trie)
  );
  const uint total = IS_SPARSE ? div_ceil(sparse_keys.key_count(), BLOCK_KEYS) : visible.count_until(params.nk);
  const uint2 split_blocks = visible.split(total, split_index, num_splits);
  const uint first_block = split_blocks.x;
  const uint block_count = split_blocks.y - first_block;

  const AccumType log2_attention_scale = AccumType(params.scale) * AccumType(M_LOG2E_F);

  const uzu::kv_layout::KVShape shape{HEAD_DIM, num_kv_heads, uzu::kv_layout::KVLayout::MxuTiled};

  AccumType query_score_scales[ROWS_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (int row = 0; row < ROWS_PER_LANE; ++row) {
    const uint query_row = min(query_row_base + lane_rows[row], num_query_rows - 1u);
    query_score_scales[row] = AccumType(query_scales[query_group_offset / HEAD_DIM + query_row]) * log2_attention_scale;
  }

  threadgroup uchar* code_slot = reinterpret_cast<threadgroup uchar*>(probability_exchange);
  threadgroup float* stat_slot = probability_exchange + Scratch::STATS_OFFSET;
  const ushort band_first_simdgroup = query_band * ushort(int(DEPTH_SLICES));

  threadgroup uchar* const lane_codes = code_slot + uint(band_first_simdgroup) * uint(Layout::SCORE_TILE_ELEMENTS) +
                                        uint(lane) * uzu::kv_layout::LANE_BYTES;
  threadgroup float4* const lane_stats = reinterpret_cast<threadgroup float4*>(stat_slot) +
                                         uint(band_first_simdgroup) * STAT_ROWS + uint(score_position.y);
  threadgroup float2* const lane_sums =
      reinterpret_cast<threadgroup float2*>(probability_exchange + Scratch::SUMS_OFFSET) +
      uint(band_first_simdgroup) * STAT_ROWS + uint(score_position.y);
  uint slot_offset = 0u;

  threadgroup uint4* const staged_query =
      tile_scratch + uint(query_band) * uint(Scratch::QUERY_VECTORS_PER_BAND) + uint(lane);
  threadgroup uint* const slot_lists = reinterpret_cast<threadgroup uint*>(row_windows);
  constexpr int LANE_KEYS = int(uzu::kv_layout::LANE_KEYS);
  constexpr int KEY_PAIRS = LANE_KEYS / int(uzu::kv_layout::PAIR_KEYS);
  const uint lane_first_key = uzu::kv_layout::lane_first_key(lane);
  const uint lane_channel = uzu::kv_layout::lane_channel(lane);
  const bool gather_codes = IS_SPARSE && is_trie;
  const uint first_key_offset = (uint)shape.k_code_index(lane_first_key, kv_head_index, lane_channel);
  uint first_value_offsets[KEY_PAIRS];
  METAL_PRAGMA_UNROLL
  for (int pair = 0; pair < KEY_PAIRS; ++pair) {
    first_value_offsets[pair] = (uint)shape.v_code_index(
        lane_first_key + uint(pair) * uzu::kv_layout::PAIR_KEYS,
        kv_head_index,
        channel_offset + lane_channel
    );
  }
  const uint head_scale_base = shape.scale_index(0u, kv_head_index);
  // Each simdgroup publishes its key slots' scale terms after the staged queries.
  threadgroup float4* const key_scale_terms =
      reinterpret_cast<threadgroup float4*>(tile_scratch + Scratch::QUERY_VECTORS) +
      uint(channel_slice) * uzu::kv_layout::TILE_KEYS;
  // Code offset = key part + channel part.
  const uint k_channel_offset = (uint)shape.k_code_index(0u, 0u, lane_channel);
  const uint v_channel_offset = (uint)shape.v_code_index(0u, 0u, channel_offset + lane_channel);
  auto compute_probabilities = [&](uint block_index,
                                   uint channel_slice,
                                   threadgroup float4* slot_stats,
                                   threadgroup float2* slot_sums,
                                   threadgroup uchar* slot_codes,
                                   threadgroup uint* step_slots) UZU_ALWAYS_INLINE {
    const uint key_block = visible.block_at(first_block + block_index + uint(channel_slice));
    const uint key_base = key_block * uint(uzu::kv_layout::TILE_KEYS);

    uint lane_slot = uint(uzu::kv_layout::NO_KEY_SLOT);
    uint4 key_offsets(first_key_offset + key_block * shape.block_stride());
    if constexpr (IS_SPARSE) {
      lane_slot = sparse_keys.slot(key_base + uint(lane));
      const uint lane_address = slot_address(lane_slot);
      const uint lane_key_offset = (uint)shape.k_code_index(lane_address, kv_head_index, 0u);
      // step_slots holds the V key part; readers add their channel part.
      step_slots[uint(channel_slice) * uint(uzu::kv_layout::TILE_KEYS) + uint(lane)] =
          (uint)shape.v_code_index(lane_address, kv_head_index, 0u);
      METAL_PRAGMA_UNROLL
      for (uint key = 0; key < uint(LANE_KEYS); ++key) {
        key_offsets[key] = simd_shuffle(lane_key_offset, ushort(lane_first_key + key)) + k_channel_offset;
      }
    }

    ScoreFragment scores;

    // Q x K^T (int8).
    Fragment<int, 1, KEY_FRAGMENTS, Ops> score;
    score.clear();
    for (int depth_slice = 0; depth_slice < int(DEPTH_SLICES); ++depth_slice) {
      METAL_PRAGMA_UNROLL
      for (int slice_fragment = 0; slice_fragment < DEPTH_FRAGMENTS; slice_fragment += 2) {
        const int depth_fragment = depth_slice * DEPTH_FRAGMENTS + slice_fragment;
        using QueryVector = typename Ops::template ThreadVector<int8_t>;
        using CodeVector = typename KeyOps::template ThreadVector<int8_t>;
        OperandFragment<int8_t, 1, 2, Ops> query_fragments;
        const uint4 packed_queries = staged_query[(depth_fragment / 2) * METAL_SIMD_SIZE];
        if constexpr (NARROW) {
          query_fragments.fragment_data[0] = as_type<QueryVector>(packed_queries.x);
          query_fragments.fragment_data[1] = as_type<QueryVector>(packed_queries.y);
        } else {
          query_fragments.fragment_data[0] = as_type<QueryVector>(packed_queries.xy);
          query_fragments.fragment_data[1] = as_type<QueryVector>(packed_queries.zw);
        }
        OperandFragment<int8_t, 2, 2, KeyOps, ReadTranspose> key_fragments;
        METAL_PRAGMA_UNROLL
        for (int pair_index = 0; pair_index < 2; ++pair_index) {
          const int fragment_offset = (depth_fragment + pair_index) * int(uzu::kv_layout::BLOCK_FRAGMENT_BYTES);
          const uint4 packed_keys = uzu::kv_layout::load_code_words(
              reinterpret_cast<const device uchar*>(key_codes) + fragment_offset,
              key_offsets,
              gather_codes
          );
          key_fragments.fragment_data[pair_index] = as_type<CodeVector>(uint2(packed_keys.x, packed_keys.y));
          key_fragments.fragment_data[2 + pair_index] = as_type<CodeVector>(uint2(packed_keys.z, packed_keys.w));
        }
        simdgroup_barrier(mem_flags::mem_none);
        fragment_mma(score, query_fragments, key_fragments);
      }
    }

    const int lane_scale =
        lane_slot < params.k_len ? int(shape.scale_index(lane_slot, kv_head_index)) : uzu::kv_layout::NO_KEY_SLOT;
    // Half tiles: the slot owner computes its key's scale terms once (full tiles keep the shuffles).
    if constexpr (IS_SPARSE) {
      if (skip_padding) {
        // Zero, -inf, zero keep an invalid key's score at -inf.
        const bool valid = lane_slot < params.k_len;
        const uint scale_index = valid ? shape.scale_index(lane_slot, kv_head_index) : 0u;
        const float value_scale = float(value_scales[scale_index]);
        key_scale_terms[lane] = float4(
            valid ? float(key_scales[scale_index]) : 0.0f,
            valid ? metal::precise::log2(value_scale) : -INFINITY,
            valid ? metal::precise::divide(1.0f, value_scale) : 0.0f,
            0.0f
        );
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Dequantize scores to log2 units.
    AccumType key_scale_values[KEYS_PER_LANE];
    AccumType log2_value_scales[KEYS_PER_LANE];
    AccumType inverse_value_scales[KEYS_PER_LANE];
    uint key_positions[KEYS_PER_LANE];
    {
      METAL_PRAGMA_UNROLL
      for (int fragment_col = 0; fragment_col < KEY_FRAGMENTS; ++fragment_col) {
        METAL_PRAGMA_UNROLL
        for (int column = 0; column < Ops::THREAD_ELEMENT_COLS; ++column) {
          const int lane_col = fragment_col * Ops::THREAD_ELEMENT_COLS + column;
          const int scale_col = fragment_col * Ops::FRAGMENT_COLS + column;
          uint scale_index;
          bool valid;
          if constexpr (IS_SPARSE) {
            if (skip_padding) {
              const float4 terms = key_scale_terms[lane_column_key(lane_col)];
              key_scale_values[lane_col] = terms.x;
              log2_value_scales[lane_col] = terms.y;
              inverse_value_scales[lane_col] = terms.z;
              continue;
            }
            const int column_scale = simd_shuffle(lane_scale, ushort(lane_column_key(lane_col)));
            scale_index = uint(max(column_scale, 0));
            valid = column_scale >= 0;
          } else {
            scale_index =
                head_scale_base + key_block * shape.scale_block_stride() + uint(score_position.x) + uint(scale_col);
            key_positions[lane_col] =
                position_of_key(key_base + lane_column_key(lane_col), key_length, prefix_length, ring_offset);
            valid = mask_free || key_positions[lane_col] != INVALID_POSITION;
          }
          // Zero so masked scores stay -inf.
          key_scale_values[lane_col] =
              metal::select(AccumType(0), AccumType(key_scales[scale_index]), !IS_SPARSE || valid);
          const float value_scale = float(value_scales[scale_index]);
          log2_value_scales[lane_col] = valid ? metal::precise::log2(value_scale) : (IS_SPARSE ? -INFINITY : 0.0f);
          inverse_value_scales[lane_col] = valid ? metal::precise::divide(1.0f, value_scale) : 0.0f;
        }
      }
    }
    scores.for_each_lane(
        [&](ushort row, ushort column, thread AccumType& value, thread int& integer_score) UZU_ALWAYS_INLINE {
          value = metal::fma(
              AccumType(integer_score) * key_scale_values[column],
              query_score_scales[row],
              log2_value_scales[column]
          );
        },
        score
    );

    if (!IS_SPARSE && !mask_free) {
      RowRange seeing_rows[KEYS_PER_LANE];
      METAL_PRAGMA_UNROLL
      for (int lane_col = 0; lane_col < KEYS_PER_LANE; ++lane_col) {
        const uint key = key_base + lane_column_key(lane_col);
        seeing_rows[lane_col] = RowRange::all();
        if (is_trie && key >= prefix_length && key < key_length) {
          const auto node = trie[key - prefix_length];
          seeing_rows[lane_col] = RowRange::make(node.trie_start, node.trie_end);
          if (is_sliding_window) {
            key_positions[lane_col] = prefix_length + node.height;
          }
        }
      }
      scores.for_each_lane([&](ushort row, ushort column, thread AccumType& value) UZU_ALWAYS_INLINE {
        const uint2 query = row_windows[query_band_offset + lane_rows[row]];
        const uint oldest_visible = query.x;
        const uint query_index = query.y;
        bool visible = window.sees(oldest_visible, key_positions[column]);
        if (is_trie && is_causal) {
          visible = visible && seeing_rows[column].contains(query_index);
        }
        value = visible ? value : -metal::numeric_limits<AccumType>::infinity();
      });
    }

    // Quantize probabilities and reduce row statistics.
    AccumType block_max[2];
    AccumType probability_code_sum[2];
    ProbabilityFragment probability_codes;
    scores.row_reduce(
        block_max,
        metal::numeric_limits<AccumType>::lowest(),
        [](AccumType a, AccumType b) UZU_ALWAYS_INLINE { return metal::max(a, b); }
    );
    scores.for_each_lane(
        [&](ushort row, ushort column, thread AccumType& value, thread uchar& code) UZU_ALWAYS_INLINE {
          if (skip_padding && row == PADDING_ROW) {
            code = 0;
            return;
          }
          value = metal::rint(fast::exp2(value - (block_max[row] - metal::log2(PROBABILITY_CODE_MAX))));
          code = uzu::round_to_byte(value);
        },
        probability_codes
    );
    scores.row_reduce(probability_code_sum, AccumType(0), [](AccumType a, AccumType b) UZU_ALWAYS_INLINE {
      return a + b;
    });
    AccumType denominator_sum[2];
    scores.for_each_lane([&](ushort row, ushort column, thread AccumType& value)
                             UZU_ALWAYS_INLINE { value *= inverse_value_scales[column]; });
    scores.row_reduce(denominator_sum, AccumType(0), [](AccumType a, AccumType b) UZU_ALWAYS_INLINE { return a + b; });

    // Publish probabilities and row statistics.
    if constexpr (NARROW)
      *reinterpret_cast<threadgroup uint2*>(slot_codes + uint(channel_slice) * uint(Layout::SCORE_TILE_ELEMENTS)) =
          uint2(as_type<uint>(probability_codes.fragment_data[0]), as_type<uint>(probability_codes.fragment_data[1]));
    else
      *reinterpret_cast<threadgroup uint4*>(slot_codes + uint(channel_slice) * uint(Layout::SCORE_TILE_ELEMENTS)) =
          uint4(as_type<uint2>(probability_codes.fragment_data[0]), as_type<uint2>(probability_codes.fragment_data[1]));
    if (score_position.x == 0) {
      slot_stats[uint(channel_slice) * STAT_ROWS] =
          skip_padding ? float4(block_max[0], probability_code_sum[0], metal::numeric_limits<AccumType>::lowest(), 0.0f)
                       : float4(block_max[0], probability_code_sum[0], block_max[1], probability_code_sum[1]);
      slot_sums[uint(channel_slice) * STAT_ROWS] = float2(denominator_sum[0], skip_padding ? 0.0f : denominator_sum[1]);
    }
  };

  auto accumulate_output = [&](uint block_index,
                               uint blocks_in_step,
                               threadgroup float4* slot_stats,
                               threadgroup float2* slot_sums,
                               threadgroup uchar* slot_codes,
                               threadgroup uint* step_slots) UZU_ALWAYS_INLINE {
    // P x V over the published blocks.
    for (uint published_block = 0; published_block < blocks_in_step; ++published_block) {
      const float4 block_stats = slot_stats[published_block * STAT_ROWS];
      const AccumType block_max[2] = {block_stats.x, block_stats.z};
      const AccumType probability_code_sum[2] = {block_stats.y, block_stats.w};
      const float2 block_sums = slot_sums[published_block * STAT_ROWS];
      const AccumType denominator_sum[2] = {block_sums.x, block_sums.y};
      AccumType block_weights[ROWS_PER_LANE];
      METAL_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_LANE; ++row) {
        if (skip_padding && row == PADDING_ROW) {
          block_weights[row] = 0.0f;
          continue;
        }
        block_weights[row] = fast::exp2(block_max[row] - softmax.running_max[row]) * (1.0f / PROBABILITY_CODE_MAX);
        softmax.denominator[row] += block_weights[row] * denominator_sum[row];
        softmax.value_bias[row] +=
            block_weights[row] * AccumType(uzu::kv_layout::V_CODE_BIAS) * probability_code_sum[row];
        softmax.value_bias[row] += block_weights[row] * uzu::FLOAT_OFFSET;
      }

      ProbabilityFragment probability_codes;
      using ProbabilityVector = typename ProbabilityFragment::ThreadVectorType;
      if constexpr (NARROW) {
        const uint2 packed_codes =
            *reinterpret_cast<const threadgroup uint2*>(slot_codes + published_block * Layout::SCORE_TILE_ELEMENTS);
        probability_codes.fragment_data[0] = as_type<ProbabilityVector>(packed_codes.x);
        probability_codes.fragment_data[1] = as_type<ProbabilityVector>(packed_codes.y);
      } else {
        const uint4 packed_codes =
            *reinterpret_cast<const threadgroup uint4*>(slot_codes + published_block * Layout::SCORE_TILE_ELEMENTS);
        probability_codes.fragment_data[0] = as_type<ProbabilityVector>(packed_codes.xy);
        probability_codes.fragment_data[1] = as_type<ProbabilityVector>(packed_codes.zw);
      }

      uint value_offsets[LANE_KEYS] = {};
      if constexpr (IS_SPARSE) {
        METAL_PRAGMA_UNROLL
        for (uint key = 0; key < uint(LANE_KEYS); ++key) {
          value_offsets[key] =
              step_slots[published_block * uint(uzu::kv_layout::TILE_KEYS) + lane_first_key + key] + v_channel_offset;
        }
      } else {
        METAL_PRAGMA_UNROLL
        for (int pair = 0; pair < KEY_PAIRS; ++pair) {
          value_offsets[uzu::kv_layout::PAIR_KEYS * pair] =
              first_value_offsets[pair] +
              visible.block_at(first_block + block_index + published_block) * shape.block_stride();
        }
      }
      thread AccumType* output_elements = softmax.output.elements();
      // Accumulate V panels directly into their output columns.
      using ValueVector = typename KeyOps::template ThreadVector<uchar>;
      METAL_PRAGMA_UNROLL
      for (int panel = 0; panel < VALUE_PANELS; ++panel) {
        OperandFragment<uchar, KEY_FRAGMENTS, FRAGMENTS_PER_PANEL, KeyOps> value_fragments;
        METAL_PRAGMA_UNROLL
        for (int key_fragment = 0; key_fragment < KEY_FRAGMENTS; ++key_fragment) {
          const device uchar* panel_values = value_codes + panel * uzu::kv_layout::BLOCK_FRAGMENT_BYTES;
          const uint first_offset = value_offsets[uzu::kv_layout::PAIR_KEYS * key_fragment];
          const uint second_offset = value_offsets[uzu::kv_layout::PAIR_KEYS * key_fragment + 1];
          const uint4 offsets(
              first_offset,
              second_offset,
              first_offset + uzu::kv_layout::TILE_LANE_BYTES,
              second_offset + uzu::kv_layout::TILE_LANE_BYTES
          );
          const uint4 packed_values = uzu::kv_layout::load_code_words(panel_values, offsets, gather_codes);
          value_fragments.fragment_data[key_fragment * FRAGMENTS_PER_PANEL] = as_type<ValueVector>(packed_values.xy);
          value_fragments.fragment_data[key_fragment * FRAGMENTS_PER_PANEL + 1] =
              as_type<ValueVector>(packed_values.zw);
        }
        simdgroup_barrier(mem_flags::mem_none);
        Fragment<int, 1, FRAGMENTS_PER_PANEL, Ops> product;
        product.clear();
        fragment_mma(product, probability_codes, value_fragments);
        thread int* product_elements = product.elements();
        METAL_PRAGMA_UNROLL
        for (ushort row = 0; row < Ops::THREAD_ELEMENT_ROWS; ++row) {
          if (skip_padding && row == PADDING_ROW)
            continue;
          const AccumType block_weight = block_weights[row];
          METAL_PRAGMA_UNROLL
          for (ushort value_fragment = 0; value_fragment < FRAGMENTS_PER_PANEL; ++value_fragment) {
            METAL_PRAGMA_UNROLL
            for (ushort column = 0; column < Ops::THREAD_ELEMENT_COLS; ++column) {
              const ushort panel_element_index =
                  value_fragment * Ops::ELEMENTS_PER_THREAD + row * Ops::THREAD_ELEMENT_COLS + column;
              const ushort output_element_index =
                  (panel * FRAGMENTS_PER_PANEL + value_fragment) * Ops::ELEMENTS_PER_THREAD +
                  row * Ops::THREAD_ELEMENT_COLS + column;
              const AccumType value = uzu::float_with_offset(product_elements[panel_element_index]);
              output_elements[output_element_index] =
                  metal::fma(block_weight, value, output_elements[output_element_index]);
            }
          }
        }
      }
    }
  };

  prepare_queries<Ops, DEPTH_FRAGMENTS>(
      query_codes,
      staged_query,
      query_row_base,
      query_row_step,
      num_query_rows,
      params.q_strides[2],
      lane,
      channel_slice
  );
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The incomplete block's tile needs no block ids: a split that would end on it alone scores it before the wait.
  const uint lead_blocks = IS_SPARSE && score_partial_first && sparse_keys.partial_block.token_count != 0u &&
                                   first_block + block_count == total && block_count % uint(int(DEPTH_SLICES)) == 1u
                               ? 1u
                               : 0u;
  uint selection_end = 0u;
  if constexpr (IS_SPARSE) {
    selection_end = min(div_ceil((first_block + block_count) * BLOCK_KEYS, compression_ratio), blocks_per_query);
    if (lead_blocks == 0u)
      wait_for_selection(selection_end);
  }

  // Per step, each depth-slice simdgroup scores one key block and publishes P; then all accumulate P x V.
  uint block_index = 0;
  while (block_index < block_count) {
    if constexpr (IS_SPARSE) {
      if (block_index == lead_blocks && lead_blocks != 0u)
        wait_for_selection(selection_end);
    }
    const bool lead_step = block_index < lead_blocks;
    const uint tile_index = lead_step ? block_count - 1u : block_index - lead_blocks;
    const uint blocks_in_step = lead_step ? 1u : min(uint(int(DEPTH_SLICES)), block_count - block_index);
    threadgroup float4* slot_stats = lane_stats + slot_offset / 4u;
    threadgroup float2* slot_sums = lane_sums + slot_offset / 2u;
    threadgroup uchar* slot_codes = lane_codes + 4u * slot_offset;
    threadgroup uint* step_slots =
        slot_lists + (slot_offset != 0u ? DEPTH_SLICES * uint(uzu::kv_layout::TILE_KEYS) : 0u);

    if (uint(channel_slice) < blocks_in_step) {
      compute_probabilities(tile_index, channel_slice, slot_stats, slot_sums, slot_codes, step_slots);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    softmax.rescale(slot_stats, blocks_in_step, STAT_ROWS);

    accumulate_output(tile_index, blocks_in_step, slot_stats, slot_sums, slot_codes, step_slots);

    // Alternate slots to avoid a second barrier.
    slot_offset = uint(Scratch::SLOT_FLOATS) - slot_offset;
    block_index += blocks_in_step;
  }

  softmax.output.map_rows(softmax.value_bias, [](float value, float bias) UZU_ALWAYS_INLINE { return value - bias; });

  const uint row_base = IS_SPARSE ? query_tile_index : query_tile_index * uint(Layout::BLOCK_ROWS) + query_band_offset;
  const bool compact_rows = IS_SPARSE && skip_padding;
  const uint stored_rows = compact_rows ? uint(Ops::THREAD_ELEMENT_ROW_STRIDE) : uint(Layout::BLOCK_ROWS);
  const uint output_row =
      ((split_index - split_base) * num_kv_heads + kv_head_index) * query_tiles * stored_rows + row_base;
  if (IS_SPARSE || is_split) {
    device bfloat* const partial_row = partial_values + size_t(output_row) * HEAD_DIM + channel_offset;
    if (compact_rows) {
      softmax.output.template store_safe<false, true>(
          lane,
          partial_row,
          int(query_row_step * HEAD_DIM),
          short2(Layout::SLICE_COLS, Ops::THREAD_ELEMENT_ROW_STRIDE)
      );
    } else {
      softmax.output.store(lane, partial_row, int(query_row_step * HEAD_DIM));
    }
    if (channel_slice == 0 && score_position.x == 0) {
      METAL_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_LANE; ++row) {
        if (compact_rows && row == PADDING_ROW)
          continue;
        partial_maxima[output_row + lane_rows[row]] = softmax.running_max[row];
        partial_denominators[output_row + lane_rows[row]] = softmax.denominator[row];
      }
    }
  } else {
    // Slices meet in threadgroup memory.
    threadgroup float2* tile_stats = reinterpret_cast<threadgroup float2*>(row_windows);
    threadgroup bfloat* tile_values = reinterpret_cast<threadgroup bfloat*>(tile_scratch);
    static_assert(
        Layout::BLOCK_ROWS * HEAD_DIM * sizeof(bfloat) <= Scratch::TILE_SCRATCH_VECTORS * sizeof(uint4),
        "the output tile must fit the query staging"
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);
    softmax.output.store(lane, tile_values + query_band_offset * HEAD_DIM + channel_offset, HEAD_DIM);
    if (channel_slice == 0 && score_position.x == 0) {
      METAL_PRAGMA_UNROLL
      for (int row = 0; row < ROWS_PER_LANE; ++row) {
        tile_stats[query_band_offset + uint(score_position.y) + uint(row * Ops::THREAD_ELEMENT_ROW_STRIDE)] =
            float2(softmax.running_max[row], softmax.denominator[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
    for (uint row = thread_context.simdgroup_index; row < uint(Layout::BLOCK_ROWS); row += NUM_SIMDGROUPS) {
      const uint grouped_row = row_base - query_band_offset + row;
      if (grouped_row >= num_query_rows) {
        continue;
      }
      const float2 stats = tile_stats[row];
      float rotated[VALUES_PER_LANE];
      METAL_PRAGMA_UNROLL
      for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
        rotated[value_index] = float(tile_values[row * HEAD_DIM + value_index * METAL_SIMD_SIZE + lane]);
      }
      store_output_row<bfloat, HEAD_DIM>(
          lane,
          rotated,
          stats.x,
          stats.y,
          sinks,
          has_sinks,
          output,
          gate,
          params,
          kv_head_index,
          grouped_row,
          gate_row_stride,
          has_gate
      );
    }
  }
}

// Picks the tile at run time: the specialization constant leaves one of the two instantiations.
template <typename ScaleType, uint HEAD_DIM, uint NUM_SIMDGROUPS, bool IS_SPARSE, typename... Arguments>
METAL_FUNC void attention_matrix_mxu_tile(bool narrow, Arguments&&... arguments) {
  if constexpr (IS_SPARSE) {
    if (narrow) {
      attention_matrix_mxu<ScaleType, HEAD_DIM, NUM_SIMDGROUPS, IS_SPARSE, true>(
          static_cast<Arguments&&>(arguments)...
      );
      return;
    }
  }
  attention_matrix_mxu<ScaleType, HEAD_DIM, NUM_SIMDGROUPS, IS_SPARSE, false>(static_cast<Arguments&&>(arguments)...);
}
