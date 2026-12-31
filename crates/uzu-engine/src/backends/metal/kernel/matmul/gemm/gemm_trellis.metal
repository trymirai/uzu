#include "../../common/dsl.h"
#include "../../common/defines.h"
#include "../../common/thread_context.h"
#include "../generated/gemm.h"

#include "common/gemm_tiling.h"
#include "common/mxu_mma_core.h"
#include "common/quantized/cursor.h"
#include "common/trellis.h"
#include "common/simdgroup_mma_core.h"
#include "../common/simdgroup_fragment_ops.h"

using namespace metal;
using namespace uzu::gemm;
using uzu::trellis_open::OpenTrellisCodebook;
using uzu::trellis_tail_biting::TailBitingParams;

#define REDUCE_THREADS 256
#define REDUCE_VECTOR_WIDTH 4
#define TRELLIS_PARTIALS                                                                                               \
  ((gemm_tiling_simdgroups_per_k(GEMM_TILING) - 1) * (gemm_tiling_simdgroups_per_row(GEMM_TILING) * 16) *              \
   gemm_tiling_block_n(GEMM_TILING) * 2)
// Pre-M5 stages both operands in threadgroup memory, each row padded by 16 bytes.
#define TRELLIS_STAGE_A                                                                                                \
  (USE_MXU ? TRELLIS_PARTIALS : gemm_tiling_block_m(GEMM_TILING) * (gemm_tiling_block_k(GEMM_TILING) + 8))
#define TRELLIS_STAGE_B (USE_MXU ? 1 : gemm_tiling_block_n(GEMM_TILING) * (gemm_tiling_block_k(GEMM_TILING) + 8))

namespace {

template <typename Core>
struct TrellisWeightLoader {
  using Decoder = trellis::Decoder;
  Decoder decoder;
  threadgroup half* destination;
  uint row, column, tid;

  METAL_FUNC void load_unsafe() const { load_safe(short2(Core::THREADGROUP_BLOCK_K, Core::THREADGROUP_BLOCK_N)); }
  METAL_FUNC void next() { column += Core::THREADGROUP_BLOCK_K; }

  METAL_FUNC void load_safe(short2 valid) const {
    constexpr uint WINDOWS = Core::THREADGROUP_BLOCK_K / Decoder::COLUMNS;
    for (uint i = tid; i < Core::THREADGROUP_BLOCK_N * WINDOWS; i += Core::THREADGROUP_THREADS) {
      const uint r = i / WINDOWS;
      const uint c = i % WINDOWS * Decoder::COLUMNS;
      const auto window = r < uint(valid.y) && c < uint(valid.x) ? decoder.load(row + r, column + c) : uint4(0u);
      METAL_PRAGMA_UNROLL
      for (uint q = 0; q < Decoder::COLUMNS / 4; ++q) {
        auto dst = destination + r * Core::SHARED_STRIDE_B + c + 4 * q;
        *reinterpret_cast<threadgroup half4*>(dst) = half4(Decoder::quad<false>(window, q));
      }
    }
  }
};

} // namespace

template <GemmTiling GEMM_TILING, bool USE_MXU, bool TAIL_BITING, bool INT8>
VARIANTS(
    GEMM_TILING,
    GemmTiling::Tile16x32x32_Simdgroups2x1,
    GemmTiling::Tile32x32x32_Simdgroups2x2,
    GemmTiling::Tile64x64x32_Simdgroups2x2,
    GemmTiling::Tile16x32x256_Simdgroups1x1,
    GemmTiling::Tile16x32x128_Simdgroups1x2x2,
    GemmTiling::Tile16x16x256_Simdgroups1x1x4,
    GemmTiling::Tile64x32x256_Simdgroups1x2,
    GemmTiling::Tile64x16x256_Simdgroups1x1x4,
    GemmTiling::Tile64x32x128_Simdgroups1x2x2,
    GemmTiling::Tile32x64x256_Simdgroups2x2,
    GemmTiling::Tile64x64x256_Simdgroups2x2,
    GemmTiling::Tile128x128x256_Simdgroups4x4)
VARIANTS(USE_MXU, false, true)
VARIANTS(TAIL_BITING, false, true)
VARIANTS(INT8, false, true)
CONSTRAINT((TAIL_BITING && USE_MXU) || (!TAIL_BITING && INT8))
CONSTRAINT(!TAIL_BITING || !INT8 || GEMM_TILING == GemmTiling::Tile64x32x256_Simdgroups1x2 ||
           GEMM_TILING == GemmTiling::Tile64x16x256_Simdgroups1x1x4 ||
           GEMM_TILING == GemmTiling::Tile64x32x128_Simdgroups1x2x2 ||
           GEMM_TILING == GemmTiling::Tile16x32x256_Simdgroups1x1 ||
           GEMM_TILING == GemmTiling::Tile16x32x128_Simdgroups1x2x2 ||
           GEMM_TILING == GemmTiling::Tile16x16x256_Simdgroups1x1x4)
CONSTRAINT(!TAIL_BITING || INT8 ||
           (GEMM_TILING != GemmTiling::Tile64x32x256_Simdgroups1x2 &&
            GEMM_TILING != GemmTiling::Tile64x16x256_Simdgroups1x1x4 &&
            GEMM_TILING != GemmTiling::Tile64x32x128_Simdgroups1x2x2))
CONSTRAINT(!TAIL_BITING || (GEMM_TILING != GemmTiling::Tile32x64x256_Simdgroups2x2 &&
                            GEMM_TILING != GemmTiling::Tile128x128x256_Simdgroups4x4))
CONSTRAINT(TAIL_BITING || (GEMM_TILING != GemmTiling::Tile16x32x128_Simdgroups1x2x2 &&
                          GEMM_TILING != GemmTiling::Tile16x16x256_Simdgroups1x1x4 &&
                          GEMM_TILING != GemmTiling::Tile64x32x256_Simdgroups1x2 &&
                          GEMM_TILING != GemmTiling::Tile64x16x256_Simdgroups1x1x4 &&
                          GEMM_TILING != GemmTiling::Tile64x32x128_Simdgroups1x2x2))
CONSTRAINT(
    USE_MXU ==
    (GEMM_TILING == GemmTiling::Tile16x32x128_Simdgroups1x2x2 ||
     GEMM_TILING == GemmTiling::Tile16x16x256_Simdgroups1x1x4 ||
     GEMM_TILING == GemmTiling::Tile64x32x256_Simdgroups1x2 ||
     GEMM_TILING == GemmTiling::Tile64x16x256_Simdgroups1x1x4 ||
     GEMM_TILING == GemmTiling::Tile64x32x128_Simdgroups1x2x2 ||
     GEMM_TILING == GemmTiling::Tile16x32x256_Simdgroups1x1 || GEMM_TILING == GemmTiling::Tile32x64x256_Simdgroups2x2 ||
     GEMM_TILING == GemmTiling::Tile64x64x256_Simdgroups2x2 || GEMM_TILING == GemmTiling::Tile128x128x256_Simdgroups4x4))
KERNEL(GemmTrellis)(
    const device int8_t* activations,
    const device uint8_t* activation_sums OPTIONAL(INT8),
    const device float* activation_scales OPTIONAL(INT8),
    const device uint8_t* codes,
    const device uint8_t* row_scales,
    const constant OpenTrellisCodebook& codebook OPTIONAL(!TAIL_BITING),
    const constant TailBitingParams& tail_params OPTIONAL(TAIL_BITING),
    device bfloat* output,
    const constant uzu::matmul::GemmParams* params,
    threadgroup half stage[TRELLIS_STAGE_A + TRELLIS_STAGE_B],
    const constant uint& partition_count,
    const GemmAlignment alignment SPECIALIZE,
    const bool half_m SPECIALIZE,
    const uint vector_width SPECIALIZE,
    const uint transition_bits SPECIALIZE,
    const uint restart_columns SPECIALIZE,
    const uint coarse_bits SPECIALIZE,
    const uint fine_bits SPECIALIZE,
    const uint group_x GROUPS(params[0].threadgroups_per_row),
    const uint group_y GROUPS(params[0].threadgroups_per_column),
    const uint group_z GROUPS(partition_count),
    const uint thread_x THREADS(METAL_SIMD_SIZE),
    const uint thread_y THREADS(gemm_tiling_simdgroups_per_column(GEMM_TILING)),
    const uint thread_z THREADS(gemm_tiling_simdgroups_per_row(GEMM_TILING) * gemm_tiling_simdgroups_per_k(GEMM_TILING)),
    const ThreadContext thread_context
) {
  (void)thread_x;
  (void)thread_y;
  (void)thread_z;

  using Ops = metal::conditional_t<USE_MXU, uzu::matmul::MxuFragmentOps<>, uzu::matmul::SimdgroupFragmentOps>;
  constexpr ushort BLOCK_M = gemm_tiling_block_m(GEMM_TILING);
  constexpr ushort BLOCK_N = gemm_tiling_block_n(GEMM_TILING);
  constexpr ushort SIMDGROUPS_PER_COLUMN = gemm_tiling_simdgroups_per_column(GEMM_TILING);
  constexpr ushort SIMDGROUP_BLOCK_M = BLOCK_M / gemm_tiling_simdgroups_per_row(GEMM_TILING);
  constexpr ushort SIMDGROUP_BLOCK_N = BLOCK_N / SIMDGROUPS_PER_COLUMN;
  constexpr ushort TILES_M = SIMDGROUP_BLOCK_M / Ops::FRAGMENT_ROWS;
  constexpr ushort TILES_N = SIMDGROUP_BLOCK_N / Ops::FRAGMENT_COLS;
  using Epilogue = trellis::Epilogue<TAIL_BITING>;
  using Sum = conditional_t<INT8, int, float>;
  using Products = uzu::matmul::Fragment<Sum, TILES_M, TILES_N, Ops>;
  const trellis::Decoder decoder{codes, {vector_width, transition_bits, restart_columns}, params->K};
  const Epilogue
      epilogue{&codebook, reinterpret_cast<const device float4*>(activation_sums), activation_scales, row_scales};
  const uint partition_k = params->K / partition_count;
  const uint k_offset = group_z * partition_k;
  const auto store = [&](const uint token, const uint row, const Sum value) {
    if (token >= params->M || row >= params->N)
      return;
    if (partition_count > 1) {
      auto partials = reinterpret_cast<device Sum*>(output);
      partials[(size_t(group_z) * params->M + token) * params->N + row] = value;
    } else {
      output[token * params->leading_dimension_d + row] = bfloat(epilogue.template finish<true>(value, token, row));
    }
  };

  constexpr ushort K_SLICES = gemm_tiling_simdgroups_per_k(GEMM_TILING);
  constexpr ushort OUTPUT_GROUPS = SIMDGROUPS_PER_COLUMN * gemm_tiling_simdgroups_per_row(GEMM_TILING);
  const uint simdgroup = thread_context.simdgroup_index % OUTPUT_GROUPS;
  Products products;
  products.clear();
  if constexpr (USE_MXU) {
    uint2 tile(group_x, group_y);
    if constexpr (TAIL_BITING && INT8 && K_SLICES == 1) {
      constexpr uint WIDTH = 8;
      constexpr uint BAND = 4;
      if (params->threadgroups_per_row % WIDTH == 0) {
        const uint index = group_y * params->threadgroups_per_row + group_x;
        const uint band = index / (params->threadgroups_per_row * BAND) * BAND;
        const uint band_index = index - band * params->threadgroups_per_row;
        const uint height = min(BAND, params->threadgroups_per_column - band);
        tile.x = (band_index / WIDTH / height) * WIDTH + band_index % WIDTH;
        tile.y = band + band_index / WIDTH % height;
      }
    }
    const uint token_base = tile.y * BLOCK_M + SIMDGROUP_BLOCK_M * (simdgroup / SIMDGROUPS_PER_COLUMN);
    const uint row_base = tile.x * BLOCK_N + SIMDGROUP_BLOCK_N * (simdgroup % SIMDGROUPS_PER_COLUMN);
    const short2 position = Ops::get_position(thread_context.simd_lane_id);
    if constexpr (TAIL_BITING) {
      static_assert(
          K_SLICES == 1 || gemm_tiling_simdgroups_per_row(GEMM_TILING) == 1,
          "K_SLICES > 1 requires uniform token_base across the threadgroup"
      );
      if (token_base >= params->M || (K_SLICES == 1 && row_base >= params->N))
        return;
      using Input = conditional_t<INT8, int8_t, bfloat>;
      using Quad = vec<Input, 4>;
      using Left = uzu::matmul::Fragment<Input, TILES_M, 4, Ops>;
      using Weight = conditional_t<INT8, uint8_t, bfloat>;
      using Right = uzu::matmul::Fragment<Weight, TILES_N, 4, Ops, uzu::matmul::ReadDirect, true>;
      const auto input = reinterpret_cast<const device Input*>(activations);
      const uint slice = thread_context.simdgroup_index / OUTPUT_GROUPS;
      const uint steps = params->aligned_inner_iterations;
      const uint first_k = k_offset + slice * steps * trellis::K_STEP + 4 * position.x;
      using Pair = uzu::trellis_joined::Pair;
      struct Panel {
        Pair rows[TILES_N];
      };
      const auto pair_lane = uzu::trellis_joined::PairLane::from(thread_context.simd_lane_id);
      const ushort previous_lane = pair_lane.previous();
      const bool first_lane = thread_context.simd_lane_id == 0;
      const auto tile_words = [&](ushort frag, uint k) {
        const uint row = row_base + 16 * frag;
        const uint live = alignment.contains(GemmAlignment::N) ? row : min(row, params->N - 1);
        const uint tile = live / 16 * (params->K / 16) + k / 16;
        return reinterpret_cast<const device uint*>(codes) + tile * (2 * coarse_bits + 8 * fine_bits);
      };
      // Each step's last pair precedes the next step's first, so only the first step reads bits before it from memory.
      uint carried[TILES_N];
      METAL_PRAGMA_UNROLL
      for (ushort frag = 0; frag < TILES_N; ++frag)
        carried[frag] =
            first_lane ? Pair::bits_before(tile_words(frag, first_k), 0, first_k == 0, coarse_bits, fine_bits) : 0;
      const auto load = [&](uint k) {
        Panel panel;
        METAL_PRAGMA_UNROLL
        for (ushort frag = 0; frag < TILES_N; ++frag) {
          const auto words = tile_words(frag, k);
          const uint last = Pair::last_bits(words, pair_lane.pair, coarse_bits, fine_bits);
          const uint previous = simd_shuffle(last, previous_lane);
          const uint before = first_lane ? carried[frag] : previous;
          carried[frag] = previous;
          panel.rows[frag] = Pair::load(words, pair_lane.pair, before, coarse_bits, fine_bits);
        }
        return panel;
      };
      auto accumulate = [&](uint k, const thread Panel& panel) {
        Left left;
        if (half_m && TILES_M == 1) {
          const uint token = token_base + position.y;
          const uint live = alignment.contains(GemmAlignment::M) ? token : min(token, params->M - 1);
          const auto src = input + size_t(live) * params->leading_dimension_a + k;
          const vec<Input, 16> x = *reinterpret_cast<const device packed_vec<Input, 16>*>(src);
          METAL_PRAGMA_UNROLL
          for (ushort col = 0; col < 4; ++col) {
            const Quad q = reinterpret_cast<const thread Quad*>(&x)[col];
            reinterpret_cast<thread Quad*>(&left.fragment_at(0, col))[0] = q;
            reinterpret_cast<thread Quad*>(&left.fragment_at(0, col))[1] = q;
          }
        } else {
          quantized::for_each_fragment_row<Left>([&](ushort frag, ushort slot, short offset) {
            if (half_m && TILES_M > 1 && frag >= TILES_M / 2)
              return;
            const uint token = token_base + position.y + offset;
            const uint live = alignment.contains(GemmAlignment::M) ? token : min(token, params->M - 1);
            const auto src = input + size_t(live) * params->leading_dimension_a + k;
            const vec<Input, 16> x = *reinterpret_cast<const device packed_vec<Input, 16>*>(src);
            METAL_PRAGMA_UNROLL
            for (ushort col = 0; col < 4; ++col) {
              reinterpret_cast<thread Quad*>(&left.fragment_at(frag, col))[slot] =
                  reinterpret_cast<const thread Quad*>(&x)[col];
            }
          });
        }
        if constexpr (INT8) {
          // Stream one K-phase at a time so right weights take only 2 registers and overlap with igemm.
          METAL_PRAGMA_UNROLL
          for (ushort col = 0; col < 4; ++col) {
            METAL_PRAGMA_UNROLL
            for (ushort frag = 0; frag < TILES_N; ++frag) {
              const uint2 r = panel.rows[frag].decode_phase(col, coarse_bits, fine_bits);
              METAL_PRAGMA_UNROLL
              for (ushort m = 0; m < TILES_M; ++m) {
                if (half_m && TILES_M > 1 && m >= TILES_M / 2)
                  continue;
                auto& dot = products.fragment_at(m, frag);
                dot = igemm16x16x16<true, false>(as_type<uint2>(left.fragment_at(m, col)), r, dot);
              }
            }
          }
        } else {
          Right right;
          METAL_PRAGMA_UNROLL
          for (ushort frag = 0; frag < TILES_N; ++frag) {
            METAL_PRAGMA_UNROLL
            for (ushort col = 0; col < 4; ++col) {
              const uint2 levels = panel.rows[frag].decode_phase(col, coarse_bits, fine_bits);
              // Center in FP32 before narrowing: 1024 + a half-integer is inexact in FP16.
              METAL_PRAGMA_UNROLL
              for (ushort slot = 0; slot < 2; ++slot)
                reinterpret_cast<thread bfloat4*>(&right.fragment_at(frag, col))[slot] =
                    bfloat4(float4(biased_bytes(levels[slot])) - (1024.0f + tail_params.center));
            }
          }
          Ops::nax_mma(products, left, right);
        }
      };
      if ((BLOCK_M == 16 || (BLOCK_M == 64 && TILES_N == 1)) && fine_bits == 3 && steps != 0) {
        Panel current = load(first_k);
        METAL_PRAGMA_NO_UNROLL
        for (uint i = 1; i < steps; ++i) {
          const Panel next = load(first_k + i * trellis::K_STEP);
          accumulate(first_k + (i - 1) * trellis::K_STEP, current);
          current = next;
        }
        accumulate(first_k + (steps - 1) * trellis::K_STEP, current);
      } else {
        METAL_PRAGMA_NO_UNROLL
        for (uint i = 0; i < steps; ++i) {
          const uint k = first_k + i * trellis::K_STEP;
          accumulate(k, load(k));
        }
      }
      if (!products.template reduce_k_slices<K_SLICES, OUTPUT_GROUPS>(
              reinterpret_cast<threadgroup Sum*>(stage),
              thread_context,
              half_m && (TILES_M == 1 || TILES_M == 4)
          ))
        return;
      if (row_base >= params->N)
        return;
      // MXU stores row slots eight apart. Neighboring trellis rows were paired on load,
      // so lanes eight apart now own the even and odd columns of two output quads.
      METAL_PRAGMA_UNROLL
      for (ushort frag = 0; frag < TILES_N; ++frag) {
        const bool even = position.x < 8;
        const uint row = row_base + 16 * frag + 2 * (position.x % 8) + (even ? 0 : 4);
        const auto scales = reinterpret_cast<const device half*>(row_scales);
        const bool full = alignment.contains(GemmAlignment::N) || row + 4 <= params->N;
        float4 scale = 0;
        if (full) {
          scale = float4(*reinterpret_cast<const device half4*>(scales + row));
        } else {
          for (ushort q = 0; q < 4 && row + q < params->N; ++q)
            scale[q] = scales[row + q];
        }
        scale *= tail_params.code_scale;
        quantized::for_each_fragment_row<Left>([&](ushort tile, ushort slot, short offset) {
          if (half_m && ((TILES_M == 1 && slot != 0) || (TILES_M > 1 && tile >= TILES_M / 2)))
            return;
          const uint token = token_base + position.y + offset;
          using Vector = vec<Sum, 4>;
          const Vector v = reinterpret_cast<thread Vector*>(&products.fragment_at(tile, frag))[slot];
          const Vector peer = simd_shuffle_xor(v, 8);
          const Vector raw = even ? Vector(v.x, peer.x, v.y, peer.y) : Vector(peer.z, v.z, peer.w, v.w);
          if (!alignment.contains(GemmAlignment::M) && token >= params->M)
            return;
          float4 ordered;
          if constexpr (INT8) {
            // Subtract the whole part of the center in integers before rounding large dots to FP32.
            const int sum = group_z == 0 ? reinterpret_cast<const device int*>(activation_sums)[token] : 0;
            const int whole = int(tail_params.center);
            const float fraction = tail_params.center - float(whole);
            ordered = (float4(raw - whole * sum) - fraction * float(sum)) * activation_scales[token];
          } else {
            ordered = raw;
          }
          if (partition_count > 1) {
            if (row < params->N) {
              const size_t index = (size_t(group_z) * params->M + token) * params->N + row;
              reinterpret_cast<device float4*>(output)[index / 4] = ordered * scale;
            }
          } else {
            const auto dst = output + token * params->leading_dimension_d + row;
            const bfloat4 result = bfloat4(ordered * scale);
            if (full) {
              *reinterpret_cast<device packed_vec<bfloat, 4>*>(dst) = result;
            } else {
              for (ushort q = 0; q < 4 && row + q < params->N; ++q)
                dst[q] = result[q];
            }
          }
        });
      }
    } else {
      const short token_end = short(min(int(SIMDGROUP_BLOCK_M), int(params->M) - int(token_base)));
      const short row_end = short(min(int(SIMDGROUP_BLOCK_N), int(params->N) - int(row_base)));
      constexpr ushort TILES_K = MXU_SIMDGROUP_BLOCK_K / Ops::FRAGMENT_ROWS;
      using RightFragment = uzu::matmul::Fragment<int8_t, TILES_N, TILES_K, Ops, uzu::matmul::ReadDirect, true>;
      // Each lane decodes 16 consecutive K columns: chunk 0 takes columns 0..7, chunk 1 takes 8..15
      using LeftFragment = uzu::matmul::Fragment<int8_t, TILES_M, TILES_K, Ops>;
      const uint k_steps = token_end > 0 && row_end > 0 ? params->aligned_inner_iterations : 0;
      const device int8_t* lane_activations =
          activations + size_t(token_base + position.y) * params->leading_dimension_a;
      // Rows past M re-read the last row; the store drops them
      const bool aligned_m = alignment.contains(GemmAlignment::M);
      const device int8_t* tile_activations = activations + size_t(token_base) * params->leading_dimension_a;
      const short last_tile_row = token_end - 1;
      const auto fill = [](thread auto& fragments, ushort fragment_row, ushort row_slot, const uint4 values) {
        METAL_PRAGMA_UNROLL
        for (uint index = 0; index < 4; ++index) {
          reinterpret_cast<thread uint*>(&fragments[index / 2].fragment_at(fragment_row, index % 2))[row_slot] =
              values[index];
        }
      };
      uzu::dispatch_bool(alignment.contains(GemmAlignment::N) || row_end == SIMDGROUP_BLOCK_N, [&](auto aligned_n) {
        METAL_PRAGMA_NO_UNROLL
        for (uint step = 0; step < k_steps; ++step) {
          const uint k = k_offset + step * trellis::K_STEP + 4 * uint(position.x);
          LeftFragment left[2];
          RightFragment right[2];
          quantized::for_each_fragment_row<LeftFragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
            const device int8_t* row = aligned_m
                                           ? lane_activations + row_offset * params->leading_dimension_a
                                           : tile_activations + min(short(position.y + row_offset), last_tile_row) *
                                                                    params->leading_dimension_a;
            fill(left, fragment_row, row_slot, *reinterpret_cast<const device uint4*>(row + k));
          });
          quantized::for_each_fragment_row<RightFragment>([&](ushort fragment_row, ushort row_slot, short row_offset) {
            const bool live = aligned_n.value || position.y + row_offset < row_end;
            const uint4 weights = live ? decoder.load(row_base + position.y + row_offset, k) : uint4(0u);
            fill(right, fragment_row, row_slot, weights);
          });
          METAL_PRAGMA_UNROLL
          for (uint chunk = 0; chunk < 2; ++chunk) {
            uzu::matmul::fragment_mma(products, left[chunk], right[chunk]);
          }
        }
      });
      products.map_coords(thread_context.simd_lane_id, [&](short token_offset, short row_offset, int value) {
        store(token_base + token_offset, row_base + row_offset, value);
        return value;
      });
    }
  } else {
    using LeftOperand = operands::LeftOperandFor<GemmAPrologueKind::FullPrecision, half, ushort(0), false>;
    using RightOperand = operands::RightOperandFor<GemmBPrologueKind::FullPrecision, ushort(0), ushort(0), half>;
    using Core = SimdgroupMmaCore<float, GEMM_TILING, true, LeftOperand, RightOperand>;
    constexpr ushort BLOCK_K = Core::THREADGROUP_BLOCK_K;
    constexpr ushort A_READS = BLOCK_M * BLOCK_K / Core::THREADGROUP_THREADS;
    constexpr ushort A_COLS = BLOCK_K / A_READS;
    constexpr uint SLAB_ITERATIONS = 1024 / BLOCK_K;
    static_assert(SLAB_ITERATIONS * BLOCK_K * 128 * 111 < (1 << 24), "a slab must sum exactly in float");
    using ALoader = uzu::matmul::ThreadgroupLoader<
        int8_t,
        BLOCK_M,
        BLOCK_K,
        Core::SHARED_STRIDE_A,
        true,
        Core::THREADGROUP_THREADS,
        8,
        A_READS,
        A_COLS,
        Core::THREADGROUP_THREADS / A_COLS,
        half>;
    const uint block_row = group_y * BLOCK_M;
    const uint block_col = group_x * BLOCK_N;
    const ushort tile_block_rows = ushort(min(uint(BLOCK_M), params->M - block_row));
    const ushort tile_block_cols = ushort(min(uint(BLOCK_N), params->N - block_col));
    const ushort leftover_block_depth = ushort(partition_k % BLOCK_K);
    auto a_shared = reinterpret_cast<threadgroup half*>(stage);
    auto b_shared = reinterpret_cast<threadgroup half*>(stage + TRELLIS_STAGE_A);
    ALoader a_loader(
        activations + size_t(block_row) * params->leading_dimension_a + k_offset,
        params->leading_dimension_a,
        a_shared,
        thread_context
    );
    const uint tid = simdgroup * METAL_SIMD_SIZE + thread_context.simd_lane_id;
    TrellisWeightLoader<Core> b_loader{decoder, b_shared, block_col, k_offset, tid};
    typename Core::TileAccumulator slab(thread_context);
    const uint iterations = params->aligned_inner_iterations;
    dispatch_gemm_alignment(alignment.raw_value, [&](auto mask) {
      auto accumulate = [&](uint steps) {
        Core::template k_loop<mask.value>(
            a_shared,
            b_shared,
            int(steps),
            a_loader,
            b_loader,
            slab,
            tile_block_rows,
            tile_block_cols,
            leftover_block_depth
        );
      };
      // Bound each float sum so it can be drained into an exact integer accumulator.
      for (uint done = 0; done < iterations; done += SLAB_ITERATIONS) {
        slab.c_fragment.clear();
        accumulate(min(SLAB_ITERATIONS, iterations - done));
        METAL_PRAGMA_UNROLL
        for (ushort i = 0; i < Products::ELEMENTS_PER_FRAGMENT; ++i)
          products.elements()[i] += int(slab.c_fragment.elements()[i]);
      }
    });
    ushort index = 0;
    slab.for_each_output([&](ushort token_offset, ushort row_offset, ushort lane_column, float) {
      store(
          block_row + slab.simdgroup_row_offset + token_offset,
          block_col + slab.simdgroup_col_offset + row_offset + lane_column,
          products.elements()[index++]
      );
    });
  }
}

template <bool TAIL_BITING>
VARIANTS(TAIL_BITING, false, true)
KERNEL(GemmTrellisReduce)(
    const device int4* partial_sums,
    const device float4* column_group_sums OPTIONAL(!TAIL_BITING),
    const device float* activation_scales OPTIONAL(!TAIL_BITING),
    const device uint8_t* row_scales OPTIONAL(!TAIL_BITING),
    const constant OpenTrellisCodebook& codebook OPTIONAL(!TAIL_BITING),
    device bfloat* output,
    const constant uint& token_count,
    const constant uint& row_count,
    const constant uint& partition_count,
    const constant uint& output_stride,
    const uint threadgroup_index GROUPS((token_count * (row_count / REDUCE_VECTOR_WIDTH)).div_ceil(REDUCE_THREADS)),
    const uint thread_index_in_threadgroup THREADS(REDUCE_THREADS)
) {
  const uint row_groups = row_count / REDUCE_VECTOR_WIDTH;
  const uint token_row_group = threadgroup_index * REDUCE_THREADS + thread_index_in_threadgroup;
  if (token_row_group >= token_count * row_groups) {
    return;
  }
  using Epilogue = trellis::Epilogue<TAIL_BITING>;
  using Partial = vec<typename Epilogue::Sum, REDUCE_VECTOR_WIDTH>;
  Partial partial_sum = Partial(0);
  for (uint partition = 0u; partition < partition_count; ++partition) {
    partial_sum +=
        reinterpret_cast<const device Partial*>(partial_sums)[partition * token_count * row_groups + token_row_group];
  }
  const uint token = token_row_group / row_groups;
  const uint first_row = token_row_group % row_groups * REDUCE_VECTOR_WIDTH;
  const Epilogue epilogue{&codebook, column_group_sums, activation_scales, row_scales};
  for (uint index = 0u; index < REDUCE_VECTOR_WIDTH; ++index) {
    const uint row = first_row + index;
    output[token * output_stride + row] = bfloat(epilogue.template finish<true>(partial_sum[index], token, row));
  }
}
