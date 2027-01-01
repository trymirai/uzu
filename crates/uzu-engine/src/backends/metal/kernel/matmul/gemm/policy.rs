//! Tuned GEMM tile, split-K, and output RHT policy.
//!
//! These functions are the retunable part of GEMM dispatch: they map shape
//! features to choices. Eligibility, fallbacks, and legality stay in
//! `selection.rs`.

use crate::backends::{
    common::{
        gpu_types::{gemm::GemmDTransform, quantization_method::QuantizationMethod},
        kernel::matmul::{MatmulShape, TrellisLayout, WeightFormat},
    },
    metal::{
        gpu_types::gemm::GemmTiling,
        kernel::matmul::gemm::{GemmEngine, GemmPlan},
    },
};

const MXU_DEFAULT_TILE: GemmTiling = GemmTiling::Tile64x64x256_Simdgroups2x2;

const MXU_SKINNY_M_MAX: u32 = 16;
const SHORT_K_MAX: u32 = 512;
const SHORT_K_N_MAX: u32 = 1024;
const SKINNY_SQUARE_K_MAX: u32 = 2560;
const READOUT_N_TO_K_RATIO: u32 = 32;
const WIDE_N_DEEP_K_MIN: u32 = 4096;
const WIDE_N_DEEP_K_RATIO: u32 = 4;
const WIDE_N_MODERATE_K: u32 = 2560;
const WIDE_N_MODERATE_K_RATIO: u32 = 6;

const MXU_M_BUCKET_MAXES: [u32; 4] = [16, 63, 255, 511];
const MXU_N_BUCKET_MAXES: [u32; 2] = [63, 127];

// Two 8-row blocks: past this the 32-row tile has fewer, fuller blocks and wins on every chip.
const SIMDGROUP_QUANT_NARROW_TILE_M_MAX: u32 = 16;
const SIMDGROUP_QUANT_WIDE_BLOCK_M: u32 = 64;

// For 9 to 16 rows a 16-row tile reads the weights once, the 8-row tile twice. It has half the threadgroups, so on most
// shapes it wins only with K split at least 4 ways. Below 4096 columns the gain is gone. With 4-bit weights, a short K
// and many columns, the partial sums to reduce cost as much as the saved pass.
// Measured on 80 cores only: smaller chips keep the 8-row tile.
const SIMDGROUP_QUANT_TILE16_N_MIN: u32 = 4096;
const SIMDGROUP_QUANT_TILE16_W4_N_END: u32 = 16384;
const SIMDGROUP_QUANT_TILE16_W4_LONG_K_MIN: u32 = 1536;
const SIMDGROUP_QUANT_TILE16_CORES_MIN: u32 = 80;
const SIMDGROUP_QUANT_TILE16_SPLIT_K: u32 = 8;
pub const SIMDGROUP_QUANT_TILE16_SPLIT_K_MIN: u32 = 4;

const W2_TILE16_MAX_M: u32 = 64;

const SPLIT_K_TARGET_TILES_FP: u32 = 512;
const SPLIT_K_TARGET_TILES_A8: u32 = 256;
const SPLIT_K_TARGET_TILES_TRELLIS_SIMDGROUP: u32 = 384;
const SPLIT_K_TARGET_TILES_TRELLIS_TILE16: u32 = 768;
const SPLIT_K_TARGET_TILES_A8_TILE16X32: u32 = 4 * SPLIT_K_TARGET_TILES_A8;
const SPLIT_K_TARGET_TILES_A8_TILE16X32_K_SPLIT: u32 = SPLIT_K_TARGET_TILES_A8 / 2;
const SPLIT_K_TARGET_TILES_A8_TILE32_W4: u32 = 512;
const SPLIT_K_TARGET_TILES_A8_TILE32_W8: u32 = 1024;

fn bucket(
    value: u32,
    bucket_maxes: &[u32],
) -> usize {
    bucket_maxes.partition_point(|&max| value > max)
}

pub fn mxu_mn_tile(
    is_a_int8: bool,
    m: u32,
    n: u32,
) -> GemmTiling {
    match (is_a_int8, bucket(m, &MXU_M_BUCKET_MAXES), bucket(n, &MXU_N_BUCKET_MAXES)) {
        (_, _, 0) => GemmTiling::Tile64x32x256_Simdgroups4x1,
        (false, 0..=1, _) => GemmTiling::Tile32x64x256_Simdgroups2x2,
        (false, 3..=4, 2) => GemmTiling::Tile128x128x256_Simdgroups4x4,
        (true, 0, _) => GemmTiling::Tile16x32x256_Simdgroups1x1,
        (true, 1, _) => GemmTiling::Tile32x64x256_Simdgroups2x2,
        (true, 4, _) => GemmTiling::Tile128x128x256_Simdgroups4x4,
        _ => MXU_DEFAULT_TILE,
    }
}

pub fn mxu_int8_gemm_tile(
    m: u32,
    n: u32,
    weight_bits: u32,
) -> GemmTiling {
    match mxu_mn_tile(true, m, n) {
        GemmTiling::Tile128x128x256_Simdgroups4x4 => MXU_DEFAULT_TILE,
        GemmTiling::Tile16x32x256_Simdgroups1x1 => GemmTiling::Tile16x32x256_Simdgroups1x1x4,
        tiling @ GemmTiling::Tile64x32x256_Simdgroups4x1 => tiling,
        _ if weight_bits == 2 && m <= W2_TILE16_MAX_M => GemmTiling::Tile16x32x256_Simdgroups1x1x4,
        tiling => tiling,
    }
}

pub fn mxu_fp_tile(
    m: u32,
    n: u32,
    k: u32,
) -> GemmTiling {
    // At most two K steps and few columns: a threadgroup is all latency, so the smallest tile wins.
    if k <= SHORT_K_MAX && (64..=SHORT_K_N_MAX).contains(&n) && matches!(bucket(m, &MXU_M_BUCKET_MAXES), 1 | 2) {
        return GemmTiling::Tile16x32x256_Simdgroups1x1;
    }
    if m >= 64 || n < 64 {
        return mxu_mn_tile(false, m, n);
    }
    if n == k {
        return if m < MXU_SKINNY_M_MAX && k <= SKINNY_SQUARE_K_MAX {
            GemmTiling::Tile16x32x256_Simdgroups1x1
        } else {
            GemmTiling::Tile32x64x256_Simdgroups2x2
        };
    }
    if m >= MXU_SKINNY_M_MAX {
        return mxu_mn_tile(false, m, n);
    }
    if k > n {
        return GemmTiling::Tile16x128x256_Simdgroups1x4;
    }
    if n > READOUT_N_TO_K_RATIO.saturating_mul(k) {
        return GemmTiling::Tile16x32x256_Simdgroups1x1;
    }
    if (k >= WIDE_N_DEEP_K_MIN && n >= WIDE_N_DEEP_K_RATIO.saturating_mul(k))
        || (k == WIDE_N_MODERATE_K && n >= WIDE_N_MODERATE_K_RATIO.saturating_mul(k))
    {
        return GemmTiling::Tile16x128x256_Simdgroups1x4;
    }
    GemmTiling::Tile32x64x256_Simdgroups2x2
}

pub fn simdgroup_quant_tile(m: u32) -> GemmTiling {
    if m <= SIMDGROUP_QUANT_NARROW_TILE_M_MAX {
        GemmTiling::Tile8x32x32_Simdgroups1x1
    } else if (1..=SIMDGROUP_QUANT_WIDE_BLOCK_M / 2).contains(&(m % SIMDGROUP_QUANT_WIDE_BLOCK_M)) {
        // The last wide block would be at most half full: the narrow tile pads fewer rows.
        GemmTiling::Tile32x32x32_Simdgroups2x2
    } else {
        GemmTiling::Tile64x64x32_Simdgroups2x2
    }
}

/// The 16-row tile and its split-K target, where it beats `simdgroup_quant_tile`. Use it only if the split is at least
/// `SIMDGROUP_QUANT_TILE16_SPLIT_K_MIN`.
pub fn simdgroup_quant_tile16(
    shape: MatmulShape,
    gpu_core_count: u32,
) -> Option<(GemmTiling, u32)> {
    let wide = (9..=16).contains(&shape.m) && shape.n >= SIMDGROUP_QUANT_TILE16_N_MIN;
    let reduce_pays_off = match shape.b {
        WeightFormat::Affine(q) if q.bits == 8 => true,
        WeightFormat::Affine(q) if q.bits == 4 => {
            shape.n < SIMDGROUP_QUANT_TILE16_W4_N_END || shape.k >= SIMDGROUP_QUANT_TILE16_W4_LONG_K_MIN
        },
        _ => false,
    };
    let measured = !shape.a_is_quantized()
        && !shape.d_transform.contains(GemmDTransform::RHT)
        && gpu_core_count >= SIMDGROUP_QUANT_TILE16_CORES_MIN;
    let tiling = GemmTiling::Tile16x32x32_Simdgroups2x1;
    (wide && reduce_pays_off && measured)
        .then(|| (tiling, SIMDGROUP_QUANT_TILE16_SPLIT_K.saturating_mul(shape.n.div_ceil(tiling.block_n()))))
}

pub fn trellis_tile(
    shape: MatmulShape,
    layout: TrellisLayout,
    engine: GemmEngine,
    gpu_core_count: u32,
) -> (GemmTiling, u32) {
    let (m, n, k) = (shape.m, shape.n, shape.k);
    match (layout, engine) {
        (TrellisLayout::TailBiting(_), GemmEngine::Simdgroup) => (simdgroup_quant_tile(m), 1),
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu) if shape.a_is_quantized() && m > 16 => {
            let tiles = m.div_ceil(64).saturating_mul(n.div_ceil(32));
            let tiling = if tiles < 3 * gpu_core_count && k.is_multiple_of(256) {
                GemmTiling::Tile64x16x256_Simdgroups1x1x4
            } else if (m <= 64 || tiles < 6 * gpu_core_count) && k.is_multiple_of(128) {
                GemmTiling::Tile64x32x128_Simdgroups1x2x2
            } else {
                GemmTiling::Tile64x32x256_Simdgroups1x2
            };
            (tiling, 1)
        },
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu) if m <= 16 && n.div_ceil(32) >= 8 * gpu_core_count => {
            (GemmTiling::Tile16x32x256_Simdgroups1x1, 1)
        },
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu)
            if m <= 16 && k.is_multiple_of(256) && n.div_ceil(16) < 6 * gpu_core_count =>
        {
            (GemmTiling::Tile16x16x256_Simdgroups1x1x4, 1)
        },
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu) if m <= 16 && k.is_multiple_of(128) => {
            (GemmTiling::Tile16x32x128_Simdgroups1x2x2, 1)
        },
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu) if m <= 16 => {
            (GemmTiling::Tile16x32x256_Simdgroups1x1, SPLIT_K_TARGET_TILES_FP)
        },
        (TrellisLayout::TailBiting(_), GemmEngine::Mxu) => (MXU_DEFAULT_TILE, SPLIT_K_TARGET_TILES_FP),
        (TrellisLayout::Open(_), GemmEngine::Simdgroup) if m <= 16 => {
            (GemmTiling::Tile16x32x32_Simdgroups2x1, SPLIT_K_TARGET_TILES_TRELLIS_TILE16)
        },
        (TrellisLayout::Open(_), GemmEngine::Simdgroup) => {
            (simdgroup_quant_tile(m), SPLIT_K_TARGET_TILES_TRELLIS_SIMDGROUP)
        },
        // The M16 wide finalist favored a 32x64 tile and a 256-workgroup target.
        (TrellisLayout::Open(_), GemmEngine::Mxu) if m == 16 && n >= 4096 && (2048..=5120).contains(&k) => {
            (GemmTiling::Tile32x64x256_Simdgroups2x2, SPLIT_K_TARGET_TILES_A8)
        },
        (TrellisLayout::Open(_), GemmEngine::Mxu) => match mxu_mn_tile(true, m, n) {
            tile @ GemmTiling::Tile16x32x256_Simdgroups1x1 => (tile, SPLIT_K_TARGET_TILES_A8_TILE16X32),
            GemmTiling::Tile32x64x256_Simdgroups2x2 => (MXU_DEFAULT_TILE, SPLIT_K_TARGET_TILES_A8_TILE32_W4),
            tile @ GemmTiling::Tile128x128x256_Simdgroups4x4 => (tile, SPLIT_K_TARGET_TILES_A8),
            _ => (MXU_DEFAULT_TILE, SPLIT_K_TARGET_TILES_A8),
        },
    }
}

pub fn split_k_target_tiles(
    shape: MatmulShape,
    tiling: GemmTiling,
) -> u32 {
    if !shape.a_is_quantized() {
        return SPLIT_K_TARGET_TILES_FP;
    }
    let WeightFormat::Affine(q) = shape.b else {
        return SPLIT_K_TARGET_TILES_A8;
    };
    match (tiling, q.bits) {
        (GemmTiling::Tile32x64x256_Simdgroups2x2, 4) => SPLIT_K_TARGET_TILES_A8_TILE32_W4,
        // One row block: the split-K reduce costs more than it saves.
        (GemmTiling::Tile32x64x256_Simdgroups2x2, 8) if shape.m <= tiling.block_m() => 1,
        (GemmTiling::Tile32x64x256_Simdgroups2x2, _) => SPLIT_K_TARGET_TILES_A8_TILE32_W8,
        (GemmTiling::Tile16x32x256_Simdgroups1x1, 2) => SPLIT_K_TARGET_TILES_A8_TILE16X32,
        // W2 K slices are short; split-K's reduce costs more than it saves.
        (GemmTiling::Tile16x32x256_Simdgroups1x1x4, 2) => 1,
        (GemmTiling::Tile16x32x256_Simdgroups1x1x4, 4) => SPLIT_K_TARGET_TILES_A8,
        (GemmTiling::Tile16x32x256_Simdgroups1x1x4, _) => SPLIT_K_TARGET_TILES_A8_TILE16X32_K_SPLIT,
        _ => SPLIT_K_TARGET_TILES_A8,
    }
}

pub fn stage_rht(
    plan: GemmPlan,
    shape: MatmulShape,
    transform: GemmDTransform,
) -> bool {
    if !transform.contains(GemmDTransform::RHT) {
        return false;
    }
    if plan.engine == GemmEngine::Simdgroup {
        return true;
    }
    if plan.tiling.simdgroups_k() > 1 {
        return false;
    }

    let tiles = shape.m.div_ceil(plan.tiling.block_m()).saturating_mul(shape.n.div_ceil(plan.tiling.block_n()));
    let WeightFormat::Affine(q) = shape.b else {
        return false;
    };
    match (q.bits, q.method) {
        (2, _) => tiles >= 1024,
        (4, QuantizationMethod::ScaleZeroPoint) => shape.m >= 128 && shape.n >= 16_384,
        (8, _) if (33..64).contains(&shape.m) && shape.n >= 32_768 => true,
        (8, QuantizationMethod::ScaleSymmetric) if q.group_size == 64 => {
            tiles > 4 && (shape.m >= 64 || (shape.m > 32 && shape.n >= 12_288))
        },
        _ => false,
    }
}
