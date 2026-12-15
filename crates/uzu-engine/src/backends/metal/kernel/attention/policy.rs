use std::cmp::Reverse;

use crate::{
    backends::metal::gpu_types::{
        attention::{AttnParams, SPARSE_LAYER_MAX_SPLITS, SparseLayerStage},
        kv_layout,
    },
    data_type::DataType,
};

const MXU_DECODE_MAX_SUFFIX: u32 = 64;
// Measured best: more rows cost occupancy.
const PREFILL_TILE_ROWS: u32 = 2 * kv_layout::TILE_QUERIES;
const DECODE_THREADGROUPS_PER_CORE: u32 = 4;
// Fill the GPU only if it at least doubles the splits.
const FILL_SPLITS_MIN_GAIN: u32 = 2;
const PREFILL_SPLIT_KEYS: u32 = 2048;
const PREFILL_SPLIT_MIN_KV: u32 = 16384;
const PREFILL_SPLIT_SCRATCH_BYTES: u64 = 256 << 20;
const SPARSE_THREADGROUPS_PER_CORE: u32 = 4;
const SPARSE_MIN_FILL_SPLITS: u32 = 3;
const SPARSE_SPLITS_TARGET: u32 = 8;

// Simd decode, measured on M2/M4.
const SIMD_SIMDGROUPS_PER_CORE: u32 = 8;
const SIMD_MIN_THREADGROUPS_PER_CORE: u32 = 2;
const SIMD_KEY_SPLIT_MAX_SIMDGROUPS: u32 = 4;
const SIMD_KEY_SPLIT_MAX_FILLS: u32 = 8;
const SIMD_KEYS_PER_SPLIT: u32 = 150;

/// Splits per (row, kv head) of the staged sparse Matrix: four threadgroups per core. When that fills fewer than three
/// splits each threadgroup walks too many key tiles (b32 32K: 1 split 372 us, 8 splits 281 us on 10 cores), so up to 8
/// splits at a fourth of the (row, kv head) pairs.
pub fn sparse_splits(
    gpu_cores: u32,
    rows: u32,
    blocks_per_query: u32,
    compression_ratio: u32,
) -> u32 {
    let fill = (SPARSE_THREADGROUPS_PER_CORE * gpu_cores).div_ceil(rows);
    let splits = if fill < SPARSE_MIN_FILL_SPLITS {
        fill.max((rows / 4).min(SPARSE_SPLITS_TARGET))
    } else {
        fill
    };
    splits.min((blocks_per_query * compression_ratio).div_ceil(kv_layout::TILE_KEYS)).max(1)
}

/// Whether AttentionSparseLayer is faster than the staged path (measured on 10, 12, 20 and 40 cores): at most 32 rows
/// and one row per 25 cores squared (4 rows on 10 cores, 16 on 20), while the scores (rows times candidates) stay
/// below 13200 per core.
pub fn sparse_layer_beats_staged(
    gpu_cores: u32,
    rows: u32,
    candidates: u32,
) -> bool {
    rows <= SPARSE_LAYER_MAX_ROWS
        && rows * SPARSE_LAYER_CORES_SQUARED_PER_ROW <= gpu_cores * gpu_cores
        && rows * candidates <= SPARSE_LAYER_SCORES_PER_CORE * gpu_cores
}

/// Splits per (row, kv head) of AttentionSparseLayer: the resident threadgroups spread over the rows, so each
/// threadgroup walks few key tiles. Fewer than 16 (row, kv head) pairs leave a tenth of them free: splits past
/// that lose (b6: 23 splits +2.5 us over 21).
pub fn sparse_layer_splits(
    gpu_cores: u32,
    rows: u32,
    blocks_per_query: u32,
    compression_ratio: u32,
) -> u32 {
    let resident = SPARSE_LAYER_RESIDENT_PER_CORE * gpu_cores;
    let budget = if rows < SPARSE_LAYER_FULL_FILL_ROWS {
        resident * 9 / 10
    } else {
        resident
    };
    (budget / rows)
        .min(SPARSE_LAYER_MAX_SPLITS)
        .min((blocks_per_query * compression_ratio).div_ceil(kv_layout::TILE_KEYS))
        .max(1)
}

/// Whether scoring the incomplete block's tile ahead of the selection wait shortens the longest split: the last
/// split of `keys` full-block keys plus that tile would otherwise end on a lone tile after the wait.
pub fn sparse_layer_scores_partial_first(
    splits: u32,
    head_dim: u32,
    keys: u32,
) -> bool {
    let tiles = keys / kv_layout::TILE_KEYS;
    let steps_per_split = |tiles: u32| {
        (0..splits)
            .map(|split| {
                ((split + 1) * tiles / splits - split * tiles / splits).div_ceil(head_dim / kv_layout::SLICE_DIMS)
            })
            .max()
    };
    steps_per_split(tiles + 1) > steps_per_split(tiles)
}

pub fn tile_order(
    rows: u32,
    grouped_rows: u32,
    suffix_length: u32,
    use_mxu: bool,
) -> (u32, Reverse<u32>) {
    if use_mxu && suffix_length > MXU_DECODE_MAX_SUFFIX {
        (rows.abs_diff(PREFILL_TILE_ROWS), Reverse(0))
    } else if use_mxu {
        (grouped_rows.div_ceil(rows) * rows, Reverse(rows))
    } else {
        // Every threadgroup reads all of K and V, so fewer threadgroups read less.
        let threadgroups = grouped_rows.div_ceil(rows);
        (threadgroups, Reverse(0))
    }
}

pub fn splits(
    params: &AttnParams,
    head_dim: u32,
    split_rows: u32,
    gpu_cores: u32,
    threadgroups: u32,
    useful_simdgroups: Option<u32>,
    use_mxu: bool,
    sliding_window_size: Option<u32>,
) -> u32 {
    let threadgroups = threadgroups.max(1);
    // Simd kernels walk only the window and the suffix.
    let keys = if let Some(window) = sliding_window_size
        && !use_mxu
    {
        window.saturating_add(params.q_len).min(params.k_len)
    } else {
        params.k_len
    };
    let splits = if params.q_len > MXU_DECODE_MAX_SUFFIX {
        prefill_splits(params, keys, head_dim, split_rows)
    } else if use_mxu {
        mxu_decode_splits(params, head_dim, gpu_cores, threadgroups)
    } else {
        simd_decode_splits(keys, head_dim, gpu_cores, threadgroups, useful_simdgroups)
    };
    // Two more blocks for window ends that are not block aligned.
    let max_splits = keys.div_ceil(kv_layout::TILE_KEYS) + 2;
    splits.clamp(1, max_splits.min(params.nk).max(1))
}

fn prefill_splits(
    params: &AttnParams,
    keys: u32,
    head_dim: u32,
    split_rows: u32,
) -> u32 {
    if params.k_len < PREFILL_SPLIT_MIN_KV {
        return 1;
    }
    let row_bytes = head_dim as u64 * DataType::BF16.size_in_bytes() as u64 + 2 * DataType::F32.size_in_bytes() as u64;
    let scratch_splits = (PREFILL_SPLIT_SCRATCH_BYTES / (split_rows as u64 * row_bytes)) as u32;
    let rounded_splits = (keys + PREFILL_SPLIT_KEYS / 2) / PREFILL_SPLIT_KEYS;
    rounded_splits.min(scratch_splits)
}

fn mxu_decode_splits(
    params: &AttnParams,
    head_dim: u32,
    gpu_cores: u32,
    threadgroups: u32,
) -> u32 {
    let query_tokens = params.q_len.max(kv_layout::TILE_QUERIES);
    let splits = (params.k_len as f32 / query_tokens as f32).sqrt().round() as u32;
    let fill_splits = (gpu_cores * DECODE_THREADGROUPS_PER_CORE)
        .div_ceil(threadgroups)
        .min(params.nk.div_ceil(head_dim / kv_layout::SLICE_DIMS));
    if fill_splits >= FILL_SPLITS_MIN_GAIN * splits {
        fill_splits
    } else {
        splits
    }
}

fn simd_decode_splits(
    keys: u32,
    head_dim: u32,
    gpu_cores: u32,
    threadgroups: u32,
    useful_simdgroups: Option<u32>,
) -> u32 {
    let (threadgroups_per_core, split_by_keys) = if let Some(simdgroups) = useful_simdgroups {
        (
            (SIMD_SIMDGROUPS_PER_CORE / simdgroups).max(SIMD_MIN_THREADGROUPS_PER_CORE),
            head_dim <= 128 && simdgroups <= SIMD_KEY_SPLIT_MAX_SIMDGROUPS,
        )
    } else {
        // Vector kernel.
        (DECODE_THREADGROUPS_PER_CORE, head_dim == 128)
    };
    let fill_splits = |fills: u32| (fills * gpu_cores * threadgroups_per_core).div_ceil(threadgroups);
    if !split_by_keys {
        return fill_splits(1);
    }
    let key_splits = keys.next_multiple_of(kv_layout::TILE_KEYS) / SIMD_KEYS_PER_SPLIT;
    fill_splits(1).max(key_splits.min(fill_splits(SIMD_KEY_SPLIT_MAX_FILLS)))
}

// Resident AttentionSparseLayer threadgroups per GPU core (measured on M5 Max).
pub const SPARSE_LAYER_RESIDENT_PER_CORE: u32 = 7;
// Rows (times kv heads) from which splits may fill every resident threadgroup.
const SPARSE_LAYER_FULL_FILL_ROWS: u32 = 16;
const SPARSE_LAYER_MAX_ROWS: u32 = 32;
const SPARSE_LAYER_CORES_SQUARED_PER_ROW: u32 = 25;
const SPARSE_LAYER_SCORES_PER_CORE: u32 = 13_200;
// Indexer prepare, score and prepare tasks per core up to which smaller score tasks pay (b32 4K and b16 16K win at 232
// tasks of 40 cores, b4 32K loses at 281).
pub const SPARSE_LAYER_SCORE_TILED_PER_CORE: u32 = 6;

/// Ticket order as (stage, first task, task count) segments, topological for every wait. The indexer prepare and
/// scores come first, the attention prepare fills their gaps, the chunk-parallel selection (counts, then writes, one task
/// per row and chunk) follows. A row's merges follow its splits while every split still
/// fits the first `resident` tickets, the other merges come last: a claimed merge holds its slot until its splits end.
pub fn sparse_layer_schedule(
    resident: u32,
    index_prepare_tasks: u32,
    score_tasks: u32,
    prepare_tasks: u32,
    select_tasks: u32,
    rows: u32,
    splits_per_row: u32,
    merges_per_row: u32,
) -> Vec<u32> {
    let mut schedule = Vec::new();
    let mut push = |stage: SparseLayerStage, first: u32, count: u32| schedule.extend([stage as u32, first, count]);
    push(SparseLayerStage::IndexPrepare, 0, index_prepare_tasks);
    push(SparseLayerStage::Score, 0, score_tasks);
    push(SparseLayerStage::Prepare, 0, prepare_tasks);
    if select_tasks != 0 {
        push(SparseLayerStage::SelectCount, 0, select_tasks);
        push(SparseLayerStage::SelectWrite, 0, select_tasks);
    }
    let mut tickets = index_prepare_tasks + score_tasks + prepare_tasks + 2 * select_tasks;
    let mut deferred = rows;
    for row in 0..rows {
        push(SparseLayerStage::Matrix, row * splits_per_row, splits_per_row);
        tickets += splits_per_row;
        if deferred == rows && tickets + merges_per_row + (rows - row - 1) * splits_per_row <= resident {
            push(SparseLayerStage::Combine, row * merges_per_row, merges_per_row);
            tickets += merges_per_row;
        } else if deferred == rows {
            deferred = row;
        }
    }
    if deferred < rows {
        push(SparseLayerStage::Combine, deferred * merges_per_row, (rows - deferred) * merges_per_row);
    }
    schedule
}
