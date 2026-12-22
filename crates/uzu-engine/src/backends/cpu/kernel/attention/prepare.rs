use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{
    backends::{
        common::gpu_types::{
            kv_layout,
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::{RoPEGridParams, RoPEKind},
            trie::TrieNode,
        },
        cpu::kernel::{
            activation_transform::{INT8_SYMMETRIC_QUANTIZATION_MAXIMUM as INT8_MAX, hadamard_transform},
            attention::rope::{mrope_axis_offset, mrope_coordinates, rope_rotate},
        },
    },
    data_type::DataTypeRepr,
};

#[kernel(AttentionPrepare)]
#[variants(ElementT, bf16, f32)]
#[variants(HEAD_DIM, 64, 128, 256, 512)]
pub fn attention_prepare<ElementT: DataTypeRepr + Float, const HEAD_DIM: u32>(
    qkvg: *const ElementT,
    #[optional(has_queries)] q_codes: Option<*mut i8>,
    #[optional(has_queries)] q_scales: Option<*mut bf16>,
    #[optional(append_kv)] k_codes: Option<*mut i8>,
    #[optional(append_kv)] k_scales: Option<*mut bf16>,
    #[optional(append_kv && !pool_keys)] v_codes: Option<*mut u8>,
    #[optional(append_kv && !pool_keys)] v_scales: Option<*mut bf16>,
    #[optional(rope_kind != RoPEKind::None)] rope_inverse_frequencies: Option<*const f32>,
    #[optional(has_query_norm_scales)] query_norm_scales: Option<*const f32>,
    #[optional(has_key_norm_scales)] key_norm_scales: Option<*const f32>,
    #[optional(has_value_norm_scales)] value_norm_scales: Option<*const f32>,
    #[optional(pool_keys)] block_token_rows: Option<*const i32>,
    #[optional(pool_keys)] raw_keys: Option<*mut ElementT>,
    norm_params: QKVNormParams,
    num_q_heads: u32,
    #[optional(rope_kind != RoPEKind::None)] rope_dim: Option<u32>,
    #[optional(rope_kind != RoPEKind::None)] rope_scale: Option<f32>,
    #[optional(rope_kind != RoPEKind::None)] rope_position_offset: Option<u32>,
    #[optional(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid)] rope_grid: Option<
        RoPEGridParams,
    >,
    kv_token_offset: u32,
    input_row_stride: u32,
    suffix_length: u32,
    #[optional(pool_keys)] prefix_tokens: Option<u32>,
    #[optional(has_log_scaling)] log_scaling_position_offset: Option<u32>,
    #[optional(has_trie)] trie: Option<*const TrieNode>,
    #[optional(pool_keys && (rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid))]
    raw_rope_coordinates: Option<*mut u32>,
    #[optional(has_relative_bias)] relative_profiles: Option<*const f32>,
    #[optional(has_relative_bias)] relative_logits: Option<*mut bf16>,
    #[specialize] rope_kind: RoPEKind,
    #[specialize] num_kv_heads: u32,
    #[specialize] backend_opaque_layout: u32,
    #[specialize] append_kv: bool,
    #[specialize] has_queries: bool,
    #[specialize] has_query_norm_scales: bool,
    #[specialize] has_key_norm_scales: bool,
    #[specialize] has_value_norm_scales: bool,
    #[specialize] pool_keys: bool,
    #[specialize] compression_ratio: u32,
    #[specialize] has_trie: bool,
    #[specialize] has_relative_bias: bool,
    #[specialize]
    #[optional(has_relative_bias)]
    relative_channels: Option<u32>,
    #[specialize]
    #[optional(has_relative_bias)]
    relative_extent: Option<u32>,
    #[specialize]
    #[optional(has_relative_bias)]
    relative_offset: Option<u32>,
    #[specialize]
    #[optional(has_relative_bias)]
    relative_clip_threshold: Option<f32>,
    #[specialize]
    #[optional(has_relative_bias)]
    relative_clip_epsilon: Option<f32>,
    #[specialize] has_log_scaling: bool,
    #[specialize]
    #[optional(has_log_scaling)]
    log_scaling_alpha: Option<f32>,
    #[specialize]
    #[optional(has_log_scaling)]
    log_scaling_position_floor: Option<u32>,
) {
    let head_dim = HEAD_DIM as usize;
    let has_rope = rope_kind != RoPEKind::None;
    let has_mrope = matches!(rope_kind, RoPEKind::ContiguousGrid | RoPEKind::InterleavedGrid);
    let rope_dim = if has_rope {
        rope_dim.unwrap() as usize
    } else {
        0
    };
    assert_eq!(backend_opaque_layout, 0);
    let mut values = vec![0.0f32; head_dim];
    let mut normalized = if norm_params.op.iter().any(|&op| op != QKVL2Op::None as u32) {
        vec![ElementT::zero(); head_dim]
    } else {
        Vec::new()
    };
    let mut mean = vec![ElementT::zero(); head_dim * usize::from(pool_keys)];
    let ratio = compression_ratio as usize;
    let prefix = prefix_tokens.unwrap_or(0) as usize;
    // One key head: cached partial block, then one raw row per draft node.
    let block_start = prefix - prefix % ratio.max(1);
    let raw_row = |row: usize| unsafe { raw_keys.unwrap().add(row * head_dim) };
    let rope_coordinates = raw_rope_coordinates.map(|coordinates| coordinates.cast::<[u32; 3]>());
    let v_head_start = num_q_heads + num_kv_heads;
    let head_count = if pool_keys {
        v_head_start
    } else {
        v_head_start + num_kv_heads
    };
    for head in 0..head_count {
        let is_query = has_queries && head < num_q_heads;
        if !append_kv && !is_query {
            continue;
        }
        let is_key = !is_query && head < v_head_start;
        let is_pooled_key = pool_keys && is_key;
        let (kv_head, scales) = match (is_query, is_key) {
            (true, _) => (0, q_scales),
            (_, true) => (head - num_q_heads, k_scales),
            _ => (head - v_head_start, v_scales),
        };
        let (norm, norm_scales) = if is_query {
            (0, has_query_norm_scales.then(|| query_norm_scales.unwrap()))
        } else if is_key {
            (1, has_key_norm_scales.then(|| key_norm_scales.unwrap()))
        } else {
            (2, has_value_norm_scales.then(|| value_norm_scales.unwrap()))
        };
        for token in 0..suffix_length {
            let height = if has_trie {
                unsafe { (*trie.unwrap().add(token as usize)).height }
            } else {
                token
            };
            let rope_row = if is_pooled_key {
                (prefix as u32 + height + 1).saturating_sub(compression_ratio)
            } else {
                height
            };
            let mut rope_position = if is_pooled_key {
                rope_row
            } else {
                rope_position_offset.unwrap_or(0) + rope_row
            };
            let (mut grid_row, mut grid_column) = (0, 0);
            if has_mrope {
                // Rows are cells of grids in raster order: a text token is a 1x1 grid, a trie node sits at its height
                let batch_row = rope_row.checked_sub(if is_pooled_key {
                    prefix as u32
                } else {
                    0
                });
                [rope_position, grid_column, grid_row] = match batch_row {
                    Some(row) => mrope_coordinates(rope_grid.unwrap(), rope_position_offset.unwrap(), row),
                    None => unsafe { *rope_coordinates.unwrap() },
                };
            }
            let mut source = unsafe { qkvg.add((token * input_row_stride + head * HEAD_DIM) as usize) };
            if is_pooled_key {
                let token = token as usize;
                let slot = ratio - 1 + token;
                unsafe { std::ptr::copy_nonoverlapping(source, raw_row(slot), head_dim) };
                if let Some(coordinates) = rope_coordinates {
                    unsafe {
                        *coordinates.add(slot) =
                            mrope_coordinates(rope_grid.unwrap(), rope_position_offset.unwrap(), height)
                    };
                }
                if !(prefix + height as usize + 1).is_multiple_of(ratio) {
                    let row = (kv_token_offset as usize + token) * num_kv_heads as usize + kv_head as usize;
                    unsafe {
                        std::ptr::write_bytes(k_codes.unwrap().add(row * head_dim), 0, head_dim);
                        *k_scales.unwrap().add(row) = bf16::ONE;
                    }
                    continue;
                }
                values.fill(0.0);
                for i in 0..ratio {
                    let slot = unsafe { *block_token_rows.unwrap().add(token * ratio + i) } as usize;
                    let row = match slot.checked_sub(prefix) {
                        Some(suffix_row) => unsafe {
                            qkvg.add(suffix_row * input_row_stride as usize + head as usize * head_dim)
                        },
                        None => raw_row(slot - block_start).cast_const(),
                    };
                    for (channel, sum) in values.iter_mut().enumerate() {
                        *sum += unsafe { *row.add(channel) }.to_f32().unwrap();
                    }
                }
                for (mean, sum) in mean.iter_mut().zip(&values) {
                    *mean = ElementT::from(sum / ratio as f32).unwrap();
                }
                source = mean.as_ptr();
            }
            let op = norm_params.op[norm];
            if op != QKVL2Op::None as u32 {
                let input = unsafe { std::slice::from_raw_parts(source, head_dim) };
                let sum: f32 = input.iter().map(|v| v.to_f32().unwrap().powi(2)).sum();
                let row_scale = if op == QKVL2Op::Clip as u32 {
                    (norm_params.clip_threshold[norm] / (sum.sqrt() + norm_params.epsilon[norm])).min(1.0)
                } else {
                    (sum / head_dim as f32 + norm_params.epsilon[norm]).sqrt().recip()
                };
                for (channel, output) in normalized.iter_mut().enumerate() {
                    let value = input[channel].to_f32().unwrap() * row_scale;
                    *output = if let Some(scales) = norm_scales {
                        let scale = unsafe { *scales.add(channel) } + norm_params.scale_offset[norm];
                        if norm_params.full_layer[norm] != 0 {
                            ElementT::from(value * scale).unwrap()
                        } else {
                            ElementT::from(value).unwrap() * ElementT::from(scale).unwrap()
                        }
                    } else {
                        ElementT::from(value).unwrap()
                    };
                }
                source = normalized.as_ptr();
            }
            let has_adjacent_pairs =
                rope_kind == RoPEKind::ContiguousGrid && rope_grid.unwrap().has_adjacent_pairs != 0;
            for (channel, value) in values.iter_mut().enumerate() {
                let element = if (is_query || is_key) && channel < rope_dim {
                    let half_dim = rope_dim / 2;
                    // Adjacent channels (2i, 2i + 1) rotate like channels (i, i + half_dim)
                    let (paired_channel, rope_channel) = if has_adjacent_pairs {
                        (channel ^ 1, channel / 2 + channel % 2 * half_dim)
                    } else {
                        ((channel + half_dim) % rope_dim, channel)
                    };
                    let mut position = rope_position;
                    if has_mrope {
                        let grid = rope_grid.unwrap();
                        position += mrope_axis_offset(
                            (rope_channel % half_dim) as u32,
                            half_dim as u32,
                            grid_row,
                            grid_column,
                            grid.height_pairs,
                            grid.width_pairs,
                            rope_kind == RoPEKind::InterleavedGrid,
                        );
                    }
                    let rotated = rope_rotate(
                        unsafe { *source.add(channel) }.to_f32().unwrap(),
                        unsafe { *source.add(paired_channel) }.to_f32().unwrap(),
                        rope_inverse_frequencies.unwrap(),
                        rope_scale.unwrap(),
                        position,
                        rope_channel,
                        rope_dim,
                    );
                    ElementT::from(rotated).unwrap()
                } else {
                    unsafe { *source.add(channel) }
                }
                .to_f32()
                .unwrap();
                let sign_word = kv_layout::ROTATION_SIGN_BITS[channel / kv_layout::WORD_BITS as usize % 8];
                let flip_sign = (sign_word >> (channel % kv_layout::WORD_BITS as usize)) & 1 != 0;
                *value = if flip_sign {
                    -element
                } else {
                    element
                };
            }
            hadamard_transform(&mut values);
            let maximum = values.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
            let scale = bf16::from_f32(if maximum > 0.0 {
                maximum / INT8_MAX
            } else {
                1.0
            });
            let scale_index = if is_query {
                (head * suffix_length + token) as usize
            } else {
                ((kv_token_offset + token) * num_kv_heads + kv_head) as usize
            };
            for (channel, &value) in values.iter().enumerate() {
                let code = (value / scale.to_f32()).round_ties_even().clamp(-INT8_MAX, INT8_MAX) as i8;
                unsafe {
                    if is_query {
                        *q_codes.unwrap().add(scale_index * head_dim + channel) = code;
                    } else if is_key {
                        *k_codes.unwrap().add(scale_index * head_dim + channel) = code;
                    } else {
                        *v_codes.unwrap().add(scale_index * head_dim + channel) =
                            (i16::from(code) + kv_layout::V_CODE_BIAS) as u8;
                    }
                }
            }
            let log_scale = if has_log_scaling && is_query {
                let position = (log_scaling_position_offset.unwrap() + height + 1) as f32;
                1.0 + log_scaling_alpha.unwrap() * (position / log_scaling_position_floor.unwrap() as f32).max(1.0).ln()
            } else {
                1.0
            };
            unsafe { *scales.unwrap().add(scale_index) = bf16::from_f32(scale.to_f32() * log_scale) };
            if has_relative_bias && is_query {
                let (channels, extent) = (relative_channels.unwrap() as usize, relative_extent.unwrap() as usize);
                let states: Vec<f32> = (0..channels)
                    .map(|channel| {
                        let index = (token * input_row_stride + relative_offset.unwrap()) as usize
                            + head as usize * channels
                            + channel;
                        unsafe { *qkvg.add(index) }.to_f32().unwrap()
                    })
                    .collect();
                let norm = states.iter().map(|state| state * state).sum::<f32>().sqrt();
                let factor =
                    (relative_clip_threshold.unwrap() / (norm + relative_clip_epsilon.unwrap())).min(1.0) * log_scale;
                for distance in 0..extent {
                    let logit = states
                        .iter()
                        .enumerate()
                        .map(|(channel, state)| {
                            state * factor * unsafe { *relative_profiles.unwrap().add(channel * extent + distance) }
                        })
                        .sum::<f32>();
                    let index = ((token * num_q_heads + head) as usize) * extent + distance;
                    unsafe { *relative_logits.unwrap().add(index) = bf16::from_f32(logit) };
                }
            }
        }
    }
}
