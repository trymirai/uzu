use futures::executor::block_on;
use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::{
            qkv_norm::{QKVL2Op, QKVNormParams},
            rope::{RoPEGridParams, RoPEKind},
            trie::TrieNode,
        },
        kernel::AttentionPrepareKernel,
    },
    config::rope::AnyRoPEConfig,
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        cell_grid::CellGrid,
        mixer::attention::{
            KVCacheState,
            rope::{RoPE, RoPEAxes},
        },
    },
    tests::{
        attention::kv_layout,
        helpers::{buffer_to_vec, create_buffer_with_data, for_each_backend},
    },
};

#[derive(Debug, PartialEq)]
struct PrepareOutput {
    codes: [Vec<u8>; 3],
    scales: [Vec<bf16>; 3],
    raw_keys: Option<Vec<bf16>>,
}

#[derive(Clone, Copy)]
struct NormCase {
    full_layer: bool,
    ops: [QKVL2Op; 3],
    affine: [bool; 3],
}

#[derive(Clone, Copy)]
enum PrepareMode {
    Normal,
    PoolKeys,
    KeysOnly,
    KeyReference,
}

const CLIP_THRESHOLDS: [f32; 3] = [2.0, 22.627417, 0.0];
const CLIP_NORM_RATIOS: [f32; 2] = [0.5, 3.0];

fn run_prepare<B: Backend, const DIM: usize>(
    num_q_heads: u32,
    normalization: NormCase,
    fused: bool,
    rope: Option<RoPEKind>,
    mode: PrepareMode,
    has_trie: bool,
) -> PrepareOutput {
    let grid = (rope == Some(RoPEKind::InterleavedGrid)).then_some(RoPEGridParams {
        first_cell: 4,
        grid_width: 3,
        grid_height: 2,
        height_pairs: 2,
        width_pairs: 2,
        merge_size: 1,
    });
    let rope_kind = rope.unwrap_or(RoPEKind::None);
    let rope = rope.is_some();
    const CACHE_TOKENS: usize = 64;
    const SUFFIX: usize = 2;
    const ROW_PADDING: usize = 5;
    const PREFIX: u32 = 3;
    let pool_keys = matches!(mode, PrepareMode::PoolKeys | PrepareMode::KeysOnly);
    let keys_only = matches!(mode, PrepareMode::KeysOnly);
    let key_reference = matches!(mode, PrepareMode::KeyReference);
    let rope_offset = if key_reference {
        0
    } else {
        5
    };
    let code_bytes = CACHE_TOKENS * DIM;
    let norm_params = QKVNormParams {
        op: normalization.ops.map(|op| op as u32),
        full_layer: [u32::from(normalization.full_layer); 3],
        epsilon: [1e-6, 1e-5, 1e-4],
        clip_threshold: CLIP_THRESHOLDS,
        scale_offset: [0.0, 1.0, 0.25],
    };
    let weights: [Vec<f32>; 3] =
        std::array::from_fn(|head| (0..DIM).map(|i| 0.5 + (i as f32 * 0.13 + head as f32).sin() * 0.3).collect());
    let mut rows = Vec::new();
    for token in 0..SUFFIX {
        for head in 0..num_q_heads as usize + 2 {
            let norm = if head < num_q_heads as usize {
                0
            } else {
                head - num_q_heads as usize + 1
            };
            let mut values = (0..DIM)
                .map(|i| bf16::from_f32(((token * 3 * DIM + head * DIM + i) as f32 * 0.37).sin()))
                .collect::<Vec<_>>();
            let op = normalization.ops[norm];
            if op == QKVL2Op::Clip {
                let target = CLIP_THRESHOLDS[norm] * CLIP_NORM_RATIOS[token];
                let norm = values.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>().sqrt();
                values.iter_mut().for_each(|value| *value = bf16::from_f32(value.to_f32() * target / norm));
            }
            if !fused && op != QKVL2Op::None {
                let sum = values.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>();
                let row_scale = if op == QKVL2Op::Clip {
                    (norm_params.clip_threshold[norm] / (sum.sqrt() + norm_params.epsilon[norm])).min(1.0)
                } else {
                    (sum / DIM as f32 + norm_params.epsilon[norm]).sqrt().recip()
                };
                for (i, value) in values.iter_mut().enumerate() {
                    let normalized = value.to_f32() * row_scale;
                    let scale = weights[norm][i] + norm_params.scale_offset[norm];
                    *value = if !normalization.affine[norm] {
                        bf16::from_f32(normalized)
                    } else if normalization.full_layer {
                        bf16::from_f32(normalized * scale)
                    } else {
                        bf16::from_f32(normalized) * bf16::from_f32(scale)
                    };
                }
            }
            rows.extend(values);
        }
        rows.extend([bf16::ZERO; ROW_PADDING]);
    }
    let key_offset = num_q_heads as usize * DIM;
    let row_stride = (num_q_heads as usize + 2) * DIM + ROW_PADDING;
    let keys: [Vec<bf16>; SUFFIX] =
        std::array::from_fn(|token| rows[token * row_stride + key_offset..][..DIM].to_vec());
    let cached_key: Vec<_> = keys[0].iter().map(|value| bf16::from_f32(value.to_f32() * 0.5 + 0.25)).collect();
    if key_reference {
        for (token, previous) in [&cached_key, &keys[0]].into_iter().enumerate() {
            for (channel, (&previous, &current)) in previous.iter().zip(&keys[token]).enumerate() {
                rows[token * row_stride + key_offset + channel] =
                    bf16::from_f32((previous.to_f32() + current.to_f32()) * 0.5);
            }
        }
    }
    if key_reference && !has_trie {
        rows[row_stride + key_offset..row_stride + key_offset + DIM].fill(bf16::ZERO);
    }
    let context = block_on(B::Context::new()).unwrap();
    let layout = kv_layout::<B>(&context, DIM as u32, 1);
    let qkvg = create_buffer_with_data::<B, bf16>(&context, &rows);
    let norm_scales = weights.map(|weights| create_buffer_with_data::<B, f32>(&context, &weights));
    let query_heads = if keys_only {
        0
    } else {
        num_q_heads
    };
    let has_queries = query_heads != 0;
    let query_count = query_heads as usize * SUFFIX;
    let mut q_codes = has_queries.then(|| create_buffer_with_data::<B, i8>(&context, &vec![0; query_count * DIM]));
    let mut q_scales =
        has_queries.then(|| create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; query_count]));
    let mut k_codes = create_buffer_with_data::<B, i8>(&context, &vec![0; code_bytes]);
    let mut v_codes = create_buffer_with_data::<B, u8>(&context, &vec![0; code_bytes]);
    let mut k_scales = create_buffer_with_data::<B, bf16>(&context, &[bf16::ZERO; CACHE_TOKENS]);
    let mut v_scales = create_buffer_with_data::<B, bf16>(&context, &[bf16::ZERO; CACHE_TOKENS]);
    let rope_dim = DIM as u32 / 2;
    let rope_inverse_frequencies = create_buffer_with_data::<B, f32>(
        &context,
        &(0..rope_dim / 2).map(|pair| 10_000f32.powf(-2.0 * pair as f32 / rope_dim as f32)).collect::<Vec<_>>(),
    );
    let mut affine = normalization.affine.map(|affine| affine && fused);
    affine[0] &= has_queries;
    let kernel = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
        &context,
        DataType::BF16,
        DIM as u32,
        rope_kind,
        0,
        rope.then_some(rope_dim),
        1,
        layout.backend_opaque_layout,
        true,
        has_queries,
        affine[0],
        affine[1],
        affine[2],
        pool_keys,
        4 * u32::from(pool_keys),
        has_trie,
        false,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    let nodes = create_buffer_with_data::<B, u32>(
        &context,
        bytemuck::cast_slice(&[0, 4].map(|height| TrieNode {
            trie_start: 0,
            trie_end: 0,
            height,
            parent: -1,
            acceptance_probability: 1.0,
        })),
    );
    let block_token_rows = create_buffer_with_data::<B, i32>(&context, &[0, 0, 3, 3, 3, 3, 4, 4]);
    let mut raw_keys = create_buffer_with_data::<B, bf16>(&context, &[cached_key, vec![bf16::ZERO; 5 * DIM]].concat());
    let mut rope_coordinates =
        create_buffer_with_data::<B, u32>(&context, &[[0, 1, 1], [0; 3], [0; 3], [0; 3], [0; 3]].concat());
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let input_offset = if keys_only {
        key_offset * DataType::BF16.size_in_bytes()
    } else {
        0
    };
    kernel.encode(
        (&qkvg).subrange(input_offset..),
        q_codes.as_mut(),
        q_scales.as_mut(),
        Some(&mut k_codes),
        Some(&mut k_scales),
        (!pool_keys).then_some(&mut v_codes),
        (!pool_keys).then_some(&mut v_scales),
        rope.then_some(&rope_inverse_frequencies),
        affine[0].then_some(&norm_scales[0]),
        affine[1].then_some(&norm_scales[1]),
        affine[2].then_some(&norm_scales[2]),
        pool_keys.then_some(&block_token_rows),
        pool_keys.then_some(&mut raw_keys),
        if fused {
            norm_params
        } else {
            QKVNormParams::default()
        },
        query_heads,
        rope.then_some(1.0),
        rope.then_some(rope_offset),
        grid,
        33,
        (num_q_heads + 2) * DIM as u32 + ROW_PADDING as u32,
        SUFFIX as u32,
        pool_keys.then_some(PREFIX),
        None,
        has_trie.then_some(&nodes),
        (pool_keys && grid.is_some()).then_some(&mut rope_coordinates),
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let raw_keys = pool_keys.then(|| buffer_to_vec::<B, bf16>(&context, &raw_keys));
    if let Some(raw_keys) = &raw_keys {
        assert_eq!(&raw_keys[3 * DIM..5 * DIM], keys.concat());
    }
    PrepareOutput {
        codes: [q_codes.as_ref(), Some(&k_codes), Some(&v_codes)]
            .map(|buffer| buffer.map_or_else(Vec::new, |buffer| buffer_to_vec::<B, u8>(&context, buffer))),
        scales: [q_scales.as_ref(), Some(&k_scales), Some(&v_scales)]
            .map(|buffer| buffer.map_or_else(Vec::new, |buffer| buffer_to_vec::<B, bf16>(&context, buffer))),
        raw_keys,
    }
}

#[uzu_test]
fn test_attention_prepare_fused_norm() {
    use QKVL2Op::{Clip, RmsNorm};

    fn check<const DIM: usize>() {
        for queries in [0, 1, 4] {
            for full_layer in [false, true] {
                for (ops, affine) in [
                    ([RmsNorm, RmsNorm, QKVL2Op::None], [true, true, false]),
                    ([RmsNorm, RmsNorm, RmsNorm], [false, false, false]),
                    ([QKVL2Op::None, RmsNorm, RmsNorm], [false, false, true]),
                    ([Clip, Clip, RmsNorm], [false, false, true]),
                    ([Clip, Clip, QKVL2Op::None], [false, false, false]),
                ] {
                    let case = NormCase {
                        full_layer,
                        ops,
                        affine,
                    };
                    for (rope, has_trie) in [
                        (None, true),
                        (Some(RoPEKind::Sequential), true),
                        (Some(RoPEKind::Sequential), false),
                        (Some(RoPEKind::InterleavedGrid), false),
                    ] {
                        for_each_backend!(|B| {
                            let separate =
                                run_prepare::<B, DIM>(queries, case, false, rope, PrepareMode::Normal, has_trie);
                            let fused = run_prepare::<B, DIM>(queries, case, true, rope, PrepareMode::Normal, has_trie);
                            assert_eq!(
                                separate, fused,
                                "fused norm mismatch D{DIM} queries={queries} full_layer={full_layer} rope={rope:?}"
                            );
                            if ops.contains(&Clip) {
                                return;
                            }
                            let pooled =
                                run_prepare::<B, DIM>(queries, case, true, rope, PrepareMode::PoolKeys, has_trie);
                            let key_reference =
                                run_prepare::<B, DIM>(queries, case, true, rope, PrepareMode::KeyReference, has_trie);
                            let keys_only =
                                run_prepare::<B, DIM>(queries, case, true, rope, PrepareMode::KeysOnly, has_trie);
                            assert_eq!(pooled.codes[1], keys_only.codes[1]);
                            assert_eq!(pooled.scales[1], keys_only.scales[1]);
                            assert_eq!(pooled.raw_keys, keys_only.raw_keys);
                            assert!(keys_only.codes[0].is_empty());
                            assert!(keys_only.scales[0].is_empty());
                            for (head, reference) in [fused, key_reference].iter().enumerate() {
                                assert_eq!(pooled.codes[head], reference.codes[head]);
                                assert_eq!(pooled.scales[head], reference.scales[head]);
                            }
                        });
                    }
                }
            }
        }
    }
    check::<64>();
    check::<128>();
    check::<256>();
    check::<512>();
}

/// Codes and scales of the query head of each of `rows`, rotated at `position_offset + row` or over `grid`
fn run_rope_queries<B: Backend>(
    context: &B::Context,
    dim: usize,
    rows: &[bf16],
    inverse_frequencies: &[f32],
    position_offset: u32,
    grid: Option<(RoPEKind, u32, RoPEGridParams)>,
) -> (Vec<i8>, Vec<bf16>) {
    let suffix = rows.len() / dim;
    let kernel = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
        context,
        DataType::BF16,
        dim as u32,
        grid.map_or(RoPEKind::Sequential, |(kind, ..)| kind),
        grid.map_or(0, |(_, class_rows, _)| class_rows),
        Some(2 * inverse_frequencies.len() as u32),
        1,
        kv_layout::<B>(context, dim as u32, 1).backend_opaque_layout,
        false,
        true,
        false,
        false,
        false,
        false,
        0,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .unwrap();
    let qkvg = create_buffer_with_data::<B, bf16>(context, rows);
    let inverse_frequencies_buffer = create_buffer_with_data::<B, f32>(context, inverse_frequencies);
    let mut q_codes = create_buffer_with_data::<B, i8>(context, &vec![0; suffix * dim]);
    let mut q_scales = create_buffer_with_data::<B, bf16>(context, &vec![bf16::ZERO; suffix]);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &qkvg,
        Some(&mut q_codes),
        Some(&mut q_scales),
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        Some(&inverse_frequencies_buffer),
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        QKVNormParams::default(),
        1,
        Some(1.0),
        Some(position_offset),
        grid.map(|(.., params)| params),
        0,
        dim as u32,
        suffix as u32,
        None,
        None,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        None::<&B::GlobalGpuBuffer>,
        None::<&mut B::GlobalGpuBuffer>,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    (buffer_to_vec::<B, i8>(context, &q_codes), buffer_to_vec::<B, bf16>(context, &q_scales))
}

/// Checks M-RoPE over `grid` against plain RoPE. `axes` is the axis of each pair: 0 position, 1 row, 2 column;
/// `positions` are the expected positions of each row of the batch along the three axes.
fn check_mrope<B: Backend>(
    dim: usize,
    axes: &[usize],
    grid: (RoPEKind, u32, RoPEGridParams),
    position_offset: u32,
    positions: &[[u32; 3]],
) {
    let context = block_on(B::Context::new()).unwrap();
    let pairs = axes.len();
    let frequencies: Vec<f32> = (0..pairs).map(|pair| 10_000f32.powf(-(pair as f32) / pairs as f32)).collect();
    let rows: Vec<bf16> = (0..positions.len() * dim).map(|i| bf16::from_f32((i as f32 * 0.37).sin())).collect();
    let (codes, scales) = run_rope_queries::<B>(&context, dim, &rows, &frequencies, position_offset, Some(grid));
    for (row, positions) in positions.iter().enumerate() {
        // Plain RoPE at position 1 turns a pair by its frequency, so scale each by the position along its axis
        let scaled: Vec<f32> =
            frequencies.iter().zip(axes).map(|(frequency, &axis)| positions[axis] as f32 * frequency).collect();
        let (expected_codes, expected_scales) =
            run_rope_queries::<B>(&context, dim, &rows[row * dim..][..dim], &scaled, 1, None);
        assert_eq!(
            (&codes[row * dim..][..dim], scales[row]),
            (&expected_codes[..], expected_scales[0]),
            "grid {grid:?} row {row}"
        );
    }
}

/// Kernel kind, class rows and grid the attention block passes to the kernel for `batch`
fn grid_params<B: Backend>(
    context: &B::Context,
    pairs: u32,
    axes: RoPEAxes,
    batch: BatchTopology<B>,
) -> (RoPEKind, u32, RoPEGridParams) {
    let rope = RoPE {
        axes,
        ..RoPE::from_inverse_frequencies(&vec![1.0; pairs as usize], 1.0, 2 * pairs, 1, context).unwrap()
    };
    (rope.kind(), rope.class_rows(), rope.grid_params(batch.kind()).unwrap())
}

#[uzu_test]
fn test_attention_prepare_mrope() {
    for_each_backend!(|B| {
        // Decoder: pairs 1, 4, 7, ... of 11 rotate by the row, pairs 2, 5, 8, ... of 10 by the column
        let mut axes = vec![0; 32];
        (1..3 * 11).step_by(3).for_each(|pair| axes[pair] = 1);
        (2..3 * 10).step_by(3).for_each(|pair| axes[pair] = 2);
        let context = block_on(<B as Backend>::Context::new()).unwrap();
        let decoder_grid = |batch| {
            grid_params::<B>(
                &context,
                32,
                RoPEAxes::InterleavedGrid {
                    height_pairs: 11,
                    width_pairs: 10,
                },
                batch,
            )
        };
        // An image sits at one position, its cells go in raster order
        let image: Vec<[u32; 3]> = (0..15).map(|cell| [7, 7 + cell / 5, 7 + cell % 5]).collect();
        let image_grid = CellGrid::new(5, 3, 1);
        check_mrope::<B>(64, &axes, decoder_grid(BatchTopology::image(image_grid, 0..15)), 7, &image);
        check_mrope::<B>(64, &axes, decoder_grid(BatchTopology::image(image_grid, 6..10)), 7, &image[6..10]);
        // Text tokens follow each other along all the axes
        let text: Vec<[u32; 3]> = (7..10).map(|position| [position; 3]).collect();
        check_mrope::<B>(64, &axes, decoder_grid(BatchTopology::flat(3)), 7, &text);
        // Partial RoPE: 64 of 128 channels rotate, the pair sits in the same lane
        check_mrope::<B>(128, &axes, decoder_grid(BatchTopology::flat(3)), 7, &text);

        // Patches go block by block, each 2x2 block in raster order
        let mut patches = Vec::new();
        for block_row in 0..2 {
            for block_column in 0..3 {
                for in_row in 0..2 {
                    for in_column in 0..2 {
                        patches.push([0, block_row * 2 + in_row, block_column * 2 + in_column]);
                    }
                }
            }
        }
        // Vision encoder: the first half of the pairs rotates by the row, the second by the column
        let vision_grid = grid_params::<B>(
            &context,
            36,
            RoPEAxes::ContiguousGrid {
                height_pairs: 18,
                width_pairs: 18,
                class_rows: 0,
                position_offset: 0,
            },
            BatchTopology::image(CellGrid::new(6, 4, 2), 0..24),
        );
        check_mrope::<B>(128, &[[1; 18], [2; 18]].concat(), vision_grid, 0, &patches);
        // Inkling: a class token that doesn't rotate, patches count from one
        let class_grid = grid_params::<B>(
            &context,
            32,
            RoPEAxes::ContiguousGrid {
                height_pairs: 16,
                width_pairs: 16,
                class_rows: 1,
                position_offset: 1,
            },
            BatchTopology::image(CellGrid::new(6, 4, 2), 0..25),
        );
        let mut rows = vec![[0; 3]];
        rows.extend(patches.iter().map(|[_, row, column]| [1, row + 1, column + 1]));
        check_mrope::<B>(64, &[[1; 16], [2; 16]].concat(), class_grid, 1, &rows);
    });
}

/// Checks YaRN over three axes against the HF code of SenseNova-Loop-9B: 4 text tokens, a 3×2 image, 3 text tokens
#[uzu_test]
fn test_attention_prepare_yarn_mrope() {
    let mut config = json!({
        "type": "YARNRoPEConfig",
        "base": 10000000.0,
        "max_sequence_length": 524288,
        "head_dim": 64,
        "scaling_factor": 2.0,
        "original_context_length": 262144,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": true,
    });
    let text_config: AnyRoPEConfig = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(text_config.frequency_pairs_per_axis(), None);
    config["frequency_pairs_per_axis"] = json!([11, 11, 10]);
    let config: AnyRoPEConfig = serde_json::from_value(config).unwrap();

    let frequencies = [
        1.0,
        0.6042964,
        0.36517414,
        0.2206734,
        0.13335215,
        0.08058421,
        0.048696753,
        0.029427273,
        0.017782794,
        0.010746079,
        0.0064938166,
        0.0039241896,
        0.0023713738,
        0.0014330127,
        0.00086596434,
        0.0004905929,
        0.0002766993,
        0.00015526493,
        8.660865e-5,
        4.7975853e-5,
        2.6356034e-5,
        1.4334169e-5,
        7.699632e-6,
        4.6528603e-6,
        2.8117067e-6,
        1.6991041e-6,
        1.0267624e-6,
        6.204689e-7,
        3.7494712e-7,
        2.2657919e-7,
        1.3692099e-7,
        8.2740854e-8,
    ];
    let axes = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1];
    let positions = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [4, 4, 5],
        [4, 4, 6],
        [4, 5, 4],
        [4, 5, 5],
        [4, 5, 6],
        [7, 7, 7],
        [8, 8, 8],
        [9, 9, 9],
    ];
    for_each_backend!(|B| {
        let context = block_on(<B as Backend>::Context::new()).unwrap();
        let rope = RoPE::<B>::new(&config, &context).unwrap();
        assert!((rope.scale - 1.0693147).abs() < 1e-6);
        for (frequency, expected) in
            buffer_to_vec::<B, f32>(&context, &rope.inverse_frequencies).iter().zip(frequencies)
        {
            assert!((frequency / expected - 1.0).abs() < 1e-5, "frequency {frequency}, expected {expected}");
        }
        let (mut row, mut position) = (0, 0);
        for batch in
            [BatchTopology::flat(4), BatchTopology::image(CellGrid::new(3, 2, 1), 0..6), BatchTopology::flat(3)]
        {
            let arguments = rope.arguments(batch.kind(), KVCacheState::new(position, None));
            let grid = (rope.kind(), rope.class_rows(), arguments.grid.unwrap());
            let size = batch.size() as usize;
            check_mrope::<B>(128, &axes, grid, arguments.position_offset, &positions[row..row + size]);
            row += size;
            position += batch.position_advance(batch.size());
        }
    });
}
