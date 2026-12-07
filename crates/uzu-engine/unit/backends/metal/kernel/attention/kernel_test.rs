use futures::executor::block_on;
use half::{bf16, f16};
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding, Context, Kernels,
            gpu_types::{kv_layout, rope::RoPEKind, trie::TrieNode as GpuTrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                attention::KeyBlocks, indexer::IndexerKernel,
            },
        },
        metal::{
            Metal,
            kernel::{
                AttentionBlockScoreMetalKernel, RadixTopKSmallMetalKernel, attention::AttentionMetalKernel,
                indexer::IndexerMetalKernel,
            },
        },
    },
    data_type::DataType,
    encodable_block::mixer::attention::{KVCache, KVCacheState},
    tests::{
        assert::{assert_eq_float, assert_parity},
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, submit_command_buffer},
    },
};

const COMPRESSION_RATIO: usize = 4;

type AttentionShape = (usize, usize, usize, usize, usize, bool);

pub(super) fn fill_attention(
    count: usize,
    phase: f32,
) -> Vec<bf16> {
    (0..count).map(|i| bf16::from_f32(((i as f32) * 0.017 + phase).sin() * 0.5)).collect()
}

fn path_tokens(
    nodes: &[GpuTrieNode],
    prefix: u32,
    ratio: u32,
) -> Vec<i32> {
    let mut path = Vec::new();
    let mut path_token_indices = Vec::new();
    for (node, trie_node) in nodes.iter().enumerate() {
        path.truncate(trie_node.height as usize);
        path.push(node as u32);
        let length = (prefix + trie_node.height + 1) as i32;
        path_token_indices.extend((length - ratio as i32..length).map(|token| match token {
            token if token < 0 => -1,
            token if token < prefix as i32 => token,
            token => (prefix + path[token as usize - prefix as usize]) as i32,
        }));
    }
    path_token_indices
}

#[uzu_test]
fn attention_matches_cpu() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    type Prepare = <<Metal as Backend>::Kernels as Kernels>::AttentionPrepareKernel;
    const NAN: u16 = bf16::NAN.to_bits();
    const DENORMAL: u16 = 1; // 1 / scale overflows to inf
    for (use_mxu, sparse) in [(false, false), (false, true), (true, false), (true, true)]
        .into_iter()
        .filter(|&(use_mxu, _)| !use_mxu || metal.supports_mxu)
    {
        // (query heads, suffix, prefix, trie, shared KV, unwritten scale bits)
        for (q_heads, suffix, prefix, use_trie, reader, poison) in [
            (8, 80, 16, false, false, NAN),
            (8, 24, 37, false, false, NAN),
            (8, 64, 0, true, false, NAN),
            (64, 80, 16, false, false, NAN),
            (24, 1, 1024, false, false, NAN),
            (16, 16, 1024, false, false, DENORMAL),
            (24, 80, 16, false, false, NAN),
            (24, 3, 16, true, true, NAN),
            (24, 8, 32, false, false, DENORMAL),
            (16, 3, 37, true, false, DENORMAL),
            (16, 513, 37, false, false, NAN),
            (16, 4096, 4780, false, false, NAN),
            (16, 3913, 14751, false, false, NAN),
            (32, 1, 1024, false, false, NAN),
            (32, 1024, 24, false, false, bf16::MAX.to_bits()),
            (32, 3, 1024, true, false, bf16::INFINITY.to_bits()),
            (24, 8, 0, true, false, NAN),
            (24, 8, 4096, true, false, NAN),
            (24, 8, 32768, true, false, DENORMAL),
            (32, 8, 4097, true, false, NAN),
            (24, 63, 29, true, false, NAN),
            (24, 64, 0, true, false, NAN),
            (8, 80, 16384, false, false, NAN),
        ] {
            let check_direct = matches!(suffix, 513 | 3913 | 4096);
            if check_direct && (!use_mxu || !sparse) {
                continue;
            }
            let (head_dim, kv_heads) = match q_heads {
                16 if check_direct => (256, 2),
                24 | 32 if sparse => (256, 2),
                8 => (64, 2),
                32 => (128, 2),
                64 => (512, 4),
                _ => (256, 4),
            };
            if sparse && head_dim != 256 {
                continue;
            }
            let trie: Vec<GpuTrieNode> = if use_trie && suffix == 8 {
                // (start, end, height, parent)
                bytemuck::cast_slice::<[u32; 4], GpuTrieNode>(&[
                    [0, 7, 0, u32::MAX],
                    [1, 3, 1, 0],
                    [2, 2, 2, 1],
                    [3, 3, 2, 1],
                    [4, 7, 1, 0],
                    [5, 6, 2, 4],
                    [6, 6, 3, 5],
                    [7, 7, 2, 4],
                ])
                .to_vec()
            } else {
                (0..suffix as u32)
                    .map(|index| GpuTrieNode {
                        trie_start: index,
                        trie_end: suffix as u32 - 1,
                        height: index,
                        parent: index as i32 - 1,
                    })
                    .collect()
            };
            let (shape, nodes) =
                ((head_dim, q_heads, kv_heads, suffix, prefix, true), use_trie.then_some(trie.as_slice()));
            let gate_stride = q_heads * head_dim + 17;
            let has_gate = if check_direct {
                suffix != 513
            } else {
                matches!(prefix, 37 | 4096)
            };
            let gates = has_gate.then(|| fill_attention(suffix * gate_stride, 3.0));
            let config = AttentionKernelConfig {
                head_dim: head_dim as u32,
                num_groups: kv_heads as u32,
                num_q_heads: q_heads as u32,
                has_sinks: false,
                gate_row_stride: gates.as_ref().map(|_| gate_stride as u32),
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: Some(1.0 / (head_dim as f32).sqrt()),
                data_type: DataType::BF16,
                sparse_compression_ratio: sparse.then_some(COMPRESSION_RATIO as u32),
            };
            let gate = gates.as_ref().map(|data| create_buffer_with_data::<Metal, bf16>(&metal, data));
            let kernel = AttentionMetalKernel::new_with_mxu(&metal, &config, use_mxu).unwrap();
            let ordinary = check_direct.then(|| {
                assert!(kernel.sparse.as_ref().unwrap().output.is_some());
                let mut kernel = AttentionMetalKernel::new_with_mxu(&metal, &config, use_mxu).unwrap();
                kernel.sparse.as_mut().unwrap().output = None;
                kernel
            });
            let indexer =
                sparse.then(|| IndexerMetalKernel::new(&metal, 4, 128, COMPRESSION_RATIO as u32, use_mxu).unwrap());
            if sparse && !use_mxu && q_heads == 24 && suffix == 1 && prefix == 1024 {
                let codes =
                    create_buffer_with_data::<Metal, i8>(&metal, &[vec![1; 128], vec![-1; 128]].concat().repeat(6));
                let scales = create_buffer_with_data::<Metal, bf16>(&metal, &[bf16::ONE; 12]);
                let mut selected = create_buffer_with_data::<Metal, i32>(&metal, &[-123; 12]);
                let mut command = metal.create_command_buffer(None, None).unwrap();
                indexer
                    .as_ref()
                    .unwrap()
                    .select_blocks(
                        &codes,
                        &scales,
                        &codes,
                        &scales,
                        2,
                        16,
                        8,
                        4,
                        KeyBlocks {
                            query_blocks: &mut selected,
                            blocks_per_query: 2,
                        },
                        None::<&<Metal as Backend>::ConstantBuffer>,
                        &mut command,
                    )
                    .unwrap();
                submit_command_buffer(command);
                let mut selected = buffer_to_vec::<Metal, i32>(&metal, &selected);
                selected[..4].as_chunks_mut::<2>().0.iter_mut().for_each(|ids| ids.sort_unstable());
                assert_eq!(&selected[..4], &[0, 2, 1, 3]);
                assert_eq!(&selected[4..], &[-123; 8]);
            }
            let (queries, keys, values) = attention_inputs(shape);
            let stride = (q_heads + 2 * kv_heads) * head_dim;
            let mut rows = vec![bf16::ZERO; (prefix + suffix) * stride];
            for (row, (k, v)) in
                rows.chunks_mut(stride).zip(keys.chunks(kv_heads * head_dim).zip(values.chunks(kv_heads * head_dim)))
            {
                let (key_row, value_row) = row[q_heads * head_dim..].split_at_mut(kv_heads * head_dim);
                key_row.copy_from_slice(k);
                value_row.copy_from_slice(v);
            }
            for (index, query) in queries.chunks(head_dim).enumerate() {
                rows[(prefix + index % suffix) * stride + index / suffix * head_dim..][..head_dim]
                    .copy_from_slice(query);
            }
            let mut rng = SmallRng::seed_from_u64(7);
            let tail_start =
                |node: usize| (prefix + usize::from(!use_trie) * (node + 1)) / COMPRESSION_RATIO * COMPRESSION_RATIO;
            // q16 exercises dense parity with every block selected.
            let dropped = |node: usize, block: usize| q_heads != 16 && (block * 7 + node).is_multiple_of(5);
            let completes = |node: usize, a: usize| {
                (prefix + trie[a].height as usize + 1).is_multiple_of(COMPRESSION_RATIO)
                    && (trie[a].trie_start as usize..=trie[a].trie_end as usize).contains(&node)
            };
            let blocks_per_query = (prefix + suffix).div_ceil(COMPRESSION_RATIO).min(if check_direct {
                512
            } else {
                usize::MAX
            });
            if check_direct {
                assert_eq!(
                    super::super::policy::sparse_splits(
                        metal.gpu_core_count.max(1),
                        (suffix * kv_heads) as u32,
                        blocks_per_query as u32,
                        COMPRESSION_RATIO as u32,
                    ),
                    1
                );
            }
            let block_list: Vec<i32> = (0..suffix * usize::from(sparse))
                .flat_map(|node| {
                    let complete = tail_start(node) / COMPRESSION_RATIO;
                    // With no partial tail, invalid selections leave the entire row masked.
                    if check_direct && suffix == 513 && node == 2 {
                        assert!((prefix + node + 1).is_multiple_of(COMPRESSION_RATIO));
                        return vec![kv_layout::NO_KEY_SLOT; blocks_per_query];
                    }
                    let first = if check_direct {
                        complete.saturating_sub(blocks_per_query)
                    } else {
                        0
                    };
                    let mut row: Vec<i32> =
                        (first..complete).filter(|&block| !dropped(node, block)).map(|block| block as i32).collect();
                    row.extend((0..suffix).filter(|&a| use_trie && completes(node, a)).map(|a| (complete + a) as i32));
                    let invalid_block = complete + (0..suffix).find(|&a| use_trie && !completes(node, a)).unwrap_or(0);
                    row.extend(
                        (row.len()..blocks_per_query).map(|i| [kv_layout::NO_KEY_SLOT, invalid_block as i32][i % 2]),
                    );
                    row.shuffle(&mut rng);
                    row
                })
                .collect();
            let expected_token_indices = path_tokens(&trie, prefix as u32, COMPRESSION_RATIO as u32);
            let mut fill = metal.create_command_buffer(None, None).unwrap();
            let mut kv =
                KVCache::<Metal>::allocate_scratch(kernel.kv_layout(), (prefix + suffix).max(2048) as u32, &mut fill)
                    .unwrap();
            let pattern =
                create_buffer_with_data::<Metal, u16>(&metal, &vec![poison; kv.k_scales.size() / size_of::<bf16>()]);
            for buffer in [&mut kv.k_codes, &mut kv.v_codes] {
                fill.encode_fill(buffer.as_mut(), poison as u8);
            }
            for buffer in [&mut kv.k_scales, &mut kv.v_scales] {
                fill.encode_copy(&pattern, buffer.as_mut());
            }
            submit_command_buffer(fill);
            let mut step =
                |rows: &[bf16], prefix: usize, trie: Option<&[GpuTrieNode]>, append_kv: bool, attend: bool| {
                    let suffix = rows.len() / stride;
                    let query_rows = q_heads / kv_heads * suffix;
                    let prepare = Prepare::new(
                        &metal,
                        DataType::BF16,
                        head_dim as u32,
                        RoPEKind::None,
                        kv_heads as u32,
                        kernel.kv_layout().backend_opaque_layout,
                        append_kv,
                        true,
                        false,
                        false,
                        false,
                        false,
                        0,
                        trie.is_some(),
                    )
                    .unwrap();
                    let mut query_codes = create_buffer::<Metal, i8>(&metal, kv_heads * query_rows * head_dim);
                    let mut query_scales = create_buffer::<Metal, bf16>(&metal, kv_heads * query_rows);
                    let mut command_buffer = metal.create_command_buffer(None, None).unwrap();
                    let trie = trie.map(|nodes| command_buffer.allocate_constant_from_slice(nodes).unwrap());
                    let key_blocks = (sparse && attend).then(|| {
                        let mut packed = block_list.clone();
                        packed.resize(suffix * (blocks_per_query + COMPRESSION_RATIO), i32::MIN);
                        let mut query_blocks = create_buffer_with_data::<Metal, i32>(&metal, &packed);
                        indexer.as_ref().unwrap().prepare_draft_blocks(
                            trie.as_ref(),
                            suffix as u32,
                            prefix as u32,
                            (&mut query_blocks).subrange_mut(suffix * blocks_per_query * size_of::<i32>()..),
                            &mut command_buffer,
                        );
                        query_blocks
                    });
                    let projected = create_buffer_with_data::<Metal, bf16>(&metal, rows);
                    prepare.encode(
                        &projected,
                        Some(&mut query_codes),
                        Some(&mut query_scales),
                        append_kv.then_some(kv.k_codes.as_mut()),
                        append_kv.then_some(kv.k_scales.as_mut()),
                        append_kv.then_some(kv.v_codes.as_mut()),
                        append_kv.then_some(kv.v_scales.as_mut()),
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&<Metal as Backend>::GlobalGpuBuffer>,
                        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                        Default::default(),
                        q_heads as u32,
                        None,
                        None,
                        None,
                        None,
                        prefix as u32,
                        stride as u32,
                        suffix as u32,
                        query_rows as u32,
                        None,
                        trie.as_ref(),
                        None::<&mut <Metal as Backend>::GlobalGpuBuffer>,
                        &mut command_buffer,
                    );
                    if !attend {
                        submit_command_buffer(command_buffer);
                        return Vec::new();
                    }
                    let input = || AttentionInput {
                        query_codes: &query_codes,
                        query_scales: &query_scales,
                        k_codes: kv.k_codes.as_ref(),
                        k_scales: kv.k_scales.as_ref(),
                        v_codes: kv.v_codes.as_ref(),
                        v_scales: kv.v_scales.as_ref(),
                    };
                    let arguments = || AttentionArguments {
                        sinks: None,
                        suffix_length: suffix as u32,
                        trie: trie.as_ref(),
                        cache: KVCacheState::new(prefix as u32, None),
                        gate: gate.as_ref(),
                        key_blocks: key_blocks.as_ref().map(|query_blocks| KeyBlocks {
                            query_blocks,
                            blocks_per_query: blocks_per_query as u32,
                        }),
                    };
                    let pooled = kernel.encode(input(), arguments(), &mut command_buffer).unwrap();
                    let mut output = create_buffer::<Metal, bf16>(&metal, suffix * q_heads * head_dim);
                    command_buffer.encode_copy(&pooled, &mut output);
                    let ordinary = ordinary.as_ref().map(|ordinary| {
                        let pooled = ordinary.encode(input(), arguments(), &mut command_buffer).unwrap();
                        let mut output = create_buffer::<Metal, bf16>(&metal, suffix * q_heads * head_dim);
                        command_buffer.encode_copy(&pooled, &mut output);
                        output
                    });
                    drop((pooled, trie));
                    submit_command_buffer(command_buffer);
                    if let Some(selected) = key_blocks {
                        let packed = buffer_to_vec::<Metal, i32>(&metal, &selected);
                        let members_start = suffix * blocks_per_query;
                        assert_eq!(&packed[..members_start], &block_list);
                        assert_eq!(&packed[members_start..], &expected_token_indices);
                    }
                    let output = buffer_to_vec::<Metal, bf16>(&metal, &output);
                    if let Some(reference) = ordinary {
                        let reference = buffer_to_vec::<Metal, bf16>(&metal, &reference);
                        for (index, (actual, expected)) in output.iter().zip(&reference).enumerate() {
                            assert_eq!(actual.to_bits(), expected.to_bits(), "S{suffix} L{prefix} at {index}");
                        }
                    }
                    output
                };
            if prefix > 0 {
                step(&rows[..prefix * stride], 0, None, true, false);
            }
            let mut actual = step(&rows[prefix * stride..], prefix, nodes, true, true);
            if check_direct {
                continue;
            }
            if reader {
                // The reader's own K/V rows are junk: appending them would change the output.
                rows[prefix * stride..].chunks_mut(stride).for_each(|row| row[q_heads * head_dim..].fill(bf16::ONE));
                actual = step(&rows[prefix * stride..], prefix, nodes, false, true);
            }
            let label = format!(
                "int8 attention mxu={use_mxu} sparse={sparse} q{q_heads} S{suffix} L{prefix} trie={use_trie} reader={reader}"
            );
            let mut expected = quantized_attention_reference(shape, nodes, &|node, key| {
                !sparse || key >= tail_start(node) || !dropped(node, key / COMPRESSION_RATIO)
            });
            if let Some(gates) = &gates {
                for (token, row) in expected.chunks_exact_mut(q_heads * head_dim).enumerate() {
                    for (channel, value) in row.iter_mut().enumerate() {
                        *value = bf16::from_f32(
                            value.to_f32() / (1.0 + (-gates[token * gate_stride + channel].to_f32()).exp()),
                        );
                    }
                }
            }
            assert_eq_float::<bf16>(
                &expected,
                &actual,
                if use_mxu {
                    1e-2
                } else {
                    5e-3
                },
                &label,
            );
        }
    }
}

fn attention_inputs(shape: AttentionShape) -> (Vec<bf16>, Vec<bf16>, Vec<bf16>) {
    let (dim, q_heads, kv_heads, suffix, prefix, _) = shape;
    let mut rng = SmallRng::seed_from_u64(42);
    let queries = (0..q_heads * suffix * dim).map(|_| bf16::from_f32(rng.random_range(-2.0..2.0))).collect();
    let keys = (0..(prefix + suffix) * kv_heads * dim).map(|_| bf16::from_f32(rng.random_range(-1.0..1.0))).collect();
    let values = (0..(prefix + suffix) * kv_heads * dim)
        .map(|i| bf16::from_f32(rng.random_range(-0.5..0.5) + 0.25 * (i % dim) as f32 / dim as f32))
        .collect();
    (queries, keys, values)
}

fn quantized_attention_reference(
    shape: AttentionShape,
    nodes: Option<&[GpuTrieNode]>,
    attended: &dyn Fn(usize, usize) -> bool,
) -> Vec<bf16> {
    fn hadamard_transform(row: &mut [f32]) {
        for width in (0..row.len().ilog2()).map(|level| 1 << level) {
            for block in row.chunks_exact_mut(2 * width) {
                let (left, right) = block.split_at_mut(width);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        let scale = (row.len() as f32).sqrt().recip();
        row.iter_mut().for_each(|value| *value *= scale);
    }
    let (head_dim, q_heads, kv_heads, suffix, prefix, causal) = shape;
    let signs: Vec<f32> = (0..head_dim)
        .map(|channel| match kv_layout::ROTATION_SIGN_BITS[channel / 32 % 8] >> (channel % 32) & 1 {
            0 => 1.0,
            _ => -1.0,
        })
        .collect();
    let quantize = |input: &[bf16]| {
        let mut result = Vec::with_capacity(input.len());
        for row in input.chunks_exact(head_dim) {
            let mut rotated: Vec<f32> = row.iter().zip(&signs).map(|(value, sign)| value.to_f32() * sign).collect();
            hadamard_transform(&mut rotated);
            let maximum = rotated.iter().fold(0.0f32, |maximum, value| maximum.max(value.abs()));
            let scale = bf16::from_f32(match maximum {
                0.0 => 1.0,
                _ => maximum / 127.0,
            })
            .to_f32();
            result.extend(rotated.iter().map(|value| (value / scale).round_ties_even().clamp(-127.0, 127.0) * scale));
        }
        result
    };
    let (queries, keys, values) = attention_inputs(shape);
    let queries = quantize(&queries);
    let keys = quantize(&keys);
    let values = quantize(&values);
    let length = prefix + suffix;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut result = vec![0.0f32; suffix * q_heads * head_dim];
    for head in 0..q_heads {
        let kv_head = head / (q_heads / kv_heads);
        for token in 0..suffix {
            let query = &queries[(head * suffix + token) * head_dim..][..head_dim];
            let mut scores = vec![f32::NEG_INFINITY; length];
            for (key, score) in scores.iter_mut().enumerate() {
                if !attended(token, key) {
                    continue;
                }
                if causal && key >= prefix {
                    let visible = nodes.map_or(key - prefix <= token, |nodes| {
                        let ancestor = &nodes[key - prefix];
                        (ancestor.trie_start..=ancestor.trie_end).contains(&(token as u32))
                    });
                    if !visible {
                        continue;
                    }
                }
                let k = &keys[(key * kv_heads + kv_head) * head_dim..][..head_dim];
                *score = query.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale;
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|score| (score - maximum).exp()).collect();
            let denominator: f32 = weights.iter().sum();
            let output = &mut result[(token * q_heads + head) * head_dim..][..head_dim];
            for (key, weight) in weights.iter().enumerate() {
                let v = &values[(key * kv_heads + kv_head) * head_dim..][..head_dim];
                for (sum, value) in output.iter_mut().zip(v) {
                    *sum += weight * value / denominator;
                }
            }
        }
    }
    for row in result.chunks_exact_mut(head_dim) {
        hadamard_transform(row);
        row.iter_mut().zip(&signs).for_each(|(value, sign)| *value *= sign);
    }
    result.into_iter().map(bf16::from_f32).collect()
}

#[uzu_test]
fn block_score_matches_cpu() {
    let (metal, mut rng) = (block_on(<Metal as Backend>::Context::new()).unwrap(), SmallRng::seed_from_u64(11));
    let ratio = COMPRESSION_RATIO as u32;
    for (suffix, chain, cached, open, first_row, row_count) in
        [(4u32, 1, 3u32, 3, 0, 4), (8, 0, 5, 1, 0, 8), (21, 1, 40, 3, 0, 21), (33, 1, 70, 2, 8, 17)]
    {
        let prefix = cached * ratio + open;
        let candidate_blocks =
            cached + chain * (0..suffix).filter(|n| (prefix + n + 1).is_multiple_of(ratio)).count() as u32;
        let (q, k) = ((0..4 * suffix * 128).map(|_| rng.random_range(-127..=127i8)), 64 + cached);
        let (q, k) = (q.collect::<Vec<_>>(), (0..k * 128).map(|_| rng.random_range(-127..=127i8)).collect::<Vec<_>>());
        let mut scales = |n: usize| (0..n).map(|_| bf16::from_f32(rng.random_range(0.001..0.02))).collect::<Vec<_>>();
        let (qs, ks) = (scales(4 * suffix as usize), scales(k.len() / 128));
        let mut expected = vec![f16::NEG_INFINITY; (row_count * candidate_blocks) as usize];
        for (row, candidate) in (0..row_count).flat_map(|row| (0..candidate_blocks).map(move |c| (row, c))) {
            if candidate < (prefix + first_row + row + 1) / ratio {
                let key = if candidate < cached {
                    64 + candidate
                } else {
                    (candidate + 1) * ratio - 1 - prefix
                } as usize;
                let relu_sum: f32 = (0..4)
                    .map(|head| {
                        let query = head * suffix as usize + (first_row + row) as usize;
                        let dot: i32 =
                            (0..128).map(|c| i32::from(q[query * 128 + c]) * i32::from(k[key * 128 + c])).sum();
                        (qs[query].to_f32() * dot as f32).max(0.0)
                    })
                    .sum();
                expected[(row * candidate_blocks + candidate) as usize] = f16::from_f32(relu_sum * ks[key].to_f32());
            }
        }
        for (mxu, group_rows, blocks_per_group) in [(false, 16, 32), (false, 32, 256), (true, 64, 32)] {
            if mxu && !metal.supports_mxu {
                continue;
            }
            let kernel = AttentionBlockScoreMetalKernel::new(&metal, 4, 128, mxu, ratio, false).unwrap();
            let buffer = |data: &[bf16]| create_buffer_with_data::<Metal, bf16>(&metal, data);
            let mut scores = create_buffer::<Metal, f16>(&metal, expected.len());
            let mut command = metal.create_command_buffer(None, None).unwrap();
            kernel.encode(
                &create_buffer_with_data::<Metal, i8>(&metal, &q),
                &buffer(&qs),
                &create_buffer_with_data::<Metal, i8>(&metal, &k),
                &buffer(&ks),
                &mut scores,
                first_row,
                row_count,
                suffix,
                prefix,
                64,
                group_rows,
                blocks_per_group,
                candidate_blocks,
                None::<&<Metal as Backend>::ConstantBuffer>,
                &mut command,
            );
            submit_command_buffer(command);
            let clamp = |x: &f16| x.max(f16::from_f32(-6e4)); // assert_parity cannot compare inf, so -inf must match exactly
            let actual = buffer_to_vec::<Metal, f16>(&metal, &scores);
            assert_parity(
                "AttentionBlockScore",
                &expected.iter().map(clamp).collect::<Vec<_>>(),
                &actual.iter().map(clamp).collect::<Vec<_>>(),
                6e-4,
                0.0,
            );
        }
    }
}

#[uzu_test]
fn radix_top_k_small_half() {
    let metal = block_on(<Metal as Backend>::Context::new()).unwrap();
    let input = create_buffer_with_data::<Metal, f16>(
        &metal,
        &[f16::NEG_INFINITY, f16::MAX, f16::ONE, f16::NEG_ONE, f16::INFINITY, f16::from_f32(2.0)],
    );
    for (sorted, write_scores) in [(false, false), (false, true), (true, false), (true, true)] {
        let kernel = RadixTopKSmallMetalKernel::new(&metal, DataType::F16, sorted, write_scores, false, false).unwrap();
        let mut packed = create_buffer_with_data::<Metal, i32>(&metal, &[-123; 7]);
        let mut scores = create_buffer::<Metal, f32>(&metal, 3);
        let mut command_buffer = metal.create_command_buffer(None, None).unwrap();
        kernel.encode(
            &input,
            (&mut packed).subrange_mut(..3 * size_of::<i32>()),
            write_scores.then_some(&mut scores),
            1,
            6,
            3,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            None::<&<Metal as Backend>::ScratchBuffer>,
            1,
            &mut command_buffer,
        );
        submit_command_buffer(command_buffer);
        let packed = buffer_to_vec::<Metal, i32>(&metal, &packed);
        assert_eq!(&packed[3..], &[-123; 4]);
        let mut ids = packed[..3].to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [1, 4, 5]);
        if write_scores {
            let mut pairs: Vec<_> =
                packed[..3].iter().copied().zip(buffer_to_vec::<Metal, f32>(&metal, &scores)).collect();
            pairs.sort_by_key(|&(id, _)| id);
            assert_eq!(pairs, vec![(1, f16::MAX.to_f32()), (4, f32::INFINITY), (5, 2.0)]);
        }
    }
}
