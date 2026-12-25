use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::KVLayout;
use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, Kernels,
            gpu_types::{kv_layout, rope::RoPEKind, trie::TrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                attention::{KeyBlocks, TokenLogitBiasConfig},
                indexer::IndexerKernel,
            },
        },
        cpu::Cpu,
    },
    data_type::{DataType, DataTypeRepr},
    encodable_block::mixer::attention::{KVCache, KVCacheState},
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_non_cpu_backend,
            submit_command_buffer,
        },
    },
};

/// A ring cache holding `prefix` rows, wrapped far enough that its oldest row is `offset`.
fn ring_cache(
    prefix: u32,
    offset: u32,
) -> KVCacheState {
    KVCacheState::new(prefix + offset, Some(prefix.max(1)))
}

struct TokenBias {
    sinks: Vec<f32>,
    relative_logits: Vec<f32>,
}

impl TokenBias {
    fn varied(
        config: &AttentionKernelConfig,
        suffix: u32,
    ) -> Option<Self> {
        let bias = config.token_logit_bias?;
        Some(Self {
            sinks: (0..suffix * bias.sink_row_stride).map(|i| (i * 7 % 11) as f32 - 3.0).collect(),
            relative_logits: (0..suffix * config.num_q_heads * bias.relative_extent)
                .map(|i| (i * 13 % 23) as f32 / 2.0 - 5.5)
                .collect(),
        })
    }
}

fn run<B: Backend, T: DataTypeRepr>(
    config: AttentionKernelConfig,
    cache: KVCacheState,
    nodes: &[TrieNode],
    is_trie: bool,
    token_bias: Option<&TokenBias>,
) -> (Vec<T>, f32) {
    run_with_inputs::<B, T>(config, cache, nodes, is_trie, None, None, None, token_bias)
}

fn run_with_inputs<B: Backend, T: DataTypeRepr>(
    config: AttentionKernelConfig,
    cache: KVCacheState,
    nodes: &[TrieNode],
    is_trie: bool,
    values_override: Option<&[T]>,
    gate_override: Option<&[T]>,
    selected_ids: Option<(&[i32], u32)>,
    token_bias: Option<&TokenBias>,
) -> (Vec<T>, f32) {
    let context = create_context::<B>();
    let suffix = nodes.len() as u32;
    let prefix = cache.prefix_len();
    let dim = config.head_dim;
    let stride = (config.num_q_heads + 2 * config.num_groups) * dim;
    let generated: Vec<T> = if values_override.is_none() {
        (0..(prefix + suffix) * stride).map(|i| T::from(((i * 17 % 251) as f32 - 125.0) / 128.0).unwrap()).collect()
    } else {
        Vec::new()
    };
    let data = create_buffer_with_data::<B, T>(&context, values_override.unwrap_or(&generated));
    let kernel = <B::Kernels as Kernels<B>>::AttentionKernel::new(&context, config).unwrap();
    let mut command = context.create_command_buffer(None, None).unwrap();
    let mut kv = KVCache::<B>::allocate_scratch(kernel.kv_layout(), prefix + suffix, &mut command).unwrap();
    let mut q = create_buffer::<B, i8>(&context, (config.num_q_heads * suffix * dim) as usize);
    let mut qs = create_buffer::<B, bf16>(&context, (config.num_q_heads * suffix) as usize);
    let trie = create_buffer_with_data::<B, u32>(&context, bytemuck::cast_slice(nodes));
    command.encode_fill(kv.k_codes.as_mut(), 0x7f);
    command.encode_fill(kv.v_codes.as_mut(), 0xff);
    command.encode_fill(kv.k_scales.as_mut(), 0xff);
    command.encode_fill(kv.v_scales.as_mut(), 0xff);
    for (start, length, heads) in [(0, prefix, 0), (prefix, suffix, config.num_q_heads)] {
        if length == 0 {
            continue;
        }
        let offset = (start * stride
            + if heads == 0 {
                config.num_q_heads * dim
            } else {
                0
            }) as usize
            * config.data_type.size_in_bytes();
        let trie = (heads != 0 && is_trie).then_some(&trie);
        let prepare = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
            &context,
            config.data_type,
            dim,
            RoPEKind::None,
            0,
            None,
            config.num_groups,
            kernel.kv_layout().backend_opaque_layout,
            true,
            true,
            false,
            false,
            false,
            false,
            0,
            trie.is_some(),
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
        prepare.encode(
            data.subrange(offset..),
            Some(&mut q),
            Some(&mut qs),
            Some(kv.k_codes.as_mut()),
            Some(kv.k_scales.as_mut()),
            Some(kv.v_codes.as_mut()),
            Some(kv.v_scales.as_mut()),
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            Default::default(),
            heads,
            None,
            None,
            None,
            start,
            stride,
            length,
            None,
            None,
            trie,
            None::<&mut B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            &mut command,
        );
    }
    let key_blocks_buf = selected_ids.map(|(ids, blocks_per_query)| {
        let ratio = config.sparse_compression_ratio.unwrap();
        let indexer = <B::Kernels as Kernels<B>>::IndexerKernel::new(&context, 4, 128, ratio).unwrap();
        let mut packed = ids.to_vec();
        let draft_offset = packed.len() * size_of::<i32>();
        packed.resize(packed.len() + (suffix * ratio) as usize, i32::MIN);
        let mut buf = create_buffer_with_data::<B, i32>(&context, &packed);
        indexer.prepare_draft_blocks(
            is_trie.then_some(&trie),
            suffix,
            prefix,
            (&mut buf).subrange_mut(draft_offset..),
            &mut command,
        );
        (buf, blocks_per_query)
    });
    let sinks = config.has_sinks.then(|| {
        let sinks: Vec<T> = match token_bias {
            Some(bias) => bias.sinks.iter().map(|&sink| T::from(sink).unwrap()).collect(),
            None => vec![T::from(1.5).unwrap(); config.num_q_heads as usize],
        };
        create_buffer_with_data::<B, T>(&context, &sinks)
    });
    let gate = config.gate_row_stride.map(|stride| {
        if let Some(custom) = gate_override {
            create_buffer_with_data::<B, T>(&context, custom)
        } else {
            create_buffer_with_data::<B, T>(
                &context,
                &(0..suffix * stride).map(|i| T::from((i * 7 % 37) as f32 / 17.0 - 1.0).unwrap()).collect::<Vec<_>>(),
            )
        }
    });
    let relative_logits = token_bias.map(|bias| {
        let relative_logits: Vec<bf16> = bias.relative_logits.iter().map(|&logit| bf16::from_f32(logit)).collect();
        create_buffer_with_data::<B, bf16>(&context, &relative_logits)
    });
    let result = kernel
        .encode(
            AttentionInput {
                query_codes: &q,
                query_scales: &qs,
                k_codes: kv.k_codes.as_ref(),
                k_scales: kv.k_scales.as_ref(),
                v_codes: kv.v_codes.as_ref(),
                v_scales: kv.v_scales.as_ref(),
            },
            AttentionArguments {
                suffix_length: suffix,
                trie: is_trie.then_some(&trie),
                key_blocks: key_blocks_buf.as_ref().map(|(buf, blocks_per_query)| KeyBlocks {
                    query_blocks: buf,
                    blocks_per_query: *blocks_per_query,
                }),
                sinks: sinks.as_ref(),
                cache,
                gate: gate.as_ref(),
                relative_logits: relative_logits.as_ref(),
            },
            &mut command,
        )
        .unwrap();
    let mut output = create_buffer::<B, T>(&context, (suffix * config.num_q_heads * dim) as usize);
    command.encode_copy(&result, &mut output);
    submit_command_buffer(command);
    // Just over two bf16 steps in [0.5, 1).
    let tolerance = 8e-3;
    // MXU also quantizes attention probabilities to u8.
    #[cfg(backend = "metal")]
    let tolerance = if kernel.kv_layout().backend_opaque_layout == KVLayout::MxuTiled as u32 {
        if config.token_logit_bias.is_some() {
            2.4e-2
        } else {
            1.5e-2
        }
    } else {
        tolerance
    };
    (buffer_to_vec::<B, T>(&context, &output), tolerance)
}

fn compare<T: DataTypeRepr + num_traits::Float + std::fmt::Display>(
    config: AttentionKernelConfig,
    cache: KVCacheState,
    nodes: &[TrieNode],
    is_trie: bool,
    label: &str,
) {
    let token_bias = TokenBias::varied(&config, nodes.len() as u32);
    for_each_non_cpu_backend!(|B| {
        let (expected, _) = run::<Cpu, T>(config, cache, nodes, is_trie, token_bias.as_ref());
        let (actual, tolerance) = run::<B, T>(config, cache, nodes, is_trie, token_bias.as_ref());
        assert_eq_float(&expected, &actual, tolerance, label);
    });
}

fn trie_node(
    trie_start: u32,
    trie_end: u32,
    height: u32,
    parent: i32,
) -> TrieNode {
    TrieNode {
        trie_start,
        trie_end,
        height,
        parent,
        acceptance_probability: 1.0,
    }
}

fn branching_nodes() -> Vec<TrieNode> {
    vec![
        trie_node(0, 7, 0, -1),
        trie_node(1, 3, 1, 0),
        trie_node(2, 2, 2, 1),
        trie_node(3, 3, 2, 1),
        trie_node(4, 7, 1, 0),
        trie_node(5, 6, 2, 4),
        trie_node(6, 6, 3, 5),
        trie_node(7, 7, 2, 4),
    ]
}

#[uzu_test]
fn attention_windows_sinks_and_head_dims() {
    let nodes = &branching_nodes();
    for dim in [64, 128, 256, 512] {
        for (causal, ring, window, prefix, scale) in [
            (true, false, None, 37, None),
            (true, true, None, 37, None),
            (false, true, None, 37, None),
            (false, false, None, 37, None),
            (false, false, Some(1), 37, None),
            (false, false, Some(7), 37, None),
            (false, true, Some(129), 37, None),
            (true, true, Some(0), 37, None),
            (true, false, Some(0), 37, None),
            (true, false, None, 37, Some(0.0)),
            (true, false, None, 37, Some(-0.125)),
            (true, false, Some(1), 17, None),
            (false, true, Some(17), 17, None),
            (true, true, Some(7), 17, None),
            (false, false, None, 0, None),
            (true, false, Some(1), 37, None),
            (false, true, Some(17), 37, None),
            (true, true, Some(7), 37, None),
        ] {
            let config = AttentionKernelConfig {
                head_dim: dim,
                num_groups: 2,
                num_q_heads: 8,
                has_sinks: window != Some(0),
                gate_row_stride: Some(8 * dim + 7),
                is_kv_cache_ring: ring,
                is_causal: causal,
                sliding_window_size: window,
                scale,
                data_type: DataType::BF16,
                sparse_compression_ratio: None,
                token_logit_bias: None,
            };
            let cache = if ring {
                ring_cache(prefix, 11)
            } else {
                KVCacheState::new(prefix, None)
            };
            for is_trie in [false, true] {
                let label =
                    format!("INT8 D{dim} causal={causal} ring={ring} window={window:?} scale={scale:?} trie={is_trie}");
                compare::<bf16>(config, cache, nodes, is_trie, &label);
            }
        }
    }
}

#[uzu_test]
fn attention_large_tree_and_f32() {
    let nodes: Vec<TrieNode> = (0..80u32)
        .map(|i| {
            if i == 0 {
                trie_node(0, 79, 0, -1)
            } else {
                trie_node(i, i, 1, 0)
            }
        })
        .collect();
    let nodes: &[TrieNode] = &nodes;
    let config = AttentionKernelConfig {
        head_dim: 128,
        num_groups: 2,
        num_q_heads: 8,
        has_sinks: false,
        gate_row_stride: None,
        is_kv_cache_ring: false,
        is_causal: true,
        sliding_window_size: None,
        scale: Some(1.0 / 128.0_f32.sqrt()),
        data_type: DataType::F32,
        sparse_compression_ratio: None,
        token_logit_bias: None,
    };
    compare::<f32>(config, KVCacheState::new(37, None), nodes, true, "INT8 f32 branching tree with 80 nodes");
    for (causal, ring, window, prefix) in [
        (true, false, None, 37),
        (false, false, None, 37),
        (true, true, Some(17), 37),
        (false, true, Some(17), 37),
        (true, true, Some(9), 128),
        (true, true, Some(1024), 1031),
    ] {
        let config = AttentionKernelConfig {
            head_dim: 256,
            num_groups: 4,
            num_q_heads: 24,
            has_sinks: true,
            gate_row_stride: None,
            is_kv_cache_ring: ring,
            is_causal: causal,
            sliding_window_size: window,
            scale: Some(1.0 / 256.0_f32.sqrt()),
            data_type: DataType::BF16,
            sparse_compression_ratio: None,
            token_logit_bias: None,
        };
        let cache = if ring {
            ring_cache(prefix, 11)
        } else {
            KVCacheState::new(prefix, None)
        };
        for is_trie in [false, true] {
            let label =
                format!("INT8 BF16 80 nodes L{prefix} causal={causal} ring={ring} window={window:?} trie={is_trie}");
            compare::<bf16>(config, cache, nodes, is_trie, &label);
        }
    }
}

#[uzu_test]
fn attention_single_query() {
    let nodes = [trie_node(0, 0, 0, -1)];
    let nodes: &[TrieNode] = &nodes;
    for dim in [64, 128, 256, 512] {
        for q_heads in [6, 8] {
            for prefix in [0, 31, 32, 37, 1025] {
                for ring in [false, true] {
                    let config = AttentionKernelConfig {
                        head_dim: dim,
                        num_groups: 2,
                        num_q_heads: q_heads,
                        has_sinks: true,
                        gate_row_stride: Some(q_heads * dim + 7),
                        is_kv_cache_ring: ring,
                        is_causal: true,
                        sliding_window_size: ring.then_some(17),
                        scale: Some(1.0 / (dim as f32).sqrt()),
                        data_type: DataType::BF16,
                        sparse_compression_ratio: None,
                        token_logit_bias: None,
                    };
                    let cache = if ring {
                        ring_cache(
                            prefix,
                            if prefix > 0 {
                                11
                            } else {
                                0
                            },
                        )
                    } else {
                        KVCacheState::new(prefix, None)
                    };
                    let label = format!("single-query INT8 D{dim} Q{q_heads} prefix={prefix} ring={ring}");
                    compare::<bf16>(config, cache, nodes, false, &label);
                }
            }
        }
    }
}

#[uzu_test]
fn attention_vector_partial_rows() {
    let nodes = [trie_node(0, 1, 0, -1), trie_node(1, 1, 1, 0)];
    let nodes: &[TrieNode] = &nodes;
    for prefix in [17, 1031] {
        for ring in [false, true] {
            let config = AttentionKernelConfig {
                head_dim: 128,
                num_groups: 3,
                num_q_heads: 6,
                has_sinks: true,
                gate_row_stride: Some(6 * 128 + 3),
                is_kv_cache_ring: ring,
                is_causal: true,
                sliding_window_size: ring.then_some(19),
                scale: Some(1.0 / 128.0_f32.sqrt()),
                data_type: DataType::F32,
                sparse_compression_ratio: None,
                token_logit_bias: None,
            };
            let cache = if ring {
                ring_cache(prefix, 7)
            } else {
                KVCacheState::new(prefix, None)
            };
            compare::<f32>(config, cache, nodes, true, "INT8 vector partial rows, tree, F32, sinks and gate");
        }
    }
}

fn flat_nodes(suffix: u32) -> Vec<TrieNode> {
    (0..suffix).map(|i| trie_node(i, i, i, -1)).collect()
}

fn token_bias_config(
    head_dim: u32,
    num_groups: u32,
    num_q_heads: u32,
    ring: bool,
    window: Option<u32>,
    relative_extent: u32,
) -> AttentionKernelConfig {
    AttentionKernelConfig {
        head_dim,
        num_groups,
        num_q_heads,
        has_sinks: true,
        gate_row_stride: Some(3 * num_q_heads * head_dim + 5),
        is_kv_cache_ring: ring,
        is_causal: true,
        sliding_window_size: window,
        scale: Some(1.0 / (head_dim as f32).sqrt()),
        data_type: DataType::BF16,
        sparse_compression_ratio: None,
        token_logit_bias: Some(TokenLogitBiasConfig {
            sink_row_stride: 3 * num_q_heads * head_dim + 5,
            relative_extent,
        }),
    }
}

#[uzu_test]
fn attention_token_logit_bias() {
    for (head_dim, num_groups, num_q_heads) in [(128, 8, 24), (64, 2, 8)] {
        for (ring, window, prefix) in
            [(false, None, 0), (false, None, 37), (false, None, 1100), (true, Some(17), 37), (true, Some(1024), 1100)]
        {
            for relative_extent in [7, 1024] {
                for suffix in [1, 5, 40] {
                    let config = token_bias_config(head_dim, num_groups, num_q_heads, ring, window, relative_extent);
                    let cache = if ring {
                        ring_cache(prefix, 11)
                    } else {
                        KVCacheState::new(prefix, None)
                    };
                    let label = format!(
                        "token bias D{head_dim} G{num_groups} Q{num_q_heads} ring={ring} window={window:?} \
                         prefix={prefix} extent={relative_extent} suffix={suffix}"
                    );
                    compare::<bf16>(config, cache, &flat_nodes(suffix), false, &label);
                }
                let config = token_bias_config(head_dim, num_groups, num_q_heads, ring, window, relative_extent);
                let cache = if ring {
                    ring_cache(prefix, 11)
                } else {
                    KVCacheState::new(prefix, None)
                };
                let label = format!(
                    "token bias tree D{head_dim} G{num_groups} Q{num_q_heads} ring={ring} window={window:?} \
                     prefix={prefix} extent={relative_extent}"
                );
                compare::<bf16>(config, cache, &branching_nodes(), true, &label);
            }
        }
    }
}

#[uzu_test]
fn attention_relative_bias_can_isolate_tokens() {
    let (prefix, suffix) = (37, 5);
    let nodes = flat_nodes(suffix);
    let cache = KVCacheState::new(prefix, None);
    let config = token_bias_config(128, 2, 8, false, None, prefix + suffix);
    let token_bias = TokenBias {
        sinks: vec![-10_000.0; (suffix * config.token_logit_bias.unwrap().sink_row_stride) as usize],
        relative_logits: (0..suffix * config.num_q_heads * (prefix + suffix))
            .map(|i| {
                if i % (prefix + suffix) == 0 {
                    0.0
                } else {
                    -10_000.0
                }
            })
            .collect(),
    };
    let (biased, tolerance) = run::<Cpu, bf16>(config, cache, &nodes, false, Some(&token_bias));
    let windowed_config = AttentionKernelConfig {
        has_sinks: false,
        sliding_window_size: Some(1),
        token_logit_bias: None,
        ..config
    };
    let (windowed, _) = run::<Cpu, bf16>(windowed_config, cache, &nodes, false, None);
    assert_eq_float(&windowed, &biased, tolerance, "relative bias isolating each token versus a window of 1");
}

#[uzu_test]
fn attention_uniform_token_sinks_match_head_sinks() {
    let (prefix, suffix) = (37, 5);
    let nodes = flat_nodes(suffix);
    let cache = KVCacheState::new(prefix, None);
    let config = token_bias_config(128, 2, 8, false, None, 7);
    let token_bias = TokenBias {
        sinks: vec![1.5; (suffix * config.token_logit_bias.unwrap().sink_row_stride) as usize],
        relative_logits: vec![0.0; (suffix * config.num_q_heads * 7) as usize],
    };
    let (token_sinks, tolerance) = run::<Cpu, bf16>(config, cache, &nodes, false, Some(&token_bias));
    let head_sinks_config = AttentionKernelConfig {
        token_logit_bias: None,
        ..config
    };
    let (head_sinks, _) = run::<Cpu, bf16>(head_sinks_config, cache, &nodes, false, None);
    assert_eq_float(&head_sinks, &token_sinks, tolerance, "uniform token sinks versus head sinks of 1.5");
}

fn path_tokens_reference(
    nodes: &[TrieNode],
    prefix: u32,
    ratio: u32,
    is_trie: bool,
) -> Vec<i32> {
    let mut path = Vec::new();
    let mut rows = Vec::new();
    for (node, trie_node) in nodes.iter().enumerate() {
        let height = if is_trie {
            path.truncate(trie_node.height as usize);
            path.push(node as u32);
            trie_node.height
        } else {
            node as u32
        };
        let length = (prefix + height + 1) as i32;
        rows.extend((length - ratio as i32..length).map(|token| match token {
            token if token < 0 => -1,
            token if token < prefix as i32 => token,
            token => {
                (prefix
                    + if is_trie {
                        path[token as usize - prefix as usize]
                    } else {
                        token as u32 - prefix
                    }) as i32
            },
        }));
    }
    rows
}

fn run_qsa_indexer<B: Backend>(nodes: &[TrieNode]) {
    let context = create_context::<B>();
    if !<<B::Kernels as Kernels<B>>::IndexerKernel as IndexerKernel<B>>::is_supported(&context) {
        return;
    }
    let ratio = 4u32;
    let indexer = <B::Kernels as Kernels<B>>::IndexerKernel::new(&context, 4, 128, ratio).unwrap();
    for is_trie in [false, true] {
        for prefix in [0u32, 3, 6] {
            let expected = path_tokens_reference(nodes, prefix, ratio, is_trie);
            let trie_buf = create_buffer_with_data::<B, u32>(&context, bytemuck::cast_slice(nodes));
            let mut block_rows = create_buffer_with_data::<B, i32>(&context, &vec![i32::MIN; expected.len()]);
            let mut command = context.create_command_buffer(None, None).unwrap();
            indexer.prepare_draft_blocks(
                is_trie.then_some(&trie_buf),
                nodes.len() as u32,
                prefix,
                &mut block_rows,
                &mut command,
            );
            submit_command_buffer(command);
            let actual = buffer_to_vec::<B, i32>(&context, &block_rows);
            assert_eq!(actual, expected, "prepare_draft_blocks trie={is_trie} prefix={prefix}");
        }
    }

    // Exact positive/negative dot selection and sentinel preservation.
    let codes = create_buffer_with_data::<B, i8>(&context, &[vec![1; 128], vec![-1; 128]].concat().repeat(6));
    let scales = create_buffer_with_data::<B, bf16>(&context, &[bf16::ONE; 12]);
    let mut selected = create_buffer_with_data::<B, i32>(&context, &[-123; 12]);
    let mut command = context.create_command_buffer(None, None).unwrap();
    indexer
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
            None::<&B::ConstantBuffer>,
            &mut command,
        )
        .unwrap();
    submit_command_buffer(command);
    let mut selected_vec = buffer_to_vec::<B, i32>(&context, &selected);
    selected_vec[..4].as_chunks_mut::<2>().0.iter_mut().for_each(|ids| ids.sort_unstable());
    assert_eq!(&selected_vec[..4], &[0, 2, 1, 3]);
    assert_eq!(&selected_vec[4..], &[-123; 8]);

    // Multi-row, multi-block-group (>32 keys) flat and trie selection.
    let mut rng = SmallRng::seed_from_u64(19);
    for (is_trie, rows, prefix, cached_row, budget) in
        [(false, 11u32, 135u32, 12u32, 7u32), (true, 8u32, 6u32, 4u32, 2u32)]
    {
        let cached = prefix / ratio;
        let suffix_candidates = if is_trie {
            rows
        } else {
            (prefix + rows) / ratio - cached
        };
        let candidates = cached + suffix_candidates;
        let key_rows = cached_row + cached.max(rows) + suffix_candidates + ratio * 2;
        let q: Vec<i8> = (0..4 * rows * 128).map(|_| rng.random_range(-64..=64i8)).collect();
        let k: Vec<i8> = (0..key_rows * 128).map(|_| rng.random_range(-64..=64i8)).collect();
        let qs: Vec<bf16> = (0..4 * rows).map(|_| bf16::from_f32(rng.random_range(0.01..0.05))).collect();
        let ks: Vec<bf16> = (0..key_rows).map(|_| bf16::from_f32(rng.random_range(0.01..0.05))).collect();
        let expected_ids: Vec<i32> = (0..rows)
            .flat_map(|row| {
                let mut scored: Vec<(f32, u32)> = (0..candidates)
                    .map(|c| {
                        let visible = if is_trie && c >= cached {
                            let node = &nodes[(c - cached) as usize];
                            (prefix + node.height + 1).is_multiple_of(ratio)
                                && (node.trie_start..=node.trie_end).contains(&row)
                        } else {
                            c < (prefix + row + 1) / ratio
                        };
                        let score = if visible {
                            let slot = if c < cached {
                                cached_row + c
                            } else if is_trie {
                                c - cached
                            } else {
                                (c + 1) * ratio - 1 - prefix
                            } as usize;
                            let relu_sum: f32 = (0..4u32)
                                .map(|head| {
                                    let q_idx = (head * rows + row) as usize;
                                    let dot: i32 = (0..128)
                                        .map(|d| i32::from(q[q_idx * 128 + d]) * i32::from(k[slot * 128 + d]))
                                        .sum();
                                    (qs[q_idx].to_f32() * dot as f32).max(0.0)
                                })
                                .sum();
                            bf16::from_f32(relu_sum * ks[slot].to_f32()).to_f32()
                        } else {
                            f32::NEG_INFINITY
                        };
                        (score, c)
                    })
                    .collect();
                scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                scored.truncate(budget as usize);
                scored.sort_unstable_by_key(|&(_, id)| id);
                scored.into_iter().map(|(_, id)| id as i32)
            })
            .collect();
        let trie_buf = create_buffer_with_data::<B, u32>(&context, bytemuck::cast_slice(nodes));
        let q_buf = create_buffer_with_data::<B, i8>(&context, &q);
        let qs_buf = create_buffer_with_data::<B, bf16>(&context, &qs);
        let k_buf = create_buffer_with_data::<B, i8>(&context, &k);
        let ks_buf = create_buffer_with_data::<B, bf16>(&context, &ks);
        let mut actual_ids = create_buffer::<B, i32>(&context, (rows * budget) as usize);
        let mut command = context.create_command_buffer(None, None).unwrap();
        indexer
            .select_blocks(
                &q_buf,
                &qs_buf,
                &k_buf,
                &ks_buf,
                rows,
                prefix,
                cached_row,
                candidates,
                KeyBlocks {
                    query_blocks: &mut actual_ids,
                    blocks_per_query: budget,
                },
                is_trie.then_some(&trie_buf),
                &mut command,
            )
            .unwrap();
        submit_command_buffer(command);
        let mut got = buffer_to_vec::<B, i32>(&context, &actual_ids);
        got.as_chunks_mut::<1>().0.chunks_mut(budget as usize).for_each(|row| {
            row.sort_unstable_by_key(|c| c[0]);
        });
        assert_eq!(got, expected_ids, "select_blocks trie={is_trie} rows={rows}");
    }
}

#[uzu_test]
fn qsa_indexer_prepare_and_select_blocks() {
    let nodes = branching_nodes();
    for_each_non_cpu_backend!(|B| {
        run_qsa_indexer::<B>(&nodes);
    });
}

fn sparse_cpu_reference(
    config: AttentionKernelConfig,
    prefix: usize,
    nodes: &[TrieNode],
    is_trie: bool,
    ratio: usize,
    dropped: &dyn Fn(usize, usize) -> bool,
) -> Vec<bf16> {
    let suffix = nodes.len();
    let dim = config.head_dim as usize;
    let q_heads = config.num_q_heads as usize;
    let kv_heads = config.num_groups as usize;
    let stride = (q_heads + 2 * kv_heads) * dim;
    let values: Vec<bf16> =
        (0..(prefix + suffix) * stride).map(|i| bf16::from_f32(((i * 17 % 251) as f32 - 125.0) / 128.0)).collect();
    let gate_row_stride = config.gate_row_stride.unwrap_or(0) as usize;
    let gate_data: Vec<bf16> =
        (0..suffix * gate_row_stride).map(|i| bf16::from_f32((i * 7 % 37) as f32 / 17.0 - 1.0)).collect();
    let dense_token_config = AttentionKernelConfig {
        sparse_compression_ratio: None,
        is_causal: false,
        ..config
    };
    let single_node = [TrieNode {
        trie_start: 0,
        trie_end: 0,
        height: 0,
        parent: -1,
        acceptance_probability: 1.0,
    }];
    let mut expected = Vec::with_capacity(suffix * q_heads * dim);
    let mut path = Vec::new();
    for (token, node) in nodes.iter().enumerate() {
        let height = if is_trie {
            path.truncate(node.height as usize);
            path.push(token);
            node.height as usize
        } else {
            token
        };
        let tokens = prefix + height + 1;
        let partial_start = tokens / ratio * ratio;
        let mut attended = Vec::new();
        let complete = (if is_trie {
            prefix
        } else {
            partial_start
        }) / ratio;
        for block in 0..complete {
            if !dropped(token, block) {
                attended.extend(block * ratio..(block + 1) * ratio);
            }
        }
        if is_trie {
            for (anc_idx, anc) in nodes.iter().enumerate() {
                if (prefix + anc.height as usize + 1).is_multiple_of(ratio)
                    && (anc.trie_start as usize..=anc.trie_end as usize).contains(&token)
                {
                    let anc_end = prefix + anc.height as usize + 1;
                    let mut p = Vec::new();
                    for (idx, item) in nodes.iter().enumerate().take(anc_idx + 1) {
                        p.truncate(item.height as usize);
                        p.push(idx);
                    }
                    for pos in anc_end - ratio..anc_end {
                        attended.push(if pos < prefix {
                            pos
                        } else {
                            prefix + p[pos - prefix]
                        });
                    }
                }
            }
        }
        for pos in partial_start..tokens {
            attended.push(if pos < prefix {
                pos
            } else if is_trie {
                prefix + path[pos - prefix]
            } else {
                pos
            });
        }
        let mut compact = Vec::with_capacity(attended.len() * stride);
        for &slot in &attended {
            let mut row = values[slot * stride..(slot + 1) * stride].to_vec();
            row[..q_heads * dim]
                .copy_from_slice(&values[(prefix + token) * stride..(prefix + token) * stride + q_heads * dim]);
            compact.extend(row);
        }
        let token_gate = config.gate_row_stride.map(|_| &gate_data[token * gate_row_stride..][..gate_row_stride]);
        let (out, _) = run_with_inputs::<Cpu, bf16>(
            dense_token_config,
            KVCacheState::new(attended.len() as u32 - 1, None),
            &single_node,
            false,
            Some(&compact),
            token_gate,
            None,
            None,
        );
        expected.extend(out);
    }
    expected
}

fn check_qsa_sparse_attention<B: Backend>(
    config: AttentionKernelConfig,
    prefix: u32,
    nodes: &[TrieNode],
    is_trie: bool,
    block_list: &[i32],
    blocks_per_query: u32,
    expected_dense: &[bf16],
    expected_sparse: &[bf16],
) {
    if !<<B::Kernels as Kernels<B>>::IndexerKernel as IndexerKernel<B>>::is_supported(&create_context::<B>()) {
        return;
    }
    let suffix = nodes.len();
    let cache = KVCacheState::new(prefix, None);
    let (actual_none, tolerance) = run_with_inputs::<B, bf16>(config, cache, nodes, is_trie, None, None, None, None);
    assert_eq_float(
        expected_dense,
        &actual_none,
        tolerance.max(1.5e-2),
        &format!("QSA key_blocks=None D{} S{suffix} L{prefix} trie={is_trie}", config.head_dim),
    );
    let (actual_sparse, _) = run_with_inputs::<B, bf16>(
        config,
        cache,
        nodes,
        is_trie,
        None,
        None,
        Some((block_list, blocks_per_query)),
        None,
    );
    assert_eq_float(
        expected_sparse,
        &actual_sparse,
        tolerance.max(1.5e-2),
        &format!("QSA sparse D{} S{suffix} L{prefix} trie={is_trie}", config.head_dim),
    );
}

#[uzu_test]
fn qsa_sparse_attention_matches_reference() {
    let trie_8: &[TrieNode] = &[
        TrieNode {
            trie_start: 0,
            trie_end: 7,
            height: 0,
            parent: -1,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 1,
            trie_end: 3,
            height: 1,
            parent: 0,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 2,
            trie_end: 2,
            height: 2,
            parent: 1,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 3,
            trie_end: 3,
            height: 2,
            parent: 1,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 4,
            trie_end: 7,
            height: 1,
            parent: 0,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 5,
            trie_end: 6,
            height: 2,
            parent: 4,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 6,
            trie_end: 6,
            height: 3,
            parent: 5,
            acceptance_probability: 1.0,
        },
        TrieNode {
            trie_start: 7,
            trie_end: 7,
            height: 2,
            parent: 4,
            acceptance_probability: 1.0,
        },
    ];
    let ratio = 4usize;
    let mut rng = SmallRng::seed_from_u64(31);
    // Metal compiles sparse attention only for the QSA models' 256-wide heads.
    let head_dim = 256;
    for (q_heads, kv_heads, suffix, prefix, is_trie, has_sinks, has_gate) in [
        (8u32, 2u32, 1usize, 37usize, false, true, true),
        (8, 2, 3, 19, true, false, true),
        (8, 2, 8, 37, true, true, false),
        (8, 2, 8, 29, false, false, false),
        (8, 2, 24, 37, false, true, true),
        (8, 2, 24, 29, true, true, true),
        (16, 4, 64, 41, false, true, true),
        (18, 2, 8, 37, true, false, false),
    ] {
        let chain_nodes: Vec<TrieNode> = (0..suffix as u32)
            .map(|i| TrieNode {
                trie_start: i,
                trie_end: suffix as u32 - 1,
                height: i,
                parent: i as i32 - 1,
                acceptance_probability: 1.0,
            })
            .collect();
        let nodes = if is_trie && suffix == 8 {
            trie_8
        } else {
            &chain_nodes
        };
        let config = AttentionKernelConfig {
            head_dim,
            num_groups: kv_heads,
            num_q_heads: q_heads,
            has_sinks,
            gate_row_stride: has_gate.then_some(q_heads * head_dim + 5),
            is_kv_cache_ring: false,
            is_causal: true,
            sliding_window_size: None,
            scale: None,
            data_type: DataType::BF16,
            sparse_compression_ratio: Some(ratio as u32),
            token_logit_bias: None,
        };
        // Keep block 0 selected so empty-attention is avoided in reference compaction.
        let dropped = |node: usize, block: usize| block != 0 && (block * 7 + node).is_multiple_of(3);
        let completes = |node: usize, anc: usize| {
            (prefix + nodes[anc].height as usize + 1).is_multiple_of(ratio)
                && (nodes[anc].trie_start as usize..=nodes[anc].trie_end as usize).contains(&node)
        };
        let blocks_per_query = (prefix + suffix).div_ceil(ratio);
        let block_list: Vec<i32> = (0..suffix)
            .flat_map(|node| {
                let tail_start = (prefix + usize::from(!is_trie) * (node + 1)) / ratio * ratio;
                let complete = tail_start / ratio;
                let mut row: Vec<i32> = (0..complete).filter(|&b| !dropped(node, b)).map(|b| b as i32).collect();
                row.extend((0..suffix).filter(|&a| is_trie && completes(node, a)).map(|a| (complete + a) as i32));
                let invalid = complete + (0..suffix).find(|&a| is_trie && !completes(node, a)).unwrap_or(0);
                row.extend((row.len()..blocks_per_query).map(|i| [kv_layout::NO_KEY_SLOT, invalid as i32][i % 2]));
                row.shuffle(&mut rng);
                row
            })
            .collect();
        let expected_sparse = sparse_cpu_reference(config, prefix, nodes, is_trie, ratio, &dropped);
        let dense_config = AttentionKernelConfig {
            sparse_compression_ratio: None,
            ..config
        };
        let (expected_dense, _) =
            run::<Cpu, bf16>(dense_config, KVCacheState::new(prefix as u32, None), nodes, is_trie, None);
        for_each_non_cpu_backend!(|B| {
            check_qsa_sparse_attention::<B>(
                config,
                prefix as u32,
                nodes,
                is_trie,
                &block_list,
                blocks_per_query as u32,
                &expected_dense,
                &expected_sparse,
            );
        });
    }
}
