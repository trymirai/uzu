use half::bf16;
use uzu_engine_macros::uzu_test;

#[cfg(backend = "metal")]
use crate::backends::metal::KVLayout;
use crate::{
    backends::{
        common::{
            Backend, BufferRef, CommandBufferEncoding, Context, Kernels,
            gpu_types::{rope::RoPEKind, trie::TrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                attention::{KeyBlocks, TokenLogitBias, TokenLogitBiasConfig},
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

/// Per-token sinks `[suffix, sink_row_stride]` and relative logits `[suffix, num_q_heads, relative_extent]`.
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
    let context = create_context::<B>();
    let suffix = nodes.len() as u32;
    let prefix = cache.prefix_len();
    let dim = config.head_dim;
    let stride = (config.num_q_heads + 2 * config.num_groups) * dim;
    let values: Vec<T> =
        (0..(prefix + suffix) * stride).map(|i| T::from(((i * 17 % 251) as f32 - 125.0) / 128.0).unwrap()).collect();
    let data = create_buffer_with_data::<B, T>(&context, &values);
    let kernel = <B::Kernels as Kernels>::AttentionKernel::new(&context, config).unwrap();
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
        let prepare = <B::Kernels as Kernels>::AttentionPrepareKernel::new(
            &context,
            config.data_type,
            dim,
            RoPEKind::None,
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
            None,
            start,
            stride,
            length,
            heads / config.num_groups * length,
            None,
            trie,
            None::<&mut B::GlobalGpuBuffer>,
            &mut command,
        );
    }
    let sinks = config
        .has_sinks
        .then(|| create_buffer_with_data::<B, T>(&context, &vec![T::from(1.5).unwrap(); config.num_q_heads as usize]));
    let gate = config.gate_row_stride.map(|stride| {
        create_buffer_with_data::<B, T>(
            &context,
            &(0..suffix * stride).map(|i| T::from((i * 7 % 37) as f32 / 17.0 - 1.0).unwrap()).collect::<Vec<_>>(),
        )
    });
    let token_bias = token_bias.map(|bias| {
        let sinks: Vec<T> = bias.sinks.iter().map(|&sink| T::from(sink).unwrap()).collect();
        let relative_logits: Vec<bf16> = bias.relative_logits.iter().map(|&logit| bf16::from_f32(logit)).collect();
        (
            create_buffer_with_data::<B, T>(&context, &sinks),
            create_buffer_with_data::<B, bf16>(&context, &relative_logits),
        )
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
                key_blocks: None::<KeyBlocks<&B::ConstantBuffer>>,
                sinks: sinks.as_ref(),
                cache,
                gate: gate.as_ref(),
                token_logit_bias: token_bias.as_ref().map(|(sinks, relative_logits)| TokenLogitBias {
                    sinks,
                    relative_logits,
                }),
            },
            &mut command,
        )
        .unwrap();
    let mut output = create_buffer::<B, T>(&context, (suffix * config.num_q_heads * dim) as usize);
    command.encode_copy(&result, &mut output);
    submit_command_buffer(command);
    // Just over two bf16 steps in [0.5, 1).
    let tolerance = 8e-3;
    // MXU also quantizes attention probabilities to u8, which costs more when token biases sharpen them.
    #[cfg(backend = "metal")]
    let tolerance = if kernel.kv_layout().backend_opaque_layout != KVLayout::MxuTiled as u32 {
        tolerance
    } else if config.token_logit_bias.is_some() {
        3e-2
    } else {
        1.5e-2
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

#[uzu_test]
fn attention_windows_sinks_and_head_dims() {
    // (trie_start, trie_end, height, parent)
    let nodes: &[TrieNode] = bytemuck::cast_slice::<[u32; 4], TrieNode>(&[
        [0, 7, 0, u32::MAX],
        [1, 3, 1, 0],
        [2, 2, 2, 1],
        [3, 3, 2, 1],
        [4, 7, 1, 0],
        [5, 6, 2, 4],
        [6, 6, 3, 5],
        [7, 7, 2, 4],
    ]);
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
    let words: Vec<[u32; 4]> = (0..80)
        .map(|i| {
            if i == 0 {
                [0, 79, 0, u32::MAX]
            } else {
                [i, i, 1, 0]
            }
        })
        .collect();
    let nodes: &[TrieNode] = bytemuck::cast_slice(&words);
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
    let nodes: &[TrieNode] = bytemuck::cast_slice::<[u32; 4], TrieNode>(&[[0, 0, 0, u32::MAX]]);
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
    let nodes: &[TrieNode] = bytemuck::cast_slice::<[u32; 4], TrieNode>(&[[0, 1, 0, u32::MAX], [1, 1, 1, 0]]);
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
    bytemuck::cast_slice::<[u32; 4], TrieNode>(&(0..suffix).map(|i| [i, i, i, u32::MAX]).collect::<Vec<_>>()).to_vec()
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
        has_sinks: false,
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
    // Far below any query-key logit, so only the query's own key and no sink keep weight.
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
        has_sinks: true,
        token_logit_bias: None,
        ..config
    };
    let (head_sinks, _) = run::<Cpu, bf16>(head_sinks_config, cache, &nodes, false, None);
    assert_eq_float(&head_sinks, &token_sinks, tolerance, "uniform token sinks versus head sinks of 1.5");
}
