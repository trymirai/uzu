use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use serde_json::json;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, GpuBuffer,
            gpu_types::{kv_layout::NO_KEY_SLOT, trie::TrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig,
                attention::{DemotedCodes, KVPlacement, KeyBlocks},
            },
        },
        metal::{Metal, context::MetalContext, kernel::attention::AttentionMetalKernel},
    },
    data_type::{DataType, DataTypeRepr},
    encodable_block::mixer::attention::KVCacheState,
    tests::{
        assert::assert_parity,
        helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, submit_command_buffer},
    },
};

type Buffer = <Metal as Backend>::GlobalGpuBuffer;

const TILE_KEYS: u32 = 32;

fn config(
    head_dim: u32,
    num_groups: u32,
    num_q_heads: u32,
    data_type: DataType,
) -> AttentionKernelConfig {
    AttentionKernelConfig {
        head_dim,
        num_groups,
        num_q_heads,
        has_sinks: true,
        gate_row_stride: Some(num_q_heads * head_dim + 3),
        is_kv_cache_ring: false,
        is_causal: true,
        sliding_window_size: None,
        scale: None,
        data_type,
        sparse_compression_ratio: None,
        token_logit_bias: None,
    }
}

const BLOCK_KEYS: u32 = 4;

fn sparse_config(
    num_groups: u32,
    num_q_heads: u32,
) -> AttentionKernelConfig {
    AttentionKernelConfig {
        sparse_compression_ratio: Some(BLOCK_KEYS),
        ..config(256, num_groups, num_q_heads, DataType::BF16)
    }
}

/// `blocks_per_query` random blocks for every query, some of them unused or hidden from it, then the token rows of the
/// draft blocks. The second query only gets unused ones and is left with its incomplete block.
fn select_blocks(
    rng: &mut SmallRng,
    prefix: u32,
    nodes: &[TrieNode],
    is_trie: bool,
    blocks_per_query: u32,
) -> Vec<i32> {
    let mut packed = Vec::new();
    for query in 0..nodes.len() as u32 {
        let complete = if is_trie {
            prefix / BLOCK_KEYS + nodes.len() as u32
        } else {
            (prefix + query + 1) / BLOCK_KEYS
        };
        let mut blocks: Vec<i32> = (0..complete as i32).collect();
        if query == 1 {
            blocks.clear();
        }
        blocks.extend([NO_KEY_SLOT; 5]);
        blocks.shuffle(rng);
        blocks.resize(blocks_per_query as usize, NO_KEY_SLOT);
        packed.extend(blocks);
    }
    for (index, node) in nodes.iter().enumerate() {
        let mut ancestor = index as i32;
        let end = prefix as i32 + node.height as i32;
        let mut rows: Vec<i32> = (0..BLOCK_KEYS as i32)
            .map(|back| {
                let position = end - back;
                if position < prefix as i32 {
                    return position;
                }
                let row = prefix as i32 + ancestor;
                ancestor = nodes[ancestor as usize].parent;
                row
            })
            .collect();
        rows.reverse();
        packed.extend(rows);
    }
    packed
}

fn demote_code(code: i8) -> i8 {
    (f64::from(code) * 7.0 / 127.0).round() as i8
}

/// Packs signed codes. SIMD kernels read neighbours from one byte, low nibble first. MXU kernels read codes that are 4
/// apart from one byte, and values with a bias of 8.
fn pack(
    codes: &[i8],
    is_value: bool,
    use_mxu: bool,
) -> Vec<u8> {
    let byte = |low: i8, high: i8| (low & 0xf) as u8 | ((high & 0xf) as u8) << 4;
    if !use_mxu {
        return codes.as_chunks::<2>().0.iter().map(|&[low, high]| byte(low, high)).collect();
    }
    let bias = if is_value {
        8
    } else {
        0
    };
    let groups = codes.as_chunks::<8>().0.iter();
    groups.flat_map(|group| (0..4).map(move |i| byte(group[i] + bias, group[i + 4] + bias))).collect()
}

struct Cache {
    codes: [Vec<i8>; 2],
    scales: [Vec<bf16>; 2],
}

fn upload_values(
    context: &MetalContext,
    codes: &[i8],
) -> Buffer {
    create_buffer_with_data::<Metal, u8>(context, &codes.iter().map(|&code| (code as u8) ^ 0x80).collect::<Vec<_>>())
}

/// Reads a cache whose demoted rows are INT4 and whose INT8 copies of them are garbage, and the same values held
/// by a plain INT8 cache.
fn compare<T: DataTypeRepr + num_traits::Float + std::fmt::Display>(
    context: &MetalContext,
    kernel: &AttentionMetalKernel,
    config: AttentionKernelConfig,
    prefix: u32,
    nodes: &[TrieNode],
    is_trie: bool,
    demoted: &[std::range::Range<u32>],
    blocks_per_query: Option<u32>,
) {
    let mut rng = SmallRng::seed_from_u64(u64::from(prefix) + nodes.len() as u64);
    let layout = kernel.kv_layout();
    let suffix = nodes.len() as u32;
    let row_codes = (config.num_groups * config.head_dim) as usize;
    let code_count = layout.code_bytes(prefix + suffix);
    let scale_count = layout.scale_bytes(prefix + suffix) / size_of::<bf16>();
    let is_demoted = |key: usize| demoted.iter().any(|range| range.contains(&(key as u32 / TILE_KEYS)));

    // An INT4 code c and the scale 7 * 2^-k stand for c * 127 * 2^-k. The plain cache holds that as 16 * c and
    // 127 * 2^-(k + 4), the operands that MXU kernels widen INT4 to, so that both round probabilities alike. All of
    // these scales are exact in BF16.
    let mut plain = Cache {
        codes: [(); 2].map(|()| (0..code_count).map(|_| rng.random_range(-127i8..=127)).collect()),
        scales: [(); 2].map(|()| (0..scale_count).map(|_| bf16::from_f32(rng.random_range(0.002..0.01))).collect()),
    };
    let mut mixed_codes = plain.codes.clone();
    let mut mixed_scales = plain.scales.clone();
    // Garbage where nothing is demoted. It must not be read.
    let mut int4_codes = [(); 2].map(|()| vec![-8i8; code_count]);
    for part in 0..2 {
        // Scales are grouped by tile, then by head, so a tile's scales are contiguous like its codes.
        for (index, scale) in plain.scales[part].iter_mut().enumerate() {
            if is_demoted(index / config.num_groups as usize) {
                let exponent = 2f32.powi(-rng.random_range(10i32..13));
                *scale = bf16::from_f32(127.0 / 16.0 * exponent);
                mixed_scales[part][index] = bf16::from_f32(7.0 * exponent);
            }
        }
        for (index, code) in plain.codes[part].iter_mut().enumerate() {
            if is_demoted(index / row_codes) {
                let int4 = rng.random_range(-7i8..=7);
                *code = 16 * int4;
                int4_codes[part][index] = int4;
                mixed_codes[part][index] = 113;
            }
        }
    }

    let query_count = (config.num_q_heads * suffix) as usize;
    let query_codes: Vec<i8> =
        (0..query_count * config.head_dim as usize).map(|_| rng.random_range(-127i8..=127)).collect();
    let query_codes = create_buffer_with_data::<Metal, i8>(context, &query_codes);
    let query_scales = create_buffer_with_data::<Metal, bf16>(context, &vec![bf16::from_f32(0.1); query_count]);
    let k_scales =
        [&plain.scales[0], &mixed_scales[0]].map(|scales| create_buffer_with_data::<Metal, bf16>(context, scales));
    let v_scales =
        [&plain.scales[1], &mixed_scales[1]].map(|scales| create_buffer_with_data::<Metal, bf16>(context, scales));
    let k_codes = [&plain.codes[0], &mixed_codes[0]].map(|codes| create_buffer_with_data::<Metal, i8>(context, codes));
    let v_codes = [&plain.codes[1], &mixed_codes[1]].map(|codes| upload_values(context, codes));
    let int4_codes = [false, true].map(|is_value| {
        let packed = pack(&int4_codes[usize::from(is_value)], is_value, kernel.use_mxu);
        create_buffer_with_data::<Metal, u8>(context, &packed)
    });
    let placement = KVPlacement::<Metal>::new(demoted.into(), TILE_KEYS, context).unwrap();

    let key_blocks = blocks_per_query.map(|blocks_per_query| {
        let blocks = select_blocks(&mut rng, prefix, nodes, is_trie, blocks_per_query);
        create_buffer_with_data::<Metal, i32>(context, &blocks)
    });
    let trie = create_buffer_with_data::<Metal, u32>(context, bytemuck::cast_slice(nodes));
    let sinks = create_buffer_with_data::<Metal, T>(context, &vec![T::from(0.5).unwrap(); config.num_q_heads as usize]);
    let gate_rows = (suffix * config.gate_row_stride.unwrap()) as usize;
    let gate: Vec<T> = (0..gate_rows).map(|i| T::from((i * 7 % 37) as f32 / 17.0 - 1.0).unwrap()).collect();
    let gate = create_buffer_with_data::<Metal, T>(context, &gate);

    let [expected, actual] = [0usize, 1].map(|variant| {
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let input = AttentionInput {
            query_codes: &query_codes,
            query_scales: &query_scales,
            k_codes: &k_codes[variant] as &dyn GpuBuffer<Metal>,
            k_scales: &k_scales[variant] as &dyn GpuBuffer<Metal>,
            v_codes: &v_codes[variant] as &dyn GpuBuffer<Metal>,
            v_scales: &v_scales[variant] as &dyn GpuBuffer<Metal>,
        };
        let arguments = AttentionArguments {
            suffix_length: suffix,
            trie: is_trie.then_some(&trie),
            key_blocks: key_blocks.as_ref().zip(blocks_per_query).map(|(query_blocks, blocks_per_query)| KeyBlocks {
                query_blocks,
                blocks_per_query,
            }),
            sinks: Some(&sinks),
            cache: KVCacheState::new(prefix, None),
            gate: Some(&gate),
            relative_logits: None,
        };
        let result = if variant == 0 {
            kernel.encode(input, arguments, &mut command_buffer)
        } else {
            let codes = DemotedCodes {
                k_codes: &int4_codes[0],
                v_codes: &int4_codes[1],
                placement: &placement,
            };
            kernel.encode_mixed(input, codes, arguments, &mut command_buffer)
        }
        .unwrap();
        let mut output = create_buffer::<Metal, T>(context, query_count * config.head_dim as usize);
        command_buffer.encode_copy(&result, &mut output);
        submit_command_buffer::<Metal, _>(command_buffer);
        buffer_to_vec::<Metal, T>(context, &output)
    });
    let label = format!(
        "D{} G{} Q{} prefix={prefix} suffix={suffix} trie={is_trie} blocks={blocks_per_query:?} demoted={demoted:?}",
        config.head_dim, config.num_groups, config.num_q_heads
    );
    assert!(expected.iter().any(|value| value.abs() > T::from(0.05).unwrap()), "degenerate reference: {label}");
    // Two BF16 steps: the caches split differently, so their BF16 partials round differently. MXU kernels also round
    // probabilities to 8 bits, where a tie may go either way.
    let max_error = if kernel.use_mxu {
        1.0 / 64.0
    } else {
        1.0 / 128.0
    };
    assert_parity(&label, &expected, &actual, 1.0 / 64.0, max_error);
    let rms =
        |values: &mut dyn Iterator<Item = T>| values.map(|value| value.to_f64().unwrap().powi(2)).sum::<f64>().sqrt();
    let error = rms(&mut expected.iter().zip(&actual).map(|(&expected, &actual)| expected - actual))
        / rms(&mut expected.iter().copied());
    assert!(error < 0.01, "{label}: relative error {error}");
}

fn chain(length: u32) -> Vec<TrieNode> {
    (0..length).map(|index| node(index, length - 1, index, index as i32 - 1)).collect()
}

fn node(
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

/// A root with leaves that must not see each other.
fn star(length: u32) -> Vec<TrieNode> {
    (0..length)
        .map(|index| {
            if index == 0 {
                node(0, length - 1, 0, -1)
            } else {
                node(index, index, 1, 0)
            }
        })
        .collect()
}

fn check_all<T: DataTypeRepr + num_traits::Float + std::fmt::Display>(
    config: AttentionKernelConfig,
    suffixes: &[u32],
    blocks_per_query: Option<u32>,
) {
    let context = create_context::<Metal>();
    let kernel = AttentionMetalKernel::new(&context, config).unwrap();
    if kernel.demotion_tile_keys().is_none() {
        return;
    }
    let long_run = [(3..37).into()];
    let from_start = [(0..16).into()];
    let whole_prefix = [(0..40).into()];
    let alternating: Vec<_> = (0..20).map(|index| (2 * index + 1..2 * index + 2).into()).collect();
    for demoted in [&long_run[..], &from_start, &whole_prefix, &alternating] {
        for prefix in [1280, 1297] {
            for &suffix in suffixes {
                compare::<T>(&context, &kernel, config, prefix, &chain(suffix), false, demoted, blocks_per_query);
                if suffix <= 64 {
                    compare::<T>(&context, &kernel, config, prefix, &star(suffix), true, demoted, blocks_per_query);
                    compare::<T>(&context, &kernel, config, prefix, &chain(suffix), true, demoted, blocks_per_query);
                }
            }
        }
    }
}

#[uzu_test]
fn mixed_attention_matches_int8_d256() {
    check_all::<bf16>(config(256, 4, 16, DataType::BF16), &[1, 2, 3, 24, 200], None);
}

#[uzu_test]
fn mixed_attention_matches_int8_d128() {
    check_all::<bf16>(config(128, 2, 6, DataType::BF16), &[1, 2, 24, 200], None);
}

#[uzu_test]
fn mixed_attention_matches_int8_d64_and_f32() {
    check_all::<bf16>(config(64, 8, 8, DataType::BF16), &[1, 2, 24, 200], None);
    check_all::<f32>(config(128, 2, 8, DataType::F32), &[1, 40], None);
}

/// Sparse attention with a budget that leaves blocks out and one that covers them all.
#[uzu_test]
fn sparse_mixed_attention_matches_int8() {
    for blocks_per_query in [96, 340] {
        check_all::<bf16>(sparse_config(2, 16), &[1, 2, 5, 24, 200], Some(blocks_per_query));
    }
    check_all::<bf16>(sparse_config(4, 16), &[1, 8], Some(96));
    // More than 8 heads a group need a second band of SIMD rows.
    check_all::<bf16>(sparse_config(2, 18), &[1, 8], Some(96));
}

/// Sparse layers attend to everything until the context outgrows the budget.
#[uzu_test]
fn sparse_layers_read_demoted_rows_without_a_selection() {
    check_all::<bf16>(sparse_config(2, 16), &[1, 24], None);
}

/// Past 16K keys, prefill splits the cache too.
#[uzu_test]
fn mixed_attention_matches_int8_long_prefix() {
    let config = config(256, 4, 24, DataType::BF16);
    let context = create_context::<Metal>();
    let kernel = AttentionMetalKernel::new(&context, config).unwrap();
    if kernel.demotion_tile_keys().is_none() {
        return;
    }
    let demoted = [(16..64).into(), (80..400).into(), (416..560).into()];
    for suffix in [1, 2, 100] {
        compare::<bf16>(&context, &kernel, config, 20_011, &chain(suffix), false, &demoted, None);
    }
}

#[uzu_test]
fn demotion_kernel_matches_scalar_reference() {
    let context = create_context::<Metal>();
    let kernel = AttentionMetalKernel::new(&context, config(256, 2, 4, DataType::BF16)).unwrap();
    let keys = 4 * TILE_KEYS;
    let codes: Vec<i8> =
        (0..kernel.kv_layout().code_bytes(keys)).map(|i| ((i * 31 % 255) as i32 - 127) as i8).collect();
    let k_codes = create_buffer_with_data::<Metal, i8>(&context, &codes);
    let v_codes = upload_values(&context, &codes);
    let bytes = kernel.kv_layout().demoted_code_bytes(keys);
    let mut demoted = [(); 2].map(|()| create_buffer_with_data::<Metal, u8>(&context, &vec![0xaa; bytes]));

    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let [k_demoted, v_demoted] = &mut demoted;
    kernel.encode_demote([&k_codes, &v_codes], [k_demoted, v_demoted], (1..3).into(), &mut command_buffer).unwrap();
    submit_command_buffer::<Metal, _>(command_buffer);

    let demoted_codes: Vec<_> = codes.iter().map(|&code| demote_code(code)).collect();
    for ((name, demoted), is_value) in ["keys", "values"].into_iter().zip(&demoted).zip([false, true]) {
        let mut expected = pack(&demoted_codes, is_value, kernel.use_mxu);
        expected[..bytes / 4].fill(0xaa);
        expected[bytes * 3 / 4..].fill(0xaa);
        assert!(buffer_to_vec::<Metal, u8>(&context, demoted) == expected, "{name} differ from the reference");
    }
}

/// GPU time of attention over INT8 caches and caches with a growing share of INT4 tiles.
#[uzu_test]
#[ignore]
fn mixed_attention_timing() {
    let context = create_context::<Metal>();
    let prefixes = match std::env::var("TEST_PREFIX") {
        Ok(prefix) => vec![prefix.parse().unwrap()],
        Err(_) => vec![16384u32, 65536, 131072],
    };
    // Sparse attention with the heads and the budget of Qwen4.
    for (config, blocks_per_query) in [
        (config(256, 4, 16, DataType::BF16), None),
        (config(256, 4, 24, DataType::BF16), None),
        (sparse_config(2, 16), Some(512u32)),
    ] {
        let config = AttentionKernelConfig {
            has_sinks: false,
            gate_row_stride: None,
            ..config
        };
        let num_q_heads = config.num_q_heads;
        let kernel = AttentionMetalKernel::new(&context, config).unwrap();
        // Without INT4 support this times INT8 alone.
        let is_supported = kernel.demotion_tile_keys().is_some();
        for &prefix in &prefixes {
            let keys = prefix + 512;
            let layout = kernel.kv_layout();
            let codes: Vec<i8> = (0..layout.code_bytes(keys)).map(|i| (i * 31 % 255) as i8).collect();
            let [k_codes, v_codes, k_int4, v_int4] = [1, 1, 2, 2]
                .map(|divisor| create_buffer_with_data::<Metal, i8>(&context, &codes[..codes.len() / divisor]));
            let scales = vec![bf16::from_f32(0.002); layout.scale_bytes(keys) / size_of::<bf16>()];
            let [k_scales, v_scales] = [(); 2].map(|()| create_buffer_with_data::<Metal, bf16>(&context, &scales));
            for suffix in [1u32, 8, 16, 512] {
                let query_count = (num_q_heads * suffix) as usize;
                let query_codes = create_buffer_with_data::<Metal, i8>(&context, &codes[..query_count * 256]);
                let query_scales =
                    create_buffer_with_data::<Metal, bf16>(&context, &vec![bf16::from_f32(0.002); query_count]);
                let key_blocks = blocks_per_query.map(|blocks_per_query| {
                    let mut rng = SmallRng::seed_from_u64(u64::from(prefix));
                    let mut blocks = select_blocks(&mut rng, prefix, &chain(suffix), false, blocks_per_query);
                    // Real selections have no unused blocks here.
                    for block in &mut blocks[..(suffix * blocks_per_query) as usize] {
                        if *block == NO_KEY_SLOT {
                            *block = rng.random_range(0..(prefix / BLOCK_KEYS) as i32);
                        }
                    }
                    create_buffer_with_data::<Metal, i32>(&context, &blocks)
                });
                let tiles = prefix / TILE_KEYS;
                let int4_tiles = if is_supported {
                    vec![0, tiles * 2 / 5, tiles * 4 / 5]
                } else {
                    vec![0]
                };
                let placements: Vec<_> = int4_tiles
                    .iter()
                    .map(|&count| {
                        (count > 0).then(|| {
                            KVPlacement::<Metal>::new([(0..count).into()].into(), TILE_KEYS, &context).unwrap()
                        })
                    })
                    .collect();
                let mut times = vec![Vec::new(); placements.len()];
                for _ in 0..21 {
                    for (placement, times) in placements.iter().zip(&mut times) {
                        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
                        let input = AttentionInput {
                            query_codes: &query_codes,
                            query_scales: &query_scales,
                            k_codes: &k_codes as &dyn GpuBuffer<Metal>,
                            k_scales: &k_scales as &dyn GpuBuffer<Metal>,
                            v_codes: &v_codes as &dyn GpuBuffer<Metal>,
                            v_scales: &v_scales as &dyn GpuBuffer<Metal>,
                        };
                        let arguments = AttentionArguments {
                            suffix_length: suffix,
                            trie: None::<&Buffer>,
                            key_blocks: key_blocks.as_ref().zip(blocks_per_query).map(
                                |(query_blocks, blocks_per_query)| KeyBlocks {
                                    query_blocks,
                                    blocks_per_query,
                                },
                            ),
                            sinks: None::<&Buffer>,
                            cache: KVCacheState::new(prefix, None),
                            gate: None::<&Buffer>,
                            relative_logits: None,
                        };
                        match placement {
                            Some(placement) => {
                                let codes = DemotedCodes {
                                    k_codes: &k_int4,
                                    v_codes: &v_int4,
                                    placement,
                                };
                                kernel.encode_mixed(input, codes, arguments, &mut command_buffer)
                            },
                            None => kernel.encode(input, arguments, &mut command_buffer),
                        }
                        .unwrap();
                        let completed =
                            block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
                        times.push(completed.gpu_execution_time().unwrap());
                    }
                }
                for (tiles_demoted, mut times) in int4_tiles.iter().zip(times) {
                    times.sort();
                    let result = json!({
                        "kind": "attention", "q_heads": num_q_heads, "sparse": blocks_per_query.is_some(), "prefix": prefix, "rows": suffix,
                        "int4_share": f64::from(*tiles_demoted) / f64::from(tiles),
                        "us": times[times.len() / 2].as_secs_f64() * 1e6,
                    });
                    println!("RESULT {result}");
                }
            }
        }
    }
}
