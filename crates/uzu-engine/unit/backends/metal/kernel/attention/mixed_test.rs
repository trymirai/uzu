use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use serde_json::json;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, GpuBuffer,
            gpu_types::trie::TrieNode,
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

fn demote_code(code: i8) -> i8 {
    (f64::from(code) * 7.0 / 127.0).round() as i8
}

/// Packs pairs of signed codes, even index in the low nibble.
fn pack(codes: &[i8]) -> Vec<u8> {
    codes.as_chunks::<2>().0.iter().map(|[low, high]| (low & 0xf) as u8 | ((high & 0xf) as u8) << 4).collect()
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
) {
    let mut rng = SmallRng::seed_from_u64(u64::from(prefix) + nodes.len() as u64);
    let layout = kernel.kv_layout();
    let suffix = nodes.len() as u32;
    let row_codes = (config.num_groups * config.head_dim) as usize;
    let code_count = layout.code_bytes(prefix + suffix);
    let scale_count = layout.scale_bytes(prefix + suffix) / size_of::<bf16>();
    let is_demoted = |key: usize| demoted.iter().any(|range| range.contains(&(key as u32 / TILE_KEYS)));

    // 127 * 2^-k is exact in BF16, and so is the INT8 scale 7 * 2^-k that a demoted row shares.
    let mut plain = Cache {
        codes: [(); 2].map(|()| (0..code_count).map(|_| rng.random_range(-127i8..=127)).collect()),
        scales: [(); 2].map(|()| (0..scale_count).map(|_| bf16::from_f32(rng.random_range(0.002..0.01))).collect()),
    };
    let mut mixed_codes = plain.codes.clone();
    let mut mixed_scales = plain.scales.clone();
    let mut int4_codes = [(); 2].map(|()| vec![-8i8; code_count]);
    for part in 0..2 {
        // Scales are grouped by tile, then by head, so a tile's scales are contiguous like its codes.
        for (index, scale) in plain.scales[part].iter_mut().enumerate() {
            if is_demoted(index / config.num_groups as usize) {
                let exponent = 2f32.powi(-rng.random_range(10i32..13));
                *scale = bf16::from_f32(127.0 * exponent);
                mixed_scales[part][index] = bf16::from_f32(7.0 * exponent);
            }
        }
        for (index, code) in plain.codes[part].iter_mut().enumerate() {
            if is_demoted(index / row_codes) {
                *code = rng.random_range(-7i8..=7);
                int4_codes[part][index] = *code;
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
    let int4_codes = int4_codes.map(|codes| create_buffer_with_data::<Metal, u8>(context, &pack(&codes)));
    let placement = KVPlacement::<Metal>::new(demoted.into(), TILE_KEYS, context).unwrap();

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
            key_blocks: None::<KeyBlocks<&Buffer>>,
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
        "D{} G{} Q{} prefix={prefix} suffix={suffix} trie={is_trie} demoted={demoted:?}",
        config.head_dim, config.num_groups, config.num_q_heads
    );
    assert!(expected.iter().any(|value| value.abs() > T::from(0.05).unwrap()), "degenerate reference: {label}");
    // Two BF16 steps: the caches split differently, so their BF16 partials round differently.
    assert_parity(&label, &expected, &actual, 1.0 / 64.0, 1.0 / 128.0);
}

fn chain(length: u32) -> Vec<TrieNode> {
    (0..length).map(|index| node(index, length - 1, index)).collect()
}

fn node(
    trie_start: u32,
    trie_end: u32,
    height: u32,
) -> TrieNode {
    TrieNode {
        trie_start,
        trie_end,
        height,
        parent: -1,
        acceptance_probability: 1.0,
    }
}

/// A root with leaves that must not see each other.
fn star(length: u32) -> Vec<TrieNode> {
    (0..length)
        .map(|index| {
            if index == 0 {
                node(0, length - 1, 0)
            } else {
                node(index, index, 1)
            }
        })
        .collect()
}

fn check_all<T: DataTypeRepr + num_traits::Float + std::fmt::Display>(
    config: AttentionKernelConfig,
    suffixes: &[u32],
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
                compare::<T>(&context, &kernel, config, prefix, &chain(suffix), false, demoted);
                if suffix <= 64 {
                    compare::<T>(&context, &kernel, config, prefix, &star(suffix), true, demoted);
                }
            }
        }
    }
}

#[uzu_test]
fn mixed_attention_matches_int8_d256() {
    check_all::<bf16>(config(256, 4, 16, DataType::BF16), &[1, 2, 3, 24, 200]);
}

#[uzu_test]
fn mixed_attention_matches_int8_d128() {
    check_all::<bf16>(config(128, 2, 6, DataType::BF16), &[1, 2, 24, 200]);
}

#[uzu_test]
fn mixed_attention_matches_int8_d64_and_f32() {
    check_all::<bf16>(config(64, 8, 8, DataType::BF16), &[1, 2, 24, 200]);
    check_all::<f32>(config(128, 2, 8, DataType::F32), &[1, 40]);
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
        compare::<bf16>(&context, &kernel, config, 20_011, &chain(suffix), false, &demoted);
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

    let mut expected = pack(&codes.iter().map(|&code| demote_code(code)).collect::<Vec<_>>());
    expected[..bytes / 4].fill(0xaa);
    expected[bytes * 3 / 4..].fill(0xaa);
    for (name, demoted) in ["keys", "values"].into_iter().zip(&demoted) {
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
    for num_q_heads in [16, 24] {
        let config = AttentionKernelConfig {
            has_sinks: false,
            gate_row_stride: None,
            ..config(256, 4, num_q_heads, DataType::BF16)
        };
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
                            key_blocks: None::<KeyBlocks<&Buffer>>,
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
                        "kind": "attention", "q_heads": num_q_heads, "prefix": prefix, "rows": suffix,
                        "int4_share": f64::from(*tiles_demoted) / f64::from(tiles),
                        "us": times[times.len() / 2].as_secs_f64() * 1e6,
                    });
                    println!("RESULT {result}");
                }
            }
        }
    }
}
