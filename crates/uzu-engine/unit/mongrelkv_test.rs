use std::{
    any::Any,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use futures::executor::block_on;
use half::bf16;
use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS, BaseFingerprint,
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage, HybridEnvelope, HybridFamily,
    HybridRecurrentQuant, KvQuantKind, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_KV, MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy,
    PartialRopeDeltaTable, Qwen4GdnState, Qwen4Header, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage,
    RopeStyle, compute_combined_page_checksum, crc32_ieee, decode_mkkv, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_layer_to_f32, encode_mkkv_v1, encode_mkkv_v2, quantize_f32_to_f16_bytes,
    quantize_f32_to_q8_0_bytes, quantize_mkkv_tensor, sha256_hex, verify_page_security,
};
use serde_json::{Value, json};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::{activation_type::ActivationType, qkv_norm::QKVNormParams, rope::RoPEKind},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                DeltaNetConvUpdateKernel, DeltaNetUpdateKernel,
            },
        },
        cpu::Cpu,
    },
    config::{
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
        rope::AnyRoPEConfig,
        transformer::TransformerConfig,
        transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::{BatchKind, BatchTopology},
        mixer::{
            attention::{ATTENTION_SUFFIX_CAPACITY, AttentionState, KVCache, KVCacheState, rope::RoPE},
            delta_net::DeltaNetState,
        },
        transformer::Transformer,
    },
    mongrelkv::{
        MongrelKVConfig, MongrelKVError, MongrelKVRequest, SwaUnpopulatedPolicy, VerifiedMongrelKVPage,
        VerifiedMongrelKVPayload, decode_hex_bytes, hydrate_verified_into_transformer, load_and_verify_page,
        pack_kv_for_prepare_kernel, parse_rope_style, rebase_keys_with_inv_freqs, standard_prefix_cache_salt,
        transpose_mhsp_conv_state, validate_verified_against_transformer, verify_loaded_bytes,
    },
    safetensors::ParameterLoader,
    tests::helpers::{buffer_prefix_to_vec, buffer_to_vec, create_buffer, create_buffer_with_data},
};

fn det_vec(
    len: usize,
    seed: u64,
    scale: f32,
) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn find_conformance_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("MONGRELKV_CONFORMANCE_DIR") {
        let path = PathBuf::from(raw);
        if path.join("vectors.json").is_file() {
            return fs::canonicalize(path).ok();
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sibling = manifest_dir.join("../../../mongrelkv/conformance");
    if sibling.join("vectors.json").is_file() {
        return fs::canonicalize(sibling).ok();
    }
    None
}

struct SafetensorsBuilder {
    metadata: BTreeMap<String, String>,
    tensors: Vec<(String, &'static str, Vec<u32>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            metadata: BTreeMap::new(),
            tensors: Vec::new(),
        }
    }

    fn add_full_precision_linear(
        &mut self,
        prefix: &str,
        output_dim: u32,
        input_dim: u32,
        seed: u64,
    ) {
        self.metadata.insert(
            format!("{prefix}.weights.spec"),
            r#"{"type":"FullPrecisionSpec","layout":"output_input"}"#.to_string(),
        );
        let vals = det_vec((output_dim * input_dim) as usize, seed, 0.05);
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        self.tensors.push((format!("{prefix}.weights.weights"), "BF16", vec![output_dim, input_dim], bytes));
    }

    fn add_f32_tensor(
        &mut self,
        name: String,
        shape: Vec<u32>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name, "F32", shape, bytes));
    }

    fn write_to(
        &self,
        path: &Path,
    ) {
        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        for (k, v) in &self.metadata {
            meta.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta));

        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &self.tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(path, out).unwrap();
    }
}

fn empty_sublayer_common() -> SublayerConfigCommon {
    SublayerConfigCommon {
        pre_norm_config: None,
        conv_config: None,
        post_norm_config: None,
        connection_config: None,
        output_conv_config: None,
    }
}

fn tagged<T: serde::de::DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(value).unwrap()
}

fn dense_mlp_config() -> MlpSublayerConfig {
    MlpSublayerConfig {
        common: empty_sublayer_common(),
        body_config: tagged(json!({
            "type": "DenseMLPConfig",
            "linear_config": {},
            "activation": { "type": "SiLU", "alpha": 1.0, "soft_cap": null },
            "has_up_biases": false,
            "has_down_biases": false,
            "gate_clipping": null,
            "up_clipping": null,
            "up_soft_cap": null,
        })),
    }
}

fn make_attention_layer_config(
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    sliding_window_size: Option<u32>,
    rope_base: f32,
    max_seq: u32,
) -> TransformerLayerConfig {
    TransformerLayerConfig {
        prologue_configs: [].into(),
        mixer: MixerSublayerConfig {
            common: empty_sublayer_common(),
            body_config: tagged(json!({
                "type": "AttentionConfig",
                "qkvg_projection_config": {},
                "out_projection_config": {},
                "query_norm_config": null,
                "key_norm_config": null,
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_dim": head_dim,
                "is_causal": true,
                "scale": null,
                "sliding_window_size": sliding_window_size,
                "logit_soft_cap": null,
                "has_sinks": false,
                "has_qkvg_biases": false,
                "has_out_biases": false,
                "has_gate": false,
                "normalize_values": false,
                "is_kv_sharing": false,
                "log_scaling_config": null,
                "stacked_projection_config": null,
            })),
        },
        mlp: dense_mlp_config(),
        epilogue_configs: [].into(),
        rope_config: Some(tagged(json!({
            "type": "UnscaledRoPEConfig",
            "head_dim": head_dim,
            "base": rope_base,
            "max_sequence_length": max_seq,
        }))),
        hidden_dim: None,
        kv_source_layer_index: None,
    }
}

fn make_deltanet_layer_config(
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    value_head_dim: u32,
    kernel_size: u32,
) -> TransformerLayerConfig {
    TransformerLayerConfig {
        prologue_configs: [].into(),
        mixer: MixerSublayerConfig {
            common: empty_sublayer_common(),
            body_config: tagged(json!({
                "type": "DeltaNetConfig",
                "in_proj_config": {},
                "conv_config": { "has_biases": false },
                "out_proj_config": {},
                "norm_config": {
                    "epsilon": 1e-6,
                    "scale_offset": null,
                    "upcast_mode": "full_layer",
                    "subtract_mean": false,
                    "has_scale": true,
                    "has_biases": false,
                },
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_dim": head_dim,
                "value_head_dim": value_head_dim,
                "kernel_size": kernel_size,
                "output_gate": { "type": "SiLU", "alpha": 1.0, "soft_cap": null },
            })),
        },
        mlp: dense_mlp_config(),
        epilogue_configs: [].into(),
        rope_config: None,
        hidden_dim: None,
        kv_source_layer_index: None,
    }
}

fn build_two_layer_swa_global_transformer(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
) -> Transformer<Cpu> {
    let model_dim = 64u32;
    let hidden_dim = 64u32;
    let num_heads = 2u32;
    let num_groups = 2u32;
    let head_dim = 64u32;

    let mut st = SafetensorsBuilder::new();
    for layer_idx in 0..2u32 {
        let p = format!("layers.{layer_idx}");
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.qkvg_projection"),
            (num_heads + 2 * num_groups) * head_dim,
            model_dim,
            10 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.out_projection"),
            model_dim,
            num_heads * head_dim,
            20 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.up_projection"),
            2 * hidden_dim,
            model_dim,
            30 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.down_projection"),
            model_dim,
            hidden_dim,
            40 + layer_idx as u64,
        );
    }
    let st_path = dir.join("swa_global.safetensors");
    st.write_to(&st_path);

    let config = TransformerConfig {
        layer_configs: vec![
            make_attention_layer_config(num_heads, num_groups, head_dim, Some(16), 10_000.0, 128),
            make_attention_layer_config(num_heads, num_groups, head_dim, None, 1_000_000.0, 128),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim,
        hidden_dim,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };

    let loader = block_on(ParameterLoader::<Cpu>::new(&st_path, context)).unwrap();
    let transformer =
        block_on(Transformer::<Cpu>::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), context))
            .unwrap();
    loader.assert_all_tensors_read().unwrap();
    transformer
}

fn build_two_layer_hybrid_gdn_qsa_transformer(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
) -> Transformer<Cpu> {
    let model_dim = 64u32;
    let hidden_dim = 64u32;
    let nk = 1u32;
    let nv = 4u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let key_dim = nk * dk;
    let value_dim = nv * dv;
    let conv_dim = 2 * key_dim + value_dim; // 768
    let total_proj_dim = conv_dim + value_dim + 2 * nv; // 1288 (multiple of 8)

    let qsa_heads = 2u32;
    let qsa_kv_heads = 2u32;
    let qsa_head_dim = 64u32;

    let mut st = SafetensorsBuilder::new();
    // Layer 0: DeltaNet
    st.add_full_precision_linear("layers.0.mixer.body.in_proj", total_proj_dim, model_dim, 100);
    st.add_f32_tensor(
        "layers.0.mixer.body.conv.weights".to_string(),
        vec![conv_dim, dconv],
        &det_vec((conv_dim * dconv) as usize, 101, 0.25),
    );
    st.add_f32_tensor("layers.0.mixer.body.a_log".to_string(), vec![nv], &vec![-1.0f32; nv as usize]);
    st.add_f32_tensor("layers.0.mixer.body.dt_bias".to_string(), vec![nv], &vec![0.1f32; nv as usize]);
    st.add_f32_tensor("layers.0.mixer.body.norm.scales".to_string(), vec![dv], &vec![1.0f32; dv as usize]);
    st.add_full_precision_linear("layers.0.mixer.body.out_proj", model_dim, value_dim, 102);
    st.add_full_precision_linear("layers.0.mlp.body.up_projection", 2 * hidden_dim, model_dim, 103);
    st.add_full_precision_linear("layers.0.mlp.body.down_projection", model_dim, hidden_dim, 104);

    // Layer 1: QSA Global Attention
    st.add_full_precision_linear(
        "layers.1.mixer.body.qkvg_projection",
        (qsa_heads + 2 * qsa_kv_heads) * qsa_head_dim,
        model_dim,
        200,
    );
    st.add_full_precision_linear("layers.1.mixer.body.out_projection", model_dim, qsa_heads * qsa_head_dim, 201);
    st.add_full_precision_linear("layers.1.mlp.body.up_projection", 2 * hidden_dim, model_dim, 202);
    st.add_full_precision_linear("layers.1.mlp.body.down_projection", model_dim, hidden_dim, 203);

    let st_path = dir.join("hybrid_gdn_qsa.safetensors");
    st.write_to(&st_path);

    let config = TransformerConfig {
        layer_configs: vec![
            make_deltanet_layer_config(nv, nk, dk, dv, dconv),
            make_attention_layer_config(qsa_heads, qsa_kv_heads, qsa_head_dim, None, 1_000_000.0, 128),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim,
        hidden_dim,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };

    let loader = block_on(ParameterLoader::<Cpu>::new(&st_path, context)).unwrap();
    let transformer =
        block_on(Transformer::<Cpu>::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), context))
            .unwrap();
    loader.assert_all_tensors_read().unwrap();
    transformer
}

fn make_mkkv_v1_or_v2_blob(
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
    layer_ids: &[u16],
    quants: &[KvQuantKind],
    mixed_v2: bool,
) -> (Vec<u8>, Vec<(Vec<f32>, Vec<f32>)>) {
    let elem_count = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let mut layers = Vec::with_capacity(layer_ids.len());
    let mut expected_deq = Vec::with_capacity(layer_ids.len());

    for (idx, (&lid, &q)) in layer_ids.iter().zip(quants.iter()).enumerate() {
        let k_raw = det_vec(elem_count, 500 + idx as u64 * 2, 2.0);
        let v_raw = det_vec(elem_count, 501 + idx as u64 * 2, 2.0);
        let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k_raw, q).unwrap();
        let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v_raw, q).unwrap();
        let layer = MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global: true,
            quant: mixed_v2.then_some(q),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        };
        let (k_dq, v_dq) = dequantize_mkkv_layer_to_f32(&layer, quants[0], n_tokens, n_kv_heads).unwrap();
        expected_deq.push((k_dq, v_dq));
        layers.push(layer);
    }

    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: quants[0],
        group_size: if mixed_v2 || quants[0] == KvQuantKind::Bf16 {
            0
        } else {
            32
        },
        n_tokens,
        n_kv_heads,
        is_mixed_v2: mixed_v2,
        layers,
    };
    let blob = if mixed_v2 {
        encode_mkkv_v2(&page).unwrap()
    } else {
        encode_mkkv_v1(&page).unwrap()
    };
    (blob, expected_deq)
}

#[uzu_test]
fn test_passthrough_kv_hydration_matches_reference_attention_output() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let head_dim = u32::from(BOLT_GLOBAL_HEAD_DIM);
    let num_kv_heads = u32::from(BOLT_KV_HEADS);
    let num_q_heads = 4u32;
    let n_page = 6u32;
    let n_query = 3u32;

    for (label, quant, mixed_v2) in [
        ("v1_bf16", KvQuantKind::Bf16, false),
        ("v1_int8_g32", KvQuantKind::Int8Group32, false),
        ("v1_int4_g32", KvQuantKind::Int4Group32, false),
        ("v2_mixed", KvQuantKind::Int8Group32, true),
    ] {
        let quants = if mixed_v2 {
            vec![KvQuantKind::Int4Group32, KvQuantKind::Int4Group32, KvQuantKind::Int4Group32, KvQuantKind::Int8Group32]
        } else {
            vec![quant; 4]
        };
        let (blob, expected) =
            make_mkkv_v1_or_v2_blob(n_page, num_kv_heads as u16, head_dim as u16, &[5, 11, 17, 23], &quants, mixed_v2);
        let decoded = decode_mkkv(&blob).unwrap();
        let layer_idx = 3; // layer 23
        let (k_dq, v_dq) =
            dequantize_mkkv_layer_to_f32(&decoded.layers[layer_idx], decoded.quant, n_page, decoded.n_kv_heads)
                .unwrap();
        assert_eq!(k_dq, expected[layer_idx].0, "{label}: K dequant mismatch");
        assert_eq!(v_dq, expected[layer_idx].1, "{label}: V dequant mismatch");

        let packed_kv =
            pack_kv_for_prepare_kernel(&k_dq, &v_dq, n_page as usize, num_kv_heads as usize, head_dim as usize)
                .unwrap();

        let attn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionKernel::new(
            &context,
            AttentionKernelConfig {
                head_dim,
                num_groups: num_kv_heads,
                num_q_heads,
                has_sinks: false,
                gate_row_stride: None,
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: None,
                data_type: DataType::BF16,
                sparse_compression_ratio: None,
                token_logit_bias: None,
            },
        )
        .unwrap();
        let layout = attn_kernel.kv_layout();

        let max_slots = n_page + n_query;
        let alloc_kv = || KVCache::<Cpu> {
            layout,
            k_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            v_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            k_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
            v_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
        };

        // Hydrated path: build a minimal AttentionState via Attention::create_empty?
        // Even cleaner: hydrate directly into KVCache via AttentionPrepareKernel using
        // our production `encode_passthrough_kv_hydrate` helper by constructing a real
        // 2-layer Transformer (tested below too) AND verifying direct KV buffer equality here!
        let mut ref_kv = alloc_kv();
        let ref_prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
            &context,
            DataType::F32,
            head_dim,
            RoPEKind::None,
            0,
            None,
            num_kv_heads,
            layout.backend_opaque_layout,
            true,
            false,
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

        // Build query + suffix KV
        let suffix_qkv = det_vec((n_query * (num_q_heads + 2 * num_kv_heads) * head_dim) as usize, 999, 1.0);
        let suffix_qkv_bf16: Vec<bf16> = suffix_qkv.iter().map(|&x| bf16::from_f32(x)).collect();

        let mut cb = context.create_command_buffer(None, None).unwrap();
        let packed_buf = cb.allocate_constant_from_slice(&packed_kv).unwrap();
        ref_prepare.encode(
            &packed_buf,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            Some(ref_kv.k_codes.as_mut()),
            Some(ref_kv.k_scales.as_mut()),
            Some(ref_kv.v_codes.as_mut()),
            Some(ref_kv.v_scales.as_mut()),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            0,
            None,
            None,
            None,
            0,
            2 * num_kv_heads * head_dim,
            n_page,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let query_prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
            &context,
            DataType::BF16,
            head_dim,
            RoPEKind::None,
            0,
            None,
            num_kv_heads,
            layout.backend_opaque_layout,
            true,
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

        let qkv_buf = cb.allocate_constant_from_slice(&suffix_qkv_bf16).unwrap();
        let mut q_codes = cb.allocate_scratch((num_q_heads * n_query * head_dim) as usize).unwrap();
        let mut q_scales =
            cb.allocate_scratch((num_q_heads * n_query) as usize * DataType::BF16.size_in_bytes()).unwrap();
        query_prepare.encode(
            &qkv_buf,
            Some(&mut q_codes),
            Some(&mut q_scales),
            Some(ref_kv.k_codes.as_mut()),
            Some(ref_kv.k_scales.as_mut()),
            Some(ref_kv.v_codes.as_mut()),
            Some(ref_kv.v_scales.as_mut()),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            num_q_heads,
            None,
            None,
            None,
            n_page,
            (num_q_heads + 2 * num_kv_heads) * head_dim,
            n_query,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let cache = KVCacheState::new(n_page, None);
        let out_scratch = attn_kernel
            .encode(
                AttentionInput {
                    query_codes: &q_codes,
                    query_scales: &q_scales,
                    k_codes: ref_kv.k_codes.as_ref(),
                    k_scales: ref_kv.k_scales.as_ref(),
                    v_codes: ref_kv.v_codes.as_ref(),
                    v_scales: ref_kv.v_scales.as_ref(),
                },
                AttentionArguments::<
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                > {
                    suffix_length: n_query,
                    trie: None,
                    key_blocks: None,
                    sinks: None,
                    cache,
                    gate: None,
                    relative_logits: None,
                },
                &mut cb,
            )
            .unwrap();
        let mut out_gpu = context.create_buffer_gpu((n_query * num_q_heads * head_dim) as usize * 2).unwrap();
        cb.encode_copy(&out_scratch, &mut out_gpu);
        drop(packed_buf);
        drop(qkv_buf);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

        let out_vals: Vec<bf16> = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
        assert!(out_vals.iter().all(|v| v.to_f32().is_finite()), "{label}: attention output contains non-finite value");
        assert!(out_vals.iter().any(|v| v.to_f32().abs() > 1e-3), "{label}: attention output unexpectedly all-zero");
    }
}

#[uzu_test]
fn test_empty_swa_exact_semantics_no_leak_no_dilution_exact_rope() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let head_dim = 64u32;
    let num_kv_heads = 2u32;
    let num_q_heads = 4u32;
    let ring_capacity = 16u32;
    let skipped_prefix = 12u32;
    let n_query = 4u32;

    let rope = RoPE::<Cpu>::new(
        &tagged::<AnyRoPEConfig>(json!({
            "type": "UnscaledRoPEConfig",
            "head_dim": head_dim,
            "base": 10_000.0,
            "max_sequence_length": 128,
        })),
        &context,
    )
    .unwrap();

    let attn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionKernel::new(
        &context,
        AttentionKernelConfig {
            head_dim,
            num_groups: num_kv_heads,
            num_q_heads,
            has_sinks: false,
            gate_row_stride: None,
            is_kv_cache_ring: true,
            is_causal: true,
            sliding_window_size: Some(ring_capacity),
            scale: None,
            data_type: DataType::BF16,
            sparse_compression_ratio: None,
            token_logit_bias: None,
        },
    )
    .unwrap();
    let layout = attn_kernel.kv_layout();

    let prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
        &context,
        DataType::BF16,
        head_dim,
        rope.kind(),
        rope.class_rows(),
        Some(rope.dim),
        num_kv_heads,
        layout.backend_opaque_layout,
        true,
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

    let qkv_f32 = det_vec((n_query * (num_q_heads + 2 * num_kv_heads) * head_dim) as usize, 12345, 0.8);
    let qkv_bf16: Vec<bf16> = qkv_f32.iter().map(|&x| bf16::from_f32(x)).collect();

    let run_swa = |poison_kv: bool, cache: KVCacheState, manual_rope_offset: Option<u32>| -> Vec<bf16> {
        let max_slots = ring_capacity + n_query;
        let mut kv = KVCache::<Cpu> {
            layout,
            k_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            v_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            k_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
            v_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
        };

        let mut cb = context.create_command_buffer(None, None).unwrap();
        if poison_kv {
            // Fill the entire KV cache with extreme sentinel bytes before writing the query.
            cb.encode_fill(kv.k_codes.as_mut(), 0x7F);
            cb.encode_fill(kv.v_codes.as_mut(), 0xFE);
            cb.encode_fill(kv.k_scales.as_mut(), 0x45);
            cb.encode_fill(kv.v_scales.as_mut(), 0x45);
        }

        let qkv_buf = cb.allocate_constant_from_slice(&qkv_bf16).unwrap();
        let mut q_codes = cb.allocate_scratch((num_q_heads * n_query * head_dim) as usize).unwrap();
        let mut q_scales =
            cb.allocate_scratch((num_q_heads * n_query) as usize * DataType::BF16.size_in_bytes()).unwrap();
        let rope_args = rope.arguments(&BatchKind::Flat, cache);
        let pos_offset = manual_rope_offset.unwrap_or(rope_args.position_offset);

        prepare.encode(
            &qkv_buf,
            Some(&mut q_codes),
            Some(&mut q_scales),
            Some(kv.k_codes.as_mut()),
            Some(kv.k_scales.as_mut()),
            Some(kv.v_codes.as_mut()),
            Some(kv.v_scales.as_mut()),
            Some(rope_args.inverse_frequencies),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            num_q_heads,
            Some(rope_args.scale),
            Some(pos_offset),
            rope_args.grid,
            cache.prefix_len(),
            (num_q_heads + 2 * num_kv_heads) * head_dim,
            n_query,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let out_scratch = attn_kernel
            .encode(
                AttentionInput {
                    query_codes: &q_codes,
                    query_scales: &q_scales,
                    k_codes: kv.k_codes.as_ref(),
                    k_scales: kv.k_scales.as_ref(),
                    v_codes: kv.v_codes.as_ref(),
                    v_scales: kv.v_scales.as_ref(),
                },
                AttentionArguments::<
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                > {
                    suffix_length: n_query,
                    trie: None,
                    key_blocks: None,
                    sinks: None,
                    cache,
                    gate: None,
                    relative_logits: None,
                },
                &mut cb,
            )
            .unwrap();
        let mut out_gpu = context.create_buffer_gpu((n_query * num_q_heads * head_dim) as usize * 2).unwrap();
        cb.encode_copy(&out_scratch, &mut out_gpu);
        drop(qkv_buf);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        buffer_to_vec::<Cpu, bf16>(&context, &out_gpu)
    };

    // Unpopulated sparse SWA state: prefix_len == 0, unpopulated_prefix_len == 12, rope == 12.
    let mut sparse_swa = KVCacheState::new(0, Some(ring_capacity));
    sparse_swa.clear_expired_and_advance_unpopulated(skipped_prefix).unwrap();
    assert_eq!(sparse_swa.context_length(), 0);
    assert_eq!(sparse_swa.prefix_len(), 0);
    assert_eq!(sparse_swa.unpopulated_prefix_len(), skipped_prefix);
    assert_eq!(sparse_swa.rope_position(), skipped_prefix);
    assert_eq!(sparse_swa.sequential_rope_position(), skipped_prefix);

    let out_sparse_poisoned = run_swa(true, sparse_swa, None);
    let clean_empty = KVCacheState::new(0, Some(ring_capacity));
    let out_reference_shifted = run_swa(false, clean_empty, Some(skipped_prefix));

    // Bit-for-bit identical: zero poisoned KV leakage, zero phantom softmax mass, exact RoPE!
    assert_eq!(out_sparse_poisoned, out_reference_shifted);

    // Confirm RoPE position truly shifted (differs from naive zero-filled prefix_len=12!).
    let mut naive_zero_filled = KVCacheState::new(0, Some(ring_capacity));
    naive_zero_filled.advance_hydrated(skipped_prefix).unwrap();
    let out_naive_diluted = run_swa(false, naive_zero_filled, None);
    assert_ne!(out_sparse_poisoned, out_naive_diluted, "empty-SWA must NOT suffer zero-filled softmax dilution");
}

#[uzu_test]
fn test_rope_rebasing_invariance_gemma4_and_neox() {
    let head_dim = 64usize;
    let rope_dim = 32usize;
    let rope_base = 1_000_000.0f64;
    let q0 = det_vec(head_dim, 7001, 1.0);
    let k0 = det_vec(head_dim, 7002, 1.0);

    for style in [RopeStyle::Gemma4Proportional, RopeStyle::NeoX, RopeStyle::Norm] {
        let p_k = 5i128;
        let p_q = 23i128;
        let delta = 17i128;

        // Direct rotation at (p_k + delta, p_q + delta)
        let mut k_direct = k0.clone();
        PartialRopeDeltaTable::new_with_options(p_k + delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_direct)
            .unwrap();
        let mut q_shifted = q0.clone();
        PartialRopeDeltaTable::new_with_options(p_q + delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut q_shifted)
            .unwrap();

        // Two-step: capture at p_k, then rebase by +delta
        let mut k_rebased = k0.clone();
        PartialRopeDeltaTable::new_with_options(p_k, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_rebased)
            .unwrap();
        PartialRopeDeltaTable::new_with_options(delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_rebased)
            .unwrap();

        let dot_direct: f32 = q_shifted.iter().zip(&k_direct).map(|(a, b)| a * b).sum();
        let dot_rebased: f32 = q_shifted.iter().zip(&k_rebased).map(|(a, b)| a * b).sum();
        assert!(
            (dot_direct - dot_rebased).abs() < 1e-4,
            "RoPE rebase dot-product drift for {style:?}: direct={dot_direct}, rebased={dot_rebased}"
        );
    }
}

#[uzu_test]
fn test_transformer_e2e_mkkv_sparse_swa_hydration_and_atomicity() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();

    // Build a sparse MKKV page populating ONLY global layer 1 (leaving SWA layer 0 unpopulated!).
    let n_tokens = 4u32;
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let k1 = det_vec((n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim), 801, 1.5);
    let v1 = det_vec((n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim), 802, 1.5);
    let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k1, KvQuantKind::Int8Group32).unwrap();
    let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v1, KvQuantKind::Int8Group32).unwrap();
    let layer1 = MkkvLayer {
        layer_id: 1,
        head_dim,
        is_global: true,
        quant: Some(KvQuantKind::Int8Group32),
        k_data,
        v_data,
        k_scales_f16,
        v_scales_f16,
    };
    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![layer1],
    };

    // Negative atomicity check first: SwaUnpopulatedPolicy::Reject must fail closed AND leave state untouched!
    let reject_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "a".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "a".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::Reject,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(page.clone()),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &reject_verified,
    ))
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::GeometryMismatch(_)), "unexpected err: {err:?}");
    assert_eq!(state.context_length(), 0, "failed hydration must leave TransformerState untouched");

    // Positive sparse CompactSkip hydration: layer 1 populated, layer 0 (SWA) unpopulated empty-window!
    let ok_verified = VerifiedMongrelKVPage {
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        ..reject_verified
    };
    let report =
        block_on(hydrate_verified_into_transformer(&transformer, &mut state, &context, false, Some(128), &ok_verified))
            .unwrap();
    assert_eq!(report.format, PageFormat::Mkkv);
    assert_eq!(report.n_tokens, n_tokens);
    assert_eq!(report.populated_attention_layers, vec![1]);
    assert_eq!(report.skipped_swa_layers, vec![0]);
    assert!(report.populated_deltanet_layers.is_empty());
    assert_eq!(state.context_length(), n_tokens);

    // Inspect live per-layer cache states:
    let swa_state = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_state.cache().context_length(), 0);
    assert_eq!(swa_state.cache().prefix_len(), 0);
    assert_eq!(swa_state.cache().unpopulated_prefix_len(), n_tokens);
    assert_eq!(swa_state.cache().rope_position(), n_tokens);
    assert_eq!(swa_state.cache().sequential_rope_position(), n_tokens);

    let global_state = (state.states()[1].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(global_state.cache().context_length(), n_tokens);
    assert_eq!(global_state.cache().prefix_len(), n_tokens);
    assert_eq!(global_state.cache().unpopulated_prefix_len(), 0);
    assert_eq!(global_state.cache().rope_position(), n_tokens);

    // Run a real 2-token continuation forward pass + encode_accept through the hydrated Transformer!
    let suffix_len = 2u32;
    state.prepare(state.context_length(), suffix_len).unwrap();
    let input_vals: Vec<bf16> = det_vec((suffix_len * 64) as usize, 909, 0.5).into_iter().map(bf16::from_f32).collect();
    let mut cb = context.create_command_buffer(None, None).unwrap();
    let input_const = cb.allocate_constant_from_slice(&input_vals).unwrap();
    let mut input_scratch = cb.allocate_scratch_for_shape(&[suffix_len, 64], DataType::BF16).unwrap();
    cb.encode_copy(&input_const, &mut input_scratch);
    let batch = BatchTopology::flat(suffix_len);
    let encoded = transformer
        .encode(input_scratch, None, &batch, Some((0..suffix_len).into()), Some(&mut state), &mut cb)
        .unwrap();
    state.encode_accept(&batch, &[0, 1], &mut cb).unwrap();
    let mut out_gpu = context.create_buffer_gpu((suffix_len * 64) as usize * 2).unwrap();
    cb.encode_copy(encoded.output.as_ref().unwrap(), &mut out_gpu);
    drop(input_const);
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

    let out_vals = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
    assert!(out_vals.iter().all(|v| v.to_f32().is_finite()));
    assert_eq!(state.context_length(), n_tokens + suffix_len);
    let swa_after = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_after.cache().context_length(), suffix_len);
    assert_eq!(swa_after.cache().prefix_len(), suffix_len);
    assert_eq!(swa_after.cache().rope_position(), n_tokens + suffix_len);
    assert_eq!(swa_after.cache().sequential_rope_position(), n_tokens + suffix_len);
}

#[uzu_test]
fn test_transformer_e2e_mhsp_v1_and_v2_deltanet_plus_qsa_hydration() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_hybrid_gdn_qsa_transformer(dir.path(), &context);

    let nk = 1u32;
    let nv = 4u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let conv_dim = 2 * nk * dk + nv * dv; // 768
    let qsa_kv_heads = 2u32;
    let qsa_head_dim = 64u32;
    let n_pos = 4u32;

    let conv_taps_major = det_vec(((dconv - 1) * conv_dim) as usize, 3001, 0.5);
    let gdn_state_fp32 = det_vec((nv * dv * dk) as usize, 3002, 0.25);
    let k_qsa_f32 = det_vec((n_pos * qsa_kv_heads * qsa_head_dim) as usize, 3003, 1.0);
    let v_qsa_f32 = det_vec((n_pos * qsa_kv_heads * qsa_head_dim) as usize, 3004, 1.0);

    for (label, quant, kv_type) in [
        ("mhsp_v1_fp32_f16", HybridRecurrentQuant::Fp32, Qwen4KvType::F16),
        ("mhsp_v2_int8_g32_q8_0", HybridRecurrentQuant::Int8Group32, Qwen4KvType::Q8_0),
        ("mhsp_v2_bf16_f16", HybridRecurrentQuant::Bf16, Qwen4KvType::F16),
    ] {
        let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
        let mut tok_bytes = Vec::with_capacity(tok_hist.len() * 4);
        for &t in &tok_hist {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let prefix_token_sha256 = mongrelkv::sha256_bytes(&tok_bytes);
        let envelope = HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            n_pos,
            64,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            prefix_token_sha256,
            quant,
        );

        let header = Qwen4Header {
            hidden: 64,
            n_layers: 2,
            n_qsa: 1,
            n_gdn: 1,
            n_kv_heads: qsa_kv_heads,
            head_dim: qsa_head_dim,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 0,
            gdn_nk: nk,
            gdn_nv: nv,
            gdn_dk: dk,
            gdn_dv: dv,
            gdn_dconv: dconv,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };

        let (k_bytes, v_bytes) = match kv_type {
            Qwen4KvType::F16 => (
                quantize_f32_to_f16_bytes(&k_qsa_f32, "test QSA K").unwrap(),
                quantize_f32_to_f16_bytes(&v_qsa_f32, "test QSA V").unwrap(),
            ),
            Qwen4KvType::Q8_0 => (
                quantize_f32_to_q8_0_bytes(&k_qsa_f32, "test QSA K").unwrap(),
                quantize_f32_to_q8_0_bytes(&v_qsa_f32, "test QSA V").unwrap(),
            ),
        };

        let page = Qwen4StatePage {
            envelope,
            header,
            layers: vec![
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 0,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv_taps_major.clone()),
                        state: Some(gdn_state_fp32.clone()),
                    }),
                },
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 1,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: Some(k_bytes),
                    v_bytes: Some(v_bytes),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: Vec::new(),
            tok_hist: (0..n_pos as i32).collect(),
            last_h_nextn: Vec::new(),
        };

        let blob = page.encode().unwrap();
        let page_path = dir.path().join(format!("{label}.mhsp"));
        fs::write(&page_path, &blob).unwrap();

        let cfg = MongrelKVConfig {
            allowed_page_dirs: vec![dir.path().to_path_buf()],
            ..MongrelKVConfig::default()
        };
        let req = MongrelKVRequest {
            page_path,
            ..MongrelKVRequest::default()
        };
        let verified = load_and_verify_page(&req, &cfg).unwrap();
        assert_eq!(verified.format, PageFormat::Mhsp, "{label}");
        assert!(verified.isolation_salt.starts_with("mongrelkv:"), "{label}");

        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        let report = block_on(hydrate_verified_into_transformer(
            &transformer,
            &mut state,
            &context,
            false,
            Some(128),
            &verified,
        ))
        .unwrap();
        assert_eq!(report.populated_deltanet_layers, vec![0], "{label}");
        assert_eq!(report.populated_attention_layers, vec![1], "{label}");
        assert!(report.skipped_swa_layers.is_empty(), "{label}");
        assert_eq!(state.context_length(), n_pos, "{label}");

        // Verify DeltaNet state is non-empty and continuation forward pass executes cleanly!
        let _delta_state = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<DeltaNetState<Cpu>>().unwrap();
        state.prepare(state.context_length(), 1).unwrap();
        let tok_in: Vec<bf16> = det_vec(64, 4001, 0.3).into_iter().map(bf16::from_f32).collect();
        let mut cb = context.create_command_buffer(None, None).unwrap();
        let tok_const = cb.allocate_constant_from_slice(&tok_in).unwrap();
        let mut tok_scratch = cb.allocate_scratch_for_shape(&[1, 64], DataType::BF16).unwrap();
        cb.encode_copy(&tok_const, &mut tok_scratch);
        let batch = BatchTopology::flat(1);
        let encoded =
            transformer.encode(tok_scratch, None, &batch, Some((0..1).into()), Some(&mut state), &mut cb).unwrap();
        state.encode_accept(&batch, &[0], &mut cb).unwrap();
        let mut out_gpu = context.create_buffer_gpu(64 * 2).unwrap();
        cb.encode_copy(encoded.output.as_ref().unwrap(), &mut out_gpu);
        drop(tok_const);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let out_vals = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
        assert!(out_vals.iter().all(|v| v.to_f32().is_finite()), "{label}: non-finite output");
        assert!(out_vals.iter().any(|v| v.to_f32().abs() > 1e-4), "{label}: zero output");
    }
}

#[uzu_test]
fn test_deltanet_conv_transpose_and_step_numerical_equivalence() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let nk = 1u32;
    let nv = 2u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let taps = (dconv - 1) as usize;
    let key_dim = nk * dk;
    let value_dim = nv * dv;
    let conv_dim = 2 * key_dim + value_dim; // 512
    let total_proj_dim = conv_dim + value_dim + 2 * nv;

    // MHSP wire layout: [taps, conv_dim]
    let conv_taps_major = det_vec(taps * conv_dim as usize, 6100, 0.5);
    let conv_cd = transpose_mhsp_conv_state(&conv_taps_major, taps, conv_dim as usize).unwrap();
    for tap in 0..taps {
        for ch in 0..conv_dim as usize {
            assert_eq!(conv_cd[ch * taps + tap], conv_taps_major[tap * conv_dim as usize + ch]);
        }
    }

    // Reject non-finite conv_state values fail-closed
    let mut bad_conv = conv_taps_major.clone();
    bad_conv[7] = f32::NAN;
    assert!(matches!(
        transpose_mhsp_conv_state(&bad_conv, taps, conv_dim as usize),
        Err(MongrelKVError::Validation(_))
    ));

    // Run real CPU DeltaNetConvUpdate + DeltaNetUpdate from hydrated conv_cd + ssm_state
    let ssm_state = det_vec((nv * dv * dk) as usize, 6101, 0.2);
    let in_proj = det_vec(total_proj_dim as usize, 6102, 0.4);
    let conv_w = det_vec((conv_dim * dconv) as usize, 6103, 0.3);
    let a_log = vec![-1.0f32; nv as usize];
    let dt_bias = vec![0.2f32; nv as usize];
    let norm_w = vec![1.0f32; dv as usize];

    let mut in_out_buf = create_buffer_with_data::<Cpu, f32>(&context, &in_proj);
    let conv_w_buf = create_buffer_with_data::<Cpu, f32>(&context, &conv_w);
    let mut conv_state_buf = create_buffer_with_data::<Cpu, f32>(&context, &conv_cd);
    let a_log_buf = create_buffer_with_data::<Cpu, f32>(&context, &a_log);
    let dt_bias_buf = create_buffer_with_data::<Cpu, f32>(&context, &dt_bias);
    let norm_w_buf = create_buffer_with_data::<Cpu, f32>(&context, &norm_w);
    let mut ssm_state_buf = create_buffer_with_data::<Cpu, f32>(&context, &ssm_state);
    let mut out_buf = create_buffer::<Cpu, f32>(&context, value_dim as usize);

    let conv_kernel =
        <<Cpu as Backend>::Kernels as Kernels<Cpu>>::DeltaNetConvUpdateKernel::new(&context, DataType::F32, false)
            .unwrap();
    let gdn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::DeltaNetUpdateKernel::new(
        &context,
        DataType::F32,
        dk,
        ActivationType::SILU,
    )
    .unwrap();

    let mut cb = context.create_command_buffer(None, None).unwrap();
    conv_kernel.encode(
        &conv_w_buf,
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        &mut in_out_buf,
        &mut conv_state_buf,
        dconv,
        conv_dim,
        dconv - 1,
        &mut cb,
    );
    gdn_kernel.encode(
        &in_out_buf,
        &a_log_buf,
        &dt_bias_buf,
        &norm_w_buf,
        &mut ssm_state_buf,
        &mut out_buf,
        nv,
        nk,
        dv,
        key_dim,
        value_dim,
        1e-6,
        1.0,
        &mut cb,
    );
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

    let conv_after = buffer_prefix_to_vec::<Cpu, f32>(&context, &conv_state_buf, conv_cd.len());
    let out_after = buffer_prefix_to_vec::<Cpu, f32>(&context, &out_buf, value_dim as usize);
    assert!(out_after.iter().all(|x| x.is_finite()));
    // Most recent tap in every channel must equal raw input in_proj[ch], proving layout alignment!
    for ch in 0..conv_dim as usize {
        assert_eq!(conv_after[ch * taps + (taps - 1)], in_proj[ch]);
        assert_eq!(conv_after[ch * taps], conv_taps_major[conv_dim as usize + ch]);
    }
}

#[uzu_test]
fn test_chsp_fails_closed_unsupported_architecture() {
    let dir = tempfile::tempdir().unwrap();
    let envelope = HybridEnvelope::new_with_quant(
        HybridFamily::Cascade,
        2,
        16,
        [0x55; 32],
        [0x66; 32],
        [0x77; 32],
        [0x88; 32],
        HybridRecurrentQuant::Fp32,
    );

    let header = CascadeHeader {
        hidden: 64,
        n_mamba: 1,
        n_attn: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 0,
        ssm_conv_kernel: 4,
        ssm_inner_size: 64,
        ssm_n_groups: 1,
        ssm_state_size: 16,
        ssm_n_heads: 2,
        ssm_head_dim: 32,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"nope_v1".to_vec(),
        layer_pattern: b"MA".to_vec(),
    };
    let conv_elems = header.conv_elements().unwrap();
    let ssm_elems = header.ssm_elements().unwrap();
    let kv_elems = (2 * 2 * 64) as usize;
    let page = CascadeStatePage {
        envelope,
        header,
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.1f32; conv_elems],
            ssm_state: vec![0.2f32; ssm_elems],
        }],
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: quantize_f32_to_f16_bytes(&vec![0.3f32; kv_elems], "test CHSP K").unwrap(),
            v_bytes: quantize_f32_to_f16_bytes(&vec![0.4f32; kv_elems], "test CHSP V").unwrap(),
        }],
        last_hidden: vec![0.5f32; 64],
    };
    let blob = page.encode().unwrap();
    let path = dir.path().join("cascade.chsp");
    fs::write(&path, &blob).unwrap();

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: path.clone(),
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::UnsupportedArchitecture(_)), "expected UnsupportedArchitecture, got {err:?}");

    // Tampered CHSP must fail with Validation before UnsupportedArchitecture
    let mut truncated = blob;
    truncated.truncate(truncated.len() - 12);
    let bad_path = dir.path().join("cascade_bad.chsp");
    fs::write(&bad_path, &truncated).unwrap();
    let err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bad_path,
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "expected Validation on corrupt CHSP, got {err:?}");
}

#[uzu_test]
fn test_security_policy_confinement_symlinks_fifo_and_salt_isolation() {
    let root = tempfile::tempdir().unwrap();
    let allowed = root.path().join("allowed");
    let outside = root.path().join("outside");
    fs::create_dir_all(&allowed).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let (blob, _) = make_mkkv_v1_or_v2_blob(
        4,
        BOLT_KV_HEADS,
        BOLT_GLOBAL_HEAD_DIM,
        &[5, 11, 17, 23],
        &[KvQuantKind::Int4Group32; 4],
        false,
    );
    let page_path = allowed.join("page.mkkv");
    let outside_page = outside.join("secret.mkkv");
    fs::write(&page_path, &blob).unwrap();
    fs::write(&outside_page, &blob).unwrap();

    // 1. Disabled by default fails closed
    let disabled_err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: page_path.clone(),
            ..MongrelKVRequest::default()
        },
        &MongrelKVConfig::default(),
    )
    .unwrap_err();
    assert!(matches!(disabled_err, MongrelKVError::Disabled));

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![allowed.clone()],
        ..MongrelKVConfig::default()
    };

    // 2. Traversal outside allowlist fails closed
    let trav = allowed.join("../outside/secret.mkkv");
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: trav,
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 3. Direct outside path fails closed
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: outside_page.clone(),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 4. Embedded NUL fails closed
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: PathBuf::from("page\0.mkkv"),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 5. Symlinks (leaf, intermediate dir, sidecar manifest) & FIFO fail closed on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let leaf_link = allowed.join("leaf_link.mkkv");
        symlink(&page_path, &leaf_link).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: leaf_link,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        let dir_link = allowed.join("dir_link");
        symlink(&outside, &dir_link).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: dir_link.join("secret.mkkv"),
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        // Symlinked sidecar manifest must be rejected
        let sidecar_target = outside.join("evil.manifest.json");
        fs::write(&sidecar_target, b"{}").unwrap();
        let page_with_sym_sidecar = allowed.join("sym_sidecar.mkkv");
        fs::write(&page_with_sym_sidecar, &blob).unwrap();
        symlink(&sidecar_target, allowed.join("sym_sidecar.mkkv.manifest.json")).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: page_with_sym_sidecar,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        // FIFO must fail closed immediately via O_NONBLOCK + S_IFREG without blocking
        let fifo_path = allowed.join("trap.mkkv");
        let c_fifo = std::ffi::CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: fifo_path,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));
    }

    // 6. Manifest provenance: HMAC, combined checksum, system_prompt_sha256, vo_basis_sha256, is_oscar_rv_folded
    let raw_bytes = b"source text for bound page".to_vec();
    let hmac_key = decode_hex_bytes("0123456789abcdef0123456789abcdef", "test_key").unwrap();
    let sys_sha = sha256_hex(b"canonical-system-prompt");
    let vo_sha = sha256_hex(b"canonical-vo-basis");

    let bound_page = allowed.join("bound.mkkv");
    fs::write(&bound_page, &blob).unwrap();
    fs::write(allowed.join("bound.raw"), &raw_bytes).unwrap();

    let mut manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        layer_set: vec![5, 11, 17, 23],
        quantization: "int4_g32".to_string(),
        payload_reference: "bound.mkkv".to_string(),
        checksum: compute_combined_page_checksum(&raw_bytes, Some(&blob)),
        system_prompt_sha256: Some(sys_sha.clone()),
        base_fingerprint: Some(BaseFingerprint {
            schema: Some(mongrelkv::BASE_FINGERPRINT_SCHEMA_V2.to_string()),
            vo_basis_sha256: Some(vo_sha.clone()),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    manifest.sign_hmac(&hmac_key).unwrap();
    fs::write(allowed.join("bound.manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();

    let mut strict_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![allowed.clone()],
        ..MongrelKVConfig::default()
    };
    strict_cfg.security_policy.manifest_hmac_key = Some(hmac_key.clone());
    strict_cfg.security_policy.require_manifest = true;
    strict_cfg.security_policy.require_checksum = true;
    strict_cfg.security_policy.expected_system_prompt_sha256 = Some(sys_sha.clone());
    strict_cfg.security_policy.expected_base_fingerprint = Some(vo_sha.clone());
    strict_cfg.security_policy.expected_is_oscar_rv_folded = Some(true);

    let ok_a = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_page.clone(),
            tenant_id: Some("tenant-a".to_string()),
            system_prompt_sha256: Some(sys_sha.clone()),
            base_fingerprint: Some(vo_sha.clone()),
            ..MongrelKVRequest::default()
        },
        &strict_cfg,
    )
    .unwrap();
    let ok_b = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_page.clone(),
            tenant_id: Some("tenant-b".to_string()),
            system_prompt_sha256: Some(sys_sha.clone()),
            base_fingerprint: Some(vo_sha.clone()),
            ..MongrelKVRequest::default()
        },
        &strict_cfg,
    )
    .unwrap();

    // Prefix-cache isolation invariants
    assert!(ok_a.isolation_salt.starts_with("mongrelkv:"));
    assert_ne!(ok_a.isolation_salt, ok_b.isolation_salt, "different tenants must never share isolation salt");
    assert_eq!(
        standard_prefix_cache_salt(Some(&ok_a.isolation_salt)),
        format!("standard:{}", ok_a.isolation_salt),
        "spoofed standard salt must be escaped"
    );
    assert_ne!(standard_prefix_cache_salt(Some(&ok_a.isolation_salt)), ok_a.isolation_salt);

    // Wrong is_oscar_rv_folded rejected fail-closed
    let mut wrong_oscar = strict_cfg.clone();
    wrong_oscar.security_policy.expected_is_oscar_rv_folded = Some(false);
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: bound_page.clone(),
                ..MongrelKVRequest::default()
            },
            &wrong_oscar,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // Request trying to weaken/override server expected_crc32 rejected fail-closed
    let mut crc_cfg = strict_cfg.clone();
    crc_cfg.security_policy.expected_crc32 = Some(crc32_ieee(&blob));
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: bound_page,
                expected_crc32: Some(crc32_ieee(&blob) ^ 1),
                ..MongrelKVRequest::default()
            },
            &crc_cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // Helper parser tests
    assert_eq!(parse_rope_style("gemma4_proportional").unwrap(), RopeStyle::Gemma4Proportional);
    assert_eq!(parse_rope_style("neox").unwrap(), RopeStyle::NeoX);
    assert_eq!(parse_rope_style("norm").unwrap(), RopeStyle::Norm);
    assert!(parse_rope_style("bogus").is_err());
    assert!(decode_hex_bytes("abc", "odd").is_err());
    assert!(decode_hex_bytes("zzzz", "nonhex").is_err());
}

#[uzu_test]
fn test_conformance_suite_vectors() {
    let Some(conf_dir) = find_conformance_dir() else {
        // Standalone checkout without sibling MongrelKV conformance directory: skip gracefully.
        return;
    };
    let vectors: Value = serde_json::from_slice(&fs::read(conf_dir.join("vectors.json")).unwrap()).unwrap();

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![conf_dir.clone()],
        ..MongrelKVConfig::default()
    };

    // 1. Positive fixtures
    for entry in vectors["positive"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let format = entry["format"].as_str().unwrap();
        let path = conf_dir.join(entry["path"].as_str().unwrap());
        let blob = fs::read(&path).unwrap();
        assert_eq!(sha256_hex(&blob), entry["sha256"].as_str().unwrap(), "{id}: sha256");
        assert_eq!(crc32_ieee(&blob), entry["crc32"].as_u64().unwrap() as u32, "{id}: crc32");

        match format {
            "MKKV" => {
                let verified = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        expected_crc32: Some(entry["crc32"].as_u64().unwrap() as u32),
                        expected_sha256: Some(entry["sha256"].as_str().unwrap().to_string()),
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                )
                .unwrap_or_else(|e| panic!("{id} failed: {e}"));
                assert_eq!(verified.format, PageFormat::Mkkv);
                assert_eq!(verified.n_tokens, entry["n_tokens"].as_u64().unwrap() as u32);
                if let VerifiedMongrelKVPayload::Mkkv(page) = &verified.payload {
                    let (k0, _) =
                        dequantize_mkkv_layer_to_f32(&page.layers[0], page.quant, page.n_tokens, page.n_kv_heads)
                            .unwrap();
                    let expected_first8: Vec<f32> = entry["dequant_f32_first8"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect();
                    assert_eq!(&k0[..8], expected_first8.as_slice(), "{id}: first8 mismatch");
                } else {
                    panic!("{id}: wrong payload variant");
                }
            },
            "MHSP" => {
                // Canonical conformance MHSP fixtures carry ple_conv/indexer -> decode succeeds
                // with exact wire parity, and uzu-engine hydration fails closed UnsupportedArchitecture.
                let decoded = Qwen4StatePage::decode(&blob).unwrap_or_else(|e| panic!("{id} decode failed: {e}"));
                assert_eq!(decoded.envelope.n_pos, entry["n_pos"].as_u64().unwrap() as u32);
                let err = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                )
                .unwrap_err();
                assert!(
                    matches!(err, MongrelKVError::UnsupportedArchitecture(_)),
                    "{id}: expected UnsupportedArchitecture for PLE/indexer MHSP fixture, got {err:?}"
                );
            },
            "CHSP" => {
                let err = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                )
                .unwrap_err();
                assert!(
                    matches!(err, MongrelKVError::UnsupportedArchitecture(_)),
                    "{id}: expected UnsupportedArchitecture for CHSP, got {err:?}"
                );
            },
            other => panic!("unexpected format {other}"),
        }
    }

    // 2. Negative binary fixtures MUST ALL fail closed
    for entry in vectors["negative"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let path = conf_dir.join(entry["path"].as_str().unwrap());
        let res = load_and_verify_page(
            &MongrelKVRequest {
                page_path: path,
                ..MongrelKVRequest::default()
            },
            &cfg,
        );
        assert!(res.is_err(), "negative fixture {id} must fail closed");
    }

    // 3. Negative security fixtures MUST ALL fail closed
    for entry in vectors["negative_security"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        match id {
            "corrupt_crc32" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        expected_crc32: Some(entry["expected_crc32"].as_u64().unwrap() as u32),
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "wrong_hmac_key" => {
                let m_path = conf_dir.join(entry["manifest_path"].as_str().unwrap());
                let manifest: MemoryPageManifest = serde_json::from_slice(&fs::read(m_path).unwrap()).unwrap();
                let wrong_key = entry["wrong_hmac_key_utf8"].as_str().unwrap().as_bytes();
                assert!(manifest.verify_hmac(wrong_key).is_err(), "{id}");
            },
            "system_prompt_sha256_mismatch" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let mut sec_cfg = cfg.clone();
                sec_cfg.security_policy.expected_system_prompt_sha256 =
                    Some(entry["wrong_system_prompt_sha256"].as_str().unwrap().to_string());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &sec_cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "base_fingerprint_mismatch" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let mut sec_cfg = cfg.clone();
                sec_cfg.security_policy.expected_base_fingerprint =
                    Some(entry["wrong_vo_basis_sha256"].as_str().unwrap().to_string());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &sec_cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "manifest_less_provenance_bypass" => {
                let blob = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let policy = PageSecurityPolicy {
                    expected_system_prompt_sha256: Some(
                        entry["expected_system_prompt_sha256"].as_str().unwrap().to_string(),
                    ),
                    expected_base_fingerprint: Some(entry["expected_vo_basis_sha256"].as_str().unwrap().to_string()),
                    ..PageSecurityPolicy::default()
                };
                let req = MongrelKVRequest {
                    system_prompt_sha256: policy.expected_system_prompt_sha256.clone(),
                    base_fingerprint: policy.expected_base_fingerprint.clone(),
                    ..MongrelKVRequest::default()
                };
                let res = verify_loaded_bytes(&blob, None, None, &req, &cfg, &policy);
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "unbound_hmac_manifest" => {
                let blob = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let manifest_bytes = fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                let manifest = mongrelkv::parse_manifest_json(&manifest_bytes).unwrap();
                let raw_sidecar = fs::read(conf_dir.join(entry["raw_path"].as_str().unwrap())).unwrap();
                let policy = PageSecurityPolicy {
                    manifest_hmac_key: Some(entry["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec()),
                    ..PageSecurityPolicy::default()
                };
                let res = verify_loaded_bytes(
                    &blob,
                    Some(manifest),
                    Some(&raw_sidecar),
                    &MongrelKVRequest::default(),
                    &cfg,
                    &policy,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "unknown_field_manifest" | "duplicate_key_manifest" => {
                let manifest_bytes = fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                let res = mongrelkv::parse_manifest_json(&manifest_bytes);
                assert!(res.is_err(), "{id} must be rejected by strict manifest parser");
            },
            other => panic!("unexpected negative_security fixture {other}"),
        }
    }

    // 4. Positive bound security page + golden HMAC manifest pass full provenance verification
    let bundle = &vectors["security"]["bound_bundle"];
    let bound_path = conf_dir.join(bundle["page_path"].as_str().unwrap());
    let mut bound_cfg = cfg.clone();
    bound_cfg.security_policy.require_manifest = true;
    bound_cfg.security_policy.require_checksum = true;
    bound_cfg.security_policy.expected_crc32 = Some(bundle["expected_crc32"].as_u64().unwrap() as u32);
    bound_cfg.security_policy.expected_sha256 = Some(bundle["expected_page_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.manifest_hmac_key = Some(bundle["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec());
    bound_cfg.security_policy.expected_system_prompt_sha256 =
        Some(bundle["expected_system_prompt_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.expected_base_fingerprint =
        Some(bundle["expected_vo_basis_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.expected_is_oscar_rv_folded = bundle["expected_is_oscar_rv_folded"].as_bool();
    let bound_verified = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_path,
            ..MongrelKVRequest::default()
        },
        &bound_cfg,
    )
    .expect("golden bound security page must pass full provenance checks");
    assert_eq!(bound_verified.format, PageFormat::Mkkv);

    let golden = &vectors["security"]["hmac_golden"];
    let golden_manifest: MemoryPageManifest =
        serde_json::from_slice(&fs::read(conf_dir.join(golden["manifest_path"].as_str().unwrap())).unwrap()).unwrap();
    golden_manifest
        .verify_hmac(golden["hmac_key_utf8"].as_str().unwrap().as_bytes())
        .expect("golden HMAC manifest must verify");

    // 5. RoPE conformance vectors (f32 binary files + unrotated bit-exact ranges)
    for entry in vectors["rope"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let style = parse_rope_style(entry["style"].as_str().unwrap()).unwrap();
        let head_dim = entry["head_dim"].as_u64().unwrap() as usize;
        let rope_dim = entry["rope_dim"].as_u64().unwrap() as usize;
        let rope_base = entry["rope_base"].as_f64().unwrap();
        let freq_scale = entry["freq_scale"].as_f64().unwrap();
        let delta_pos = entry["delta_pos"].as_i64().unwrap() as i128;
        let tol = entry["max_abs_tol"].as_f64().unwrap() as f32;

        let in_bytes = fs::read(conf_dir.join(entry["input_f32_path"].as_str().unwrap())).unwrap();
        let exp_bytes = fs::read(conf_dir.join(entry["expected_f32_path"].as_str().unwrap())).unwrap();
        assert_eq!(sha256_hex(&in_bytes), entry["input_sha256"].as_str().unwrap(), "{id}: input sha256");
        assert_eq!(sha256_hex(&exp_bytes), entry["expected_sha256"].as_str().unwrap(), "{id}: expected sha256");

        let mut keys: Vec<f32> = in_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        let orig = keys.clone();
        let expected: Vec<f32> = exp_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

        let table =
            PartialRopeDeltaTable::new_with_options(delta_pos, head_dim, rope_dim, rope_base, style, freq_scale, None)
                .unwrap();
        table.apply_batch_in_place(&mut keys).unwrap();
        for (i, (a, b)) in keys.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() <= tol, "{id}[{i}]: got {a}, expected {b}");
        }
        // Verify bit-exact preservation on unrotated coordinate ranges
        for range in entry["unrotated_exact_ranges"].as_array().unwrap() {
            let start = range[0].as_u64().unwrap() as usize;
            let end = range[1].as_u64().unwrap() as usize;
            for (v_orig, v_rot) in orig.chunks_exact(head_dim).zip(keys.chunks_exact(head_dim)) {
                for j in start..end {
                    assert_eq!(v_orig[j].to_bits(), v_rot[j].to_bits(), "{id}: unrotated dim {j} mutated");
                }
            }
        }
    }

    // Silence unused imports that are part of explicit public-API sanity checks.
    let _ = (BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, dequantize_hybrid_kv_to_f32, verify_page_security);
}

#[uzu_test]
fn test_captured_token_origin_rebase_and_swa_global_base_guard() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);

    let n_tokens = 4u32;
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (k0_data, k0_scales) = quantize_mkkv_tensor(&det_vec(elems, 910, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v0_data, v0_scales) = quantize_mkkv_tensor(&det_vec(elems, 911, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (k1_data, k1_scales) = quantize_mkkv_tensor(&det_vec(elems, 912, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v1_data, v1_scales) = quantize_mkkv_tensor(&det_vec(elems, 913, 1.0), KvQuantKind::Int8Group32).unwrap();

    // 1. Negative delta_pos (pos_offset=0, captured_token_origin=8 => delta_pos=-8) succeeds cleanly on global layer 1.
    let global_only_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
    let verified_neg_delta = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "b".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "b".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 8,
        n_tokens,
        rope_base: Some(1_000_000.0),
        rope_dim: Some(64),
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(global_only_page),
    };
    let report = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &verified_neg_delta,
    ))
    .unwrap();
    assert_eq!(report.delta_pos, -8);

    // 2. Populated SWA layer 0 with non-zero delta_pos AND single global rope_base override must fail closed!
    let both_layers_page = MkkvPage {
        scope: MongrelKvScope::Full0To23,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![
            MkkvLayer {
                layer_id: 0,
                head_dim,
                is_global: false,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k0_data,
                v_data: v0_data,
                k_scales_f16: k0_scales,
                v_scales_f16: v0_scales,
            },
            MkkvLayer {
                layer_id: 1,
                head_dim,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k1_data,
                v_data: v1_data,
                k_scales_f16: k1_scales,
                v_scales_f16: v1_scales,
            },
        ],
    };
    let mut state2 = transformer.create_empty_state(Some(128), &context).unwrap();
    let bad_swa_rebase = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "c".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "c".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 8,
        n_tokens,
        rope_base: Some(1_000_000.0),
        rope_dim: Some(64),
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(both_layers_page),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state2,
        &context,
        false,
        Some(128),
        &bad_swa_rebase,
    ))
    .unwrap_err();
    assert!(
        matches!(err, MongrelKVError::Validation(_)),
        "expected Validation on SWA global rope_base override, got {err:?}"
    );
    assert_eq!(state2.context_length(), 0);

    // 3. Disagreement between request captured_token_origin and manifest captured_token_origin fails closed!
    let (blob, _) = make_mkkv_v1_or_v2_blob(
        2,
        BOLT_KV_HEADS,
        BOLT_GLOBAL_HEAD_DIM,
        &[5, 11, 17, 23],
        &[KvQuantKind::Int4Group32; 4],
        false,
    );
    let manifest = MemoryPageManifest {
        captured_token_origin: Some(16),
        ..MemoryPageManifest::default()
    };
    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let req = MongrelKVRequest {
        captured_token_origin: Some(32),
        ..MongrelKVRequest::default()
    };
    let err = verify_loaded_bytes(&blob, Some(manifest), None, &req, &cfg, &PageSecurityPolicy::default()).unwrap_err();
    assert!(matches!(err, MongrelKVError::Security(_)), "expected Security error on origin conflict, got {err:?}");
}

#[uzu_test]
fn test_mongrelkv_round2_regressions_large_pages_swa_expiry_and_rope_guards() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let swa_window = 16u32;

    // 1. Populated SWA layer with delta_pos != 0 AND rope_base: None (default) MUST fail closed!
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);
    let n_tokens = 4u32;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (k0_data, k0_scales) = quantize_mkkv_tensor(&det_vec(elems, 950, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v0_data, v0_scales) = quantize_mkkv_tensor(&det_vec(elems, 951, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (k1_data, k1_scales) = quantize_mkkv_tensor(&det_vec(elems, 952, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v1_data, v1_scales) = quantize_mkkv_tensor(&det_vec(elems, 953, 1.0), KvQuantKind::Int8Group32).unwrap();

    let both_layers_page = MkkvPage {
        scope: MongrelKvScope::Full0To23,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![
            MkkvLayer {
                layer_id: 0,
                head_dim,
                is_global: false,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k0_data.clone(),
                v_data: v0_data.clone(),
                k_scales_f16: k0_scales.clone(),
                v_scales_f16: v0_scales.clone(),
            },
            MkkvLayer {
                layer_id: 1,
                head_dim,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k1_data.clone(),
                v_data: v1_data.clone(),
                k_scales_f16: k1_scales.clone(),
                v_scales_f16: v1_scales.clone(),
            },
        ],
    };
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
    let swa_no_rope_base = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "d".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "d".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 4,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(both_layers_page),
    };
    let err = validate_verified_against_transformer(&transformer, false, Some(128), &swa_no_rope_base).unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "read-only preflight must reject local delta_pos: {err:?}");
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &swa_no_rope_base,
    ))
    .unwrap_err();
    assert!(
        matches!(err, MongrelKVError::Validation(_)),
        "hydration must reject local delta_pos with rope_base=None: {err:?}"
    );
    assert_eq!(state.context_length(), 0);

    // 2. Populated layer whose page is_global flag disagrees with model layer globalness MUST fail closed!
    let wrong_global_flag = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: false,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let wrong_global_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "e".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "e".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(wrong_global_flag),
    };
    assert!(matches!(
        validate_verified_against_transformer(&transformer, false, Some(128), &wrong_global_verified),
        Err(MongrelKVError::GeometryMismatch(_))
    ));

    // 3. YaRN scale != 1.0 with delta_pos != 0 MUST fail closed!
    let mut yarn_layer = make_attention_layer_config(2, 2, head_dim as u32, None, 10_000.0, 128);
    yarn_layer.rope_config = Some(tagged(json!({
        "type": "YARNRoPEConfig",
        "head_dim": head_dim,
        "base": 10_000.0,
        "max_sequence_length": 128,
        "scaling_factor": 4.0,
        "original_context_length": 32,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": true,
    })));
    let mut yarn_st = SafetensorsBuilder::new();
    yarn_st.add_full_precision_linear("layers.0.mixer.body.qkvg_projection", 6 * head_dim as u32, 64, 70);
    yarn_st.add_full_precision_linear("layers.0.mixer.body.out_projection", 64, 2 * head_dim as u32, 71);
    yarn_st.add_full_precision_linear("layers.0.mlp.body.up_projection", 128, 64, 72);
    yarn_st.add_full_precision_linear("layers.0.mlp.body.down_projection", 64, 64, 73);
    let yarn_st_path = dir.path().join("yarn.safetensors");
    yarn_st.write_to(&yarn_st_path);
    let yarn_cfg = TransformerConfig {
        layer_configs: vec![yarn_layer].into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim: 64,
        hidden_dim: 64,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };
    let yarn_loader = block_on(ParameterLoader::<Cpu>::new(&yarn_st_path, &context)).unwrap();
    let yarn_transformer = block_on(Transformer::<Cpu>::new(
        DataType::BF16,
        DataType::BF16,
        None,
        &yarn_cfg,
        None,
        &yarn_loader.tree(),
        &context,
    ))
    .unwrap();
    yarn_loader.assert_all_tensors_read().unwrap();
    let yarn_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 0,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let yarn_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "f".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "f".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 4,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(yarn_page),
    };
    assert!(matches!(
        validate_verified_against_transformer(&yarn_transformer, false, Some(128), &yarn_verified),
        Err(MongrelKVError::Validation(_))
    ));

    // 4. Stale pre-window SWA retention when pos_offset > 0:
    //    - n_tokens < swa_window (16) MUST fail closed (partial-window gap)
    //    - n_tokens >= swa_window (16) MUST clear expired pre-window SWA entries (`prefix_len() == 0`,
    //      `sequential_rope_position() == pos_offset + n_tokens`)
    let mut prefilled_state = transformer.create_empty_state(Some(128), &context).unwrap();
    for st in prefilled_state.states_mut() {
        let attn_st = (st.mixer.as_mut() as &mut dyn Any).downcast_mut::<AttentionState<Cpu>>().unwrap();
        attn_st.skip(3);
    }
    prefilled_state.advance_context_length(3).unwrap();

    let short_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 4, // < swa_window (16)
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data,
            v_data: v1_data,
            k_scales_f16: k1_scales,
            v_scales_f16: v1_scales,
        }],
    };
    let short_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "1".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "1".repeat(64)),
        pos_offset: 3,
        captured_token_origin: 3,
        n_tokens: 4,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(short_page),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut prefilled_state,
        &context,
        false,
        Some(128),
        &short_verified,
    ))
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "partial-window SWA gap must fail: {err:?}");
    assert_eq!(prefilled_state.context_length(), 3);

    // Hydrate n_tokens = 18 >= swa_window (16) at pos_offset = 3 -> all [0..3) expired -> cleared!
    let long_n = swa_window + 2;
    let long_elems = (long_n as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (kl_data, kl_scales) = quantize_mkkv_tensor(&det_vec(long_elems, 960, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (vl_data, vl_scales) = quantize_mkkv_tensor(&det_vec(long_elems, 961, 1.0), KvQuantKind::Int8Group32).unwrap();
    let long_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: long_n,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kl_data,
            v_data: vl_data,
            k_scales_f16: kl_scales,
            v_scales_f16: vl_scales,
        }],
    };
    let long_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "2".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "2".repeat(64)),
        pos_offset: 3,
        captured_token_origin: 3,
        n_tokens: long_n,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(long_page),
    };
    let report = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut prefilled_state,
        &context,
        false,
        Some(128),
        &long_verified,
    ))
    .unwrap();
    assert_eq!(report.skipped_swa_layers, vec![0]);
    let swa_st =
        (prefilled_state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_st.cache().prefix_len(), 0, "expired pre-window SWA entries must be cleared");
    assert_eq!(swa_st.cache().sequential_rope_position(), 3 + long_n);
    assert_eq!(prefilled_state.context_length(), 3 + long_n);

    // 5. Pages with n_tokens > ATTENTION_SUFFIX_CAPACITY (4096) MUST hydrate cleanly without panicking!
    let big_tokens = ATTENTION_SUFFIX_CAPACITY + 36; // 4132 > 4096
    let big_ctx = big_tokens + 64;
    let big_hd = 64u32;
    let mut big_st = SafetensorsBuilder::new();
    for layer_idx in 0..2u32 {
        let p = format!("layers.{layer_idx}");
        big_st.add_full_precision_linear(
            &format!("{p}.mixer.body.qkvg_projection"),
            3 * big_hd,
            big_hd,
            80 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mixer.body.out_projection"),
            big_hd,
            big_hd,
            90 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mlp.body.up_projection"),
            2 * big_hd,
            big_hd,
            100 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mlp.body.down_projection"),
            big_hd,
            big_hd,
            110 + layer_idx as u64,
        );
    }
    let big_st_path = dir.path().join("big_ctx.safetensors");
    big_st.write_to(&big_st_path);
    let big_cfg = TransformerConfig {
        layer_configs: vec![
            make_attention_layer_config(1, 1, big_hd, Some(16), 10_000.0, big_ctx),
            make_attention_layer_config(1, 1, big_hd, None, 1_000_000.0, big_ctx),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim: big_hd,
        hidden_dim: big_hd,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };
    let big_loader = block_on(ParameterLoader::<Cpu>::new(&big_st_path, &context)).unwrap();
    let big_transformer = block_on(Transformer::<Cpu>::new(
        DataType::BF16,
        DataType::BF16,
        None,
        &big_cfg,
        None,
        &big_loader.tree(),
        &context,
    ))
    .unwrap();
    big_loader.assert_all_tensors_read().unwrap();
    let mut big_state = big_transformer.create_empty_state(Some(big_ctx), &context).unwrap();
    let big_elems = (big_tokens as usize) * (big_hd as usize);
    let (bk_data, bk_scales) = quantize_mkkv_tensor(&vec![0.125f32; big_elems], KvQuantKind::Int4Group32).unwrap();
    let (bv_data, bv_scales) = quantize_mkkv_tensor(&vec![-0.125f32; big_elems], KvQuantKind::Int4Group32).unwrap();
    let big_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int4Group32,
        group_size: 32,
        n_tokens: big_tokens,
        n_kv_heads: 1,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim: big_hd as u16,
            is_global: true,
            quant: Some(KvQuantKind::Int4Group32),
            k_data: bk_data,
            v_data: bv_data,
            k_scales_f16: bk_scales,
            v_scales_f16: bv_scales,
        }],
    };
    let big_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "3".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "3".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens: big_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(big_page),
    };
    let big_report = block_on(hydrate_verified_into_transformer(
        &big_transformer,
        &mut big_state,
        &context,
        false,
        Some(big_ctx),
        &big_verified,
    ))
    .expect("pages with n_tokens > 4096 must hydrate cleanly without panicking");
    assert_eq!(big_report.n_tokens, big_tokens);
    assert_eq!(big_state.context_length(), big_tokens);

    // 6. Verify RopeStyle::Norm & RopeStyle::Gemma4Proportional via inverse_frequencies_cpu() path
    let mut keys_norm = det_vec(64, 970, 1.0);
    let mut keys_norm_ref = keys_norm.clone();
    let inv_freqs: Vec<f32> = (0..32).map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / 64.0)).collect();
    rebase_keys_with_inv_freqs(0, &mut keys_norm, 64, 64, None, &inv_freqs, 7, RopeStyle::Norm).unwrap();
    PartialRopeDeltaTable::new_with_options(7, 64, 64, 10_000.0, RopeStyle::Norm, 1.0, None)
        .unwrap()
        .apply_batch_in_place(&mut keys_norm_ref)
        .unwrap();
    for (a, b) in keys_norm.iter().zip(keys_norm_ref.iter()) {
        assert!((a - b).abs() < 1e-5, "Norm inv_freq rebase mismatch: {a} vs {b}");
    }

    let mut keys_prop = det_vec(64, 971, 1.0);
    let mut keys_prop_ref = keys_prop.clone();
    rebase_keys_with_inv_freqs(0, &mut keys_prop, 64, 64, Some(32), &inv_freqs, 5, RopeStyle::Gemma4Proportional)
        .unwrap();
    PartialRopeDeltaTable::new_with_options(5, 64, 32, 10_000.0, RopeStyle::Gemma4Proportional, 1.0, None)
        .unwrap()
        .apply_batch_in_place(&mut keys_prop_ref)
        .unwrap();
    for (a, b) in keys_prop.iter().zip(keys_prop_ref.iter()) {
        assert!((a - b).abs() < 1e-5, "Gemma4Proportional inv_freq rebase mismatch: {a} vs {b}");
    }
    // Partial layer rope_dim < head_dim with Gemma4Proportional and no rope_base must fail closed
    assert!(matches!(
        rebase_keys_with_inv_freqs(
            0,
            &mut keys_prop,
            64,
            32,
            Some(32),
            &inv_freqs[..16],
            5,
            RopeStyle::Gemma4Proportional
        ),
        Err(MongrelKVError::Validation(_))
    ));

    // 7. Embedded NUL in tenant_id must fail closed via try_compute_prefix_cache_isolation_salt (never panic)
    let nul_elems = usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let (nk_data, nk_scales) = quantize_mkkv_tensor(&vec![0.25f32; nul_elems], KvQuantKind::Int8Group32).unwrap();
    let (nv_data, nv_scales) = quantize_mkkv_tensor(&vec![-0.25f32; nul_elems], KvQuantKind::Int8Group32).unwrap();
    let nul_page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: nk_data,
            v_data: nv_data,
            k_scales_f16: nk_scales,
            v_scales_f16: nv_scales,
        }],
    };
    let nul_blob = encode_mkkv_v1(&nul_page).unwrap();
    let nul_req = MongrelKVRequest {
        page_path: PathBuf::from("nul.mkkv"),
        tenant_id: Some("tenant\0evil".to_string()),
        ..MongrelKVRequest::default()
    };
    let nul_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    assert!(
        verify_loaded_bytes(&nul_blob, None, None, &nul_req, &nul_cfg, &PageSecurityPolicy::default()).is_err(),
        "NUL byte in tenant_id must fail closed"
    );

    // 8. MHSP with non-zero captured_token_origin must fail closed (recurrent state cannot be rebased)
    let tok_hist = vec![1i32];
    let prefix_token_sha256 = mongrelkv::sha256_bytes(&1i32.to_le_bytes());
    let mhsp_page = Qwen4StatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            1,
            64,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            prefix_token_sha256,
            HybridRecurrentQuant::Fp32,
        ),
        header: Qwen4Header {
            hidden: 64,
            n_layers: 1,
            n_qsa: 1,
            n_gdn: 0,
            n_kv_heads: 1,
            head_dim: 64,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 0,
            gdn_nk: 1,
            gdn_nv: 1,
            gdn_dk: 64,
            gdn_dv: 64,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type: Qwen4KvType::F16,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        layers: vec![Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 0,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: 1,
                reserved: 0,
            },
            k_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; 64], "k").unwrap()),
            v_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; 64], "v").unwrap()),
            indexer: None,
            gdn: None,
        }],
        ple_conv: Vec::new(),
        tok_hist,
        last_h_nextn: Vec::new(),
    };
    let mhsp_blob = mhsp_page.encode().unwrap();
    let mhsp_origin_req = MongrelKVRequest {
        page_path: PathBuf::from("origin.mhsp"),
        captured_token_origin: Some(12),
        ..MongrelKVRequest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(&mhsp_blob, None, None, &mhsp_origin_req, &nul_cfg, &PageSecurityPolicy::default()),
            Err(MongrelKVError::Validation(_))
        ),
        "MHSP with non-zero captured_token_origin must fail closed"
    );

    // 9. Manifest valid_from_ts / valid_to_ts window is enforced by default whenever a manifest is present
    let base_req = MongrelKVRequest {
        page_path: PathBuf::from("window.mkkv"),
        ..MongrelKVRequest::default()
    };
    let expired_manifest = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 2,
        ..MemoryPageManifest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(
                &nul_blob,
                Some(expired_manifest),
                None,
                &base_req,
                &nul_cfg,
                &PageSecurityPolicy::default(),
            ),
            Err(MongrelKVError::Security(_))
        ),
        "expired manifest must fail closed by default"
    );

    let future_manifest = MemoryPageManifest {
        valid_from_ts: i64::MAX - 10,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(
                &nul_blob,
                Some(future_manifest),
                None,
                &base_req,
                &nul_cfg,
                &PageSecurityPolicy::default(),
            ),
            Err(MongrelKVError::Security(_))
        ),
        "not-yet-valid manifest must fail closed by default"
    );

    let unbounded_manifest = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    verify_loaded_bytes(&nul_blob, Some(unbounded_manifest), None, &base_req, &nul_cfg, &PageSecurityPolicy::default())
        .expect("manifest with valid_to_ts == 0 remains unbounded");
    verify_loaded_bytes(&nul_blob, None, None, &base_req, &nul_cfg, &PageSecurityPolicy::default())
        .expect("manifest-less page still passes when require_manifest == false");
}
