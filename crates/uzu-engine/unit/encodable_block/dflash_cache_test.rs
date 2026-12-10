use futures::executor::block_on;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::{DFlash, DFlashState};
use crate::{
    backends::{
        common::{Backend, BufferRef, CommandBufferEncoding, Context, CpuBuffer},
        cpu::Cpu,
    },
    data_type::DataType,
    safetensors::ParameterLoader,
    tests::helpers::{buffer_readback, create_context, submit_command_buffer},
};

fn load_draft(context: &<Cpu as Backend>::Context) -> DFlash<Cpu> {
    let mut config: serde_json::Value = serde_json::from_str(r#"{
        "model_dim": 64, "hidden_dim": 64, "block_size": 16, "vocab_size": 64, "mask_token_id": 0,
        "target_layer_ids": [0], "num_target_layers": 1, "context_projection_config": {},
        "rope_config": {"type":"UnscaledRoPEConfig","base":10000,"max_sequence_length":64,"head_dim":64},
        "context_norm_config": {"epsilon":1e-6,"scale_offset":null,"upcast_mode":"only_normalization",
            "subtract_mean":false,"has_scale":false,"has_biases":false},
        "layer_configs": [{
            "prologue_configs":[],"epilogue_configs":[],"hidden_dim":null,"kv_source_layer_index":null,
            "mixer": {"pre_norm_config":null,"conv_config":null,"post_norm_config":null,
                "connection_config":null,"output_conv_config":null,"body_config":{
                "type":"AttentionConfig","qkvg_projection_config":{},"out_projection_config":{},
                "num_heads":1,"num_groups":1,"head_dim":64,"is_causal":false,"sliding_window_size":32,
                "scale":null,"logit_soft_cap":null,"query_norm_config":null,"key_norm_config":null,
                "log_scaling_config":null,"stacked_projection_config":null,"has_sinks":false,
                "has_qkvg_biases":false,"has_out_biases":false,"has_gate":false,"normalize_values":false,"is_kv_sharing":false}},
            "mlp": {"pre_norm_config":null,"conv_config":null,"post_norm_config":null,
                "connection_config":null,"output_conv_config":null,"body_config":{
                "type":"DenseMLPConfig","linear_config":{},"activation":{"type":"SiLU","alpha":1,"soft_cap":null},
                "has_up_biases":false,"has_down_biases":false,"gate_clipping":null,"up_clipping":null,"up_soft_cap":null}}
        }]}"#).unwrap();
    config["output_norm_config"] = config["context_norm_config"].clone();
    config["layer_configs"][0]["rope_config"] = config["rope_config"].clone();
    let dim = 64;
    let mut header = json!({"__metadata__": {}});
    let mut data = Vec::new();
    for (name, heads) in [
        ("context_projection", 1),
        ("state_kv_projection", 2),
        ("layers.0.mixer.body.qkvg_projection", 3),
        ("layers.0.mixer.body.out_projection", 1),
        ("layers.0.mlp.body.up_projection", 2),
        ("layers.0.mlp.body.down_projection", 1),
    ] {
        header["__metadata__"][format!("{name}.weights.spec")] =
            json!(r#"{"type":"FullPrecisionSpec","layout":"output_input"}"#);
        let start = data.len();
        data.extend((0..heads * dim * dim).flat_map(|i| f32::from(i / dim % dim == i % dim).to_le_bytes()));
        header[format!("{name}.weights.weights")] =
            json!({"dtype": DataType::F32, "shape": [heads * dim, dim], "data_offsets": [start, data.len()]});
    }
    let header = serde_json::to_vec(&header).unwrap();
    let path = std::env::temp_dir().join(format!("uzu-dflash-cache-{:016x}.safetensors", rand::random::<u64>()));
    std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()).unwrap();
    let loader = block_on(ParameterLoader::new(&path, context)).unwrap();
    std::fs::remove_file(path).unwrap();
    block_on(DFlash::new(DataType::F32, &serde_json::from_value(config).unwrap(), None, &loader.tree(), context))
        .unwrap()
}

#[uzu_test]
fn dflash_rollover_matches_fresh_suffix() {
    let context = create_context::<Cpu>();
    let draft = load_draft(&context);
    let accept = |state: &mut DFlashState<Cpu>, tokens: std::ops::Range<u32>| {
        let count = tokens.len() as u32;
        let values: Vec<f32> =
            tokens.flat_map(|token| (0..64).map(move |col| ((token * 11 + col * 17) % 127) as f32)).collect();
        let mut command = context.create_command_buffer(None, None).unwrap();
        let mut features = command.allocate_scratch_for_shape(&[count, 64], DataType::F32).unwrap();
        features.copyin(&values);
        state.encode_accept(&draft, &[features], &(0..count).collect::<Vec<_>>(), None, &mut command).unwrap();
        submit_command_buffer(command);
    };

    let mut state = DFlashState::new(&draft, Some(128), 16, &context).unwrap();
    accept(&mut state, 0..32);
    accept(&mut state, 32..48);
    assert_eq!(state.rope_position, 48);
    accept(&mut state, 48..49);
    assert_eq!((state.context_length(), state.rope_position), (49, 32));

    let mut fresh = DFlashState::new(&draft, Some(32), 16, &context).unwrap();
    accept(&mut fresh, 17..49);
    let keys = |state: &mut DFlashState<Cpu>| {
        let kv = &state.prepare_draft(16).unwrap()[0].kv;
        buffer_readback::<Cpu>(&context, kv.k_codes.as_ref().subrange(..kv.layout.code_bytes(32))).copyout::<u8>()
    };
    assert_eq!(keys(&mut state), keys(&mut fresh));
}
