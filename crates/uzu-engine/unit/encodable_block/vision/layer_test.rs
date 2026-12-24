use std::{fs, ops::Range, path::PathBuf};

use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::VisionLayer;
use crate::{
    backends::common::{Backend, BufferRef, CommandBufferEncoding, Context},
    config::vision::encoder::{VisionLayerConfig, VisionRoPEConfig},
    data_type::DataType,
    encodable_block::{batch_topology::BatchTopology, cell_grid::CellGrid, vision::head_padding::linear_rows_count},
    safetensors::ParameterLoader,
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

const MODEL_DIM: usize = 32;
const HIDDEN_DIM: usize = 48;
const HEAD_DIM: usize = 16;

fn pseudo_random(index: usize) -> f32 {
    ((index * 7919 + 13) % 1009) as f32 / 504.5 - 1.0
}

fn write_weights(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("uzu-vision-layer-{name}-{}.safetensors", std::process::id()));
    let mut header = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    let mut bytes = Vec::<u8>::new();
    for norm in ["pre_attention_norm", "pre_mlp_norm"] {
        for (field, value) in [("scales", 1.0f32), ("biases", 0.0)] {
            let start = bytes.len();
            bytes.extend([value; MODEL_DIM].iter().flat_map(|value| value.to_le_bytes()));
            header.insert(
                format!("layer.{norm}.{field}"),
                json!({"dtype": "F32", "shape": [MODEL_DIM], "data_offsets": [start, bytes.len()]}),
            );
        }
    }
    for (linear, output_dim, input_dim) in [
        ("attention.qkvg_projection", 3 * MODEL_DIM, MODEL_DIM),
        ("attention.out_projection", MODEL_DIM, MODEL_DIM),
        ("mlp.up_projection", HIDDEN_DIM, MODEL_DIM),
        ("mlp.down_projection", MODEL_DIM, HIDDEN_DIM),
    ] {
        let start = bytes.len();
        bytes.extend((0..output_dim * input_dim).flat_map(|i| bf16::from_f32(pseudo_random(i) * 0.5).to_le_bytes()));
        header.insert(
            format!("layer.{linear}.weights.weights"),
            json!({"dtype": "BF16", "shape": [output_dim, input_dim], "data_offsets": [start, bytes.len()]}),
        );
        metadata.insert(
            format!("layer.{linear}.weights.spec"),
            json!(r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#),
        );
    }
    header.insert("__metadata__".into(), metadata.into());
    let header = serde_json::to_vec(&header).expect("safetensors header");
    fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

fn load_layer<B: Backend>(
    name: &str,
    is_window_layer: bool,
    context: &B::Context,
) -> VisionLayer<B> {
    let norm = json!({
        "epsilon": 1e-5, "scale_offset": null, "upcast_mode": "full_layer",
        "subtract_mean": true, "has_scale": true, "has_biases": true
    });
    let config: VisionLayerConfig = serde_json::from_value(json!({
        "pre_attention_norm_config": norm,
        "attention_config": {
            "type": "AttentionConfig",
            "qkvg_projection_config": {},
            "out_projection_config": {},
            "query_norm_config": null,
            "key_norm_config": null,
            "num_heads": MODEL_DIM / HEAD_DIM,
            "num_groups": MODEL_DIM / HEAD_DIM,
            "head_dim": HEAD_DIM,
            "is_causal": false,
            "scale": null,
            "sliding_window_size": null,
            "logit_soft_cap": null,
            "has_sinks": false,
            "has_qkvg_biases": false,
            "has_out_biases": false,
            "has_gate": false,
            "normalize_values": false,
            "is_kv_sharing": false,
            "log_scaling_config": null,
            "stacked_projection_config": null
        },
        "pre_mlp_norm_config": norm,
        "mlp_config": {
            "linear_config": {},
            "activation": {"type": "GELU", "approximate": false},
            "has_up_biases": false,
            "has_down_biases": false
        }
    }))
    .expect("layer config");
    let rope_config: VisionRoPEConfig = serde_json::from_value(json!({
        "type": "VisionRoPEConfig", "base": 10000.0, "head_dim": HEAD_DIM, "position_offset": 1
    }))
    .expect("rope config");

    let path = write_weights(name);
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let layer = runtime.block_on(async {
        let loader = ParameterLoader::<B>::new(&path, context).await.expect("parameter loader");
        let layer = VisionLayer::new(
            DataType::BF16,
            &config,
            &rope_config,
            0,
            is_window_layer,
            &loader.tree().subtree("layer"),
            MODEL_DIM as u32,
            HIDDEN_DIM as u32,
            context,
        )
        .await
        .unwrap_or_else(|error| panic!("vision layer: {error}"));
        loader.assert_all_tensors_read().expect("all layer tensors are read");
        layer
    });
    fs::remove_file(path).expect("remove safetensors");
    layer
}

/// Runs the layer over the given rows of the test input
fn encode<B: Backend>(
    layer: &VisionLayer<B>,
    rows: Range<usize>,
    grid: CellGrid,
    windows: Option<&[CellGrid]>,
    context: &B::Context,
) -> Vec<f32> {
    let row_count = rows.len();
    let linear_rows = linear_rows_count(row_count as u32) as usize;
    let mut values: Vec<_> =
        (rows.start * MODEL_DIM..rows.end * MODEL_DIM).map(|i| bf16::from_f32(pseudo_random(i * 31))).collect();
    values.resize(linear_rows * MODEL_DIM, bf16::ZERO);
    let input = create_buffer_with_data::<B, _>(context, &values);
    let mut output = create_buffer::<B, bf16>(context, row_count * MODEL_DIM);

    let mut commands = context.create_command_buffer(None, None).expect("command buffer");
    let mut stream = commands
        .allocate_scratch_for_shape(&[linear_rows as u32, MODEL_DIM as u32], DataType::BF16)
        .expect("input scratch");
    commands.encode_copy(&input, &mut stream);
    let batch_dim = BatchTopology::image(grid, 0..row_count as u32);
    let encoded = layer
        .encode(stream, &batch_dim, windows, &mut commands)
        .unwrap_or_else(|error| panic!("encode layer: {error}"));
    commands.encode_copy(encoded.subrange(..row_count * MODEL_DIM * size_of::<bf16>()), &mut output);
    drop(encoded);
    submit_command_buffer(commands);
    buffer_to_vec::<B, bf16>(context, &output).into_iter().map(bf16::to_f32).collect()
}

fn check_windows<B: Backend>(name: &str) {
    let context = create_context::<B>();
    let layer = load_layer::<B>(name, true, &context);
    // Windows of a 10x8 grid: a whole block of linear rows and a part of one
    let grid = CellGrid::new(10, 8, 2);
    let windows = [CellGrid::new(8, 8, 2), CellGrid::new(2, 8, 2)];

    let actual = encode(&layer, 0..80, grid, Some(&windows), &context);
    let expected =
        [encode(&layer, 0..64, windows[0], None, &context), encode(&layer, 64..80, windows[1], None, &context)]
            .concat();
    assert_eq_float(&expected, &actual, 1e-3, name);

    let full = encode(&layer, 0..80, grid, None, &context);
    let difference = full.iter().zip(&actual).map(|(full, actual)| (full - actual).abs()).fold(0.0, f32::max);
    assert!(difference > 0.05, "{name}: windows don't change the attention");

    let full_layer = load_layer::<B>(name, false, &context);
    let ignored_windows = encode(&full_layer, 0..80, grid, Some(&windows), &context);
    assert_eq_float(&full, &ignored_windows, 1e-3, name);
}

#[uzu_test]
fn vision_layer_windows_are_separate_images() {
    for_each_backend!(|B| {
        let backend = std::any::type_name::<B>().rsplit("::").next().expect("backend name");
        check_windows::<B>(backend);
    });
}
