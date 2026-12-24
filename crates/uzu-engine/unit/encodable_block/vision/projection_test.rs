use std::{fs, path::PathBuf};

use half::bf16;
use serde_json::json;
use uzu_engine_macros::uzu_test;

use super::VisionProjection;
use crate::{
    backends::common::{Backend, CommandBufferEncoding, Context},
    config::{activation::AnyActivation, vision::encoder::VisionProjectionConfig},
    data_type::DataType,
    safetensors::ParameterLoader,
    tests::{
        assert::assert_eq_float,
        helpers::{
            buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend,
            submit_command_buffer,
        },
    },
};

const INPUT_DIM: usize = 8;
const OUTPUT_DIM: usize = 12;
const ROWS: usize = 3;
const EPSILON: f64 = 1e-5;

fn weights() -> Vec<bf16> {
    (0..OUTPUT_DIM * INPUT_DIM).map(|index| bf16::from_f32(((index * 7) % 11) as f32 * 0.25 - 1.0)).collect()
}

fn inputs() -> Vec<bf16> {
    (0..ROWS * INPUT_DIM).map(|index| bf16::from_f32(((index * 5) % 13) as f32 * 0.5 - 3.0)).collect()
}

fn write_weights(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("uzu-vision-projection-{name}-{}.safetensors", std::process::id()));
    let bytes = weights().iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
    let header = serde_json::to_vec(&json!({
        "__metadata__": {
            "projection.linear.weights.spec": r#"{"type": "FullPrecisionSpec", "layout": "output_input"}"#
        },
        "projection.linear.weights.weights": {
            "dtype": "BF16", "shape": [OUTPUT_DIM, INPUT_DIM], "data_offsets": [0, bytes.len()]
        }
    }))
    .expect("safetensors header");
    fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &bytes].concat())
        .expect("write safetensors");
    path
}

/// Exact GELU with `erf` integrated by Simpson's rule
fn gelu(x: f64) -> f64 {
    const STEPS: usize = 1000;
    let step = x / 2f64.sqrt() / STEPS as f64;
    let sum = (0..=STEPS)
        .map(|index| {
            let weight = match index {
                0 | STEPS => 1.0,
                index if index.is_multiple_of(2) => 2.0,
                _ => 4.0,
            };
            weight * (-(index as f64 * step).powi(2)).exp()
        })
        .sum::<f64>();
    let erf = 2.0 / std::f64::consts::PI.sqrt() * sum * step / 3.0;
    0.5 * x * (1.0 + erf)
}

/// GELU, then linear, then RMS normalization without scales
fn expected() -> Vec<f32> {
    let weights = weights();
    inputs()
        .chunks(INPUT_DIM)
        .flat_map(|row| {
            let activated = row.iter().map(|value| gelu(value.to_f64())).collect::<Vec<_>>();
            let projected = weights
                .chunks(INPUT_DIM)
                .map(|weights| weights.iter().zip(&activated).map(|(weight, value)| weight.to_f64() * value).sum())
                .collect::<Vec<f64>>();
            let mean_square = projected.iter().map(|value| value * value).sum::<f64>() / OUTPUT_DIM as f64;
            let scale = (mean_square + EPSILON).sqrt().recip();
            projected.into_iter().map(move |value| (value * scale) as f32)
        })
        .collect()
}

fn project<B: Backend>(name: &str) -> Vec<f32> {
    let context = create_context::<B>();
    let config: VisionProjectionConfig = serde_json::from_value(json!({
        "input_dim": INPUT_DIM,
        "normalization_config": {
            "epsilon": EPSILON,
            "scale_offset": null,
            "upcast_mode": "full_layer",
            "subtract_mean": false,
            "has_scale": false,
            "has_biases": false
        }
    }))
    .expect("projection config");
    let activation: AnyActivation =
        serde_json::from_value(json!({"type": "GELU", "approximate": false})).expect("activation config");

    let path = write_weights(name);
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    let projection = runtime.block_on(async {
        let loader = ParameterLoader::<B>::new(&path, &context).await.expect("parameter loader");
        let projection = VisionProjection::new(
            DataType::BF16,
            &config,
            &activation,
            &loader.tree().subtree("projection"),
            OUTPUT_DIM as u32,
            &context,
        )
        .await
        .expect("projection");
        loader.assert_all_tensors_read().expect("all projection tensors are read");
        projection
    });
    fs::remove_file(path).expect("remove safetensors");

    let input = create_buffer_with_data::<B, _>(&context, &inputs());
    let mut output = create_buffer::<B, bf16>(&context, ROWS * OUTPUT_DIM);
    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    let mut scratch = command_buffer
        .allocate_scratch_for_shape(&[ROWS as u32, INPUT_DIM as u32], DataType::BF16)
        .expect("input scratch");
    command_buffer.encode_copy(&input, &mut scratch);
    let projected = projection.encode(scratch, ROWS as u32, &mut command_buffer).expect("encode projection");
    command_buffer.encode_copy(&projected, &mut output);
    drop(projected);
    submit_command_buffer(command_buffer);
    buffer_to_vec::<B, bf16>(&context, &output).into_iter().map(bf16::to_f32).collect()
}

#[uzu_test]
fn projection_matches_reference() {
    let expected = expected();
    for_each_backend!(|B| {
        let backend = std::any::type_name::<B>().rsplit("::").next().expect("backend name");
        assert_eq_float(&expected, &project::<B>(backend), 0.03, backend);
    });
}
