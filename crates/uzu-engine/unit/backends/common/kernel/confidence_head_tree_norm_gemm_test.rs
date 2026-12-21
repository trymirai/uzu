use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::activation_type::ActivationType,
            kernel::{ActivationKernel, ConfidenceHeadTreeNormGemmKernel},
        },
        cpu::Cpu,
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        weight_matrix::AnyWeightMatrixSpec,
    },
    data_type::DataType,
    encodable_block::{
        linear::{InputAccess, InputPreparationMode, Linear, OutputBasis, OutputStack},
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterLoader,
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

const INPUTS: usize = 256;
const EPSILON: f32 = 1e-5;

/// The four uses in the tree block: (residual add, shortcut copy, SiLU, split outputs, outputs).
#[derive(Clone, Copy, Debug)]
struct Use {
    residual_add: bool,
    copy_shortcut: bool,
    activate: bool,
    split: bool,
    outputs: usize,
}

// first attention norm + qkv, later attention norms + qkv, MLP norm + up + SiLU, final norm + both couplings
const USES: [Use; 4] = [
    Use { residual_add: false, copy_shortcut: true, activate: false, split: false, outputs: 768 },
    Use { residual_add: true, copy_shortcut: true, activate: false, split: false, outputs: 768 },
    Use { residual_add: true, copy_shortcut: true, activate: true, split: false, outputs: 512 },
    Use { residual_add: true, copy_shortcut: false, activate: false, split: true, outputs: 128 },
];
const ROWS: [usize; 4] = [1, 37, 70, 133];

fn values(
    count: usize,
    salt: f32,
    scale: f32,
) -> Vec<f32> {
    (0..count).map(|index| ((index as f32 * 0.731 + salt).sin() * 43758.547).fract() * scale).collect()
}

fn bf16s(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

struct Data {
    input: Vec<bf16>,
    shortcut: Vec<bf16>,
    scales: Vec<f32>,
    norm_biases: Vec<f32>,
    weights: Vec<bf16>,
    biases: Vec<bf16>,
}

fn data(
    rows: usize,
    outputs: usize,
) -> Data {
    Data {
        input: bf16s(&values(rows * INPUTS, 0.3, 4.0)),
        shortcut: bf16s(&values(rows * INPUTS, 1.7, 4.0)),
        scales: values(INPUTS, 2.9, 1.0).iter().map(|value| 1.0 + value).collect(),
        norm_biases: values(INPUTS, 3.3, 0.5),
        weights: bf16s(&values(outputs * INPUTS, 4.1, 0.2)),
        biases: bf16s(&values(outputs, 5.3, 0.5)),
    }
}

/// (outputs, shortcut written) as host floats; split outputs are concatenated column-wise back into one matrix.
type Outputs = (Vec<f32>, Vec<f32>);

fn floats(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

fn join_columns(
    left: &[f32],
    right: &[f32],
    rows: usize,
    half: usize,
) -> Vec<f32> {
    (0..rows).flat_map(|row| left[row * half..(row + 1) * half].iter().chain(&right[row * half..(row + 1) * half])).copied().collect()
}

fn run_fused<B: Backend>(
    case: Use,
    rows: usize,
) -> Outputs {
    let context = create_context::<B>();
    let d = data(rows, case.outputs);
    let input = create_buffer_with_data::<B, bf16>(&context, &d.input);
    let shortcut_in = create_buffer_with_data::<B, bf16>(&context, &d.shortcut);
    let mut shortcut_out = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * INPUTS]);
    let scales = create_buffer_with_data::<B, f32>(&context, &d.scales);
    let norm_biases = create_buffer_with_data::<B, f32>(&context, &d.norm_biases);
    let weights = create_buffer_with_data::<B, bf16>(&context, &d.weights);
    let biases = create_buffer_with_data::<B, bf16>(&context, &d.biases);
    let width = if case.split { case.outputs / 2 } else { case.outputs };
    let mut output = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * width]);
    let mut second = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * width]);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadTreeNormGemmKernel::new(
        &context,
        case.residual_add,
        case.copy_shortcut,
        case.activate,
        case.split,
    )
    .unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input,
        case.residual_add.then_some(&shortcut_in),
        case.copy_shortcut.then_some(&mut shortcut_out),
        &scales,
        &norm_biases,
        &weights,
        &biases,
        &mut output,
        case.split.then_some(&mut second),
        rows as u32,
        case.outputs as u32,
        EPSILON,
        0.0,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let output = floats(&buffer_to_vec::<B, bf16>(&context, &output));
    let output = if case.split {
        join_columns(&output, &floats(&buffer_to_vec::<B, bf16>(&context, &second)), rows, width)
    } else {
        output
    };
    (output, floats(&buffer_to_vec::<B, bf16>(&context, &shortcut_out)))
}

/// A safetensors file with the norm's f32 scales and biases and the dense layer(s) in bf16 (`dense.N.weights.weights`,
/// `dense.N.biases`, one per output half when split).
fn parameters_file(
    d: &Data,
    case: Use,
) -> std::path::PathBuf {
    let parts = if case.split { 2 } else { 1 };
    let rows_per_part = case.outputs / parts;
    let mut tensors: Vec<(String, DataType, Vec<usize>, Vec<u8>)> = vec![
        ("norm.scales".into(), DataType::F32, vec![INPUTS], bytemuck::cast_slice(&d.scales).to_vec()),
        ("norm.biases".into(), DataType::F32, vec![INPUTS], bytemuck::cast_slice(&d.norm_biases).to_vec()),
    ];
    for part in 0..parts {
        let weights = &d.weights[part * rows_per_part * INPUTS..(part + 1) * rows_per_part * INPUTS];
        let biases = &d.biases[part * rows_per_part..(part + 1) * rows_per_part];
        tensors.push((
            format!("dense.{part}.weights.weights"),
            DataType::BF16,
            vec![rows_per_part, INPUTS],
            bytemuck::cast_slice(weights).to_vec(),
        ));
        tensors.push((format!("dense.{part}.biases"), DataType::BF16, vec![rows_per_part], bytemuck::cast_slice(biases).to_vec()));
    }
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, data_type, shape, bytes) in &tensors {
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": data_type, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
        );
        offset += bytes.len();
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "uzu-tree-norm-gemm-{}-{}.safetensors",
        std::process::id(),
        FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let body = tensors.iter().flat_map(|tensor| tensor.3.iter().copied()).collect::<Vec<_>>();
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, &body].concat()).unwrap();
    path
}

/// The unfused path of the engine on backend B: the Normalization block (shortcut copy or add as the tree block
/// configures it), the dense layer(s) through the Linear block (the engine's Gemm), and the Activation kernel.
fn run_unfused<B: Backend>(
    case: Use,
    rows: usize,
) -> Outputs {
    let context = create_context::<B>();
    let d = data(rows, case.outputs);
    let path = parameters_file(&d, case);
    let loader = block_on(ParameterLoader::<B>::new(&path, &context)).unwrap();
    let tree = loader.tree();
    let mode = match (case.copy_shortcut, case.residual_add) {
        (true, false) => ShortcutMode::Copy,
        (_, true) => ShortcutMode::Add,
        (false, false) => ShortcutMode::None,
    };
    let config = NormalizationConfig {
        epsilon: EPSILON,
        scale_offset: None,
        upcast_mode: UpcastMode::FullLayer,
        subtract_mean: true,
        has_scale: true,
        has_biases: true,
    };
    let norm = block_on(Normalization::<B>::new(
        INPUTS as u32,
        DataType::BF16,
        DataType::BF16,
        None,
        mode,
        &config,
        &tree.subtree("norm"),
        &context,
    ))
    .unwrap();
    let parts = if case.split { 2 } else { 1 };
    let width = case.outputs / parts;
    let linears = (0..parts)
        .map(|part| {
            let dense = tree.subtree("dense").subtree(&part.to_string());
            let spec = serde_json::from_value::<AnyWeightMatrixSpec>(serde_json::json!({"type": "FullPrecisionSpec", "layout": "output_input"}))
                .unwrap();
            block_on(OutputStack::load(
                INPUTS as u32,
                width as u32,
                DataType::BF16,
                DataType::BF16,
                DataType::BF16,
                spec,
                &dense.subtree("weights"),
                Some(&dense),
                InputPreparationMode::InLinear,
                InputAccess::MayOverwrite,
                OutputBasis::Original,
                &context,
            ))
            .unwrap()
            .0
        })
        .collect::<Vec<_>>();
    let activation = <B::Kernels as Kernels>::ActivationKernel::new(&context, DataType::BF16, true).unwrap();
    let input = create_buffer_with_data::<B, bf16>(&context, &d.input);
    let mut shortcut = create_buffer_with_data::<B, bf16>(&context, &d.shortcut);
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let normalized = norm
        .encode(&input, 0, rows as u32, (mode != ShortcutMode::None).then_some(&mut shortcut), &mut command_buffer)
        .unwrap();
    let mut outputs = Vec::new();
    for part in 0..linears.len() {
        let source = if part + 1 == parts {
            None
        } else {
            let mut copy = command_buffer.allocate_scratch(rows * INPUTS * 2).unwrap();
            command_buffer.encode_copy(&normalized, &mut copy);
            Some(copy)
        };
        outputs.push((part, source));
    }
    let mut results = Vec::new();
    let mut normalized = Some(normalized);
    for (part, source) in outputs {
        let a = source.unwrap_or_else(|| normalized.take().unwrap());
        let mut output = linears[part].encode(a, rows as u32, &mut command_buffer).unwrap();
        if case.activate {
            activation.encode(
                None::<&B::ScratchBuffer>,
                &mut output,
                (rows * width) as u32,
                ActivationType::SILU,
                1.0,
                &mut command_buffer,
            );
        }
        let mut readback = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * width]);
        command_buffer.encode_copy(&output, &mut readback);
        results.push(readback);
    }
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    std::fs::remove_file(&path).ok();
    let mut output = floats(&buffer_to_vec::<B, bf16>(&context, &results[0]));
    if case.split {
        output = join_columns(&output, &floats(&buffer_to_vec::<B, bf16>(&context, &results[1])), rows, width);
    }
    let shortcut = if case.copy_shortcut {
        floats(&buffer_to_vec::<B, bf16>(&context, &shortcut))
    } else {
        vec![0.0; rows * INPUTS]
    };
    (output, shortcut)
}

/// |actual - expected| <= ulps bf16 steps of |expected| (2^-7 relative per step at the bottom of a binade) + absolute
fn assert_within_ulps(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    ulps: f32,
    absolute: f32,
) {
    assert_eq!(actual.len(), expected.len(), "{name}: lengths differ");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= ulps * 2f32.powi(-7) * e.abs() + absolute, "{name}[{index}]: {a} != {e}");
    }
}

#[uzu_test]
fn tree_norm_gemm_matches_the_unfused_kernels_bit_for_bit() {
    // Differential, same backend: the fused kernel performs the Normalization kernel's sums in the same order and the
    // Gemm's MXU fragments in the same K order, so the dense outputs and the shortcut agree to the bit with the
    // engine's Normalization + Linear (+ Activation) path.
    for case in USES {
        for rows in ROWS {
            for_each_non_cpu_backend!(|B| {
                let (output, shortcut) = run_fused::<B>(case, rows);
                let (expected, expected_shortcut) = run_unfused::<B>(case, rows);
                let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&output), bits(&expected), "{case:?} rows {rows}: output");
                if case.copy_shortcut {
                    assert_eq!(bits(&shortcut), bits(&expected_shortcut), "{case:?} rows {rows}: shortcut");
                }
            });
        }
    }
}

#[uzu_test]
fn tree_norm_gemm_cpu_matches_the_unfused_cpu_kernels() {
    // Spec on the CPU: the twin computes Normalization (as the tree block configures it) then the dense layer; its
    // float sums run in another order than the CPU Normalization and Gemm kernels, so a dot product may land on a
    // neighbouring bf16 value (one step) and values near zero differ by the sums' rounding (2^-12 absolute).
    for case in USES {
        for rows in [1usize, 37] {
            let (output, shortcut) = run_fused::<Cpu>(case, rows);
            let (expected, expected_shortcut) = run_unfused::<Cpu>(case, rows);
            assert_within_ulps(&format!("{case:?} rows {rows}"), &output, &expected, 1.0, 2f32.powi(-12) + 2e-3);
            if case.copy_shortcut {
                assert_eq!(shortcut, expected_shortcut, "{case:?} rows {rows}: shortcut");
            }
        }
    }
}

#[uzu_test]
fn tree_norm_gemm_matches_cpu() {
    // Differential against the CPU twin. The GPU's dense layer is the engine's MXU matmul in relaxed precision (the
    // fused kernel equals the engine's Gemm to the bit, see the test above), whose accumulation is coarser than the CPU
    // twin's f32 sums: measured |gpu - cpu| reaches 9.2e-4 of S = sum |n_c w_c| (the scale of the products being
    // accumulated) beyond the outputs' own rounding, so the bound is two bf16 steps of the output plus 2^-8 S, the
    // error of accumulating with bf16's 8-bit mantissa. The shortcut is a single bf16 addition, the same on both.
    for case in USES {
        for rows in ROWS {
            let (expected, expected_shortcut) = run_fused::<Cpu>(case, rows);
            let scale = magnitudes(case, rows);
            for_each_non_cpu_backend!(|B| {
                let (output, shortcut) = run_fused::<B>(case, rows);
                for (index, ((a, e), s)) in output.iter().zip(&expected).zip(&scale).enumerate() {
                    assert!(
                        (a - e).abs() <= 2.0 * 2f32.powi(-7) * e.abs() + 2f32.powi(-8) * s,
                        "{case:?} rows {rows}[{index}]: {a} != {e} (S {s})"
                    );
                }
                if case.copy_shortcut {
                    assert_eq!(shortcut, expected_shortcut, "{case:?} rows {rows}: shortcut");
                }
            });
        }
    }
}

/// For each output: sum over the inputs of |normalized value * weight| (the scale of a dot product's rounding), from
/// the normalization of the CPU twin.
fn magnitudes(
    case: Use,
    rows: usize,
) -> Vec<f32> {
    let d = data(rows, case.outputs);
    let mut result = Vec::with_capacity(rows * case.outputs);
    for row in 0..rows {
        let x = (0..INPUTS)
            .map(|column| {
                let value = d.input[row * INPUTS + column];
                if case.residual_add {
                    bf16::from_f32(value.to_f32() + d.shortcut[row * INPUTS + column].to_f32()).to_f32()
                } else {
                    value.to_f32()
                }
            })
            .collect::<Vec<_>>();
        let mean = x.iter().sum::<f32>() / INPUTS as f32;
        let variance = x.iter().map(|value| value * value).sum::<f32>() / INPUTS as f32 - mean * mean;
        let scale = (variance + EPSILON).sqrt().recip();
        let normed = (0..INPUTS)
            .map(|column| {
                bf16::from_f32(bf16::from_f32((x[column] - mean) * scale * d.scales[column]).to_f32() + d.norm_biases[column])
                    .to_f32()
            })
            .collect::<Vec<_>>();
        for unit in 0..case.outputs {
            result.push((0..INPUTS).map(|column| (normed[column] * d.weights[unit * INPUTS + column].to_f32()).abs()).sum());
        }
    }
    result
}

#[uzu_test]
#[ignore]
fn tree_norm_gemm_error_profile() {
    for case in USES {
        for rows in ROWS {
            let (expected, _) = run_fused::<Cpu>(case, rows);
            let scale = magnitudes(case, rows);
            for_each_non_cpu_backend!(|B| {
                let (output, _) = run_fused::<B>(case, rows);
                let mut worst = (0.0f32, 0.0f32, 0.0f32);
                for ((a, e), s) in output.iter().zip(&expected).zip(&scale) {
                    let diff = ((a - e).abs() - 2.0 * 2f32.powi(-7) * e.abs()).max(0.0);
                    if diff / s > worst.0 {
                        worst = (diff / s, diff, *s);
                    }
                }
                let max_abs = output.iter().zip(&expected).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max);
                println!("{case:?} rows {rows}: max |diff| {max_abs:.5}, worst (|diff| - 2 steps)/S {:.2e} (diff {:.5}, S {:.3})", worst.0, worst.1, worst.2);
            });
        }
    }
}
