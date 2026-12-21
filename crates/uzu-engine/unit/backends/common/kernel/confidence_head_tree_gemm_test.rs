use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            kernel::ConfidenceHeadTreeGemmKernel,
        },
        cpu::Cpu,
    },
    config::weight_matrix::AnyWeightMatrixSpec,
    data_type::DataType,
    encodable_block::linear::{InputAccess, InputPreparationMode, Linear, OutputBasis, OutputStack},
    safetensors::ParameterLoader,
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

const OUTPUTS: usize = 256;
// (inputs, partitions): the tree block's out projection (256 inputs) and down projection (512 inputs, which the Gemm
// plans as two K partitions for these row counts)
const SHAPES: [(usize, u32); 2] = [(256, 1), (512, 2)];
// the tree block's row counts (the Gemm takes its MXU path from 64 rows up)
const ROWS: [usize; 3] = [70, 117, 133];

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

fn floats(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

struct Data {
    input: Vec<bf16>,
    weights: Vec<bf16>,
    biases: Vec<bf16>,
}

fn data(
    rows: usize,
    inputs: usize,
) -> Data {
    Data {
        input: bf16s(&values(rows * inputs, 0.3, 3.0)),
        weights: bf16s(&values(OUTPUTS * inputs, 4.1, 0.2)),
        biases: bf16s(&values(OUTPUTS, 5.3, 0.5)),
    }
}

fn run_tree_gemm<B: Backend>(
    rows: usize,
    inputs: usize,
    partitions: u32,
) -> Vec<f32> {
    let context = create_context::<B>();
    let d = data(rows, inputs);
    let input = create_buffer_with_data::<B, bf16>(&context, &d.input);
    let weights = create_buffer_with_data::<B, bf16>(&context, &d.weights);
    let biases = create_buffer_with_data::<B, bf16>(&context, &d.biases);
    let mut output = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * OUTPUTS]);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadTreeGemmKernel::new(&context, partitions).unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input,
        &weights,
        &biases,
        &mut output,
        rows as u32,
        OUTPUTS as u32,
        inputs as u32,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    floats(&buffer_to_vec::<B, bf16>(&context, &output))
}

/// The engine's Linear block (OutputStack over the Gemm) with the same weights.
fn run_linear<B: Backend>(
    rows: usize,
    inputs: usize,
) -> Vec<f32> {
    let context = create_context::<B>();
    let d = data(rows, inputs);
    let weight_bytes: &[u8] = bytemuck::cast_slice(&d.weights);
    let bias_bytes: &[u8] = bytemuck::cast_slice(&d.biases);
    let header = serde_json::to_vec(&serde_json::json!({
        "dense.weights.weights": {"dtype": DataType::BF16, "shape": [OUTPUTS, inputs], "data_offsets": [0, weight_bytes.len()]},
        "dense.biases": {"dtype": DataType::BF16, "shape": [OUTPUTS], "data_offsets": [weight_bytes.len(), weight_bytes.len() + bias_bytes.len()]}
    }))
    .unwrap();
    static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "uzu-tree-gemm-{}-{}.safetensors",
        std::process::id(),
        FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), &header, weight_bytes, bias_bytes].concat())
        .unwrap();
    let loader = block_on(ParameterLoader::<B>::new(&path, &context)).unwrap();
    let tree = loader.tree();
    let dense = tree.subtree("dense");
    let spec = serde_json::from_value::<AnyWeightMatrixSpec>(serde_json::json!({"type": "FullPrecisionSpec", "layout": "output_input"}))
                .unwrap();
    let (linear, _) = block_on(OutputStack::load(
        inputs as u32,
        OUTPUTS as u32,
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
    .unwrap();
    std::fs::remove_file(&path).ok();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let mut input = command_buffer.allocate_scratch(rows * inputs * 2).unwrap();
    let source = create_buffer_with_data::<B, bf16>(&context, &d.input);
    command_buffer.encode_copy(&source, &mut input);
    let output = linear.encode(input, rows as u32, &mut command_buffer).unwrap();
    let mut readback = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * OUTPUTS]);
    command_buffer.encode_copy(&output, &mut readback);
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    floats(&buffer_to_vec::<B, bf16>(&context, &readback))
}

#[uzu_test]
fn tree_gemm_matches_the_linear_block_bit_for_bit() {
    // Differential, same backend: the same MXU fragments in the same K order as the engine's Gemm (and, for 512
    // inputs, its two K partitions with bf16 partials added in f32 with the bias), so every output bit agrees.
    for (inputs, partitions) in SHAPES {
        for rows in ROWS {
            for_each_non_cpu_backend!(|B| {
                let actual = run_tree_gemm::<B>(rows, inputs, partitions);
                let expected = run_linear::<B>(rows, inputs);
                let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&actual), bits(&expected), "inputs {inputs}, rows {rows}");
            });
        }
    }
}

#[uzu_test]
fn tree_gemm_matches_cpu() {
    // Differential against the CPU twin: the engine's MXU matmul in relaxed precision accumulates more coarsely than
    // f32 sums (see the fused norm test: up to ~1e-3 of S = sum |x w|); bound two bf16 steps of the output plus 2^-8 S
    // per partition sum.
    for (inputs, partitions) in SHAPES {
        for rows in [1usize, 37, 133] {
            let expected = run_tree_gemm::<Cpu>(rows, inputs, partitions);
            let d = data(rows, inputs);
            for_each_non_cpu_backend!(|B| {
                let actual = run_tree_gemm::<B>(rows, inputs, partitions);
                for row in 0..rows {
                    for unit in 0..OUTPUTS {
                        let s = (0..inputs)
                            .map(|column| (d.input[row * inputs + column].to_f32() * d.weights[unit * inputs + column].to_f32()).abs())
                            .sum::<f32>();
                        let (a, e) = (actual[row * OUTPUTS + unit], expected[row * OUTPUTS + unit]);
                        assert!(
                            (a - e).abs() <= 2.0 * 2f32.powi(-7) * e.abs() + 2f32.powi(-8) * s,
                            "inputs {inputs}, rows {rows}, [{row}, {unit}]: {a} != {e} (S {s})"
                        );
                    }
                }
            });
        }
    }
}
