use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
            kernel::{ConfidenceHeadTreeDenseKernel, NormalizationKernel},
        },
        cpu::Cpu,
    },
    data_type::DataType,
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, for_each_non_cpu_backend},
};

const INPUTS: usize = 256;
const OUTPUTS: usize = 96;
const EPSILON: f32 = 1e-5;

#[derive(Clone, Copy, Debug)]
struct Flags {
    normalize: bool,
    residual_add: bool,
    copy_shortcut: bool,
    activate: bool,
}

// the four uses in the tree block: first attention norm + qkv, later attention norms + qkv, MLP norm + up + SiLU,
// final norm + coupling
const USES: [Flags; 4] = [
    Flags { normalize: true, residual_add: false, copy_shortcut: true, activate: false },
    Flags { normalize: true, residual_add: true, copy_shortcut: true, activate: false },
    Flags { normalize: true, residual_add: true, copy_shortcut: true, activate: true },
    Flags { normalize: true, residual_add: true, copy_shortcut: false, activate: false },
];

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

fn data(rows: usize) -> Data {
    Data {
        input: bf16s(&values(rows * INPUTS, 0.3, 4.0)),
        shortcut: bf16s(&values(rows * INPUTS, 1.7, 4.0)),
        scales: values(INPUTS, 2.9, 1.0).iter().map(|value| 1.0 + value).collect(),
        norm_biases: values(INPUTS, 3.3, 0.5),
        weights: bf16s(&values(OUTPUTS * INPUTS, 4.1, 0.2)),
        biases: bf16s(&values(OUTPUTS, 5.3, 0.5)),
    }
}

/// (output, shortcut_out) of the fused kernel on backend B
fn run_fused<B: Backend>(
    flags: Flags,
    rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let context = create_context::<B>();
    let d = data(rows);
    let input = create_buffer_with_data::<B, bf16>(&context, &d.input);
    let shortcut_in = create_buffer_with_data::<B, bf16>(&context, &d.shortcut);
    let mut shortcut_out = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * INPUTS]);
    let scales = create_buffer_with_data::<B, f32>(&context, &d.scales);
    let norm_biases = create_buffer_with_data::<B, f32>(&context, &d.norm_biases);
    let weights = create_buffer_with_data::<B, bf16>(&context, &d.weights);
    let biases = create_buffer_with_data::<B, bf16>(&context, &d.biases);
    let mut output = create_buffer_with_data::<B, bf16>(&context, &vec![bf16::ZERO; rows * OUTPUTS]);
    let kernel = <B::Kernels as Kernels>::ConfidenceHeadTreeDenseKernel::new(
        &context,
        flags.normalize,
        flags.residual_add,
        flags.copy_shortcut,
        flags.activate,
    )
    .unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        &input,
        flags.residual_add.then_some(&shortcut_in),
        flags.copy_shortcut.then_some(&mut shortcut_out),
        flags.normalize.then_some(&scales),
        flags.normalize.then_some(&norm_biases),
        &weights,
        &biases,
        &mut output,
        rows as u32,
        INPUTS as u32,
        OUTPUTS as u32,
        EPSILON,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let to_f32 = |values: Vec<bf16>| values.iter().map(|value| value.to_f32()).collect::<Vec<_>>();
    (to_f32(buffer_to_vec::<B, bf16>(&context, &output)), to_f32(buffer_to_vec::<B, bf16>(&context, &shortcut_out)))
}

/// The unfused path on the CPU backend: the engine's Normalization kernel (shortcut copy / add as the tree block
/// configures it), then a dense layer written out here (float sums, bias added before rounding, SiLU of the rounded
/// value with the formula of activations.h).
fn run_unfused(
    flags: Flags,
    rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let context = create_context::<Cpu>();
    let d = data(rows);
    let input = create_buffer_with_data::<Cpu, bf16>(&context, &d.input);
    let mut shortcut = create_buffer_with_data::<Cpu, bf16>(&context, &d.shortcut);
    let scales = create_buffer_with_data::<Cpu, f32>(&context, &d.scales);
    let norm_biases = create_buffer_with_data::<Cpu, f32>(&context, &d.norm_biases);
    let mut normed = create_buffer_with_data::<Cpu, bf16>(&context, &vec![bf16::ZERO; rows * INPUTS]);
    let kernel = <<Cpu as Backend>::Kernels as Kernels>::NormalizationKernel::new(
        &context,
        DataType::BF16,
        DataType::F32,
        DataType::BF16,
        DataType::F32,
        false,
        true,
        true,
        true,
        flags.residual_add,
        false,
        HADAMARD_TRANSFORM_BLOCK_SIZE,
        true,
        true,
    )
    .unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    kernel.encode(
        Some(&input),
        Some(&scales),
        Some(&norm_biases),
        &mut normed,
        Some(&mut shortcut),
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        rows as u32,
        INPUTS as u32,
        EPSILON,
        0.0,
        1,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();
    let normed = buffer_to_vec::<Cpu, bf16>(&context, &normed);
    let mut output = vec![0.0f32; rows * OUTPUTS];
    for row in 0..rows {
        for unit in 0..OUTPUTS {
            let total = (0..INPUTS)
                .map(|column| normed[row * INPUTS + column].to_f32() * d.weights[unit * INPUTS + column].to_f32())
                .sum::<f32>();
            let mut value = bf16::from_f32(total + d.biases[unit].to_f32());
            if flags.activate {
                let v = value.to_f32();
                let sigmoid = 1.0 / (1.0 + (-v.abs()).exp());
                value = bf16::from_f32(if v < 0.0 { (1.0 - sigmoid) * v } else { sigmoid * v });
            }
            output[row * OUTPUTS + unit] = value.to_f32();
        }
    }
    let shortcut = buffer_to_vec::<Cpu, bf16>(&context, &shortcut).iter().map(|value| value.to_f32()).collect();
    (output, shortcut)
}

/// |actual - expected| <= ulps bfloat steps of |expected| (2^-7 relative per step at the top of a binade) + absolute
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
fn tree_dense_cpu_matches_the_unfused_normalization_and_dense() {
    // Spec: the fused kernel computes Normalization (as the tree block configures it) followed by the dense layer
    // (and SiLU); the shortcut it writes equals the one the Normalization kernel writes, to the bit.
    for flags in USES {
        for rows in [1usize, 37, 70] {
            let (output, shortcut) = run_fused::<Cpu>(flags, rows);
            let (expected, expected_shortcut) = run_unfused(flags, rows);
            // the same sums in the same order up to the dense layer's float rounding: one output step, plus 2^-12 for
            // outputs near zero
            assert_within_ulps(&format!("{flags:?} rows {rows}"), &output, &expected, 1.0, 2f32.powi(-12));
            if flags.copy_shortcut {
                assert_eq!(shortcut, expected_shortcut, "{flags:?} rows {rows}: shortcut");
            }
        }
    }
}

#[uzu_test]
fn tree_dense_matches_cpu() {
    // Differential: the GPU kernel against the CPU kernel. Normalization sums in another order move a few normalized
    // values (|n| <= ~4) by one bfloat step (2^-6 at most); with weights |w| <= 0.2 a handful of such moves shift a dot
    // product by about 4 * 0.2 * 2^-6 = 0.0125 whatever its size, hence 0.02 absolute, plus two steps of the output for
    // its own rounding (dot products summed in another order).
    for flags in USES {
        for rows in [1usize, 37, 70] {
            let (expected, expected_shortcut) = run_fused::<Cpu>(flags, rows);
            for_each_non_cpu_backend!(|B| {
                let (output, shortcut) = run_fused::<B>(flags, rows);
                assert_within_ulps(&format!("{flags:?} rows {rows}"), &output, &expected, 2.0, 0.02);
                if flags.copy_shortcut {
                    assert_eq!(shortcut, expected_shortcut, "{flags:?} rows {rows}: shortcut");
                }
            });
        }
    }
}
