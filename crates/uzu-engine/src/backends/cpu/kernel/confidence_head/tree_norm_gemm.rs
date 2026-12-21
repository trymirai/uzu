use half::bf16;
use uzu_engine_macros::kernel;

/// A layer norm of the tree block followed by the dense layer it feeds: x = input (+ shortcut_in, rounded to bf16),
/// copied to shortcut_out; n = bf16(bf16((x - mean) / sqrt(variance + epsilon) * (scale + scale_offset)) + bias) (the
/// Normalization kernel's full-layer upcast); output = bf16(n . weights^T + biases), then SiLU of the rounded value
/// with `activate` (the Activation kernel's formula). With `split`, columns [0, outputs / 2) go to `output` and the
/// rest to `second_output`, each with rows of outputs / 2.
#[kernel(ConfidenceHeadTreeNormGemm)]
pub fn confidence_head_tree_norm_gemm(
    input: *const bf16,
    #[optional(residual_add)] shortcut_in: Option<*const bf16>,
    #[optional(copy_shortcut)] shortcut_out: Option<*mut bf16>,
    norm_scales: *const f32,
    norm_biases: *const f32,
    weights: *const bf16,
    biases: *const bf16,
    output: *mut bf16,
    #[optional(split)] second_output: Option<*mut bf16>,
    rows: u32,
    outputs: u32,
    epsilon: f32,
    scale_offset: f32,
    #[specialize] residual_add: bool,
    #[specialize] copy_shortcut: bool,
    #[specialize] activate: bool,
    #[specialize] split: bool,
) {
    const INPUTS: usize = 256;
    assert_eq!(shortcut_in.is_some(), residual_add);
    assert_eq!(shortcut_out.is_some(), copy_shortcut);
    assert_eq!(second_output.is_some(), split);
    let (rows, outputs) = (rows as usize, outputs as usize);
    let read = |pointer: *const f32, index: usize| unsafe { *pointer.add(index) };
    let mut normed = [bf16::ZERO; INPUTS];
    for row in 0..rows {
        let mut x = [0.0f32; INPUTS];
        for column in 0..INPUTS {
            let mut value = unsafe { *input.add(row * INPUTS + column) };
            if let Some(shortcut_in) = shortcut_in {
                value = bf16::from_f32(value.to_f32() + unsafe { *shortcut_in.add(row * INPUTS + column) }.to_f32());
            }
            if let Some(shortcut_out) = shortcut_out {
                unsafe { *shortcut_out.add(row * INPUTS + column) = value };
            }
            x[column] = value.to_f32();
        }
        let mean = x.iter().sum::<f32>() / INPUTS as f32;
        let variance = x.iter().map(|value| value * value).sum::<f32>() / INPUTS as f32 - mean * mean;
        let scale = (variance + epsilon).sqrt().recip();
        for column in 0..INPUTS {
            let scaled = (x[column] - mean) * scale * (read(norm_scales, column) + scale_offset);
            normed[column] = bf16::from_f32(bf16::from_f32(scaled).to_f32() + read(norm_biases, column));
        }
        for unit in 0..outputs {
            let total = (0..INPUTS)
                .map(|column| normed[column].to_f32() * unsafe { *weights.add(unit * INPUTS + column) }.to_f32())
                .sum::<f32>();
            let mut value = bf16::from_f32(total + unsafe { *biases.add(unit) }.to_f32());
            if activate {
                let v = value.to_f32();
                let sigmoid = 1.0 / (1.0 + (-v.abs()).exp());
                value = bf16::from_f32(if v < 0.0 {
                    (1.0 - sigmoid) * v
                } else {
                    sigmoid * v
                });
            }
            let half = outputs / 2;
            let (destination, column, width) = match second_output {
                Some(second) if unit >= half => (second, unit - half, half),
                Some(_) => (output, unit, half),
                None => (output, unit, outputs),
            };
            unsafe { *destination.add(row * width + column) = value };
        }
    }
}
