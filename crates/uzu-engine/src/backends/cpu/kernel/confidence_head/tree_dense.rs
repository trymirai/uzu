use half::bf16;
use uzu_engine_macros::kernel;

/// The tree block's fused dense layer: x = input (+ shortcut_in, rounded to bf16), optionally copied to shortcut_out;
/// n = LayerNorm(x) with the rounding points of the Normalization kernel (full-layer upcast); output =
/// activate(bf16(n . weights^T + biases)), SiLU applied to the rounded value as the Activation kernel does.
#[kernel(ConfidenceHeadTreeDense)]
pub fn confidence_head_tree_dense(
    input: *const bf16,
    #[optional(residual_add)] shortcut_in: Option<*const bf16>,
    #[optional(copy_shortcut)] shortcut_out: Option<*mut bf16>,
    #[optional(normalize)] norm_scales: Option<*const f32>,
    #[optional(normalize)] norm_biases: Option<*const f32>,
    weights: *const bf16,
    biases: *const bf16,
    output: *mut bf16,
    rows: u32,
    inputs: u32,
    outputs: u32,
    epsilon: f32,
    #[specialize] normalize: bool,
    #[specialize] residual_add: bool,
    #[specialize] copy_shortcut: bool,
    #[specialize] activate: bool,
) {
    assert_eq!(shortcut_in.is_some(), residual_add);
    assert_eq!(shortcut_out.is_some(), copy_shortcut);
    assert_eq!(norm_scales.is_some(), normalize);
    assert_eq!(norm_biases.is_some(), normalize);
    let (rows, inputs, outputs) = (rows as usize, inputs as usize, outputs as usize);
    let mut x = vec![bf16::ZERO; inputs];
    for row in 0..rows {
        for column in 0..inputs {
            let mut value = unsafe { *input.add(row * inputs + column) };
            if let Some(shortcut_in) = shortcut_in {
                value = bf16::from_f32(value.to_f32() + unsafe { *shortcut_in.add(row * inputs + column) }.to_f32());
            }
            if let Some(shortcut_out) = shortcut_out {
                unsafe { *shortcut_out.add(row * inputs + column) = value };
            }
            x[column] = value;
        }
        if let (Some(scales), Some(norm_biases)) = (norm_scales, norm_biases) {
            let sum = x.iter().map(|value| value.to_f32()).sum::<f32>();
            let squares = x.iter().map(|value| value.to_f32() * value.to_f32()).sum::<f32>();
            let mean = sum / inputs as f32;
            let scale = (squares / inputs as f32 - mean * mean + epsilon).sqrt().recip();
            for (column, value) in x.iter_mut().enumerate() {
                let normed = bf16::from_f32((value.to_f32() - mean) * scale * unsafe { *scales.add(column) }).to_f32()
                    + unsafe { *norm_biases.add(column) };
                *value = bf16::from_f32(normed);
            }
        }
        for unit in 0..outputs {
            let total = (0..inputs)
                .map(|column| x[column].to_f32() * unsafe { *weights.add(unit * inputs + column) }.to_f32())
                .sum::<f32>();
            let mut value = bf16::from_f32(total + unsafe { *biases.add(unit) }.to_f32());
            if activate {
                let v = value.to_f32();
                let sigmoid = 1.0 / (1.0 + (-v.abs()).exp());
                value = bf16::from_f32(if v < 0.0 { (1.0 - sigmoid) * v } else { sigmoid * v });
            }
            unsafe { *output.add(row * outputs + unit) = value };
        }
    }
}
