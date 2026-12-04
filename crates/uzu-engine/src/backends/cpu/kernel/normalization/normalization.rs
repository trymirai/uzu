use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{backends::cpu::kernel::activation_transform::hadamard_transform, data_type::DataTypeRepr};

const NORMALIZATION_THREADS: usize = 1024;
const SIMD_SIZE: usize = 32;

/// Simdgroups of the Metal kernel that hold columns: each writes one float4 of partial injection dots.
fn injection_dot_simdgroups(element_count: usize) -> usize {
    element_count.min(NORMALIZATION_THREADS * 4).div_ceil(SIMD_SIZE * 4)
}

#[kernel(Normalization)]
#[variants(InputT, f32, f16, bf16)]
#[variants(AffineT, f32, f16, bf16)]
#[variants(OutputT, f32, f16, bf16)]
#[variants(AccumT, f32)]
pub fn normalization<
    InputT: DataTypeRepr + Float,
    AffineT: DataTypeRepr + Float,
    OutputT: DataTypeRepr + Float,
    AccumT: DataTypeRepr + Float,
>(
    #[optional(!in_place)] input: Option<*const InputT>,
    #[optional(has_scales)] scales: Option<*const AffineT>,
    #[optional(has_biases)] biases: Option<*const AffineT>,
    output: *mut OutputT,
    #[optional(copy_to_shortcut)] shortcut: Option<*mut InputT>,
    #[optional(gated_add && !gate_from_dots)] injection_logits: Option<*const InputT>,
    #[optional(gated_add && gate_from_dots)] update_logits: Option<*const f32>,
    #[optional(injection_dot)] injection_weights: Option<*const InputT>,
    #[optional(injection_dot)] injection_dots: Option<*mut f32>,
    #[optional(prepare_input)] prepared_codes: Option<*mut i8>,
    #[optional(prepare_input)] prepared_scales: Option<*mut f32>,
    #[optional(prepare_input && sum_group_size != 0)] prepared_group_sums: Option<*mut i32>,
    #[optional(use_hadamard)] hadamard_factors: Option<*const i32>,
    batch_size: u32,
    element_count: u32,
    epsilon: f32,
    scale_offset: f32,
    mixture_size: u32,
    #[specialize] in_place: bool,
    #[specialize] subtract_mean: bool,
    #[specialize] full_layer: bool,
    #[specialize] copy_to_shortcut: bool,
    #[specialize] residual_add: bool,
    #[specialize] gated_add: bool,
    #[specialize] injection_dot: bool,
    #[specialize] gate_from_dots: bool,
    #[specialize] use_hadamard: bool,
    #[specialize] hadamard_size: u32,
    #[specialize] has_biases: bool,
    #[specialize] has_scales: bool,
    #[specialize] prepare_input: bool,
    #[specialize] grouped_by_weight_nibble: bool,
    #[specialize] sum_group_size: u32,
) {
    assert_eq!(shortcut.is_some(), copy_to_shortcut);
    assert_eq!(hadamard_factors.is_some(), use_hadamard);
    assert_eq!(biases.is_some(), has_biases);
    assert_eq!(scales.is_some(), has_scales);
    assert!(copy_to_shortcut || !residual_add);
    assert_eq!(update_logits.is_some(), gated_add && gate_from_dots);
    assert_eq!(injection_logits.is_some(), gated_add && !gate_from_dots);
    assert_eq!(injection_weights.is_some(), injection_dot);
    assert!(!injection_dot || mixture_size == 4);
    assert!(residual_add || !gated_add);
    assert!(!use_hadamard || element_count.is_multiple_of(hadamard_size));
    // The prepared input is a Metal (MXU) fusion only.
    let _ = (prepared_codes, prepared_scales, prepared_group_sums, grouped_by_weight_nibble, sum_group_size);
    assert!(!prepare_input, "the CPU normalization does not prepare a linear's input");

    let input = match in_place {
        true => output as *const InputT,
        false => input.unwrap(),
    };

    let element_count = element_count as usize;
    let epsilon = AccumT::from(epsilon).unwrap();
    let scale_offset = AccumT::from(scale_offset).unwrap();
    let element_count_accum = AccumT::from(element_count).unwrap();
    let mut row = vec![AccumT::zero(); element_count];
    let mut block = vec![0.0f32; hadamard_size as usize];

    for batch in 0..(batch_size as usize) {
        let batch_offset = batch * element_count;
        let affine_offset = (batch % mixture_size as usize) * element_count;
        let input_offset = if gated_add {
            batch / mixture_size as usize * element_count
        } else {
            batch_offset
        };
        let mixture_size = mixture_size as usize;
        let simdgroups = injection_dot_simdgroups(element_count);
        let logit_gate = injection_logits.map(|logits| {
            let logit = unsafe { *logits.add(batch) }.to_f32().unwrap() / mixture_size as f32;
            2.0 / (1.0 + (-logit).exp())
        });
        let gate = logit_gate.or(update_logits.map(|logits| {
            let partials = mixture_size * simdgroups;
            let first = batch / mixture_size * partials * 4 + batch % mixture_size;
            let logit: f32 = (0..partials).map(|partial| unsafe { *logits.add(first + partial * 4) }).sum();
            let logit = InputT::from(logit).unwrap().to_f32().unwrap() / mixture_size as f32;
            2.0 / (1.0 + (-logit).exp())
        }));

        // Compute mean / rms_inv (+ residual add or copy to shortcut)
        let mut sum = AccumT::zero();
        let mut sum_sq = AccumT::zero();
        for i in 0..element_count {
            let input_val = unsafe { *input.add(input_offset + i) };
            let mut val = input_val;
            if copy_to_shortcut {
                let skip_ptr = unsafe { shortcut.unwrap().add(batch_offset + i) };
                if let Some(gate) = gate {
                    let shortcut_val = unsafe { *skip_ptr }.to_f32().unwrap();
                    val = InputT::from(shortcut_val + gate * val.to_f32().unwrap()).unwrap();
                } else if residual_add {
                    val = val + unsafe { *skip_ptr };
                }
                unsafe { *skip_ptr = val };
            }
            let accum_val = AccumT::from(val).unwrap();
            if subtract_mean {
                sum = sum + accum_val;
            }
            sum_sq = sum_sq + accum_val * accum_val;
        }
        let mean = if subtract_mean {
            sum / element_count_accum
        } else {
            AccumT::zero()
        };
        let variance = sum_sq / element_count_accum - mean * mean;
        let rms_inv = AccumT::from((variance + epsilon).to_f32().unwrap().sqrt().recip()).unwrap();

        // Normalization and scaling
        for i in 0..element_count {
            let input_val = if residual_add {
                unsafe { AccumT::from(*shortcut.unwrap().add(batch_offset + i)).unwrap() }
            } else {
                unsafe { AccumT::from(*input.add(batch_offset + i)).unwrap() }
            };
            let mut normalized: AccumT = (input_val - mean) * rms_inv;
            if has_scales {
                let scale_val = unsafe { AccumT::from(*scales.unwrap().add(affine_offset + i)).unwrap() };
                let scale_with_offset = scale_val + scale_offset;
                normalized = if full_layer {
                    normalized * scale_with_offset
                } else {
                    let product = OutputT::from(normalized).unwrap() * OutputT::from(scale_with_offset).unwrap();
                    AccumT::from(product).unwrap()
                };
            }
            if !use_hadamard {
                normalized = AccumT::from(OutputT::from(normalized).unwrap()).unwrap();
            }
            if has_biases {
                normalized = normalized + unsafe { AccumT::from(*biases.unwrap().add(affine_offset + i)).unwrap() };
            }
            row[i] = normalized;
        }

        // Input RHT like the Metal kernel: apply the factors, then transform each block
        if let Some(factors) = hadamard_factors {
            for block_start in (0..element_count).step_by(hadamard_size as usize) {
                for (lane, value) in block.iter_mut().enumerate() {
                    let factor = unsafe { *factors.add(block_start + lane) } as f32;
                    *value = row[block_start + lane].to_f32().unwrap() * factor;
                }
                hadamard_transform(&mut block);
                for (lane, &value) in block.iter().enumerate() {
                    row[block_start + lane] = AccumT::from(value).unwrap();
                }
            }
        }

        for (i, &value) in row.iter().enumerate() {
            unsafe { *output.add(batch_offset + i) = OutputT::from(value).unwrap() };
        }
        if let (Some(weights), Some(dots)) = (injection_weights, injection_dots) {
            let dots = unsafe { dots.add(batch * simdgroups * 4) };
            for i in 0..simdgroups * 4 {
                unsafe { *dots.add(i) = 0.0 };
            }
            for (i, &value) in row.iter().enumerate() {
                let value = OutputT::from(value).unwrap().to_f32().unwrap();
                let simdgroup = i % (NORMALIZATION_THREADS * 4) / (SIMD_SIZE * 4);
                for output_index in 0..4 {
                    let weight =
                        unsafe { *weights.add(output_index * mixture_size * element_count + affine_offset + i) };
                    unsafe { *dots.add(simdgroup * 4 + output_index) += value * weight.to_f32().unwrap() };
                }
            }
        }
    }
}
