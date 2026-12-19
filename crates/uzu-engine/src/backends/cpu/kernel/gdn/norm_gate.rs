use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{backends::common::gpu_types::activation_type::ActivationType, data_type::DataTypeRepr};

// In-place RMSNorm + output gate for DeltaNet prefill output.
//
// in_out:      [suffix_len, value_dim] — raw input, overwritten with final output
// in_proj:     [suffix_len, total_proj_dim] — for reading z values
// norm_weight: [head_v_dim]
//
// Per (token, head): in_out[i] = in_out[i] * inv_rms * norm_weight[i] * act(z[i])
// where inv_rms = rsqrt(mean(in_out^2) + epsilon)
// and z is at in_proj[token * total_proj_dim + conv_dim + hv * head_v_dim + i]
#[kernel(DeltaNetNormGate)]
#[variants(T, f32, bf16)]
pub fn delta_net_norm_gate<T: DataTypeRepr + Float>(
    in_out: *mut T,
    in_proj: *const T,
    norm_weight: *const f32,
    #[optional(hadamard_size != 0)] q_out: Option<*mut i8>,
    #[optional(hadamard_size != 0)] scales_out: Option<*mut f32>,
    #[optional(hadamard_size != 0)] rht_factors: Option<*const i32>,
    num_v_heads: u32,
    head_v_dim: u32,
    value_dim: u32,
    conv_dim: u32,
    total_proj_dim: u32,
    norm_epsilon: f32,
    activation_alpha: f32,
    suffix_len: u32,
    #[specialize] act_type: ActivationType,
    #[specialize] hadamard_size: u32,
) {
    let _ = (q_out, scales_out, rht_factors);
    debug_assert_eq!(hadamard_size, 0);
    let in_out_ptr = in_out as *const T;
    let num_v_heads = num_v_heads as usize;
    let head_v_dim = head_v_dim as usize;
    let value_dim = value_dim as usize;
    let conv_dim = conv_dim as usize;
    let total_proj_dim = total_proj_dim as usize;
    let suffix_len = suffix_len as usize;

    for token in 0..suffix_len {
        for hv in 0..num_v_heads {
            let base = token * value_dim + hv * head_v_dim;

            let mut sumsq = 0.0f32;
            for i in 0..head_v_dim {
                let val = unsafe { (*in_out_ptr.add(base + i)).to_f32().unwrap() };
                sumsq += val * val;
            }
            let inv_rms = 1.0 / (sumsq / head_v_dim as f32 + norm_epsilon).sqrt();

            for i in 0..head_v_dim {
                let o_i = unsafe { (*in_out_ptr.add(base + i)).to_f32().unwrap() };
                let norm_w = unsafe { *norm_weight.add(i) };
                let z_idx = token * total_proj_dim + conv_dim + hv * head_v_dim + i;
                let z_i = unsafe { (*in_proj.add(z_idx)).to_f32().unwrap() };
                let z_gate = act_type.activate(z_i, activation_alpha);
                let final_val = o_i * inv_rms * norm_w * z_gate;
                unsafe {
                    *in_out.add(base + i) = T::from(final_val).unwrap();
                }
            }
        }
    }
}
