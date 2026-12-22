use half::bf16;
use uzu_engine_macros::kernel;

use crate::backends::common::gpu_types::activation_type::activation_silu_alpha;

#[kernel(GatedDeltaProductGateNorm)]
pub fn gated_delta_product_gate_norm(
    values: *const f32,
    projected: *const bf16,
    scales: *const f32,
    output: *mut bf16,
    num_heads: u32,
    value_head_dim: u32,
    gate_offset: u32,
    row_stride: u32,
    norm_epsilon: f32,
    token_count: u32,
) {
    let [heads, value_dim, gate_offset, stride, tokens] =
        [num_heads, value_head_dim, gate_offset, row_stride, token_count].map(|value| value as usize);
    for token in 0..tokens {
        for head in 0..heads {
            let first = head * value_dim;
            let gated: Vec<f32> = (first..first + value_dim)
                .map(|channel| unsafe {
                    let gate = (*projected.add(token * stride + gate_offset + channel)).to_f32();
                    *values.add(token * heads * value_dim + channel) * activation_silu_alpha(gate, 1.0)
                })
                .collect();
            let mean_square = gated.iter().map(|value| value * value).sum::<f32>() / value_dim as f32;
            let inverse_rms = (mean_square + norm_epsilon).sqrt().recip();
            for (index, value) in gated.iter().enumerate() {
                unsafe {
                    *output.add(token * heads * value_dim + first + index) =
                        bf16::from_f32(value * inverse_rms * *scales.add(first + index));
                }
            }
        }
    }
}
