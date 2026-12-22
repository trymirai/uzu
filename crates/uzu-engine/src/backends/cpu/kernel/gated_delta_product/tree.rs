use half::bf16;
use uzu_engine_macros::kernel;

use super::gated_delta_product_scan::{advance, state_len};
use crate::backends::common::gpu_types::{
    activation_type::activation_silu_alpha,
    gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
    trie::TrieNode,
};

const TAPS: usize = CONV_STATE_TAPS as usize;

#[kernel(GatedDeltaProductTreeConv)]
pub fn gated_delta_product_tree_conv(
    projected: *const bf16,
    nodes: *const TrieNode,
    weight: *const f32,
    state: *const f32,
    convolved: *mut bf16,
    conv_dim: u32,
    row_stride: u32,
    node_count: u32,
) {
    let [conv_dim, stride] = [conv_dim, row_stride].map(|value| value as usize);
    for node in 0..node_count as usize {
        for channel in 0..stride {
            unsafe {
                let mut value = (*projected.add(node * stride + channel)).to_f32();
                if channel < conv_dim {
                    let weight = weight.add(channel * CONV_KERNEL_SIZE as usize);
                    value *= *weight.add(TAPS);
                    let mut row = (*nodes.add(node)).parent;
                    for tap in (0..TAPS).rev() {
                        let input = if row < 0 {
                            *state.add(channel * TAPS + (TAPS as i32 + row) as usize)
                        } else {
                            (*projected.add(row as usize * stride + channel)).to_f32()
                        };
                        value += *weight.add(tap) * input;
                        row = if row < 0 {
                            row - 1
                        } else {
                            (*nodes.add(row as usize)).parent
                        };
                    }
                    value = activation_silu_alpha(value, 1.0);
                }
                *convolved.add(node * stride + channel) = bf16::from_f32(value);
            }
        }
    }
}

#[kernel(GatedDeltaProductTreeScan)]
pub fn gated_delta_product_tree_scan(
    convolved: *const bf16,
    nodes: *const TrieNode,
    a_log: *const f32,
    dt_bias: *const f32,
    state: *const f32,
    output: *mut f32,
    num_heads: u32,
    row_stride: u32,
    node_count: u32,
    #[specialize] steps: u32,
) {
    let [heads, stride, steps] = [num_heads, row_stride, steps].map(|value| value as usize);
    unsafe {
        let a_log = std::slice::from_raw_parts(a_log, heads);
        let dt_bias = std::slice::from_raw_parts(dt_bias, heads);
        for node in 0..node_count as usize {
            let path: Vec<usize> =
                std::iter::successors(Some(node), |&row| usize::try_from((*nodes.add(row)).parent).ok()).collect();
            let mut state = std::slice::from_raw_parts(state, state_len(heads)).to_vec();
            for &row in path.iter().rev() {
                let row_values = std::slice::from_raw_parts(convolved.add(row * stride), stride);
                let result = advance(row_values, a_log, dt_bias, &mut state, steps);
                if row == node {
                    output.add(node * result.len()).copy_from_nonoverlapping(result.as_ptr(), result.len());
                }
            }
        }
    }
}

#[kernel(GatedDeltaProductConvAccept)]
pub fn gated_delta_product_conv_accept(
    projected: *const bf16,
    accepted: *const u32,
    state: *mut f32,
    row_stride: u32,
    accepted_count: u32,
    conv_dim: u32,
) {
    let [stride, count] = [row_stride, accepted_count].map(|value| value as usize);
    for channel in 0..conv_dim as usize {
        unsafe {
            let taps = std::slice::from_raw_parts_mut(state.add(channel * TAPS), TAPS);
            let committed = taps.to_vec();
            let inputs =
                (0..count).map(|index| (*projected.add(*accepted.add(index) as usize * stride + channel)).to_f32());
            for (tap, input) in taps.iter_mut().zip(committed.into_iter().chain(inputs).skip(count)) {
                *tap = input;
            }
        }
    }
}
