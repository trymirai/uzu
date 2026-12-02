use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{backends::common::gpu_types::gdn_conv::CONV_STATE_TAPS, data_type::DataTypeRepr};

// Keep the latest raw inputs after accept.
#[kernel(ConvStateAdvance)]
#[variants(T, bf16)]
pub fn conv_state_advance<T: DataTypeRepr + Float>(
    in_proj: *const T,
    accepted_indices: *const u32,
    conv_state: *mut f32,
    accepted_len: u32,
    total_proj_dim: u32,
    conv_dim: u32,
) {
    let taps = CONV_STATE_TAPS as usize;
    for channel in 0..conv_dim as usize {
        let state = unsafe { std::slice::from_raw_parts_mut(conv_state.add(channel * taps), taps) };
        let old_state: [f32; CONV_STATE_TAPS as usize] = (*state).try_into().unwrap();
        for (tap, value) in state.iter_mut().enumerate() {
            let position = accepted_len as usize + tap;
            *value = if position < taps {
                old_state[position]
            } else {
                let node = unsafe { *accepted_indices.add(position - taps) } as usize;
                unsafe { (*in_proj.add(node * total_proj_dim as usize + channel)).to_f32().unwrap() }
            };
        }
    }
}
