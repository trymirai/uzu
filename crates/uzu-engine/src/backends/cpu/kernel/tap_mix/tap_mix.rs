use half::{bf16, f16};
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(TapMix)]
#[variants(T, f32, f16, bf16)]
pub fn tap_mix<T: DataTypeRepr + Float>(
    taps: *const T,
    tap_weights: *const f32,
    output: *mut f32,
    tap_count: u32,
    model_dim: u32,
    length: u32,
) {
    let tap_count = tap_count as usize;
    let model_dim = model_dim as usize;
    for position in 0..length as usize {
        let row = position / model_dim;
        let channel = position % model_dim;
        let sum = (0..tap_count)
            .map(|tap| unsafe {
                (*taps.add((row * tap_count + tap) * model_dim + channel)).to_f32().unwrap()
                    * *tap_weights.add(tap * model_dim + channel)
            })
            .sum();
        unsafe { *output.add(position) = sum };
    }
}
