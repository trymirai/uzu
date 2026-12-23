use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(TapMix)]
#[variants(T, bf16)]
pub fn tap_mix<T: DataTypeRepr + Float>(
    taps: *const T,
    tap_weights: *const f32,
    output: *mut f32,
    tap_count: u32,
    model_dim: u32,
    row_count: u32,
) {
    let (tap_count, model_dim) = (tap_count as usize, model_dim as usize);
    for row in 0..row_count as usize {
        for channel in 0..model_dim {
            let sum = (0..tap_count)
                .map(|tap| unsafe {
                    (*taps.add((row * tap_count + tap) * model_dim + channel)).to_f32().unwrap()
                        * *tap_weights.add(tap * model_dim + channel)
                })
                .sum();
            unsafe { *output.add(row * model_dim + channel) = sum };
        }
    }
}
