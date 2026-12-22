use half::bf16;
use uzu_engine_macros::kernel;

const HEAD_DIM: usize = 128;
const VALUE_HEAD_DIM: usize = 64;

fn normalized(row: &[bf16]) -> Vec<f32> {
    let values: Vec<f32> = row.iter().map(|value| value.to_f32()).collect();
    let inverse_norm = (values.iter().map(|value| value * value).sum::<f32>() + 1e-6).sqrt().recip();
    values.iter().map(|value| value * inverse_norm).collect()
}

fn dot(
    a: &[f32],
    b: &[f32],
) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[kernel(GatedDeltaProductScan)]
pub fn gated_delta_product_scan(
    projected: *const bf16,
    a_log: *const f32,
    dt_bias: *const f32,
    state: *mut f32,
    output: *mut f32,
    num_heads: u32,
    row_stride: u32,
    token_count: u32,
    #[specialize] steps: u32,
) {
    let [heads, stride, tokens, steps] = [num_heads, row_stride, token_count, steps].map(|value| value as usize);
    let value_dim = VALUE_HEAD_DIM;
    let keys = heads * HEAD_DIM;
    let values = keys + heads * steps * HEAD_DIM;
    let strengths = values + heads * (steps + 1) * value_dim;
    let decays = strengths + heads * steps;
    for token in 0..tokens {
        let row = unsafe { std::slice::from_raw_parts(projected.add(token * stride), decays + heads) };
        for head in 0..heads {
            let (a_log, dt_bias) = unsafe { (*a_log.add(head), *dt_bias.add(head)) };
            let decay = (-a_log.exp() * (row[decays + head].to_f32() + dt_bias).exp().ln_1p()).exp();
            let state =
                unsafe { std::slice::from_raw_parts_mut(state.add(head * value_dim * HEAD_DIM), value_dim * HEAD_DIM) };
            state.iter_mut().for_each(|value| *value *= decay);
            for step in 0..steps {
                let k = normalized(&row[keys + (head * steps + step) * HEAD_DIM..][..HEAD_DIM]);
                let v = &row[values + (head * steps + step) * value_dim..][..value_dim];
                let strength = 1.0 / (1.0 + (-row[strengths + head * steps + step].to_f32()).exp());
                for (state_row, v) in state.chunks_exact_mut(HEAD_DIM).zip(v) {
                    let delta = strength * (v.to_f32() - dot(state_row, &k));
                    state_row.iter_mut().zip(&k).for_each(|(value, k)| *value += k * delta);
                }
            }
            let q = normalized(&row[head * HEAD_DIM..][..HEAD_DIM]);
            for (index, state_row) in state.chunks_exact(HEAD_DIM).enumerate() {
                let result = dot(state_row, &q) / (HEAD_DIM as f32).sqrt();
                unsafe { *output.add((token * heads + head) * value_dim + index) = result };
            }
        }
    }
}
