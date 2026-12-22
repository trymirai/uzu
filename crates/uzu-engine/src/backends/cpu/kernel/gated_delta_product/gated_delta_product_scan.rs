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

/// Runs one projected row through the `[heads, VALUE_HEAD_DIM, HEAD_DIM]` state and returns its `[heads,
/// VALUE_HEAD_DIM]` output.
pub(super) fn advance(
    row: &[bf16],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    steps: usize,
) -> Vec<f32> {
    let heads = a_log.len();
    let keys = heads * HEAD_DIM;
    let values = keys + heads * steps * HEAD_DIM;
    let strengths = values + heads * (steps + 1) * VALUE_HEAD_DIM;
    let decays = strengths + heads * steps;
    let mut output = Vec::with_capacity(heads * VALUE_HEAD_DIM);
    for (head, state) in state.chunks_exact_mut(VALUE_HEAD_DIM * HEAD_DIM).enumerate() {
        let decay = (-a_log[head].exp() * (row[decays + head].to_f32() + dt_bias[head]).exp().ln_1p()).exp();
        state.iter_mut().for_each(|value| *value *= decay);
        for step in head * steps..(head + 1) * steps {
            let k = normalized(&row[keys + step * HEAD_DIM..][..HEAD_DIM]);
            let v = &row[values + step * VALUE_HEAD_DIM..][..VALUE_HEAD_DIM];
            let strength = 1.0 / (1.0 + (-row[strengths + step].to_f32()).exp());
            for (state_row, v) in state.chunks_exact_mut(HEAD_DIM).zip(v) {
                let delta = strength * (v.to_f32() - dot(state_row, &k));
                state_row.iter_mut().zip(&k).for_each(|(value, k)| *value += k * delta);
            }
        }
        let q = normalized(&row[head * HEAD_DIM..][..HEAD_DIM]);
        output.extend(state.chunks_exact(HEAD_DIM).map(|state_row| dot(state_row, &q) / (HEAD_DIM as f32).sqrt()));
    }
    output
}

pub(super) const fn state_len(heads: usize) -> usize {
    heads * VALUE_HEAD_DIM * HEAD_DIM
}

#[kernel(GatedDeltaProductScan)]
pub fn gated_delta_product_scan(
    projected: *const bf16,
    a_log: *const f32,
    dt_bias: *const f32,
    state: *mut f32,
    #[optional(!accepts)] output: Option<*mut f32>,
    #[optional(accepts)] accepted: Option<*const u32>,
    num_heads: u32,
    row_stride: u32,
    token_count: u32,
    #[specialize] steps: u32,
    #[specialize] accepts: bool,
) {
    let [heads, stride, tokens, steps] = [num_heads, row_stride, token_count, steps].map(|value| value as usize);
    assert_eq!(accepts, accepted.is_some());
    unsafe {
        let a_log = std::slice::from_raw_parts(a_log, heads);
        let dt_bias = std::slice::from_raw_parts(dt_bias, heads);
        let state = std::slice::from_raw_parts_mut(state, state_len(heads));
        for token in 0..tokens {
            let index = accepted.map_or(token, |accepted| *accepted.add(token) as usize);
            let row = std::slice::from_raw_parts(projected.add(index * stride), stride);
            let result = advance(row, a_log, dt_bias, state, steps);
            if let Some(output) = output {
                output.add(token * result.len()).copy_from_nonoverlapping(result.as_ptr(), result.len());
            }
        }
    }
}
