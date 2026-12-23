use half::bf16;
use uzu_engine_macros::kernel;

#[kernel(GatedResidualExpand)]
pub fn gated_residual_expand(
    input: *const bf16,
    output: *mut bf16,
    #[specialize] model_dim: u32,
    #[specialize] stream_count: u32,
    batch_dim: u32,
) {
    let model_dim = model_dim as usize;
    let stream_count = stream_count as usize;
    for row in 0..batch_dim as usize {
        let src = unsafe { input.add(row * model_dim) };
        for stream in 0..stream_count {
            let dst = unsafe { output.add((row * stream_count + stream) * model_dim) };
            unsafe { std::ptr::copy_nonoverlapping(src, dst, model_dim) };
        }
    }
}
