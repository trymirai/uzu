use half::bf16;
use uzu_engine_macros::kernel;

#[kernel(WideResidualExpand)]
pub fn wide_residual_expand(
    input: *const bf16,
    stream: *mut f32,
    model_dim: u32,
    stream_count: u32,
    batch_dim: u32,
) {
    let (model_dim, stream_count) = (model_dim as usize, stream_count as usize);
    for row_stream in 0..batch_dim as usize * stream_count {
        for channel in 0..model_dim {
            unsafe {
                *stream.add(row_stream * model_dim + channel) =
                    (*input.add(row_stream / stream_count * model_dim + channel)).to_f32();
            }
        }
    }
}
