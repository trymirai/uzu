use half::bf16;
use uzu_engine_macros::kernel;

#[kernel(GatedResidualWrite)]
pub fn gated_residual_write(
    stream: *mut bf16,
    write_gates: *const f32,
    update: *const bf16,
    #[specialize] model_dim: u32,
    #[specialize] stream_count: u32,
    batch_dim: u32,
) {
    let model_dim = model_dim as usize;
    let stream_count = stream_count as usize;
    for row in 0..batch_dim as usize {
        for s in 0..stream_count {
            let row_stream = row * stream_count + s;
            let gate = unsafe { *write_gates.add(row_stream) };
            let stream_row = unsafe { stream.add(row_stream * model_dim) };
            let update_row = unsafe { update.add(row * model_dim) };
            for ch in 0..model_dim {
                let cur = unsafe { *stream_row.add(ch) }.to_f32();
                let upd = unsafe { *update_row.add(ch) }.to_f32();
                unsafe { *stream_row.add(ch) = bf16::from_f32(cur + gate * upd) };
            }
        }
    }
}
