use half::bf16;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef,
            gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
            kernel::gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
        },
        cpu::{
            Cpu,
            command_buffer::CpuCommandBufferEncoding,
            context::CpuContext,
            error::CpuError,
            kernel::activation_transform::{apply_signs, hadamard_transform},
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

fn buffer_ptr<T>(
    view: impl BufferRef<Cpu>,
    command_buffer: &mut CpuCommandBufferEncoding,
) -> SendPtr<T> {
    let (buffer, range) = view.parts();
    SendPtr(command_buffer.retain_and_address(buffer).as_ptr().cast::<u8>().wrapping_byte_add(range.start).cast::<T>())
}

fn buffer_ptr_mut<T>(
    view: impl BufferMut<Cpu>,
    command_buffer: &mut CpuCommandBufferEncoding,
) -> SendPtrMut<T> {
    let (buffer, range) = view.parts();
    SendPtrMut(
        command_buffer.retain_and_address(buffer).as_ptr().cast::<u8>().wrapping_byte_add(range.start).cast::<T>(),
    )
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn input_rht32(
    values: &[f32],
    signs: &[u32],
) -> Vec<f32> {
    let mut out = values.to_vec();
    apply_signs(&mut out, signs);
    for block in out.as_chunks_mut::<32>().0 {
        hadamard_transform(block);
    }
    out
}

fn output_rht32(
    values: &mut [f32],
    signs: &[u32],
) {
    for block in values.as_chunks_mut::<32>().0 {
        hadamard_transform(block);
    }
    apply_signs(values, signs);
}

fn project_bf16(
    input: &[f32],
    weights: &[bf16],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    (0..out_dim)
        .map(|row| {
            let w_row = &weights[row * in_dim..(row + 1) * in_dim];
            input.iter().zip(w_row).map(|(&x, &w)| x * w.to_f32()).sum()
        })
        .collect()
}

fn project_int8_h32(
    input: &[f32],
    weights: &[u8],
    scales: &[bf16],
    input_signs: &[u32],
    output_signs: &[u32],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    const GROUP_SIZE: usize = 64;
    let rotated = input_rht32(input, input_signs);
    let mut out = vec![0.0f32; out_dim];
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights[row * in_dim..(row + 1) * in_dim];
        let mut acc = 0.0f32;
        for (g, (x_grp, w_grp)) in rotated.chunks(GROUP_SIZE).zip(w_row.chunks(GROUP_SIZE)).enumerate() {
            let scale = scales[g * out_dim + row].to_f32();
            let dot: f32 = x_grp.iter().zip(w_grp).map(|(&x, &code)| x * (f32::from(code) - 128.0)).sum();
            acc += scale * dot;
        }
        *dst = acc;
    }
    output_rht32(&mut out, output_signs);
    out
}

pub struct CpuGatedResidualReadKernel {
    model_dim: usize,
    stream_count: usize,
    low_rank_dim: usize,
    norm_epsilon: f32,
    norm_scale_offset: f32,
    has_write_gate: bool,
    has_output_rht: bool,
    weights_format: GatedResidualWeightsFormat,
}

impl GatedResidualReadKernel<Cpu> for CpuGatedResidualReadKernel {
    fn new(
        _context: &CpuContext,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, CpuError> {
        Ok(Self {
            model_dim: model_dim as usize,
            stream_count: stream_count as usize,
            low_rank_dim: low_rank_dim as usize,
            norm_epsilon,
            norm_scale_offset,
            has_write_gate,
            has_output_rht,
            weights_format,
        })
    }

    fn encode(
        &self,
        stream: impl BufferMut<Cpu>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<Cpu>, impl BufferRef<Cpu>>>,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, Cpu>,
        output: &mut <Cpu as Backend>::ScratchBuffer,
        write_gates: Option<&mut <Cpu as Backend>::ScratchBuffer>,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        let batch_dim = batch_dim as usize;
        let model_dim = self.model_dim;
        let stream_count = self.stream_count;
        let stream_dim = stream_count * model_dim;
        let low_rank_dim = self.low_rank_dim;
        let norm_epsilon = self.norm_epsilon;
        let norm_scale_offset = self.norm_scale_offset;
        let weights_format = self.weights_format;

        let stream_ptr = buffer_ptr_mut::<bf16>(stream, command_buffer);
        let pending_ptrs = pending_write
            .map(|p| (buffer_ptr::<f32>(p.write_gates, command_buffer), buffer_ptr::<bf16>(p.update, command_buffer)));
        let output_ptr = buffer_ptr_mut::<bf16>(output, command_buffer);
        let norm_scales_ptr = buffer_ptr::<f32>(weights.norm_scales, command_buffer);
        let down_w_ptr = buffer_ptr::<u8>(weights.down_weights, command_buffer);
        let down_s_ptr = weights.down_scales.map(|b| buffer_ptr::<bf16>(b, command_buffer));
        let down_in_ptr = weights.down_input_signs.map(|b| buffer_ptr::<u32>(b, command_buffer));
        let down_out_ptr = weights.down_output_signs.map(|b| buffer_ptr::<u32>(b, command_buffer));
        let up_w_ptr = buffer_ptr::<u8>(weights.up_weights, command_buffer);
        let up_s_ptr = weights.up_scales.map(|b| buffer_ptr::<bf16>(b, command_buffer));
        let up_in_ptr = weights.up_input_signs.map(|b| buffer_ptr::<u32>(b, command_buffer));
        let up_out_ptr = weights.up_output_signs.map(|b| buffer_ptr::<u32>(b, command_buffer));
        let write_w_ptr =
            self.has_write_gate.then(|| buffer_ptr::<bf16>(weights.write_weights.unwrap(), command_buffer));
        let write_g_ptr = self.has_write_gate.then(|| buffer_ptr_mut::<f32>(write_gates.unwrap(), command_buffer));
        let out_rht_ptr =
            self.has_output_rht.then(|| buffer_ptr::<u32>(weights.output_rht_signs.unwrap(), command_buffer));

        command_buffer.push_command(move || {
            let stream_all = unsafe { std::slice::from_raw_parts_mut(stream_ptr.as_ptr(), batch_dim * stream_dim) };
            let pending = pending_ptrs.map(|(g_ptr, u_ptr)| unsafe {
                (
                    std::slice::from_raw_parts(g_ptr.as_ptr(), batch_dim * stream_count),
                    std::slice::from_raw_parts(u_ptr.as_ptr(), batch_dim * model_dim),
                )
            });
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr.as_ptr(), batch_dim * model_dim) };
            let norm_scales = unsafe { std::slice::from_raw_parts(norm_scales_ptr.as_ptr(), stream_dim) };
            let write_w =
                write_w_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), stream_count * stream_dim) });
            let mut write_g_out =
                write_g_ptr.map(|p| unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), batch_dim * stream_count) });
            let out_rht = out_rht_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), model_dim / 32) });

            let inv_streams = 1.0f32 / stream_count as f32;
            let mut xn = vec![0.0f32; stream_dim];

            for token in 0..batch_dim {
                let raw = &mut stream_all[token * stream_dim..(token + 1) * stream_dim];

                // 0. Optional fused pending write: stream[t, s] += prev_write_gates[t, s] * prev_update[t].
                if let Some((prev_gates, prev_upd)) = pending {
                    let upd = &prev_upd[token * model_dim..(token + 1) * model_dim];
                    for s in 0..stream_count {
                        let gate = prev_gates[token * stream_count + s];
                        let dst = &mut raw[s * model_dim..(s + 1) * model_dim];
                        for i in 0..model_dim {
                            dst[i] = bf16::from_f32(gate.mul_add(upd[i].to_f32(), dst[i].to_f32()));
                        }
                    }
                }

                // 1. GroupRMSNorm: normalize each stream separately.
                for s in 0..stream_count {
                    let src = &raw[s * model_dim..(s + 1) * model_dim];
                    let sc = &norm_scales[s * model_dim..(s + 1) * model_dim];
                    let dst = &mut xn[s * model_dim..(s + 1) * model_dim];
                    let mean_sq: f32 = src.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / model_dim as f32;
                    let inv_rms = (mean_sq + norm_epsilon).sqrt().recip();
                    for i in 0..model_dim {
                        dst[i] = bf16::from_f32(src[i].to_f32() * inv_rms * (sc[i] + norm_scale_offset)).to_f32();
                    }
                }

                // 2. Low-rank gate: g = sigmoid(W_up * silu(W_down * xn / n)).
                let (down_out, up_out) = match weights_format {
                    GatedResidualWeightsFormat::Bf16 => {
                        let down_w = unsafe {
                            std::slice::from_raw_parts(down_w_ptr.as_ptr().cast::<bf16>(), low_rank_dim * stream_dim)
                        };
                        let up_w = unsafe {
                            std::slice::from_raw_parts(up_w_ptr.as_ptr().cast::<bf16>(), stream_dim * low_rank_dim)
                        };
                        let down = project_bf16(&xn, down_w, low_rank_dim, stream_dim);
                        let h: Vec<f32> = down
                            .iter()
                            .map(|&v| {
                                let x = v * inv_streams;
                                bf16::from_f32(x * sigmoid(x)).to_f32()
                            })
                            .collect();
                        let up = project_bf16(&h, up_w, stream_dim, low_rank_dim);
                        (down, up)
                    },
                    GatedResidualWeightsFormat::Int8H32 => {
                        let down_w =
                            unsafe { std::slice::from_raw_parts(down_w_ptr.as_ptr(), low_rank_dim * stream_dim) };
                        let down_s = unsafe {
                            std::slice::from_raw_parts(
                                down_s_ptr.unwrap().as_ptr(),
                                stream_dim.div_ceil(64) * low_rank_dim,
                            )
                        };
                        let down_in =
                            unsafe { std::slice::from_raw_parts(down_in_ptr.unwrap().as_ptr(), stream_dim / 32) };
                        let down_out_s =
                            unsafe { std::slice::from_raw_parts(down_out_ptr.unwrap().as_ptr(), low_rank_dim / 32) };

                        let up_w = unsafe { std::slice::from_raw_parts(up_w_ptr.as_ptr(), stream_dim * low_rank_dim) };
                        let up_s = unsafe {
                            std::slice::from_raw_parts(
                                up_s_ptr.unwrap().as_ptr(),
                                low_rank_dim.div_ceil(64) * stream_dim,
                            )
                        };
                        let up_in =
                            unsafe { std::slice::from_raw_parts(up_in_ptr.unwrap().as_ptr(), low_rank_dim / 32) };
                        let up_out_s =
                            unsafe { std::slice::from_raw_parts(up_out_ptr.unwrap().as_ptr(), stream_dim / 32) };

                        let down = project_int8_h32(&xn, down_w, down_s, down_in, down_out_s, low_rank_dim, stream_dim);
                        let h: Vec<f32> = down
                            .iter()
                            .map(|&v| {
                                let x = v * inv_streams;
                                bf16::from_f32(x * sigmoid(x)).to_f32()
                            })
                            .collect();
                        let up = project_int8_h32(&h, up_w, up_s, up_in, up_out_s, stream_dim, low_rank_dim);
                        (down, up)
                    },
                };
                let _ = down_out;

                // 3. Stream mix: x_in = mean_j(sigmoid(up_j) * xn_j), plus optional downstream H32 input RHT.
                let mut mixed = vec![0.0f32; model_dim];
                for s in 0..stream_count {
                    let xn_s = &xn[s * model_dim..(s + 1) * model_dim];
                    let up_s = &up_out[s * model_dim..(s + 1) * model_dim];
                    for d in 0..model_dim {
                        mixed[d] += sigmoid(up_s[d]) * xn_s[d];
                    }
                }
                for v in &mut mixed {
                    *v *= inv_streams;
                }
                if let Some(signs) = out_rht {
                    mixed = input_rht32(&mixed, signs);
                }
                let dst = &mut output[token * model_dim..(token + 1) * model_dim];
                for (o, v) in dst.iter_mut().zip(mixed) {
                    *o = bf16::from_f32(v);
                }

                // 4. Optional write gates: s = 2 * sigmoid(W_write * xn / n).
                if let (Some(w_write), Some(dst_g)) = (write_w, write_g_out.as_deref_mut()) {
                    let logits = project_bf16(&xn, w_write, stream_count, stream_dim);
                    for (dst, logit) in dst_g[token * stream_count..(token + 1) * stream_count].iter_mut().zip(logits) {
                        *dst = 2.0 * sigmoid(logit * inv_streams);
                    }
                }
            }
        });

        Ok(())
    }
}
