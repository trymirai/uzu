use std::collections::HashMap;

use half::bf16;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
                trellis::TrellisCodebook,
            },
            kernel::{
                matmul::TrellisFormat,
                moe::{MoeExpertActivation, MoeKernel, MoeTreeSet, MoeTreeSetParameters},
            },
        },
        cpu::{
            Cpu,
            buffer::CpuBufferExt,
            command_buffer::CpuCommandBufferEncoding,
            context::CpuContext,
            error::CpuError,
            kernel::{activation_transform::hadamard_transform, matmul::reference::WeightData},
        },
    },
    utils::pointers::{SendPtr, SendPtrMut},
};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn expert_activation(
    mut up: f32,
    mut gate: f32,
    activation: MoeExpertActivation,
) -> f32 {
    if let Some((min, max)) = activation.gate_clipping {
        gate = gate.max(min).min(max);
    }
    if let Some((min, max)) = activation.up_clipping {
        up = up.max(min).min(max);
    }
    if let Some(cap) = activation.up_soft_cap {
        up = cap * (up / cap).tanh();
    }
    let activated = match activation.gate_soft_cap {
        Some(cap) => cap * (gate / cap).tanh() * sigmoid(activation.alpha * gate),
        None => activation.act_type.activate(gate, activation.alpha),
    };
    up * activated
}

fn hadamard32_in_place(values: &mut [f32]) {
    for block in values.as_chunks_mut::<32>().0 {
        super::activation_transform::hadamard_transform(block);
    }
}

fn kronecker_rotate(
    values: &[f32],
    signs: &[i32],
) -> Vec<f32> {
    let mut rotated: Vec<f32> = values.iter().zip(signs).map(|(&v, &s)| v * s as f32).collect();
    hadamard_transform(&mut rotated);
    rotated.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
}

fn matvec(
    weights: &[f32],
    input: &[f32],
) -> Vec<f32> {
    weights.chunks_exact(input.len()).map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum()).collect()
}

fn u4_matvec(
    input: &[f32],
    weights: &[u8],
    scales: &[bf16],
    zero_points: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let groups = in_dim.div_ceil(64);
    let padded_out_dim = out_dim.div_ceil(4) * 4;
    let row_bytes = in_dim / 2;

    let mut out = vec![0.0f32; out_dim];
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights[row * row_bytes..][..row_bytes];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let scale = scales[g * padded_out_dim + row].to_f32();
            let zp_byte = zero_points[g * (padded_out_dim / 2) + row / 2];
            let zp = ((zp_byte >> (4 * (row & 1))) & 0xF) as f32;
            let k_start = g * 64;
            let k_end = (k_start + 64).min(in_dim);
            for k in k_start..k_end {
                let w_byte = w_row[k / 2];
                let nibble = ((w_byte >> (4 * (k & 1))) & 0xF) as f32;
                acc += input[k] * (nibble - zp) * scale;
            }
        }
        *dst = acc;
    }
    out
}

fn e4m3(bits: u8) -> f32 {
    let exponent = (bits >> 3) & 15;
    let mantissa = bits & 7;
    let value = match (exponent, mantissa) {
        (0, m) => f32::from(m) / 512.0,
        (15, 7) => f32::NAN,
        (e, m) => (8 + m) as f32 * 2.0f32.powi(i32::from(e) - 10),
    };
    if bits & 128 == 0 {
        value
    } else {
        -value
    }
}

struct ExpertProjection {
    weights: SendPtr<u8>,
    scales: SendPtr<u8>,
    zero_points: Option<SendPtr<u8>>,
    global_scales: Option<SendPtr<f32>>,
}

impl ExpertProjection {
    fn decode_trellis(
        &self,
        expert: usize,
        rows: usize,
        cols: usize,
        codebook: TrellisCodebook,
    ) -> Vec<f32> {
        let [offset, transition_bits] = unsafe { *self.zero_points.unwrap().as_ptr().cast::<[u32; 2]>().add(expert) };
        WeightData::Trellis {
            codes: SendPtr(self.weights.as_ptr().wrapping_add(offset as usize)),
            row_scales: SendPtr(self.scales.as_ptr().cast::<f32>().wrapping_add(expert * rows)),
            rows,
            format: TrellisFormat {
                vector_width: 2,
                transition_bits,
                restart_columns: None,
            },
            codebook,
        }
        .decode_trellis(cols)
    }

    fn matvec(
        &self,
        x: &[f32],
        expert: usize,
        rows: usize,
    ) -> Vec<f32> {
        let cols = x.len();
        let weight_bytes = rows * cols / 2;
        let w = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().add(expert * weight_bytes), weight_bytes) };
        if let Some(globals) = self.global_scales {
            const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
            let (input_groups, _) = x.as_chunks::<16>();
            let groups = input_groups.len();
            let scales =
                unsafe { std::slice::from_raw_parts(self.scales.as_ptr().add(expert * rows * groups), rows * groups) };
            let global = unsafe { *globals.as_ptr().add(expert) };
            return w
                .chunks_exact(cols / 2)
                .zip(scales.chunks_exact(groups))
                .map(|(row, scales)| {
                    let mut sum = 0.;
                    let (weight_groups, _) = row.as_chunks::<8>();
                    for ((group, &scale), inputs) in weight_groups.iter().zip(scales).zip(input_groups) {
                        let mut dot = 0.;
                        for (&byte, pair) in group.iter().zip(inputs.as_chunks::<2>().0) {
                            for (nibble, &input) in [byte & 15, byte >> 4].into_iter().zip(pair) {
                                let value = FP4[usize::from(nibble & 7)];
                                dot += input
                                    * if nibble & 8 != 0 {
                                        -value
                                    } else {
                                        value
                                    };
                            }
                        }
                        sum += dot * e4m3(scale);
                    }
                    sum * global
                })
                .collect();
        }
        let count = cols.div_ceil(64) * rows.next_multiple_of(4);
        let scales =
            unsafe { std::slice::from_raw_parts(self.scales.as_ptr().cast::<bf16>().add(expert * count), count) };
        let zeros = unsafe {
            std::slice::from_raw_parts(self.zero_points.unwrap().as_ptr().add(expert * count / 2), count / 2)
        };
        u4_matvec(x, w, scales, zeros, cols, rows)
    }
}

fn router_logits(
    input: &[f32],
    weights: &[bf16],
    router_bias: Option<&[bf16]>,
) -> Vec<f32> {
    let mut logits: Vec<f32> = weights
        .chunks_exact(input.len())
        .map(|row| input.iter().zip(row).map(|(&x, w)| x * w.to_f32()).sum())
        .collect();
    if let Some(bias) = router_bias {
        for (logit, &b) in logits.iter_mut().zip(bias.iter()) {
            *logit += b.to_f32();
        }
    }
    logits
}

fn route_token(
    routed_logits: &[f32],
    num_shared: usize,
    shared_score: f32,
    num_routed_active: usize,
    routing_mode: MoeRoutingMode,
    expert_bias: Option<&[f32]>,
    weight_scale: f32,
    allowed: Option<&[bool]>,
) -> Vec<(usize, f32)> {
    let mut active = Vec::with_capacity(num_shared + num_routed_active);
    for shared in 0..num_shared {
        active.push((shared, shared_score));
    }

    let num_routed = routed_logits.len();
    let mut gating = Vec::with_capacity(num_routed);
    let mut scores = Vec::with_capacity(num_routed);
    for (e, &logit) in routed_logits.iter().enumerate() {
        let (g, s) = match routing_mode {
            MoeRoutingMode::Softmax => (logit, logit),
            MoeRoutingMode::Sigmoid => {
                let s = sigmoid(logit);
                (s, s)
            },
            MoeRoutingMode::SigmoidBiasGating => {
                let s = sigmoid(logit);
                (s + expert_bias.unwrap()[e], s)
            },
            MoeRoutingMode::SigmoidBiasWeights => {
                let s = sigmoid(logit);
                (s, s + expert_bias.unwrap()[e])
            },
            MoeRoutingMode::SigmoidBiasBoth => {
                let s = sigmoid(logit) + expert_bias.unwrap()[e];
                (s, s)
            },
        };
        gating.push(g);
        scores.push(s);
    }

    let mut ranked: Vec<usize> = (0..num_routed).filter(|&e| allowed.is_none_or(|allowed| allowed[e])).collect();
    ranked.sort_by(|&a, &b| gating[b].total_cmp(&gating[a]).then(a.cmp(&b)));
    let winners = &ranked[..num_routed_active];

    match routing_mode {
        MoeRoutingMode::Softmax => {
            let max_logit = scores[winners[0]];
            let exps: Vec<f32> = winners.iter().map(|&e| (scores[e] - max_logit).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (&e, w) in winners.iter().zip(exps) {
                active.push((num_shared + e, (w / sum) * weight_scale));
            }
        },
        _ => {
            let sum: f32 = winners.iter().map(|&e| scores[e]).sum();
            let denom = sum + 1e-6;
            for &e in winners {
                active.push((num_shared + e, (scores[e] / denom) * weight_scale));
            }
        },
    }
    active
}

/// The set of the tree expert rule (see [`MoeKernel::encode_tree_set`]) for the routed logits of each row (softmax
/// routing), computed in the order of the Metal kernel: values relative to each row's own top-k, gains summed over the
/// rows in order in f32, ties to the smaller expert. Returns the membership of each expert and the set size.
pub(crate) fn tree_set_choice(
    logits: &[Vec<f32>],
    node_weights: &[f32],
    num_routed_active: usize,
    parameters: MoeTreeSetParameters,
) -> (Vec<bool>, usize) {
    let k = num_routed_active;
    let experts = logits.first().map_or(0, Vec::len);
    let values: Vec<Vec<f32>> = logits
        .iter()
        .map(|row| {
            let mut ranked: Vec<usize> = (0..experts).collect();
            ranked.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let top = row[ranked[0]];
            let sum: f32 = ranked[..k].iter().map(|&e| (row[e] - top).exp()).sum();
            let norm = top + sum.ln();
            row.iter().map(|&s| (s - norm).exp()).collect()
        })
        .collect();
    let mut taken = vec![false; experts];
    // Each row's k largest values inside the set, ascending; the first is the row's threshold.
    let mut largest = vec![vec![0.0f32; k]; logits.len()];
    let mut size = 0;
    loop {
        let mut best: Option<(f32, usize)> = None;
        for expert in (0..experts).filter(|&e| !taken[e]) {
            let mut gain = 0.0f32;
            for ((row, weight), kept) in values.iter().zip(node_weights).zip(&largest) {
                gain += weight * (row[expert] - kept[0]).max(0.0);
            }
            if best.is_none_or(|(best_gain, _)| gain > best_gain) {
                best = Some((gain, expert));
            }
        }
        let Some((gain, expert)) = best else {
            break;
        };
        if size >= k && (gain < parameters.threshold || size >= parameters.max_set as usize) {
            break;
        }
        taken[expert] = true;
        size += 1;
        for (row, kept) in values.iter().zip(&mut largest) {
            let value = row[expert];
            if value > kept[0] {
                kept[0] = value;
                kept.sort_by(f32::total_cmp);
            }
        }
    }
    (taken, size)
}

fn buffer_ptr<T>(buf: impl BufferRef<Backend = Cpu>) -> SendPtr<T> {
    let (inner, range) = buf.parts();
    SendPtr(inner.cpu_address().as_ptr().cast::<T>().cast_const().wrapping_byte_add(range.start))
}

fn buffer_ptr_mut<T>(buf: impl BufferMut<Backend = Cpu>) -> SendPtrMut<T> {
    let (inner, range) = buf.parts();
    SendPtrMut(inner.cpu_address().as_ptr().cast::<T>().wrapping_byte_add(range.start))
}

pub struct CpuMoeKernel {
    model_dim: usize,
    hidden_dim: usize,
    num_shared_experts: usize,
    num_routed_total_experts: usize,
    num_routed_active_experts: usize,
    has_shared_gate: bool,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    weight_scale: f32,
    activation: MoeExpertActivation,
    expert_format: MoeExpertFormat,
}

impl MoeKernel for CpuMoeKernel {
    type Backend = Cpu;

    fn new(
        _context: &CpuContext,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
        expert_format: MoeExpertFormat,
    ) -> Result<Self, CpuError> {
        assert!(
            model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE)
                && hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE)
        );
        assert!(!has_shared_gate || num_shared_experts > 0);
        Ok(Self {
            model_dim: model_dim as usize,
            hidden_dim: hidden_dim as usize,
            num_shared_experts: num_shared_experts as usize,
            num_routed_total_experts: num_routed_total_experts as usize,
            num_routed_active_experts: num_routed_active_experts as usize,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
            expert_format,
        })
    }

    fn encode(
        &self,
        input: &<Cpu as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Cpu>,
        output: &mut <Cpu as Backend>::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        self.encode_tree_set(input, weights, output, batch_dim, None, command_buffer)
    }

    fn encode_tree_set(
        &self,
        input: &<Cpu as Backend>::ScratchBuffer,
        weights: MoeWeights<'_, Cpu>,
        output: &mut <Cpu as Backend>::ScratchBuffer,
        batch_dim: u32,
        tree_set: Option<MoeTreeSet<'_, Cpu>>,
        command_buffer: &mut CpuCommandBufferEncoding,
    ) -> Result<(), CpuError> {
        assert!(
            tree_set.is_none() || self.routing_mode == MoeRoutingMode::Softmax,
            "the tree rule needs softmax routing"
        );
        let tree_set = tree_set.map(|tree_set| {
            (buffer_ptr::<f32>(tree_set.node_weights), buffer_ptr_mut::<u32>(&mut *tree_set.stats), tree_set.parameters)
        });
        let batch_dim = batch_dim as usize;
        let model_dim = self.model_dim;
        let hidden_dim = self.hidden_dim;
        let num_shared = self.num_shared_experts;
        let num_routed = self.num_routed_total_experts;
        let num_routed_active = self.num_routed_active_experts;
        let has_shared_gate = self.has_shared_gate;
        let routing_mode = self.routing_mode;
        let weight_scale = self.weight_scale;
        let activation = self.activation;

        let input_ptr = buffer_ptr::<bf16>(input);
        let output_ptr = buffer_ptr_mut::<bf16>(output);
        let router_w_ptr = buffer_ptr::<bf16>(weights.router_weights);
        let router_bias_ptr = self.has_router_bias.then(|| buffer_ptr::<bf16>(weights.router_bias.unwrap()));
        let expert_bias_ptr = weights.expert_bias.map(buffer_ptr::<f32>);
        let gate_ptr = has_shared_gate.then(|| buffer_ptr::<bf16>(weights.gate_weights.unwrap()));
        let mirai_m = self.expert_format == MoeExpertFormat::MiraiM;
        let routed = (
            ExpertProjection {
                weights: buffer_ptr(weights.routed_up_weights),
                scales: buffer_ptr(weights.routed_up_scales),
                zero_points: weights.routed_up_zero_points.map(buffer_ptr),
                global_scales: weights.routed_up_global_scales.map(buffer_ptr),
            },
            ExpertProjection {
                weights: buffer_ptr(weights.routed_down_weights),
                scales: buffer_ptr(weights.routed_down_scales),
                zero_points: weights.routed_down_zero_points.map(buffer_ptr),
                global_scales: weights.routed_down_global_scales.map(buffer_ptr),
            },
        );
        let shared = (num_shared > 0).then(|| {
            (
                ExpertProjection {
                    weights: buffer_ptr(weights.shared_up_weights.unwrap()),
                    scales: buffer_ptr(weights.shared_up_scales.unwrap()),
                    zero_points: weights.shared_up_zero_points.map(buffer_ptr),
                    global_scales: weights.shared_up_global_scales.map(buffer_ptr),
                },
                ExpertProjection {
                    weights: buffer_ptr(weights.shared_down_weights.unwrap()),
                    scales: buffer_ptr(weights.shared_down_scales.unwrap()),
                    zero_points: weights.shared_down_zero_points.map(buffer_ptr),
                    global_scales: weights.shared_down_global_scales.map(buffer_ptr),
                },
            )
        });
        let up_output_signs = weights.up_output_signs.map(buffer_ptr::<i32>);
        let down_input_signs = weights.down_input_signs.map(buffer_ptr::<i32>);
        let down_output_signs = weights.down_output_signs.map(buffer_ptr::<i32>);
        let input_signs = weights.input_signs.map(buffer_ptr::<i32>);
        let codebooks = weights.codebooks.map(buffer_ptr::<[TrellisCodebook; 2]>);
        command_buffer.push_command(move || {
            let up_out_dim = 2 * hidden_dim;

            let input = unsafe { std::slice::from_raw_parts(input_ptr.as_ptr(), batch_dim * model_dim) };
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr.as_ptr(), batch_dim * model_dim) };
            let router_w = unsafe { std::slice::from_raw_parts(router_w_ptr.as_ptr(), num_routed * model_dim) };
            let router_bias = router_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_routed) });
            let expert_bias = expert_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_routed) });
            let gate = gate_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), model_dim) });
            let signs =
                |ptr: Option<SendPtr<i32>>, dim| ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), dim) });
            let up_signs = signs(up_output_signs, up_out_dim);
            let down_in_signs = signs(down_input_signs, hidden_dim);
            let down_out_signs = signs(down_output_signs, model_dim);
            let input_signs = signs(input_signs, model_dim);
            let mut trellis_experts = HashMap::new();
            let rows: Vec<Vec<f32>> = (0..batch_dim)
                .map(|token| input[token * model_dim..(token + 1) * model_dim].iter().map(|v| v.to_f32()).collect())
                .collect();
            let logits: Vec<Vec<f32>> = rows.iter().map(|x| router_logits(x, router_w, router_bias)).collect();
            let allowed = tree_set.map(|(node_weights, stats, parameters)| {
                let node_weights = unsafe { std::slice::from_raw_parts(node_weights.as_ptr(), batch_dim) };
                let (taken, size) = tree_set_choice(&logits, node_weights, num_routed_active, parameters);
                let own = |expert: usize| {
                    logits
                        .iter()
                        .any(|row| row.iter().filter(|&&other| other > row[expert]).count() < num_routed_active)
                };
                let owned = (0..num_routed).filter(|&expert| own(expert)).count();
                let stats = unsafe { std::slice::from_raw_parts_mut(stats.as_ptr(), 4) };
                stats[0] += size as u32;
                stats[1] += owned as u32;
                stats[3] += 1;
                (taken, parameters.apply, stats)
            });
            let mut routed_experts = vec![false; num_routed];
            for (token, (x, logits)) in rows.iter().zip(&logits).enumerate() {
                let shared_score =
                    gate.map_or(1.0, |gate| sigmoid(x.iter().zip(gate).map(|(v, w)| v * w.to_f32()).sum()));
                let active = route_token(
                    logits,
                    num_shared,
                    shared_score,
                    num_routed_active,
                    routing_mode,
                    expert_bias,
                    weight_scale,
                    allowed.as_ref().filter(|(_, apply, _)| *apply).map(|(taken, _, _)| taken.as_slice()),
                );
                for &(expert, _) in &active[num_shared..] {
                    routed_experts[expert - num_shared] = true;
                }
                let x = x.as_slice();

                let rotated = input_signs.map(|signs| kronecker_rotate(&x, signs));
                let mut accum = vec![0.0f32; model_dim];
                for (expert, score) in active {
                    let (local_expert, (up, down)) = if expert < num_shared {
                        (expert, shared.as_ref().unwrap())
                    } else {
                        (expert - num_shared, &routed)
                    };
                    let trellis = codebooks.map(|codebooks| {
                        let [up_codebook, down_codebook] = unsafe { *codebooks.as_ptr() };
                        &*trellis_experts.entry(expert).or_insert_with(|| {
                            (
                                up.decode_trellis(local_expert, up_out_dim, model_dim, up_codebook),
                                down.decode_trellis(local_expert, model_dim, hidden_dim, down_codebook),
                            )
                        })
                    });
                    let mut up_gate = match (trellis, &rotated) {
                        (Some((up_weights, _)), Some(rotated)) => matvec(up_weights, rotated),
                        _ => up.matvec(&x, local_expert, up_out_dim),
                    };
                    if mirai_m {
                        hadamard32_in_place(&mut up_gate);
                        for (v, &sign) in up_gate.iter_mut().zip(up_signs.unwrap()) {
                            *v *= sign as f32;
                        }
                    }
                    let mut hidden: Vec<f32> = (0..hidden_dim)
                        .map(|h| expert_activation(up_gate[h], up_gate[hidden_dim + h], activation))
                        .collect();
                    if mirai_m {
                        for (v, &sign) in hidden.iter_mut().zip(down_in_signs.unwrap()) {
                            *v *= sign as f32;
                        }
                        hadamard32_in_place(&mut hidden);
                    } else {
                        for v in &mut hidden {
                            *v = bf16::from_f32(*v).to_f32();
                        }
                    }
                    let down = match trellis {
                        Some((_, down_weights)) => {
                            matvec(down_weights, &kronecker_rotate(&hidden, down_in_signs.unwrap()))
                        },
                        None => down.matvec(&hidden, local_expert, model_dim),
                    };
                    for (dst, &val) in accum.iter_mut().zip(down.iter()) {
                        *dst += score * val;
                    }
                }

                if mirai_m {
                    hadamard32_in_place(&mut accum);
                    for (v, &sign) in accum.iter_mut().zip(down_out_signs.unwrap()) {
                        *v *= sign as f32;
                    }
                }
                let dst = &mut output[token * model_dim..(token + 1) * model_dim];
                for (out, value) in dst.iter_mut().zip(accum) {
                    *out = bf16::from_f32(value);
                }
            }
            if let Some((_, _, stats)) = allowed {
                stats[2] += routed_experts.iter().filter(|&&routed| routed).count() as u32;
            }
        });

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../unit/backends/cpu/kernel/moe_tree_set_test.rs"]
mod tree_set_tests;
