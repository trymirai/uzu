use std::sync::Arc;

use half::{bf16, f16};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::{
                activation_transform::MAX_HADAMARD_BLOCK_SIZE,
                matmul::TailBitingEncoding,
                moe::{
                    MoeExpertActivation, MoeExpertConfig, MoeKernel, MoeProjectionConfig, MoeTreeSet,
                    MoeTreeSetParameters,
                },
            },
        },
        cpu::{
            Cpu,
            buffer::CpuBufferExt,
            command_buffer::CpuCommandBufferEncoding,
            context::CpuContext,
            error::CpuError,
            kernel::{
                activation_transform::{apply_signs, hadamard_transform},
                trellis_tail_biting,
            },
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

fn hadamard_in_place(
    values: &mut [f32],
    block_size: usize,
) {
    for block in values.chunks_exact_mut(block_size) {
        hadamard_transform(block);
    }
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
    fn matvec_mirai_m(
        &self,
        x: &[f32],
        expert: usize,
        rows: usize,
    ) -> Vec<f32> {
        let cols = x.len();
        let weight_bytes = rows * cols / 2;
        let w = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().add(expert * weight_bytes), weight_bytes) };
        let count = cols.div_ceil(64) * rows.next_multiple_of(4);
        let scales =
            unsafe { std::slice::from_raw_parts(self.scales.as_ptr().cast::<bf16>().add(expert * count), count) };
        let zeros = unsafe {
            std::slice::from_raw_parts(self.zero_points.unwrap().as_ptr().add(expert * count / 2), count / 2)
        };
        u4_matvec(x, w, scales, zeros, cols, rows)
    }

    fn matvec_mirai_s(
        &self,
        x: &[f32],
        expert: usize,
        rows: usize,
        (word_offset, encoding): (usize, TailBitingEncoding),
    ) -> Vec<f32> {
        let cols = x.len();
        let words = encoding.layout.code_words(rows as u32, cols as u32) as usize;
        let codes = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().cast::<u32>().add(word_offset), words) };
        let scales = unsafe { std::slice::from_raw_parts(self.scales.as_ptr().cast::<f16>().add(expert * rows), rows) };
        let decoded = trellis_tail_biting::decode(codes, scales, cols, encoding);
        decoded.chunks_exact(cols).map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum()).collect()
    }

    fn matvec_nvfp4(
        &self,
        x: &[f32],
        expert: usize,
        rows: usize,
    ) -> Vec<f32> {
        const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        let cols = x.len();
        let weight_bytes = rows * cols / 2;
        let w = unsafe { std::slice::from_raw_parts(self.weights.as_ptr().add(expert * weight_bytes), weight_bytes) };
        let (input_groups, _) = x.as_chunks::<16>();
        let groups = input_groups.len();
        let scales =
            unsafe { std::slice::from_raw_parts(self.scales.as_ptr().add(expert * rows * groups), rows * groups) };
        let global = unsafe { *self.global_scales.unwrap().as_ptr().add(expert) };
        w.chunks_exact(cols / 2)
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
            .collect()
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
    // A tree set smaller than the selection leaves the rest of it out: those slots are not dispatched.
    let winners = &ranked[..num_routed_active.min(ranked.len())];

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

/// The least kept share the tree rule's gain divides by: a row that keeps nothing yet counts as keeping this much, so
/// its first expert's gain is large but finite.
pub(crate) const TREE_SET_KEPT_FLOOR: f32 = 1e-3;

/// `ln(1 + x)` for `x >= 0` as the tree rule's Metal kernel computes it: one logarithm of `1 + x`. For small `x` the
/// error is about one float32 step of 1 in absolute terms, below the rounding of the sums of such terms the greedy
/// compares.
pub(crate) fn tree_set_log1p(x: f32) -> f32 {
    (1.0 + x).ln()
}

/// The set of the tree expert rule (see [`MoeKernel::encode_tree_set`]) for the routed logits of each row (softmax
/// routing), computed in the order of the Metal kernel: values relative to each row's own top-k, every gain summed over
/// the rows in order in f32, what a row keeps and the weighted kept mass grown by each addition's rise and linear gain,
/// the logarithm as [`tree_set_log1p`], ties to the smaller expert. Returns the membership of each expert and the set
/// size.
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
    let min_size = parameters.min_size.map_or(k, |size| size as usize);
    let max_set = (parameters.max_set as usize).min(experts);
    let total: f32 = node_weights.iter().sum();
    // A floor of 1 is no target at all: the set grows until no expert adds to any weighted row, which is the union of
    // the weighted rows' own top-k whatever the rounding of their sums.
    let target = if parameters.mass_floor >= 1.0 {
        f32::INFINITY
    } else {
        parameters.mass_floor * total
    };
    let mut taken = vec![false; experts];
    // Each row's k largest values inside the set, ascending (the first is the row's threshold), and what it keeps: their
    // sum, grown by each addition's rise. The weighted kept mass grows by each addition's linear gain.
    let mut largest = vec![vec![0.0f32; k]; logits.len()];
    let mut inverse_kept = vec![1.0 / TREE_SET_KEPT_FLOOR; logits.len()];
    let mut kept = vec![0.0f32; logits.len()];
    let mut covered = 0.0f32;
    let mut size = 0;
    while size < max_set {
        let mut best: Option<(f32, f32, usize)> = None;
        for expert in (0..experts).filter(|&e| !taken[e]) {
            let mut gain = 0.0f32;
            let mut linear = 0.0f32;
            for (((row, weight), largest), inverse) in values.iter().zip(node_weights).zip(&largest).zip(&inverse_kept)
            {
                let rise = (row[expert] - largest[0]).max(0.0);
                gain += weight
                    * if parameters.log_gain {
                        tree_set_log1p(rise * inverse)
                    } else {
                        rise
                    };
                linear += weight * rise;
            }
            if best.is_none_or(|(best_gain, _, _)| gain > best_gain) {
                best = Some((gain, linear, expert));
            }
        }
        let Some((gain, linear, expert)) = best else {
            break;
        };
        // A best gain of zero adds nothing to any weighted row: the floor cannot be reached by growing any further.
        if size >= min_size && gain < parameters.threshold && (covered >= target || gain <= 0.0) {
            break;
        }
        taken[expert] = true;
        size += 1;
        covered += linear;
        for (((row, largest), kept), inverse) in values.iter().zip(&mut largest).zip(&mut kept).zip(&mut inverse_kept) {
            let value = row[expert];
            let rise = (value - largest[0]).max(0.0);
            if value > largest[0] {
                largest[0] = value;
                largest.sort_by(f32::total_cmp);
            }
            *kept += rise;
            *inverse = 1.0 / kept.max(TREE_SET_KEPT_FLOOR);
        }
    }
    (taken, size)
}

fn buffer_ptr<T>(buf: impl BufferRef<Cpu>) -> SendPtr<T> {
    let (inner, range) = buf.parts();
    SendPtr(inner.cpu_address().as_ptr().cast::<T>().cast_const().wrapping_byte_add(range.start))
}

fn buffer_ptr_mut<T>(buf: impl BufferMut<Cpu>) -> SendPtrMut<T> {
    let (inner, range) = buf.parts();
    SendPtrMut(inner.cpu_address().as_ptr().cast::<T>().wrapping_byte_add(range.start))
}

struct TailBitingTable {
    routed_up: Box<[(usize, TailBitingEncoding)]>,
    routed_down: Box<[(usize, TailBitingEncoding)]>,
    shared_up: Box<[(usize, TailBitingEncoding)]>,
    shared_down: Box<[(usize, TailBitingEncoding)]>,
}

impl TailBitingTable {
    fn from_configs(
        shared_experts: &[MoeExpertConfig],
        routed_experts: &[MoeExpertConfig],
        model_dim: u32,
        hidden_dim: u32,
    ) -> Self {
        let index =
            |experts: &[MoeExpertConfig], pick: fn(&MoeExpertConfig) -> MoeProjectionConfig, rows: u32, cols: u32| {
                let mut offset = 0usize;
                experts
                    .iter()
                    .map(|expert| {
                        let MoeProjectionConfig::MiraiS(encoding) = pick(expert) else {
                            unreachable!("checked uniform MiraiS format");
                        };
                        let entry = (offset, encoding);
                        offset += encoding.layout.code_words(rows, cols) as usize;
                        entry
                    })
                    .collect()
            };
        Self {
            routed_up: index(routed_experts, |e| e.up, 2 * hidden_dim, model_dim),
            routed_down: index(routed_experts, |e| e.down, model_dim, hidden_dim),
            shared_up: index(shared_experts, |e| e.up, 2 * hidden_dim, model_dim),
            shared_down: index(shared_experts, |e| e.down, model_dim, hidden_dim),
        }
    }
}

#[derive(Clone)]
enum CpuExperts {
    MiraiM,
    MiraiS(Arc<TailBitingTable>),
    Nvfp4,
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
    experts: CpuExperts,
}

impl MoeKernel<Cpu> for CpuMoeKernel {
    fn new(
        _context: &CpuContext,
        model_dim: u32,
        hidden_dim: u32,
        shared_experts: &[MoeExpertConfig],
        routed_experts: &[MoeExpertConfig],
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
    ) -> Result<Self, CpuError> {
        let expert_format =
            MoeExpertConfig::uniform_format(shared_experts, routed_experts).ok_or(CpuError::NotSupported)?;
        let num_shared_experts = shared_experts.len();
        let num_routed_total_experts = routed_experts.len();
        let block_align = match expert_format {
            MoeExpertFormat::MiraiS => MAX_HADAMARD_BLOCK_SIZE,
            MoeExpertFormat::MiraiM | MoeExpertFormat::Nvfp4 => HADAMARD_TRANSFORM_BLOCK_SIZE,
        };
        assert!(model_dim.is_multiple_of(block_align) && hidden_dim.is_multiple_of(block_align));
        assert!(!has_shared_gate || num_shared_experts > 0);
        let experts = match expert_format {
            MoeExpertFormat::MiraiM => CpuExperts::MiraiM,
            MoeExpertFormat::MiraiS => CpuExperts::MiraiS(Arc::new(TailBitingTable::from_configs(
                shared_experts,
                routed_experts,
                model_dim,
                hidden_dim,
            ))),
            MoeExpertFormat::Nvfp4 => CpuExperts::Nvfp4,
        };
        Ok(Self {
            model_dim: model_dim as usize,
            hidden_dim: hidden_dim as usize,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts: num_routed_active_experts as usize,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
            experts,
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
        let experts = self.experts.clone();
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
        let up_input_signs = weights.up_input_signs.map(buffer_ptr::<u32>);
        let up_output_signs = weights.up_output_signs.map(buffer_ptr::<u32>);
        let down_input_signs = weights.down_input_signs.map(buffer_ptr::<u32>);
        let down_output_signs = weights.down_output_signs.map(buffer_ptr::<u32>);
        command_buffer.push_command(move || {
            let up_out_dim = 2 * hidden_dim;
            let total_experts = num_shared + num_routed;
            let sign_rows = match experts {
                CpuExperts::MiraiS(_) => total_experts,
                CpuExperts::MiraiM | CpuExperts::Nvfp4 => 1,
            };

            let input = unsafe { std::slice::from_raw_parts(input_ptr.as_ptr(), batch_dim * model_dim) };
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr.as_ptr(), batch_dim * model_dim) };
            let router_w = unsafe { std::slice::from_raw_parts(router_w_ptr.as_ptr(), num_routed * model_dim) };
            let router_bias = router_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_routed) });
            let expert_bias = expert_bias_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), num_routed) });
            let gate = gate_ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), model_dim) });
            let signs = |ptr: Option<SendPtr<u32>>, rows: usize, dim: usize| {
                ptr.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), rows * (dim / 32)) })
            };
            let up_in_signs = signs(up_input_signs, 1, model_dim);
            let up_signs = signs(up_output_signs, sign_rows, up_out_dim);
            let down_in_signs = signs(down_input_signs, sign_rows, hidden_dim);
            let down_out_signs = signs(down_output_signs, sign_rows, model_dim);
            fn sign_row(
                table: &[u32],
                expert: usize,
                dim: usize,
            ) -> &[u32] {
                let words = dim / 32;
                &table[expert * words..(expert + 1) * words]
            }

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
                let up_input = match experts {
                    CpuExperts::MiraiS(_) => {
                        let mut rotated = x.clone();
                        apply_signs(&mut rotated, up_in_signs.unwrap());
                        hadamard_in_place(&mut rotated, MAX_HADAMARD_BLOCK_SIZE as usize);
                        rotated
                    },
                    CpuExperts::MiraiM | CpuExperts::Nvfp4 => x.clone(),
                };

                let mut accum = vec![0.0f32; model_dim];
                for (expert, score) in active {
                    let (local_expert, (up, down)) = if expert < num_shared {
                        (expert, shared.as_ref().unwrap())
                    } else {
                        (expert - num_shared, &routed)
                    };
                    let down = match &experts {
                        CpuExperts::MiraiM => {
                            let mut up_gate = up.matvec_mirai_m(&up_input, local_expert, up_out_dim);
                            hadamard_in_place(&mut up_gate, HADAMARD_TRANSFORM_BLOCK_SIZE as usize);
                            apply_signs(&mut up_gate, up_signs.unwrap());
                            let mut hidden: Vec<f32> = (0..hidden_dim)
                                .map(|h| expert_activation(up_gate[h], up_gate[hidden_dim + h], activation))
                                .collect();
                            apply_signs(&mut hidden, down_in_signs.unwrap());
                            hadamard_in_place(&mut hidden, HADAMARD_TRANSFORM_BLOCK_SIZE as usize);
                            down.matvec_mirai_m(&hidden, local_expert, model_dim)
                        },
                        CpuExperts::MiraiS(table) => {
                            let (tb_up, tb_down) = if expert < num_shared {
                                (table.shared_up[expert], table.shared_down[expert])
                            } else {
                                (table.routed_up[local_expert], table.routed_down[local_expert])
                            };
                            let mut up_gate = up.matvec_mirai_s(&up_input, local_expert, up_out_dim, tb_up);
                            hadamard_in_place(&mut up_gate, MAX_HADAMARD_BLOCK_SIZE as usize);
                            apply_signs(&mut up_gate, sign_row(up_signs.unwrap(), expert, up_out_dim));
                            let mut hidden: Vec<f32> = (0..hidden_dim)
                                .map(|h| expert_activation(up_gate[h], up_gate[hidden_dim + h], activation))
                                .collect();
                            apply_signs(&mut hidden, sign_row(down_in_signs.unwrap(), expert, hidden_dim));
                            hadamard_in_place(&mut hidden, MAX_HADAMARD_BLOCK_SIZE as usize);
                            let mut out = down.matvec_mirai_s(&hidden, local_expert, model_dim, tb_down);
                            hadamard_in_place(&mut out, MAX_HADAMARD_BLOCK_SIZE as usize);
                            apply_signs(&mut out, sign_row(down_out_signs.unwrap(), expert, model_dim));
                            out
                        },
                        CpuExperts::Nvfp4 => {
                            let up_gate = up.matvec_nvfp4(&up_input, local_expert, up_out_dim);
                            let hidden: Vec<f32> = (0..hidden_dim)
                                .map(|h| {
                                    bf16::from_f32(expert_activation(up_gate[h], up_gate[hidden_dim + h], activation))
                                        .to_f32()
                                })
                                .collect();
                            down.matvec_nvfp4(&hidden, local_expert, model_dim)
                        },
                    };
                    for (dst, &val) in accum.iter_mut().zip(down.iter()) {
                        *dst += score * val;
                    }
                }

                if matches!(experts, CpuExperts::MiraiM) {
                    hadamard_in_place(&mut accum, HADAMARD_TRANSFORM_BLOCK_SIZE as usize);
                    apply_signs(&mut accum, down_out_signs.unwrap());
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
