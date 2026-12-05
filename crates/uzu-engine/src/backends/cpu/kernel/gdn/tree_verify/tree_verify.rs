use half::bf16;
use num_traits::Float;
use uzu_engine_macros::kernel;

use crate::{
    backends::{
        common::gpu_types::{
            activation_transform::ActivationTransformOp, activation_type::ActivationType, gdn_conv::CONV_KERNEL_SIZE,
            trie::TrieNode,
        },
        cpu::kernel::{
            activation_transform::activation_transform::activation_transform,
            gdn::{
                norm_gate::delta_net_norm_gate, prefill_prep::delta_net_prefill_prep,
                tree_verify::conv_scan::conv_tree_scan,
            },
        },
    },
    data_type::DataTypeRepr,
};

const HEAD_K_DIM: u32 = 128;

#[kernel(TreeVerify)]
#[variants(T, bf16)]
#[variants(TOKENS, 8, 16)]
pub fn tree_verify<T: DataTypeRepr + Float, const TOKENS: u32>(
    in_proj: *const T,
    conv_weight: *const f32,
    #[optional(has_bias)] bias: Option<*const f32>,
    base_state: *const f32,
    a_log: *const f32,
    dt_bias: *const f32,
    trie: *const TrieNode,
    h0: *const f32,
    norm_weight: *const f32,
    o: *mut T,
    k_out: *mut T,
    v_out: *mut T,
    beta_out: *mut f32,
    log_decay_out: *mut f32,
    #[optional(hadamard_size != 0)] q_out: Option<*mut i8>,
    #[optional(hadamard_size != 0)] scales_out: Option<*mut f32>,
    #[optional(hadamard_size != 0)] rht_factors: Option<*const i32>,
    norm_epsilon: f32,
    activation_alpha: f32,
    tree_size: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    head_v_dim: u32,
    #[specialize] has_bias: bool,
    #[specialize] act_type: ActivationType,
    #[specialize] hadamard_size: u32,
    #[specialize] grouped_by_weight_nibble: bool,
) {
    assert!(tree_size <= TOKENS);
    assert!(!has_bias || bias.is_some());
    let nodes = tree_size as usize;
    let key_dim = num_k_heads * HEAD_K_DIM;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let total_proj_dim = conv_dim + value_dim + 2 * num_v_heads;
    let mut tree_projected = vec![T::zero(); nodes * total_proj_dim as usize];
    let mut q = vec![T::zero(); nodes * key_dim as usize];
    conv_tree_scan::<T>(
        in_proj,
        conv_weight,
        bias,
        base_state,
        trie,
        tree_projected.as_mut_ptr(),
        tree_size,
        CONV_KERNEL_SIZE,
        total_proj_dim,
        conv_dim,
    );
    delta_net_prefill_prep::<T, T, HEAD_K_DIM>(
        tree_projected.as_ptr(),
        a_log,
        dt_bias,
        q.as_mut_ptr(),
        k_out,
        beta_out,
        log_decay_out,
        num_v_heads,
        num_k_heads,
        key_dim,
        value_dim,
        tree_size,
        true,
    );
    for node in 0..nodes {
        unsafe {
            tree_projected
                .as_ptr()
                .add(node * total_proj_dim as usize + 2 * key_dim as usize)
                .copy_to_nonoverlapping(v_out.add(node * value_dim as usize), value_dim as usize)
        };
    }
    let q = q.as_ptr();
    let (k, v) = (k_out as *const T, v_out as *const T);
    let (log_decay, beta) = (log_decay_out as *const f32, beta_out as *const f32);
    let head_k_dim = HEAD_K_DIM as usize;
    let tree_size = tree_size as usize;
    let num_k_heads = num_k_heads as usize;
    let num_v_heads = num_v_heads as usize;
    let head_v_dim = head_v_dim as usize;

    let nodes = unsafe { std::slice::from_raw_parts(trie, tree_size) };
    let load = |ptr: *const T, index: usize| unsafe { (*ptr.add(index)).to_f32().unwrap() };
    for hv_idx in 0..num_v_heads {
        let hk_idx = hv_idx / (num_v_heads / num_k_heads);
        let qk_off = |token: usize| (token * num_k_heads + hk_idx) * head_k_dim;
        let scalar = |token: usize| token * num_v_heads + hv_idx;
        let in_subtree =
            |row: usize, col: usize| (row as u32) >= nodes[col].trie_start && (row as u32) <= nodes[col].trie_end;

        let prefix: Vec<f32> = (0..tree_size)
            .map(|row| {
                (0..tree_size).filter(|&c| in_subtree(row, c)).map(|c| unsafe { *log_decay.add(scalar(c)) }).sum()
            })
            .collect();
        let dot =
            |a: &dyn Fn(usize) -> f32, b: &dyn Fn(usize) -> f32| (0..head_k_dim).map(|d| a(d) * b(d)).sum::<f32>();
        let mut a = vec![0.0f32; tree_size * tree_size];
        let mut qkd = vec![0.0f32; tree_size * tree_size];
        for row in 0..tree_size {
            for col in 0..tree_size {
                if !in_subtree(row, col) {
                    continue;
                }
                let decay = (prefix[row] - prefix[col]).exp();
                qkd[row * tree_size + col] = decay * dot(&|d| load(q, qk_off(row) + d), &|d| load(k, qk_off(col) + d));
                if row != col {
                    let kk = dot(&|d| load(k, qk_off(row) + d), &|d| load(k, qk_off(col) + d));
                    a[row * tree_size + col] = unsafe { *beta.add(scalar(row)) } * decay * kk;
                }
            }
        }

        let h0_base = hv_idx * head_v_dim * head_k_dim;
        for dv in 0..head_v_dim {
            let h0_row = |d: usize| unsafe { *h0.add(h0_base + dv * head_k_dim + d) };
            let mut u = vec![0.0f32; tree_size];
            for row in 0..tree_size {
                let kh0 = dot(&|d| load(k, qk_off(row) + d), &h0_row);
                let v_value = load(v, scalar(row) * head_v_dim + dv);
                let rhs = unsafe { *beta.add(scalar(row)) } * (v_value - prefix[row].exp() * kh0);
                u[row] = rhs - (0..row).map(|c| a[row * tree_size + c] * u[c]).sum::<f32>();
            }
            for row in 0..tree_size {
                let qh0 = dot(&|d| load(q, qk_off(row) + d), &h0_row);
                let value =
                    prefix[row].exp() * qh0 + (0..tree_size).map(|c| qkd[row * tree_size + c] * u[c]).sum::<f32>();
                unsafe { *o.add(scalar(row) * head_v_dim + dv) = T::from(value).unwrap() };
            }
        }
    }
    delta_net_norm_gate::<T>(
        o,
        in_proj,
        norm_weight,
        num_v_heads as u32,
        head_v_dim as u32,
        (num_v_heads * head_v_dim) as u32,
        conv_dim,
        total_proj_dim,
        norm_epsilon,
        activation_alpha,
        tree_size as u32,
        act_type,
    );
    if hadamard_size != 0 {
        activation_transform::<T, T>(
            Some(o as *const T),
            None,
            None,
            q_out,
            scales_out,
            None,
            rht_factors,
            tree_size as u32,
            (num_v_heads * head_v_dim) as u32,
            None,
            ActivationTransformOp::Quantize,
            hadamard_size,
            grouped_by_weight_nibble,
            false,
            head_v_dim as u32,
            head_v_dim as u32,
            0,
            false,
        );
    }
}
