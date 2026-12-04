use crate::{
    backends::common::{Backend, gpu_types::activation_type::ActivationType},
    data_type::DataType,
};

#[derive(Clone, Copy)]
pub struct TreeVerifyNewArguments {
    pub data_type: DataType,
    pub num_k_heads: u32,
    pub num_v_heads: u32,
    pub head_v_dim: u32,
    pub has_conv_bias: bool,
    pub act_type: ActivationType,
}

pub struct TreeVerifyEncodeArguments<'a, B: Backend> {
    pub in_proj: &'a B::ScratchBuffer,
    pub conv_weight: &'a B::GlobalGpuBuffer,
    pub conv_bias: Option<&'a B::GlobalGpuBuffer>,
    pub conv_state: &'a B::GlobalGpuBuffer,
    pub a_log: &'a B::GlobalGpuBuffer,
    pub dt_bias: &'a B::GlobalGpuBuffer,
    pub trie: &'a B::GlobalGpuBuffer,
    pub k: &'a mut B::ScratchBuffer,
    pub v: &'a mut B::ScratchBuffer,
    pub log_decay: &'a mut B::ScratchBuffer,
    pub beta: &'a mut B::ScratchBuffer,
    pub h0: &'a B::GlobalGpuBuffer,
    pub norm_weight: &'a B::GlobalGpuBuffer,
    pub norm_epsilon: f32,
    pub activation_alpha: f32,
    pub tree_size: u32,
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/delta_net_tree_verify_bench.rs"]
mod tests;
