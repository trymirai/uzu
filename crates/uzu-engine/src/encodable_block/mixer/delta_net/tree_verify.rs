use crate::{
    backends::common::{Backend, gpu_types::activation_type::ActivationType, kernel::ActivationQuantization},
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
    /// Hadamard size and quantization of the out projection's input, when the kernel also writes it.
    pub output_quantization: Option<(u32, ActivationQuantization)>,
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
    /// The out projection's input signs, when it takes `output_quantization` at this tree size.
    pub output_rht: Option<&'a B::GlobalGpuBuffer>,
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/delta_net_tree_verify_bench.rs"]
mod tests;
