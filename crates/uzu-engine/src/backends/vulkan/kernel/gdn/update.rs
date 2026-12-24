use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef,
            gpu_types::activation_type::ActivationType,
            kernel::{DeltaNetNormGateKernel, DeltaNetUpdateKernel},
        },
        vulkan::{
            Error, VkCommandBufferEncoding, VkContext, Vulkan,
            kernel::{DeltaNetNormGateVulkanKernel, DeltaNetUpdateVulkanKernel},
        },
    },
    data_type::DataType,
};

pub struct VkDeltaNetUpdateKernel {
    update: DeltaNetUpdateVulkanKernel,
    norm_gate: DeltaNetNormGateVulkanKernel,
}

impl DeltaNetUpdateKernel<Vulkan> for VkDeltaNetUpdateKernel {
    fn new(
        context: &VkContext,
        data_type: DataType,
        head_k_dim: u32,
        act_type: ActivationType,
    ) -> Result<Self, Error> {
        Ok(Self {
            update: DeltaNetUpdateVulkanKernel::new(context, data_type, head_k_dim)?,
            norm_gate: DeltaNetNormGateVulkanKernel::new(context, data_type, act_type, 0)?,
        })
    }

    fn encode(
        &self,
        in_proj: impl BufferRef<Vulkan>,
        a_log: impl BufferRef<Vulkan>,
        dt_bias: impl BufferRef<Vulkan>,
        norm_weight: impl BufferRef<Vulkan>,
        state: impl BufferMut<Vulkan>,
        mut out: impl BufferMut<Vulkan>,
        num_v_heads: u32,
        num_k_heads: u32,
        head_v_dim: u32,
        key_dim: u32,
        value_dim: u32,
        norm_epsilon: f32,
        activation_alpha: f32,
        command_buffer: &mut VkCommandBufferEncoding,
    ) {
        self.update.encode(
            in_proj,
            a_log,
            dt_bias,
            state,
            out.reborrow(),
            num_v_heads,
            num_k_heads,
            head_v_dim,
            key_dim,
            value_dim,
            command_buffer,
        );
        let conv_dim = 2 * key_dim + value_dim;
        self.norm_gate.encode(
            out,
            in_proj,
            norm_weight,
            None::<&mut <Vulkan as Backend>::ScratchBuffer>,
            None::<&mut <Vulkan as Backend>::ScratchBuffer>,
            None::<&<Vulkan as Backend>::ScratchBuffer>,
            num_v_heads,
            head_v_dim,
            value_dim,
            conv_dim,
            conv_dim + value_dim + 2 * num_v_heads,
            norm_epsilon,
            activation_alpha,
            1,
            command_buffer,
        );
    }
}
