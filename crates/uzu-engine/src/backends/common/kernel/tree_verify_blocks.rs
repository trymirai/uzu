use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{TreeVerifyKernel, delta_net_tree_verify::DeltaNetTreeVerify},
    },
    encodable_block::mixer::delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
};

pub struct TreeVerifyBlocks<B: Backend> {
    arguments: TreeVerifyNewArguments,
    up_to_8: <B::Kernels as Kernels>::TreeVerifyKernel,
    up_to_16: <B::Kernels as Kernels>::TreeVerifyKernel,
    up_to_32: <B::Kernels as Kernels>::TreeVerifyKernel,
}

impl<B: Backend<Kernels: Kernels<DeltaNetTreeVerify = TreeVerifyBlocks<B>>>> DeltaNetTreeVerify
    for TreeVerifyBlocks<B>
{
    type Backend = B;

    fn is_supported(_context: &B::Context) -> bool {
        true
    }

    fn new(
        context: &B::Context,
        arguments: &TreeVerifyNewArguments,
    ) -> Result<Self, B::Error> {
        let new_kernel = |capacity| {
            <B::Kernels as Kernels>::TreeVerifyKernel::new(
                context,
                arguments.data_type,
                capacity,
                arguments.has_conv_bias,
                arguments.act_type,
            )
        };
        Ok(Self {
            arguments: *arguments,
            up_to_8: new_kernel(8)?,
            up_to_16: new_kernel(16)?,
            up_to_32: new_kernel(32)?,
        })
    }

    fn encode(
        &self,
        arguments: TreeVerifyEncodeArguments<'_, B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let kernel = match arguments.tree_size {
            1..=8 => &self.up_to_8,
            9..=16 => &self.up_to_16,
            17..=32 => &self.up_to_32,
            size => panic!("GDN tree verification of {size} nodes is unsupported"),
        };
        let mut output = command_buffer.allocate_scratch_for_shape(
            &[arguments.tree_size, self.arguments.num_v_heads, self.arguments.head_v_dim],
            self.arguments.data_type,
        )?;
        kernel.encode(
            arguments.in_proj,
            arguments.conv_weight,
            arguments.conv_bias,
            arguments.conv_state,
            arguments.a_log,
            arguments.dt_bias,
            arguments.trie,
            arguments.h0,
            arguments.norm_weight,
            &mut output,
            arguments.k,
            arguments.v,
            arguments.beta,
            arguments.log_decay,
            arguments.norm_epsilon,
            arguments.activation_alpha,
            arguments.tree_size,
            self.arguments.num_k_heads,
            self.arguments.num_v_heads,
            self.arguments.head_v_dim,
            command_buffer,
        );
        Ok(output)
    }
}
