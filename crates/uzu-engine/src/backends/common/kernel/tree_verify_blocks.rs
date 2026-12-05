use crate::{
    backends::common::{
        Backend, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            ActivationQuantization, TreeVerifyKernel,
            delta_net_tree_verify::{DeltaNetTreeVerify, GDN_MAX_TREE_SIZE},
            matmul::MatmulA,
        },
    },
    encodable_block::{
        linear::LinearInput,
        mixer::delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
    },
};

pub struct TreeVerifyBlocks<B: Backend> {
    arguments: TreeVerifyNewArguments,
    up_to_8: <B::Kernels as Kernels>::TreeVerifyKernel,
    up_to_16: <B::Kernels as Kernels>::TreeVerifyKernel,
    quantized: Option<(ActivationQuantization, [<B::Kernels as Kernels>::TreeVerifyKernel; 2])>,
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
        let new_kernel = |capacity, output: Option<(u32, ActivationQuantization)>| {
            <B::Kernels as Kernels>::TreeVerifyKernel::new(
                context,
                arguments.data_type,
                capacity,
                arguments.has_conv_bias,
                arguments.act_type,
                output.map_or(0, |(hadamard_size, _)| hadamard_size),
                output.is_some_and(|(_, quantization)| quantization.code_layout().is_grouped_by_nibble()),
            )
        };
        let quantized = arguments
            .output_quantization
            .map(|output| {
                Ok::<_, B::Error>((
                    output.1,
                    [new_kernel(8, Some(output))?, new_kernel(GDN_MAX_TREE_SIZE, Some(output))?],
                ))
            })
            .transpose()?;
        Ok(Self {
            arguments: *arguments,
            up_to_8: new_kernel(8, None)?,
            up_to_16: new_kernel(GDN_MAX_TREE_SIZE, None)?,
            quantized,
        })
    }

    fn encode(
        &self,
        arguments: TreeVerifyEncodeArguments<'_, B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<LinearInput<B>, B::Error> {
        let large = arguments.tree_size > 8;
        let output = arguments.output_rht.zip(self.quantized.as_ref());
        let kernel = match output {
            Some((_, (_, kernels))) => &kernels[usize::from(large)],
            None if large => &self.up_to_16,
            None => &self.up_to_8,
        };
        let mut output_values = command_buffer.allocate_scratch_for_shape(
            &[arguments.tree_size, self.arguments.num_v_heads, self.arguments.head_v_dim],
            self.arguments.data_type,
        )?;
        let value_dim = self.arguments.num_v_heads * self.arguments.head_v_dim;
        let mut prepared = output
            .map(|(_, (quantization, _))| quantization.allocate::<B>(arguments.tree_size, value_dim, command_buffer))
            .transpose()?;
        let (codes, scales) = match &mut prepared {
            Some(MatmulA::Int8Symmetric {
                values,
                scales,
                ..
            }) => (Some(values), Some(scales)),
            _ => (None, None),
        };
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
            &mut output_values,
            arguments.k,
            arguments.v,
            arguments.beta,
            arguments.log_decay,
            codes,
            scales,
            output.map(|(signs, _)| signs),
            arguments.norm_epsilon,
            arguments.activation_alpha,
            arguments.tree_size,
            self.arguments.num_k_heads,
            self.arguments.num_v_heads,
            self.arguments.head_v_dim,
            command_buffer,
        );
        Ok(prepared.unwrap_or_else(|| MatmulA::full_precision(output_values)))
    }
}
