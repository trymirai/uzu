use super::{Mlp, MlpEncodeError};
use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Kernels, gpu_types::activation_type::ActivationType, kernel::ActivationKernel,
    },
    config::activation::AnyActivation,
    data_type::DataType,
    encodable_block::linear::{Linear, LinearBlockError},
    safetensors::ParameterTree,
};

/// `down(activation(up(x)))`
pub struct PlainMlp<B: Backend> {
    hidden_dim: u32,
    up: Box<dyn Linear<B>>,
    down: Box<dyn Linear<B>>,
    kernel: <B::Kernels as Kernels<B>>::ActivationKernel,
    activation: ActivationType,
    alpha: f32,
}

impl<B: Backend> PlainMlp<B> {
    pub async fn new(
        model_dim: u32,
        hidden_dim: u32,
        data_type: DataType,
        activation: &AnyActivation,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, LinearBlockError<B>> {
        let up_tree = parameter_tree.subtree("up_projection");
        let down_tree = parameter_tree.subtree("down_projection");
        Ok(Self {
            hidden_dim,
            up: <dyn Linear<B>>::new(model_dim, hidden_dim, data_type, false, &up_tree, context).await?,
            down: <dyn Linear<B>>::new(hidden_dim, model_dim, data_type, false, &down_tree, context).await?,
            kernel: <B::Kernels as Kernels<B>>::ActivationKernel::new(context, data_type, true)
                .map_err(LinearBlockError::Backend)?,
            activation: activation.act_type(),
            alpha: activation.alpha(),
        })
    }
}

impl<B: Backend> Mlp<B> for PlainMlp<B> {
    fn encode(
        &self,
        input: B::ScratchBuffer,
        _shortcut: Option<B::ScratchBuffer>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("mlp (plain)");
        let mut hidden = self.up.encode(input, batch_dim, command_buffer)?;
        self.kernel.encode(
            None::<&B::ScratchBuffer>,
            &mut hidden,
            batch_dim * self.hidden_dim,
            self.activation,
            self.alpha,
            command_buffer,
        );
        Ok(self.down.encode(hidden, batch_dim, command_buffer)?)
    }
}
