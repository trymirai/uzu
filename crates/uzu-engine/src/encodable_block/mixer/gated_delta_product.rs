use thiserror::Error;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, GpuBuffer, Kernels,
        gpu_types::gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
        kernel::{
            DeltaNetConvPackKernel, DeltaNetConvScanKernel, DeltaNetConvUpdateKernel, GatedDeltaProductGateNormKernel,
            GatedDeltaProductScanKernel,
        },
    },
    config::token_mixer::gated_delta_product::GatedDeltaProductConfig,
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{Linear, LinearBlockError},
        mixer::{Mixer, MixerEncodeError, MixerState},
        residual::SublayerInput,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

const HEAD_DIM: u32 = 128;
const VALUE_HEAD_DIM: u32 = 64;
const CONV_TILES: u32 = 16;
const CONV_MIN_TILE_TOKENS: u32 = 16;

#[derive(Debug, Error)]
pub enum GatedDeltaProductNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
}

struct GatedDeltaProductState<B: Backend> {
    conv: B::GlobalGpuBuffer,
    recurrent: B::GlobalGpuBuffer,
    unaccepted: Option<u32>,
    is_empty: bool,
}

impl<B: Backend> MixerState<B> for GatedDeltaProductState<B> {
    fn prepare(
        &mut self,
        _context_length: u32,
        _suffix_length: u32,
    ) -> Result<(), B::Error> {
        Ok(())
    }

    fn encode_accept(
        &mut self,
        _batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        _command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let suffix_length = self.unaccepted.take().expect("no suffix to accept");
        assert_eq!(
            accepted_indices.last(),
            Some(&(suffix_length - 1)),
            "the recurrent state only accepts whole suffixes"
        );
        Ok(())
    }
}

pub struct GatedDeltaProduct<B: Backend> {
    num_heads: u32,
    kernel_size: u32,
    /// q, k and v.
    conv_dim: u32,
    projected_dim: u32,
    norm_epsilon: f32,
    in_projection: Box<dyn Linear<B>>,
    conv_weight: B::GlobalGpuBuffer,
    conv_update: <B::Kernels as Kernels<B>>::DeltaNetConvUpdateKernel,
    conv_pack: <B::Kernels as Kernels<B>>::DeltaNetConvPackKernel,
    conv_scan: <B::Kernels as Kernels<B>>::DeltaNetConvScanKernel,
    a_log: B::GlobalGpuBuffer,
    dt_bias: B::GlobalGpuBuffer,
    scan: <B::Kernels as Kernels<B>>::GatedDeltaProductScanKernel,
    norm_scales: B::GlobalGpuBuffer,
    gate_norm: <B::Kernels as Kernels<B>>::GatedDeltaProductGateNormKernel,
    out_projection: Box<dyn Linear<B>>,
}

impl<B: Backend> GatedDeltaProduct<B> {
    pub async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedDeltaProductConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, GatedDeltaProductNewError<B>> {
        assert_eq!(data_type, DataType::BF16);
        assert_eq!((config.head_dim, config.value_head_dim), (HEAD_DIM, VALUE_HEAD_DIM));
        assert_eq!(config.kernel_size, CONV_KERNEL_SIZE);
        let (heads, steps) = (config.num_heads, config.householder_steps);
        let value_dim = heads * VALUE_HEAD_DIM;
        let conv_dim = heads * (HEAD_DIM * (1 + steps) + VALUE_HEAD_DIM * steps);
        let projected_dim = conv_dim + value_dim + heads * (steps + 1);
        // The conv scan moves 8 channels per thread.
        assert!(projected_dim.is_multiple_of(8));

        type K<B> = <B as Backend>::Kernels;
        Ok(Self {
            num_heads: heads,
            kernel_size: config.kernel_size,
            conv_dim,
            projected_dim,
            norm_epsilon: config.norm_epsilon,
            in_projection: <dyn Linear<B>>::new(
                model_dim,
                projected_dim,
                data_type,
                false,
                &parameter_tree.subtree("in_proj"),
                context,
            )
            .await?,
            conv_weight: parameter_tree
                .read_buffer("conv.weights", &[conv_dim, config.kernel_size], DataType::F32)
                .await?,
            conv_update: <K<B> as Kernels<B>>::DeltaNetConvUpdateKernel::new(context, data_type, false)
                .map_err(GatedDeltaProductNewError::Backend)?,
            conv_pack: <K<B> as Kernels<B>>::DeltaNetConvPackKernel::new(context, data_type, config.kernel_size)
                .map_err(GatedDeltaProductNewError::Backend)?,
            conv_scan: <K<B> as Kernels<B>>::DeltaNetConvScanKernel::new(context, data_type, config.kernel_size, false)
                .map_err(GatedDeltaProductNewError::Backend)?,
            a_log: parameter_tree.read_buffer("a_log", &[heads], DataType::F32).await?,
            dt_bias: parameter_tree.read_buffer("dt_bias", &[heads], DataType::F32).await?,
            scan: <K<B> as Kernels<B>>::GatedDeltaProductScanKernel::new(context, steps)
                .map_err(GatedDeltaProductNewError::Backend)?,
            norm_scales: parameter_tree.read_buffer("norm.scales", &[value_dim], DataType::F32).await?,
            gate_norm: <K<B> as Kernels<B>>::GatedDeltaProductGateNormKernel::new(context)
                .map_err(GatedDeltaProductNewError::Backend)?,
            out_projection: <dyn Linear<B>>::new(
                value_dim,
                model_dim,
                data_type,
                false,
                &parameter_tree.subtree("out_proj"),
                context,
            )
            .await?,
        })
    }

    fn encode_conv(
        &self,
        projected: &mut B::ScratchBuffer,
        conv_state: &mut dyn GpuBuffer<B>,
        token_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        if token_count == 1 {
            self.conv_update.encode(
                &self.conv_weight,
                None::<&B::GlobalGpuBuffer>,
                projected,
                conv_state,
                self.kernel_size,
                self.conv_dim,
                self.kernel_size - 1,
                command_buffer,
            );
            return Ok(());
        }
        let tile_tokens = token_count.div_ceil(CONV_TILES).max(CONV_MIN_TILE_TOKENS);
        let mut packed = command_buffer
            .allocate_scratch_for_shape(&[CONV_TILES, self.kernel_size - 1, self.conv_dim], DataType::F32)?;
        self.conv_pack.encode(
            &*conv_state,
            &*projected,
            &mut packed,
            token_count,
            tile_tokens,
            self.projected_dim,
            self.conv_dim,
            command_buffer,
        );
        self.conv_scan.encode(
            &packed,
            &self.conv_weight,
            None::<&B::GlobalGpuBuffer>,
            projected,
            conv_state,
            token_count,
            tile_tokens,
            self.conv_dim,
            self.projected_dim,
            command_buffer,
        );
        Ok(())
    }
}

impl<B: Backend> Mixer<B> for GatedDeltaProduct<B> {
    fn speculation_supported(&self) -> bool {
        false
    }

    fn max_context_length(&self) -> Option<u32> {
        None
    }

    fn create_empty_state(
        &self,
        _max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        Ok(Box::new(GatedDeltaProductState::<B> {
            conv: context.create_buffer_gpu(size_for_shape(&[self.conv_dim, CONV_STATE_TAPS], DataType::F32))?,
            recurrent: context
                .create_buffer_gpu(size_for_shape(&[self.num_heads, VALUE_HEAD_DIM, HEAD_DIM], DataType::F32))?,
            unaccepted: None,
            is_empty: true,
        }))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let SublayerInput::Single(hidden) = hidden else {
            // Rejected in `TransformerLayer::new`.
            unreachable!()
        };
        let Some(MaybeMut::Mut(state)) = state.and_then(|state| state.downcast::<GatedDeltaProductState<B>>()) else {
            panic!("gated delta product requires its own mutable state");
        };
        assert!(batch_dim.full_accept(), "gated delta product does not support speculation");
        assert!(state.unaccepted.is_none(), "the previous suffix was not accepted");

        let command_buffer = &mut *command_buffer.debug_group("gated delta product");
        if state.is_empty {
            command_buffer.encode_fill(&mut state.conv, 0);
            command_buffer.encode_fill(&mut state.recurrent, 0);
            state.is_empty = false;
        }

        let token_count = batch_dim.size();
        let value_dim = self.num_heads * VALUE_HEAD_DIM;
        let mut projected = self.in_projection.encode(hidden, token_count, command_buffer)?;
        self.encode_conv(&mut projected, &mut state.conv, token_count, command_buffer)
            .map_err(MixerEncodeError::Backend)?;
        let mut values = command_buffer
            .allocate_scratch_for_shape(&[token_count, value_dim], DataType::F32)
            .map_err(MixerEncodeError::Backend)?;
        self.scan.encode(
            &projected,
            &self.a_log,
            &self.dt_bias,
            &mut state.recurrent,
            &mut values,
            self.num_heads,
            self.projected_dim,
            token_count,
            command_buffer,
        );
        let mut normalized = command_buffer
            .allocate_scratch_for_shape(&[token_count, value_dim], DataType::BF16)
            .map_err(MixerEncodeError::Backend)?;
        self.gate_norm.encode(
            &values,
            &projected,
            &self.norm_scales,
            &mut normalized,
            self.num_heads,
            VALUE_HEAD_DIM,
            self.conv_dim,
            self.projected_dim,
            self.norm_epsilon,
            token_count,
            command_buffer,
        );
        state.unaccepted = Some(token_count);
        Ok(self.out_projection.encode(normalized, token_count, command_buffer)?)
    }
}
