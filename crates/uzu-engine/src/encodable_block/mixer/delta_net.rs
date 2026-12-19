use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Context, Encoder, GpuBuffer, Kernels,
        gpu_types::gdn_conv::{CONV_KERNEL_SIZE, CONV_STATE_TAPS},
        kernel::{
            DeltaNetConvPackKernel, DeltaNetConvScanKernel, DeltaNetConvUpdateKernel, DeltaNetNormGateKernel,
            DeltaNetPrefillKernel, DeltaNetPrefillPrepKernel, DeltaNetUpdateKernel, StateAdvanceKernel,
            delta_net_chunked_prefill::{DeltaNetChunkedPrefill, DeltaNetChunkedPrefillArgs},
            delta_net_tree_verify::DeltaNetTreeVerify,
            matmul::{ActivationFormat, MatmulA},
        },
    },
    config::token_mixer::delta_net::DeltaNetConfig,
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, LinearInput, OutputBasis},
        mixer::{
            Mixer, MixerEncodeError, MixerState,
            delta_net::tree_verify::{TreeVerifyEncodeArguments, TreeVerifyNewArguments},
        },
        residual::SublayerInput,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub(crate) mod tree_verify;

const INNER_DATA_TYPE: DataType = DataType::F32;
// Prefill conv: up to CONV_TILES token tiles of at least CONV_MIN_TILE_TOKENS (correctness needs >= KERNEL_SIZE - 1).
const CONV_TILES: u32 = 16;
const CONV_MIN_TILE_TOKENS: u32 = 16;

enum DeltaNetSuffixStatus<B: Backend> {
    Flat {
        suffix_length: u32,
    },
    Tree {
        in_proj: B::ScratchBuffer,
        k: B::ScratchBuffer,
        v: B::ScratchBuffer,
        log_decay: B::ScratchBuffer,
        beta: B::ScratchBuffer,
    },
}

pub struct DeltaNetState<B: Backend> {
    conv_state: B::GlobalGpuBuffer,
    ssm_state: B::GlobalGpuBuffer,
    suffix_status: Option<DeltaNetSuffixStatus<B>>,
    state_advance: <B::Kernels as Kernels<B>>::StateAdvanceKernel,
    conv_dim: u32,
    total_proj_dim: u32,
    is_empty: bool,
}

impl<B: Backend> MixerState<B> for DeltaNetState<B> {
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
        command_buffer: &mut Encoder<B>,
    ) -> Result<(), B::Error> {
        let suffix_status = self.suffix_status.take().expect("delta net state has no suffix to accept");
        let accepted_index = *accepted_indices.last().expect("delta net state attempted to accept zero indices");

        match suffix_status {
            DeltaNetSuffixStatus::Flat {
                suffix_length,
            } => {
                assert!(accepted_index == suffix_length - 1, "attempted a partial flat delta net accept");
            },
            DeltaNetSuffixStatus::Tree {
                in_proj,
                k,
                v,
                log_decay,
                beta,
            } => {
                let accepted_indices_buffer = command_buffer.allocate_constant_from_slice(accepted_indices)?;
                self.state_advance.encode(
                    &k,
                    &v,
                    &log_decay,
                    &beta,
                    &accepted_indices_buffer,
                    &mut self.ssm_state,
                    &in_proj,
                    &mut self.conv_state,
                    accepted_indices.len() as u32,
                    self.total_proj_dim,
                    self.conv_dim,
                    command_buffer,
                );
            },
        }
        Ok(())
    }
}

struct NormGateWithInt8Output<B: Backend> {
    kernel: <B::Kernels as Kernels<B>>::DeltaNetNormGateKernel,
    rht: InputRhtParameters<B>,
}

pub struct DeltaNet<B: Backend> {
    num_heads: u32,
    head_dim: u32,
    num_groups: u32,
    value_head_dim: u32,
    key_dim: u32,
    value_dim: u32,
    conv_dim: u32,
    total_proj_dim: u32,
    kernel_size: u32,
    outer_data_type: DataType,
    in_projection: Box<dyn Linear<B>>,
    conv_weight: B::GlobalGpuBuffer,
    conv_bias: Option<B::GlobalGpuBuffer>,
    conv_update: <B::Kernels as Kernels<B>>::DeltaNetConvUpdateKernel,
    conv_pack: <B::Kernels as Kernels<B>>::DeltaNetConvPackKernel,
    conv_scan: <B::Kernels as Kernels<B>>::DeltaNetConvScanKernel,
    a_log: B::GlobalGpuBuffer,
    dt_bias: B::GlobalGpuBuffer,
    norm_weight: B::GlobalGpuBuffer,
    norm_epsilon: f32,
    output_gate_alpha: f32,
    delta_net_update: <B::Kernels as Kernels<B>>::DeltaNetUpdateKernel,
    delta_net_prefill_prep: <B::Kernels as Kernels<B>>::DeltaNetPrefillPrepKernel,
    delta_net_prefill: <B::Kernels as Kernels<B>>::DeltaNetPrefillKernel,
    norm_gate: <B::Kernels as Kernels<B>>::DeltaNetNormGateKernel,
    norm_gate_with_int8_output: Option<NormGateWithInt8Output<B>>,
    tree_verify: Option<<B::Kernels as Kernels<B>>::DeltaNetTreeVerify>,
    chunked: Option<<B::Kernels as Kernels<B>>::DeltaNetChunkedPrefill>,
    out_projection: Box<dyn Linear<B>>,
}

#[derive(Debug, Error)]
pub enum DeltaNetNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Unsupported configuration: {0}")]
    UnsupportedConfiguration(String),
}

impl<B: Backend> DeltaNet<B> {
    pub async fn new(
        hidden_dim: u32,
        outer_data_type: DataType,
        config: &DeltaNetConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<InputRhtParameters<B>>), DeltaNetNewError<B>> {
        if config.kernel_size != CONV_KERNEL_SIZE {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "kernel_size must be {CONV_KERNEL_SIZE}, got {}",
                config.kernel_size
            )));
        }
        if config.head_dim != 128 {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "head_dim must be 128, got {}",
                config.head_dim
            )));
        }
        if config.value_head_dim != 128 {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "value_head_dim must be 128, got {}",
                config.value_head_dim
            )));
        }

        let key_dim = config.num_groups * config.head_dim;
        let value_dim = config.num_heads * config.value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let total_proj_dim = conv_dim + value_dim + config.num_heads + config.num_heads;
        // The prefill conv scan moves 8 channels per thread as vec4 pairs: the in_proj row stride must be a multiple of 8.
        if !total_proj_dim.is_multiple_of(8) {
            return Err(DeltaNetNewError::UnsupportedConfiguration(format!(
                "in_proj width must be a multiple of 8, got {total_proj_dim}"
            )));
        }

        let (in_projection, in_projection_input_hadamard_factors) =
            <dyn Linear<B>>::new_with_input_rht_mixed_precision(
                hidden_dim,
                total_proj_dim,
                outer_data_type,
                outer_data_type,
                outer_data_type,
                false,
                &parameter_tree.subtree("in_proj"),
                context,
            )
            .await?;

        let conv_config = &config.conv_config;
        let conv_tree = parameter_tree.subtree("conv");

        let conv_weight = conv_tree.read_buffer("weights", &[conv_dim, config.kernel_size], INNER_DATA_TYPE).await?;
        let conv_bias = if conv_config.has_biases {
            Some(conv_tree.read_buffer("biases", &[conv_dim], INNER_DATA_TYPE).await?)
        } else {
            None
        };
        let conv_update =
            <B::Kernels as Kernels<B>>::DeltaNetConvUpdateKernel::new(context, outer_data_type, conv_config.has_biases)
                .map_err(DeltaNetNewError::Backend)?;
        let conv_pack =
            <B::Kernels as Kernels<B>>::DeltaNetConvPackKernel::new(context, outer_data_type, config.kernel_size)
                .map_err(DeltaNetNewError::Backend)?;
        let conv_scan = <B::Kernels as Kernels<B>>::DeltaNetConvScanKernel::new(
            context,
            outer_data_type,
            config.kernel_size,
            conv_config.has_biases,
        )
        .map_err(DeltaNetNewError::Backend)?;

        let a_log = parameter_tree.read_buffer("a_log", &[config.num_heads], INNER_DATA_TYPE).await?;
        let dt_bias = parameter_tree.read_buffer("dt_bias", &[config.num_heads], INNER_DATA_TYPE).await?;
        let norm_weight = parameter_tree.read_buffer("norm.scales", &[config.value_head_dim], INNER_DATA_TYPE).await?;
        let norm_epsilon = config.norm_config.epsilon;
        let delta_net_update = <B::Kernels as Kernels<B>>::DeltaNetUpdateKernel::new(
            context,
            outer_data_type,
            config.head_dim,
            config.output_gate.act_type(),
        )
        .map_err(DeltaNetNewError::Backend)?;
        let delta_net_prefill_prep = <B::Kernels as Kernels<B>>::DeltaNetPrefillPrepKernel::new(
            context,
            outer_data_type,
            INNER_DATA_TYPE,
            config.head_dim,
            false,
        )
        .map_err(DeltaNetNewError::Backend)?;
        let delta_net_prefill =
            <B::Kernels as Kernels<B>>::DeltaNetPrefillKernel::new(context, outer_data_type, config.head_dim)
                .map_err(DeltaNetNewError::Backend)?;

        let (out_projection, out_input) = <dyn Linear<B>>::new_with_input_preparation(
            value_dim,
            hidden_dim,
            outer_data_type,
            outer_data_type,
            outer_data_type,
            false,
            InputPreparationMode::InLinearWithMetadata,
            OutputBasis::Original,
            &parameter_tree.subtree("out_proj"),
            context,
        )
        .await?;
        let new_norm_gate = |hadamard_size| {
            <B::Kernels as Kernels<B>>::DeltaNetNormGateKernel::new(
                context,
                outer_data_type,
                config.output_gate.act_type(),
                hadamard_size,
            )
            .map_err(DeltaNetNewError::Backend)
        };
        let norm_gate = new_norm_gate(0)?;
        let norm_gate_with_int8_output = if let Some(input) = out_input
            && let ActivationFormat::Int8(quantization) = input.activation_format
            && <B::Kernels as Kernels<B>>::DeltaNetTreeVerify::writes_out_input()
            && quantization.sum_group_size().is_none()
            && !quantization.code_layout().is_grouped_by_nibble()
        {
            Some(NormGateWithInt8Output {
                kernel: new_norm_gate(input.rht.hadamard_size)?,
                rht: input.rht,
            })
        } else {
            None
        };

        // Tree verification loads four channels at a time (even head count) and keeps q / k tiles of up to 32 nodes in
        // threadgroup memory, which f32 does not fit.
        let tree_verify = if outer_data_type == DataType::BF16
            && config.num_heads.is_multiple_of(2)
            && <B::Kernels as Kernels<B>>::DeltaNetTreeVerify::is_supported(context)
        {
            Some(
                <B::Kernels as Kernels<B>>::DeltaNetTreeVerify::new(
                    context,
                    &TreeVerifyNewArguments {
                        data_type: outer_data_type,
                        num_k_heads: config.num_groups,
                        num_v_heads: config.num_heads,
                        head_v_dim: config.value_head_dim,
                        has_conv_bias: conv_config.has_biases,
                        act_type: config.output_gate.act_type(),
                        output_hadamard_size: norm_gate_with_int8_output
                            .as_ref()
                            .map_or(0, |gate| gate.rht.hadamard_size),
                    },
                )
                .map_err(DeltaNetNewError::Backend)?,
            )
        } else {
            None
        };

        let chunked = <B::Kernels as Kernels<B>>::DeltaNetChunkedPrefill::new(
            context,
            outer_data_type,
            config.head_dim,
            config.num_heads / config.num_groups,
        )
        .map_err(DeltaNetNewError::Backend)?;

        Ok((
            Self {
                num_heads: config.num_heads,
                head_dim: config.head_dim,
                num_groups: config.num_groups,
                value_head_dim: config.value_head_dim,
                key_dim,
                value_dim,
                conv_dim,
                total_proj_dim,
                kernel_size: config.kernel_size,
                outer_data_type,
                in_projection,
                conv_weight,
                conv_bias,
                conv_update,
                conv_pack,
                conv_scan,
                a_log,
                dt_bias,
                norm_weight,
                norm_epsilon,
                output_gate_alpha: config.output_gate.alpha(),
                delta_net_update,
                delta_net_prefill_prep,
                delta_net_prefill,
                norm_gate,
                norm_gate_with_int8_output,
                tree_verify,
                chunked,
                out_projection,
            },
            in_projection_input_hadamard_factors,
        ))
    }

    fn encode_tree_verify(
        &self,
        in_projected: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        state: &mut DeltaNetState<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let tree_verify = self.tree_verify.as_ref().expect("DeltaNet tree verification is unsupported");
        let tree_size = batch_dim.size();
        let trie = batch_dim.nodes().expect("tree verification requires trie nodes");

        let mut k = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.key_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut v = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let mut beta = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        let mut log_decay = command_buffer
            .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;

        let (mut out_codes, mut out_scales) = (None, None);
        if self.norm_gate_with_int8_output.is_some() {
            out_codes = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[tree_size, self.value_dim], DataType::I8)
                    .map_err(MixerEncodeError::Backend)?,
            );
            out_scales = Some(
                command_buffer
                    .allocate_scratch_for_shape(&[tree_size, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?,
            );
        }

        let delta_output = tree_verify
            .encode(
                TreeVerifyEncodeArguments {
                    in_proj: &in_projected,
                    conv_weight: &self.conv_weight,
                    conv_bias: self.conv_bias.as_ref(),
                    conv_state: &state.conv_state,
                    a_log: &self.a_log,
                    dt_bias: &self.dt_bias,
                    trie,
                    k: &mut k,
                    v: &mut v,
                    log_decay: &mut log_decay,
                    beta: &mut beta,
                    h0: &state.ssm_state,
                    norm_weight: &self.norm_weight,
                    norm_epsilon: self.norm_epsilon,
                    activation_alpha: self.output_gate_alpha,
                    tree_size,
                    output_codes: out_codes.as_mut(),
                    output_scales: out_scales.as_mut(),
                    output_signs: self.norm_gate_with_int8_output.as_ref().map(|gate| &*gate.rht.signs),
                },
                command_buffer,
            )
            .map_err(MixerEncodeError::Backend)?;

        let delta_output = match (
            out_codes,
            out_scales,
            self.out_projection.select_activation_format(tree_size, None, command_buffer.context()),
        ) {
            (Some(values), Some(scales), ActivationFormat::Int8(quantization)) => MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: None,
                quantization,
            },
            _ => MatmulA::full_precision(delta_output),
        };
        let output = self.out_projection.encode_input(delta_output, tree_size, command_buffer)?;
        state.suffix_status = Some(DeltaNetSuffixStatus::Tree {
            in_proj: in_projected,
            k,
            v,
            log_decay,
            beta,
        });
        Ok(output)
    }

    // Runs a sequential batch from zero conv and SSM states that live only for this encode.
    fn encode_stateless(
        &self,
        hidden: B::ScratchBuffer,
        batch_dim: &BatchTopology<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        assert!(batch_dim.is_flat(), "stateless delta net requires sequential token order");

        let mut conv_state = command_buffer
            .allocate_scratch_for_shape(&[self.conv_dim, self.kernel_size - 1], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        command_buffer.encode_fill(&mut conv_state, 0);

        let mut ssm_state = command_buffer
            .allocate_scratch_for_shape(&[self.num_heads, self.value_head_dim, self.head_dim], INNER_DATA_TYPE)
            .map_err(MixerEncodeError::Backend)?;
        command_buffer.encode_fill(&mut ssm_state, 0);

        let in_projected = self.in_projection.encode(hidden, batch_dim.size(), command_buffer)?;

        self.encode_flat(in_projected, batch_dim.size(), &mut conv_state, &mut ssm_state, command_buffer)
    }

    fn encode_norm_gate(
        &self,
        mut delta_output: B::ScratchBuffer,
        in_projected: &B::ScratchBuffer,
        suffix_length: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<LinearInput<B>, B::Error> {
        let mut encode = |kernel: &<B::Kernels as Kernels<B>>::DeltaNetNormGateKernel,
                          codes,
                          scales,
                          signs,
                          command_buffer: &mut Encoder<B>| {
            kernel.encode(
                &mut delta_output,
                in_projected,
                &self.norm_weight,
                codes,
                scales,
                signs,
                self.num_heads,
                self.value_head_dim,
                self.value_dim,
                self.conv_dim,
                self.total_proj_dim,
                self.norm_epsilon,
                self.output_gate_alpha,
                suffix_length,
                command_buffer,
            );
        };

        if let Some(gate) = &self.norm_gate_with_int8_output
            && let ActivationFormat::Int8(quantization) =
                self.out_projection.select_activation_format(suffix_length, None, command_buffer.context())
        {
            let mut values =
                command_buffer.allocate_scratch_for_shape(&[suffix_length, self.value_dim], DataType::I8)?;
            let mut scales =
                command_buffer.allocate_scratch_for_shape(&[suffix_length, self.num_heads], INNER_DATA_TYPE)?;
            encode(&gate.kernel, Some(&mut values), Some(&mut scales), Some(&*gate.rht.signs), command_buffer);
            return Ok(MatmulA::Int8Symmetric {
                values,
                scales,
                group_sums: None,
                quantization,
            });
        }

        encode(&self.norm_gate, None, None, None, command_buffer);
        Ok(MatmulA::full_precision(delta_output))
    }

    fn encode_flat(
        &self,
        mut in_projected: B::ScratchBuffer,
        suffix_length: u32,
        conv_state: &mut dyn GpuBuffer<B>,
        ssm_state: &mut dyn GpuBuffer<B>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let mut delta_output = command_buffer
            .allocate_scratch_for_shape(&[suffix_length, self.value_dim], self.outer_data_type)
            .map_err(MixerEncodeError::Backend)?;
        let input = if suffix_length == 1 {
            self.conv_update.encode(
                &self.conv_weight,
                self.conv_bias.as_ref(),
                &mut in_projected,
                &mut *conv_state,
                self.kernel_size,
                self.conv_dim,
                self.kernel_size - 1,
                command_buffer,
            );

            self.delta_net_update.encode(
                &in_projected,
                &self.a_log,
                &self.dt_bias,
                &self.norm_weight,
                &mut *ssm_state,
                &mut delta_output,
                self.num_heads,
                self.num_groups,
                self.value_head_dim,
                self.key_dim,
                self.value_dim,
                self.norm_epsilon,
                self.output_gate_alpha,
                command_buffer,
            );
            MatmulA::full_precision(delta_output)
        } else {
            let conv_tile_tokens = suffix_length.div_ceil(CONV_TILES).max(CONV_MIN_TILE_TOKENS);
            debug_assert!(conv_tile_tokens >= self.kernel_size - 1);
            let mut packed = command_buffer
                .allocate_scratch_for_shape(&[CONV_TILES, self.kernel_size - 1, self.conv_dim], INNER_DATA_TYPE)
                .map_err(MixerEncodeError::Backend)?;
            self.conv_pack.encode(
                &*conv_state,
                &in_projected,
                &mut packed,
                suffix_length,
                conv_tile_tokens,
                self.total_proj_dim,
                self.conv_dim,
                command_buffer,
            );
            self.conv_scan.encode(
                &packed,
                &self.conv_weight,
                self.conv_bias.as_ref(),
                &mut in_projected,
                &mut *conv_state,
                suffix_length,
                conv_tile_tokens,
                self.conv_dim,
                self.total_proj_dim,
                command_buffer,
            );
            if let Some(chunked) = self.chunked.as_ref().filter(|chunked| chunked.should_use(suffix_length)) {
                chunked
                    .encode(
                        DeltaNetChunkedPrefillArgs {
                            in_projected: &in_projected,
                            a_log: &self.a_log,
                            dt_bias: &self.dt_bias,
                            ssm_state,
                            delta_output: &mut delta_output,
                            num_heads: self.num_heads,
                            num_groups: self.num_groups,
                            value_head_dim: self.value_head_dim,
                            key_dim: self.key_dim,
                            value_dim: self.value_dim,
                            suffix_len: suffix_length,
                        },
                        command_buffer,
                    )
                    .map_err(MixerEncodeError::Backend)?;
            } else {
                let mut prep_q_norm = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.key_dim], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_k_norm = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.key_dim], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_beta = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                let mut prep_decay = command_buffer
                    .allocate_scratch_for_shape(&[suffix_length, self.num_heads], INNER_DATA_TYPE)
                    .map_err(MixerEncodeError::Backend)?;
                self.delta_net_prefill_prep.encode(
                    &in_projected,
                    &self.a_log,
                    &self.dt_bias,
                    &mut prep_q_norm,
                    &mut prep_k_norm,
                    &mut prep_beta,
                    &mut prep_decay,
                    self.num_heads,
                    self.num_groups,
                    self.key_dim,
                    self.value_dim,
                    suffix_length,
                    command_buffer,
                );
                self.delta_net_prefill.encode(
                    &prep_q_norm,
                    &prep_k_norm,
                    &prep_beta,
                    &prep_decay,
                    &in_projected,
                    &mut *ssm_state,
                    &mut delta_output,
                    self.num_heads,
                    self.num_groups,
                    self.value_head_dim,
                    self.key_dim,
                    self.value_dim,
                    suffix_length,
                    self.value_head_dim.div_ceil(16),
                    command_buffer,
                );
            }
            self.encode_norm_gate(delta_output, &in_projected, suffix_length, command_buffer)
                .map_err(MixerEncodeError::Backend)?
        };

        Ok(self.out_projection.encode_input(input, suffix_length, command_buffer)?)
    }
}

impl<B: Backend> Mixer<B> for DeltaNet<B> {
    fn speculation_supported(&self) -> bool {
        self.tree_verify.is_some()
    }

    fn max_context_length(&self) -> Option<u32> {
        None
    }

    fn create_empty_state(
        &self,
        _max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        let conv_state =
            context.create_buffer_gpu(size_for_shape(&[self.conv_dim, CONV_STATE_TAPS], INNER_DATA_TYPE))?;
        let ssm_state = context.create_buffer_gpu(size_for_shape(
            &[self.num_heads, self.value_head_dim, self.head_dim],
            INNER_DATA_TYPE,
        ))?;

        let state_advance = <B::Kernels as Kernels<B>>::StateAdvanceKernel::new(
            context,
            self.outer_data_type,
            self.head_dim,
            self.num_heads,
            self.num_groups,
        )?;

        Ok(Box::new(DeltaNetState {
            conv_state,
            ssm_state,
            suffix_status: None,
            state_advance,
            conv_dim: self.conv_dim,
            total_proj_dim: self.total_proj_dim,
            is_empty: true,
        }))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let SublayerInput::Single(hidden) = hidden else {
            // Rejected in `TransformerLayer::new`.
            unreachable!()
        };

        let command_buffer = &mut *command_buffer.debug_group("delta net");
        let Some(state) = state else {
            return self.encode_stateless(hidden, batch_dim, command_buffer);
        };

        let state = state.downcast::<DeltaNetState<B>>().expect("incorrect type of delta net state");
        let MaybeMut::Mut(state) = state else {
            panic!("delta net doesn't support immutable state");
        };

        assert!(state.suffix_status.is_none(), "delta net called with state with an unaccepted suffix");

        if state.is_empty {
            command_buffer.encode_fill(&mut state.conv_state, 0);
            command_buffer.encode_fill(&mut state.ssm_state, 0);
            state.is_empty = false;
        }

        let in_projected = self.in_projection.encode(hidden, batch_dim.size(), command_buffer)?;

        if !batch_dim.full_accept() {
            let output = self.encode_tree_verify(in_projected, batch_dim, state, command_buffer)?;
            return Ok(output);
        }

        let output = self.encode_flat(
            in_projected,
            batch_dim.size(),
            &mut state.conv_state,
            &mut state.ssm_state,
            command_buffer,
        )?;

        state.suffix_status = Some(DeltaNetSuffixStatus::Flat {
            suffix_length: batch_dim.size(),
        });

        Ok(output)
    }
}
