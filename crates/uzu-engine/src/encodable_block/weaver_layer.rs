use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::rope::RoPEKind,
        kernel::{AncestorAttentionKernel, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel},
    },
    config::{
        activation::{AnyActivation, silu::SiLU},
        mlp::{AnyMLPConfig, dense_mlp::DenseMLPConfig},
        weaver::WeaverConfig,
    },
    encodable_block::{
        batch_topology::{BatchKind, BatchTopology},
        draft::common::DATA_TYPE,
        linear::Linear,
        mixer::attention::{KVCache, KVCacheState, rope::RoPE},
        mlp::Mlp,
        normalization::{Normalization, ShortcutMode},
        weaver::{WeaverEncodeError, WeaverNewError},
    },
    safetensors::ParameterTree,
};

pub struct PreparedPrefixAttention<B: Backend> {
    pub query_codes: B::ScratchBuffer,
    pub query_scales: B::ScratchBuffer,
    pub kv_cache: KVCache<B>,
}

pub struct WeaverLayer<B: Backend> {
    pub pre_attention_norm: Normalization<B>,
    pub qkv_projection: Box<dyn Linear<B>>,
    attention_prepare: <B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    pub prefix_attention: <B::Kernels as Kernels<B>>::AttentionKernel,
    pub ancestor_attention: <B::Kernels as Kernels<B>>::AncestorAttentionKernel,
    out_projection: Box<dyn Linear<B>>,
    pre_mlp_norm: Normalization<B>,
    mlp: Box<dyn Mlp<B>>,
    pub attention_scale: f32,
    model_dim: u32,
    num_heads: u32,
    pub max_depth: u32,
}

impl<B: Backend> WeaverLayer<B> {
    pub async fn new(
        add_to_residual: bool,
        config: &WeaverConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, WeaverNewError<B>> {
        let WeaverConfig {
            model_dim,
            hidden_dim,
            num_heads,
            max_depth,
            ref norm_config,
            ref linear_config,
            ..
        } = *config;
        let head_dim = model_dim / num_heads;
        let attention_scale = 1.0 / (head_dim as f32).sqrt();
        let qkv_projection = <dyn Linear<B>>::new(
            model_dim,
            3 * model_dim,
            DATA_TYPE,
            false,
            &parameter_tree.subtree("qkv_projection"),
            context,
        )
        .await?;
        let out_projection = <dyn Linear<B>>::new(
            model_dim,
            model_dim,
            DATA_TYPE,
            false,
            &parameter_tree.subtree("out_projection"),
            context,
        )
        .await?;
        let prefix_attention = <B::Kernels as Kernels<B>>::AttentionKernel::new(
            context,
            AttentionKernelConfig {
                head_dim,
                num_groups: num_heads,
                num_q_heads: num_heads,
                has_sinks: false,
                gate_row_stride: None,
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: Some(attention_scale),
                data_type: DATA_TYPE,
                sparse_compression_ratio: None,
                token_logit_bias: None,
            },
        )
        .map_err(WeaverNewError::Attention)?;
        let attention_prepare = <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
            context,
            DATA_TYPE,
            head_dim,
            RoPEKind::Sequential,
            0,
            Some(head_dim),
            num_heads,
            prefix_attention.kv_layout().backend_opaque_layout,
            true,
            true,
            false,
            false,
            false,
            false,
            0,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .map_err(WeaverNewError::Backend)?;
        let pre_attention_norm = Normalization::new(
            model_dim,
            DATA_TYPE,
            DATA_TYPE,
            None,
            if add_to_residual {
                ShortcutMode::AddBeforeNorm
            } else {
                ShortcutMode::Copy
            },
            norm_config,
            &parameter_tree.subtree("pre_attention_norm"),
            context,
        )
        .await?;
        let pre_mlp_norm = Normalization::new(
            model_dim,
            DATA_TYPE,
            DATA_TYPE,
            None,
            ShortcutMode::AddBeforeNorm,
            norm_config,
            &parameter_tree.subtree("pre_mlp_norm"),
            context,
        )
        .await?;
        let mlp_config = AnyMLPConfig::DenseMLPConfig(DenseMLPConfig::unclipped(
            linear_config.clone(),
            AnyActivation::SiLU(SiLU::default()),
            true,
            true,
        ));
        let (mlp, up_input_hadamard_factors) =
            <dyn Mlp<B>>::new(model_dim, hidden_dim, DATA_TYPE, &mlp_config, &parameter_tree.subtree("mlp"), context)
                .await?;
        assert!(up_input_hadamard_factors.is_none(), "Weaver MLP does not support input Hadamard factors");
        let ancestor_attention = <B::Kernels as Kernels<B>>::AncestorAttentionKernel::new(
            context,
            head_dim,
            num_heads,
            prefix_attention.kv_layout().backend_opaque_layout,
        )
        .map_err(WeaverNewError::Backend)?;
        Ok(Self {
            qkv_projection,
            out_projection,
            prefix_attention,
            attention_prepare,
            pre_attention_norm,
            pre_mlp_norm,
            mlp,
            ancestor_attention,
            attention_scale,
            model_dim,
            num_heads,
            max_depth,
        })
    }

    pub fn encode_prefix_attention(
        &self,
        residual_input: impl BufferRef<B>,
        residual_state: &mut B::ScratchBuffer,
        rope: &RoPE<B>,
        token_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<PreparedPrefixAttention<B>, WeaverEncodeError<B>> {
        let input = self
            .pre_attention_norm
            .encode(residual_input, 0, token_count, Some(residual_state), None, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        let qkv = self.qkv_projection.encode(input, token_count, command_buffer)?;
        let mut query_codes = command_buffer
            .allocate_scratch((token_count * self.model_dim) as usize)
            .map_err(WeaverEncodeError::Backend)?;
        let mut query_scales = command_buffer
            .allocate_scratch_for_shape(&[token_count, self.num_heads], DATA_TYPE)
            .map_err(WeaverEncodeError::Backend)?;
        let mut kv_cache = KVCache::allocate_scratch(self.prefix_attention.kv_layout(), token_count, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        let rope = rope.arguments(&BatchKind::Flat, KVCacheState::new(0, None));
        self.attention_prepare.encode(
            &qkv,
            Some(&mut query_codes),
            Some(&mut query_scales),
            Some(kv_cache.k_codes.as_mut()),
            Some(kv_cache.k_scales.as_mut()),
            Some(kv_cache.v_codes.as_mut()),
            Some(kv_cache.v_scales.as_mut()),
            Some(rope.inverse_frequencies),
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            Default::default(),
            self.num_heads,
            Some(rope.scale),
            Some(rope.position_offset),
            rope.grid,
            0,
            3 * self.model_dim,
            token_count,
            None,
            None,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            command_buffer,
        );
        Ok(PreparedPrefixAttention {
            query_codes,
            query_scales,
            kv_cache,
        })
    }

    pub fn encode_post_attention(
        &self,
        attention_output: B::ScratchBuffer,
        residual_state: &mut B::ScratchBuffer,
        token_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, WeaverEncodeError<B>> {
        let projected_attention = self.out_projection.encode(attention_output, token_count, command_buffer)?;
        let mlp_input = self
            .pre_mlp_norm
            .encode(&projected_attention, 0, token_count, Some(residual_state), None, command_buffer)
            .map_err(WeaverEncodeError::Backend)?;
        self.mlp.encode(mlp_input, &BatchTopology::flat(token_count), command_buffer).map_err(WeaverEncodeError::Mlp)
    }
}
