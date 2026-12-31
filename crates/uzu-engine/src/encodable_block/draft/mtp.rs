use crate::{
    backends::common::Backend,
    config::mtp::MtpDraftConfig,
    data_type::DataType,
    encodable_block::{
        draft::common::DraftNewError,
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
};

/// Joins each token's embedding with the hidden state before it, the target's or the draft layer's own.
pub struct Mtp<B: Backend> {
    /// The draft layer was trained on hidden states after the target's output norm.
    pub target_output_norm: Normalization<B>,
    pub token_norm: Normalization<B>,
    pub hidden_norm: Normalization<B>,
    pub projection: Box<dyn Linear<B>>,
}

impl<B: Backend> Mtp<B> {
    pub async fn new(
        data_type: DataType,
        config: &MtpDraftConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DraftNewError<B>> {
        if config.target_layer_ids.len() != 1 || config.layer_configs.len() != 1 {
            return Err(DraftNewError::InvalidConfig("MTP drafts take one target layer and one draft layer"));
        }
        let norm = async |name: &str| {
            Normalization::new(
                config.model_dim,
                data_type,
                data_type,
                None,
                ShortcutMode::None,
                &config.input_norm_config,
                &parameter_tree.subtree(name),
                context,
            )
            .await
        };
        Ok(Self {
            target_output_norm: norm("target_output_norm").await?,
            token_norm: norm("token_norm").await?,
            hidden_norm: norm("hidden_norm").await?,
            projection: <dyn Linear<B>>::new(
                2 * config.model_dim,
                config.model_dim,
                data_type,
                false,
                &parameter_tree.subtree("projection"),
                context,
            )
            .await?,
        })
    }
}
