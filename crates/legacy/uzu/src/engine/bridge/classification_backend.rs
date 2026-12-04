use std::{path::PathBuf, pin::Pin, sync::Arc};

use futures::{StreamExt, stream};
use shoji::{
    traits::{
        State as ShojiState,
        backend::{
            Error as BackendError, Instance as BackendInstance, InstanceStream, NoMetricsStream,
            classification::{
                ClassifierOutput as ShojiClassifierOutput, Instance as ClassificationInstance,
                StreamConfig as ClassificationStreamConfig, StreamInput as ClassificationStreamInput,
                StreamMetrics as ClassificationStreamMetrics, StreamOutput as ClassificationStreamOutput,
            },
        },
    },
    types::session::classification::TokenCodecConfig,
};
use tokenizers::Tokenizer;
use tokio_util::sync::CancellationToken;
use uzu_engine::{
    backends::Backend,
    engine::{Engine, classifier_model::ClassifierModel},
};

use crate::engine::bridge::helpers::shoji_token_codec_config;

pub struct UzuClassificationBackendInstance<B: Backend> {
    engine: Arc<Engine<B>>,
    model: Arc<ClassifierModel<B>>,
}

impl<B: Backend> UzuClassificationBackendInstance<B> {
    pub async fn new(
        engine: Arc<Engine<B>>,
        model_path: String,
    ) -> Result<Self, BackendError> {
        let model_path = PathBuf::from(model_path);
        let model = engine.load_classifier_model(&model_path).await.map_err(|err| err.to_string())?;
        Ok(Self {
            engine,
            model: Arc::new(model),
        })
    }
}

impl<B: Backend> BackendInstance for UzuClassificationBackendInstance<B> {
    type StreamConfig = ClassificationStreamConfig;
    type StreamInput = ClassificationStreamInput;
    type StreamOutput = ClassificationStreamOutput;
    type StreamMetrics = ClassificationStreamMetrics;

    fn state(&self) -> Pin<Box<dyn Future<Output = Result<Box<dyn ShojiState>, BackendError>> + Send + '_>> {
        Box::pin(async move { Ok(Box::new(State) as Box<dyn ShojiState>) })
    }

    fn stream<'a>(
        &'a self,
        input: &'a Self::StreamInput,
        _state: &'a mut dyn ShojiState,
        _config: Self::StreamConfig,
        cancel_token: CancellationToken,
    ) -> Pin<
        Box<
            dyn InstanceStream<Item = Result<Self::StreamOutput, BackendError>, Metrics = ClassificationStreamMetrics>
                + Send
                + 'a,
        >,
    > {
        Box::pin(NoMetricsStream::new(
            stream::once(async move {
                let output = self.model.classify(input).await.map_err(|err| BackendError::from(err.to_string()))?;
                Ok(ShojiClassifierOutput {
                    logits: output.logits,
                    probabilities: output.probabilities,
                })
            })
            .take_until(cancel_token.cancelled_owned()),
        ))
    }

    fn peak_memory_usage(&self) -> Option<usize> {
        self.engine.peak_memory_usage()
    }
}

impl<B: Backend> ClassificationInstance for UzuClassificationBackendInstance<B> {
    fn tokenizer(&self) -> Arc<Tokenizer> {
        self.model.tokenizer().clone()
    }

    fn token_codec_config(&self) -> TokenCodecConfig {
        shoji_token_codec_config(self.model.token_codec_config())
    }
}

#[derive(Debug, Clone)]
struct State;

impl ShojiState for State {}
