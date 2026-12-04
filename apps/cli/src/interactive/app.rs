use std::io::IsTerminal;

use iocraft::prelude::*;
use shoji::types::basic::ReasoningEffort;
use uzu::engine::{Engine, EngineConfig, EngineError};

use crate::interactive::components::Application;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CliError {
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error("Rendering error: {message}")]
    RenderingError {
        message: String,
    },
}

pub struct InteractiveOptions {
    pub model: Option<String>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub seed: Option<i64>,
    pub no_tools: bool,
    pub instructions: Option<String>,
    pub temperature: Option<f64>,
    pub resume: Option<String>,
    pub no_save: bool,
}

#[derive(Clone)]
pub struct CliApplication {
    engine: Engine,
}

impl CliApplication {
    pub async fn create(config: EngineConfig) -> Result<Self, CliError> {
        let engine = Engine::new(config).await?;
        Ok(Self::new(engine))
    }

    pub fn new(engine: Engine) -> Self {
        Self {
            engine,
        }
    }

    pub async fn run_with_options(
        &self,
        options: InteractiveOptions,
    ) -> Result<(), CliError> {
        if !std::io::stdout().is_terminal() {
            return Err(CliError::RenderingError {
                message: "stdout is not a terminal".to_string(),
            });
        }

        element! {
            Application(
                engine: Some(self.engine.clone()),
                model: options.model,
                reasoning_effort: options.reasoning_effort,
                seed: options.seed,
                no_tools: options.no_tools,
                instructions: options.instructions,
                temperature: options.temperature,
                resume: options.resume,
                no_save: options.no_save,
            )
        }
        .render_loop()
        .ignore_ctrl_c()
        .await
        .map_err(|error| CliError::RenderingError {
            message: error.to_string(),
        })?;

        Ok(())
    }
}
