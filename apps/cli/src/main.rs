use std::io::{self, IsTerminal, Read};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use shoji::types::basic::ReasoningEffort;

use crate::{
    common::cli_helpers::{load_default_model_identifier, resolve_grammar_from_args, run_available, run_list_sessions},
    interactive::{InteractiveOptions, NonInteractiveOptions},
};

mod common;
mod interactive;
mod server;
mod storage;

#[derive(Args, Clone, Default)]
struct GenerationArgs {
    /// Model identifier, repository ID, or local model directory (defaults to saved model).
    #[arg(long, value_name = "MODEL")]
    model: Option<String>,
    /// System instructions prepended to the conversation.
    #[arg(short = 'i', long = "instructions", visible_aliases = ["system", "system-prompt"], value_name = "TEXT")]
    instructions: Option<String>,
    /// Sampling temperature override (0 uses greedy decoding).
    #[arg(short = 't', long = "temperature", value_name = "FLOAT")]
    temperature: Option<f64>,
    /// Reasoning effort: disabled, default, low, medium, high, or xhigh.
    /// Overrides the saved preference for this run only; never persisted.
    #[arg(long, value_name = "EFFORT")]
    reasoning_effort: Option<ReasoningEffort>,
    /// Sampling seed for chat sessions. In server mode, the seed for requests that don't set `seed`.
    #[arg(long, value_name = "SEED", allow_negative_numbers = true, global = true)]
    seed: Option<i64>,
    /// JSON schema file path or inline JSON schema constraining structured output.
    #[arg(long, value_name = "SCHEMA")]
    schema: Option<String>,
    /// Constrain output to valid JSON.
    #[arg(long)]
    json: bool,
    /// Maximum tokens to generate in one-shot mode.
    #[arg(long, value_name = "COUNT")]
    max_tokens: Option<u32>,
}

#[derive(Parser)]
#[command(
    name = "uzu",
    bin_name = "uzu",
    version,
    about = "Uzu local AI CLI — interactive chat, scripted prompts, structured JSON & OpenAI server",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    /// Send a one-shot prompt, stream the reply, and exit.
    #[arg(short = 'p', short_alias = 'm', long = "prompt", visible_alias = "message", value_name = "TEXT")]
    prompt: Option<String>,
    #[command(flatten)]
    generation: GenerationArgs,
    /// Disable built-in tools in interactive chat sessions.
    #[arg(long)]
    no_tools: bool,
    /// Resume a saved chat session (defaults to latest when ID omitted).
    #[arg(long = "resume", value_name = "SESSION_ID", num_args = 0..=1, default_missing_value = "latest")]
    resume: Option<String>,
    /// List saved chat sessions and exit.
    #[arg(long = "list-sessions")]
    list_sessions: bool,
    /// Run interactive session ephemerally without saving conversation history.
    #[arg(long = "no-save")]
    no_save: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start an interactive multi-turn terminal chat session.
    Chat {
        #[command(flatten)]
        generation: GenerationArgs,
        /// Disable built-in tools in interactive chat sessions.
        #[arg(long)]
        no_tools: bool,
        /// Resume a saved chat session (defaults to latest when ID omitted).
        #[arg(long = "resume", value_name = "SESSION_ID", num_args = 0..=1, default_missing_value = "latest")]
        resume: Option<String>,
        /// Run ephemerally without saving conversation history.
        #[arg(long = "no-save")]
        no_save: bool,
    },
    /// Generate a single response from a prompt or piped stdin.
    Respond {
        /// Prompt text (optional when piping via stdin).
        prompt: Option<String>,
        #[command(flatten)]
        generation: GenerationArgs,
    },
    /// Check hardware backend readiness and locally available models.
    #[command(visible_alias = "models")]
    Available,
    /// List checkpoints for a model family.
    ListCheckpoints {
        /// Model ID shown by `list-models`.
        #[arg(value_name = "MODEL_ID")]
        model_id: String,
    },
    /// List available catalog models.
    ListModels,
    /// Start an OpenAI-compatible HTTP completions server.
    #[command(visible_alias = "server")]
    Serve {
        /// Model identifier, repository ID, or local model directory (defaults to saved model).
        #[arg(long, value_name = "MODEL")]
        model: Option<String>,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Reuse the previous request's state when the new prompt extends it (enabled by default).
        #[arg(long = "prefix-cache", action = clap::ArgAction::SetTrue, conflicts_with = "no_prefix_cache")]
        prefix_cache: bool,
        /// Reset the session on every request, disabling prefix cache reuse.
        #[arg(long = "no-prefix-cache", action = clap::ArgAction::SetTrue)]
        no_prefix_cache: bool,
        /// Print verbose information into the file log.
        #[arg(long)]
        verbose_file_log: bool,
    },
    /// Open interactive 3-column model storage manager.
    Storage {
        #[arg(long, value_enum, default_value_t = storage::DownloadManagerCliType::default())]
        download_manager: storage::DownloadManagerCliType,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if !matches!(cli.command, Some(Commands::Serve { .. }))
        && std::env::var("MIRAI_FILE_LOG").as_deref() != Ok("0")
        && let Some(path) = uzu::storage::default_base_path()
        && let Ok((dispatch, _guard)) = uzu::logs::file(&path)
    {
        use tracing::instrument::WithSubscriber;
        return run(cli).with_subscriber(dispatch).await;
    }
    run(cli).await
}

fn read_piped_stdin() -> Result<Option<String>> {
    if io::stdin().is_terminal() {
        return Ok(None);
    }
    let mut buffer = String::new();
    io::stdin().read_to_string(&mut buffer)?;
    let trimmed = buffer.trim().to_string();
    Ok((!trimmed.is_empty()).then_some(trimmed))
}

fn combine_prompt(
    stdin_text: Option<String>,
    explicit: Option<String>,
) -> Option<String> {
    match (stdin_text, explicit) {
        (Some(input), Some(prompt)) => Some(format!("{input}\n\n{prompt}")),
        (Some(input), None) => Some(input),
        (None, Some(prompt)) => Some(prompt),
        (None, None) => None,
    }
}

async fn run_one_shot(
    prompt: String,
    gen_args: GenerationArgs,
) -> Result<()> {
    let grammar = resolve_grammar_from_args(gen_args.schema.as_deref(), gen_args.json)?;
    interactive::run_non_interactive(NonInteractiveOptions {
        model: gen_args.model,
        prompt,
        instructions: gen_args.instructions,
        temperature: gen_args.temperature,
        reasoning_effort: gen_args.reasoning_effort,
        seed: gen_args.seed,
        grammar,
        token_limit: gen_args.max_tokens,
    })
    .await
}

async fn run(cli: Cli) -> Result<()> {
    if cli.list_sessions {
        return run_list_sessions();
    }

    let seed = cli.generation.seed;
    match cli.command {
        Some(Commands::Available) => run_available().await?,
        Some(Commands::ListCheckpoints {
            model_id,
        }) => interactive::run_list_checkpoints(model_id).await?,
        Some(Commands::ListModels) => interactive::run_list_models().await?,
        Some(Commands::Serve {
            model,
            port,
            host,
            prefix_cache,
            no_prefix_cache,
            verbose_file_log,
        }) => {
            let resolved_model =
                model.or_else(load_default_model_identifier).context("No --model passed and no default model saved")?;
            server::run_server(resolved_model, host, port, prefix_cache || !no_prefix_cache, verbose_file_log, seed)
                .await?;
        },
        Some(Commands::Storage {
            download_manager,
        }) => storage::run(download_manager).await?,
        Some(Commands::Respond {
            prompt,
            generation,
        }) => {
            let piped = read_piped_stdin()?;
            let combined =
                combine_prompt(piped, prompt).context("No prompt provided (pass text argument or pipe stdin)")?;
            run_one_shot(combined, generation).await?;
        },
        Some(Commands::Chat {
            generation,
            no_tools,
            resume,
            no_save,
        }) => {
            interactive::run_interactive(InteractiveOptions {
                model: generation.model,
                reasoning_effort: generation.reasoning_effort,
                seed: generation.seed,
                no_tools,
                instructions: generation.instructions,
                temperature: generation.temperature,
                resume,
                no_save,
            })
            .await?;
        },
        None => {
            let piped = read_piped_stdin()?;
            if let Some(prompt) = combine_prompt(piped, cli.prompt) {
                run_one_shot(prompt, cli.generation).await?;
            } else {
                interactive::run_interactive(InteractiveOptions {
                    model: cli.generation.model,
                    reasoning_effort: cli.generation.reasoning_effort,
                    seed: cli.generation.seed,
                    no_tools: cli.no_tools,
                    instructions: cli.generation.instructions,
                    temperature: cli.generation.temperature,
                    resume: cli.resume,
                    no_save: cli.no_save,
                })
                .await?;
            }
        },
    }

    Ok(())
}
