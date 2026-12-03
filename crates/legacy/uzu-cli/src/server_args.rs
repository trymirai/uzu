//! `uzu-cli server`: flags modelled on `llama-server`.
//!
//! The OpenAI-compatible server itself is the stock one from the `cli` crate; these flags set
//! server-wide defaults (context size, sampling, token limit, ...) that individual requests can
//! still override.

use clap::Parser;

use crate::args::preprocess_with;

/// llama-server flags with no uzu equivalent. Accepted and ignored with a warning.
const IGNORED_SERVER_FLAGS: &[(&str, bool)] = &[
    ("--no-webui", false),
    ("--webui", false),
    ("--metrics", false),
    ("--props", false),
    ("--slots", false),
    ("--no-slots", false),
    ("--timeout", true),
    ("-to", true),
    ("--threads-http", true),
    ("--path", true),
    ("--api-prefix", true),
    ("--media-path", true),
    ("--ctx-checkpoints", true),
    ("--cache-reuse", true),
    ("--slot-save-path", true),
    ("--slot-prompt-similarity", true),
    ("-sps", true),
    ("--reuse-port", false),
    ("--sleep-idle-seconds", true),
    ("-kvu", false),
    ("--kv-unified", false),
    ("--embedding", false),
    ("--embeddings", false),
    ("--reranking", false),
    ("--rerank", false),
    ("--pooling", true),
];

#[derive(Parser, Debug)]
#[command(
    name = "uzu-cli server",
    version,
    about = "OpenAI-compatible HTTP server for uzu, with llama-server style flags",
    after_help = "Endpoints: POST /v1/chat/completions, GET /v1/models, GET /health.\n\
                  Request fields (temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, stop, seed, \
                  response_format, tools, reasoning_effort, enable_thinking) override the flags below per request.\n\
                  llama-server flags that do not apply to uzu are accepted and ignored with a warning."
)]
pub struct ServerArgs {
    /// Path to the model folder (or its model.safetensors file), a Hugging Face repo id, or a Mirai registry id.
    #[arg(short = 'm', long, value_name = "MODEL")]
    pub model: String,

    /// Model name reported by /v1/models and in responses. Defaults to the model identifier.
    #[arg(short = 'a', long, value_name = "NAME")]
    pub alias: Option<String>,

    /// Address to listen on. Use 0.0.0.0 to accept connections from other machines.
    #[arg(short = 'H', long, value_name = "ADDR", default_value = "127.0.0.1")]
    pub host: String,

    /// Port to listen on.
    #[arg(short = 'p', long, value_name = "PORT", default_value_t = 8080)]
    pub port: u16,

    /// Require this key as `Authorization: Bearer <key>` on API requests.
    #[arg(short = 'k', long, value_name = "KEY")]
    pub api_key: Option<String>,

    /// Read the API key from a file (first line).
    #[arg(short = 'A', long, value_name = "FILE", conflicts_with = "api_key")]
    pub api_key_file: Option<String>,

    /// Context size in tokens. 0 uses the model's recommended length; `max` uses the longest the model supports.
    #[arg(short = 'c', long = "ctx-size", value_name = "N|max", default_value = "0")]
    pub ctx_size: String,

    /// Default max new tokens per reply (requests can set max_tokens). -1 and -2 mean no limit.
    #[arg(short = 'n', long = "predict", alias = "n-predict", value_name = "N", default_value_t = -1, allow_negative_numbers = true)]
    pub n_predict: i64,

    /// Sampling seed. -1 picks the engine default.
    #[arg(short = 's', long, value_name = "SEED", allow_negative_numbers = true)]
    pub seed: Option<i64>,

    /// Default temperature. 0 means greedy decoding.
    #[arg(short = 'T', long, value_name = "T", allow_negative_numbers = true)]
    pub temp: Option<f64>,

    /// Default top-k. 0 disables it.
    #[arg(short = 'K', long, value_name = "N", allow_negative_numbers = true)]
    pub top_k: Option<i64>,

    /// Default top-p. 1.0 disables it.
    #[arg(short = 'P', long, value_name = "P")]
    pub top_p: Option<f64>,

    /// Default min-p. 0.0 disables it.
    #[arg(short = 'M', long, value_name = "P")]
    pub min_p: Option<f64>,

    /// Default repetition penalty. 1.0 disables it.
    #[arg(short = 'R', long, value_name = "N")]
    pub repeat_penalty: Option<f64>,

    /// Window for the repetition penalty. 0 disables the penalty. Default 64 when a penalty is set.
    #[arg(short = 'L', long, value_name = "N", allow_negative_numbers = true)]
    pub repeat_last_n: Option<i64>,

    /// Greedy decoding by default (same as --temp 0).
    #[arg(short = 'g', long)]
    pub greedy: bool,

    /// Constrain every reply without its own response_format to JSON matching this schema.
    #[arg(short = 'j', long, value_name = "SCHEMA")]
    pub json_schema: Option<String>,

    /// Same as --json-schema, with the schema read from a file.
    #[arg(short = 'J', long, value_name = "FILE", conflicts_with = "json_schema")]
    pub json_schema_file: Option<String>,

    /// Constrain every reply without its own response_format to valid JSON.
    #[arg(short = 'Z', long)]
    pub json: bool,

    /// Constrain every reply without its own response_format to a regular expression.
    #[arg(short = 'x', long, value_name = "REGEX")]
    pub regex: Option<String>,

    /// Default reasoning effort: disabled, default, low, medium, high, xhigh.
    #[arg(short = 'E', long, value_name = "EFFORT")]
    pub reasoning_effort: Option<String>,

    /// llama.cpp style thinking switch: 0 disables thinking by default.
    #[arg(short = 'B', long, value_name = "N", allow_negative_numbers = true)]
    pub reasoning_budget: Option<i64>,

    /// Reuse the previous request's state when a new prompt extends it (the default).
    #[arg(short = 'C', long, conflicts_with = "no_cache_prompt")]
    pub cache_prompt: bool,

    /// Start every request from scratch.
    #[arg(short = 'N', long)]
    pub no_cache_prompt: bool,

    /// Also write verbose request logs to ~/.cache/mirai/server/logs.
    #[arg(short = 'v', long)]
    pub verbose: bool,
}

pub fn parse_from(raw: Vec<String>) -> anyhow::Result<ServerArgs> {
    Ok(ServerArgs::parse_from(preprocess_with(raw, IGNORED_SERVER_FLAGS)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> anyhow::Result<ServerArgs> {
        let raw = std::iter::once("uzu-cli").chain(args.iter().copied()).map(String::from).collect();
        let cleaned = preprocess_with(raw, IGNORED_SERVER_FLAGS)?;
        Ok(ServerArgs::try_parse_from(cleaned)?)
    }

    #[test]
    fn llama_server_command_line() {
        let args = parse(&[
            "-m", "x", "--host", "0.0.0.0", "--port", "9000", "-c", "32768", "-ngl", "99", "--no-webui", "--jinja",
            "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--temp", "0.6", "-a", "qwen",
        ])
        .unwrap();
        assert_eq!((args.host.as_str(), args.port, args.ctx_size.as_str()), ("0.0.0.0", 9000, "32768"));
        assert_eq!(args.alias.as_deref(), Some("qwen"));
        assert_eq!(args.temp, Some(0.6));
    }

    #[test]
    fn defaults_match_llama_server() {
        let args = parse(&["-m", "x"]).unwrap();
        assert_eq!((args.host.as_str(), args.port), ("127.0.0.1", 8080));
    }

    #[test]
    fn active_unsupported_sampler_is_rejected() {
        assert!(parse(&["-m", "x", "--mirostat", "2"]).is_err());
        assert!(parse(&["-m", "x", "--presence-penalty", "0"]).is_ok());
    }

    #[test]
    fn every_option_has_short_and_long_form() {
        use clap::CommandFactory;
        for arg in ServerArgs::command().get_arguments() {
            let id = arg.get_id().as_str();
            if matches!(id, "help" | "version") {
                continue;
            }
            assert!(arg.get_short().is_some(), "{id} has no short flag");
            assert!(arg.get_long().is_some(), "{id} has no long flag");
        }
    }
}
