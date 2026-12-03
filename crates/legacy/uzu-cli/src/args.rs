//! Command line surface, modelled on `llama-cli`.
//!
//! Flags that map onto something the uzu engine can do are real clap arguments. Flags that
//! llama.cpp has but that make no sense for uzu (CPU threads, GPU layer counts, mmap, ...) are
//! accepted and ignored with a warning, so command lines copied from llama.cpp docs keep working.
//! Flags that would change generation but that the engine cannot honour yet are rejected with an
//! error instead of being silently ignored.

use clap::Parser;

/// Single-dash multi-letter flags used by llama.cpp, rewritten to the long form clap understands.
const SINGLE_DASH_ALIASES: &[(&str, &str)] = &[
    ("-sys", "--system-prompt"),
    ("-sysf", "--system-prompt-file"),
    ("-cnv", "--conversation"),
    ("-no-cnv", "--no-conversation"),
    ("-st", "--single-turn"),
];

/// Flags accepted for llama.cpp compatibility and ignored. The bool says whether the flag takes a value.
/// (`-fa` may or may not be followed by a value; it is handled separately.)
const IGNORED_FLAGS: &[(&str, bool)] = &[
    ("-t", true),
    ("--threads", true),
    ("-tb", true),
    ("--threads-batch", true),
    ("-ngl", true),
    ("--n-gpu-layers", true),
    ("--gpu-layers", true),
    ("-mg", true),
    ("--main-gpu", true),
    ("-sm", true),
    ("--split-mode", true),
    ("-ts", true),
    ("--tensor-split", true),
    ("--keep", true),
    ("--numa", true),
    ("--rope-scaling", true),
    ("--rope-scale", true),
    ("--rope-freq-base", true),
    ("--rope-freq-scale", true),
    ("--chat-template", true),
    ("--chat-template-file", true),
    ("--chat-template-kwargs", true),
    ("--prompt-cache", true),
    ("--log-file", true),
    ("--samplers", true),
    ("--sampling-seq", true),
    ("--lora", true),
    ("-hf", true),
    ("-hfr", true),
    ("--mmap", false),
    ("--no-mmap", false),
    ("--mlock", false),
    ("--no-warmup", false),
    ("--warmup", false),
    ("-nkvo", false),
    ("--no-kv-offload", false),
    ("--no-context-shift", false),
    ("--context-shift", false),
    ("-cb", false),
    ("--cont-batching", false),
    ("--log-disable", false),
    ("--simple-io", false),
    ("--jinja", false),
    ("--no-jinja", false),
    ("--color", false),
    ("--no-color", false),
    ("--no-escape", false),
    ("--log-timestamps", false),
    ("--log-prefix", false),
];

/// Sampling options llama.cpp has that the uzu sampling kernel does not implement. Passing a
/// non-neutral value is an error; the neutral value is accepted so default command lines work.
const UNSUPPORTED_SAMPLERS: &[(&str, &str)] = &[
    ("--presence-penalty", "0"),
    ("--frequency-penalty", "0"),
    ("--typical", "1"),
    ("--typical-p", "1"),
    ("--mirostat", "0"),
    ("--mirostat-lr", "0.1"),
    ("--mirostat-ent", "5"),
    ("--xtc-probability", "0"),
    ("--xtc-threshold", "0.1"),
    ("--dry-multiplier", "0"),
    ("--dry-base", "1.75"),
    ("--dry-allowed-length", "2"),
    ("--dry-penalty-last-n", "-1"),
    ("--dry-sequence-breaker", ""),
    ("--top-n-sigma", "-1"),
    ("--tfs", "1"),
    ("--dynatemp-range", "0"),
    ("--dynatemp-exp", "1"),
    ("-l", ""),
    ("--logit-bias", ""),
    ("--ignore-eos", ""),
    ("--grammar", ""),
    ("--grammar-file", ""),
];

#[derive(Parser, Debug)]
#[command(
    name = "uzu-cli",
    version,
    about = "llama.cpp-style CLI for the uzu inference engine (Apple silicon)",
    after_help = "Flags from llama.cpp that do not apply to uzu (threads, GPU layers, mmap, ...) are accepted and ignored with a warning."
)]
pub struct Args {
    /// Path to the model folder (or its model.safetensors file), a Hugging Face repo id, or a Mirai registry id.
    #[arg(short = 'm', long, value_name = "MODEL")]
    pub model: String,

    /// Prompt to start generation with (first user message).
    #[arg(short = 'p', long, value_name = "PROMPT")]
    pub prompt: Option<String>,

    /// Read the prompt from a file.
    #[arg(short = 'f', long, value_name = "FILE", conflicts_with = "prompt")]
    pub file: Option<String>,

    /// System prompt.
    #[arg(short = 'S', long, value_name = "PROMPT")]
    pub system_prompt: Option<String>,

    /// Read the system prompt from a file.
    #[arg(short = 'F', long, value_name = "FILE", conflicts_with = "system_prompt")]
    pub system_prompt_file: Option<String>,

    /// Number of tokens to generate per reply. -1 and -2 mean no limit (stop at end-of-turn or when the context is full).
    #[arg(short = 'n', long = "predict", alias = "n-predict", value_name = "N", default_value_t = -1, allow_negative_numbers = true)]
    pub n_predict: i64,

    /// Context size in tokens. 0 uses the model's recommended length; `max` uses the longest the model supports.
    #[arg(short = 'c', long = "ctx-size", value_name = "N|max", default_value = "0")]
    pub ctx_size: String,

    /// Sampling seed. -1 picks the engine default.
    #[arg(short = 's', long, value_name = "SEED", allow_negative_numbers = true)]
    pub seed: Option<i64>,

    /// Temperature. 0 means greedy decoding.
    #[arg(short = 'T', long, value_name = "T", allow_negative_numbers = true)]
    pub temp: Option<f64>,

    /// Top-k sampling. 0 disables it.
    #[arg(short = 'K', long, value_name = "N", allow_negative_numbers = true)]
    pub top_k: Option<i64>,

    /// Top-p (nucleus) sampling. 1.0 disables it.
    #[arg(short = 'P', long, value_name = "P")]
    pub top_p: Option<f64>,

    /// Min-p sampling. 0.0 disables it.
    #[arg(short = 'M', long, value_name = "P")]
    pub min_p: Option<f64>,

    /// Penalty applied to recently generated tokens. 1.0 disables it.
    #[arg(short = 'R', long, value_name = "N")]
    pub repeat_penalty: Option<f64>,

    /// How many recent tokens the repeat penalty looks at. 0 disables the penalty. Default 64 when --repeat-penalty is used.
    #[arg(short = 'L', long, value_name = "N", allow_negative_numbers = true)]
    pub repeat_last_n: Option<i64>,

    /// Greedy decoding (same as --temp 0).
    #[arg(short = 'g', long)]
    pub greedy: bool,

    /// Stop generation when this string is produced (repeatable). Same as llama.cpp's reverse prompt.
    #[arg(short = 'r', long = "reverse-prompt", alias = "stop", value_name = "TEXT")]
    pub reverse_prompt: Vec<String>,

    /// Run as a multi-turn chat (default when no prompt is given).
    #[arg(long, alias = "interactive", short = 'i', overrides_with = "no_conversation")]
    pub conversation: bool,

    /// Do not enter chat mode after the first reply.
    #[arg(short = 'N', long, overrides_with = "conversation")]
    pub no_conversation: bool,

    /// Answer the prompt once and exit.
    #[arg(short = 'o', long)]
    pub single_turn: bool,

    /// Wait for user input before the first reply, even when a prompt was given.
    #[arg(short = 'a', long)]
    pub interactive_first: bool,

    /// Constrain output to JSON matching this schema (string).
    #[arg(short = 'j', long, value_name = "SCHEMA")]
    pub json_schema: Option<String>,

    /// Constrain output to JSON matching the schema in this file.
    #[arg(short = 'J', long, value_name = "FILE", conflicts_with = "json_schema")]
    pub json_schema_file: Option<String>,

    /// Constrain output to any valid JSON.
    #[arg(short = 'Z', long)]
    pub json: bool,

    /// Constrain output to a regular expression (uzu extension; replaces llama.cpp's GBNF grammars).
    #[arg(short = 'x', long, value_name = "REGEX")]
    pub regex: Option<String>,

    /// Image to attach to the first message (repeatable).
    #[arg(short = 'I', long, value_name = "FILE")]
    pub image: Vec<String>,

    /// Reasoning effort: disabled, default, low, medium, high, xhigh.
    #[arg(short = 'E', long, value_name = "EFFORT")]
    pub reasoning_effort: Option<String>,

    /// llama.cpp style thinking switch: 0 disables thinking, -1 leaves it to the model.
    #[arg(short = 'B', long, value_name = "N", allow_negative_numbers = true)]
    pub reasoning_budget: Option<i64>,

    /// Do not print the model's thinking, only the answer.
    #[arg(short = 'H', long)]
    pub hide_thinking: bool,

    /// Do not echo the prompt before the reply.
    #[arg(short = 'D', long)]
    pub no_display_prompt: bool,

    /// Print resolved settings before generating.
    #[arg(short = 'v', long)]
    pub verbose_prompt: bool,

    /// Process escape sequences (\n, \t, \\, ...) in prompts.
    #[arg(short = 'e', long)]
    pub escape: bool,

    /// Do not print timing statistics.
    #[arg(short = 'q', long)]
    pub no_perf: bool,

    /// Disable the built-in date/time and sleep tools.
    #[arg(long, hide = true)]
    pub no_tools: bool,
}

/// Parses `std::env::args`, translating llama.cpp spellings first.
pub fn parse() -> anyhow::Result<Args> {
    parse_from(std::env::args().collect())
}

pub fn parse_from(raw: Vec<String>) -> anyhow::Result<Args> {
    let cleaned = preprocess(raw)?;
    Ok(Args::parse_from(cleaned))
}

pub fn preprocess(raw: Vec<String>) -> anyhow::Result<Vec<String>> {
    preprocess_with(raw, &[])
}

/// `extra_ignored` are mode-specific flags that are accepted and ignored (name, takes a value).
pub fn preprocess_with(
    raw: Vec<String>,
    extra_ignored: &[(&str, bool)],
) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut iter = raw.into_iter();
    out.extend(iter.next()); // program name
    let mut rest = iter.peekable();
    while let Some(arg) = rest.next() {
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) if flag.starts_with('-') => (flag.to_string(), Some(value.to_string())),
            _ => (arg.clone(), None),
        };

        if let Some((_, long)) = SINGLE_DASH_ALIASES.iter().find(|(short, _)| *short == flag) {
            out.push(match inline_value {
                Some(value) => format!("{long}={value}"),
                None => (*long).to_string(),
            });
            continue;
        }

        if flag == "-fa" || flag == "--flash-attn" {
            let value = match inline_value.clone() {
                Some(value) => Some(value),
                None if matches!(rest.peek().map(String::as_str), Some("on" | "off" | "auto")) => rest.next(),
                None => None,
            };
            // uzu always runs its fused attention kernels, which is what `-fa on` asks for.
            if matches!(value.as_deref(), Some("off" | "0" | "false")) {
                eprintln!("warning: {flag} off ignored: uzu always uses its fused attention kernels");
            }
            continue;
        }

        if matches!(flag.as_str(), "-ctk" | "--cache-type-k" | "-ctv" | "--cache-type-v") {
            let value = match inline_value {
                Some(value) => value,
                None => rest.next().unwrap_or_default(),
            };
            // uzu's KV cache is always int8 with a bf16 scale per key and head (the same size class as q8_0).
            match value.as_str() {
                "q8_0" | "q8" | "int8" => {}
                other => eprintln!(
                    "warning: {flag} {other} ignored: the uzu KV cache is always int8 (like q8_0); other cache types are not available"
                ),
            }
            continue;
        }

        if matches!(flag.as_str(), "-b" | "--batch-size" | "-ub" | "--ubatch-size") {
            let value = match inline_value {
                Some(value) => value,
                None => rest.next().unwrap_or_default(),
            };
            eprintln!("note: {flag} {value} is not supported by uzu (it picks its own prefill chunking); starting without it");
            continue;
        }

        if matches!(flag.as_str(), "-np" | "--parallel") {
            let value = match inline_value {
                Some(value) => value,
                None => rest.next().unwrap_or_default(),
            };
            if value != "1" {
                eprintln!("warning: {flag} {value} ignored: uzu serves one request at a time (-np 1)");
            }
            continue;
        }

        if let Some((_, takes_value)) = IGNORED_FLAGS.iter().chain(extra_ignored).find(|(name, _)| *name == flag) {
            eprintln!("warning: {flag} ignored: not applicable to the uzu engine");
            if *takes_value && inline_value.is_none() {
                rest.next();
            }
            continue;
        }

        if let Some((_, neutral)) = UNSUPPORTED_SAMPLERS.iter().find(|(name, _)| *name == flag) {
            let takes_value = !matches!(flag.as_str(), "--ignore-eos");
            let value = match (inline_value, takes_value) {
                (Some(value), _) => value,
                (None, true) => rest.next().unwrap_or_default(),
                (None, false) => String::from("on"),
            };
            if !neutral_value(&value, neutral) {
                anyhow::bail!(
                    "{flag} {value} is not supported by the uzu sampling kernel yet. \
                     Supported sampling flags: --temp --top-k --top-p --min-p --repeat-penalty --repeat-last-n --seed --greedy"
                );
            }
            continue;
        }

        out.push(arg);
    }
    Ok(out)
}

fn neutral_value(
    value: &str,
    neutral: &str,
) -> bool {
    if neutral.is_empty() {
        return false;
    }
    match (value.parse::<f64>(), neutral.parse::<f64>()) {
        (Ok(value), Ok(neutral)) => (value - neutral).abs() < f64::EPSILON,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> anyhow::Result<Args> {
        let raw = std::iter::once("uzu-cli").chain(args.iter().copied()).map(String::from).collect();
        let cleaned = preprocess(raw)?;
        Ok(Args::try_parse_from(cleaned)?)
    }

    #[test]
    fn llama_cpp_spellings_work() {
        let args = parse(&["-m", "x", "-sys", "be brief", "-cnv", "-ngl", "99", "-fa", "on", "-t", "8", "-n", "128"]).unwrap();
        assert_eq!(args.system_prompt.as_deref(), Some("be brief"));
        assert!(args.conversation);
        assert_eq!(args.n_predict, 128);
    }

    #[test]
    fn equals_form_and_negative_values() {
        let args = parse(&["-m", "x", "--temp=0.7", "-n", "-2", "-s", "-1"]).unwrap();
        assert_eq!(args.temp, Some(0.7));
        assert_eq!(args.n_predict, -2);
        assert_eq!(args.seed, Some(-1));
    }

    #[test]
    fn neutral_unsupported_sampler_is_accepted() {
        assert!(parse(&["-m", "x", "--presence-penalty", "0", "--mirostat", "0"]).is_ok());
    }

    #[test]
    fn active_unsupported_sampler_is_rejected() {
        assert!(parse(&["-m", "x", "--mirostat", "2"]).is_err());
        assert!(parse(&["-m", "x", "--frequency-penalty=0.5"]).is_err());
        assert!(parse(&["-m", "x", "--grammar", "root ::= x"]).is_err());
    }

    #[test]
    fn every_option_has_short_and_long_form() {
        use clap::CommandFactory;
        for arg in Args::command().get_arguments() {
            let id = arg.get_id().as_str();
            if matches!(id, "no_tools" | "help" | "version") {
                continue;
            }
            assert!(arg.get_short().is_some(), "{id} has no short flag");
            assert!(arg.get_long().is_some(), "{id} has no long flag");
        }
    }

    #[test]
    fn model_short_and_long() {
        assert_eq!(parse(&["-m", "/a/b"]).unwrap().model, "/a/b");
        assert_eq!(parse(&["--model", "/a/b"]).unwrap().model, "/a/b");
        assert_eq!(parse(&["--model=/a/b"]).unwrap().model, "/a/b");
    }

    #[test]
    fn repeated_stop_strings() {
        let args = parse(&["-m", "x", "-r", "User:", "--stop", "###"]).unwrap();
        assert_eq!(args.reverse_prompt, vec!["User:", "###"]);
    }
}
