mod args;
mod sampling;
mod stream_filter;

use std::{
    io::{self, BufRead, IsTerminal, Write},
    time::Instant,
};

use anyhow::{Context, Result, bail};
use nagare::chat::{ChatSession, ChatSessionStreamChunk};
use shoji::types::{
    basic::{ContextLength, Grammar, ReasoningEffort, SamplingSeed},
    session::chat::{
        ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig, ChatReplyFinishReason, ChatReplyStats,
    },
};
use uzu::{
    engine::{Engine, EngineConfig},
    storage::DownloadPhase,
};

use crate::{
    args::Args,
    sampling::{SamplingFlags, build_policy},
    stream_filter::DeltaPrinter,
};

#[tokio::main]
async fn main() {
    let code = match args::parse() {
        Ok(args) => match run(args).await {
            Ok(code) => code,
            Err(error) => {
                eprintln!("error: {error:#}");
                1
            },
        },
        Err(error) => {
            eprintln!("error: {error:#}");
            2
        },
    };
    std::process::exit(code);
}

async fn run(args: Args) -> Result<i32> {
    let system_prompt = read_text_arg(args.system_prompt.clone(), args.system_prompt_file.as_deref())?
        .map(|text| unescape_if(args.escape, text));
    let prompt = read_text_arg(args.prompt.clone(), args.file.as_deref())?.map(|text| unescape_if(args.escape, text));
    let (config, grammar) = build_configs(&args)?;
    let effort = reasoning_effort(&args)?;

    let engine = Engine::new(EngineConfig::from_env()).await?;
    let reference = model_reference(&args.model);
    let model = engine.resolve_model(reference.clone()).await?.with_context(|| {
        format!("model not found: {reference} (pass a model folder, its model.safetensors file, a Hugging Face repo id, or a registry id)")
    })?;
    if !model.is_chat_capable() {
        bail!("{} is not a chat model", args.model);
    }
    if model.is_downloadable() {
        let download = engine.download(&model).await?;
        let mut announced = false;
        while let Some(update) = download.next().await {
            if !announced && update.is_in_progress() {
                eprintln!("downloading {}", model.identifier);
                announced = true;
            }
        }
        match engine.download_state(&model).await.map(|state| state.phase) {
            Some(DownloadPhase::Downloaded {}) => {},
            Some(DownloadPhase::Error {
                message,
            }) => bail!("download failed: {message}"),
            _ => bail!("download did not complete"),
        }
    }

    let load_started = Instant::now();
    let session = engine.chat(model.clone(), config).await.map_err(|error| explain_load_error(error.into(), &reference))?;
    eprintln!("model loaded in {:.1}s", load_started.elapsed().as_secs_f64());

    let defaults = session.sampling_defaults().await;
    let policy = build_policy(
        SamplingFlags {
            temp: args.temp,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p,
            repeat_penalty: args.repeat_penalty,
            repeat_last_n: args.repeat_last_n,
            greedy: args.greedy,
        },
        defaults,
    )?;
    let token_limit = (args.n_predict >= 0).then(|| u32::try_from(args.n_predict).unwrap_or(u32::MAX));
    let reply_config =
        ChatReplyConfig::default().with_token_limit(token_limit).with_sampling_policy(policy).with_grammar(grammar);

    if args.verbose_prompt {
        eprintln!("context: {}", args.ctx_size);
        eprintln!("sampling: {:?}", reply_config.sampling_policy);
        eprintln!("token limit: {token_limit:?}");
        eprintln!("stop strings: {:?}", args.reverse_prompt);
        eprintln!("reasoning effort: {effort:?}");
    }

    let conversation = if args.single_turn || args.no_conversation {
        false
    } else {
        args.conversation || prompt.is_none() || args.interactive_first
    };
    let interactive_input = io::stdin().is_terminal();

    let mut first_turn = true;
    let mut pending_prompt = if args.interactive_first { None } else { prompt };
    let mut images = args.image.clone();
    let mut exit_code = 0;

    loop {
        let user_text = match pending_prompt.take() {
            Some(text) => text,
            None => {
                if !conversation {
                    break;
                }
                match read_user_input(interactive_input).await? {
                    Some(text) if is_exit_command(&text) => break,
                    Some(text) => unescape_if(args.escape, text),
                    None => break,
                }
            },
        };
        if user_text.trim().is_empty() && images.is_empty() {
            continue;
        }

        let mut messages = Vec::new();
        if first_turn {
            let mut system = ChatMessage::system();
            let mut has_system = false;
            if let Some(effort) = effort {
                system = system.with_reasoning_effort(effort);
                has_system = true;
            }
            if let Some(text) = &system_prompt {
                system = system.with_text(text.clone());
                has_system = true;
            }
            if has_system {
                messages.push(system);
            }
        }
        let mut user = ChatMessage::user();
        for path in images.drain(..) {
            let bytes = std::fs::read(&path).with_context(|| format!("cannot read image {path}"))?;
            user = user.with_block(ChatContentBlock::Image {
                bytes,
            });
        }
        user = user.with_text(user_text.clone());
        messages.push(user);
        first_turn = false;

        if !args.no_display_prompt && !interactive_input && conversation {
            println!("> {user_text}");
        }

        match generate(&session, messages, reply_config.clone(), &args).await? {
            Outcome::Interrupted => {
                exit_code = 130;
                if !conversation {
                    break;
                }
            },
            Outcome::Done => {},
        }
        if !conversation {
            break;
        }
    }
    Ok(exit_code)
}

enum Outcome {
    Done,
    Interrupted,
}

async fn generate(
    session: &ChatSession,
    messages: Vec<ChatMessage>,
    config: ChatReplyConfig,
    args: &Args,
) -> Result<Outcome> {
    let stream = session.reply_with_stream(messages, config).await;
    let cancel = stream.cancel_token();
    let mut text_printer = DeltaPrinter::new(args.reverse_prompt.clone());
    let mut reasoning_printed = 0usize;
    let mut stdout = io::stdout();
    let use_color = stdout.is_terminal();
    let mut stats: Option<ChatReplyStats> = None;
    let mut finish: Option<ChatReplyFinishReason> = None;
    let mut interrupted = false;
    let mut wrote_reasoning = false;

    loop {
        let chunk = tokio::select! {
            chunk = stream.next() => chunk,
            _ = tokio::signal::ctrl_c(), if !interrupted => {
                interrupted = true;
                cancel.cancel();
                continue;
            }
        };
        let Some(chunk) = chunk else { break };
        match chunk {
            ChatSessionStreamChunk::Replies {
                replies,
            } => {
                let Some(reply) = replies.last() else { continue };
                stats = Some(reply.stats.clone());
                finish = reply.finish_reason.clone();
                let done = reply.finish_reason.is_some();

                if !args.hide_thinking
                    && let Some(reasoning) = reply.message.reasoning()
                {
                    let visible = reasoning.trim_end_matches('\u{fffd}');
                    if visible.len() > reasoning_printed && visible.is_char_boundary(reasoning_printed) {
                        let delta = &visible[reasoning_printed..];
                        if use_color {
                            write!(stdout, "\x1b[2m{delta}\x1b[0m")?;
                        } else {
                            write!(stdout, "{delta}")?;
                        }
                        reasoning_printed = visible.len();
                        wrote_reasoning = true;
                    }
                }
                if let Some(text) = reply.message.text() {
                    let mut delta = text_printer.advance(&text, done);
                    if wrote_reasoning && !delta.is_empty() {
                        delta.insert(0, '\n');
                        wrote_reasoning = false;
                    }
                    write!(stdout, "{delta}")?;
                    if text_printer.stopped() {
                        cancel.cancel();
                    }
                }
                stdout.flush()?;
            },
            ChatSessionStreamChunk::ToolResults {
                ..
            } => {},
            ChatSessionStreamChunk::Error {
                error,
            } => {
                writeln!(stdout)?;
                bail!("{error}");
            },
        }
    }
    writeln!(stdout)?;
    stdout.flush()?;

    if let Some(ChatReplyFinishReason::ContextLimitReached) = finish {
        eprintln!("warning: context is full; raise it with -c <tokens> or -c max");
    }
    if !args.no_perf
        && let Some(stats) = stats
    {
        print_perf(&stats);
    }
    Ok(if interrupted {
        Outcome::Interrupted
    } else {
        Outcome::Done
    })
}

fn print_perf(stats: &ChatReplyStats) {
    let input = stats.tokens_count_input.unwrap_or(0);
    let cached = stats.tokens_count_input_cached.unwrap_or(0);
    let output = stats.tokens_count_output.unwrap_or(0);
    let rate = |value: Option<f64>| value.map_or("n/a".to_string(), |value| format!("{value:.2}"));
    eprintln!(
        "[ prompt: {input} tokens ({cached} cached), {} t/s | generation: {output} tokens, {} t/s | ttft {} s ]",
        rate(stats.prefill_tokens_per_second),
        rate(stats.generate_tokens_per_second),
        rate(stats.time_to_first_token),
    );
}

/// Local paths are made absolute; a path to a weights file is replaced by its folder.
fn model_reference(value: &str) -> String {
    let path = std::path::Path::new(value);
    let Ok(path) = path.canonicalize() else {
        return value.to_string();
    };
    let folder = if path.is_file() { path.parent().map(std::path::Path::to_path_buf).unwrap_or(path) } else { path };
    descend_into_snapshot(folder).to_string_lossy().into_owned()
}

/// Downloaded models live in `<name>/<hash>/`. If the given folder has no `config.json` but has
/// exactly one subfolder that does, use the subfolder.
fn descend_into_snapshot(folder: std::path::PathBuf) -> std::path::PathBuf {
    if folder.join("config.json").exists() {
        return folder;
    }
    let Ok(entries) = std::fs::read_dir(&folder) else {
        return folder;
    };
    let candidates: Vec<_> =
        entries.filter_map(Result::ok).map(|entry| entry.path()).filter(|path| path.join("config.json").exists()).collect();
    match candidates.as_slice() {
        [only] => only.clone(),
        _ => folder,
    }
}

/// Explains the common failure of a model folder outside Mirai's cache that lacks `encoding.json`.
fn explain_load_error(
    error: anyhow::Error,
    reference: &str,
) -> anyhow::Error {
    let folder = std::path::Path::new(reference);
    if error.to_string().contains("encoding config") && folder.is_dir() && !folder.join("encoding.json").exists() {
        return error.context(format!(
            "this folder has no encoding.json, which tells uzu which chat format the model uses. \
             Mirai normally supplies it from its catalog for models inside ~/.cache/mirai. \
             Create it next to config.json, for example for Qwen3.8:\n  echo '{{\"name\":\"qwen3.8\",\"type\":\"hanashi\"}}' > {}/encoding.json",
            folder.display()
        ));
    }
    error
}

fn build_configs(args: &Args) -> Result<(ChatConfig, Option<Grammar>)> {
    let context_length = match args.ctx_size.as_str() {
        "max" | "maximal" => ContextLength::Maximal {},
        other => {
            let length: i64 = other.parse().with_context(|| format!("invalid --ctx-size {other:?}"))?;
            match length {
                0 => ContextLength::Default {},
                n if n > 0 => ContextLength::Custom {
                    length: n,
                },
                _ => bail!("--ctx-size must be >= 0"),
            }
        },
    };
    let mut config = ChatConfig::default().with_context_length(context_length);
    if let Some(seed) = args.seed.filter(|seed| *seed >= 0) {
        config = config.with_sampling_seed(SamplingSeed::Custom {
            seed,
        });
    }

    let schema = read_text_arg(args.json_schema.clone(), args.json_schema_file.as_deref())?;
    let grammar = match (schema, &args.regex, args.json) {
        (Some(_), Some(_), _) | (Some(_), _, true) | (_, Some(_), true) => {
            bail!("use only one of --json-schema, --json, --regex")
        },
        (Some(schema), None, false) => Some(Grammar::JsonSchema {
            schema,
        }),
        (None, Some(pattern), false) => Some(Grammar::Regex {
            pattern: pattern.clone(),
        }),
        (None, None, true) => Some(Grammar::JsonAny {}),
        (None, None, false) => None,
    };
    Ok((config, grammar))
}

fn reasoning_effort(args: &Args) -> Result<Option<ReasoningEffort>> {
    if let Some(effort) = &args.reasoning_effort {
        return effort.parse::<ReasoningEffort>().map(Some).map_err(anyhow::Error::msg);
    }
    Ok(match args.reasoning_budget {
        Some(0) => Some(ReasoningEffort::Disabled),
        _ => None,
    })
}

fn read_text_arg(
    inline: Option<String>,
    file: Option<&str>,
) -> Result<Option<String>> {
    match (inline, file) {
        (Some(text), _) => Ok(Some(text)),
        (None, Some(path)) => {
            Ok(Some(std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?))
        },
        (None, None) => Ok(None),
    }
}

/// Reads one user turn. A trailing backslash continues the message on the next line (llama.cpp convention).
/// Ctrl-C at the prompt ends the chat (Ctrl-D and `/exit` do too).
async fn read_user_input(interactive: bool) -> Result<Option<String>> {
    tokio::select! {
        input = read_line_blocking(interactive) => input,
        _ = tokio::signal::ctrl_c() => {
            eprintln!();
            Ok(None)
        }
    }
}

fn is_exit_command(text: &str) -> bool {
    matches!(text.trim(), "/exit" | "/quit" | "/bye" | "exit" | "quit")
}

async fn read_line_blocking(interactive: bool) -> Result<Option<String>> {
    tokio::task::spawn_blocking(move || {
        let stdin = io::stdin();
        let mut message = String::new();
        loop {
            if interactive {
                eprint!("{}", if message.is_empty() { "\n> " } else { "" });
                io::stderr().flush().ok();
            }
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                return Ok((!message.is_empty()).then_some(message));
            }
            let line = line.trim_end_matches(['\n', '\r']);
            if let Some(stripped) = line.strip_suffix('\\') {
                message.push_str(stripped);
                message.push('\n');
                continue;
            }
            message.push_str(line);
            return Ok(Some(message));
        }
    })
    .await?
}

fn unescape_if(
    enabled: bool,
    text: String,
) -> String {
    if !enabled {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some(other) => {
                out.push('\\');
                out.push(other);
            },
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::unescape_if;

    #[test]
    fn exit_commands() {
        assert!(super::is_exit_command(" /exit\n"));
        assert!(super::is_exit_command("quit"));
        assert!(!super::is_exit_command("exit the building"));
    }

    #[test]
    fn escapes_only_when_enabled() {
        assert_eq!(unescape_if(false, r"a\nb".into()), r"a\nb");
        assert_eq!(unescape_if(true, r"a\nb\t\\".into()), "a\nb\t\\");
        assert_eq!(unescape_if(true, r"\q".into()), r"\q");
    }
}
