use anyhow::{Context, Result};

use crate::{
    sampling::{SamplingFlags, build_policy},
    server::{ServerDefaults, ServerOptions, run_server_with},
    server_args, shared,
};

pub async fn run(raw: Vec<String>) -> Result<()> {
    let args = server_args::parse_from(raw)?;

    let api_key = match (&args.api_key, &args.api_key_file) {
        (Some(key), _) => Some(key.clone()),
        (None, Some(path)) => {
            let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
            Some(text.lines().next().unwrap_or_default().trim().to_string()).filter(|key| !key.is_empty())
        },
        (None, None) => None,
    };

    let schema = shared::read_text_arg(args.json_schema.clone(), args.json_schema_file.as_deref())?;
    let grammar = shared::grammar_from(schema, args.regex.as_ref(), args.json)?;
    let reasoning_effort = shared::effort_from(args.reasoning_effort.as_deref(), args.reasoning_budget)?;
    let context_length = shared::parse_ctx_size(&args.ctx_size)?;
    let n_predict = (args.n_predict >= 0).then(|| u32::try_from(args.n_predict).unwrap_or(u32::MAX));

    let flags = SamplingFlags {
        temp: args.temp,
        top_k: args.top_k,
        top_p: args.top_p,
        min_p: args.min_p,
        repeat_penalty: args.repeat_penalty,
        repeat_last_n: args.repeat_last_n,
        greedy: args.greedy,
    };
    // Validate the flags now so a typo fails before the model loads.
    build_policy(flags, None)?;

    let model = crate::model_reference(&args.model);
    if args.host != "127.0.0.1" && args.host != "localhost" && api_key.is_none() {
        eprintln!(
            "warning: listening on {} without --api-key: anyone who can reach this port can use the model",
            args.host
        );
    }

    let context_tokens = match &context_length {
        shoji::types::basic::ContextLength::Custom { length } => u64::try_from(*length).ok(),
        _ => None,
    };
    crate::report::print(&crate::report::Report {
        model_dir: &model,
        alias: args.alias.as_deref(),
        context: context_tokens,
        kv_bits: 8,
    });

    run_server_with(ServerOptions {
        model,
        host: args.host,
        port: args.port,
        prefix_cache: !args.no_cache_prompt,
        verbose_file_logs: args.verbose,
        seed: args.seed.filter(|seed| *seed >= 0),
        context_length: Some(context_length),
        alias: args.alias,
        api_key,
        defaults: ServerDefaults {
            n_predict,
            grammar,
            reasoning_effort,
            strict: true,
            ..ServerDefaults::default()
        },
        sampling_builder: Some(Box::new(move |model_defaults| build_policy(flags, model_defaults))),
    })
    .await
}
