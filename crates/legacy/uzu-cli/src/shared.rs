//! Option handling shared by the chat and server modes.

use anyhow::{Context, Result, bail};
use shoji::types::basic::{ContextLength, Grammar, ReasoningEffort};

/// `0` = model default, `max` = longest the model supports, otherwise a token count.
pub fn parse_ctx_size(value: &str) -> Result<ContextLength> {
    match value {
        "max" | "maximal" => Ok(ContextLength::Maximal {}),
        other => {
            let length: i64 = other.parse().with_context(|| format!("invalid --ctx-size {other:?}"))?;
            match length {
                0 => Ok(ContextLength::Default {}),
                n if n > 0 => Ok(ContextLength::Custom {
                    length: n,
                }),
                _ => bail!("--ctx-size must be >= 0"),
            }
        },
    }
}

/// `--reasoning-effort` wins; otherwise `--reasoning-budget 0` turns thinking off.
pub fn effort_from(
    effort: Option<&str>,
    budget: Option<i64>,
) -> Result<Option<ReasoningEffort>> {
    if let Some(effort) = effort {
        return effort.parse::<ReasoningEffort>().map(Some).map_err(anyhow::Error::msg);
    }
    Ok(match budget {
        Some(0) => Some(ReasoningEffort::Disabled),
        _ => None,
    })
}

/// At most one of a JSON schema, any-JSON, or a regex.
pub fn grammar_from(
    schema: Option<String>,
    regex: Option<&String>,
    json: bool,
) -> Result<Option<Grammar>> {
    Ok(match (schema, regex, json) {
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
    })
}

pub fn read_text_arg(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_size_values() {
        assert_eq!(parse_ctx_size("0").unwrap(), ContextLength::Default {});
        assert_eq!(parse_ctx_size("max").unwrap(), ContextLength::Maximal {});
        assert_eq!(parse_ctx_size("8192").unwrap(), ContextLength::Custom { length: 8192 });
        assert!(parse_ctx_size("-5").is_err());
        assert!(parse_ctx_size("big").is_err());
    }

    #[test]
    fn effort_values() {
        assert_eq!(effort_from(None, Some(0)).unwrap(), Some(ReasoningEffort::Disabled));
        assert_eq!(effort_from(Some("low"), Some(0)).unwrap(), Some(ReasoningEffort::Low));
        assert_eq!(effort_from(None, None).unwrap(), None);
        assert!(effort_from(Some("bogus"), None).is_err());
    }

    #[test]
    fn grammar_exclusive() {
        assert!(grammar_from(Some("{}".into()), None, true).is_err());
        assert!(grammar_from(None, None, true).unwrap().is_some());
        assert!(grammar_from(None, None, false).unwrap().is_none());
    }
}
