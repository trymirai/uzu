use shoji::types::{
    basic::{Token, ToolCall},
    session::chat::ChatMessage,
};
use token_stream_parser::{
    ParserState as _,
    framing::FramingParserSection as Frame,
    reduction::{ReductionParserGroup as Group, ReductionParserSection as Section},
    types::Token as Marker,
};

use super::{Completion, history, matches_token};
use crate::chat::hanashi::config::HanashiResolvedConfig;

pub(super) fn closed_by(
    section: &Section,
    token: &Token,
) -> bool {
    matches!(section, Section::Group { close: Some(close), finished:true, .. }
        if token.is_special && matches_token(token, close))
}

// The reduction stack may finish a bounded group implicitly when an ancestor
// closes. Such a group cannot prove a continuation boundary.
pub(super) fn complete(
    section: &Section,
    groups: &[Group],
) -> bool {
    let Section::Group {
        name,
        open,
        close,
        finished,
        sections,
    } = section
    else {
        return matches!(section, Section::Frame(Frame::Text(tokens)) if tokens.iter().all(|t| !t.is_special));
    };
    let Some(group) = groups.iter().find(|g| g.name() == name) else {
        return false;
    };
    if let Group::Bounded {
        open_token,
        close_tokens,
        ..
    } = group
        && (!finished
            || !open.as_ref().is_some_and(|t| t.value == *open_token)
            || !close.as_ref().is_some_and(|t| close_tokens.contains(&t.value)))
    {
        return false;
    }
    sections.iter().all(|s| complete(s, group.groups()))
}

fn children(section: &Section) -> Option<&[Section]> {
    match section {
        Section::Group {
            sections,
            ..
        } => Some(sections),
        _ => None,
    }
}

fn named(
    section: &Section,
    key: &str,
) -> bool {
    matches!(section, Section::Group {name,..} if name == key)
}

fn content(section: &Section) -> Option<&[Section]> {
    let group = children(section)?.last()?;
    named(group, "content").then(|| children(group)).flatten()
}

pub(super) fn shared_call(
    frame: &Section,
    last: &Token,
    groups: &[Group],
) -> bool {
    if !matches!(
        frame,
        Section::Group {
            finished: false,
            close: None,
            ..
        }
    ) || !last.is_special
    {
        return false;
    }
    let Some(parts) = content(frame) else {
        return false;
    };
    let Some(config) =
        groups.iter().find(|g| named(frame, g.name())).and_then(|g| g.groups().iter().find(|g| g.name() == "content"))
    else {
        return false;
    };
    let (call, end) = match parts {
        [
            ..,
            call,
            Section::Group {
                name,
                open: Some(open),
                finished: false,
                close: None,
                sections,
            },
        ] if name == "tool_call_result" && sections.is_empty() => (call, open),
        [
            ..,
            call @ Section::Group {
                close: Some(close),
                ..
            },
        ] => (call, close),
        _ => return false,
    };
    let count = parts.len() - usize::from(parts.last().is_some_and(|s| named(s, "tool_call_result")));
    named(call, "tool_call")
        && matches!(
            call,
            Section::Group {
                finished: true,
                close: Some(_),
                ..
            }
        )
        && matches_token(last, end)
        && parts[..count].iter().all(|part| complete(part, config.groups()))
}

pub(super) fn shared_result_matches(
    live: &Section,
    full: &Section,
    last: &Token,
) -> bool {
    let (Some(a), Some(b)) = (content(live), content(full)) else {
        return false;
    };
    let count = a.len() - usize::from(a.last().is_some_and(|s| named(s, "tool_call_result")));
    if !b.starts_with(&a[..count]) {
        return false;
    }
    matches!(b.get(count), Some(Section::Group { name, open:Some(open), close:Some(_), finished:true, .. })
        if name == "tool_call_result" && open.is_special && (count == a.len() || matches_token(last,open)))
}

fn text(sections: &[Section]) -> String {
    sections.iter().flat_map(|s| s.tokens()).map(|t| t.value.as_str()).collect()
}

pub(super) fn role(frame: &Section) -> Option<String> {
    let role = children(frame)?.iter().find(|s| named(s, "role"))?;
    Some(text(children(role)?).trim().to_owned())
}

fn same_field(
    a: &str,
    b: &str,
    trim: bool,
) -> bool {
    if trim {
        a.trim() == b.trim()
    } else {
        a == b
    }
}

/// Separate the header (which can be partly sampled), nested reasoning and
/// calls from plain content. Structural delimiters are never whitespace-folded.
#[derive(Default)]
struct Body<'a> {
    text: String,
    reasoning: Option<&'a Section>,
    calls: Vec<&'a Section>,
}

fn body(parts: &[Section]) -> Option<Body<'_>> {
    let mut body = Body::default();
    for part in parts {
        match part {
            Section::Frame(Frame::Text(tokens)) if tokens.iter().all(|t| !t.is_special) => {
                let value = tokens.iter().map(|t| t.value.as_str()).collect::<String>();
                if !body.calls.is_empty() && !value.trim().is_empty() {
                    return None;
                }
                body.text.push_str(&value);
            },
            _ if named(part, "reasoning")
                && body.reasoning.is_none()
                && body.text.trim().is_empty()
                && body.calls.is_empty() =>
            {
                body.reasoning = Some(part)
            },
            _ if named(part, "tool_call") => body.calls.push(part),
            _ => return None,
        }
    }
    Some(body)
}

fn edges(s: &Section) -> Option<(&str, Option<&Marker>, Option<&Marker>)> {
    match s {
        Section::Group {
            name,
            open,
            close,
            ..
        } => Some((name, open.as_ref(), close.as_ref())),
        _ => None,
    }
}

fn same_header(
    a: &Section,
    b: &Section,
) -> bool {
    let (Some(left), Some(right)) = (children(a), children(b)) else {
        return false;
    };
    !left.is_empty()
        && left.len() == right.len()
        && left.iter().zip(right).enumerate().all(|(i, (x, y))| {
            edges(x) == edges(y)
                && if i + 1 == left.len() {
                    named(x, "content")
                } else {
                    named(x, "role") || named(x, "channel") || named(x, "content_type")
                }
        })
        && text(&left[..left.len() - 1]) == text(&right[..right.len() - 1])
}

// FunctionGemma resumes the same model frame after a result. The prefix
// through that result must be identical and wholly prefilled. Only the
// remaining content belongs to the reply being compared.
fn reply_parts<'a>(
    live: &'a Section,
    canonical: &'a Section,
    sampled: Option<&[Token]>,
) -> Option<(&'a [Section], &'a [Section])> {
    let (a, b) = (content(live)?, content(canonical)?);
    let Some(last) = a.iter().rposition(|s| named(s, "tool_call_result")) else {
        return Some((a, b));
    };
    let (prefix, rest) = a.split_at(last + 1);
    let close = edges(live)?.2;
    let tail = rest.iter().flat_map(|part| part.tokens()).chain(close);
    if !b.starts_with(prefix)
        || !prefix.iter().any(|s| named(s, "tool_call"))
        || !tail.flat_map(|t| t.value.bytes()).eq(sampled?.iter().flat_map(|t| t.value.bytes()))
    {
        return None;
    }
    Some((rest, &b[prefix.len()..]))
}

fn same_frame(
    live: &Section,
    canonical: &Section,
    groups: &[Group],
    missing_close: bool,
) -> bool {
    let (Some((name, Some(open), close)), Some((other, Some(start), end))) = (edges(live), edges(canonical)) else {
        return false;
    };
    name == other
        && open == start
        && same_header(live, canonical)
        && complete(canonical, groups)
        && (missing_close || (close == end && complete(live, groups)))
}

fn same_reasoning(
    live: Option<&Section>,
    canonical: Option<&Section>,
    stored: Option<&str>,
    trim: bool,
    sampled: &[Token],
) -> bool {
    let (Some(left), Some(right)) = (live, canonical) else {
        return live.is_none() && canonical.is_none();
    };
    let Section::Group {
        close: Some(end),
        finished: true,
        sections,
        ..
    } = left
    else {
        return false;
    };
    if edges(left) != edges(right) {
        return false;
    }
    let value = text(sections);
    let rendered = text(children(right).unwrap());
    if !same_field(&value, &rendered, trim) {
        return false;
    }
    match stored {
        Some(stored) => same_field(&value, stored, trim),
        // An empty wrapper may have been completed in the preamble.
        None => value.trim().is_empty() && rendered.trim().is_empty() && !sampled.iter().any(|t| matches_token(t, end)),
    }
}

fn same_calls(
    live: &[&Section],
    canonical: &[&Section],
    tools: &[ToolCall],
) -> bool {
    live.len() == canonical.len()
        && live.len() == tools.len()
        && live.iter().zip(canonical).zip(tools).all(|((a, b), call)| {
            edges(a) == edges(b) && same_call(&text(children(a).unwrap()), &text(children(b).unwrap()), call)
        })
}

pub(super) fn equivalent(
    live: &[Section],
    canonical: &[Section],
    reply: &ChatMessage,
    config: &HanashiResolvedConfig,
    reason: Completion,
    sampled: &[Token],
) -> bool {
    let policy = &config.rendering;
    let tools = reply.tool_calls();
    let reasoning = reply.reasoning();
    let visible = reply.text();
    let mut thought = false;
    for (index, (a, b)) in live.iter().zip(canonical).enumerate() {
        let last = index + 1 == live.len();
        if !same_frame(a, b, &config.parsing.reduction.groups, last && reason == Completion::Length) {
            return false;
        }
        let Some((left, right)) = reply_parts(a, b, (live.len() == 1).then_some(sampled)) else {
            return false;
        };
        let (Some(x), Some(y)) = (body(left), body(right)) else {
            return false;
        };
        if !same_reasoning(x.reasoning, y.reasoning, reasoning.as_deref(), policy.trim_continuation_reasoning, sampled)
        {
            return false;
        }
        if x.reasoning.is_some() && reasoning.is_some() {
            if thought {
                return false;
            }
            thought = true;
        }
        if !last {
            // Analysis and commentary may occupy entire preceding frames.
            if x.text != y.text || !x.calls.is_empty() || !y.calls.is_empty() {
                return false;
            }
            if reasoning.as_deref() == Some(&x.text) {
                if thought {
                    return false;
                }
                thought = true;
            } else if visible.as_deref() != Some(&x.text) && tools.is_empty() {
                return false;
            }
        } else if !tools.is_empty() && x.calls.is_empty() && y.calls.is_empty() {
            // Recipient channels put the call in the header; require literal payloads.
            if x.text != y.text {
                return false;
            }
        } else if !same_calls(&x.calls, &y.calls, &tools)
            || !same_field(&x.text, &y.text, policy.trim_continuation_text)
            || !same_field(&x.text, visible.as_deref().unwrap_or_default(), policy.trim_continuation_text)
        {
            return false;
        }
    }
    thought == reasoning.is_some()
}

pub(super) fn same_call(
    a: &str,
    b: &str,
    call: &ToolCall,
) -> bool {
    if !a.trim_start().starts_with("<function=") {
        return a == b || history::arguments_match(a, b);
    }
    // The parameter grammar permits one optional newline just inside either
    // delimiter. Check each original value; whitespace inside strings matters.
    [a, b].iter().all(|body| {
        let Some(serde_json::Value::Object(mut args)) = history::unique_json(&call.arguments.json) else {
            return false;
        };
        let Some(mut rest) =
            body.trim().strip_prefix(&format!("<function={}>", call.name)).and_then(|s| s.strip_suffix("</function>"))
        else {
            return false;
        };
        while !rest.trim().is_empty() {
            let Some((key, tail)) = rest.trim_start().strip_prefix("<parameter=").and_then(|s| s.split_once('>'))
            else {
                return false;
            };
            let Some((value, tail)) = tail.split_once("</parameter>") else {
                return false;
            };
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let Some(expected) = args.remove(key) else {
                return false;
            };
            // JSON-looking strings stay strings, even when the grammar
            // decodes arrays and objects in other parameters.
            match expected {
                serde_json::Value::String(s) if s == value => {},
                serde_json::Value::String(_) => return false,
                typed if history::unique_json(value).as_ref() == Some(&typed) => {},
                _ => return false,
            }
            rest = tail;
        }
        args.is_empty()
    })
}
