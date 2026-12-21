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

fn body(frame: &Section) -> Option<Body<'_>> {
    let mut body = Body::default();
    for part in content(frame)? {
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

pub(super) fn equivalent(
    live: &[Section],
    canonical: &[Section],
    reply: &ChatMessage,
    config: &HanashiResolvedConfig,
    reason: Completion,
    sampled: &[Token],
) -> bool {
    let policy = &config.rendering;
    let groups = &config.parsing.reduction.groups;
    let tools = reply.tool_calls();
    let mut call_index = 0;
    let mut thought = false;
    for (index, (a, b)) in live.iter().zip(canonical).enumerate() {
        let last = index + 1 == live.len();
        let missing = last && reason == Completion::Length;
        let (Some((name, open, close)), Some((other, start, end))) = (edges(a), edges(b)) else {
            return false;
        };
        if name != other
            || open != start
            || open.is_none()
            || !same_header(a, b)
            || !complete(b, groups)
            || (!missing && (close != end || !complete(a, groups)))
        {
            return false;
        }
        let (Some(x), Some(y)) = (body(a), body(b)) else {
            return false;
        };
        match (x.reasoning, y.reasoning) {
            (Some(l), Some(r)) => {
                let Section::Group {
                    close: Some(reasoning_end),
                    finished: true,
                    ..
                } = l
                else {
                    return false;
                };
                if edges(l) != edges(r) {
                    return false;
                }
                let left = text(children(l).unwrap());
                let right = text(children(r).unwrap());
                if !same_field(&left, &right, policy.trim_continuation_reasoning) {
                    return false;
                }
                if let Some(stored) = reply.reasoning() {
                    if thought || !same_field(&left, &stored, policy.trim_continuation_reasoning) {
                        return false;
                    }
                    thought = true;
                } else if !left.trim().is_empty()
                    || !right.trim().is_empty()
                    || sampled.iter().any(|t| matches_token(t, reasoning_end))
                {
                    // Only a wrapper already completed in the preamble can
                    // have no corresponding stored reasoning block.
                    return false;
                }
            },
            (None, None) => {},
            _ => return false,
        }
        if x.calls.len() != y.calls.len() {
            return false;
        }
        for (l, r) in x.calls.iter().zip(y.calls) {
            let Some(call) = tools.get(call_index) else {
                return false;
            };
            if edges(l) != edges(r) || !same_call(&text(children(l).unwrap()), &text(children(r).unwrap()), call) {
                return false;
            }
            call_index += 1;
        }
        // Analysis and commentary may occupy entire earlier frames. Require
        // exact bytes there, including significant reasoning whitespace.
        if !last {
            if x.text != y.text {
                return false;
            }
            if reply.reasoning().as_deref() == Some(&x.text) {
                thought = true;
            } else if reply.text().as_deref() != Some(&x.text) && tools.is_empty() {
                return false;
            }
        } else if !tools.is_empty() && x.calls.is_empty() {
            // Formats with the call in the header (e.g. recipient channels)
            // have no nested tool group. Only byte-identical payloads qualify.
            if x.text != y.text {
                return false;
            }
        } else {
            let trim = policy.trim_continuation_text;
            if !same_field(&x.text, &y.text, trim) || !same_field(&x.text, &reply.text().unwrap_or_default(), trim) {
                return false;
            }
        }
    }
    (call_index == tools.len() || call_index == 0) && thought == reply.reasoning().is_some()
}

fn same_call(
    a: &str,
    b: &str,
    call: &ToolCall,
) -> bool {
    if a == b {
        return true;
    }
    if history::arguments_match(a, b) {
        return true;
    }
    // The parameter grammar permits one optional newline just inside either
    // delimiter. Check each original value; whitespace inside strings matters.
    [a, b].iter().all(|body| {
        let Ok(serde_json::Value::Object(mut args)) = serde_json::from_str(&call.arguments.json) else {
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
            if args.remove(key).and_then(|v| v.as_str().map(str::to_owned)).as_deref() != Some(value) {
                return false;
            }
            rest = tail;
        }
        args.is_empty()
    })
}
