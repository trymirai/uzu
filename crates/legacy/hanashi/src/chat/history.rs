use std::collections::{HashMap, HashSet};

use shoji::types::session::chat::{ChatContentBlock as Block, ChatMessage, ChatRole};

use super::Completion;

/// Compare the accepted conversation before allowing any template whitespace
/// normalization. Only the session may supply IDs missing from sampled calls.
pub(super) fn compatible(
    old: &[ChatMessage],
    next: &[ChatMessage],
    reason: Completion,
    shared: bool,
) -> bool {
    let Some((reply, history)) = old.split_last() else {
        return false;
    };
    let Some(accepted) = next.get(history.len()) else {
        return false;
    };
    if !matches!(reply.role, ChatRole::Assistant {})
        || !history.iter().zip(next).all(|(a, b)| a == b || (reason == Completion::Stop && only_effort_changed(a, b)))
    {
        return false;
    }
    let added = &next[old.len()..];
    if !reply.content.iter().any(|b| matches!(b, Block::ToolCall { .. })) {
        // The full encoder validates role order. A length cut additionally
        // requires a single user frame immediately after the missing close.
        return reply == accepted
            && added.last().is_some_and(|m| matches!(m.role, ChatRole::User {}))
            && (reason == Completion::Stop || added.len() == 1);
    }
    // Extraction exposes an empty placeholder when sampling stops exactly
    // on a shared result opener. Nagare delivers just the completed calls.
    let blocks = match reply.content.as_slice() {
        [
            calls @ ..,
            Block::ToolCallResult {
                identifier: None,
                name: None,
                value,
            },
        ] if shared && value.json == "\"\"" => calls,
        blocks => blocks,
    };
    if reason != Completion::Stop
        || reply.role != accepted.role
        || reply.metadata != accepted.metadata
        || blocks.len() != accepted.content.len()
        || added.is_empty()
    {
        return false;
    }

    let mut calls = Vec::new();
    let mut positions = HashMap::new();
    for (live, supplied) in blocks.iter().zip(&accepted.content) {
        if let (
            Block::ToolCall {
                value: a,
            },
            Block::ToolCall {
                value: b,
            },
        ) = (live, supplied)
        {
            if a.name != b.name
                || (a.identifier.is_some() && a.identifier != b.identifier)
                || !arguments_match(&a.arguments.json, &b.arguments.json)
            {
                return false;
            }
            if let Some(id) = b.identifier.as_deref()
                && positions.insert(id, calls.len()).is_some()
            {
                return false;
            }
            calls.push(b);
        } else if live != supplied {
            return false;
        }
    }

    // Bind explicit IDs first. An omitted ID uses the next unbound call in
    // order, even when a later result explicitly references an earlier call.
    let mut used = HashSet::new();
    let mut positional = Vec::new();
    for message in added {
        if !matches!(message.role, ChatRole::Tool {}) {
            return false;
        }
        let mut found = false;
        for block in &message.content {
            let Block::ToolCallResult {
                identifier,
                name,
                ..
            } = block
            else {
                continue;
            };
            found = true;
            if let Some(id) = identifier {
                let Some(&index) = positions.get(id.as_str()) else {
                    return false;
                };
                if !used.insert(index) || name.as_ref().is_some_and(|n| n != &calls[index].name) {
                    return false;
                }
            } else {
                positional.push(name.as_deref());
            }
        }
        if !found {
            return false;
        }
    }
    let mut remaining = calls.iter().enumerate().filter(|(index, _)| !used.contains(index));
    positional.into_iter().all(|name| remaining.next().is_some_and(|(_, call)| name.is_none_or(|n| n == call.name)))
}

// A completed turn may change an effort setting used only by the next
// generation prompt. The saved canonical bytes must still match exactly.
fn only_effort_changed(
    a: &ChatMessage,
    b: &ChatMessage,
) -> bool {
    matches!(a.role, ChatRole::System {})
        && a.role == b.role
        && a.metadata == b.metadata
        && a.content
            .iter()
            .filter(|x| !matches!(x, Block::ReasoningEffort { .. }))
            .eq(b.content.iter().filter(|x| !matches!(x, Block::ReasoningEffort { .. })))
}

pub(super) fn arguments_match(
    a: &str,
    b: &str,
) -> bool {
    let (Some(a), Some(b)) = (object(a), object(b)) else {
        return false;
    };
    a == b
}

fn object(raw: &str) -> Option<serde_json::Value> {
    let value = unique_json(raw)?;
    (value.is_object() && value.get("__uzu_unparsed_arguments").is_none()).then_some(value)
}

pub(super) fn unique_json(raw: &str) -> Option<serde_json::Value> {
    let value = serde_json::from_str::<serde_json::Value>(raw).ok()?;
    // JSON parsers generally keep just the last duplicate key. Every colon
    // outside a string must account for a distinct field in the parsed tree.
    let mut in_string = false;
    let mut escaped = false;
    let mut count = 0;
    for byte in raw.bytes() {
        if escaped {
            escaped = false;
            continue;
        }
        match byte {
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b':' if !in_string => count += 1,
            _ => {},
        }
    }
    (count == fields(&value)).then_some(value)
}

fn fields(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Object(obj) => obj.len() + obj.values().map(fields).sum::<usize>(),
        serde_json::Value::Array(items) => items.iter().map(fields).sum(),
        _ => 0,
    }
}
