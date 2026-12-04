use serde::{Deserialize, Serialize};

use crate::math::{MathExpression, parse_math};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum InlineSpan {
    Text {
        value: String,
    },
    Strong {
        spans: Vec<InlineSpan>,
    },
    Emphasis {
        spans: Vec<InlineSpan>,
    },
    Strikethrough {
        spans: Vec<InlineSpan>,
    },
    Code {
        value: String,
    },
    Link {
        label: String,
        url: String,
    },
    Math {
        expression: MathExpression,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListItem {
    pub marker: String,
    pub spans: Vec<InlineSpan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum MarkdownBlock {
    Heading {
        level: u8,
        spans: Vec<InlineSpan>,
    },
    Paragraph {
        spans: Vec<InlineSpan>,
    },
    CodeBlock {
        language: Option<String>,
        code: String,
        closed: bool,
    },
    MathBlock {
        expression: MathExpression,
        closed: bool,
    },
    BlockQuote {
        spans: Vec<InlineSpan>,
    },
    List {
        ordered: bool,
        items: Vec<ListItem>,
    },
    Table {
        headers: Vec<Vec<InlineSpan>>,
        rows: Vec<Vec<Vec<InlineSpan>>>,
    },
    ThematicBreak,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarkdownDocument {
    pub blocks: Vec<MarkdownBlock>,
}

/// Streaming-tolerant Markdown + LaTeX parser. Unclosed fences or math blocks during
/// token generation remain valid blocks with `closed: false` rather than losing content.
pub fn parse_markdown(input: &str) -> MarkdownDocument {
    let lines: Vec<&str> = input.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        if let Some(fence) = parse_fence_open(trimmed) {
            i += 1;
            let mut code_lines = Vec::new();
            let mut closed = false;
            while i < lines.len() {
                if is_fence_close(lines[i].trim(), fence.char_kind, fence.len) {
                    closed = true;
                    i += 1;
                    break;
                }
                code_lines.push(lines[i]);
                i += 1;
            }
            blocks.push(MarkdownBlock::CodeBlock {
                language: fence.language,
                code: code_lines.join("\n"),
                closed,
            });
            continue;
        }

        if trimmed.starts_with("$$") {
            let after_open = trimmed.trim_start_matches('$').trim();
            if after_open.ends_with("$$") && after_open.len() >= 2 {
                let inner = after_open[..after_open.len() - 2].trim();
                blocks.push(MarkdownBlock::MathBlock {
                    expression: parse_math(inner, true),
                    closed: true,
                });
                i += 1;
                continue;
            }
            let mut math_lines = Vec::new();
            if !after_open.is_empty() {
                math_lines.push(after_open.to_string());
            }
            i += 1;
            let mut closed = false;
            while i < lines.len() {
                let t = lines[i].trim();
                if let Some(before_close) = t.strip_suffix("$$") {
                    if !before_close.trim().is_empty() {
                        math_lines.push(before_close.trim().to_string());
                    }
                    closed = true;
                    i += 1;
                    break;
                }
                math_lines.push(lines[i].to_string());
                i += 1;
            }
            blocks.push(MarkdownBlock::MathBlock {
                expression: parse_math(&math_lines.join("\n"), true),
                closed,
            });
            continue;
        }

        if is_thematic_break(trimmed) {
            blocks.push(MarkdownBlock::ThematicBreak);
            i += 1;
            continue;
        }

        if let Some((level, content)) = parse_heading(trimmed) {
            blocks.push(MarkdownBlock::Heading {
                level,
                spans: parse_inlines(content),
            });
            i += 1;
            continue;
        }

        if trimmed.starts_with('>') {
            let mut quote_lines = Vec::new();
            while i < lines.len() {
                let t = lines[i].trim();
                if let Some(rest) = t.strip_prefix('>') {
                    quote_lines.push(rest.trim_start());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MarkdownBlock::BlockQuote {
                spans: parse_inlines(&quote_lines.join("\n")),
            });
            continue;
        }

        if trimmed.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1].trim()) {
            let headers = split_table_row(trimmed).into_iter().map(parse_inlines).collect();
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let t = lines[i].trim();
                if t.is_empty() || !t.contains('|') {
                    break;
                }
                rows.push(split_table_row(t).into_iter().map(parse_inlines).collect());
                i += 1;
            }
            blocks.push(MarkdownBlock::Table {
                headers,
                rows,
            });
            continue;
        }

        if let Some((ordered, _, _)) = parse_list_line(line) {
            let mut items = Vec::new();
            while i < lines.len() {
                if let Some((item_ordered, marker, content)) = parse_list_line(lines[i])
                    && item_ordered == ordered
                {
                    items.push(ListItem {
                        marker,
                        spans: parse_inlines(content),
                    });
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MarkdownBlock::List {
                ordered,
                items,
            });
            continue;
        }

        let mut para_lines = Vec::new();
        while i < lines.len() {
            let current = lines[i];
            let t = current.trim();
            if t.is_empty()
                || parse_fence_open(t).is_some()
                || t.starts_with("$$")
                || is_thematic_break(t)
                || parse_heading(t).is_some()
                || t.starts_with('>')
                || parse_list_line(current).is_some()
                || (t.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1].trim()))
            {
                break;
            }
            para_lines.push(current.trim_end());
            i += 1;
        }
        blocks.push(MarkdownBlock::Paragraph {
            spans: parse_inlines(&para_lines.join(" ")),
        });
    }

    MarkdownDocument {
        blocks,
    }
}

struct FenceOpen {
    char_kind: char,
    len: usize,
    language: Option<String>,
}

fn parse_fence_open(trimmed: &str) -> Option<FenceOpen> {
    let ch = trimmed.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    if count < 3 {
        return None;
    }
    let rest = trimmed[count * ch.len_utf8()..].trim();
    if ch == '`' && rest.contains('`') {
        return None;
    }
    let language = (!rest.is_empty()).then(|| rest.split_whitespace().next().unwrap_or(rest).to_string());
    Some(FenceOpen {
        char_kind: ch,
        len: count,
        language,
    })
}

fn is_fence_close(
    trimmed: &str,
    ch: char,
    min_len: usize,
) -> bool {
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    count >= min_len && trimmed[count * ch.len_utf8()..].trim().is_empty()
}

fn is_thematic_break(trimmed: &str) -> bool {
    let no_space: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if no_space.len() < 3 {
        return false;
    }
    let first = no_space.chars().next().unwrap_or(' ');
    matches!(first, '-' | '*' | '_') && no_space.chars().all(|c| c == first)
}

fn parse_heading(trimmed: &str) -> Option<(u8, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    Some((hashes as u8, rest.trim()))
}

fn parse_list_line(line: &str) -> Option<(bool, String, &str)> {
    let trimmed = line.trim_start();
    for bullet in ["- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(bullet) {
            return Some((false, "•".to_string(), rest));
        }
    }
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len > 0 {
        let after_digits = &trimmed[digits_len..];
        if let Some(rest) = after_digits.strip_prefix(". ").or_else(|| after_digits.strip_prefix(") ")) {
            let marker = format!("{}.", &trimmed[..digits_len]);
            return Some((true, marker, rest));
        }
    }
    None
}

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('|') {
        return false;
    }
    let cells = split_table_row(trimmed);
    !cells.is_empty()
        && cells.iter().all(|cell| {
            let t = cell.trim();
            !t.is_empty() && t.chars().all(|c| c == '-' || c == ':') && t.contains('-')
        })
}

fn split_table_row(trimmed: &str) -> Vec<&str> {
    let inner = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    inner.split('|').map(str::trim).collect()
}

pub fn parse_inlines(input: &str) -> Vec<InlineSpan> {
    let mut spans = Vec::new();
    let mut pos = 0usize;
    let mut plain_start = 0usize;

    while pos < input.len() {
        let rest = &input[pos..];
        if let Some(after_tick) = rest.strip_prefix('`') {
            if let Some(close) = after_tick.find('`') {
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Code {
                    value: after_tick[..close].to_string(),
                });
                pos += close + 2;
                plain_start = pos;
                continue;
            }
        } else if let Some(after_dollar) = rest.strip_prefix('$')
            && !rest.starts_with("$$")
        {
            if let Some(close) = find_inline_math_close(after_dollar) {
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Math {
                    expression: parse_math(&after_dollar[..close], false),
                });
                pos += close + 2;
                plain_start = pos;
                continue;
            }
        } else if rest.starts_with("**") || rest.starts_with("__") {
            let marker = &rest[..2];
            if let Some(close) = rest[2..].find(marker) {
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Strong {
                    spans: parse_inlines(&rest[2..2 + close]),
                });
                pos += close + 4;
                plain_start = pos;
                continue;
            }
        } else if let Some(after_strike) = rest.strip_prefix("~~") {
            if let Some(close) = after_strike.find("~~") {
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Strikethrough {
                    spans: parse_inlines(&after_strike[..close]),
                });
                pos += close + 4;
                plain_start = pos;
                continue;
            }
        } else if (rest.starts_with('*') || rest.starts_with('_')) && !rest[1..].starts_with(char::is_whitespace) {
            let marker = &rest[..1];
            if let Some(close) = rest[1..].find(marker)
                && close > 0
            {
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Emphasis {
                    spans: parse_inlines(&rest[1..1 + close]),
                });
                pos += close + 2;
                plain_start = pos;
                continue;
            }
        } else if let Some(after_open) = rest.strip_prefix('[')
            && let Some(close_bracket) = after_open.find(']')
        {
            let after_bracket = &after_open[close_bracket + 1..];
            if let Some(after_paren) = after_bracket.strip_prefix('(')
                && let Some(close_paren) = after_paren.find(')')
            {
                let label = &after_open[..close_bracket];
                let url = &after_paren[..close_paren];
                flush_plain(input, plain_start, pos, &mut spans);
                spans.push(InlineSpan::Link {
                    label: label.to_string(),
                    url: url.to_string(),
                });
                pos += 1 + close_bracket + 1 + 1 + close_paren + 1;
                plain_start = pos;
                continue;
            }
        }

        let step = rest.chars().next().map(char::len_utf8).unwrap_or(1);
        pos += step;
    }

    flush_plain(input, plain_start, input.len(), &mut spans);
    spans
}

fn find_inline_math_close(input: &str) -> Option<usize> {
    let mut offset = 0usize;
    for ch in input.chars() {
        if ch == '$' && offset > 0 {
            return Some(offset);
        }
        if ch == '\n' {
            return None;
        }
        offset += ch.len_utf8();
    }
    None
}

fn flush_plain(
    input: &str,
    start: usize,
    end: usize,
    spans: &mut Vec<InlineSpan>,
) {
    if end <= start {
        return;
    }
    let slice = &input[start..end];
    if let Some(InlineSpan::Text {
        value,
    }) = spans.last_mut()
    {
        value.push_str(slice);
    } else {
        spans.push(InlineSpan::Text {
            value: slice.to_string(),
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::markdown::{MarkdownBlock, parse_markdown};

    #[test]
    fn parses_streaming_unclosed_code_and_math_blocks() {
        let doc = parse_markdown("# Title\n\nSee $E=mc^2$ and [site](https://trymirai.com).\n\n```rust\nlet x = 1;");
        assert_eq!(doc.blocks.len(), 3);
        assert!(matches!(
            doc.blocks[0],
            MarkdownBlock::Heading {
                level: 1,
                ..
            }
        ));
        assert!(matches!(
            doc.blocks[2],
            MarkdownBlock::CodeBlock {
                closed: false,
                ..
            }
        ));
    }

    #[test]
    fn parses_tables_and_lists() {
        let doc = parse_markdown("| A | B |\n| --- | --- |\n| 1 | 2 |\n\n- first\n- second");
        assert_eq!(doc.blocks.len(), 2);
        assert!(matches!(doc.blocks[0], MarkdownBlock::Table { .. }));
        assert!(matches!(
            doc.blocks[1],
            MarkdownBlock::List {
                ordered: false,
                ..
            }
        ));
    }
}
