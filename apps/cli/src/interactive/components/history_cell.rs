use iocraft::prelude::*;
use shoji::types::session::{
    chat::ChatReplyStats,
    classification::ClassificationOutput,
    decision::{DecisionAnswer, DecisionQuestion, DecisionResult},
};
use unicode_width::UnicodeWidthStr;
use uzu_app_core::{InlineSpan, MarkdownBlock, parse_markdown};

use crate::interactive::{
    components::{ApplicationState, ProgressBar, ReasoningDisplayMode},
    helpers::{SYMBOL_COMMAND, SYMBOL_INPUT, SYMBOL_INPUT_RESULT, SYMBOL_LONG_DASH},
    sessions::decision::question_title,
};

const DECISION_CHOICE_LIMIT: usize = 5;
const DECISION_BAR_WIDTH: u16 = 24;

#[derive(Clone)]
pub enum TranscriptItem {
    Thinking(String),
    ToolCall {
        name: String,
        called: bool,
    },
    Text(String),
}

#[derive(Clone)]
pub enum HistoryCellType {
    Command {
        name: String,
    },
    CommandResult {
        result: String,
    },
    Request {
        text: String,
    },
    ChatTranscript {
        items: Vec<TranscriptItem>,
        stats: Option<ChatReplyStats>,
    },
    ClassificationOutput {
        output: ClassificationOutput,
    },
    DecisionOutput {
        question: DecisionQuestion,
        result: DecisionResult,
    },
}

#[derive(Default, Props)]
pub struct HistoryCellProps {
    pub r#type: Option<HistoryCellType>,
    pub live: Option<bool>,
    pub is_latest_turn: Option<bool>,
    pub code_block_start_index: Option<usize>,
}

#[component]
pub fn HistoryCell(
    props: &HistoryCellProps,
    hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let state = hooks.use_context::<State<ApplicationState>>();
    let theme = state.read().theme().clone();
    let reasoning_mode = state.read().reasoning_display();

    let view: AnyElement<'static> = match props.r#type.clone() {
        Some(HistoryCellType::Command {
            name,
        }) => element! {
            View(flex_direction: FlexDirection::Column) {
                View(height: theme.padding())
                View(flex_direction: FlexDirection::Row, column_gap: theme.padding()) {
                    Text(content: SYMBOL_INPUT, color: theme.accent_color)
                    Text(content: format!("{}{}", SYMBOL_COMMAND, name), weight: Weight::Bold, color: theme.accent_color)
                }
            }
        }
        .into(),
        Some(HistoryCellType::CommandResult {
            result,
        }) => element! {
            View(flex_direction: FlexDirection::Row, column_gap: theme.padding(), padding_left: 2 * theme.padding()) {
                Text(content: SYMBOL_INPUT_RESULT, color: theme.subtitle_color)
                Text(content: result)
            }
        }
        .into(),
        Some(HistoryCellType::Request {
            text,
        }) => element! {
            View(flex_direction: FlexDirection::Column) {
                View(height: theme.padding())
                View(
                    width: 100pct,
                    background_color: Some(theme.overlay_color()),
                    flex_direction: FlexDirection::Row,
                    column_gap: theme.padding(),
                ) {
                    Text(content: SYMBOL_INPUT, weight: Weight::Bold, color: theme.subtitle_color)
                    Text(content: text)
                }
            }
        }
        .into(),
        Some(HistoryCellType::ChatTranscript {
            items,
            stats,
        }) => interactive_chat_transcript_component(
            items,
            stats,
            InteractiveTranscriptStyle {
                accent_color: theme.accent_color,
                subtitle_color: theme.subtitle_color,
                overlay_color: theme.overlay_color(),
                padding: theme.padding(),
                live: props.live.unwrap_or(false),
                reasoning_mode,
                is_latest_turn: props.is_latest_turn.unwrap_or(true),
                initial_code_block_index: props.code_block_start_index.unwrap_or(1),
            },
        ),
        Some(HistoryCellType::ClassificationOutput {
            output,
        }) => classification_output_component(output, theme.subtitle_color, theme.padding()),
        Some(HistoryCellType::DecisionOutput {
            question,
            result,
        }) => decision_output_component(question, result, theme.accent_color, theme.subtitle_color, theme.padding()),
        None => element! { View }.into(),
    };
    view
}

pub struct InteractiveTranscriptStyle {
    pub accent_color: Color,
    pub subtitle_color: Color,
    pub overlay_color: Color,
    pub padding: u16,
    pub live: bool,
    pub reasoning_mode: ReasoningDisplayMode,
    pub is_latest_turn: bool,
    pub initial_code_block_index: usize,
}

pub fn interactive_chat_transcript_component(
    items: Vec<TranscriptItem>,
    stats: Option<ChatReplyStats>,
    style: InteractiveTranscriptStyle,
) -> AnyElement<'static> {
    let blocks = group_transcript_blocks(items);
    let show_expanded_reasoning = match style.reasoning_mode {
        ReasoningDisplayMode::Expanded => true,
        ReasoningDisplayMode::Last => style.is_latest_turn,
        ReasoningDisplayMode::Collapsed | ReasoningDisplayMode::Off => false,
    };
    let show_reasoning = style.reasoning_mode != ReasoningDisplayMode::Off;
    let mut code_block_index = style.initial_code_block_index;

    let rendered: Vec<AnyElement<'static>> = blocks
        .into_iter()
        .filter_map(|block| match block {
            TranscriptBlock::Thinking(content) => {
                if !show_reasoning {
                    return None;
                }
                let char_count = content.chars().count();
                if show_expanded_reasoning {
                    Some(
                        element! {
                            View(
                                width: 100pct,
                                flex_direction: FlexDirection::Column,
                                background_color: Some(style.overlay_color),
                                padding_left: style.padding,
                                padding_right: style.padding,
                            ) {
                                Text(content: format!("▾ Reasoning ({char_count} chars · Tab to collapse)"), color: style.accent_color)
                                Text(content: content, color: style.subtitle_color)
                            }
                        }
                        .into(),
                    )
                } else {
                    Some(
                        element! {
                            ReasoningCollapsedRow(
                                char_count: char_count,
                                live: style.live,
                                color: style.subtitle_color,
                                accent_color: style.accent_color,
                            )
                        }
                        .into(),
                    )
                }
            },
            TranscriptBlock::ToolGroup(calls) => Some(
                element! {
                    View(flex_direction: FlexDirection::Column) {
                        #(calls.into_iter().map(|(name, called)| {
                            tool_call_line(name, called, style.live, style.subtitle_color)
                        }).collect::<Vec<AnyElement<'static>>>())
                    }
                }
                .into(),
            ),
            TranscriptBlock::Text(content) => Some(render_markdown_block_view(
                &content,
                style.accent_color,
                style.subtitle_color,
                style.overlay_color,
                style.padding,
                &mut code_block_index,
            )),
        })
        .collect();

    let stats_line = stats.as_ref().map(compact_stats_summary);

    element! {
        View(
            width: 100pct,
            border_style: BorderStyle::Round,
            border_color: style.subtitle_color,
            flex_direction: FlexDirection::Column,
            row_gap: style.padding,
            padding_left: style.padding,
            padding_right: style.padding,
        ) {
            #(rendered.into_iter())
            #(stats_line.map(|line| element! {
                Text(content: line, color: style.subtitle_color)
            }))
        }
    }
    .into()
}

pub fn chat_transcript_component(
    items: Vec<TranscriptItem>,
    stats: Option<ChatReplyStats>,
    subtitle_color: Color,
    overlay_color: Color,
    padding: u16,
    live: bool,
) -> AnyElement<'static> {
    let blocks = group_transcript_blocks(items);

    element! {
        View(
            width: 100pct,
            border_style: BorderStyle::Single,
            border_color: subtitle_color,
            flex_direction: FlexDirection::Column,
            row_gap: padding,
            padding_left: padding,
            padding_right: padding,
        ) {
            #(blocks.into_iter().map(|block| match block {
                TranscriptBlock::Thinking(content) => element! {
                    View(
                        width: 100pct,
                        background_color: Some(overlay_color),
                    ) {
                        Text(content: content, color: subtitle_color)
                    }
                }
                .into(),
                TranscriptBlock::ToolGroup(calls) => element! {
                    View(flex_direction: FlexDirection::Column) {
                        #(calls.into_iter().map(|(name, called)| {
                            tool_call_line(name, called, live, subtitle_color)
                        }).collect::<Vec<AnyElement<'static>>>())
                    }
                }
                .into(),
                TranscriptBlock::Text(content) => element! {
                    Text(content: content)
                }
                .into(),
            }).collect::<Vec<AnyElement<'static>>>())
            #(stats.as_ref().map(|stats| chat_reply_stats_component(stats, subtitle_color)))
        }
    }
    .into()
}

fn group_transcript_blocks(items: Vec<TranscriptItem>) -> Vec<TranscriptBlock> {
    // consecutive tool calls form one block so there's no padding between them
    let mut blocks: Vec<TranscriptBlock> = Vec::new();
    for item in items {
        match item {
            TranscriptItem::ToolCall {
                name,
                called,
            } => match blocks.last_mut() {
                Some(TranscriptBlock::ToolGroup(calls)) => calls.push((name, called)),
                _ => blocks.push(TranscriptBlock::ToolGroup(vec![(name, called)])),
            },
            TranscriptItem::Thinking(content) => blocks.push(TranscriptBlock::Thinking(content)),
            TranscriptItem::Text(content) => blocks.push(TranscriptBlock::Text(content)),
        }
    }
    blocks
}

fn compact_stats_summary(stats: &ChatReplyStats) -> String {
    let mut parts = Vec::new();
    if let Some(tps) = stats.generate_tokens_per_second {
        parts.push(format!("{tps:.1} t/s"));
    }
    if let Some(prefill) = stats.prefill_tokens_per_second {
        parts.push(format!("prefill {prefill:.1} t/s"));
    }
    if let Some(ttft) = stats.time_to_first_token {
        parts.push(format!("ttft {ttft:.2}s"));
    }
    parts.push(format!("{:.2}s", stats.duration));
    parts.join(" · ")
}

#[derive(Default, Props)]
struct ReasoningCollapsedRowProps {
    char_count: usize,
    live: bool,
    color: Option<Color>,
    accent_color: Option<Color>,
}

#[component]
fn ReasoningCollapsedRow(
    props: &ReasoningCollapsedRowProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let mut frame = hooks.use_state(|| 0usize);
    hooks.use_future({
        let live = props.live;
        async move {
            if !live {
                return;
            }
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                *frame.write() += 1;
            }
        }
    });
    const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let label = if props.live {
        let icon = SPINNER[frame.get() % SPINNER.len()];
        format!("{icon} Thinking · {} chars · Tab to expand", props.char_count)
    } else {
        format!("▸ Thought ({} chars) · Tab to expand", props.char_count)
    };
    element! {
        Text(content: label, color: if props.live { props.accent_color } else { props.color })
    }
}

fn render_markdown_block_view(
    markdown: &str,
    accent_color: Color,
    subtitle_color: Color,
    overlay_color: Color,
    padding: u16,
    code_block_index: &mut usize,
) -> AnyElement<'static> {
    let doc = parse_markdown(markdown);
    if doc.blocks.is_empty() {
        return element! { Text(content: markdown.to_string()) }.into();
    }

    let mut elements: Vec<AnyElement<'static>> = Vec::new();
    for block in doc.blocks {
        match block {
            MarkdownBlock::Heading {
                level,
                spans,
            } => {
                let contents = spans_to_mixed_text(
                    &spans,
                    Some(if level <= 2 {
                        accent_color
                    } else {
                        Color::White
                    }),
                    true,
                );
                elements.push(element! { MixedText(contents: contents) }.into());
            },
            MarkdownBlock::Paragraph {
                spans,
            } => {
                let contents = spans_to_mixed_text(&spans, None, false);
                elements.push(element! { MixedText(contents: contents) }.into());
            },
            MarkdownBlock::CodeBlock {
                language,
                code,
                ..
            } => {
                let index = *code_block_index;
                *code_block_index += 1;
                let lang = language.filter(|l| !l.trim().is_empty()).unwrap_or_else(|| "text".to_string());
                let header = format!("─ {lang} ─── [#{index}] ─");
                elements.push(
                    element! {
                        View(
                            width: 100pct,
                            flex_direction: FlexDirection::Column,
                            border_style: BorderStyle::Round,
                            border_color: subtitle_color,
                            background_color: Some(overlay_color),
                            padding_left: padding,
                            padding_right: padding,
                        ) {
                            Text(content: header, color: accent_color, weight: Weight::Bold)
                            Text(content: code)
                        }
                    }
                    .into(),
                );
            },
            MarkdownBlock::MathBlock {
                expression,
                ..
            } => {
                elements.push(
                    element! {
                        View(
                            width: 100pct,
                            padding_left: padding,
                            background_color: Some(overlay_color),
                        ) {
                            Text(content: expression.readable_text, color: accent_color)
                        }
                    }
                    .into(),
                );
            },
            MarkdownBlock::BlockQuote {
                spans,
            } => {
                let mut contents = vec![MixedTextContent::new("│ ").color(subtitle_color)];
                contents.extend(spans_to_mixed_text(&spans, Some(subtitle_color), false));
                elements.push(element! { MixedText(contents: contents) }.into());
            },
            MarkdownBlock::List {
                items,
                ..
            } => {
                let rows: Vec<AnyElement<'static>> = items
                    .into_iter()
                    .map(|item| {
                        let mut contents = vec![MixedTextContent::new(format!("{} ", item.marker)).color(accent_color)];
                        contents.extend(spans_to_mixed_text(&item.spans, None, false));
                        element! { MixedText(contents: contents) }.into()
                    })
                    .collect();
                elements.push(element! { View(flex_direction: FlexDirection::Column) { #(rows.into_iter()) } }.into());
            },
            MarkdownBlock::Table {
                headers,
                rows,
            } => {
                let header_cells: Vec<String> = headers.iter().map(|cell| inline_spans_plain(cell)).collect();
                let body_rows: Vec<Vec<String>> =
                    rows.iter().map(|row| row.iter().map(|cell| inline_spans_plain(cell)).collect()).collect();
                let mut table_text = vec![header_cells.join(" │ "), "────────────────────".to_string()];
                for row in body_rows {
                    table_text.push(row.join(" │ "));
                }
                elements.push(element! { Text(content: table_text.join("\n")) }.into());
            },
            MarkdownBlock::ThematicBreak => {
                elements
                    .push(element! { Text(content: "────────────────────────────────", color: subtitle_color) }.into());
            },
        }
    }

    element! {
        View(flex_direction: FlexDirection::Column, row_gap: padding) {
            #(elements.into_iter())
        }
    }
    .into()
}

fn spans_to_mixed_text(
    spans: &[InlineSpan],
    default_color: Option<Color>,
    force_bold: bool,
) -> Vec<MixedTextContent> {
    let mut out = Vec::new();
    append_mixed_spans(spans, default_color, force_bold, false, false, &mut out);
    out
}

fn append_mixed_spans(
    spans: &[InlineSpan],
    color: Option<Color>,
    bold: bool,
    italic: bool,
    strikethrough: bool,
    out: &mut Vec<MixedTextContent>,
) {
    for span in spans {
        match span {
            InlineSpan::Text {
                value,
            } => {
                let mut item = MixedTextContent::new(value.clone());
                if let Some(color) = color {
                    item = item.color(color);
                }
                if bold {
                    item = item.weight(Weight::Bold);
                }
                if italic {
                    item = item.italic();
                }
                if strikethrough && color.is_none() {
                    item = item.color(Color::DarkGrey);
                }
                out.push(item);
            },
            InlineSpan::Strong {
                spans,
            } => append_mixed_spans(spans, color, true, italic, strikethrough, out),
            InlineSpan::Emphasis {
                spans,
            } => append_mixed_spans(spans, color, bold, true, strikethrough, out),
            InlineSpan::Strikethrough {
                spans,
            } => append_mixed_spans(spans, color, bold, italic, true, out),
            InlineSpan::Code {
                value,
            } => {
                out.push(MixedTextContent::new(format!("`{value}`")).color(Color::Cyan));
            },
            InlineSpan::Link {
                label,
                url,
            } => {
                let text = if label == url || url.is_empty() {
                    label.clone()
                } else {
                    format!("{label} ({url})")
                };
                out.push(MixedTextContent::new(text).color(Color::Blue).decoration(TextDecoration::Underline));
            },
            InlineSpan::Math {
                expression,
            } => {
                out.push(MixedTextContent::new(expression.readable_text.clone()).color(Color::Yellow));
            },
        }
    }
}

fn inline_spans_plain(spans: &[InlineSpan]) -> String {
    let mut out = String::new();
    for span in spans {
        match span {
            InlineSpan::Text {
                value,
            }
            | InlineSpan::Code {
                value,
            } => out.push_str(value),
            InlineSpan::Strong {
                spans,
            }
            | InlineSpan::Emphasis {
                spans,
            }
            | InlineSpan::Strikethrough {
                spans,
            } => out.push_str(&inline_spans_plain(spans)),
            InlineSpan::Link {
                label,
                ..
            } => out.push_str(label),
            InlineSpan::Math {
                expression,
            } => out.push_str(&expression.readable_text),
        }
    }
    out
}

enum TranscriptBlock {
    Thinking(String),
    ToolGroup(Vec<(String, bool)>),
    Text(String),
}

fn tool_call_line(
    name: String,
    called: bool,
    live: bool,
    color: Color,
) -> AnyElement<'static> {
    if called {
        element! {
            Text(
                content: format!("* called {}", name),
                color: color,
            )
        }
        .into()
    } else if live {
        element! {
            CallingToolLine(name: name, color: color)
        }
        .into()
    } else {
        element! {
            Text(
                content: format!("* calling {}", name),
                color: color,
            )
        }
        .into()
    }
}

#[derive(Default, Props)]
struct CallingToolLineProps {
    name: String,
    color: Option<Color>,
}

#[component]
fn CallingToolLine(
    props: &CallingToolLineProps,
    mut hooks: Hooks,
) -> impl Into<AnyElement<'static>> {
    let mut frame = hooks.use_state(|| 0usize);
    hooks.use_future(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            *frame.write() += 1;
        }
    });
    // starts empty, then cycles one/two/three dots; padded so the line doesn't shift
    let frame = *frame.read();
    let dots = if frame == 0 {
        "   "
    } else {
        [".  ", ".. ", "..."][(frame - 1) % 3]
    };
    element! {
        Text(
            content: format!("* calling {}{}", props.name, dots),
            color: props.color,
        )
    }
}

fn classification_output_component(
    output: ClassificationOutput,
    subtitle_color: Color,
    padding: u16,
) -> AnyElement<'static> {
    let feature_scores: Vec<(String, f64)> = output.probabilities.values.into_iter().collect();
    let duration = format!("{:.2} s", output.stats.total_duration);

    element! {
        View(
            width: 100pct,
            border_style: BorderStyle::Single,
            border_color: subtitle_color,
            flex_direction: FlexDirection::Column,
            row_gap: padding,
            padding_left: padding,
            padding_right: padding,
        ) {
            View(
                width: 100pct,
                flex_direction: FlexDirection::Column,
            ) {
                #(feature_scores.into_iter().map(|(feature, score)| element! {
                    Text(content: format!("{feature}: {score:.4}"))
                }))
            }
            View(
                width: 100pct,
                flex_direction: FlexDirection::Column,
            ) {
                Text(
                    content: format!("duration: {duration}"),
                    color: subtitle_color,
                )
            }
        }
    }
    .into()
}

fn decision_output_component(
    question: DecisionQuestion,
    result: DecisionResult,
    accent_color: Color,
    subtitle_color: Color,
    padding: u16,
) -> AnyElement<'static> {
    let tokens_count = result.stats.tokens_count;
    let duration = result.stats.total_duration;

    element! {
        View(
            width: 100pct,
            border_style: BorderStyle::Single,
            border_color: subtitle_color,
            flex_direction: FlexDirection::Column,
            row_gap: padding,
            padding_left: padding,
            padding_right: padding,
        ) {
            #(decision_answer_component(question, result.answer, accent_color, subtitle_color, padding))
            Text(
                content: format!("{tokens_count} tokens · {duration:.2} s"),
                color: subtitle_color,
            )
        }
    }
    .into()
}

struct DecisionRow {
    label: String,
    probability: f64,
    selected: bool,
}

// Choice options are listed from most to least probable, score levels in scale order and a yes/no answer as its verdict.
fn decision_answer_component(
    question: DecisionQuestion,
    answer: DecisionAnswer,
    accent_color: Color,
    subtitle_color: Color,
    padding: u16,
) -> AnyElement<'static> {
    let title = question_title(&question);
    let (rows, hidden_count, score) = match (question, answer) {
        (
            DecisionQuestion::Choice {
                options,
                ..
            },
            DecisionAnswer::Choice {
                index,
                probabilities,
                ..
            },
        ) => {
            let mut order = (0..options.len().min(probabilities.len())).collect::<Vec<_>>();
            // Stable, so tied options keep their order and the chosen one comes first, as `decide` picks it.
            order.sort_by(|first, second| probabilities[*second].total_cmp(&probabilities[*first]));
            let hidden_count = order.len().saturating_sub(DECISION_CHOICE_LIMIT);
            let rows = order
                .into_iter()
                .take(DECISION_CHOICE_LIMIT)
                .map(|option_index| DecisionRow {
                    label: options[option_index].key.clone(),
                    probability: probabilities[option_index],
                    selected: option_index as i64 == index,
                })
                .collect();
            (rows, hidden_count, None)
        },
        (
            DecisionQuestion::Score {
                levels,
                ..
            },
            DecisionAnswer::Score {
                probabilities,
                score,
            },
        ) => {
            let likeliest = (1..probabilities.len()).fold(0, |best, index| {
                if probabilities[index] > probabilities[best] {
                    index
                } else {
                    best
                }
            });
            let rows = levels
                .into_iter()
                .zip(probabilities)
                .enumerate()
                .map(|(index, (label, probability))| DecisionRow {
                    label,
                    probability,
                    selected: index == likeliest,
                })
                .collect();
            (rows, 0, Some(score))
        },
        (
            DecisionQuestion::YesNo {
                ..
            },
            DecisionAnswer::YesNo {
                yes_probability,
            },
        ) => {
            let (label, probability) = if yes_probability >= 0.5 {
                ("yes", yes_probability)
            } else {
                ("no", 1.0 - yes_probability)
            };
            let row = DecisionRow {
                label: label.to_string(),
                probability,
                selected: true,
            };
            (vec![row], 0, None)
        },
        _ => (Vec::new(), 0, None),
    };

    let label_width = rows.iter().map(|row| UnicodeWidthStr::width(row.label.as_str()) as u16).max().unwrap_or(0);
    let rows: Vec<AnyElement<'static>> = rows
        .into_iter()
        .map(|row| {
            let label_color = row.selected.then_some(accent_color);
            let weight = if row.selected {
                Weight::Bold
            } else {
                Weight::Normal
            };
            element! {
                View(flex_direction: FlexDirection::Row, column_gap: padding) {
                    View(width: label_width) {
                        Text(content: row.label, color: label_color, weight: weight)
                    }
                    View(width: DECISION_BAR_WIDTH) {
                        ProgressBar(progress: row.probability as f32)
                    }
                    Text(content: format!("{:.4}", row.probability), color: label_color, weight: weight)
                }
            }
            .into()
        })
        .collect();

    element! {
        View(width: 100pct, flex_direction: FlexDirection::Column) {
            View(flex_direction: FlexDirection::Row, column_gap: padding) {
                Text(content: title, weight: Weight::Bold)
                #(score.map(|score| element! {
                    Text(content: format!("{score:.2}"), color: accent_color, weight: Weight::Bold)
                }))
            }
            View(flex_direction: FlexDirection::Column, padding_left: padding) {
                #(rows.into_iter())
                #((hidden_count > 0).then(|| element! {
                    Text(content: format!("+{hidden_count} more"), color: subtitle_color)
                }))
            }
        }
    }
    .into()
}

fn chat_reply_stats_component(
    stats: &ChatReplyStats,
    subtitle_color: Color,
) -> AnyElement<'static> {
    let time_to_first_token = stats
        .time_to_first_token
        .map(|duration| format!("{duration:.2} s"))
        .unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let generation_speed = stats
        .generate_tokens_per_second
        .map(|tokens_per_second| format!("{tokens_per_second:.2} t/s"))
        .unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let prefill_speed = stats
        .prefill_tokens_per_second
        .map(|tokens_per_second| format!("{tokens_per_second:.2} t/s"))
        .unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let tokens_per_forward_pass = stats
        .speculator_stats
        .as_ref()
        .map(|speculator_stats| format!("{:.2} t/f", speculator_stats.tokens_per_forward_pass))
        .unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let memory_used = stats.memory_used_bytes.map(format_memory_used).unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let energy =
        stats.total_joules().map(|energy| format!("{energy:.2} J")).unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let input_energy_per_token =
        stats.input_joules_per_token().map(|energy| energy.to_string()).unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let output_energy_per_token = stats
        .output_joules_per_token()
        .map(|energy| energy.to_string())
        .unwrap_or_else(|| SYMBOL_LONG_DASH.to_string());
    let duration = format!("{:.2} s", stats.duration);

    element! {
        View(
            width: 100pct,
            flex_direction: FlexDirection::Column,
        ) {
            Text(
                content: format!("time to first token: {time_to_first_token}"),
                color: subtitle_color,
            )
            Text(
                content: format!("prefill speed: {prefill_speed}"),
                color: subtitle_color,
            )
            Text(
                content: format!("generation speed: {generation_speed}"),
                color: subtitle_color,
            )
            Text(
                content: format!("tokens per forward pass: {tokens_per_forward_pass}"),
                color: subtitle_color,
            )
            Text(
                content: format!("memory used: {memory_used}"),
                color: subtitle_color,
            )
            Text(
                content: format!("total energy: {energy}"),
                color: subtitle_color,
            )
            Text(
                content: format!("input energy per token: {input_energy_per_token}"),
                color: subtitle_color,
            )
            Text(
                content: format!("output energy per token: {output_energy_per_token}"),
                color: subtitle_color,
            )
            Text(
                content: format!("duration: {duration}"),
                color: subtitle_color,
            )
        }
    }
    .into()
}

fn format_memory_used(bytes: i64) -> String {
    let gibibytes = bytes.max(0) as f64 / 1024.0 / 1024.0 / 1024.0;
    format!("{gibibytes:.2} GB")
}
