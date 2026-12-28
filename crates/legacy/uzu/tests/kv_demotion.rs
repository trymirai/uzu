#![cfg(not(target_family = "wasm"))]

//! Tasks that need old tool results, reasoning and answers. Run them with `UZU_KV_DEMOTION=1:0:256`, which keeps
//! everything that may be demoted as INT4, and with `UZU_KV_DEMOTION=1000000`, which demotes nothing, and compare the
//! two. `scripts/bench-kv-demotion.py` does that.
//!
//! `TEST_MODEL` is a repository id or a model directory; a directory also needs `TEST_ENCODING`, like `qwen3.5`.
//! `TEST_FIRST` and `TEST_COUNT` choose the tasks. `RUST_LOG=uzu=debug` shows what was demoted.

use std::collections::BTreeMap;

use serde_json::json;
use uzu::{
    engine::{Engine, EngineConfig},
    session::chat::ChatSession,
    types::{
        basic::{SamplingMethod, SamplingPolicy, ToolCall, ToolDescription, ToolFunction, ToolNamespace, Value},
        session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReply, ChatReplyConfig},
    },
};

const ITEMS: usize = 150;
const TOKEN_LIMIT: u32 = 3072;

/// A small LCG, so that every run and arm gets the same dialogues.
struct Random(u64);

impl Random {
    fn below(
        &mut self,
        limit: u64,
    ) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % limit
    }
}

struct Report {
    text: String,
    units: Vec<(String, i64)>,
}

fn report(
    random: &mut Random,
    skus: &[String],
) -> Report {
    let units: Vec<_> = skus.iter().map(|sku| (sku.clone(), 100 + random.below(900) as i64)).collect();
    let text = units
        .iter()
        .map(|(sku, units)| {
            format!("{sku} | aisle {} | shelf {} | units {units}", random.below(40) + 1, random.below(9) + 1)
        })
        .collect::<Vec<_>>()
        .join("\n");
    Report {
        text,
        units,
    }
}

fn load_report(
    warehouse: &str,
    call: usize,
    report: &Report,
) -> [ChatMessage; 2] {
    let identifier = Some(format!("call-{call}"));
    [
        ChatMessage::assistant().with_block(ChatContentBlock::ToolCall {
            value: ToolCall {
                identifier: identifier.clone(),
                name: "load_report".to_string(),
                arguments: Value {
                    json: format!("{{\"warehouse\":\"{warehouse}\"}}"),
                },
            },
        }),
        ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
            identifier,
            name: Some("load_report".to_string()),
            value: Value {
                json: serde_json::to_string(&report.text).unwrap(),
            },
        }),
    ]
}

fn system() -> [ChatMessage; 2] {
    let text = "You analyse warehouse stock reports. The reports are already loaded and stay the same: read them in the \
                conversation and never call a tool again. Be careful with numbers and keep your reasoning short. End \
                every answer with a line of the form `ANSWER: <integer>`.";
    let tool = ToolDescription::Function {
        tool_function: ToolFunction {
            name: "load_report".to_string(),
            description: "Loads the stock report of a warehouse.".to_string(),
            parameters: Some(Value {
                json: r#"{"type":"object","properties":{"warehouse":{"type":"string"}},"required":["warehouse"]}"#
                    .to_string(),
            }),
            return_definition: None,
        },
    };
    [
        ChatMessage::system().with_text(text.to_string()),
        ChatMessage::developer().with_block(ChatContentBlock::Tools {
            namespaces: vec![ToolNamespace {
                name: "functions".to_string(),
                description: None,
                tools: vec![tool],
            }],
        }),
    ]
}

fn answer(text: &str) -> Option<i64> {
    let tail = text.rsplit("ANSWER:").next().filter(|_| text.contains("ANSWER:"))?;
    let number: String =
        tail.chars().filter(|char| !matches!(char, ',' | '*' | ' ' | '`')).take_while(|char| *char != '\n').collect();
    number.parse().ok()
}

fn variable(
    name: &str,
    default: u64,
) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// Indices of the tasks to run.
fn tasks() -> std::ops::Range<u64> {
    let first = variable("TEST_FIRST", 0);
    first..first + variable("TEST_COUNT", 4)
}

async fn open_session() -> ChatSession {
    let _ = tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).try_init();
    let reference = std::env::var("TEST_MODEL").expect("TEST_MODEL is a repository id or a model directory");
    let engine = Engine::new(EngineConfig::default()).await.unwrap();
    let mut model = engine.resolve_model(reference).await.unwrap().expect("TEST_MODEL is not found");
    if model.is_downloadable() {
        engine.downloader(&model).unwrap().download().await.unwrap();
    }
    if let Ok(encoding) = std::env::var("TEST_ENCODING") {
        model.encoding = Some(Value {
            json: json!({"type": "hanashi", "name": encoding}).to_string(),
        });
    }
    engine.chat(model, ChatConfig::default()).await.unwrap()
}

fn config() -> ChatReplyConfig {
    ChatReplyConfig {
        token_limit: Some(TOKEN_LIMIT),
        tool_turn_limit: Some(0),
        sampling_policy: SamplingPolicy::Custom {
            method: SamplingMethod::Greedy {},
        },
        ..ChatReplyConfig::default()
    }
}

/// What a stream cost, for the results.
fn costs(reply: &ChatReply) -> serde_json::Value {
    let stats = &reply.stats;
    let passes = stats.speculator_stats.as_ref().map(|stats| stats.num_decode_forward_passes);
    json!({
        "input": stats.tokens_count_input,
        "cached": stats.tokens_count_input_cached,
        "output": stats.tokens_count_output,
        "ttft": stats.time_to_first_token,
        "tps": stats.generate_tokens_per_second,
        "passes": passes,
        "accepted": stats.speculator_stats.as_ref().map(|stats| stats.tokens_per_forward_pass),
        "seconds": stats.duration,
        "finish": reply.finish_reason.as_ref().map(|reason| format!("{reason:?}")),
    })
}

#[ignore]
#[tokio::test(flavor = "multi_thread")]
async fn dependent_dialogues() {
    let session = open_session().await;
    let config = config();

    let mut correct_answers = 0;
    let mut questions = 0;
    for dialogue in tasks() {
        session.reset().await.unwrap();
        let random = &mut Random(dialogue + 1);
        let mut skus = BTreeMap::new();
        while skus.len() < ITEMS {
            skus.insert(random.below(1 << 20), format!("SKU-{}", 1000 + random.below(9000)));
        }
        let mut skus: Vec<_> = skus.into_values().collect();
        skus.sort();
        skus.dedup();
        let (north, south) = (report(random, &skus), report(random, &skus));
        let mut pick = || random.below(skus.len() as u64) as usize;
        let (a, b, c, d) = (pick(), pick(), pick(), pick());
        let units = |report: &Report, index: usize| report.units[index].1;
        let expected = [
            units(&north, a) + units(&north, b),
            units(&north, a) + units(&north, b) - units(&north, c),
            units(&south, d) - units(&north, d),
            2 * (units(&north, a) + units(&north, b)) - units(&north, c) + units(&south, d) - units(&north, d),
        ];
        let user = |text: String| ChatMessage::user().with_text(text);
        let mut first = system().to_vec();
        first.push(user(format!(
            "Load the report of warehouse north. How many units of {} and {} are there together?",
            skus[a], skus[b]
        )));
        first.extend(load_report("north", 1, &north));
        let mut third = vec![user(format!(
            "Load the report of warehouse south. How many units of {0} does south have minus the units of {0} in \
             north? The answer can be negative.",
            skus[d]
        ))];
        third.extend(load_report("south", 2, &south));
        let turns = [
            first,
            vec![user(format!("Subtract the units of {} in north from your last answer.", skus[c]))],
            third,
            vec![user("Add up your three answers so far.".to_string())],
        ];
        for (turn, (messages, expected)) in turns.into_iter().zip(expected).enumerate() {
            let replies = session.reply(messages, config.clone()).await.unwrap();
            let reply = replies.last().unwrap();
            let text = reply.message.text().unwrap_or_default();
            let answer = answer(&text);
            let result = json!({
                "kind": "dialogue", "task": dialogue, "turn": turn, "ok": answer == Some(expected), "answer": answer,
                "expected": expected, "costs": costs(reply),
            });
            println!("RESULT {result}");
            questions += 1;
            correct_answers += u32::from(answer == Some(expected));
        }
    }
    println!("correct {correct_answers} of {questions}");
}

/// Units of every SKU on a page.
type Page = BTreeMap<String, i64>;

/// Delivery notes that name each other in a chain, so that only one tool call at a time makes sense.
struct Chain {
    names: Vec<String>,
    pages: Vec<Page>,
    /// The SKU to add up over all notes.
    counted: String,
    /// Notes and SKUs that the closing question asks for. Both notes are among the oldest.
    asked: [(usize, String); 2],
}

impl Chain {
    const ROWS: usize = 24;

    fn new(
        random: &mut Random,
        length: usize,
    ) -> Self {
        let mut unique = |prefix: &str, count: usize| {
            let mut names = Vec::new();
            while names.len() < count {
                let name = format!("{prefix}-{}", 1000 + random.below(9000));
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            names
        };
        let names = unique("D", length);
        let skus = unique("SKU", 120);
        let (counted, others) = skus.split_first().unwrap();
        let pages: Vec<Page> = (0..length)
            .map(|_| {
                let mut page = Page::new();
                if random.below(2) == 0 {
                    page.insert(counted.clone(), 10 + random.below(90) as i64);
                }
                while page.len() < Self::ROWS {
                    page.insert(
                        others[random.below(others.len() as u64) as usize].clone(),
                        10 + random.below(90) as i64,
                    );
                }
                page
            })
            .collect();
        let mut ask = |note: usize| {
            let skus: Vec<_> = pages[note].keys().filter(|sku| *sku != counted).collect();
            (note, skus[random.below(skus.len() as u64) as usize].clone())
        };
        Self {
            asked: [ask(1), ask(length / 4)],
            counted: counted.clone(),
            names,
            pages,
        }
    }

    fn expected(&self) -> [i64; 3] {
        let asked = |index: usize| self.pages[self.asked[index].0][&self.asked[index].1];
        [self.pages.iter().filter_map(|page| page.get(&self.counted)).sum(), asked(0), asked(1)]
    }

    fn task(&self) -> String {
        format!(
            "Follow a chain of delivery notes. Load {} with load_note, then the note it names as the next one, and so \
             on until a note says that it is the last one. Load every note once, one at a time. Keep a running total \
             of the units of {} over all notes; many notes don't list it. After the last note call load_question and \
             answer the question it returns from the notes you have read, without loading any again. Finish with one \
             line of the form `ANSWER: <total>, <first>, <second>`: the total and the two numbers the question asks \
             for.",
            self.names[0], self.counted
        )
    }

    fn note(
        &self,
        index: usize,
    ) -> String {
        let rows: Vec<_> = self.pages[index].iter().map(|(sku, units)| format!("{sku} | {units} units")).collect();
        let next = match self.names.get(index + 1) {
            Some(name) => format!("Next note: {name}"),
            None => "This is the last note.".to_string(),
        };
        format!("Delivery note {}\n{}\n{next}", self.names[index], rows.join("\n"))
    }

    fn question(&self) -> String {
        let [first, second] =
            self.asked.each_ref().map(|(note, sku)| format!("units of {sku} in note {}", self.names[*note]));
        format!("First: {first}. Second: {second}.")
    }
}

fn loop_tools() -> ChatMessage {
    let tool = |name: &str, description: &str, parameters: serde_json::Value| ToolDescription::Function {
        tool_function: ToolFunction {
            name: name.to_string(),
            description: description.to_string(),
            parameters: Some(Value {
                json: parameters.to_string(),
            }),
            return_definition: None,
        },
    };
    let note = json!({"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]});
    ChatMessage::developer().with_block(ChatContentBlock::Tools {
        namespaces: vec![ToolNamespace {
            name: "functions".to_string(),
            description: None,
            tools: vec![
                tool("load_note", "Loads a delivery note.", note),
                tool("load_question", "Loads the closing question.", json!({"type": "object", "properties": {}})),
            ],
        }],
    })
}

/// One user turn with a long chain of tool calls, where finished steps of the same turn are demoted.
#[ignore]
#[tokio::test(flavor = "multi_thread")]
async fn long_tool_loops() {
    let session = open_session().await;
    let length = variable("TEST_NOTES", 24) as usize;
    for task in tasks() {
        session.reset().await.unwrap();
        let chain = Chain::new(&mut Random(1000 + task), length);
        let mut messages = vec![
            ChatMessage::system()
                .with_text("You audit deliveries. Be careful with numbers and think briefly.".to_string()),
            loop_tools(),
            ChatMessage::user().with_text(chain.task()),
        ];
        // The note the model should load next.
        let mut next = 0;
        let mut loaded = vec![false; length];
        let (mut repeated, mut wrong) = (0, 0);
        let (mut steps, mut output, mut cached) = (0, 0, 0);
        let mut text = String::new();
        let mut finish = "StepLimit".to_string();
        while steps < length * 3 / 2 + 4 {
            let replies = session.reply(messages, config()).await.unwrap();
            let reply = replies.last().unwrap();
            println!("RESULT {}", json!({"kind": "loop_step", "task": task, "step": steps, "costs": costs(reply)}));
            steps += 1;
            output += reply.stats.tokens_count_output.unwrap_or(0);
            cached = reply.stats.tokens_count_input_cached.unwrap_or(0);
            let calls = reply.message.tool_calls();
            if calls.is_empty() {
                text = reply.message.text().unwrap_or_default();
                finish = format!("{:?}", reply.finish_reason);
                break;
            }
            messages = Vec::new();
            for call in calls {
                let arguments: serde_json::Value = serde_json::from_str(&call.arguments.json).unwrap_or_default();
                let note =
                    arguments["note"].as_str().and_then(|name| chain.names.iter().position(|known| known == name));
                let result = match (call.name.as_str(), note) {
                    ("load_note", Some(note)) => {
                        if loaded[note] {
                            repeated += 1;
                        } else if note != next {
                            wrong += 1;
                        }
                        loaded[note] = true;
                        next = note + 1;
                        chain.note(note)
                    },
                    ("load_note", None) => {
                        wrong += 1;
                        "There is no such note.".to_string()
                    },
                    ("load_question", _) if loaded.iter().all(|loaded| *loaded) => chain.question(),
                    ("load_question", _) => {
                        wrong += 1;
                        "Available after the last note.".to_string()
                    },
                    _ => {
                        wrong += 1;
                        "There is no such tool.".to_string()
                    },
                };
                messages.push(ChatMessage::tool().with_block(ChatContentBlock::ToolCallResult {
                    identifier: call.identifier.clone(),
                    name: Some(call.name.clone()),
                    value: Value {
                        json: json!(result).to_string(),
                    },
                }));
            }
        }
        let expected = chain.expected();
        let answers: Vec<Option<i64>> = match text.rsplit_once("ANSWER:") {
            Some((_, tail)) => tail
                .lines()
                .next()
                .unwrap_or_default()
                .split(',')
                .map(|part| part.trim_matches(|char: char| !char.is_ascii_digit()).parse().ok())
                .collect(),
            None => Vec::new(),
        };
        let correct: Vec<bool> = (0..3).map(|index| answers.get(index) == Some(&Some(expected[index]))).collect();
        println!(
            "RESULT {}",
            json!({
                "kind": "loop", "task": task, "notes": length, "loaded": loaded.iter().filter(|loaded| **loaded).count(),
                "total_ok": correct[0], "recall_ok": [correct[1], correct[2]], "answers": answers,
                "expected": expected, "steps": steps, "repeated": repeated, "wrong": wrong, "output": output,
                "context": cached, "finish": finish,
            })
        );
    }
}
