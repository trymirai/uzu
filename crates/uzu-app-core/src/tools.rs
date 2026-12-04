use std::sync::{Arc, Mutex};

use shoji::types::session::chat::{ChatMessage, ChatRole};
use uzu::session::tool::{
    func_def::{ErrorFuture, ToolDescriptor},
    uzu_tool_closure, uzu_tool_function,
};

use crate::chart::ChartSpec;

pub const TITLE_TARGET_LENGTH: usize = 25;
pub const TITLE_SOFT_LIMIT: usize = 28;
pub const TWO_BILLION_PARAMS: i64 = 2_000_000_000;

pub const TITLE_STYLE_INSTRUCTION: &str = "Write a natural, human-readable phrase with normal capitalization and spaces between words. \
Do not format it as a hashtag, an underscore-separated identifier, a hyphen-separated slug, or a CamelCase identifier. \
If the user explicitly supplies an exact name, preserve it.";

pub fn naming_instruction() -> String {
    format!(
        "Use set_chat_name to give this chat a concise, descriptive name in your first turn. \
Update the name when the conversation's main topic changes or the user asks you to rename it. \
{TITLE_STYLE_INSTRUCTION} \
Aim for about {TITLE_TARGET_LENGTH} characters so the name fits in the sidebar. \
This is an approximate display budget, not a required length. \
If the tool warns that the name is too long, call it again with a shorter name before finishing this reply. \
Set hidden to true for autonomous naming housekeeping, and false when the user explicitly asks you to name or rename the chat. \
Answer the user's request normally; do not mention autonomous housekeeping or ask for permission to name the chat."
    )
}

#[derive(Default)]
struct ActiveNamingRun {
    callback: Option<Arc<dyn Fn(String) + Send + Sync>>,
    name: Option<String>,
}

#[derive(Clone, Default)]
pub struct ChatNaming(Arc<Mutex<ActiveNamingRun>>);

pub struct NamingRun(Arc<Mutex<ActiveNamingRun>>);

impl ChatNaming {
    pub fn begin(
        &self,
        callback: impl Fn(String) + Send + Sync + 'static,
    ) -> NamingRun {
        *self.0.lock().expect("chat naming mutex poisoned") = ActiveNamingRun {
            callback: Some(Arc::new(callback)),
            name: None,
        };
        NamingRun(self.0.clone())
    }

    pub fn tool(&self) -> ToolDescriptor {
        let state = self.0.clone();
        uzu_tool_closure! {
            /// Set or update the name of the current chat.
            set_chat_name: async move |
                /// A short, human-readable phrase with normal capitalization and spaces between words.
                /// Preserve an explicitly requested exact name; otherwise aim to fit the provided character budget.
                name: String,
                /// True for autonomous housekeeping; false when the user explicitly requests naming or renaming.
                hidden: bool
            | -> Result<String, ErrorFuture> {
                let _ = hidden;
                let normalized = normalize_name(&name)?;
                let warning = title_length_warning(&normalized);
                let mut run = state.lock().expect("chat naming mutex poisoned");
                let cb = run.callback.as_ref().ok_or("No chat is currently running")?.clone();
                run.name = Some(normalized.clone());
                drop(run);
                cb(normalized);
                Ok(warning.unwrap_or_else(|| "Chat name accepted.".to_string()))
            }
        }
    }
}

impl NamingRun {
    pub fn name(&self) -> Option<String> {
        self.0.lock().expect("chat naming mutex poisoned").name.clone()
    }
}

impl Drop for NamingRun {
    fn drop(&mut self) {
        self.0.lock().expect("chat naming mutex poisoned").callback = None;
    }
}

pub fn normalize_name(title: &str) -> Result<String, ErrorFuture> {
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    let title = title.trim_matches(['"', '\'', '`']).trim();
    if title.is_empty() || title.chars().any(char::is_control) {
        return Err("Chat names must not be empty or contain control characters".into());
    }
    Ok(title.to_string())
}

pub fn title_length_warning(title: &str) -> Option<String> {
    let length = title.chars().count();
    (length > TITLE_SOFT_LIMIT).then(|| {
        format!(
            "Name saved, but may be clipped: it has {length} characters, above the {TITLE_SOFT_LIMIT}-character display budget. \
Aim for about {TITLE_TARGET_LENGTH} characters. \
Call set_chat_name again with a shorter phrase before finishing your reply; shorten the wording, keeping normal spaces. \
If you finish without replacing it, this name will be used and clipped in the interface as needed."
        )
    })
}

pub fn add_naming_instruction(messages: &mut Vec<ChatMessage>) {
    let instruction = naming_instruction();
    if let Some(system) = messages.iter_mut().find(|message| message.role == (ChatRole::System {})) {
        *system = system.with_text(format!("\n\n{instruction}"));
    } else {
        messages.insert(0, ChatMessage::system().with_text(instruction));
    }
}

pub fn title_prompt(user_text: &str) -> String {
    format!(
        "Give this chat a concise, descriptive title. {TITLE_STYLE_INSTRUCTION} Aim for about {TITLE_TARGET_LENGTH} characters \
so it fits in the sidebar. Reply with only the title.\n\n{}",
        user_text.trim()
    )
}

pub fn resolve_tool_enabled(
    explicit: Option<bool>,
    model_size_params: Option<i64>,
) -> bool {
    explicit.unwrap_or_else(|| model_size_params.is_some_and(|size| size >= TWO_BILLION_PARAMS))
}

#[uzu_tool_function]
pub fn show_chart(chart: ChartSpec) -> Result<ChartSpec, ErrorFuture> {
    chart.validate().map_err(|err| ErrorFuture::from(err.to_string()))?;
    Ok(chart)
}

#[uzu_tool_function]
pub fn get_current_date_time() -> String {
    let now = jiff::Zoned::now();
    now.strftime("%Y-%m-%d %H:%M:%S %Z (%:z)").to_string()
}

pub fn builtin_tool_descriptors(
    naming: Option<&ChatNaming>,
    enable_date_time: bool,
    enable_chart: bool,
) -> Vec<ToolDescriptor> {
    let mut tools = Vec::new();
    if let Some(naming) = naming {
        tools.push(naming.tool());
    }
    if enable_date_time {
        tools.push(get_current_date_time.into());
    }
    if enable_chart {
        tools.push(show_chart.into());
    }
    tools
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use crate::tools::ChatNaming;

    #[tokio::test]
    async fn naming_tool_normalizes_and_emits_only_during_active_run() {
        let naming = ChatNaming::default();
        let tool = naming.tool();
        assert!(tool.execute(serde_json::json!({"name": "Early", "hidden": true}).into()).await.is_err());

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = seen.clone();
        let run = naming.begin(move |title| {
            seen_clone.lock().unwrap().push(title);
        });
        tool.execute(serde_json::json!({"name": "  `Hello\n  World` ", "hidden": true}).into()).await.unwrap();
        assert_eq!(run.name().as_deref(), Some("Hello World"));
        assert_eq!(*seen.lock().unwrap(), vec!["Hello World".to_string()]);
        drop(run);
        assert!(tool.execute(serde_json::json!({"name": "Late", "hidden": true}).into()).await.is_err());
    }
}
