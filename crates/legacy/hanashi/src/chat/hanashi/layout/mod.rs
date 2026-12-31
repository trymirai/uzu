mod token_class_change;
mod token_class_change_walk;
mod token_class_rules;
mod token_class_rules_inkling;
mod token_class_rules_llama;
mod token_class_rules_muse;
mod token_layout_tracker;

pub use token_layout_tracker::TokenLayoutTracker;

const GROUP_CHANNEL: &str = "channel";
const GROUP_CONTENT: &str = "content";
const GROUP_REASONING: &str = "reasoning";
const GROUP_ROLE: &str = "role";
const GROUP_TOOL_CALL: &str = "tool_call";
const GROUP_TOOL_RESULT: &str = "tool_call_result";
