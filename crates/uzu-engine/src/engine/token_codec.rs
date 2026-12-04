use crate::config::token_codec::AnyTokenCodecConfig;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatTokenCodecConfig {
    pub prompt_template: String,
    pub output_parser_regex: Option<String>,
    pub system_role_name: String,
    pub user_role_name: String,
    pub assistant_role_name: String,
    pub eos_token: Option<String>,
    pub bos_token: Option<String>,
    pub default_system_prompt: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenCodecConfig {
    Chat(ChatTokenCodecConfig),
    RawText,
}

impl From<&AnyTokenCodecConfig> for TokenCodecConfig {
    fn from(config: &AnyTokenCodecConfig) -> Self {
        match config {
            AnyTokenCodecConfig::ChatCodecConfig(config) => Self::Chat(ChatTokenCodecConfig {
                prompt_template: config.prompt_template.clone(),
                output_parser_regex: config
                    .response_format
                    .as_ref()
                    .and_then(|format| format.reasoning_pattern.clone()),
                system_role_name: config.system_role_name.clone(),
                user_role_name: config.user_role_name.clone(),
                assistant_role_name: config.assistant_role_name.clone(),
                eos_token: config.eos_token.clone(),
                bos_token: config.bos_token.clone(),
                default_system_prompt: config.default_system_prompt.clone(),
            }),
            AnyTokenCodecConfig::RawTextCodecConfig(_) => Self::RawText,
        }
    }
}
