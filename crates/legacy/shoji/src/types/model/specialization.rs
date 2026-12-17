use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelSpecialization {
    Chat {
        #[serde(default)]
        supports_vision: bool,
    },
    Classification {},
    Decision {},
    TextToSpeech {},
    Translation {},
    Speculation {},
}

impl ModelSpecialization {
    pub fn name(&self) -> String {
        match self {
            ModelSpecialization::Chat {
                ..
            } => "Chat".to_string(),
            ModelSpecialization::Classification {} => "Classification".to_string(),
            ModelSpecialization::Decision {} => "Decision".to_string(),
            ModelSpecialization::TextToSpeech {} => "Text to Speech".to_string(),
            ModelSpecialization::Translation {} => "Translation".to_string(),
            ModelSpecialization::Speculation {} => "Speculation".to_string(),
        }
    }
}
