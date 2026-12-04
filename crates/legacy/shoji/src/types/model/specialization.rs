use serde::{Deserialize, Deserializer, Serialize};

#[bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelSpecialization {
    Chat {},
    Classification {},
    Decision {},
    Translation {},
    Speculation {},
    Vision {},
}

pub fn deserialize_known_specializations<'de, D: Deserializer<'de>>(
    deserializer: D
) -> Result<Vec<ModelSpecialization>, D::Error> {
    let raw = Vec::<serde_json::Value>::deserialize(deserializer)?;
    Ok(raw.into_iter().filter_map(|value| serde_json::from_value(value).ok()).collect())
}

impl ModelSpecialization {
    pub fn name(&self) -> String {
        match self {
            ModelSpecialization::Chat {} => "Chat".to_string(),
            ModelSpecialization::Classification {} => "Classification".to_string(),
            ModelSpecialization::Decision {} => "Decision".to_string(),
            ModelSpecialization::Translation {} => "Translation".to_string(),
            ModelSpecialization::Speculation {} => "Speculation".to_string(),
            ModelSpecialization::Vision {} => "Vision".to_string(),
        }
    }
}
