use serde::{Deserialize, Serialize};

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    Png,
    Webp,
    Svg,
}

#[mirai_bindings::export(Enumeration)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageTheme {
    Light,
    Dark,
}

#[mirai_bindings::export(Structure(Class))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct Image {
    pub id: String,
    pub url: String,
    pub theme: ImageTheme,
    pub format: ImageFormat,
    pub description: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}
