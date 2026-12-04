use serde::{Deserialize, Serialize};
use shoji::types::model::Model;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitModelName {
    pub base: String,
    pub variant: Option<String>,
}

/// Extracts a logical model family by recursively stripping size and variant suffixes
/// (`-Instruct`, `-AWQ`, `-7B`, `-3.5B`), matching `utils/extract-family.ts`.
pub fn extract_family(name: &str) -> String {
    let mut current = name.trim().to_string();
    loop {
        let next = strip_size(&strip_variant(&current));
        if next == current {
            return current;
        }
        current = next;
    }
}

fn strip_variant(input: &str) -> String {
    for suffix in ["-Instruct", "-instruct", "-AWQ", "-awq"] {
        if let Some(stem) = input.strip_suffix(suffix) {
            return stem.to_string();
        }
    }
    let lower = input.to_ascii_lowercase();
    if lower.ends_with("-instruct") {
        return input[..input.len() - "-instruct".len()].to_string();
    }
    if lower.ends_with("-awq") {
        return input[..input.len() - "-awq".len()].to_string();
    }
    input.to_string()
}

fn strip_size(input: &str) -> String {
    let bytes = input.as_bytes();
    if bytes.len() < 3 || !matches!(bytes[bytes.len() - 1], b'b' | b'B') {
        return input.to_string();
    }
    let Some(dash_pos) = input.rfind('-') else {
        return input.to_string();
    };
    let num_part = &input[dash_pos + 1..input.len() - 1];
    let mut saw_digit = false;
    let mut dots = 0usize;
    for b in num_part.bytes() {
        if b.is_ascii_digit() {
            saw_digit = true;
        } else if b == b'.' {
            dots += 1;
            if dots > 1 {
                return input.to_string();
            }
        } else {
            return input.to_string();
        }
    }
    if saw_digit && !num_part.starts_with('.') && !num_part.ends_with('.') {
        input[..dash_pos].to_string()
    } else {
        input.to_string()
    }
}

/// Shortens catalog suffix `"Mirai Medium Quantization"` -> `("...", Some("Mirai M"))`.
pub fn split_model_name(name: &str) -> SplitModelName {
    let trimmed = name.trim();
    let lower = trimmed.to_ascii_lowercase();
    let needle = " mirai ";
    if let Some(pos) = lower.rfind(needle) {
        let after = trimmed[pos + needle.len()..].trim();
        let after_clean = if after.to_ascii_lowercase().ends_with(" quantization") {
            after[..after.len() - " quantization".len()].trim()
        } else {
            after
        };
        if !after_clean.is_empty() && !after_clean.contains(' ') {
            let base = trimmed[..pos].trim().to_string();
            if !base.is_empty() {
                return SplitModelName {
                    base,
                    variant: Some(format!("Mirai {}", short_size(after_clean))),
                };
            }
        }
    }
    SplitModelName {
        base: name.to_string(),
        variant: None,
    }
}

fn short_size(size: &str) -> String {
    let mut parts = size.splitn(2, '-');
    let first = parts.next().unwrap_or("");
    let second = parts.next();
    if let Some(second) = second
        && first.eq_ignore_ascii_case("extra")
        && let Some(ch) = second.chars().next()
    {
        return format!("X{}", ch.to_ascii_uppercase());
    }
    size.chars().next().map(|ch| ch.to_ascii_uppercase().to_string()).unwrap_or_default()
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }
    if bytes < 1_000 {
        return format!("{bytes} B");
    }
    if bytes < 1_000_000 {
        return format!("{:.1} KB", bytes as f64 / 1_000.0);
    }
    if bytes < 1_000_000_000 {
        return format!("{:.1} MB", bytes as f64 / 1_000_000.0);
    }
    format!("{:.1} GB", bytes as f64 / 1_000_000_000.0)
}

pub fn format_model_size(size_bytes: Option<u64>) -> Option<String> {
    let size = size_bytes.filter(|&v| v > 0)?;
    let gb = size as f64 / 1e9;
    if gb >= 1.0 {
        if gb >= 10.0 {
            Some(format!("{gb:.0} GB"))
        } else {
            Some(format!("{gb:.1} GB"))
        }
    } else {
        Some(format!("{} MB", (size as f64 / 1e6).round() as u64))
    }
}

pub fn format_repo_short_name(repo_id: &str) -> String {
    let trimmed = repo_id.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    trimmed.rsplit('/').next().unwrap_or(trimmed).to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFamilyGroup {
    pub id: String,
    pub name: String,
    pub vendor: String,
    pub model_repo_ids: Vec<String>,
}

pub fn family_key_for_model(model: &Model) -> (String, String, String) {
    if let Some(family) = &model.family {
        (family.identifier.clone(), family.name(), family.vendor.name())
    } else {
        let name = extract_family(&model.name());
        let vendor = model.registry.name();
        (name.clone(), name, vendor)
    }
}

#[cfg(test)]
mod tests {
    use crate::family_view::{extract_family, format_bytes, format_model_size, split_model_name};

    #[test]
    fn extract_family_matches_typescript_helper() {
        assert_eq!(extract_family("Qwen3-8B-Instruct"), "Qwen3");
        assert_eq!(extract_family("Llama-3.2-3B-AWQ"), "Llama-3.2");
        assert_eq!(extract_family("Gemma-2.5B"), "Gemma");
        assert_eq!(extract_family("CustomModel"), "CustomModel");
    }

    #[test]
    fn split_model_name_abbreviates_mirai_quant_sizes() {
        let split = split_model_name("Qwen3.5 2B Mirai Medium Quantization");
        assert_eq!(split.base, "Qwen3.5 2B");
        assert_eq!(split.variant.as_deref(), Some("Mirai M"));

        let xs = split_model_name("Llama 3.2 1B Mirai Extra-Small");
        assert_eq!(xs.base, "Llama 3.2 1B");
        assert_eq!(xs.variant.as_deref(), Some("Mirai XS"));
    }

    #[test]
    fn size_formatting_matches_ui_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1_500_000), "1.5 MB");
        assert_eq!(format_model_size(Some(2_500_000_000)).as_deref(), Some("2.5 GB"));
        assert_eq!(format_model_size(Some(12_000_000_000)).as_deref(), Some("12 GB"));
        assert_eq!(format_model_size(None), None);
    }
}
