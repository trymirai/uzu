use std::collections::HashMap;

use indexmap::IndexMap;
use serde_json::{Map, Value};
use shoji::types::session::chat::{ChatContentBlock, ChatContentBlockType, ChatMessage as OriginalMessage, ChatRole};

use crate::chat::hanashi::messages::{
    Error,
    canonical::{Config as CanonicalConfig, Message as CanonicalMessage},
    rendered::{Config, Field, FieldConfig},
};

pub struct Message {
    pub message: Map<String, Value>,
    pub context: Map<String, Value>,
    pub metadata: HashMap<String, Value>,
}

impl Message {
    pub fn from_message(
        original_message: &OriginalMessage,
        canonical_config: &CanonicalConfig,
        rendered_configs: &IndexMap<ChatRole, Config>,
    ) -> Result<Self, Error> {
        let role = &original_message.role;

        let config = rendered_configs.get(role).ok_or_else(|| Error::UnsupportedRole {
            role: role.clone(),
        })?;

        // Determine which block types should get raw canonical serialization
        let mut raw_types: Vec<ChatContentBlockType> = Vec::new();
        for (_, field) in config.message.iter().chain(config.context.iter()) {
            if field.disable_raw {
                continue;
            }
            match &field.config {
                FieldConfig::Unique {
                    block,
                    ..
                } => {
                    raw_types.push(block.clone());
                },
                FieldConfig::Collected {
                    blocks,
                    ..
                } => {
                    let matching_count =
                        original_message.content.iter().filter(|block| blocks.contains(&block.get_type())).count();
                    if matching_count == 1 {
                        for block in &original_message.content {
                            if blocks.contains(&block.get_type()) {
                                raw_types.push(block.get_type());
                            }
                        }
                    }
                },
            }
        }

        // Canonicalize
        let canonical_message = CanonicalMessage::from_message(original_message, canonical_config, &raw_types)?;

        let mut message: Map<String, Value> = Map::new();
        let mut context: Map<String, Value> = Map::new();
        let mut seen_fields: IndexMap<String, usize> = IndexMap::new();

        let destinations: &mut [(&IndexMap<String, Field>, &mut Map<String, Value>)] =
            &mut [(&config.message, &mut message), (&config.context, &mut context)];

        for canonical_block in &canonical_message.content {
            let block_type = &canonical_block.r#type;
            let value = &canonical_block.value;

            let mut matched = false;
            for (fields, destination) in destinations.iter_mut() {
                for (field_name, field) in fields.iter() {
                    if !field_matches_block(&field.config, block_type) {
                        continue;
                    }
                    *seen_fields.entry(field_name.clone()).or_insert(0) += 1;
                    let raw = raw_types.contains(block_type);
                    apply_field_value(destination, field_name, &field.config, value, raw, role, block_type)?;
                    matched = true;
                }
            }

            if !matched {
                return Err(Error::UnsupportedBlock {
                    role: role.clone(),
                    block_type: block_type.clone(),
                });
            }
        }

        // Adapt only the final template field; canonical values and chat history
        // stay structured. Only templates requiring text opt in.
        for (fields, destination) in destinations {
            for (field_name, field) in *fields {
                if field.as_text
                    && let Some(value) = destination.get_mut(field_name)
                    && !value.is_string()
                {
                    *value = Value::String(value.to_string());
                }
            }
        }

        // Check required fields
        for (field_name, field) in config.message.iter().chain(config.context.iter()) {
            if field.required && !seen_fields.contains_key(field_name) {
                return Err(Error::FieldRequired {
                    role: role.clone(),
                    field: field_name.clone(),
                });
            }
        }

        if canonical_config.openai_tool_messages {
            let mut results = original_message.content.iter().filter_map(|block| match block {
                ChatContentBlock::ToolCallResult {
                    identifier,
                    name,
                    ..
                } => Some((identifier, name)),
                _ => None,
            });
            if let Some((identifier, name)) = results.next() {
                if results.next().is_some() {
                    return Err(Error::MultipleNotAllowed {
                        role: role.clone(),
                        block_type: ChatContentBlockType::ToolCallResult,
                    });
                }
                if let Some(name) = name {
                    message.insert("name".into(), Value::String(name.clone()));
                }
                if let Some(id) = identifier {
                    message.insert("tool_call_id".into(), Value::String(id.clone()));
                }
            }
        }

        // Insert role
        if !message.is_empty() {
            message.insert(canonical_config.role_key.clone(), Value::String(config.role.clone()));
        }

        Ok(Self {
            message,
            context,
            metadata: canonical_message.metadata.clone(),
        })
    }
}

fn field_matches_block(
    config: &FieldConfig,
    block_type: &ChatContentBlockType,
) -> bool {
    match config {
        FieldConfig::Unique {
            block,
            ..
        } => block == block_type,
        FieldConfig::Collected {
            blocks,
            ..
        } => blocks.contains(block_type),
    }
}

fn apply_field_value(
    destination: &mut Map<String, Value>,
    field_name: &str,
    config: &FieldConfig,
    value: &Value,
    raw: bool,
    role: &ChatRole,
    block_type: &ChatContentBlockType,
) -> Result<(), Error> {
    match config {
        FieldConfig::Unique {
            allowed_values,
            mapping,
            ..
        } => {
            if destination.contains_key(field_name) {
                return Err(Error::MultipleNotAllowed {
                    role: role.clone(),
                    block_type: block_type.clone(),
                });
            }

            if let Some(allowed) = allowed_values
                && !allowed.contains(value)
            {
                return Err(Error::ValueNotAllowed {
                    role: role.clone(),
                    block_type: block_type.clone(),
                    allowed_values: format!("{:?}", allowed),
                });
            }

            if let Some(mapping) = mapping {
                let lookup_key = value.as_str().ok_or_else(|| Error::SerializationFailed {
                    reason: format!("Expected string for mapping lookup, got {value}"),
                })?;
                let mapped_value = mapping.get(lookup_key).ok_or_else(|| Error::UnmappedValue {
                    role: role.clone(),
                    block_type: block_type.clone(),
                    value: lookup_key.to_string(),
                })?;
                if let Some(mapped_value) = mapped_value {
                    destination.insert(field_name.to_string(), mapped_value.clone());
                }
            } else {
                destination.insert(field_name.to_string(), value.clone());
            }
        },
        FieldConfig::Collected {
            limit,
            ..
        } => {
            if raw {
                destination.insert(field_name.to_string(), value.clone());
            } else {
                let entry = destination.entry(field_name.to_string()).or_insert_with(|| Value::Array(vec![]));
                if let Value::Array(array) = entry {
                    if let Some(limit) = limit
                        && array.len() >= *limit
                    {
                        return Err(Error::LimitExceeded {
                            role: role.clone(),
                            block_type: block_type.clone(),
                            limit: *limit,
                        });
                    }
                    array.push(value.clone());
                }
            }
        },
    }
    Ok(())
}
