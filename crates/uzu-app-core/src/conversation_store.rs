use std::{collections::HashSet, io::Write, path::PathBuf, sync::Mutex};

use serde::{Deserialize, Serialize};
use shoji::types::session::chat::ChatRole;
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

use crate::{
    error::{AppCoreError, AppCoreResult},
    events::{AppEvent, EventBus, ParsedTextSnapshot},
    paths::{AppPaths, write_atomic},
    settings::SettingsStore,
    transcript::{ChatInputMessage, RunStatsSection, SessionOutputStats, TotalStats, TranscriptItem},
};

pub const UNTITLED_CHAT_TITLE: &str = "Untitled";
pub const MAX_SINGLE_FILE_BYTES: usize = 256 * 1024;
pub const MAX_TOTAL_ATTACHMENTS_BYTES: usize = 512 * 1024;
pub const MAX_FILES_PER_MESSAGE: usize = 5;

pub const SUPPORTED_TEXT_EXTENSIONS: &[&str] = &[
    ".txt", ".md", ".json", ".csv", ".tsv", ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".xml", ".yaml",
    ".yml",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageSender {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageVersionRecord {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub model_name: String,
    pub timestamp_ms: i64,
    #[serde(default)]
    pub attachment_hashes: Vec<String>,
    #[serde(default)]
    pub stats: Option<SessionOutputStats>,
    #[serde(default)]
    pub transcript: Option<Vec<TranscriptItem>>,
    #[serde(default)]
    pub parsed: Option<ParsedTextSnapshot>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoredMessage {
    pub id: String,
    pub sender: MessageSender,
    pub text: String,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    pub timestamp_ms: i64,
    #[serde(default)]
    pub versions: Vec<MessageVersionRecord>,
    #[serde(default)]
    pub current_version_index: usize,
    #[serde(default)]
    pub attachment_hashes: Vec<String>,
    #[serde(default)]
    pub stats: Option<SessionOutputStats>,
    #[serde(default)]
    pub transcript: Option<Vec<TranscriptItem>>,
    #[serde(default)]
    pub parsed: Option<ParsedTextSnapshot>,
    #[serde(default)]
    pub error: Option<String>,
}

impl StoredMessage {
    pub fn active_text(&self) -> &str {
        if let Some(version) = self.versions.get(self.current_version_index) {
            &version.text
        } else {
            &self.text
        }
    }

    pub fn active_reasoning(&self) -> Option<&str> {
        if let Some(version) = self.versions.get(self.current_version_index) {
            version.reasoning_text.as_deref()
        } else {
            self.reasoning_text.as_deref()
        }
    }

    pub fn active_transcript(&self) -> Option<&[TranscriptItem]> {
        if let Some(version) = self.versions.get(self.current_version_index) {
            version.transcript.as_deref()
        } else {
            self.transcript.as_deref()
        }
    }

    pub fn to_chat_input(&self) -> ChatInputMessage {
        ChatInputMessage {
            role: match self.sender {
                MessageSender::User => ChatRole::User {},
                MessageSender::Assistant => ChatRole::Assistant {},
            },
            content: self.active_text().to_string(),
            reasoning_content: self.active_reasoning().map(str::to_string),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversationRecord {
    pub version: u32,
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub model_repo_id: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    #[serde(default)]
    pub messages: Vec<StoredMessage>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    pub model_repo_id: Option<String>,
    pub model_name: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub message_count: usize,
}

impl ConversationRecord {
    pub fn summary(&self) -> ConversationSummary {
        ConversationSummary {
            id: self.id.clone(),
            title: self.title.clone(),
            model_repo_id: self.model_repo_id.clone(),
            model_name: self.model_name.clone(),
            created_at_ms: self.created_at_ms,
            updated_at_ms: self.updated_at_ms,
            message_count: self.messages.len(),
        }
    }
}

#[derive(Debug)]
pub struct ConversationStore {
    conversations_dir: PathBuf,
    attachments_dir: PathBuf,
    legacy_chats_dir: PathBuf,
    migration_marker_path: PathBuf,
    lock: Mutex<()>,
}

impl ConversationStore {
    pub fn from_paths(paths: &AppPaths) -> Self {
        Self {
            conversations_dir: paths.conversations_dir.clone(),
            attachments_dir: paths.attachments_dir.clone(),
            legacy_chats_dir: paths.legacy_chats_dir.clone(),
            migration_marker_path: paths.migration_marker_path.clone(),
            lock: Mutex::new(()),
        }
    }

    /// One-way idempotent import of legacy `chats/*.md` and `chats/global-instructions.txt`.
    /// Does not delete or mutate existing `.md` files.
    pub fn migrate_legacy_if_needed(
        &self,
        settings: &SettingsStore,
    ) -> AppCoreResult<usize> {
        let _guard = self.lock.lock().expect("conversation store lock poisoned");
        if self.migration_marker_path.exists() {
            return Ok(0);
        }
        std::fs::create_dir_all(&self.conversations_dir)?;
        std::fs::create_dir_all(&self.attachments_dir)?;

        let legacy_instructions_path = self.legacy_chats_dir.join("global-instructions.txt");
        if let Ok(instructions) = std::fs::read_to_string(&legacy_instructions_path) {
            let trimmed = instructions.trim().to_string();
            if !trimmed.is_empty() {
                let _ = settings.set_global_instructions_if_empty(trimmed);
            }
        }

        let mut imported = 0usize;
        if let Ok(entries) = std::fs::read_dir(&self.legacy_chats_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("md") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !is_safe_id(stem) {
                    continue;
                }
                let target = self.conversations_dir.join(format!("{stem}.json"));
                if target.exists() {
                    continue;
                }
                if let Ok(raw) = std::fs::read_to_string(&path) {
                    let record = parse_legacy_markdown(stem, &raw);
                    let bytes = serde_json::to_vec_pretty(&record)?;
                    write_atomic(&target, &bytes)?;
                    imported += 1;
                }
            }
        }

        write_atomic(&self.migration_marker_path, b"v1")?;
        Ok(imported)
    }

    pub fn list(&self) -> AppCoreResult<Vec<ConversationSummary>> {
        let _guard = self.lock.lock().expect("conversation store lock poisoned");
        let Ok(entries) = std::fs::read_dir(&self.conversations_dir) else {
            return Ok(Vec::new());
        };
        let mut summaries = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = std::fs::read(&path)
                && let Ok(record) = serde_json::from_slice::<ConversationRecord>(&raw)
            {
                summaries.push(record.summary());
            }
        }
        summaries.sort_by_key(|a| std::cmp::Reverse(a.updated_at_ms));
        Ok(summaries)
    }

    pub fn create(
        &self,
        events: &EventBus,
        id: Option<String>,
        title: Option<String>,
        model_repo_id: Option<String>,
        model_name: Option<String>,
    ) -> AppCoreResult<ConversationRecord> {
        let id = id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        validate_id(&id)?;
        let now = now_ms();
        let record = ConversationRecord {
            version: 1,
            id: id.clone(),
            title: title.unwrap_or_else(|| UNTITLED_CHAT_TITLE.to_string()),
            model_repo_id,
            model_name,
            created_at_ms: now,
            updated_at_ms: now,
            messages: Vec::new(),
        };
        self.save(events, &record)?;
        Ok(record)
    }

    pub fn get(
        &self,
        id: &str,
    ) -> AppCoreResult<Option<ConversationRecord>> {
        validate_id(id)?;
        let _guard = self.lock.lock().expect("conversation store lock poisoned");
        let path = self.record_path(id);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save(
        &self,
        events: &EventBus,
        record: &ConversationRecord,
    ) -> AppCoreResult<()> {
        validate_id(&record.id)?;
        {
            let _guard = self.lock.lock().expect("conversation store lock poisoned");
            let bytes = serde_json::to_vec_pretty(record)?;
            write_atomic(&self.record_path(&record.id), &bytes)?;
        }
        events.emit(AppEvent::ConversationUpdated {
            chat_id: record.id.clone(),
        });
        events.emit(AppEvent::ConversationsUpdated);
        Ok(())
    }

    pub fn rename(
        &self,
        events: &EventBus,
        id: &str,
        title: String,
    ) -> AppCoreResult<ConversationRecord> {
        validate_id(id)?;
        let mut record = self.get(id)?.ok_or_else(|| AppCoreError::ConversationNotFound {
            id: id.to_string(),
        })?;
        record.title = title;
        record.updated_at_ms = now_ms();
        self.save(events, &record)?;
        Ok(record)
    }

    pub fn select_version(
        &self,
        events: &EventBus,
        chat_id: &str,
        message_id: &str,
        version_index: usize,
    ) -> AppCoreResult<ConversationRecord> {
        let mut record = self.get(chat_id)?.ok_or_else(|| AppCoreError::ConversationNotFound {
            id: chat_id.to_string(),
        })?;
        let msg =
            record.messages.iter_mut().find(|m| m.id == message_id).ok_or_else(|| AppCoreError::InvalidInput {
                field: "messageId",
                reason: format!("message `{message_id}` not found"),
            })?;
        if msg.versions.is_empty() || version_index >= msg.versions.len() {
            return Err(AppCoreError::InvalidInput {
                field: "versionIndex",
                reason: format!("version index {version_index} out of bounds"),
            });
        }
        msg.current_version_index = version_index;
        let active = &msg.versions[version_index];
        msg.text = active.text.clone();
        msg.reasoning_text = active.reasoning_text.clone();
        msg.model_id = (!active.model_id.is_empty()).then(|| active.model_id.clone());
        msg.model_name = (!active.model_name.is_empty()).then(|| active.model_name.clone());
        msg.stats = active.stats.clone();
        msg.transcript = active.transcript.clone();
        msg.parsed = active.parsed.clone();
        msg.error = active.error.clone();
        record.updated_at_ms = now_ms();
        self.save(events, &record)?;
        Ok(record)
    }

    pub fn delete(
        &self,
        events: &EventBus,
        id: &str,
    ) -> AppCoreResult<()> {
        validate_id(id)?;
        {
            let _guard = self.lock.lock().expect("conversation store lock poisoned");
            match std::fs::remove_file(self.record_path(id)) {
                Ok(()) => {},
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
                Err(e) => return Err(e.into()),
            }
        }
        events.emit(AppEvent::ConversationsUpdated);
        Ok(())
    }

    pub fn clear_all(
        &self,
        events: &EventBus,
    ) -> AppCoreResult<()> {
        {
            let _guard = self.lock.lock().expect("conversation store lock poisoned");
            for dir in [&self.conversations_dir, &self.attachments_dir] {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        if entry.metadata().is_ok_and(|m| m.is_file()) {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
        events.emit(AppEvent::ConversationsUpdated);
        events.emit(AppEvent::StorageChanged);
        Ok(())
    }

    pub fn stats(&self) -> (u64, u64) {
        let _guard = self.lock.lock().expect("conversation store lock poisoned");
        let mut count = 0u64;
        let mut bytes = 0u64;
        for dir in [&self.conversations_dir, &self.attachments_dir] {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    if let Ok(meta) = entry.metadata()
                        && meta.is_file()
                    {
                        if dir == &self.conversations_dir {
                            count += 1;
                        }
                        bytes += meta.len();
                    }
                }
            }
        }
        (count, bytes)
    }

    pub fn store_attachment(
        &self,
        bytes: &[u8],
    ) -> AppCoreResult<String> {
        if bytes.len() > MAX_SINGLE_FILE_BYTES {
            return Err(AppCoreError::InvalidInput {
                field: "attachment",
                reason: format!("file exceeds {MAX_SINGLE_FILE_BYTES} byte limit"),
            });
        }
        let hash = blake3::hash(bytes).to_hex().to_string();
        let target = self.attachment_path(&hash);
        if !target.exists() {
            write_atomic(&target, bytes)?;
        }
        Ok(hash)
    }

    pub fn load_attachment(
        &self,
        hash: &str,
    ) -> AppCoreResult<Vec<u8>> {
        validate_id(hash)?;
        std::fs::read(self.attachment_path(hash)).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                AppCoreError::AttachmentNotFound {
                    hash: hash.to_string(),
                }
            } else {
                AppCoreError::Io(err)
            }
        })
    }

    pub fn export_markdown(
        &self,
        id: &str,
    ) -> AppCoreResult<Option<String>> {
        Ok(self.get(id)?.map(|record| serialize_to_markdown(&record)))
    }

    pub fn export_all_zip(&self) -> AppCoreResult<Option<Vec<u8>>> {
        let summaries = self.list()?;
        if summaries.is_empty() {
            return Ok(None);
        }
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut cursor);
            let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            let mut used_names = HashSet::new();
            for summary in summaries {
                let Some(record) = self.get(&summary.id)? else {
                    continue;
                };
                let filename = unique_zip_filename(&record.title, &record.id, &mut used_names);
                writer.start_file(filename, options)?;
                writer.write_all(serialize_to_markdown(&record).as_bytes())?;
            }
            writer.finish()?;
        }
        Ok(Some(cursor.into_inner()))
    }

    fn record_path(
        &self,
        id: &str,
    ) -> PathBuf {
        self.conversations_dir.join(format!("{id}.json"))
    }

    fn attachment_path(
        &self,
        hash: &str,
    ) -> PathBuf {
        self.attachments_dir.join(hash)
    }
}

pub fn default_zip_export_filename() -> String {
    let local = jiff::Zoned::now();
    format!("mirai-chats {}.zip", local.strftime("%d.%m.%Y %H.%M"))
}

fn unique_zip_filename(
    title: &str,
    id: &str,
    used: &mut HashSet<String>,
) -> String {
    let mut stem: String = title
        .chars()
        .map(|ch| {
            if matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_control() {
                '-'
            } else {
                ch
            }
        })
        .collect();
    stem = stem.trim().trim_matches('.').to_string();
    if stem.is_empty() {
        stem = id.to_string();
    }
    let candidate = format!("{stem}.md");
    if used.insert(candidate.clone()) {
        return candidate;
    }
    let with_id = format!("{stem} ({}).md", &id[..id.len().min(8)]);
    used.insert(with_id.clone());
    with_id
}

fn now_ms() -> i64 {
    jiff::Timestamp::now().as_millisecond()
}

fn is_safe_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn validate_id(id: &str) -> AppCoreResult<()> {
    if is_safe_id(id) {
        Ok(())
    } else {
        Err(AppCoreError::InvalidPath {
            path: id.to_string(),
            reason: "identifier may contain only ASCII alphanumeric characters, `-`, or `_`",
        })
    }
}

pub fn serialize_to_markdown(chat: &ConversationRecord) -> String {
    let mut lines = vec![
        format!("# {}", chat.title),
        String::new(),
        format!("**Model:** {}", chat.model_name.as_deref().unwrap_or("Unknown")),
    ];
    if let Some(model_id) = &chat.model_repo_id {
        lines.push(format!("**ModelId:** {model_id}"));
    }
    lines.push(format!("**Created:** {}", format_ms(chat.created_at_ms)));
    lines.push(format!("**Updated:** {}", format_ms(chat.updated_at_ms)));
    lines.push(format!("**Messages:** {}", chat.messages.len()));
    lines.push(String::new());
    lines.push("---".to_string());
    lines.push(String::new());
    for message in &chat.messages {
        lines.push(format_message_markdown(message));
    }
    lines.join("\n")
}

fn format_ms(ms: i64) -> String {
    jiff::Timestamp::from_millisecond(ms)
        .map(|ts| ts.strftime("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_else(|_| ms.to_string())
}

fn format_message_markdown(message: &StoredMessage) -> String {
    let who = if message.sender == MessageSender::User {
        "👤 User"
    } else {
        "🤖 Assistant"
    };
    let model_info =
        message.model_name.as_deref().filter(|s| !s.is_empty()).map(|n| format!(" ({n})")).unwrap_or_default();
    let header = format!("## {who}{model_info} - {}\n\n", format_ms(message.timestamp_ms));
    if !message.versions.is_empty() {
        let mut out = format!("{header}<!-- ID: {} -->\n### 📝 Versions ({})\n\n", message.id, message.versions.len());
        for (idx, v) in message.versions.iter().enumerate() {
            let active_mark = if idx == message.current_version_index {
                " ⭐ ACTIVE"
            } else {
                ""
            };
            out.push_str(&format!(
                "#### Version {}{}\n<!-- VID: {} -->\n**Time:** {}\n",
                idx + 1,
                active_mark,
                v.id,
                format_ms(v.timestamp_ms)
            ));
            if !v.model_name.is_empty() {
                out.push_str(&format!("**Model:** {}\n", v.model_name));
            }
            append_body_markers(
                &mut out,
                v.reasoning_text.as_deref(),
                &v.text,
                v.transcript.as_deref(),
                v.stats.as_ref(),
                v.error.as_deref(),
            );
        }
        out.push_str("---\n\n");
        return out;
    }

    let mut out = format!("{header}<!-- ID: {} -->\n", message.id);
    append_body_markers(
        &mut out,
        message.reasoning_text.as_deref(),
        &message.text,
        message.transcript.as_deref(),
        message.stats.as_ref(),
        message.error.as_deref(),
    );
    out.push_str("---\n\n");
    out
}

fn append_body_markers(
    out: &mut String,
    reasoning: Option<&str>,
    text: &str,
    transcript: Option<&[TranscriptItem]>,
    stats: Option<&SessionOutputStats>,
    error: Option<&str>,
) {
    if let Some(stats) = stats {
        out.push_str("<!-- START_PERF -->\n");
        if stats.prefill_stats.duration > 0.0 {
            out.push_str(&format!("**TTFT:** {:.3}s\n", stats.prefill_stats.duration));
        }
        if stats.generate_stats.tokens_per_second > 0.0 {
            out.push_str(&format!("**TPS:** {}\n", stats.generate_stats.tokens_per_second.round() as u64));
        }
        if stats.total_stats.duration > 0.0 {
            out.push_str(&format!("**Total:** {:.3}s\n", stats.total_stats.duration));
        }
        if stats.total_stats.tokens_count_output > 0 {
            out.push_str(&format!("**TokensOut:** {}\n", stats.total_stats.tokens_count_output));
        }
        out.push_str("<!-- END_PERF -->\n");
    }
    if let Some(err) = error {
        out.push_str(&format!("<!-- START_ERROR -->\n{}\n<!-- END_ERROR -->\n", err.replace('\u{FFFD}', "")));
    }
    if let Some(items) = transcript
        && let Ok(json) = serde_json::to_string(items)
    {
        let escaped = json.replace('<', "\\u003c").replace('>', "\\u003e");
        out.push_str(&format!("<!-- TRANSCRIPT: {escaped} -->\n"));
    }
    if let Some(cot) = reasoning.filter(|r| !r.is_empty()) {
        out.push_str(&format!("<!-- START_COT -->\n{}\n<!-- END_COT -->\n", cot.replace('\u{FFFD}', "")));
    }
    out.push_str("<!-- START_CONTENT -->\n");
    out.push_str(&text.replace('\u{FFFD}', ""));
    out.push_str("\n<!-- END_CONTENT -->\n\n");
}

pub fn parse_legacy_markdown(
    id: &str,
    markdown: &str,
) -> ConversationRecord {
    let title = markdown
        .lines()
        .find_map(|line| line.strip_prefix("# ").map(str::trim))
        .filter(|s| !s.is_empty())
        .unwrap_or(UNTITLED_CHAT_TITLE)
        .to_string();
    let model_repo_id = find_labeled_line(markdown, "**ModelId:**");
    let model_name = find_labeled_line(markdown, "**Model:**").filter(|m| m != "Unknown");
    let now = now_ms();
    let created_at_ms = find_labeled_line(markdown, "**Created:**").and_then(|s| parse_timestamp_ms(&s)).unwrap_or(now);
    let updated_at_ms = find_labeled_line(markdown, "**Updated:**").and_then(|s| parse_timestamp_ms(&s)).unwrap_or(now);

    let mut messages = Vec::new();
    for block in split_legacy_message_blocks(markdown) {
        if let Some(msg) = parse_legacy_message_block(block, now) {
            messages.push(msg);
        }
    }

    ConversationRecord {
        version: 1,
        id: id.to_string(),
        title,
        model_repo_id,
        model_name,
        created_at_ms,
        updated_at_ms,
        messages,
    }
}

fn find_labeled_line(
    text: &str,
    prefix: &str,
) -> Option<String> {
    text.lines()
        .find_map(|line| line.trim().strip_prefix(prefix).map(|rest| rest.trim().to_string()))
        .filter(|v| !v.is_empty())
}

fn parse_timestamp_ms(raw: &str) -> Option<i64> {
    raw.parse::<jiff::Timestamp>().ok().map(|ts| ts.as_millisecond())
}

fn split_legacy_message_blocks(markdown: &str) -> Vec<&str> {
    let mut starts = Vec::new();
    let mut offset = 0usize;
    for line in markdown.split_inclusive('\n') {
        if line.starts_with("## 👤 ") || line.starts_with("## 🤖 ") {
            starts.push(offset);
        }
        offset += line.len();
    }
    let mut blocks = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let start = starts[i];
        let end = starts.get(i + 1).copied().unwrap_or(markdown.len());
        blocks.push(&markdown[start..end]);
    }
    blocks
}

fn parse_legacy_message_block(
    block: &str,
    fallback_ms: i64,
) -> Option<StoredMessage> {
    let first_line = block.lines().next()?;
    let sender = if first_line.starts_with("## 👤 ") {
        MessageSender::User
    } else if first_line.starts_with("## 🤖 ") {
        MessageSender::Assistant
    } else {
        return None;
    };
    let id = extract_comment_tag(block, "<!-- ID:", "-->").unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let model_name = first_line.find('(').and_then(|open| {
        first_line[open + 1..].find(')').map(|close| first_line[open + 1..open + 1 + close].to_string())
    });
    let timestamp_ms = first_line.rsplit(" - ").next().and_then(parse_timestamp_ms).unwrap_or(fallback_ms);

    if block.contains("### 📝 Versions") {
        let (versions, current_idx) = parse_legacy_versions(block, timestamp_ms);
        let (text, reasoning_text, model_id, model_name_v, stats, transcript, parsed, error) = {
            let active = versions.get(current_idx);
            (
                active.map(|v| v.text.clone()).unwrap_or_default(),
                active.and_then(|v| v.reasoning_text.clone()),
                active.and_then(|v| (!v.model_id.is_empty()).then(|| v.model_id.clone())),
                active.and_then(|v| (!v.model_name.is_empty()).then(|| v.model_name.clone())).or(model_name),
                active.and_then(|v| v.stats.clone()),
                active.and_then(|v| v.transcript.clone()),
                active.and_then(|v| v.parsed.clone()),
                active.and_then(|v| v.error.clone()),
            )
        };
        return Some(StoredMessage {
            id,
            sender,
            text,
            reasoning_text,
            model_id,
            model_name: model_name_v,
            timestamp_ms,
            current_version_index: current_idx,
            versions,
            attachment_hashes: Vec::new(),
            stats,
            transcript,
            parsed,
            error,
        });
    }

    let text = extract_marker_section(block, "<!-- START_CONTENT -->\n", "\n<!-- END_CONTENT -->").unwrap_or_default();
    let reasoning_text = extract_marker_section(block, "<!-- START_COT -->\n", "\n<!-- END_COT -->");
    let error = extract_marker_section(block, "<!-- START_ERROR -->\n", "\n<!-- END_ERROR -->");
    let stats = extract_marker_section(block, "<!-- START_PERF -->\n", "\n<!-- END_PERF -->")
        .and_then(|s| parse_perf_block(&s));
    let transcript = extract_comment_tag(block, "<!-- TRANSCRIPT:", "-->")
        .and_then(|json| serde_json::from_str::<Vec<TranscriptItem>>(&json).ok());
    let parsed = if reasoning_text.is_some() || !text.is_empty() {
        Some(ParsedTextSnapshot {
            chain_of_thought: reasoning_text.clone(),
            response: (!text.is_empty()).then(|| text.clone()),
        })
    } else {
        None
    };

    Some(StoredMessage {
        id,
        sender,
        text,
        reasoning_text,
        model_id: None,
        model_name,
        timestamp_ms,
        versions: Vec::new(),
        current_version_index: 0,
        attachment_hashes: Vec::new(),
        stats,
        transcript,
        parsed,
        error,
    })
}

fn parse_legacy_versions(
    block: &str,
    fallback_ms: i64,
) -> (Vec<MessageVersionRecord>, usize) {
    let mut starts = Vec::new();
    let mut offset = 0usize;
    for line in block.split_inclusive('\n') {
        if line.starts_with("#### Version ") {
            starts.push(offset);
        }
        offset += line.len();
    }
    let mut versions = Vec::new();
    let mut active_idx = 0usize;
    for i in 0..starts.len() {
        let start = starts[i];
        let end = starts.get(i + 1).copied().unwrap_or(block.len());
        let slice = &block[start..end];
        let first_line = slice.lines().next().unwrap_or("");
        if first_line.contains("⭐ ACTIVE") {
            active_idx = versions.len();
        }
        let id = extract_comment_tag(slice, "<!-- VID:", "-->").unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let model_name = find_labeled_line(slice, "**Model:**").unwrap_or_default();
        let timestamp_ms =
            find_labeled_line(slice, "**Time:**").and_then(|s| parse_timestamp_ms(&s)).unwrap_or(fallback_ms);
        let text =
            extract_marker_section(slice, "<!-- START_CONTENT -->\n", "\n<!-- END_CONTENT -->").unwrap_or_default();
        let reasoning_text = extract_marker_section(slice, "<!-- START_COT -->\n", "\n<!-- END_COT -->");
        let error = extract_marker_section(slice, "<!-- START_ERROR -->\n", "\n<!-- END_ERROR -->");
        let stats = extract_marker_section(slice, "<!-- START_PERF -->\n", "\n<!-- END_PERF -->")
            .and_then(|s| parse_perf_block(&s));
        let transcript = extract_comment_tag(slice, "<!-- TRANSCRIPT:", "-->")
            .and_then(|json| serde_json::from_str::<Vec<TranscriptItem>>(&json).ok());
        let parsed = if reasoning_text.is_some() || !text.is_empty() {
            Some(ParsedTextSnapshot {
                chain_of_thought: reasoning_text.clone(),
                response: (!text.is_empty()).then(|| text.clone()),
            })
        } else {
            None
        };
        versions.push(MessageVersionRecord {
            id,
            text,
            reasoning_text,
            model_id: String::new(),
            model_name,
            timestamp_ms,
            attachment_hashes: Vec::new(),
            stats,
            transcript,
            parsed,
            error,
        });
    }
    let clamped = active_idx.min(versions.len().saturating_sub(1));
    (versions, clamped)
}

fn extract_comment_tag(
    text: &str,
    open: &str,
    close: &str,
) -> Option<String> {
    let start = text.find(open)? + open.len();
    let end = text[start..].find(close)?;
    Some(text[start..start + end].trim().to_string())
}

fn extract_marker_section(
    text: &str,
    start_marker: &str,
    end_marker: &str,
) -> Option<String> {
    let start = text.find(start_marker)? + start_marker.len();
    let end = text[start..].find(end_marker)?;
    Some(text[start..start + end].to_string())
}

fn parse_perf_block(perf: &str) -> Option<SessionOutputStats> {
    let ttft =
        find_labeled_line(perf, "**TTFT:**").and_then(|v| v.trim_end_matches('s').parse::<f64>().ok()).unwrap_or(0.0);
    let tps = find_labeled_line(perf, "**TPS:**").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let total =
        find_labeled_line(perf, "**Total:**").and_then(|v| v.trim_end_matches('s').parse::<f64>().ok()).unwrap_or(0.0);
    let tokens_out = find_labeled_line(perf, "**TokensOut:**").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    Some(SessionOutputStats {
        prefill_stats: RunStatsSection {
            duration: ttft,
            tokens_count: 0,
            tokens_per_second: 0.0,
        },
        generate_stats: RunStatsSection {
            duration: (total - ttft).max(0.0),
            tokens_count: tokens_out,
            tokens_per_second: tps,
        },
        total_stats: TotalStats {
            duration: total,
            tokens_count_input: 0,
            tokens_count_output: tokens_out,
        },
        tokens_per_forward_pass: None,
    })
}

#[cfg(test)]
mod tests {
    use crate::{conversation_store::ConversationStore, paths::AppPaths, settings::SettingsStore};

    #[test]
    fn legacy_markdown_migrator_imports_chats_and_instructions_idempotently() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::from_roots(dir.path().join("cache"), dir.path().join("data"), None);
        paths.ensure_directories().unwrap();
        std::fs::create_dir_all(&paths.legacy_chats_dir).unwrap();
        std::fs::write(paths.legacy_global_instructions_path(), "Be brief.\n").unwrap();
        let legacy_md = "\
# Rust help

**Model:** Qwen3 4B
**ModelId:** trymirai/Qwen3-4B
**Created:** 2026-10-01T12:00:00Z
**Updated:** 2026-10-01T12:01:00Z
**Messages:** 2

---

## 👤 User - 2026-10-01T12:00:00Z

<!-- ID: m1 -->
<!-- START_CONTENT -->
Hello!
<!-- END_CONTENT -->

---

## 🤖 Assistant (Qwen3 4B) - 2026-10-01T12:01:00Z

<!-- ID: m2 -->
<!-- START_COT -->
Let me check.
<!-- END_COT -->
<!-- START_CONTENT -->
Hi there!
<!-- END_CONTENT -->

---
";
        std::fs::write(paths.legacy_chats_dir.join("chat-1.md"), legacy_md).unwrap();

        let logger = crate::logging::AppLogger::from_paths(&paths);
        let settings = SettingsStore::new(paths.settings_path.clone(), logger);
        let store = ConversationStore::from_paths(&paths);

        assert_eq!(store.migrate_legacy_if_needed(&settings).unwrap(), 1);
        assert_eq!(store.migrate_legacy_if_needed(&settings).unwrap(), 0);
        assert_eq!(settings.load().unwrap().global_instructions, "Be brief.");

        let migrated = store.get("chat-1").unwrap().unwrap();
        assert_eq!(migrated.title, "Rust help");
        assert_eq!(migrated.messages.len(), 2);
        assert_eq!(migrated.messages[1].reasoning_text.as_deref(), Some("Let me check."));
        assert_eq!(migrated.messages[1].text, "Hi there!");

        let zip_bytes = store.export_all_zip().unwrap().unwrap();
        assert!(!zip_bytes.is_empty());
    }

    #[test]
    fn blake3_attachment_store_deduplicates_and_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::from_roots(dir.path().join("cache"), dir.path().join("data"), None);
        paths.ensure_directories().unwrap();
        let store = ConversationStore::from_paths(&paths);
        let h1 = store.store_attachment(b"hello attachment").unwrap();
        let h2 = store.store_attachment(b"hello attachment").unwrap();
        assert_eq!(h1, h2);
        assert_eq!(store.load_attachment(&h1).unwrap(), b"hello attachment");
    }
}
