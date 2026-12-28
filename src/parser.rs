use std::collections::BTreeSet;
use std::path::Path;
use std::sync::LazyLock;

use gray_matter::Matter;
use gray_matter::engine::YAML;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Non-markdown attachment extensions to skip when extracting note wikilinks.
const ATTACHMENT_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "ico", "pdf", "mp3", "wav", "ogg", "m4a",
    "mp4", "webm", "mov", "avi", "zip", "tar", "gz", "csv", "xlsx",
];

static HEADING_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(#{1,6})\s+(.+?)\s*#*\s*$").expect("valid heading regex"));

static WIKILINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[\[([^\[\]\r\n]+)\]\]").expect("valid wikilink regex"));

static INLINE_CODE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"`+[^`]*`+").expect("valid inline code regex"));

static INLINE_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    // Matches inline Obsidian tags preceded by start-of-line or whitespace/opening delimiter.
    // Group 1 captures the tag body without '#'.
    Regex::new(r"(?:^|[\s(\[{])#([A-Za-z0-9_\-/]+)").expect("valid inline tag regex")
});

static FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(`{3,}|~{3,})").expect("valid code fence regex"));

static TASK_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\s*(?:[-*+]|\d+[.)])\s+\[)([ xX])(\]\s+)(.+)$")
        .expect("valid markdown task regex")
});

static TASK_DUE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"📅\s*(\d{4}-\d{2}-\d{2})").expect("valid due regex"));

static TASK_SCHEDULED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"⏳\s*(\d{4}-\d{2}-\d{2})").expect("valid scheduled regex"));

static TASK_START_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"🛫\s*(\d{4}-\d{2}-\d{2})").expect("valid start regex"));

static TASK_DONE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"✅\s*(\d{4}-\d{2}-\d{2})").expect("valid done regex"));

/// Map Obsidian Tasks-plugin priority emoji to a name.
fn detect_task_priority(text: &str) -> Option<String> {
    [
        ("🔺", "highest"),
        ("⏫", "high"),
        ("🔼", "medium"),
        ("🔽", "low"),
        ("⏬", "lowest"),
    ]
    .iter()
    .find(|(emoji, _)| text.contains(emoji))
    .map(|(_, name)| (*name).to_string())
}

/// Extract Obsidian Tasks-plugin recurrence rule (`🔁 every week`, `🔁 every 2 days when done`, etc.).
fn extract_task_recurrence(text: &str) -> Option<String> {
    let (_, after) = text.split_once('🔁')?;
    let trimmed = after.trim_start();
    if trimmed.is_empty() {
        return None;
    }

    const STOP_EMOJIS: &[&str] = &[
        "📅", "⏳", "🛫", "➕", "✅", "❌", "🔺", "⏫", "🔼", "🔽", "⏬", "🆔", "⛔", "🏁",
    ];

    let mut end = trimmed.len();
    for emoji in STOP_EMOJIS {
        if let Some(pos) = trimmed.find(emoji) {
            if pos < end {
                end = pos;
            }
        }
    }

    // Also stop before an inline `#tag` preceded by whitespace
    let slice = &trimmed[..end];
    if let Some(pos) = slice.find(" #") {
        end = pos;
    } else if slice.starts_with('#') {
        end = 0;
    }

    let rule = trimmed[..end].trim();
    if rule.is_empty() {
        None
    } else {
        Some(rule.to_string())
    }
}

/// Structured Markdown heading metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Heading {
    pub level: u8,
    pub text: String,
    pub line: usize,
}

/// Extracted Obsidian wikilink (`[[target_note]]`, `[[target_note|alias]]`, `[[target_note#heading]]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WikiLink {
    pub target_note: String,
    pub raw_link: String,
}

/// Extracted Markdown task / checkbox item (`- [ ]` or `- [x]`) outside fenced code blocks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedTask {
    /// 1-based line number in the raw Markdown file (including YAML frontmatter).
    pub line: usize,
    pub completed: bool,
    pub text: String,
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    /// Due date (`📅 YYYY-MM-DD`, Obsidian Tasks plugin format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub due: Option<String>,
    /// `highest` | `high` | `medium` | `low` | `lowest` (from 🔺⏫🔼🔽⏬).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    /// Recurrence rule (`🔁 every week`, Obsidian Tasks plugin format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrence: Option<String>,
    /// Scheduled date (`⏳ YYYY-MM-DD`, Obsidian Tasks plugin format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduled: Option<String>,
    /// Start date (`🛫 YYYY-MM-DD`, Obsidian Tasks plugin format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_date: Option<String>,
    /// Completion date (`✅ YYYY-MM-DD`, Obsidian Tasks plugin format).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_date: Option<String>,
}

/// Complete parsed representation of a single Obsidian Markdown note.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ParsedNote {
    pub title: String,
    pub frontmatter: Value,
    pub frontmatter_json: String,
    pub aliases: Vec<String>,
    pub headings: Vec<Heading>,
    pub headings_json: String,
    pub links: Vec<WikiLink>,
    pub tags: Vec<String>,
    pub tasks: Vec<ParsedTask>,
    pub content: String,
    pub content_hash: String,
}

/// Compute hex-encoded SHA-256 hash of raw file contents.
pub fn compute_content_hash(raw: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Parse raw Markdown content (including optional YAML frontmatter) for a vault-relative note path.
pub fn parse_note(rel_path: &str, raw: &str) -> ParsedNote {
    let content_hash = compute_content_hash(raw);
    let normalized_raw = raw.replace("\r\n", "\n");

    let (frontmatter, body) = split_frontmatter(&normalized_raw);
    let fm_line_offset = if body.is_empty() {
        0
    } else {
        normalized_raw
            .rfind(body.as_str())
            .map(|pos| normalized_raw[..pos].bytes().filter(|&b| b == b'\n').count())
            .unwrap_or(0)
    };
    let frontmatter_json =
        serde_json::to_string(&frontmatter).unwrap_or_else(|_| "{}".to_string());

    let mut tag_set = BTreeSet::new();
    extract_frontmatter_tags(&frontmatter, &mut tag_set);
    let aliases = extract_frontmatter_aliases(&frontmatter);

    let mut headings = Vec::new();
    let mut links = Vec::new();
    let mut tasks = Vec::new();

    let mut active_fence: Option<(char, usize)> = None;
    let mut current_heading: Option<String> = None;

    for (idx, line) in body.lines().enumerate() {
        let line_num = idx + 1;
        let file_line_num = fm_line_offset + line_num;

        if update_fence_state(line, &mut active_fence) {
            continue;
        }
        if active_fence.is_some() {
            continue;
        }

        // Extract Markdown headings (# to ######)
        if let Some(caps) = HEADING_RE.captures(line) {
            let level = caps[1].len() as u8;
            let text = caps[2].trim().to_string();
            if !text.is_empty() {
                current_heading = Some(text.clone());
                headings.push(Heading {
                    level,
                    text,
                    line: line_num,
                });
            }
        }

        // Strip inline backtick code spans before scanning for wikilinks and inline #tags
        let cleaned_line = INLINE_CODE_RE.replace_all(line, " ");

        // Extract Markdown checkbox tasks (`- [ ]` / `- [x]`)
        if let Some((_prefix, completed, _sep, raw_task_text)) = match_task_line(line) {
            let cleaned_task = INLINE_CODE_RE.replace_all(&raw_task_text, " ");
            let mut task_tag_set = BTreeSet::new();
            for caps in INLINE_TAG_RE.captures_iter(&cleaned_task) {
                if let Some(tag) = normalize_tag(&caps[1]) {
                    task_tag_set.insert(tag);
                }
            }
            tasks.push(ParsedTask {
                line: file_line_num,
                completed,
                text: raw_task_text.trim().to_string(),
                tags: task_tag_set.into_iter().collect(),
                heading: current_heading.clone(),
                due: TASK_DUE_RE.captures(&raw_task_text).map(|c| c[1].to_string()),
                priority: detect_task_priority(&raw_task_text),
                recurrence: extract_task_recurrence(&raw_task_text),
                scheduled: TASK_SCHEDULED_RE
                    .captures(&raw_task_text)
                    .map(|c| c[1].to_string()),
                start_date: TASK_START_RE
                    .captures(&raw_task_text)
                    .map(|c| c[1].to_string()),
                done_date: TASK_DONE_RE
                    .captures(&raw_task_text)
                    .map(|c| c[1].to_string()),
            });
        }

        // Extract [[wikilinks]]
        for caps in WIKILINK_RE.captures_iter(&cleaned_line) {
            let raw_link = caps[0].to_string();
            let inner = &caps[1];
            if let Some(target_note) = normalize_wikilink_target(inner) {
                links.push(WikiLink {
                    target_note,
                    raw_link,
                });
            }
        }

        // Extract inline #tags
        for caps in INLINE_TAG_RE.captures_iter(&cleaned_line) {
            if let Some(tag) = normalize_tag(&caps[1]) {
                tag_set.insert(tag);
            }
        }
    }

    let title = determine_title(rel_path, &frontmatter, &headings);
    let headings_json = serde_json::to_string(&headings).unwrap_or_else(|_| "[]".to_string());
    let tags: Vec<String> = tag_set.into_iter().collect();

    ParsedNote {
        title,
        frontmatter,
        frontmatter_json,
        aliases,
        headings,
        headings_json,
        links,
        tags,
        tasks,
        content: body,
        content_hash,
    }
}

/// Locate the 0-based line range `(heading_line_idx, section_end_line_idx, heading_level)`
/// of a target heading inside Markdown `content`, ignoring headings inside fenced code blocks.
pub fn find_section_line_range(content: &str, target_heading: &str) -> Option<(usize, usize, u8)> {
    let query = target_heading.trim().trim_start_matches('#').trim();
    if query.is_empty() {
        return None;
    }

    let explicit_hashes = target_heading
        .trim()
        .chars()
        .take_while(|&c| c == '#')
        .count();
    let explicit_level = if (1..=6).contains(&explicit_hashes) {
        Some(explicit_hashes as u8)
    } else {
        None
    };

    let lines: Vec<&str> = content.lines().collect();

    struct LineHeading {
        line_idx: usize,
        level: u8,
        text: String,
    }

    let mut found_headings = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;

    for (idx, line) in lines.iter().enumerate() {
        if is_code_fence_toggle(line, &mut active_fence) {
            continue;
        }
        if active_fence.is_some() {
            continue;
        }
        if let Some((level, text)) = match_heading_line(line) {
            found_headings.push(LineHeading {
                line_idx: idx,
                level,
                text,
            });
        }
    }

    let matched_pos = found_headings
        .iter()
        .position(|h| explicit_level.is_none_or(|lvl| h.level == lvl) && h.text == query)
        .or_else(|| {
            found_headings.iter().position(|h| {
                explicit_level.is_none_or(|lvl| h.level == lvl)
                    && h.text.eq_ignore_ascii_case(query)
            })
        })?;

    let start_heading = &found_headings[matched_pos];
    let start_line = start_heading.line_idx;
    let end_line = found_headings[matched_pos + 1..]
        .iter()
        .find(|h| h.level <= start_heading.level)
        .map(|h| h.line_idx)
        .unwrap_or(lines.len());

    Some((start_line, end_line, start_heading.level))
}

/// Extract a specific heading section from Markdown body content.
///
/// Matches `target_heading` against heading text (with or without leading `#` characters,
/// exact match preferred, falling back to case-insensitive match).
/// Returns the matched heading line plus all subsequent lines until the next heading of
/// the same or higher level (`level <= matched_level`), ignoring headings inside fenced code blocks.
pub fn extract_section(content: &str, target_heading: &str) -> Option<String> {
    let (start_line, end_line, _level) = find_section_line_range(content, target_heading)?;
    let lines: Vec<&str> = content.lines().collect();
    let section = lines[start_line..end_line].join("\n");
    Some(section.trim_end().to_string())
}

/// Split raw Markdown into `(parsed_frontmatter_json_object, body_without_frontmatter, had_frontmatter)`.
pub fn split_frontmatter_detailed(raw: &str) -> (Value, String, bool) {
    let normalized = raw.replace("\r\n", "\n");
    let has_closed_frontmatter = normalized
        .strip_prefix("---\n")
        .and_then(|rest| {
            rest.lines()
                .position(|line| line.trim_end() == "---" || line.trim_end() == "...")
        })
        .is_some();

    if !has_closed_frontmatter {
        return (Value::Object(serde_json::Map::new()), normalized, false);
    }

    let matter = Matter::<YAML>::new();
    match matter.parse::<Value>(&normalized) {
        Ok(parsed) => {
            let fm = match parsed.data {
                Some(Value::Object(map)) => Value::Object(map),
                Some(other) if !other.is_null() => other,
                _ => Value::Object(serde_json::Map::new()),
            };
            (fm, parsed.content, true)
        }
        Err(err) => {
            tracing::warn!("Malformed YAML frontmatter, indexing body as raw text: {err}");
            (Value::Object(serde_json::Map::new()), normalized, false)
        }
    }
}

/// Split YAML frontmatter and Markdown body using `gray_matter`, gracefully falling back
/// if a note contains malformed YAML or an unclosed `---` divider.
fn split_frontmatter(raw: &str) -> (Value, String) {
    let (fm, body, _) = split_frontmatter_detailed(raw);
    (fm, body)
}

/// Match a Markdown checkbox task line (`- [ ] text`, `* [x] text`, `1. [X] text`),
/// returning `(prefix_up_to_bracket, is_completed, closing_bracket_and_spaces, raw_text)`.
pub fn match_task_line(line: &str) -> Option<(String, bool, String, String)> {
    let caps = TASK_LINE_RE.captures(line)?;
    let prefix = caps[1].to_string();
    let completed = !caps[2].trim().is_empty();
    let sep = caps[3].to_string();
    let text = caps[4].trim_end().to_string();
    if text.trim().is_empty() {
        None
    } else {
        Some((prefix, completed, sep, text))
    }
}

/// Parse the inner target of an Obsidian transclusion `![[Target#Heading|Alias]]` or `![[#LocalHeading]]`.
/// Returns `Some((optional_target_note, optional_heading))` for Markdown note embeds,
/// or `None` for non-markdown attachments (`![[diagram.png]]`, `![[doc.pdf]]`).
pub fn parse_embed_inner(inner: &str) -> Option<(Option<String>, Option<String>)> {
    let before_pipe = inner
        .split('|')
        .next()
        .unwrap_or("")
        .trim()
        .trim_end_matches('\\')
        .trim();
    if before_pipe.is_empty() {
        return None;
    }

    if let Some(local_anchor) = before_pipe.strip_prefix('#') {
        let heading = local_anchor.split('^').next().unwrap_or("").trim();
        if heading.is_empty() {
            return None;
        }
        return Some((None, Some(heading.to_string())));
    }

    let target_note = normalize_wikilink_target(inner)?;
    let heading = before_pipe
        .split_once('#')
        .map(|(_, anchor)| anchor.split('^').next().unwrap_or("").trim().to_string())
        .filter(|h| !h.is_empty());

    Some((Some(target_note), heading))
}

/// Match an ATX Markdown heading line (`#` to `######`), returning `(level, trimmed_text)`.
pub fn match_heading_line(line: &str) -> Option<(u8, String)> {
    let caps = HEADING_RE.captures(line)?;
    let level = caps[1].len() as u8;
    let text = caps[2].trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some((level, text))
    }
}

/// Track fenced code blocks (``` or ~~~) according to CommonMark rules.
/// Returns `true` if `line` itself is an opening or closing fence line.
pub fn is_code_fence_toggle(line: &str, active_fence: &mut Option<(char, usize)>) -> bool {
    update_fence_state(line, active_fence)
}

/// Track fenced code blocks (``` or ~~~) according to CommonMark rules.
/// Returns `true` if `line` itself is an opening or closing fence line.
fn update_fence_state(line: &str, active_fence: &mut Option<(char, usize)>) -> bool {
    let Some(caps) = FENCE_RE.captures(line) else {
        return false;
    };
    let fence_str = &caps[1];
    let fence_char = fence_str.chars().next().unwrap_or('`');
    let fence_len = fence_str.len();

    match *active_fence {
        None => {
            *active_fence = Some((fence_char, fence_len));
            true
        }
        Some((open_char, open_len)) => {
            // Closing fence must use same character, at least `open_len` chars, and no info string
            let rest = line.trim_start()[fence_len..].trim();
            if fence_char == open_char && fence_len >= open_len && rest.is_empty() {
                *active_fence = None;
                true
            } else {
                false
            }
        }
    }
}

/// Normalize an inner wikilink string (`"Note|Alias"`, `"Note#Heading"`, `"Note#Heading|Alias"`)
/// into the target note identifier without alias, heading anchor, or `.md` suffix.
pub fn normalize_wikilink_target(inner: &str) -> Option<String> {
    // Strip `|Alias` first, then `#Heading` (or `^block-id`).
    let without_alias = inner.split('|').next().unwrap_or("").trim();
    // In Obsidian, escaped pipe `\|` inside tables: `[[Note\|Alias]]` leaves trailing `\`
    let without_alias = without_alias.trim_end_matches('\\').trim();
    let without_heading = without_alias.split('#').next().unwrap_or("").trim();
    let without_block = without_heading.split('^').next().unwrap_or("").trim();

    if without_block.is_empty() {
        // Self-heading or self-block link like `[[#Section]]`
        return None;
    }

    let normalized_slashes = without_block.replace('\\', "/");
    let trimmed = normalized_slashes.trim_matches('/').trim();
    if trimmed.is_empty() {
        return None;
    }

    // Check if target is a non-markdown attachment (e.g., `image.png`, `doc.pdf`)
    if let Some(ext) = Path::new(trimmed).extension().and_then(|e| e.to_str()) {
        if ATTACHMENT_EXTENSIONS
            .iter()
            .any(|&att| ext.eq_ignore_ascii_case(att))
        {
            return None;
        }
    }

    // Strip optional `.md` extension if explicitly included in the wikilink
    let cleaned = if trimmed.len() > 3 && trimmed[trimmed.len() - 3..].eq_ignore_ascii_case(".md") {
        &trimmed[..trimmed.len() - 3]
    } else {
        trimmed
    };

    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

/// Normalize a raw tag token: strip leading `#`, lowercase, trim trailing punctuation/slashes,
/// and reject pure numeric tokens (e.g. `#123` is not a valid Obsidian tag).
pub fn normalize_tag(raw_tag: &str) -> Option<String> {
    let trimmed = raw_tag
        .trim()
        .trim_start_matches('#')
        .trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }

    // Validate characters and ensure at least one non-digit character (Obsidian rule).
    let mut has_non_digit = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '/' || !ch.is_ascii() {
            if !ch.is_ascii_digit() {
                has_non_digit = true;
            }
        } else {
            return None;
        }
    }

    if !has_non_digit {
        return None;
    }

    Some(trimmed.to_lowercase())
}

fn extract_frontmatter_tags(frontmatter: &Value, out: &mut BTreeSet<String>) {
    let Some(obj) = frontmatter.as_object() else {
        return;
    };

    for key in ["tags", "tag"] {
        let Some(val) = obj.get(key) else {
            continue;
        };
        match val {
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str() {
                        for token in s.split(|c: char| c == ',' || c.is_whitespace()) {
                            if let Some(tag) = normalize_tag(token) {
                                out.insert(tag);
                            }
                        }
                    }
                }
            }
            Value::String(s) => {
                for token in s.split(|c: char| c == ',' || c.is_whitespace()) {
                    if let Some(tag) = normalize_tag(token) {
                        out.insert(tag);
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_frontmatter_aliases(frontmatter: &Value) -> Vec<String> {
    let mut aliases = Vec::new();
    let Some(obj) = frontmatter.as_object() else {
        return aliases;
    };

    for key in ["aliases", "alias"] {
        let Some(val) = obj.get(key) else {
            continue;
        };
        match val {
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str() {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() && !aliases.iter().any(|a| a == trimmed) {
                            aliases.push(trimmed.to_string());
                        }
                    }
                }
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if !trimmed.is_empty() && !aliases.iter().any(|a| a == trimmed) {
                    aliases.push(trimmed.to_string());
                }
            }
            _ => {}
        }
    }
    aliases
}

fn determine_title(rel_path: &str, frontmatter: &Value, headings: &[Heading]) -> String {
    if let Some(fm_title) = frontmatter
        .as_object()
        .and_then(|o| o.get("title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return fm_title.to_string();
    }

    if let Some(h1) = headings.iter().find(|h| h.level == 1) {
        return h1.text.clone();
    }

    Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wikilink_variants_aliases_and_anchors() {
        let md = r#"
Here is a plain [[Target Note]] and an aliased [[Second Note|Custom Alias]].
We also link to a section [[Third Note#Deep Dive]] and [[Fourth Note#Overview|Overview Alias]].
Subfolder link: [[Projects/Rust MCP.md#Setup|MCP Setup]] and table pipe [[Table Note\|Escaped]].
Self-anchor [[#Local Section]] and image ![[diagram.png]] should be ignored.
Inline code `[[Ignored Code Link]]` and fenced blocks are skipped:
```markdown
[[Fenced Link]]
```
"#;

        let parsed = parse_note("notes/index.md", md);
        let targets: Vec<&str> = parsed.links.iter().map(|l| l.target_note.as_str()).collect();
        assert_eq!(
            targets,
            vec![
                "Target Note",
                "Second Note",
                "Third Note",
                "Fourth Note",
                "Projects/Rust MCP",
                "Table Note",
            ]
        );
        assert_eq!(parsed.links[1].raw_link, "[[Second Note|Custom Alias]]");
        assert_eq!(parsed.links[2].raw_link, "[[Third Note#Deep Dive]]");
    }

    #[test]
    fn test_frontmatter_tags_aliases_and_inline_tags_ignoring_code_blocks() {
        let md = r##"---
title: Rust MCP Architecture
tags:
  - Rust
  - "#AI/MCP"
aliases:
  - MCP KB
  - Obsidian Server
---
# Overview

Building with #tokio and #sqlite/fts5! Duplicate #rust and numeric #123 or URL https://example.com#anchor are handled.
Inline code `#not_a_tag` is ignored.

```rust
// #comment_tag_ignored
#derive_not_a_tag
```

~~~bash
# shell comment, not a heading or #bash_tag
~~~
"##;

        let parsed = parse_note("projects/mcp.md", md);
        assert_eq!(parsed.title, "Rust MCP Architecture");
        assert_eq!(parsed.aliases, vec!["MCP KB", "Obsidian Server"]);
        assert_eq!(parsed.tags, vec!["ai/mcp", "rust", "sqlite/fts5", "tokio"]);
        assert_eq!(
            parsed.headings,
            vec![Heading {
                level: 1,
                text: "Overview".to_string(),
                line: 1
            }]
        );
    }

    #[test]
    fn test_section_extraction_hierarchy_and_fences() {
        let md = r#"# Document Title

Intro paragraph.

## Architecture

Core design details.

```bash
# Not a real heading inside code fence!
echo "hello"
```

### Database Schema

SQLite FTS5 tables and indexes.

## Performance

Benchmarks and latency numbers.
"#;

        // Extracting H2 "Architecture" should include H3 "Database Schema" and code block,
        // stopping right before sibling H2 "Performance".
        let arch = extract_section(md, "Architecture").expect("should find Architecture");
        assert!(arch.starts_with("## Architecture"));
        assert!(arch.contains("# Not a real heading inside code fence!"));
        assert!(arch.contains("### Database Schema"));
        assert!(arch.contains("SQLite FTS5 tables and indexes."));
        assert!(!arch.contains("## Performance"));

        // Extracting H3 "Database Schema" (case-insensitive & with '#' prefix) stops at H2 "Performance".
        let db_sec = extract_section(md, "### database schema").expect("should find H3");
        assert_eq!(
            db_sec,
            "### Database Schema\n\nSQLite FTS5 tables and indexes."
        );

        // Missing heading returns None
        assert!(extract_section(md, "Nonexistent Section").is_none());
    }

    #[test]
    fn test_task_plugin_due_priority_and_recurrence() {
        let parsed = parse_note(
            "t.md",
            "- [ ] Ship ⏫ 🔁 every week on Friday ⏳ 2026-12-29 🛫 2026-12-28 📅 2026-12-31 #ops\n\
             - [x] Daily backup 🔁 every day when done ✅ 2026-12-28\n\
             - [ ] Plain\n\
             - [ ] Later 🔽\n",
        );
        assert_eq!(parsed.tasks[0].due.as_deref(), Some("2026-12-31"));
        assert_eq!(parsed.tasks[0].priority.as_deref(), Some("high"));
        assert_eq!(
            parsed.tasks[0].recurrence.as_deref(),
            Some("every week on Friday")
        );
        assert_eq!(parsed.tasks[0].scheduled.as_deref(), Some("2026-12-29"));
        assert_eq!(parsed.tasks[0].start_date.as_deref(), Some("2026-12-28"));
        assert_eq!(parsed.tasks[0].done_date, None);

        assert_eq!(
            parsed.tasks[1].recurrence.as_deref(),
            Some("every day when done")
        );
        assert_eq!(parsed.tasks[1].done_date.as_deref(), Some("2026-12-28"));

        assert_eq!(parsed.tasks[2].due, None);
        assert_eq!(parsed.tasks[2].recurrence, None);
        assert_eq!(parsed.tasks[3].priority.as_deref(), Some("low"));
    }

    #[test]
    fn test_task_extraction_line_numbers_headings_and_fences() {
        let md = r#"---
title: Sprint Plan
tags: [sprint]
---
# Roadmap

- [ ] Design schema v2 #backend
- [x] Ship hybrid search #ai/rag

```markdown
- [ ] Fake task inside fenced block #ignored
```

## Polish
  * [X] Write docs
"#;
        let parsed = parse_note("Projects/Sprint.md", md);
        assert_eq!(parsed.tasks.len(), 3);
        assert_eq!(parsed.tasks[0].line, 7);
        assert!(!parsed.tasks[0].completed);
        assert_eq!(parsed.tasks[0].text, "Design schema v2 #backend");
        assert_eq!(parsed.tasks[0].tags, vec!["backend"]);
        assert_eq!(parsed.tasks[0].heading.as_deref(), Some("Roadmap"));

        assert_eq!(parsed.tasks[1].line, 8);
        assert!(parsed.tasks[1].completed);
        assert_eq!(parsed.tasks[1].tags, vec!["ai/rag"]);

        assert_eq!(parsed.tasks[2].line, 15);
        assert!(parsed.tasks[2].completed);
        assert_eq!(parsed.tasks[2].text, "Write docs");
        assert_eq!(parsed.tasks[2].heading.as_deref(), Some("Polish"));
    }
}
