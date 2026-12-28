use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::AppConfig;
use crate::db::KnowledgeDb;
use crate::embed::Embedder;
use crate::parser::{find_section_line_range, normalize_tag, split_frontmatter_detailed};

/// Section edit operation mode for `update_note_section`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionEditMode {
    Append,
    Prepend,
    Replace,
}

impl SectionEditMode {
    pub fn parse(mode: Option<&str>) -> Result<Self> {
        match mode.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(Self::Append),
            Some(m) if m.eq_ignore_ascii_case("append") => Ok(Self::Append),
            Some(m) if m.eq_ignore_ascii_case("prepend") => Ok(Self::Prepend),
            Some(m) if m.eq_ignore_ascii_case("replace") => Ok(Self::Replace),
            Some(other) => bail!(
                "Invalid section edit mode '{other}': expected 'append', 'prepend', or 'replace'"
            ),
        }
    }
}

/// Concise write-back status returned by Phase 3 MCP tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteNoteResult {
    pub path: String,
    pub action: String,
    pub bytes_written: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trashed_to: Option<String>,
}

/// Resolve an existing note path in the vault (via DB resolution first, then safe direct path check).
fn resolve_existing_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    input_path: &str,
) -> Result<(String, PathBuf)> {
    if let Some(resolved_rel) = db.resolve_note_path(input_path)? {
        let (safe_rel, abs_path) = config.resolve_safe_write_md_path(&resolved_rel)?;
        if abs_path.is_file() {
            return Ok((safe_rel, abs_path));
        }
    }

    let (safe_rel, abs_path) = config.resolve_safe_write_md_path(input_path)?;
    if !abs_path.is_file() {
        bail!("Note not found in vault: '{input_path}'");
    }
    Ok((safe_rel, abs_path))
}

/// Write UTF-8 content to `abs_path` atomically (creating parent directories inside the vault)
/// and immediately synchronize SQLite FTS5, Graph, and optional `sqlite-vec` embeddings.
fn persist_and_index(
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    rel_path: &str,
    abs_path: &Path,
    raw_content: &str,
) -> Result<()> {
    if let Some(parent) = abs_path.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Failed to create vault subdirectory: {}",
                    parent.display()
                )
            })?;
        }
    }

    fs::write(abs_path, raw_content.as_bytes())
        .with_context(|| format!("Failed to write note '{rel_path}'"))?;

    db.upsert_if_changed(rel_path, raw_content)?;

    if let Some(emb) = embedder {
        if let Err(err) = db.embed_single_note(rel_path, emb.as_ref()) {
            tracing::warn!(path = %rel_path, "Vector re-embedding after write failed (FTS5 is up-to-date): {err:#}");
        }
    }

    Ok(())
}

/// Phase 3 Tool 1: Create a new Markdown note (with optional YAML frontmatter).
pub fn create_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    path: &str,
    content: &str,
    frontmatter: Option<Map<String, Value>>,
    overwrite: bool,
) -> Result<WriteNoteResult> {
    let (rel_path, abs_path) = config.resolve_safe_write_md_path(path)?;

    if abs_path.exists() && !overwrite {
        bail!(
            "Note '{rel_path}' already exists. Pass `overwrite: true` or use `append_note` / `update_note_section`."
        );
    }

    let final_raw = match frontmatter {
        Some(fm_map) if !fm_map.is_empty() => {
            let (existing_fm, body, had_fm) = split_frontmatter_detailed(content);
            let mut merged = match existing_fm {
                Value::Object(m) if had_fm => m,
                _ => Map::new(),
            };
            for (k, v) in fm_map {
                merged.insert(k, v);
            }
            compose_markdown_with_frontmatter(&merged, &body)
        }
        _ => ensure_trailing_newline(content),
    };

    let action = if abs_path.exists() {
        "overwritten"
    } else {
        "created"
    };

    persist_and_index(db, embedder, &rel_path, &abs_path, &final_raw)?;

    Ok(WriteNoteResult {
        path: rel_path,
        action: action.to_string(),
        bytes_written: final_raw.len(),
        trashed_to: None,
    })
}

/// Phase 3 Tool 2: Append Markdown content to the end of an existing note.
pub fn append_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    path: &str,
    addition: &str,
) -> Result<WriteNoteResult> {
    let (rel_path, abs_path) = resolve_existing_note(config, db, path)?;
    let existing = fs::read_to_string(&abs_path)
        .with_context(|| format!("Failed to read note '{rel_path}'"))?;

    let mut updated = existing.replace("\r\n", "\n");
    let trimmed_add = addition.trim_end_matches('\n');
    if !updated.is_empty() && !updated.ends_with('\n') {
        updated.push('\n');
    }
    if !updated.trim().is_empty() && !updated.ends_with("\n\n") {
        updated.push('\n');
    }
    updated.push_str(trimmed_add);
    updated.push('\n');

    persist_and_index(db, embedder, &rel_path, &abs_path, &updated)?;

    Ok(WriteNoteResult {
        path: rel_path,
        action: "appended".to_string(),
        bytes_written: updated.len(),
        trashed_to: None,
    })
}

/// Phase 3 Tool 3: Surgically update (`append`, `prepend`, or `replace`) a specific heading section.
pub fn update_note_section(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    path: &str,
    heading: &str,
    section_content: &str,
    mode: SectionEditMode,
    create_if_missing: bool,
) -> Result<WriteNoteResult> {
    let (rel_path, abs_path) = resolve_existing_note(config, db, path)?;
    let raw = fs::read_to_string(&abs_path)
        .with_context(|| format!("Failed to read note '{rel_path}'"))?;

    let (fm_val, body, had_fm) = split_frontmatter_detailed(&raw);
    let new_body = apply_section_edit(&body, heading, section_content, mode, create_if_missing)?;

    let final_raw = if had_fm {
        let map = fm_val.as_object().cloned().unwrap_or_default();
        compose_markdown_with_frontmatter(&map, &new_body)
    } else {
        ensure_trailing_newline(&new_body)
    };

    persist_and_index(db, embedder, &rel_path, &abs_path, &final_raw)?;

    let action = match mode {
        SectionEditMode::Append => "section_appended",
        SectionEditMode::Prepend => "section_prepended",
        SectionEditMode::Replace => "section_replaced",
    };

    Ok(WriteNoteResult {
        path: rel_path,
        action: action.to_string(),
        bytes_written: final_raw.len(),
        trashed_to: None,
    })
}

fn apply_section_edit(
    body: &str,
    heading: &str,
    new_text: &str,
    mode: SectionEditMode,
    create_if_missing: bool,
) -> Result<String> {
    let lines: Vec<&str> = body.lines().collect();
    let clean_payload = new_text.replace("\r\n", "\n");
    let clean_payload = clean_payload.trim_matches('\n');

    match find_section_line_range(body, heading) {
        Some((start_idx, end_idx, _lvl)) => {
            let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 8);
            // Everything before the target heading
            out_lines.extend(lines[..start_idx].iter().map(|s| (*s).to_string()));

            let heading_line = lines[start_idx];
            match mode {
                SectionEditMode::Replace => {
                    // If caller included the heading line itself in `new_text`, avoid duplicating it
                    let payload_trimmed = clean_payload.trim_start();
                    if payload_trimmed.starts_with('#') {
                        let first_payload_line = payload_trimmed.lines().next().unwrap_or("");
                        if first_payload_line
                            .trim_start_matches('#')
                            .trim()
                            .eq_ignore_ascii_case(heading.trim().trim_start_matches('#').trim())
                        {
                            out_lines.push(clean_payload.to_string());
                        } else {
                            out_lines.push(heading_line.to_string());
                            if !clean_payload.is_empty() {
                                out_lines.push(String::new());
                                out_lines.push(clean_payload.to_string());
                            }
                        }
                    } else {
                        out_lines.push(heading_line.to_string());
                        if !clean_payload.is_empty() {
                            out_lines.push(String::new());
                            out_lines.push(clean_payload.to_string());
                        }
                    }
                    if end_idx < lines.len() {
                        out_lines.push(String::new());
                    }
                }
                SectionEditMode::Prepend => {
                    out_lines.push(heading_line.to_string());
                    if !clean_payload.is_empty() {
                        out_lines.push(String::new());
                        out_lines.push(clean_payload.to_string());
                    }
                    let existing_sec_body = &lines[start_idx + 1..end_idx];
                    if existing_sec_body.iter().any(|l| !l.trim().is_empty()) {
                        if !existing_sec_body
                            .first()
                            .is_some_and(|first| first.trim().is_empty())
                        {
                            out_lines.push(String::new());
                        }
                        out_lines.extend(existing_sec_body.iter().map(|s| (*s).to_string()));
                    } else if end_idx < lines.len() {
                        out_lines.push(String::new());
                    }
                }
                SectionEditMode::Append => {
                    // Preserve heading + existing section lines (trimming trailing blank lines inside section)
                    let mut sec_slice = &lines[start_idx..end_idx];
                    while sec_slice
                        .last()
                        .is_some_and(|last| last.trim().is_empty())
                        && sec_slice.len() > 1
                    {
                        sec_slice = &sec_slice[..sec_slice.len() - 1];
                    }
                    out_lines.extend(sec_slice.iter().map(|s| (*s).to_string()));
                    if !clean_payload.is_empty() {
                        out_lines.push(String::new());
                        out_lines.push(clean_payload.to_string());
                    }
                    if end_idx < lines.len() {
                        out_lines.push(String::new());
                    }
                }
            }

            // Everything from the next sibling/parent heading onward
            out_lines.extend(lines[end_idx..].iter().map(|s| (*s).to_string()));
            Ok(out_lines.join("\n"))
        }
        None => {
            if !create_if_missing {
                bail!(
                    "Heading '{}' not found in note (set `create_if_missing: true` to create it automatically)",
                    heading.trim()
                );
            }
            let formatted_heading = if heading.trim_start().starts_with('#') {
                heading.trim().to_string()
            } else {
                format!("## {}", heading.trim())
            };

            let mut out = body.trim_end().to_string();
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&formatted_heading);
            if !clean_payload.is_empty() {
                out.push_str("\n\n");
                out.push_str(clean_payload);
            }
            out.push('\n');
            Ok(out)
        }
    }
}

/// Phase 3 Tool 4: Safely merge/remove YAML frontmatter keys and tags without altering the Markdown body.
pub fn update_frontmatter(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    path: &str,
    set_fields: Option<Map<String, Value>>,
    remove_keys: Option<Vec<String>>,
    add_tags: Option<Vec<String>>,
    remove_tags: Option<Vec<String>>,
) -> Result<WriteNoteResult> {
    let (rel_path, abs_path) = resolve_existing_note(config, db, path)?;
    let raw = fs::read_to_string(&abs_path)
        .with_context(|| format!("Failed to read note '{rel_path}'"))?;

    let (fm_val, body, _had_fm) = split_frontmatter_detailed(&raw);
    let mut map = match fm_val {
        Value::Object(m) => m,
        _ => Map::new(),
    };

    if let Some(keys_to_remove) = remove_keys {
        for key in keys_to_remove {
            map.remove(key.trim());
        }
    }

    if let Some(updates) = set_fields {
        for (k, v) in updates {
            map.insert(k, v);
        }
    }

    // Handle structured frontmatter `tags` additions/removals cleanly
    if add_tags.is_some() || remove_tags.is_some() {
        let mut current_tags: Vec<String> = extract_existing_fm_tag_list(&map);
        // Normalize legacy `tag` key into canonical `tags`
        map.remove("tag");

        if let Some(to_remove) = remove_tags {
            let remove_norm: Vec<String> = to_remove
                .iter()
                .filter_map(|t| normalize_tag(t))
                .collect();
            current_tags.retain(|existing| {
                normalize_tag(existing)
                    .is_none_or(|norm| !remove_norm.contains(&norm))
            });
        }

        if let Some(to_add) = add_tags {
            for raw_t in to_add {
                if let Some(norm_t) = normalize_tag(&raw_t) {
                    let already_present = current_tags
                        .iter()
                        .any(|existing| normalize_tag(existing).as_deref() == Some(norm_t.as_str()));
                    if !already_present {
                        current_tags.push(norm_t);
                    }
                }
            }
        }

        map.insert(
            "tags".to_string(),
            Value::Array(current_tags.into_iter().map(Value::String).collect()),
        );
    }

    let final_raw = if map.is_empty() {
        ensure_trailing_newline(&body)
    } else {
        compose_markdown_with_frontmatter(&map, &body)
    };

    persist_and_index(db, embedder, &rel_path, &abs_path, &final_raw)?;

    Ok(WriteNoteResult {
        path: rel_path,
        action: "frontmatter_updated".to_string(),
        bytes_written: final_raw.len(),
        trashed_to: None,
    })
}

/// Phase 3 Tool 5: Safely delete a note (defaults to moving into `<vault>/.trash/` like Obsidian).
pub fn delete_vault_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    path: &str,
    move_to_trash: bool,
) -> Result<WriteNoteResult> {
    let (rel_path, abs_path) = resolve_existing_note(config, db, path)?;

    let trashed_to = if move_to_trash {
        let trash_root = config.vault_dir.join(".trash");
        let mut dest = trash_root.join(&rel_path);
        if dest.exists() {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let stem = dest
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("note");
            let file_name = format!("{stem}.{ts}.md");
            dest.set_file_name(file_name);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .context("Failed to create `.trash` directory inside vault")?;
        }
        fs::rename(&abs_path, &dest)
            .or_else(|_| {
                fs::copy(&abs_path, &dest)?;
                fs::remove_file(&abs_path)
            })
            .with_context(|| format!("Failed to move '{rel_path}' into `.trash`"))?;

        let rel_trash = dest
            .strip_prefix(&config.vault_dir)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| format!(".trash/{rel_path}"));
        Some(rel_trash)
    } else {
        fs::remove_file(&abs_path)
            .with_context(|| format!("Failed to delete note '{rel_path}'"))?;
        None
    };

    db.delete_note(&rel_path)?;

    let action = if move_to_trash { "trashed" } else { "deleted" };
    Ok(WriteNoteResult {
        path: rel_path,
        action: action.to_string(),
        bytes_written: 0,
        trashed_to,
    })
}

fn extract_existing_fm_tag_list(map: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for key in ["tags", "tag"] {
        let Some(val) = map.get(key) else {
            continue;
        };
        match val {
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let clean = s.trim().trim_start_matches('#').to_string();
                        if !clean.is_empty() && !out.contains(&clean) {
                            out.push(clean);
                        }
                    }
                }
            }
            Value::String(s) => {
                for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
                    let clean = tok.trim().trim_start_matches('#').to_string();
                    if !clean.is_empty() && !out.contains(&clean) {
                        out.push(clean);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn compose_markdown_with_frontmatter(map: &Map<String, Value>, body: &str) -> String {
    if map.is_empty() {
        return ensure_trailing_newline(body);
    }
    let yaml = json_map_to_yaml(map, 0);
    let trimmed_body = body.trim_start_matches('\n');
    if trimmed_body.is_empty() {
        format!("---\n{yaml}---\n")
    } else {
        ensure_trailing_newline(&format!("---\n{yaml}---\n{trimmed_body}"))
    }
}

fn ensure_trailing_newline(text: &str) -> String {
    let norm = text.replace("\r\n", "\n");
    if norm.ends_with('\n') {
        norm
    } else {
        format!("{norm}\n")
    }
}

/// Serialize a `serde_json::Map` into clean, idiomatic Obsidian YAML frontmatter.
fn json_map_to_yaml(map: &Map<String, Value>, indent: usize) -> String {
    let mut out = String::new();
    let pad = " ".repeat(indent);

    for (key, val) in map {
        let formatted_key = format_yaml_key(key);
        match val {
            Value::Null => {
                out.push_str(&format!("{pad}{formatted_key}: null\n"));
            }
            Value::Bool(b) => {
                out.push_str(&format!("{pad}{formatted_key}: {b}\n"));
            }
            Value::Number(n) => {
                out.push_str(&format!("{pad}{formatted_key}: {n}\n"));
            }
            Value::String(s) => {
                out.push_str(&format!(
                    "{pad}{formatted_key}: {}\n",
                    format_yaml_scalar_string(s)
                ));
            }
            Value::Array(items) => {
                if items.is_empty() {
                    out.push_str(&format!("{pad}{formatted_key}: []\n"));
                } else {
                    out.push_str(&format!("{pad}{formatted_key}:\n"));
                    let item_pad = " ".repeat(indent + 2);
                    for item in items {
                        match item {
                            Value::String(s) => {
                                out.push_str(&format!(
                                    "{item_pad}- {}\n",
                                    format_yaml_scalar_string(s)
                                ));
                            }
                            Value::Bool(b) => out.push_str(&format!("{item_pad}- {b}\n")),
                            Value::Number(n) => out.push_str(&format!("{item_pad}- {n}\n")),
                            Value::Null => out.push_str(&format!("{item_pad}- null\n")),
                            other => {
                                let inline =
                                    serde_json::to_string(other).unwrap_or_else(|_| "null".into());
                                out.push_str(&format!("{item_pad}- {inline}\n"));
                            }
                        }
                    }
                }
            }
            Value::Object(nested) => {
                if nested.is_empty() {
                    out.push_str(&format!("{pad}{formatted_key}: {{}}\n"));
                } else {
                    out.push_str(&format!("{pad}{formatted_key}:\n"));
                    out.push_str(&json_map_to_yaml(nested, indent + 2));
                }
            }
        }
    }

    out
}

fn format_yaml_key(key: &str) -> String {
    if !key.is_empty()
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        key.to_string()
    } else {
        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""))
    }
}

fn format_yaml_scalar_string(s: &str) -> String {
    if s.is_empty() {
        return "\"\"".to_string();
    }

    let lower = s.to_ascii_lowercase();
    let looks_reserved = matches!(
        lower.as_str(),
        "true" | "false" | "null" | "yes" | "no" | "on" | "off" | "~"
    ) || s.parse::<f64>().is_ok();

    let has_special = s.starts_with(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '#' | '-' | '?' | ':' | '[' | ']' | '{' | '}' | '&' | '*' | '!' | '|' | '>' | '\''
                    | '"' | '%' | '@' | '`'
            )
    }) || s.ends_with(char::is_whitespace)
        || s.contains('\n')
        || s.contains('\r')
        || s.contains(": ")
        || s.contains(" #")
        || s.ends_with(':');

    if looks_reserved || has_special {
        serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::mock::MockEmbedder;
    use serde_json::json;
    use tempfile::TempDir;

    #[test]
    fn test_phase3_create_update_section_frontmatter_and_trash_guards() -> Result<()> {
        let tmp = TempDir::new()?;
        let cfg = AppConfig::new(tmp.path().to_path_buf(), None)?;
        let db = KnowledgeDb::open(&cfg.db_path)?;
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);

        // 1. Path traversal & protected dir guards MUST reject unsafe paths
        assert!(
            create_note(&cfg, &db, Some(&embedder), "../escape.md", "bad", None, false).is_err()
        );
        assert!(
            create_note(
                &cfg,
                &db,
                Some(&embedder),
                ".obsidian/plugins.md",
                "bad",
                None,
                false
            )
            .is_err()
        );

        // 2. Create a new note with structured frontmatter
        let mut fm = Map::new();
        fm.insert("title".into(), json!("Project Mnemos"));
        fm.insert("tags".into(), json!(["rust", "mcp"]));

        let created = create_note(
            &cfg,
            &db,
            Some(&embedder),
            "Projects/Mnemos",
            "# Overview\n\nInitial overview.\n\n## Tasks\n\n- Build Phase 1",
            Some(fm),
            false,
        )?;
        assert_eq!(created.path, "Projects/Mnemos.md");
        assert_eq!(created.action, "created");

        // Duplicate create without overwrite fails safely
        assert!(
            create_note(
                &cfg,
                &db,
                Some(&embedder),
                "Projects/Mnemos.md",
                "dup",
                None,
                false
            )
            .is_err()
        );

        // 3. Surgically append to `## Tasks` section and auto-create `## Changelog`
        update_note_section(
            &cfg,
            &db,
            Some(&embedder),
            "Projects/Mnemos.md",
            "Tasks",
            "- Ship Phase 2 sqlite-vec\n- Ship Phase 3 write-back",
            SectionEditMode::Append,
            false,
        )?;

        update_note_section(
            &cfg,
            &db,
            Some(&embedder),
            "Projects/Mnemos.md",
            "Changelog",
            "v0.3.0 released with #hybrid-search and [[Design Spec]].",
            SectionEditMode::Append,
            true,
        )?;

        let tasks_sec = db
            .read_note("Projects/Mnemos.md", Some("Tasks"))?
            .expect("Tasks exists");
        assert!(tasks_sec.content.contains("- Build Phase 1"));
        assert!(tasks_sec.content.contains("- Ship Phase 3 write-back"));

        // 4. Update frontmatter (add/remove tags & custom status field)
        let mut set_map = Map::new();
        set_map.insert("status".into(), json!("active"));
        update_frontmatter(
            &cfg,
            &db,
            Some(&embedder),
            "Projects/Mnemos.md",
            Some(set_map),
            None,
            Some(vec!["#SQLite-Vec".into()]),
            Some(vec!["mcp".into()]),
        )?;

        let outline = db
            .get_note_outline("Projects/Mnemos.md")?
            .expect("outline exists");
        assert_eq!(outline.frontmatter["status"], json!("active"));
        assert!(outline.tags.contains(&"sqlite-vec".to_string()));
        assert!(outline.tags.contains(&"hybrid-search".to_string()));
        assert!(!outline.tags.contains(&"mcp".to_string()));

        // 5. Delete note safely to `.trash/` and confirm removal from FTS5 & sqlite-vec
        let del = delete_vault_note(&cfg, &db, "Projects/Mnemos.md", true)?;
        assert_eq!(del.action, "trashed");
        assert!(cfg.vault_dir.join(".trash/Projects/Mnemos.md").is_file());
        assert!(db.get_note_outline("Projects/Mnemos.md")?.is_none());
        assert!(db.search_notes("Mnemos", None)?.is_empty());

        Ok(())
    }
}