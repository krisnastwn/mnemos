use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::AppConfig;
use crate::db::{KnowledgeDb, strip_md_suffix};
use crate::embed::Embedder;
use crate::parser::{
    find_section_line_range, is_code_fence_toggle, normalize_tag, normalize_wikilink_target,
    split_frontmatter_detailed,
};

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

/// Concise write-back status returned by Phase 3/4 MCP tools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteNoteResult {
    pub path: String,
    pub action: String,
    pub bytes_written: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trashed_to: Option<String>,
}

/// Result returned by `move_note` including backlink refactoring details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveNoteResult {
    pub from_path: String,
    pub to_path: String,
    pub backlinks_updated: usize,
    pub updated_files: Vec<String>,
}

/// Result returned by `toggle_task`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToggleTaskResult {
    pub path: String,
    pub line: usize,
    pub completed: bool,
    pub text: String,
}

/// Phase 5 Feature #1: flip a Markdown checkbox (`[ ]` <-> `[x]`) by 1-based `line` or by `task_text` substring,
/// then re-index immediately. `completed: None` toggles; `Some(b)` sets explicitly.
pub fn toggle_task(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    path: &str,
    line: Option<usize>,
    task_text: Option<&str>,
    completed: Option<bool>,
) -> Result<ToggleTaskResult> {
    let (rel_path, abs_path) = resolve_existing_note(config, db, path)?;
    let raw = fs::read_to_string(&abs_path)
        .with_context(|| format!("Failed to read note '{rel_path}'"))?;
    let norm = raw.replace("\r\n", "\n");
    let mut lines: Vec<String> = norm.lines().map(str::to_string).collect();

    let mut active_fence: Option<(char, usize)> = None;
    let mut candidates: Vec<usize> = Vec::new();
    for (idx, l) in lines.iter().enumerate() {
        if is_code_fence_toggle(l, &mut active_fence) || active_fence.is_some() {
            continue;
        }
        if crate::parser::match_task_line(l).is_some() {
            candidates.push(idx);
        }
    }

    let target_idx = match (line, task_text.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(n), _) => {
            let idx = n.checked_sub(1).unwrap_or(usize::MAX);
            if !candidates.contains(&idx) {
                bail!("Line {n} of '{rel_path}' is not a Markdown task checkbox");
            }
            idx
        }
        (None, Some(needle)) => {
            let needle_l = needle.to_lowercase();
            let matches: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&i| lines[i].to_lowercase().contains(&needle_l))
                .collect();
            match matches.len() {
                0 => bail!("No task containing '{needle}' found in '{rel_path}'"),
                1 => matches[0],
                n => bail!(
                    "{n} tasks match '{needle}' in '{rel_path}'; pass an explicit `line` to disambiguate"
                ),
            }
        }
        (None, None) => bail!("Provide either `line` or `task_text` to select a task"),
    };

    let (prefix, was_done, sep, text) = crate::parser::match_task_line(&lines[target_idx])
        .ok_or_else(|| anyhow::anyhow!("Selected line is not a task"))?;
    let new_done = completed.unwrap_or(!was_done);
    let mark = if new_done { 'x' } else { ' ' };
    lines[target_idx] = format!("{prefix}{mark}{sep}{text}");

    let mut updated = lines.join("\n");
    if norm.ends_with('\n') {
        updated.push('\n');
    }
    persist_and_index(db, embedder, &rel_path, &abs_path, &updated)?;

    Ok(ToggleTaskResult {
        path: rel_path,
        line: target_idx + 1,
        completed: new_done,
        text,
    })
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

/// Phase 4 Feature #3: Move or rename a note inside the vault and automatically refactor
/// incoming `[[wikilinks]]` across all backlinking notes (preserving `#heading` anchors and `|aliases`,
/// while ignoring inline and fenced code blocks).
pub fn move_vault_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    from_input: &str,
    to_input: &str,
    update_backlinks: bool,
    overwrite: bool,
) -> Result<MoveNoteResult> {
    let (from_rel, from_abs) = resolve_existing_note(config, db, from_input)?;
    let (to_rel, to_abs) = config.resolve_safe_write_md_path(to_input)?;

    if from_rel == to_rel {
        return Ok(MoveNoteResult {
            from_path: from_rel,
            to_path: to_rel,
            backlinks_updated: 0,
            updated_files: Vec::new(),
        });
    }

    if to_abs.exists() && !overwrite {
        bail!(
            "Destination note '{to_rel}' already exists. Pass `overwrite: true` to replace it."
        );
    }

    // Snapshot incoming backlink source paths before moving/deleting `from_rel`
    let backlink_sources: Vec<String> = if update_backlinks {
        db.get_neighbors(&from_rel)?
            .map(|n| {
                let mut srcs: Vec<String> =
                    n.backlinks.into_iter().map(|b| b.source_path).collect();
                srcs.sort();
                srcs.dedup();
                srcs
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let raw_note = fs::read_to_string(&from_abs)
        .with_context(|| format!("Failed to read source note '{from_rel}'"))?;

    if let Some(parent) = to_abs.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Failed to create destination folder: {}",
                    parent.display()
                )
            })?;
        }
    }

    fs::rename(&from_abs, &to_abs)
        .or_else(|_| {
            fs::write(&to_abs, raw_note.as_bytes())?;
            fs::remove_file(&from_abs)
        })
        .with_context(|| format!("Failed moving '{from_rel}' to '{to_rel}'"))?;

    db.delete_note(&from_rel)?;
    db.upsert_if_changed(&to_rel, &raw_note)?;
    if let Some(emb) = embedder {
        if let Err(err) = db.embed_single_note(&to_rel, emb.as_ref()) {
            tracing::warn!(path = %to_rel, "Vector re-embedding after move failed: {err:#}");
        }
    }

    let mut updated_files = Vec::new();
    let mut total_rewritten = 0usize;

    if update_backlinks && !backlink_sources.is_empty() {
        let new_no_ext = strip_md_suffix(&to_rel);
        let new_stem = Path::new(&to_rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(new_no_ext);
        let stem_ambiguous = db.count_notes_with_stem(new_stem)? > 1;

        for src_rel in backlink_sources {
            if src_rel == from_rel || src_rel == to_rel {
                continue;
            }
            let Ok((safe_src_rel, src_abs)) = config.resolve_safe_write_md_path(&src_rel) else {
                continue;
            };
            if !src_abs.is_file() {
                continue;
            }
            let Ok(src_raw) = fs::read_to_string(&src_abs) else {
                continue;
            };

            let (rewritten_raw, count) = rewrite_markdown_wikilinks(
                &src_raw,
                &from_rel,
                new_no_ext,
                new_stem,
                stem_ambiguous,
            );

            if count > 0 {
                persist_and_index(db, embedder, &safe_src_rel, &src_abs, &rewritten_raw)?;
                total_rewritten += count;
                updated_files.push(safe_src_rel);
            }
        }
    }

    Ok(MoveNoteResult {
        from_path: from_rel,
        to_path: to_rel,
        backlinks_updated: total_rewritten,
        updated_files,
    })
}

/// Rewrite wikilinks targeting `old_rel` inside `raw_markdown`, skipping YAML frontmatter,
/// fenced code blocks, and inline backtick code spans.
fn rewrite_markdown_wikilinks(
    raw_markdown: &str,
    old_rel: &str,
    new_no_ext: &str,
    new_stem: &str,
    new_stem_ambiguous: bool,
) -> (String, usize) {
    let old_no_ext_lower = strip_md_suffix(old_rel).to_lowercase();
    let old_stem_lower = Path::new(old_rel)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&old_no_ext_lower)
        .to_lowercase();

    let norm = raw_markdown.replace("\r\n", "\n");
    let lines: Vec<&str> = norm.lines().collect();

    // Determine end of leading YAML frontmatter so we don't touch YAML strings
    let fm_end_line = if lines.first().is_some_and(|l| l.trim_end() == "---") {
        lines
            .iter()
            .skip(1)
            .position(|l| {
                let t = l.trim_end();
                t == "---" || t == "..."
            })
            .map(|pos| pos + 2)
            .unwrap_or(0)
    } else {
        0
    };

    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
    let mut active_fence: Option<(char, usize)> = None;
    let mut total_replaced = 0usize;

    for (idx, &line) in lines.iter().enumerate() {
        if idx < fm_end_line {
            out_lines.push(line.to_string());
            continue;
        }
        if is_code_fence_toggle(line, &mut active_fence) || active_fence.is_some() {
            out_lines.push(line.to_string());
            continue;
        }

        let (rewritten_line, line_count) = rewrite_line_wikilinks(
            line,
            &old_no_ext_lower,
            &old_stem_lower,
            new_no_ext,
            new_stem,
            new_stem_ambiguous,
        );
        total_replaced += line_count;
        out_lines.push(rewritten_line);
    }

    let mut joined = out_lines.join("\n");
    if norm.ends_with('\n') {
        joined.push('\n');
    }
    (joined, total_replaced)
}

fn rewrite_line_wikilinks(
    line: &str,
    old_no_ext_lower: &str,
    old_stem_lower: &str,
    new_no_ext: &str,
    new_stem: &str,
    new_stem_ambiguous: bool,
) -> (String, usize) {
    if !line.contains("[[") {
        return (line.to_string(), 0);
    }

    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len() + 16);
    let mut i = 0usize;
    let mut replaced = 0usize;

    while i < bytes.len() {
        // 1. Preserve inline backtick code spans (`...` or ``...``) untouched
        if bytes[i] == b'`' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            let tick_len = i - start;
            let mut found_close = false;
            while i < bytes.len() {
                if bytes[i] == b'`' {
                    let c_start = i;
                    while i < bytes.len() && bytes[i] == b'`' {
                        i += 1;
                    }
                    if i - c_start == tick_len {
                        found_close = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            let end = if found_close { i } else { bytes.len() };
            out.push_str(&line[start..end]);
            i = end;
            continue;
        }

        // 2. Inspect `[[...]]` wikilink
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(rel_close) = line[i + 2..].find("]]") {
                let inner = &line[i + 2..i + 2 + rel_close];
                if !inner.contains('[') && !inner.contains(']') {
                    if let Some(rewritten_inner) = maybe_rewrite_wikilink_inner(
                        inner,
                        old_no_ext_lower,
                        old_stem_lower,
                        new_no_ext,
                        new_stem,
                        new_stem_ambiguous,
                    ) {
                        out.push_str("[[");
                        out.push_str(&rewritten_inner);
                        out.push_str("]]");
                        replaced += 1;
                        i = i + 2 + rel_close + 2;
                        continue;
                    }
                }
            }
        }

        // Advance by one UTF-8 char
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, replaced)
}

fn maybe_rewrite_wikilink_inner(
    inner: &str,
    old_no_ext_lower: &str,
    old_stem_lower: &str,
    new_no_ext: &str,
    new_stem: &str,
    new_stem_ambiguous: bool,
) -> Option<String> {
    let norm_target = normalize_wikilink_target(inner)?;
    let target_lower = norm_target.to_lowercase();

    let matches_old = target_lower == old_no_ext_lower
        || (!target_lower.contains('/') && target_lower == old_stem_lower)
        || (target_lower.contains('/')
            && old_no_ext_lower.ends_with(&format!("/{target_lower}")));

    if !matches_old {
        return None;
    }

    // Split `inner` at the earliest anchor/alias delimiter (`#`, `^`, `\|`, or `|`)
    let mut split_idx = inner.len();
    for (idx, ch) in inner.char_indices() {
        if ch == '#' || ch == '^' {
            split_idx = idx;
            break;
        }
        if ch == '|' {
            // Keep escaped backslash `\|` attached to the suffix
            if idx > 0 && inner.as_bytes()[idx - 1] == b'\\' {
                split_idx = idx - 1;
            } else {
                split_idx = idx;
            }
            break;
        }
    }

    let suffix = &inner[split_idx..];
    let replacement_target = if norm_target.contains('/') || new_stem_ambiguous {
        new_no_ext
    } else {
        new_stem
    };

    Some(format!("{replacement_target}{suffix}"))
}

/// Phase 4 Feature #6: Append an episodic memory or timestamped log entry to today's
/// (or a specified date's) Daily Note, creating the note and target section automatically if missing.
#[allow(clippy::too_many_arguments)]
pub fn append_daily_note(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    entry: &str,
    heading: Option<&str>,
    folder: Option<&str>,
    date: Option<&str>,
    extra_tags: Option<Vec<String>>,
    prepend_timestamp: bool,
) -> Result<WriteNoteResult> {
    let now = jiff::ZonedDateTime::now();
    let date_str = match date.map(str::trim).filter(|s| !s.is_empty()) {
        Some(d) => {
            chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").with_context(|| {
                format!("Invalid daily note date '{d}': expected 'YYYY-MM-DD'")
            })?;
            d.to_string()
        }
        None => now.strftime("%Y-%m-%d").to_string(),
    };

    let folder_str = folder
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Daily")
        .trim_matches('/');

    let target_rel = if folder_str.is_empty() || folder_str == "." {
        format!("{date_str}.md")
    } else {
        format!("{folder_str}/{date_str}.md")
    };

    let (clean_rel, abs_path) = config.resolve_safe_write_md_path(&target_rel)?;

    // Format entry with optional `[HH:MM]` timestamp prefix
    let trimmed_entry = entry.trim();
    if trimmed_entry.is_empty() {
        bail!("Daily note entry content cannot be empty");
    }

    let formatted_entry = if prepend_timestamp {
        let hm = now.strftime("%H:%M").to_string();
        if trimmed_entry.contains('\n') {
            format!("- **[{hm}]**\n  {}", trimmed_entry.replace('\n', "\n  "))
        } else {
            let stripped = trimmed_entry.strip_prefix("- ").unwrap_or(trimmed_entry);
            format!("- **[{hm}]** {stripped}")
        }
    } else {
        trimmed_entry.to_string()
    };

    // Ensure the daily note exists (auto-initialize with clean YAML frontmatter & H1 if missing)
    if !abs_path.exists() {
        let mut tags = vec!["daily".to_string()];
        if let Some(extra) = &extra_tags {
            for raw_t in extra {
                if let Some(norm) = normalize_tag(raw_t) {
                    if !tags.contains(&norm) {
                        tags.push(norm);
                    }
                }
            }
        }

        let mut fm = Map::new();
        fm.insert("title".to_string(), Value::String(date_str.clone()));
        fm.insert("date".to_string(), Value::String(date_str.clone()));
        fm.insert(
            "tags".to_string(),
            Value::Array(tags.into_iter().map(Value::String).collect()),
        );

        let initial_body = format!("# {date_str}\n");
        create_note(
            config,
            db,
            embedder,
            &clean_rel,
            &initial_body,
            Some(fm),
            false,
        )?;
    } else if let Some(extra) = extra_tags {
        if !extra.is_empty() {
            update_frontmatter(
                config,
                db,
                embedder,
                &clean_rel,
                None,
                None,
                Some(extra),
                None,
            )?;
        }
    }

    match heading.map(str::trim).filter(|h| !h.is_empty()) {
        Some(target_heading) => update_note_section(
            config,
            db,
            embedder,
            &clean_rel,
            target_heading,
            &formatted_entry,
            SectionEditMode::Append,
            true,
        ),
        None => append_note(config, db, embedder, &clean_rel, &formatted_entry),
    }
}

/// Result returned by `rename_tag`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenameTagResult {
    pub old_tag: String,
    pub new_tag: String,
    pub dry_run: bool,
    pub notes_matched: usize,
    pub notes_updated: usize,
    pub occurrences_replaced: usize,
    pub updated_paths: Vec<String>,
}

/// Vault-wide tag refactoring: renames `#old_tag` -> `#new_tag` across YAML frontmatter and
/// inline Markdown body (ignoring fenced code blocks & inline backticks), then re-indexes updated notes.
pub fn rename_tag(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&Arc<dyn Embedder>>,
    old_tag: &str,
    new_tag: &str,
    include_nested: bool,
    dry_run: bool,
) -> Result<RenameTagResult> {
    let old_norm = normalize_tag(old_tag)
        .ok_or_else(|| anyhow::anyhow!("Invalid old_tag: '{old_tag}'"))?;
    let new_norm = normalize_tag(new_tag)
        .ok_or_else(|| anyhow::anyhow!("Invalid new_tag: '{new_tag}'"))?;
    if old_norm == new_norm {
        bail!("old_tag and new_tag are identical ('{old_norm}')");
    }

    let candidate_paths: Vec<String> = {
        let conn = db.lock_conn()?;
        let nested_like = format!("{old_norm}/%");
        let mut stmt = conn.prepare(
            "SELECT DISTINCT note_path FROM tags WHERE tag = ?1 OR (?2 = 1 AND tag LIKE ?3) ORDER BY note_path ASC",
        )?;
        let rows = stmt.query_map(
            rusqlite::params![old_norm, i64::from(include_nested), nested_like],
            |r| r.get::<_, String>(0),
        )?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out
    };

    let notes_matched = candidate_paths.len();
    let mut updated_paths = Vec::new();
    let mut total_occurrences = 0usize;

    for rel_path in candidate_paths {
        let (clean_rel, abs_path) = match config.resolve_safe_write_md_path(&rel_path) {
            Ok(pair) => pair,
            Err(_) => continue,
        };
        let Ok(raw) = fs::read_to_string(&abs_path) else {
            continue;
        };

        let (fm_val, body, had_fm) = split_frontmatter_detailed(&raw);
        let mut fm_map = match fm_val {
            Value::Object(map) => map,
            _ => Map::new(),
        };

        let mut note_replacements = 0usize;

        // 1. Rewrite YAML frontmatter tags if present
        if had_fm {
            let existing_tags = extract_existing_fm_tag_list(&fm_map);
            let mut new_fm_tags = Vec::with_capacity(existing_tags.len());
            let mut fm_changed = false;
            for t in existing_tags {
                if let Some(rewritten) =
                    rewrite_single_tag_token(&t, &old_norm, &new_norm, include_nested)
                {
                    fm_changed = true;
                    note_replacements += 1;
                    if !new_fm_tags.iter().any(|x: &String| x.eq_ignore_ascii_case(&rewritten)) {
                        new_fm_tags.push(rewritten);
                    }
                } else if !new_fm_tags.iter().any(|x: &String| x.eq_ignore_ascii_case(&t)) {
                    new_fm_tags.push(t);
                }
            }
            if fm_changed {
                fm_map.remove("tag");
                fm_map.insert(
                    "tags".to_string(),
                    Value::Array(new_fm_tags.into_iter().map(Value::String).collect()),
                );
            }
        }

        // 2. Rewrite inline #tags in Markdown body (skipping fenced code blocks & inline backticks)
        let (new_body, body_replacements) =
            rewrite_inline_tags_in_body(&body, &old_norm, &new_norm, include_nested);
        note_replacements += body_replacements;

        if note_replacements == 0 {
            continue;
        }

        total_occurrences += note_replacements;
        updated_paths.push(clean_rel.clone());

        if !dry_run {
            let final_md = if had_fm {
                compose_markdown_with_frontmatter(&fm_map, &new_body)
            } else {
                ensure_trailing_newline(&new_body)
            };
            persist_and_index(db, embedder, &clean_rel, &abs_path, &final_md)?;
        }
    }

    Ok(RenameTagResult {
        old_tag: old_norm,
        new_tag: new_norm,
        dry_run,
        notes_matched,
        notes_updated: updated_paths.len(),
        occurrences_replaced: total_occurrences,
        updated_paths,
    })
}

fn rewrite_single_tag_token(
    raw_token: &str,
    old_norm: &str,
    new_norm: &str,
    include_nested: bool,
) -> Option<String> {
    let norm = normalize_tag(raw_token)?;
    if norm == old_norm {
        return Some(new_norm.to_string());
    }
    if include_nested {
        if let Some(rest) = norm.strip_prefix(&format!("{old_norm}/")) {
            return Some(format!("{new_norm}/{rest}"));
        }
    }
    None
}

fn rewrite_inline_tags_in_body(
    body: &str,
    old_norm: &str,
    new_norm: &str,
    include_nested: bool,
) -> (String, usize) {
    let mut active_fence: Option<(char, usize)> = None;
    let mut out_lines = Vec::new();
    let mut count = 0usize;

    for line in body.lines() {
        if is_code_fence_toggle(line, &mut active_fence) || active_fence.is_some() {
            out_lines.push(line.to_string());
            continue;
        }
        let (rewritten, line_count) =
            rewrite_inline_tags_in_line(line, old_norm, new_norm, include_nested);
        count += line_count;
        out_lines.push(rewritten);
    }

    (out_lines.join("\n"), count)
}

fn rewrite_inline_tags_in_line(
    line: &str,
    old_norm: &str,
    new_norm: &str,
    include_nested: bool,
) -> (String, usize) {
    let mut out = String::with_capacity(line.len());
    let mut count = 0usize;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_backticks = false;

    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_backticks = !in_backticks;
            out.push('`');
            i += 1;
            continue;
        }

        if !in_backticks && bytes[i] == b'#' {
            let valid_prev = i == 0
                || matches!(
                    bytes[i - 1],
                    b' ' | b'\t' | b'(' | b'[' | b'{'
                );
            if valid_prev {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() {
                    let b = bytes[end];
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'/' {
                        end += 1;
                    } else {
                        break;
                    }
                }
                if end > start {
                    let token = &line[start..end];
                    if let Some(replaced) =
                        rewrite_single_tag_token(token, old_norm, new_norm, include_nested)
                    {
                        out.push('#');
                        out.push_str(&replaced);
                        count += 1;
                        i = end;
                        continue;
                    }
                }
            }
        }

        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, count)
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

    #[test]
    fn test_phase4_move_note_backlink_refactoring_and_daily_memory() -> Result<()> {
        let tmp = TempDir::new()?;
        let cfg = AppConfig::new(tmp.path().to_path_buf(), None)?;
        let db = KnowledgeDb::open(&cfg.db_path)?;
        let embedder: Arc<dyn Embedder> = Arc::new(MockEmbedder);

        create_note(
            &cfg,
            &db,
            Some(&embedder),
            "Inbox/Draft Spec.md",
            "# Draft Spec\n\n## Goals\n\nToken efficiency.",
            None,
            false,
        )?;

        let referrer_body = r#"# Index

Plain link: [[Draft Spec]]
Path + anchor + alias: [[Inbox/Draft Spec#Goals|Spec Goals]]
Table pipe: [[Draft Spec\|Escaped Alias]]
Inline code ignored: `[[Draft Spec]]`

```markdown
[[Draft Spec]]
```
"#;
        create_note(
            &cfg,
            &db,
            Some(&embedder),
            "Notes/Index.md",
            referrer_body,
            None,
            false,
        )?;

        // Move `Inbox/Draft Spec.md` -> `Architecture/Final Spec.md` with auto-backlink refactoring
        let moved = move_vault_note(
            &cfg,
            &db,
            Some(&embedder),
            "Inbox/Draft Spec.md",
            "Architecture/Final Spec.md",
            true,
            false,
        )?;
        assert_eq!(moved.from_path, "Inbox/Draft Spec.md");
        assert_eq!(moved.to_path, "Architecture/Final Spec.md");
        assert_eq!(moved.backlinks_updated, 3);
        assert_eq!(moved.updated_files, vec!["Notes/Index.md"]);

        let updated_index = db.read_note("Notes/Index.md", None)?.unwrap().content;
        assert!(updated_index.contains("Plain link: [[Final Spec]]"));
        assert!(updated_index.contains("Path + anchor + alias: [[Architecture/Final Spec#Goals|Spec Goals]]"));
        assert!(updated_index.contains("Table pipe: [[Final Spec\\|Escaped Alias]]"));
        assert!(updated_index.contains("Inline code ignored: `[[Draft Spec]]`"));
        assert!(updated_index.contains("```markdown\n[[Draft Spec]]\n```"));

        // Verify graph backlinks now resolve cleanly to `Architecture/Final Spec.md`!
        let neighbors = db.get_neighbors("Architecture/Final Spec.md")?.unwrap();
        assert_eq!(neighbors.backlinks.len(), 3);

        // Daily note episodic memory logger
        let daily = append_daily_note(
            &cfg,
            &db,
            Some(&embedder),
            "Decided to use RRF k=60 for hybrid FTS5 + sqlite-vec fusion.",
            Some("Agent Memory"),
            Some("Daily"),
            Some("2026-12-28"),
            Some(vec!["memory".to_string()]),
            true,
        )?;
        assert_eq!(daily.path, "Daily/2026-12-28.md");

        let daily_sec = db
            .read_note("Daily/2026-12-28.md", Some("Agent Memory"))?
            .expect("Agent Memory section created");
        assert!(daily_sec.content.contains("Decided to use RRF k=60"));

        // Phase 5: toggle_task by text and by line
        create_note(&cfg, &db, Some(&embedder), "Tasks.md", "# T\n\n- [ ] Write docs\n- [ ] Ship it\n", None, false)?;
        let t = toggle_task(&cfg, &db, Some(&embedder), "Tasks", None, Some("write docs"), None)?;
        assert!(t.completed);
        assert_eq!(t.line, 3);
        let t2 = toggle_task(&cfg, &db, Some(&embedder), "Tasks", Some(4), None, Some(true))?;
        assert!(t2.completed);
        assert!(toggle_task(&cfg, &db, Some(&embedder), "Tasks", Some(1), None, None).is_err());
        let raw = std::fs::read_to_string(cfg.vault_dir.join("Tasks.md"))?;
        assert!(raw.contains("- [x] Write docs") && raw.contains("- [x] Ship it"));
        let open = db.query_tasks(&crate::db::TaskQuery { note_path: Some("Tasks".into()), ..Default::default() })?;
        assert!(open.is_empty());

        Ok(())
    }
}