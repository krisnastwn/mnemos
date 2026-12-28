use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use walkdir::WalkDir;

use crate::config::{
    AppConfig, is_ignored_dir_name, is_markdown_path, normalize_rel_path_input, rel_path_to_posix,
};
use crate::parser::{
    Heading, ParsedNote, compute_content_hash, extract_section, parse_note,
};

/// Summary statistics from an incremental vault synchronization run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncStats {
    pub indexed: usize,
    pub unchanged: usize,
    pub deleted: usize,
}

/// Concise search hit returned by `search_notes`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub path: String,
    pub title: String,
    pub snippet: String,
    pub tags: Vec<String>,
    pub headings: Vec<String>,
}

/// Token-efficient note outline returned by `get_note_outline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteOutline {
    pub path: String,
    pub title: String,
    pub frontmatter: Value,
    pub tags: Vec<String>,
    pub headings: Vec<Heading>,
}

/// Note read result returned by `read_note`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteContent {
    pub path: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    pub content: String,
}

/// Outgoing link entry from a note.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutgoingLink {
    pub target_note: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<String>,
    pub raw_link: String,
}

/// Backlink entry pointing to a note.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Backlink {
    pub source_path: String,
    pub source_title: String,
    pub raw_link: String,
}

/// Knowledge graph neighbors (outgoing links + backlinks) for a note.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteNeighbors {
    pub path: String,
    pub outgoing_links: Vec<OutgoingLink>,
    pub backlinks: Vec<Backlink>,
}

/// Tag summary with usage count across notes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TagCount {
    pub tag: String,
    pub count: usize,
}

/// Thread-safe SQLite Knowledge Base wrapper.
#[derive(Clone)]
pub struct KnowledgeDb {
    conn: Arc<Mutex<Connection>>,
}

impl KnowledgeDb {
    /// Open (or create) the SQLite database at `db_path` and initialize schema & FTS5 tables.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create parent directory for DB: {}", parent.display())
                })?;
            }
        }

        let conn = Connection::open(db_path)
            .with_context(|| format!("Failed to open SQLite database at {}", db_path.display()))?;

        Self::init_connection(conn)
    }

    /// Open an in-memory SQLite database (handy for fast unit tests).
    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS notes (
                path TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                frontmatter_json TEXT NOT NULL,
                headings_json TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                path,
                title,
                tags_text,
                content,
                tokenize = 'unicode61'
            );

            CREATE TABLE IF NOT EXISTS links (
                source_path TEXT NOT NULL,
                target_note TEXT NOT NULL,
                raw_link TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_path);
            CREATE INDEX IF NOT EXISTS idx_links_target_lower ON links(LOWER(target_note));

            CREATE TABLE IF NOT EXISTS tags (
                note_path TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (note_path, tag)
            );

            CREATE INDEX IF NOT EXISTS idx_tags_tag ON tags(tag);
            "#,
        )
        .context("Failed to initialize SQLite schema and FTS5 tables")?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow!("SQLite connection mutex poisoned"))
    }

    /// Perform incremental startup/rescan indexing across the entire vault:
    /// - Skips `.obsidian/`, `.git/`, `.trash/`, `node_modules/`
    /// - Skips `.md` files whose SHA-256 `content_hash` hasn't changed
    /// - Removes deleted notes from SQLite & FTS5
    pub fn sync_vault(&self, config: &AppConfig) -> Result<SyncStats> {
        let existing_hashes = self.get_all_hashes()?;
        let mut seen_paths = HashSet::new();
        let mut to_upsert: Vec<(String, ParsedNote)> = Vec::new();
        let mut stats = SyncStats::default();

        let walker = WalkDir::new(&config.vault_dir)
            .follow_links(false)
            .into_iter()
            .filter_entry(|entry| {
                if entry.depth() == 0 {
                    return true;
                }
                if entry.file_type().is_dir() {
                    if let Some(name) = entry.file_name().to_str() {
                        return !is_ignored_dir_name(name);
                    }
                }
                true
            });

        for entry_res in walker {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::warn!("Skipping unreadable vault entry: {err}");
                    continue;
                }
            };

            if !entry.file_type().is_file() || !is_markdown_path(entry.path()) {
                continue;
            }

            let Ok(rel_os) = entry.path().strip_prefix(&config.vault_dir) else {
                continue;
            };
            let Some(rel_path) = rel_path_to_posix(rel_os) else {
                continue;
            };

            let raw = match fs::read_to_string(entry.path()) {
                Ok(text) => text,
                Err(err) => {
                    tracing::warn!("Skipping non-UTF8 or unreadable file {rel_path}: {err}");
                    continue;
                }
            };

            seen_paths.insert(rel_path.clone());
            let hash = compute_content_hash(&raw);

            if existing_hashes
                .get(&rel_path)
                .is_some_and(|existing| existing == &hash)
            {
                stats.unchanged += 1;
                continue;
            }

            let parsed = parse_note(&rel_path, &raw);
            to_upsert.push((rel_path, parsed));
        }

        let to_delete: Vec<String> = existing_hashes
            .keys()
            .filter(|path| !seen_paths.contains(*path))
            .cloned()
            .collect();

        if to_upsert.is_empty() && to_delete.is_empty() {
            return Ok(stats);
        }

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;

        for path in &to_delete {
            Self::delete_note_tx(&tx, path)?;
            stats.deleted += 1;
        }

        let now = unix_timestamp_secs();
        for (path, parsed) in &to_upsert {
            Self::upsert_note_tx(&tx, path, parsed, now)?;
            stats.indexed += 1;
        }

        tx.commit()?;
        Ok(stats)
    }

    /// Incrementally index or update a single note from raw Markdown text (skips write if hash unchanged).
    /// Returns `Ok(true)` if updated, `Ok(false)` if content hash was unchanged.
    pub fn upsert_if_changed(&self, rel_path: &str, raw: &str) -> Result<bool> {
        let new_hash = compute_content_hash(raw);
        {
            let conn = self.lock_conn()?;
            let existing: Option<String> = conn
                .query_row(
                    "SELECT content_hash FROM notes WHERE path = ?1",
                    params![rel_path],
                    |row| row.get(0),
                )
                .optional()?;
            if existing.as_deref() == Some(new_hash.as_str()) {
                return Ok(false);
            }
        }

        let parsed = parse_note(rel_path, raw);
        self.upsert_parsed_note(rel_path, &parsed)?;
        Ok(true)
    }

    /// Upsert an already-parsed note into `notes`, `notes_fts`, `links`, and `tags`.
    pub fn upsert_parsed_note(&self, rel_path: &str, parsed: &ParsedNote) -> Result<()> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        Self::upsert_note_tx(&tx, rel_path, parsed, unix_timestamp_secs())?;
        tx.commit()?;
        Ok(())
    }

    /// Delete a note and its FTS5 index, outgoing links, and tags.
    pub fn delete_note(&self, rel_path: &str) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let existed = Self::delete_note_tx(&tx, rel_path)?;
        tx.commit()?;
        Ok(existed)
    }

    fn get_all_hashes(&self) -> Result<HashMap<String, String>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare("SELECT path, content_hash FROM notes")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (path, hash) = row?;
            map.insert(path, hash);
        }
        Ok(map)
    }

    fn upsert_note_tx(
        tx: &Transaction<'_>,
        rel_path: &str,
        parsed: &ParsedNote,
        updated_at: i64,
    ) -> Result<()> {
        // Remove previous FTS row by rowid if this note already existed
        let old_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM notes WHERE path = ?1",
                params![rel_path],
                |row| row.get(0),
            )
            .optional()?;

        if let Some(rowid) = old_rowid {
            tx.execute("DELETE FROM notes_fts WHERE rowid = ?1", params![rowid])?;
        }

        tx.execute(
            r#"
            INSERT INTO notes (path, title, frontmatter_json, headings_json, content, content_hash, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(path) DO UPDATE SET
                title = excluded.title,
                frontmatter_json = excluded.frontmatter_json,
                headings_json = excluded.headings_json,
                content = excluded.content,
                content_hash = excluded.content_hash,
                updated_at = excluded.updated_at
            "#,
            params![
                rel_path,
                parsed.title,
                parsed.frontmatter_json,
                parsed.headings_json,
                parsed.content,
                parsed.content_hash,
                updated_at,
            ],
        )?;

        let rowid: i64 = tx.query_row(
            "SELECT rowid FROM notes WHERE path = ?1",
            params![rel_path],
            |row| row.get(0),
        )?;

        let tags_text = parsed.tags.join(" ");
        tx.execute(
            "INSERT INTO notes_fts (rowid, path, title, tags_text, content) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![rowid, rel_path, parsed.title, tags_text, parsed.content],
        )?;

        // Refresh outgoing links
        tx.execute("DELETE FROM links WHERE source_path = ?1", params![rel_path])?;
        if !parsed.links.is_empty() {
            let mut link_stmt = tx.prepare_cached(
                "INSERT INTO links (source_path, target_note, raw_link) VALUES (?1, ?2, ?3)",
            )?;
            for link in &parsed.links {
                link_stmt.execute(params![rel_path, link.target_note, link.raw_link])?;
            }
        }

        // Refresh tags
        tx.execute("DELETE FROM tags WHERE note_path = ?1", params![rel_path])?;
        if !parsed.tags.is_empty() {
            let mut tag_stmt =
                tx.prepare_cached("INSERT INTO tags (note_path, tag) VALUES (?1, ?2)")?;
            for tag in &parsed.tags {
                tag_stmt.execute(params![rel_path, tag])?;
            }
        }

        Ok(())
    }

    fn delete_note_tx(tx: &Transaction<'_>, rel_path: &str) -> Result<bool> {
        let old_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM notes WHERE path = ?1",
                params![rel_path],
                |row| row.get(0),
            )
            .optional()?;

        let Some(rowid) = old_rowid else {
            return Ok(false);
        };

        tx.execute("DELETE FROM notes_fts WHERE rowid = ?1", params![rowid])?;
        tx.execute("DELETE FROM links WHERE source_path = ?1", params![rel_path])?;
        tx.execute("DELETE FROM tags WHERE note_path = ?1", params![rel_path])?;
        tx.execute("DELETE FROM notes WHERE path = ?1", params![rel_path])?;
        Ok(true)
    }

    /// Resolve a user-supplied note path (exact path, missing `.md`, case-insensitive, or unique stem).
    fn resolve_note_path_conn(conn: &Connection, input: &str) -> Result<Option<String>> {
        let norm = normalize_rel_path_input(input);
        if norm.is_empty() {
            return Ok(None);
        }

        // 1. Exact path match
        if let Some(p) = conn
            .query_row(
                "SELECT path FROM notes WHERE path = ?1",
                params![norm],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            return Ok(Some(p));
        }

        // 2. Case-insensitive path match (with or without `.md`)
        let with_md = if norm.len() > 3 && norm[norm.len() - 3..].eq_ignore_ascii_case(".md") {
            norm.clone()
        } else {
            format!("{norm}.md")
        };

        if let Some(p) = conn
            .query_row(
                "SELECT path FROM notes WHERE LOWER(path) = LOWER(?1)",
                params![with_md],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            return Ok(Some(p));
        }

        // 3. Obsidian shortest-name / subpath fallback (e.g. "Note" -> "Folder/Note.md")
        let suffix = format!("/{}", with_md.to_lowercase());
        let mut stmt = conn.prepare(
            "SELECT path FROM notes WHERE LOWER(path) LIKE ?1 ORDER BY LENGTH(path) ASC LIMIT 1",
        )?;
        let pattern = format!("%{suffix}");
        let matched = stmt
            .query_row(params![pattern], |r| r.get::<_, String>(0))
            .optional()?;
        Ok(matched)
    }

    /// Tool 1: `search_notes(query, limit)`
    /// Runs FTS5 full-text search (default limit 10, max 100) returning concise metadata + snippet.
    pub fn search_notes(&self, query: &str, limit: Option<usize>) -> Result<Vec<SearchHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let effective_limit = limit.unwrap_or(10).clamp(1, 100);
        let conn = self.lock_conn()?;

        // Attempt direct FTS5 query first (stripping leading '#' if user searched a tag);
        // if FTS5 rejects punctuation/hyphens (e.g. "sqlite-vec"), fall back to safe quoted tokens.
        let cleaned_raw = trimmed.trim_start_matches('#');
        match Self::execute_fts_query(&conn, cleaned_raw, effective_limit) {
            Ok(hits) => Ok(hits),
            Err(_) => {
                let fallback = sanitize_fts5_query(trimmed);
                if fallback.is_empty() {
                    return Ok(Vec::new());
                }
                Self::execute_fts_query(&conn, &fallback, effective_limit)
            }
        }
    }

    fn execute_fts_query(
        conn: &Connection,
        fts_query: &str,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let mut stmt = conn.prepare(
            r#"
            SELECT
                n.path,
                n.title,
                snippet(notes_fts, 3, '»', '«', '…', 32) AS snippet,
                n.headings_json
            FROM notes_fts
            JOIN notes n ON n.rowid = notes_fts.rowid
            WHERE notes_fts MATCH ?1
            ORDER BY bm25(notes_fts, 2.0, 5.0, 3.0, 1.0)
            LIMIT ?2
            "#,
        )?;

        let rows = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
            ))
        })?;

        let mut hits = Vec::new();
        for row in rows {
            let (path, title, snippet, headings_json) = row?;
            let tags = Self::fetch_tags_for_note(conn, &path)?;
            let parsed_headings: Vec<Heading> =
                serde_json::from_str(&headings_json).unwrap_or_default();
            let headings = parsed_headings
                .into_iter()
                .map(|h| format!("{} {}", "#".repeat(h.level as usize), h.text))
                .collect();

            hits.push(SearchHit {
                path,
                title,
                snippet,
                tags,
                headings,
            });
        }

        Ok(hits)
    }

    /// Tool 2: `get_note_outline(path)`
    /// Returns `title`, `frontmatter`, `tags`, and structured `headings` without full body text.
    pub fn get_note_outline(&self, path: &str) -> Result<Option<NoteOutline>> {
        let conn = self.lock_conn()?;
        let Some(resolved_path) = Self::resolve_note_path_conn(&conn, path)? else {
            return Ok(None);
        };

        let row = conn
            .query_row(
                "SELECT title, frontmatter_json, headings_json FROM notes WHERE path = ?1",
                params![resolved_path],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;

        let Some((title, fm_json, headings_json)) = row else {
            return Ok(None);
        };

        let frontmatter: Value =
            serde_json::from_str(&fm_json).unwrap_or_else(|_| Value::Object(Default::default()));
        let headings: Vec<Heading> = serde_json::from_str(&headings_json).unwrap_or_default();
        let tags = Self::fetch_tags_for_note(&conn, &resolved_path)?;

        Ok(Some(NoteOutline {
            path: resolved_path,
            title,
            frontmatter,
            tags,
            headings,
        }))
    }

    /// Tool 3: `read_note(path, heading)`
    /// Returns either a specific heading section or the full Markdown body of the note.
    pub fn read_note(&self, path: &str, heading: Option<&str>) -> Result<Option<NoteContent>> {
        let conn = self.lock_conn()?;
        let Some(resolved_path) = Self::resolve_note_path_conn(&conn, path)? else {
            return Ok(None);
        };

        let row = conn
            .query_row(
                "SELECT title, content FROM notes WHERE path = ?1",
                params![resolved_path],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()?;

        let Some((title, full_content)) = row else {
            return Ok(None);
        };

        match heading.map(str::trim).filter(|h| !h.is_empty()) {
            Some(target_heading) => {
                let section = extract_section(&full_content, target_heading).ok_or_else(|| {
                    anyhow!(
                        "Heading '{}' not found in note '{}'",
                        target_heading,
                        resolved_path
                    )
                })?;
                Ok(Some(NoteContent {
                    path: resolved_path,
                    title,
                    heading: Some(target_heading.to_string()),
                    content: section,
                }))
            }
            None => Ok(Some(NoteContent {
                path: resolved_path,
                title,
                heading: None,
                content: full_content,
            })),
        }
    }

    /// Tool 4: `get_neighbors(path)`
    /// Returns outgoing wikilinks (resolved to vault paths when possible) and incoming backlinks.
    pub fn get_neighbors(&self, path: &str) -> Result<Option<NoteNeighbors>> {
        let conn = self.lock_conn()?;
        let Some(resolved_path) = Self::resolve_note_path_conn(&conn, path)? else {
            return Ok(None);
        };

        // 1. Outgoing links
        let mut out_stmt = conn.prepare(
            "SELECT target_note, raw_link FROM links WHERE source_path = ?1 ORDER BY rowid ASC",
        )?;
        let raw_outgoing: Vec<(String, String)> = out_stmt
            .query_map(params![resolved_path], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut outgoing_links = Vec::with_capacity(raw_outgoing.len());
        for (target_note, raw_link) in raw_outgoing {
            let target_resolved = Self::resolve_note_path_conn(&conn, &target_note)?;
            outgoing_links.push(OutgoingLink {
                target_note,
                resolved_path: target_resolved,
                raw_link,
            });
        }

        // 2. Backlinks: match links targeting this note's full relative path (without .md),
        // subpath suffix (e.g. "Subfolder/Note"), or shortest filename stem (when link has no '/').
        let path_no_ext = strip_md_suffix(&resolved_path).to_lowercase();
        let file_stem = Path::new(&resolved_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&path_no_ext)
            .to_lowercase();
        let suffix_pattern = format!("%/{path_no_ext}");

        let mut back_stmt = conn.prepare(
            r#"
            SELECT DISTINCT l.source_path, n.title, l.raw_link
            FROM links l
            JOIN notes n ON n.path = l.source_path
            WHERE l.source_path != ?1
              AND (
                  LOWER(l.target_note) = ?2
                  OR (INSTR(l.target_note, '/') = 0 AND LOWER(l.target_note) = ?3)
                  OR (INSTR(l.target_note, '/') > 0 AND ?2 LIKE '%/' || LOWER(l.target_note))
              )
            ORDER BY l.source_path ASC
            "#,
        )?;
        let _ = suffix_pattern;

        let backlinks: Vec<Backlink> = back_stmt
            .query_map(params![resolved_path, path_no_ext, file_stem], |r| {
                Ok(Backlink {
                    source_path: r.get(0)?,
                    source_title: r.get(1)?,
                    raw_link: r.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(Some(NoteNeighbors {
            path: resolved_path,
            outgoing_links,
            backlinks,
        }))
    }

    /// Tool 5: `list_tags()`
    /// Returns all unique tags across the vault with note counts, sorted by count descending then tag ascending.
    pub fn list_tags(&self) -> Result<Vec<TagCount>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            r#"
            SELECT tag, COUNT(DISTINCT note_path) AS cnt
            FROM tags
            GROUP BY tag
            ORDER BY cnt DESC, tag ASC
            "#,
        )?;

        let tags = stmt
            .query_map([], |r| {
                Ok(TagCount {
                    tag: r.get(0)?,
                    count: r.get::<_, i64>(1)? as usize,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(tags)
    }

    fn fetch_tags_for_note(conn: &Connection, note_path: &str) -> Result<Vec<String>> {
        let mut stmt =
            conn.prepare_cached("SELECT tag FROM tags WHERE note_path = ?1 ORDER BY tag ASC")?;
        let tags = stmt
            .query_map(params![note_path], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(tags)
    }
}

fn strip_md_suffix(path: &str) -> &str {
    if path.len() > 3 && path[path.len() - 3..].eq_ignore_ascii_case(".md") {
        &path[..path.len() - 3]
    } else {
        path
    }
}

/// Sanitize arbitrary user query strings into safe quoted FTS5 tokens when raw FTS5 syntax fails.
fn sanitize_fts5_query(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect();
    tokens.join(" ")
}

fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_fts5_search_tags_outline_and_section_read() -> Result<()> {
        let db = KnowledgeDb::open_in_memory()?;

        let note1 = r#"---
title: Phase 1 Vectorless KB
tags: [rust, mcp]
---
# Architecture

Fast SQLite FTS5 full-text search engine for Obsidian vaults.

## Graph Queries

Supports wikilinks and #knowledge-graph traversal.
"#;

        let note2 = r#"---
tags: rust
---
# Daily Log

Today we tested [[Phase 1 Vectorless KB|KB Project]] and sqlite-vec planning with #daily.
"#;

        db.upsert_if_changed("projects/kb.md", note1)?;
        db.upsert_if_changed("daily/2026-12-28.md", note2)?;

        // Unchanged content hash should skip re-indexing
        assert!(!db.upsert_if_changed("projects/kb.md", note1)?);

        // FTS5 search including hyphenated token fallback ("sqlite-vec")
        let hits = db.search_notes("FTS5 engine", Some(5))?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "projects/kb.md");
        assert_eq!(hits[0].title, "Phase 1 Vectorless KB");
        assert_eq!(hits[0].tags, vec!["knowledge-graph", "mcp", "rust"]);
        assert_eq!(hits[0].headings, vec!["# Architecture", "## Graph Queries"]);
        assert!(hits[0].snippet.contains("FTS5"));

        let hyphen_hits = db.search_notes("sqlite-vec", None)?;
        assert_eq!(hyphen_hits.len(), 1);
        assert_eq!(hyphen_hits[0].path, "daily/2026-12-28.md");

        // Outline check
        let outline = db
            .get_note_outline("projects/kb.md")?
            .expect("outline exists");
        assert_eq!(outline.title, "Phase 1 Vectorless KB");
        assert_eq!(outline.headings.len(), 2);

        // Section read check
        let sec = db
            .read_note("projects/kb.md", Some("Graph Queries"))?
            .expect("note exists");
        assert_eq!(
            sec.content,
            "## Graph Queries\n\nSupports wikilinks and #knowledge-graph traversal."
        );

        // Tag counts sorted descending
        let tags = db.list_tags()?;
        assert_eq!(
            tags,
            vec![
                TagCount {
                    tag: "rust".to_string(),
                    count: 2
                },
                TagCount {
                    tag: "daily".to_string(),
                    count: 1
                },
                TagCount {
                    tag: "knowledge-graph".to_string(),
                    count: 1
                },
                TagCount {
                    tag: "mcp".to_string(),
                    count: 1
                },
            ]
        );

        Ok(())
    }

    #[test]
    fn test_backlinks_outgoing_links_and_delete_sync() -> Result<()> {
        let db = KnowledgeDb::open_in_memory()?;

        db.upsert_if_changed(
            "Projects/Rust MCP.md",
            "# Rust MCP\n\nDepends on [[SQLite FTS5#Tokenizer|FTS5]] and [[Missing Idea]].",
        )?;
        db.upsert_if_changed(
            "Reference/SQLite FTS5.md",
            "# SQLite FTS5\n\nUsed by [[Projects/Rust MCP]] in production.",
        )?;
        db.upsert_if_changed(
            "Daily/2026-12-28.md",
            "# Today\n\nShipped [[Rust MCP#Architecture|the MCP server]]!",
        )?;

        // Check neighbors of "Projects/Rust MCP.md"
        let neighbors = db
            .get_neighbors("Projects/Rust MCP.md")?
            .expect("note exists");

        assert_eq!(neighbors.outgoing_links.len(), 2);
        assert_eq!(neighbors.outgoing_links[0].target_note, "SQLite FTS5");
        assert_eq!(
            neighbors.outgoing_links[0].resolved_path.as_deref(),
            Some("Reference/SQLite FTS5.md")
        );
        assert_eq!(neighbors.outgoing_links[1].target_note, "Missing Idea");
        assert_eq!(neighbors.outgoing_links[1].resolved_path, None);

        // Both `[[Projects/Rust MCP]]` and `[[Rust MCP#Architecture|...]]` resolve as backlinks!
        let backlink_sources: Vec<&str> = neighbors
            .backlinks
            .iter()
            .map(|b| b.source_path.as_str())
            .collect();
        assert_eq!(
            backlink_sources,
            vec!["Daily/2026-12-28.md", "Reference/SQLite FTS5.md"]
        );

        // Delete Daily note and verify FTS5 + backlinks clean up properly
        assert!(db.delete_note("Daily/2026-12-28.md")?);
        assert!(db.search_notes("Shipped", None)?.is_empty());

        let updated_neighbors = db.get_neighbors("Projects/Rust MCP.md")?.unwrap();
        assert_eq!(updated_neighbors.backlinks.len(), 1);
        assert_eq!(
            updated_neighbors.backlinks[0].source_path,
            "Reference/SQLite FTS5.md"
        );

        Ok(())
    }

    #[test]
    fn test_incremental_vault_sync_ignores_hidden_dirs_and_deletes_removed() -> Result<()> {
        let tmp = TempDir::new()?;
        let vault = tmp.path();

        fs::create_dir_all(vault.join("notes"))?;
        fs::create_dir_all(vault.join(".obsidian"))?;
        fs::create_dir_all(vault.join(".trash"))?;
        fs::create_dir_all(vault.join("node_modules/pkg"))?;

        fs::write(vault.join("notes/a.md"), "# Note A\nHello #alpha")?;
        fs::write(vault.join("notes/b.md"), "# Note B\nHello #beta")?;
        fs::write(vault.join(".obsidian/workspace.md"), "# Ignored")?;
        fs::write(vault.join(".trash/deleted.md"), "# Ignored Trash")?;
        fs::write(vault.join("node_modules/pkg/readme.md"), "# Ignored Node")?;

        let cfg = AppConfig::new(vault.to_path_buf(), None)?;
        let db = KnowledgeDb::open(&cfg.db_path)?;

        let stats1 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats1,
            SyncStats {
                indexed: 2,
                unchanged: 0,
                deleted: 0
            }
        );

        // Second sync without changes skips all 2 files via content_hash
        let stats2 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats2,
            SyncStats {
                indexed: 0,
                unchanged: 2,
                deleted: 0
            }
        );

        // Remove notes/b.md and modify notes/a.md
        fs::remove_file(vault.join("notes/b.md"))?;
        fs::write(vault.join("notes/a.md"), "# Note A Updated\nHello #alpha #updated")?;

        let stats3 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats3,
            SyncStats {
                indexed: 1,
                unchanged: 0,
                deleted: 1
            }
        );
        assert!(db.get_note_outline("notes/b.md")?.is_none());

        Ok(())
    }
}
