use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, Once};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use rusqlite::{Connection, OptionalExtension, Transaction, ffi::sqlite3_auto_extension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlite_vec::sqlite3_vec_init;
use walkdir::WalkDir;

use crate::canvas::extract_canvas_attachment;
use crate::config::{
    AppConfig, is_canvas_path, is_ignored_dir_name, is_markdown_path, is_pdf_path,
    normalize_rel_path_input, rel_path_to_posix,
};
use crate::embed::{Embedder, NoteChunk, chunk_parsed_note, f32_to_vec_bytes};
use crate::parser::{
    Heading, ParsedNote, compute_content_hash, extract_section, is_code_fence_toggle,
    parse_embed_inner, parse_note,
};
use crate::pdf::{
    MAX_PDF_BYTES, ParsedAttachment, compute_bytes_hash, extract_pdf_attachment,
};

const CURRENT_SCHEMA_VERSION: &str = "4";

static REGISTER_SQLITE_VEC: Once = Once::new();

/// Register `sqlite-vec` globally as an auto-loaded extension for all SQLite connections.
fn ensure_sqlite_vec_registered() {
    REGISTER_SQLITE_VEC.call_once(|| unsafe {
        type SqliteExtFn = unsafe extern "C" fn(
            *mut rusqlite::ffi::sqlite3,
            *mut *mut std::ffi::c_char,
            *const rusqlite::ffi::sqlite3_api_routines,
        ) -> std::ffi::c_int;

        let init_ptr = sqlite3_vec_init as *const ();
        let entry: SqliteExtFn = std::mem::transmute::<*const (), SqliteExtFn>(init_ptr);
        sqlite3_auto_extension(Some(entry));
    });
}

/// Optional scope filters for `search_notes`, `semantic_search`, and `hybrid_search`.
#[derive(Debug, Clone, Default)]
pub struct SearchFilter {
    pub folder: Option<String>,
    pub tags: Vec<String>,
    pub updated_after: Option<i64>,
}

impl SearchFilter {
    pub fn is_active(&self) -> bool {
        self.folder.as_ref().is_some_and(|f| !f.trim().is_empty())
            || !self.tags.is_empty()
            || self.updated_after.is_some()
    }
}

/// Parse an ISO date (`YYYY-MM-DD`), RFC3339 timestamp, or Unix epoch seconds/milliseconds string.
pub fn parse_flexible_timestamp(raw: &str) -> Result<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Timestamp string cannot be empty");
    }

    if let Ok(num) = trimmed.parse::<i64>() {
        // Auto-convert millisecond timestamps (> year 5138 in seconds) to seconds
        return if num > 100_000_000_000 {
            Ok(num / 1000)
        } else {
            Ok(num)
        };
    }

    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.timestamp());
    }

    if let Ok(date) = chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let ts = date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| anyhow!("Invalid date time components"))?
            .and_utc()
            .timestamp();
        return Ok(ts);
    }

    bail!(
        "Invalid date/timestamp '{trimmed}': expected 'YYYY-MM-DD', RFC3339, or Unix timestamp"
    )
}

pub(crate) fn note_matches_filter(
    path: &str,
    note_tags: &[String],
    updated_at: i64,
    filter: &SearchFilter,
) -> bool {
    if let Some(min_ts) = filter.updated_after {
        if updated_at < min_ts {
            return false;
        }
    }

    if let Some(raw_folder) = &filter.folder {
        let clean_folder = normalize_rel_path_input(raw_folder)
            .trim_end_matches('/')
            .to_lowercase();
        if !clean_folder.is_empty() {
            let path_lower = path.to_lowercase();
            let prefix = format!("{clean_folder}/");
            if !path_lower.starts_with(&prefix) && path_lower != clean_folder {
                return false;
            }
        }
    }

    if !filter.tags.is_empty() {
        for req in &filter.tags {
            if let Some(norm_req) = crate::parser::normalize_tag(req) {
                if !note_tags.iter().any(|t| t == &norm_req) {
                    return false;
                }
            }
        }
    }

    true
}

/// Summary statistics from an incremental vault synchronization run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncStats {
    pub indexed: usize,
    pub unchanged: usize,
    pub deleted: usize,
    pub attachments_indexed: usize,
    pub attachments_unchanged: usize,
    pub attachments_deleted: usize,
}

/// Concise FTS5 search hit returned by `search_attachments`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentHit {
    pub path: String,
    pub title: String,
    pub file_type: String,
    pub page_count: usize,
    pub file_size: u64,
    pub snippet: String,
}

/// Paginated extracted text returned by `read_attachment`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentContent {
    pub path: String,
    pub title: String,
    pub file_type: String,
    pub page_count: usize,
    pub file_size: u64,
    pub total_chars: usize,
    pub offset: usize,
    pub truncated: bool,
    pub content: String,
}

/// Recent note summary returned by `get_recent_notes`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentNoteItem {
    pub path: String,
    pub title: String,
    pub updated_at: String,
    pub updated_at_unix: i64,
    pub tags: Vec<String>,
    pub headings: Vec<String>,
    pub excerpt: String,
}

/// Summary statistics from an incremental `sqlite-vec` embedding sync run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedSyncStats {
    pub notes_embedded: usize,
    pub chunks_embedded: usize,
}

/// Concise lexical search hit returned by `search_notes`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub path: String,
    pub title: String,
    pub snippet: String,
    pub tags: Vec<String>,
    pub headings: Vec<String>,
}

/// Concise vector similarity search hit returned by `semantic_search` (`sqlite-vec`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticHit {
    pub path: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    pub similarity: f32,
    pub snippet: String,
    pub tags: Vec<String>,
}

/// Hybrid Reciprocal Rank Fusion (FTS5 + `sqlite-vec`) hit returned by `hybrid_search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridHit {
    pub path: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    pub rrf_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_rank: Option<usize>,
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

/// Structured Markdown task item returned by `query_tasks`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskItem {
    pub path: String,
    pub note_title: String,
    pub line: usize,
    pub completed: bool,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub due: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrence: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduled: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_date: Option<String>,
}

/// Filter specification for `query_tasks`.
#[derive(Debug, Clone, Default)]
pub struct TaskQuery {
    pub due_before: Option<String>,
    pub priority: Option<String>,
    pub recurring: Option<bool>,
    pub status: Option<String>,
    pub folder: Option<String>,
    pub tag: Option<String>,
    pub note_path: Option<String>,
    pub query: Option<String>,
    pub limit: Option<usize>,
}

/// Diagnostic snapshot returned by `mnemos doctor` and `mnemos stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbHealthInfo {
    pub sqlite_version: String,
    pub sqlite_vec_version: String,
    pub journal_mode: String,
    pub schema_version: String,
    pub total_notes: usize,
    pub total_attachments: usize,
    pub total_aliases: usize,
    pub total_tasks: usize,
    pub open_tasks: usize,
    pub completed_tasks: usize,
    pub embedded_chunks: usize,
    pub embed_model: Option<String>,
    pub embed_dim: Option<usize>,
}

/// Thread-safe SQLite Knowledge Base wrapper (FTS5 + Graph + `sqlite-vec`).
#[derive(Clone)]
pub struct KnowledgeDb {
    conn: Arc<Mutex<Connection>>,
}

impl KnowledgeDb {
    /// Open (or create) the SQLite database at `db_path` and initialize schema, FTS5, & `sqlite-vec`.
    pub fn open(db_path: &Path) -> Result<Self> {
        ensure_sqlite_vec_registered();

        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Failed to create parent directory for DB: {}",
                        parent.display()
                    )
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
        ensure_sqlite_vec_registered();
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self> {
        // Verify `sqlite-vec` loaded properly
        let vec_ver: String = conn
            .query_row("SELECT vec_version()", [], |r| r.get(0))
            .context("sqlite-vec extension failed to initialize")?;
        tracing::debug!(sqlite_vec = %vec_ver, "sqlite-vec extension ready");

        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS kb_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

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

            CREATE TABLE IF NOT EXISTS note_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                note_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT,
                chunk_text TEXT NOT NULL,
                content_hash TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_note_chunks_path ON note_chunks(note_path);

            CREATE TABLE IF NOT EXISTS note_aliases (
                note_path TEXT NOT NULL,
                alias TEXT NOT NULL,
                PRIMARY KEY (note_path, alias)
            );

            CREATE INDEX IF NOT EXISTS idx_note_aliases_lower ON note_aliases(LOWER(alias));

            CREATE TABLE IF NOT EXISTS tasks (
                note_path TEXT NOT NULL,
                line INTEGER NOT NULL,
                completed INTEGER NOT NULL,
                text TEXT NOT NULL,
                tags_text TEXT NOT NULL DEFAULT '',
                heading TEXT,
                due TEXT,
                priority TEXT,
                recurrence TEXT,
                scheduled TEXT,
                start_date TEXT,
                done_date TEXT,
                PRIMARY KEY (note_path, line)
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_completed ON tasks(completed);
            CREATE INDEX IF NOT EXISTS idx_tasks_note_path ON tasks(note_path);

            CREATE TABLE IF NOT EXISTS attachments (
                path TEXT PRIMARY KEY,
                file_type TEXT NOT NULL,
                title TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS attachments_fts USING fts5(
                path,
                title,
                content,
                tokenize = 'unicode61'
            );
            "#,
        )
        .context("Failed to initialize SQLite schema, FTS5, tasks, aliases, and chunk tables")?;

        // Ensure Tasks-plugin metadata columns exist when upgrading older databases.
        let task_cols: HashSet<String> = {
            let mut stmt = conn.prepare("PRAGMA table_info(tasks)")?;
            stmt.query_map([], |r| r.get::<_, String>(1))?
                .collect::<std::result::Result<HashSet<_>, _>>()?
        };
        for col in ["due", "priority", "recurrence", "scheduled", "start_date", "done_date"] {
            if !task_cols.contains(col) {
                conn.execute_batch(&format!("ALTER TABLE tasks ADD COLUMN {col} TEXT;"))?;
            }
        }

        // Seamless schema migration: if upgrading an existing v0.x database, invalidate cached
        // `notes.content_hash` (while keeping `note_chunks` vectors intact!) so `sync_vault` populates
        // `tasks` (with exact file line numbers) and `note_aliases` automatically.
        let prev_schema = Self::get_meta_conn(&conn, "schema_version")?;
        if prev_schema.as_deref() != Some(CURRENT_SCHEMA_VERSION) {
            conn.execute(
                "UPDATE notes SET content_hash = 'schema_v2_pending' WHERE content_hash != 'schema_v2_pending'",
                [],
            )?;
            conn.execute(
                "INSERT INTO kb_meta(key, value) VALUES('schema_version', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![CURRENT_SCHEMA_VERSION],
            )?;
        }

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub(crate) fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow!("SQLite connection mutex poisoned"))
    }

    /// Resolve a user-supplied note path against the indexed vault.
    pub fn resolve_note_path(&self, input: &str) -> Result<Option<String>> {
        let conn = self.lock_conn()?;
        Self::resolve_note_path_conn(&conn, input)
    }

    /// Perform incremental startup/rescan indexing across the entire vault:
    /// - Skips `.obsidian/`, `.git/`, `.trash/`, `node_modules/`
    /// - Skips `.md` files whose SHA-256 `content_hash` hasn't changed
    /// - Removes deleted notes from SQLite, FTS5, and `sqlite-vec`
    pub fn sync_vault(&self, config: &AppConfig) -> Result<SyncStats> {
        let existing_hashes = self.get_all_hashes()?;
        let existing_att_hashes = self.get_all_attachment_hashes()?;
        let mut seen_paths = HashSet::new();
        let mut seen_att_paths = HashSet::new();
        let mut to_upsert: Vec<(String, ParsedNote, i64)> = Vec::new();
        let mut att_to_upsert: Vec<(String, ParsedAttachment, i64)> = Vec::new();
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
                        if is_ignored_dir_name(name) {
                            return false;
                        }
                    }
                    if let Ok(rel) = entry.path().strip_prefix(&config.vault_dir) {
                        if config.is_ignored_rel_path(rel) {
                            return false;
                        }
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

            if !entry.file_type().is_file() {
                continue;
            }

            let path = entry.path();
            let is_md = is_markdown_path(path);
            let is_pdf = !is_md && is_pdf_path(path);
            let is_canvas = !is_md && !is_pdf && is_canvas_path(path);
            if !is_md && !is_pdf && !is_canvas {
                continue;
            }

            let Ok(rel_os) = path.strip_prefix(&config.vault_dir) else {
                continue;
            };
            if config.is_ignored_rel_path(rel_os) {
                continue;
            }
            let Some(rel_path) = rel_path_to_posix(rel_os) else {
                continue;
            };
            let mtime = file_mtime_secs(path);

            if is_md {
                let raw = match fs::read_to_string(path) {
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
                to_upsert.push((rel_path, parsed, mtime));
            } else {
                if is_pdf {
                    if let Ok(meta) = entry.metadata() {
                        if meta.len() > MAX_PDF_BYTES {
                            tracing::warn!(
                                path = %rel_path,
                                bytes = meta.len(),
                                "Skipping oversized PDF attachment"
                            );
                            continue;
                        }
                    }
                }
                let bytes = match fs::read(path) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::warn!("Skipping unreadable attachment {rel_path}: {err}");
                        continue;
                    }
                };

                seen_att_paths.insert(rel_path.clone());
                let hash = compute_bytes_hash(&bytes);

                if existing_att_hashes
                    .get(&rel_path)
                    .is_some_and(|existing| existing == &hash)
                {
                    stats.attachments_unchanged += 1;
                    continue;
                }

                let extracted = if is_pdf {
                    extract_pdf_attachment(&rel_path, &bytes)
                } else {
                    extract_canvas_attachment(&rel_path, &bytes)
                };
                match extracted {
                    Ok(parsed) => att_to_upsert.push((rel_path, parsed, mtime)),
                    Err(err) => {
                        tracing::warn!(path = %rel_path, "Failed extracting attachment text: {err:#}");
                    }
                }
            }
        }

        let to_delete: Vec<String> = existing_hashes
            .keys()
            .filter(|path| !seen_paths.contains(*path))
            .cloned()
            .collect();

        let att_to_delete: Vec<String> = existing_att_hashes
            .keys()
            .filter(|path| !seen_att_paths.contains(*path))
            .cloned()
            .collect();

        if to_upsert.is_empty()
            && to_delete.is_empty()
            && att_to_upsert.is_empty()
            && att_to_delete.is_empty()
        {
            return Ok(stats);
        }

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;

        for path in &to_delete {
            Self::delete_note_tx(&tx, path)?;
            stats.deleted += 1;
        }

        for (path, parsed, mtime) in &to_upsert {
            Self::upsert_note_tx(&tx, path, parsed, *mtime)?;
            stats.indexed += 1;
        }

        for path in &att_to_delete {
            Self::delete_attachment_tx(&tx, path)?;
            stats.attachments_deleted += 1;
        }

        for (path, parsed, mtime) in &att_to_upsert {
            Self::upsert_attachment_tx(&tx, path, parsed, *mtime)?;
            stats.attachments_indexed += 1;
        }

        tx.commit()?;
        Ok(stats)
    }

    /// Incrementally index or update a single PDF attachment from raw bytes (skips if hash unchanged).
    pub fn upsert_pdf_if_changed(&self, rel_path: &str, bytes: &[u8]) -> Result<bool> {
        let new_hash = compute_bytes_hash(bytes);
        {
            let conn = self.lock_conn()?;
            let existing: Option<String> = conn
                .query_row(
                    "SELECT content_hash FROM attachments WHERE path = ?1",
                    params![rel_path],
                    |row| row.get(0),
                )
                .optional()?;
            if existing.as_deref() == Some(new_hash.as_str()) {
                return Ok(false);
            }
        }

        let parsed = extract_pdf_attachment(rel_path, bytes)?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        Self::upsert_attachment_tx(&tx, rel_path, &parsed, unix_timestamp_secs())?;
        tx.commit()?;
        Ok(true)
    }

    /// Incrementally index or update a single Obsidian `.canvas` file from raw bytes.
    pub fn upsert_canvas_if_changed(&self, rel_path: &str, bytes: &[u8]) -> Result<bool> {
        let new_hash = compute_bytes_hash(bytes);
        {
            let conn = self.lock_conn()?;
            let existing: Option<String> = conn
                .query_row(
                    "SELECT content_hash FROM attachments WHERE path = ?1",
                    params![rel_path],
                    |row| row.get(0),
                )
                .optional()?;
            if existing.as_deref() == Some(new_hash.as_str()) {
                return Ok(false);
            }
        }

        let parsed = extract_canvas_attachment(rel_path, bytes)?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        Self::upsert_attachment_tx(&tx, rel_path, &parsed, unix_timestamp_secs())?;
        tx.commit()?;
        Ok(true)
    }

    /// Delete an indexed attachment and its FTS5 row.
    pub fn delete_attachment(&self, rel_path: &str) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let existed = Self::delete_attachment_tx(&tx, rel_path)?;
        tx.commit()?;
        Ok(existed)
    }

    fn get_all_attachment_hashes(&self) -> Result<HashMap<String, String>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare("SELECT path, content_hash FROM attachments")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (p, h) = row?;
            map.insert(p, h);
        }
        Ok(map)
    }

    fn upsert_attachment_tx(
        tx: &Transaction<'_>,
        rel_path: &str,
        parsed: &ParsedAttachment,
        updated_at: i64,
    ) -> Result<()> {
        let old_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM attachments WHERE path = ?1",
                params![rel_path],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(rowid) = old_rowid {
            tx.execute(
                "DELETE FROM attachments_fts WHERE rowid = ?1",
                params![rowid],
            )?;
        }

        tx.execute(
            r#"
            INSERT INTO attachments (path, file_type, title, page_count, content, content_hash, file_size, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(path) DO UPDATE SET
                file_type = excluded.file_type,
                title = excluded.title,
                page_count = excluded.page_count,
                content = excluded.content,
                content_hash = excluded.content_hash,
                file_size = excluded.file_size,
                updated_at = excluded.updated_at
            "#,
            params![
                rel_path,
                parsed.file_type,
                parsed.title,
                parsed.page_count as i64,
                parsed.content,
                parsed.content_hash,
                parsed.file_size as i64,
                updated_at,
            ],
        )?;

        let rowid: i64 = tx.query_row(
            "SELECT rowid FROM attachments WHERE path = ?1",
            params![rel_path],
            |row| row.get(0),
        )?;
        tx.execute(
            "INSERT INTO attachments_fts (rowid, path, title, content) VALUES (?1, ?2, ?3, ?4)",
            params![rowid, rel_path, parsed.title, parsed.content],
        )?;
        Ok(())
    }

    fn delete_attachment_tx(tx: &Transaction<'_>, rel_path: &str) -> Result<bool> {
        let old_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM attachments WHERE path = ?1",
                params![rel_path],
                |row| row.get(0),
            )
            .optional()?;
        let Some(rowid) = old_rowid else {
            return Ok(false);
        };
        tx.execute(
            "DELETE FROM attachments_fts WHERE rowid = ?1",
            params![rowid],
        )?;
        tx.execute("DELETE FROM attachments WHERE path = ?1", params![rel_path])?;
        Ok(true)
    }

    /// Full-text search across indexed attachments (PDFs and Obsidian `.canvas` files) using FTS5 BM25.
    pub fn search_attachments(
        &self,
        query: &str,
        folder: Option<&str>,
        file_type: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<AttachmentHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let limit = limit.unwrap_or(10).clamp(1, 100);
        let folder_prefix = folder
            .map(|f| normalize_rel_path_input(f).trim_end_matches('/').to_lowercase())
            .filter(|f| !f.is_empty());
        let type_filter = file_type
            .map(|t| t.trim().trim_start_matches('.').to_lowercase())
            .filter(|t| !t.is_empty());

        let conn = self.lock_conn()?;
        let fetch_limit = if folder_prefix.is_some() || type_filter.is_some() {
            (limit * 6).clamp(30, 500)
        } else {
            limit
        };

        let mut hits = match self.execute_attachment_fts_query(&conn, trimmed, fetch_limit) {
            Ok(h) => h,
            Err(_) => {
                let safe_q = sanitize_fts5_query(trimmed);
                if safe_q.is_empty() {
                    return Ok(Vec::new());
                }
                self.execute_attachment_fts_query(&conn, &safe_q, fetch_limit)?
            }
        };

        if hits.is_empty() && !has_explicit_fts_operators(trimmed) {
            if let Some(or_q) = sanitize_fts5_or_query(trimmed) {
                hits = self
                    .execute_attachment_fts_query(&conn, &or_q, fetch_limit)
                    .unwrap_or_default();
            }
        }

        if let Some(ref prefix) = folder_prefix {
            let with_slash = format!("{prefix}/");
            hits.retain(|h| {
                let lower = h.path.to_lowercase();
                lower.starts_with(&with_slash) || &lower == prefix
            });
        }
        if let Some(ref ft) = type_filter {
            hits.retain(|h| h.file_type.eq_ignore_ascii_case(ft));
        }
        hits.truncate(limit);
        Ok(hits)
    }

    fn execute_attachment_fts_query(
        &self,
        conn: &Connection,
        fts_query: &str,
        limit: usize,
    ) -> Result<Vec<AttachmentHit>> {
        let mut stmt = conn.prepare(
            r#"
            SELECT
                a.path,
                a.title,
                a.file_type,
                a.page_count,
                a.file_size,
                snippet(attachments_fts, 2, '[', ']', '...', 24) AS snippet
            FROM attachments_fts
            JOIN attachments a ON a.rowid = attachments_fts.rowid
            WHERE attachments_fts MATCH ?1
            ORDER BY bm25(attachments_fts, 0.5, 4.0, 1.0)
            LIMIT ?2
            "#,
        )?;

        let rows = stmt.query_map(params![fts_query, limit as i64], |r| {
            Ok(AttachmentHit {
                path: r.get(0)?,
                title: r.get(1)?,
                file_type: r.get(2)?,
                page_count: r.get::<_, i64>(3)? as usize,
                file_size: r.get::<_, i64>(4)? as u64,
                snippet: r.get(5)?,
            })
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Read extracted text of an indexed attachment (e.g. PDF) with token-safe pagination.
    pub fn read_attachment(
        &self,
        path_input: &str,
        offset: Option<usize>,
        max_chars: Option<usize>,
    ) -> Result<Option<AttachmentContent>> {
        let norm = normalize_rel_path_input(path_input);
        if norm.is_empty() {
            return Ok(None);
        }

        let conn = self.lock_conn()?;
        let row: Option<(String, String, String, i64, i64, String)> = conn
            .query_row(
                "SELECT path, title, file_type, page_count, file_size, content FROM attachments WHERE LOWER(path) = LOWER(?1) LIMIT 1",
                params![norm],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            )
            .optional()?;

        let row = match row {
            Some(r) => Some(r),
            None => {
                // Fallback: match by unique filename (e.g. `paper.pdf` or `paper`)
                let lower = norm.to_lowercase();
                let suffix = format!("/{lower}");
                let suffix_pdf = format!("/{lower}.pdf");
                let suffix_canvas = format!("/{lower}.canvas");
                let with_pdf = format!("{lower}.pdf");
                let with_canvas = format!("{lower}.canvas");
                let mut stmt = conn.prepare(
                    "SELECT path, title, file_type, page_count, file_size, content FROM attachments",
                )?;
                let mut matches = Vec::new();
                let mut rows = stmt.query([])?;
                while let Some(r) = rows.next()? {
                    let p: String = r.get(0)?;
                    let lp = p.to_lowercase();
                    if lp == with_pdf
                        || lp == with_canvas
                        || lp.ends_with(&suffix)
                        || lp.ends_with(&suffix_pdf)
                        || lp.ends_with(&suffix_canvas)
                    {
                        matches.push((
                            p,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, i64>(3)?,
                            r.get::<_, i64>(4)?,
                            r.get::<_, String>(5)?,
                        ));
                    }
                }
                if matches.len() == 1 {
                    matches.into_iter().next()
                } else {
                    None
                }
            }
        };

        let Some((path, title, file_type, page_count, file_size, full_content)) = row else {
            return Ok(None);
        };

        let chars: Vec<char> = full_content.chars().collect();
        let total_chars = chars.len();
        let start = offset.unwrap_or(0).min(total_chars);
        let limit = max_chars.unwrap_or(8000).clamp(200, 100_000);
        let end = (start + limit).min(total_chars);
        let slice: String = chars[start..end].iter().collect();

        Ok(Some(AttachmentContent {
            path,
            title,
            file_type,
            page_count: page_count as usize,
            file_size: file_size as u64,
            total_chars,
            offset: start,
            truncated: end < total_chars,
            content: slice,
        }))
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

    /// Delete a note and its FTS5 index, outgoing links, tags, and `sqlite-vec` embeddings.
    pub fn delete_note(&self, rel_path: &str) -> Result<bool> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let existed = Self::delete_note_tx(&tx, rel_path)?;
        tx.commit()?;
        Ok(existed)
    }

    /// Phase 2: Synchronize `sqlite-vec` embeddings for all notes that lack up-to-date vectors
    /// for `embedder.model_id()`. Automatically resets `chunks_vec` if the embedding model or dimension changes.
    pub fn sync_missing_embeddings(&self, embedder: &dyn Embedder) -> Result<EmbedSyncStats> {
        // Check if model changed compared to `kb_meta`; if so, clear old vectors so all notes re-embed cleanly.
        {
            let mut conn = self.lock_conn()?;
            let stored_model = Self::get_meta_conn(&conn, "embed_model")?;
            if stored_model
                .as_deref()
                .is_some_and(|m| m != embedder.model_id())
            {
                tracing::info!(
                    previous = ?stored_model,
                    current = embedder.model_id(),
                    "Embedding model changed; resetting sqlite-vec index"
                );
                let tx = conn.transaction()?;
                tx.execute_batch("DROP TABLE IF EXISTS chunks_vec; DELETE FROM note_chunks;")?;
                tx.execute(
                    "INSERT INTO kb_meta(key, value) VALUES('embed_model', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    params![embedder.model_id()],
                )?;
                tx.execute("DELETE FROM kb_meta WHERE key = 'embed_dim'", [])?;
                tx.commit()?;
            }
        }

        // Collect all notes whose `content_hash` is not yet present in `note_chunks`.
        let pending_paths: Vec<String> = {
            let conn = self.lock_conn()?;
            let mut stmt = conn.prepare(
                r#"
                SELECT n.path
                FROM notes n
                WHERE NOT EXISTS (
                    SELECT 1 FROM note_chunks c
                    WHERE c.note_path = n.path AND c.content_hash = n.content_hash
                )
                ORDER BY n.path ASC
                "#,
            )?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };

        let mut stats = EmbedSyncStats::default();
        for path in pending_paths {
            let added = self.embed_single_note(&path, embedder)?;
            if added > 0 {
                stats.notes_embedded += 1;
                stats.chunks_embedded += added;
            }
        }

        Ok(stats)
    }

    /// Generate and store `sqlite-vec` chunk embeddings for a single indexed note.
    /// Returns the number of chunks embedded (0 if note no longer exists or is already up-to-date).
    pub fn embed_single_note(&self, rel_path: &str, embedder: &dyn Embedder) -> Result<usize> {
        let note_snapshot = {
            let conn = self.lock_conn()?;
            let row = conn
                .query_row(
                    "SELECT title, frontmatter_json, headings_json, content, content_hash FROM notes WHERE path = ?1",
                    params![rel_path],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                        ))
                    },
                )
                .optional()?;

            let Some((title, fm_json, headings_json, content, content_hash)) = row else {
                return Ok(0);
            };

            // Check if already embedded for current `content_hash` and model
            let stored_model = Self::get_meta_conn(&conn, "embed_model")?;
            if stored_model.as_deref() == Some(embedder.model_id()) {
                let already: Option<i64> = conn
                    .query_row(
                        "SELECT id FROM note_chunks WHERE note_path = ?1 AND content_hash = ?2 LIMIT 1",
                        params![rel_path, content_hash],
                        |r| r.get(0),
                    )
                    .optional()?;
                if already.is_some() {
                    return Ok(0);
                }
            }

            let tags = Self::fetch_tags_for_note(&conn, rel_path)?;
            let aliases = Self::fetch_aliases_for_note(&conn, rel_path)?;
            let frontmatter: Value = serde_json::from_str(&fm_json).unwrap_or_default();
            let headings: Vec<Heading> = serde_json::from_str(&headings_json).unwrap_or_default();

            ParsedNote {
                title,
                frontmatter,
                frontmatter_json: fm_json,
                aliases,
                headings,
                headings_json,
                links: Vec::new(),
                tags,
                tasks: Vec::new(),
                content,
                content_hash,
            }
        };

        let chunks: Vec<NoteChunk> = chunk_parsed_note(rel_path, &note_snapshot);
        if chunks.is_empty() {
            return Ok(0);
        }

        // Compute embeddings outside the SQLite mutex lock so readers are never blocked during HTTP calls!
        let batch_size = embedder.batch_size().max(1);
        let mut all_vectors: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        for batch_slice in chunks.chunks(batch_size) {
            let inputs: Vec<String> = batch_slice.iter().map(|c| c.embed_input.clone()).collect();
            let mut batch_vecs = embedder.embed_batch(&inputs)?;
            all_vectors.append(&mut batch_vecs);
        }

        let Some(first_vec) = all_vectors.first() else {
            return Ok(0);
        };
        let dim = first_vec.len();

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;

        Self::ensure_vec_table_tx(&tx, embedder.model_id(), dim)?;
        Self::delete_note_chunks_tx(&tx, rel_path)?;

        {
            let mut insert_chunk = tx.prepare_cached(
                r#"
                INSERT INTO note_chunks (note_path, chunk_index, heading, chunk_text, content_hash)
                VALUES (?1, ?2, ?3, ?4, ?5)
                "#,
            )?;
            let mut insert_vec =
                tx.prepare_cached("INSERT INTO chunks_vec (rowid, embedding) VALUES (?1, ?2)")?;

            for (chunk, vec) in chunks.iter().zip(all_vectors.iter()) {
                insert_chunk.execute(params![
                    rel_path,
                    chunk.chunk_index as i64,
                    chunk.heading,
                    chunk.chunk_text,
                    note_snapshot.content_hash,
                ])?;
                let chunk_id = tx.last_insert_rowid();
                let vec_bytes = f32_to_vec_bytes(vec);
                insert_vec.execute(params![chunk_id, vec_bytes])?;
            }
        }

        tx.commit()?;
        Ok(chunks.len())
    }

    fn ensure_vec_table_tx(tx: &Transaction<'_>, model_id: &str, dim: usize) -> Result<()> {
        let stored_model = Self::get_meta_conn(tx, "embed_model")?;
        let stored_dim: Option<usize> = Self::get_meta_conn(tx, "embed_dim")?
            .and_then(|s| s.parse::<usize>().ok());
        let has_vec = Self::has_vec_table_conn(tx)?;

        if !has_vec || stored_model.as_deref() != Some(model_id) || stored_dim != Some(dim) {
            tx.execute_batch("DROP TABLE IF EXISTS chunks_vec; DELETE FROM note_chunks;")?;
            tx.execute(
                &format!("CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[{dim}])"),
                [],
            )
            .context("Failed to create sqlite-vec `chunks_vec` virtual table")?;

            tx.execute(
                "INSERT INTO kb_meta(key, value) VALUES('embed_model', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![model_id],
            )?;
            tx.execute(
                "INSERT INTO kb_meta(key, value) VALUES('embed_dim', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![dim.to_string()],
            )?;
        }

        Ok(())
    }

    fn has_vec_table_conn(conn: &Connection) -> Result<bool> {
        let exists: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks_vec' LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(exists.is_some())
    }

    fn get_meta_conn(conn: &Connection, key: &str) -> Result<Option<String>> {
        conn.query_row(
            "SELECT value FROM kb_meta WHERE key = ?1",
            params![key],
            |r| r.get(0),
        )
        .optional()
        .map_err(Into::into)
    }

    fn delete_note_chunks_tx(tx: &Transaction<'_>, rel_path: &str) -> Result<()> {
        if Self::has_vec_table_conn(tx)? {
            let mut stmt =
                tx.prepare_cached("SELECT id FROM note_chunks WHERE note_path = ?1")?;
            let ids: Vec<i64> = stmt
                .query_map(params![rel_path], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if !ids.is_empty() {
                let mut del_vec =
                    tx.prepare_cached("DELETE FROM chunks_vec WHERE rowid = ?1")?;
                for id in ids {
                    del_vec.execute(params![id])?;
                }
            }
        }
        tx.execute(
            "DELETE FROM note_chunks WHERE note_path = ?1",
            params![rel_path],
        )?;
        Ok(())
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

        // Invalidate stale vector chunks for this note only if `note_chunks` does not already hold
        // up-to-date vectors for `parsed.content_hash` (preserves embeddings across schema upgrades).
        let chunks_current: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM note_chunks WHERE note_path = ?1 AND content_hash = ?2 LIMIT 1",
                params![rel_path, parsed.content_hash],
                |r| r.get(0),
            )
            .optional()?;
        if chunks_current.is_none() {
            Self::delete_note_chunks_tx(tx, rel_path)?;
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

        let fts_title = if parsed.aliases.is_empty() {
            parsed.title.clone()
        } else {
            format!("{} {}", parsed.title, parsed.aliases.join(" "))
        };
        let tags_text = parsed.tags.join(" ");
        tx.execute(
            "INSERT INTO notes_fts (rowid, path, title, tags_text, content) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![rowid, rel_path, fts_title, tags_text, parsed.content],
        )?;

        tx.execute("DELETE FROM links WHERE source_path = ?1", params![rel_path])?;
        if !parsed.links.is_empty() {
            let mut link_stmt = tx.prepare_cached(
                "INSERT INTO links (source_path, target_note, raw_link) VALUES (?1, ?2, ?3)",
            )?;
            for link in &parsed.links {
                link_stmt.execute(params![rel_path, link.target_note, link.raw_link])?;
            }
        }

        tx.execute("DELETE FROM tags WHERE note_path = ?1", params![rel_path])?;
        if !parsed.tags.is_empty() {
            let mut tag_stmt =
                tx.prepare_cached("INSERT INTO tags (note_path, tag) VALUES (?1, ?2)")?;
            for tag in &parsed.tags {
                tag_stmt.execute(params![rel_path, tag])?;
            }
        }

        tx.execute(
            "DELETE FROM note_aliases WHERE note_path = ?1",
            params![rel_path],
        )?;
        if !parsed.aliases.is_empty() {
            let mut alias_stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO note_aliases (note_path, alias) VALUES (?1, ?2)",
            )?;
            for alias in &parsed.aliases {
                alias_stmt.execute(params![rel_path, alias])?;
            }
        }

        tx.execute("DELETE FROM tasks WHERE note_path = ?1", params![rel_path])?;
        if !parsed.tasks.is_empty() {
            let mut task_stmt = tx.prepare_cached(
                "INSERT OR REPLACE INTO tasks (note_path, line, completed, text, tags_text, heading, due, priority, recurrence, scheduled, start_date, done_date) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            )?;
            for task in &parsed.tasks {
                let task_tags_str = task.tags.join(" ");
                task_stmt.execute(params![
                    rel_path,
                    task.line as i64,
                    i64::from(task.completed),
                    task.text,
                    task_tags_str,
                    task.heading,
                    task.due,
                    task.priority,
                    task.recurrence,
                    task.scheduled,
                    task.start_date,
                    task.done_date,
                ])?;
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

        Self::delete_note_chunks_tx(tx, rel_path)?;
        tx.execute("DELETE FROM notes_fts WHERE rowid = ?1", params![rowid])?;
        tx.execute("DELETE FROM links WHERE source_path = ?1", params![rel_path])?;
        tx.execute("DELETE FROM tags WHERE note_path = ?1", params![rel_path])?;
        tx.execute(
            "DELETE FROM note_aliases WHERE note_path = ?1",
            params![rel_path],
        )?;
        tx.execute("DELETE FROM tasks WHERE note_path = ?1", params![rel_path])?;
        tx.execute("DELETE FROM notes WHERE path = ?1", params![rel_path])?;
        Ok(true)
    }

    /// Resolve a user-supplied note path (exact path, missing `.md`, case-insensitive, unique stem, or frontmatter `aliases`).
    pub(crate) fn resolve_note_path_conn(conn: &Connection, input: &str) -> Result<Option<String>> {
        let norm = normalize_rel_path_input(input);
        if norm.is_empty() {
            return Ok(None);
        }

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

        let suffix = format!("/{}", with_md.to_lowercase());
        let mut stmt = conn.prepare(
            "SELECT path FROM notes WHERE LOWER(path) LIKE ?1 ORDER BY LENGTH(path) ASC LIMIT 1",
        )?;
        let pattern = format!("%{suffix}");
        if let Some(matched) = stmt
            .query_row(params![pattern], |r| r.get::<_, String>(0))
            .optional()?
        {
            return Ok(Some(matched));
        }

        // Frontmatter `aliases` resolution (Obsidian standard)
        let alias_candidate = strip_md_suffix(&norm).trim();
        if !alias_candidate.is_empty() {
            let alias_match = conn
                .query_row(
                    "SELECT note_path FROM note_aliases WHERE LOWER(alias) = LOWER(?1) ORDER BY LENGTH(note_path) ASC LIMIT 1",
                    params![alias_candidate],
                    |r| r.get::<_, String>(0),
                )
                .optional()?;
            if alias_match.is_some() {
                return Ok(alias_match);
            }
        }

        Ok(None)
    }

    /// Unfiltered convenience wrapper for FTS5 lexical search (`bm25`).
    #[allow(dead_code)]
    pub fn search_notes(&self, query: &str, limit: Option<usize>) -> Result<Vec<SearchHit>> {
        self.search_notes_filtered(query, limit, &SearchFilter::default())
    }

    /// Scoped FTS5 lexical search with optional `folder`, `tags`, and `updated_after` filters.
    pub fn search_notes_filtered(
        &self,
        query: &str,
        limit: Option<usize>,
        filter: &SearchFilter,
    ) -> Result<Vec<SearchHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let effective_limit = limit.unwrap_or(10).clamp(1, 100);
        let conn = self.lock_conn()?;

        let cleaned_raw = trimmed.trim_start_matches('#');
        let hits = match Self::execute_fts_query(&conn, cleaned_raw, effective_limit, filter) {
            Ok(hits) => hits,
            Err(_) => {
                let fallback = sanitize_fts5_query(trimmed);
                if fallback.is_empty() {
                    return Ok(Vec::new());
                }
                Self::execute_fts_query(&conn, &fallback, effective_limit, filter)?
            }
        };

        // For natural-language multi-word queries without explicit FTS5 operators/quotes,
        // fall back to BM25-ranked `OR` matching when strict implicit `AND` returns 0 hits.
        if hits.is_empty() && !has_explicit_fts_operators(trimmed) {
            if let Some(or_query) = sanitize_fts5_or_query(trimmed) {
                return Self::execute_fts_query(&conn, &or_query, effective_limit, filter);
            }
        }

        Ok(hits)
    }

    fn execute_fts_query(
        conn: &Connection,
        fts_query: &str,
        limit: usize,
        filter: &SearchFilter,
    ) -> Result<Vec<SearchHit>> {
        let sql_limit = if filter.is_active() {
            (limit * 20).clamp(200, 5000)
        } else {
            limit
        };

        let mut stmt = conn.prepare(
            r#"
            SELECT
                n.path,
                n.title,
                snippet(notes_fts, 3, '»', '«', '…', 32) AS snippet,
                n.headings_json,
                n.updated_at
            FROM notes_fts
            JOIN notes n ON n.rowid = notes_fts.rowid
            WHERE notes_fts MATCH ?1
            ORDER BY bm25(notes_fts, 2.0, 5.0, 3.0, 1.0)
            LIMIT ?2
            "#,
        )?;

        let rows = stmt.query_map(params![fts_query, sql_limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
            ))
        })?;

        let mut hits = Vec::new();
        for row in rows {
            let (path, title, snippet, headings_json, updated_at) = row?;
            let tags = Self::fetch_tags_for_note(conn, &path)?;
            if !note_matches_filter(&path, &tags, updated_at, filter) {
                continue;
            }
            let headings = parse_formatted_headings(&headings_json);

            hits.push(SearchHit {
                path,
                title,
                snippet,
                tags,
                headings,
            });

            if hits.len() >= limit {
                break;
            }
        }

        Ok(hits)
    }

    /// Unfiltered convenience wrapper for `sqlite-vec` KNN vector similarity search.
    #[allow(dead_code)]
    pub fn semantic_search(
        &self,
        query: &str,
        limit: Option<usize>,
        embedder: &dyn Embedder,
    ) -> Result<Vec<SemanticHit>> {
        self.semantic_search_filtered(query, limit, embedder, &SearchFilter::default())
    }

    /// Scoped `sqlite-vec` KNN vector similarity search with optional folder/tag/date filters.
    pub fn semantic_search_filtered(
        &self,
        query: &str,
        limit: Option<usize>,
        embedder: &dyn Embedder,
        filter: &SearchFilter,
    ) -> Result<Vec<SemanticHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let effective_limit = limit.unwrap_or(10).clamp(1, 100);
        let query_vec = embedder.embed_query(trimmed)?;
        let query_bytes = f32_to_vec_bytes(&query_vec);

        let conn = self.lock_conn()?;
        if !Self::has_vec_table_conn(&conn)? {
            return Ok(Vec::new());
        }

        if let Some(stored_dim) =
            Self::get_meta_conn(&conn, "embed_dim")?.and_then(|d| d.parse::<usize>().ok())
        {
            if stored_dim != query_vec.len() {
                bail!(
                    "Query vector dimension ({}) does not match indexed sqlite-vec dimension ({stored_dim})",
                    query_vec.len()
                );
            }
        }

        let fetch_k = if filter.is_active() {
            (effective_limit * 16).clamp(64, 1000)
        } else {
            (effective_limit * 4).clamp(16, 200)
        };

        let mut stmt = conn.prepare(
            r#"
            SELECT
                c.note_path,
                n.title,
                c.heading,
                c.chunk_text,
                v.distance,
                n.updated_at
            FROM chunks_vec v
            JOIN note_chunks c ON c.id = v.rowid
            JOIN notes n ON n.path = c.note_path
            WHERE v.embedding MATCH ?1 AND k = ?2
            ORDER BY v.distance ASC
            "#,
        )?;

        let rows = stmt.query_map(params![query_bytes, fetch_k as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, f64>(4)?,
                r.get::<_, i64>(5)?,
            ))
        })?;

        let mut seen_notes = HashSet::new();
        let mut hits = Vec::with_capacity(effective_limit);

        for row in rows {
            let (path, title, heading, chunk_text, dist, updated_at) = row?;
            if seen_notes.contains(&path) {
                continue;
            }
            let tags = Self::fetch_tags_for_note(&conn, &path)?;
            if !note_matches_filter(&path, &tags, updated_at, filter) {
                continue;
            }
            seen_notes.insert(path.clone());

            let cos_sim = (1.0 - (dist * dist) / 2.0).clamp(-1.0, 1.0) as f32;
            let similarity = (cos_sim * 10000.0).round() / 10000.0;
            let snippet = truncate_concise_snippet(&chunk_text, 280);

            hits.push(SemanticHit {
                path,
                title,
                heading,
                similarity,
                snippet,
                tags,
            });

            if hits.len() >= effective_limit {
                break;
            }
        }

        Ok(hits)
    }

    /// Unfiltered convenience wrapper for Hybrid RRF search.
    #[allow(dead_code)]
    pub fn hybrid_search(
        &self,
        query: &str,
        limit: Option<usize>,
        embedder: Option<&dyn Embedder>,
    ) -> Result<Vec<HybridHit>> {
        self.hybrid_search_filtered(query, limit, embedder, &SearchFilter::default())
    }

    /// Scoped Hybrid RRF search with optional `folder`, `tags`, and `updated_after` filters.
    pub fn hybrid_search_filtered(
        &self,
        query: &str,
        limit: Option<usize>,
        embedder: Option<&dyn Embedder>,
        filter: &SearchFilter,
    ) -> Result<Vec<HybridHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        let effective_limit = limit.unwrap_or(10).clamp(1, 100);
        let pool_size = (effective_limit * 3).clamp(20, 100);

        let fts_hits = self.search_notes_filtered(trimmed, Some(pool_size), filter)?;
        let sem_hits = match embedder {
            Some(emb) => match self.semantic_search_filtered(trimmed, Some(pool_size), emb, filter)
            {
                Ok(hits) => hits,
                Err(err) => {
                    tracing::warn!(
                        "Semantic leg in hybrid_search failed, falling back to FTS5: {err:#}"
                    );
                    Vec::new()
                }
            },
            None => Vec::new(),
        };

        const RRF_K: f32 = 60.0;
        let mut merged: HashMap<String, HybridHit> = HashMap::new();

        for (idx, fts) in fts_hits.into_iter().enumerate() {
            let rank = idx + 1;
            let rrf = 1.0 / (RRF_K + rank as f32);
            merged.insert(
                fts.path.clone(),
                HybridHit {
                    path: fts.path,
                    title: fts.title,
                    heading: None,
                    rrf_score: rrf,
                    fts_rank: Some(rank),
                    semantic_rank: None,
                    snippet: fts.snippet,
                    tags: fts.tags,
                    headings: fts.headings,
                },
            );
        }

        for (idx, sem) in sem_hits.into_iter().enumerate() {
            let rank = idx + 1;
            let rrf = 1.0 / (RRF_K + rank as f32);

            if let Some(existing) = merged.get_mut(&sem.path) {
                existing.rrf_score += rrf;
                existing.semantic_rank = Some(rank);
                if existing.heading.is_none() {
                    existing.heading = sem.heading;
                }
            } else {
                let headings = {
                    let conn = self.lock_conn()?;
                    let h_json: String = conn
                        .query_row(
                            "SELECT headings_json FROM notes WHERE path = ?1",
                            params![sem.path],
                            |r| r.get(0),
                        )
                        .optional()?
                        .unwrap_or_else(|| "[]".to_string());
                    parse_formatted_headings(&h_json)
                };

                merged.insert(
                    sem.path.clone(),
                    HybridHit {
                        path: sem.path,
                        title: sem.title,
                        heading: sem.heading,
                        rrf_score: rrf,
                        fts_rank: None,
                        semantic_rank: Some(rank),
                        snippet: sem.snippet,
                        tags: sem.tags,
                        headings,
                    },
                );
            }
        }

        let mut results: Vec<HybridHit> = merged.into_values().collect();
        results.sort_by(|a, b| {
            b.rrf_score
                .partial_cmp(&a.rrf_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
        });

        for hit in &mut results {
            hit.rrf_score = (hit.rrf_score * 10000.0).round() / 10000.0;
        }
        results.truncate(effective_limit);
        Ok(results)
    }

    /// Phase 1 Tool: `get_note_outline(path)`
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

    /// Phase 1 Tool: `read_note(path, heading)`
    pub fn read_note(&self, path: &str, heading: Option<&str>) -> Result<Option<NoteContent>> {
        self.read_note_with_options(path, heading, false)
    }

    /// Read a note (or heading section) with optional recursive Obsidian transclusion (`![[Note#Heading]]`) expansion.
    pub fn read_note_with_options(
        &self,
        path: &str,
        heading: Option<&str>,
        expand_embeds: bool,
    ) -> Result<Option<NoteContent>> {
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

        let (selected_heading, base_content) = match heading.map(str::trim).filter(|h| !h.is_empty()) {
            Some(target_heading) => {
                let section = extract_section(&full_content, target_heading).ok_or_else(|| {
                    anyhow!(
                        "Heading '{}' not found in note '{}'",
                        target_heading,
                        resolved_path
                    )
                })?;
                (Some(target_heading.to_string()), section)
            }
            None => (None, full_content.clone()),
        };

        let final_content = if expand_embeds {
            let mut visited = HashSet::new();
            visited.insert((
                resolved_path.clone(),
                selected_heading.as_ref().map(|h| h.to_lowercase()),
            ));
            Self::expand_transclusions_conn(
                &conn,
                &resolved_path,
                &full_content,
                &base_content,
                &mut visited,
                0,
            )?
        } else {
            base_content
        };

        Ok(Some(NoteContent {
            path: resolved_path,
            title,
            heading: selected_heading,
            content: final_content,
        }))
    }

    fn expand_transclusions_conn(
        conn: &Connection,
        current_path: &str,
        current_full_content: &str,
        content: &str,
        visited: &mut HashSet<(String, Option<String>)>,
        depth: usize,
    ) -> Result<String> {
        const MAX_EMBED_DEPTH: usize = 3;
        if depth >= MAX_EMBED_DEPTH || !content.contains("![[") {
            return Ok(content.to_string());
        }

        let mut out_lines = Vec::new();
        let mut active_fence: Option<(char, usize)> = None;

        for line in content.lines() {
            if is_code_fence_toggle(line, &mut active_fence) || active_fence.is_some() {
                out_lines.push(line.to_string());
                continue;
            }
            if !line.contains("![[") {
                out_lines.push(line.to_string());
                continue;
            }

            out_lines.push(Self::expand_line_embeds_conn(
                conn,
                current_path,
                current_full_content,
                line,
                visited,
                depth,
            )?);
        }

        Ok(out_lines.join("\n"))
    }

    fn expand_line_embeds_conn(
        conn: &Connection,
        current_path: &str,
        current_full_content: &str,
        line: &str,
        visited: &mut HashSet<(String, Option<String>)>,
        depth: usize,
    ) -> Result<String> {
        let bytes = line.as_bytes();
        let mut out = String::with_capacity(line.len());
        let mut i = 0usize;

        while i < bytes.len() {
            // Skip inline code spans untouched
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

            // Detect `![[...]]`
            if i + 2 < bytes.len()
                && bytes[i] == b'!'
                && bytes[i + 1] == b'['
                && bytes[i + 2] == b'['
            {
                if let Some(rel_close) = line[i + 3..].find("]]") {
                    let inner = &line[i + 3..i + 3 + rel_close];
                    if !inner.contains('[') && !inner.contains(']') {
                        if let Some((target_opt, heading_opt)) = parse_embed_inner(inner) {
                            let resolved_embed = match target_opt {
                                Some(ref target_name) => {
                                    if let Some(target_path) =
                                        Self::resolve_note_path_conn(conn, target_name)?
                                    {
                                        let target_full: Option<String> = conn
                                            .query_row(
                                                "SELECT content FROM notes WHERE path = ?1",
                                                params![target_path],
                                                |r| r.get(0),
                                            )
                                            .optional()?;
                                        target_full.map(|body| (target_path, body))
                                    } else {
                                        None
                                    }
                                }
                                None => Some((
                                    current_path.to_string(),
                                    current_full_content.to_string(),
                                )),
                            };

                            if let Some((target_path, target_full_body)) = resolved_embed {
                                let visit_key = (
                                    target_path.clone(),
                                    heading_opt.as_ref().map(|h| h.to_lowercase()),
                                );
                                if !visited.contains(&visit_key) {
                                    let extracted_opt = match &heading_opt {
                                        Some(h) => extract_section(&target_full_body, h),
                                        None => Some(target_full_body.trim_end().to_string()),
                                    };
                                    if let Some(extracted_text) = extracted_opt {
                                        visited.insert(visit_key.clone());
                                        let expanded_nested = Self::expand_transclusions_conn(
                                            conn,
                                            &target_path,
                                            &target_full_body,
                                            &extracted_text,
                                            visited,
                                            depth + 1,
                                        )?;
                                        visited.remove(&visit_key);

                                        let label = match &heading_opt {
                                            Some(h) => format!("{target_path}#{h}"),
                                            None => target_path,
                                        };
                                        if !out.is_empty() && !out.ends_with('\n') {
                                            out.push('\n');
                                        }
                                        out.push_str(&format!(
                                            "<!-- embed: {label} -->\n{expanded_nested}\n<!-- /embed -->"
                                        ));
                                        i = i + 3 + rel_close + 2;
                                        if i < bytes.len() {
                                            out.push('\n');
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }

        Ok(out)
    }

    /// Phase 1 Tool: `get_neighbors(path)`
    pub fn get_neighbors(&self, path: &str) -> Result<Option<NoteNeighbors>> {
        let conn = self.lock_conn()?;
        let Some(resolved_path) = Self::resolve_note_path_conn(&conn, path)? else {
            return Ok(None);
        };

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

        let path_no_ext = strip_md_suffix(&resolved_path).to_lowercase();
        let file_stem = Path::new(&resolved_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&path_no_ext)
            .to_lowercase();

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
                  OR LOWER(l.target_note) IN (
                      SELECT LOWER(alias) FROM note_aliases WHERE note_path = ?1
                  )
              )
            ORDER BY l.source_path ASC
            "#,
        )?;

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

    /// Phase 1 Tool: `list_tags()`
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

    pub(crate) fn fetch_tags_for_note(conn: &Connection, note_path: &str) -> Result<Vec<String>> {
        let mut stmt =
            conn.prepare_cached("SELECT tag FROM tags WHERE note_path = ?1 ORDER BY tag ASC")?;
        let tags = stmt
            .query_map(params![note_path], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(tags)
    }

    pub(crate) fn fetch_aliases_for_note(
        conn: &Connection,
        note_path: &str,
    ) -> Result<Vec<String>> {
        let mut stmt = conn.prepare_cached(
            "SELECT alias FROM note_aliases WHERE note_path = ?1 ORDER BY rowid ASC",
        )?;
        let aliases = stmt
            .query_map(params![note_path], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(aliases)
    }

    /// Phase 5 Feature #1: Query Markdown tasks (`- [ ]` / `- [x]`) across the vault with
    /// optional status, folder, tag (inline task tag OR note tag), note path, and text filters.
    pub fn query_tasks(&self, q: &TaskQuery) -> Result<Vec<TaskItem>> {
        let status_filter: Option<bool> = match q.status.as_deref().map(str::trim) {
            None | Some("") => Some(false),
            Some(s)
                if s.eq_ignore_ascii_case("open")
                    || s.eq_ignore_ascii_case("todo")
                    || s.eq_ignore_ascii_case("incomplete") =>
            {
                Some(false)
            }
            Some(s) if s.eq_ignore_ascii_case("completed") || s.eq_ignore_ascii_case("done") => {
                Some(true)
            }
            Some(s) if s.eq_ignore_ascii_case("all") => None,
            Some(other) => bail!(
                "Invalid task status '{other}': expected 'open', 'completed', or 'all'"
            ),
        };

        let limit = q.limit.unwrap_or(50).clamp(1, 500);
        let conn = self.lock_conn()?;

        let resolved_note = match q.note_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(p) => match Self::resolve_note_path_conn(&conn, p)? {
                Some(resolved) => Some(resolved),
                None => return Ok(Vec::new()),
            },
            None => None,
        };

        let folder_prefix = q
            .folder
            .as_deref()
            .map(|f| normalize_rel_path_input(f).trim_end_matches('/').to_lowercase())
            .filter(|f| !f.is_empty());

        let required_tag = q
            .tag
            .as_deref()
            .and_then(crate::parser::normalize_tag);

        let text_needle = q
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let mut stmt = conn.prepare(
            r#"
            SELECT t.note_path, n.title, t.line, t.completed, t.text, t.tags_text, t.heading,
                   t.due, t.priority, t.recurrence, t.scheduled, t.start_date, t.done_date
            FROM tasks t
            JOIN notes n ON n.path = t.note_path
            ORDER BY t.completed ASC, (t.due IS NULL) ASC, t.due ASC, n.updated_at DESC, t.note_path ASC, t.line ASC
            "#,
        )?;

        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)? as usize,
                r.get::<_, i64>(3)? != 0,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Option<String>>(7)?,
                r.get::<_, Option<String>>(8)?,
                r.get::<_, Option<String>>(9)?,
                r.get::<_, Option<String>>(10)?,
                r.get::<_, Option<String>>(11)?,
                r.get::<_, Option<String>>(12)?,
            ))
        })?;

        let mut note_tags_cache: HashMap<String, Vec<String>> = HashMap::new();
        let mut results = Vec::new();

        for row in rows {
            let (
                note_path,
                note_title,
                line,
                completed,
                text,
                tags_text,
                heading,
                due,
                priority,
                recurrence,
                scheduled,
                start_date,
                done_date,
            ) = row?;

            if let Some(ref before) = q.due_before {
                match due.as_deref() {
                    Some(d) if d <= before.trim() => {}
                    _ => continue,
                }
            }
            if let Some(ref want) = q.priority {
                if priority.as_deref() != Some(want.trim().to_lowercase().as_str()) {
                    continue;
                }
            }
            if let Some(want_recurring) = q.recurring {
                if recurrence.is_some() != want_recurring {
                    continue;
                }
            }

            if let Some(want_done) = status_filter {
                if completed != want_done {
                    continue;
                }
            }

            if let Some(ref target_note) = resolved_note {
                if &note_path != target_note {
                    continue;
                }
            }

            if let Some(ref prefix) = folder_prefix {
                let lower_path = note_path.to_lowercase();
                let with_slash = format!("{prefix}/");
                if !lower_path.starts_with(&with_slash) && &lower_path != prefix {
                    continue;
                }
            }

            let inline_tags: Vec<String> = tags_text
                .split_whitespace()
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();

            if let Some(ref req_tag) = required_tag {
                let has_inline = inline_tags.iter().any(|t| t == req_tag);
                let has_note_tag = if has_inline {
                    true
                } else {
                    let ntags = match note_tags_cache.get(&note_path) {
                        Some(cached) => cached,
                        None => {
                            let fetched = Self::fetch_tags_for_note(&conn, &note_path)?;
                            note_tags_cache.entry(note_path.clone()).or_insert(fetched)
                        }
                    };
                    ntags.iter().any(|t| t == req_tag)
                };
                if !has_inline && !has_note_tag {
                    continue;
                }
            }

            if let Some(ref needle) = text_needle {
                let in_text = text.to_lowercase().contains(needle);
                let in_heading = heading
                    .as_ref()
                    .is_some_and(|h| h.to_lowercase().contains(needle));
                if !in_text && !in_heading {
                    continue;
                }
            }

            results.push(TaskItem {
                path: note_path,
                note_title,
                line,
                completed,
                text,
                heading,
                tags: inline_tags,
                due,
                priority,
                recurrence,
                scheduled,
                start_date,
                done_date,
            });

            if results.len() >= limit {
                break;
            }
        }

        Ok(results)
    }

    /// Temporal memory query: list notes modified within the last `days` (default 7) or since `since` (ISO-8601 / `YYYY-MM-DD`).
    pub fn get_recent_notes(
        &self,
        days: Option<u64>,
        since: Option<&str>,
        folder: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<RecentNoteItem>> {
        let cutoff = if let Some(s) = since.map(str::trim).filter(|s| !s.is_empty()) {
            parse_flexible_timestamp(s)?
        } else {
            let d = days.unwrap_or(7).clamp(1, 3650);
            unix_timestamp_secs().saturating_sub((d as i64) * 86_400)
        };

        let folder_prefix = folder
            .map(|f| normalize_rel_path_input(f).trim_end_matches('/').to_lowercase())
            .filter(|f| !f.is_empty());
        let limit = limit.unwrap_or(20).clamp(1, 200);

        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT path, title, headings_json, content, updated_at FROM notes WHERE updated_at >= ?1 ORDER BY updated_at DESC, path ASC",
        )?;
        let rows = stmt.query_map(params![cutoff], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
            ))
        })?;

        let mut results = Vec::new();
        for row in rows {
            let (path, title, headings_json, content, updated_at_unix) = row?;
            if let Some(ref prefix) = folder_prefix {
                let lower = path.to_lowercase();
                let with_slash = format!("{prefix}/");
                if !lower.starts_with(&with_slash) && &lower != prefix {
                    continue;
                }
            }
            let tags = Self::fetch_tags_for_note(&conn, &path)?;
            let headings = parse_formatted_headings(&headings_json);
            let excerpt = truncate_concise_snippet(&content, 220);
            let updated_at = chrono::DateTime::from_timestamp(updated_at_unix, 0)
                .map(|dt| dt.to_rfc3339())
                .unwrap_or_else(|| updated_at_unix.to_string());

            results.push(RecentNoteItem {
                path,
                title,
                updated_at,
                updated_at_unix,
                tags,
                headings,
                excerpt,
            });
            if results.len() >= limit {
                break;
            }
        }
        Ok(results)
    }

    /// Force a full clean re-parse and optional vector rebuild of the entire vault (`mnemos reindex`).
    pub fn force_reindex_vault(
        &self,
        config: &AppConfig,
        embedder: Option<&dyn Embedder>,
    ) -> Result<(SyncStats, EmbedSyncStats)> {
        {
            let mut conn = self.lock_conn()?;
            let tx = conn.transaction()?;
            tx.execute_batch(
                r#"
                DROP TABLE IF EXISTS chunks_vec;
                DELETE FROM note_chunks;
                DELETE FROM notes_fts;
                DELETE FROM links;
                DELETE FROM tags;
                DELETE FROM note_aliases;
                DELETE FROM tasks;
                DELETE FROM notes;
                DELETE FROM attachments_fts;
                DELETE FROM attachments;
                DELETE FROM kb_meta WHERE key IN ('embed_model', 'embed_dim');
                "#,
            )?;
            tx.commit()?;
        }

        let sync_stats = self.sync_vault(config)?;
        let embed_stats = match embedder {
            Some(emb) => self.sync_missing_embeddings(emb)?,
            None => EmbedSyncStats::default(),
        };
        Ok((sync_stats, embed_stats))
    }

    /// Collect SQLite, FTS5, `sqlite-vec`, and index health metrics (`mnemos doctor` & `mnemos stats`).
    pub fn health_info(&self) -> Result<DbHealthInfo> {
        let conn = self.lock_conn()?;
        let sqlite_version: String =
            conn.query_row("SELECT sqlite_version()", [], |r| r.get(0))?;
        let sqlite_vec_version: String =
            conn.query_row("SELECT vec_version()", [], |r| r.get(0))?;
        let journal_mode: String =
            conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?;
        let schema_version = Self::get_meta_conn(&conn, "schema_version")?
            .unwrap_or_else(|| "1".to_string());
        let embed_model = Self::get_meta_conn(&conn, "embed_model")?;
        let embed_dim = Self::get_meta_conn(&conn, "embed_dim")?
            .and_then(|s| s.parse::<usize>().ok());

        let total_notes: usize =
            conn.query_row("SELECT COUNT(*) FROM notes", [], |r| r.get::<_, i64>(0))? as usize;
        let total_attachments: usize = conn
            .query_row("SELECT COUNT(*) FROM attachments", [], |r| r.get::<_, i64>(0))?
            as usize;
        let total_aliases: usize = conn
            .query_row("SELECT COUNT(*) FROM note_aliases", [], |r| r.get::<_, i64>(0))?
            as usize;
        let total_tasks: usize =
            conn.query_row("SELECT COUNT(*) FROM tasks", [], |r| r.get::<_, i64>(0))? as usize;
        let completed_tasks: usize = conn.query_row(
            "SELECT COUNT(*) FROM tasks WHERE completed = 1",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let open_tasks = total_tasks.saturating_sub(completed_tasks);
        let embedded_chunks: usize = conn
            .query_row("SELECT COUNT(*) FROM note_chunks", [], |r| r.get::<_, i64>(0))?
            as usize;

        Ok(DbHealthInfo {
            sqlite_version,
            sqlite_vec_version,
            journal_mode,
            schema_version,
            total_notes,
            total_attachments,
            total_aliases,
            total_tasks,
            open_tasks,
            completed_tasks,
            embedded_chunks,
            embed_model,
            embed_dim,
        })
    }
}

fn parse_formatted_headings(headings_json: &str) -> Vec<String> {
    let parsed_headings: Vec<Heading> = serde_json::from_str(headings_json).unwrap_or_default();
    parsed_headings
        .into_iter()
        .map(|h| format!("{} {}", "#".repeat(h.level as usize), h.text))
        .collect()
}

fn truncate_concise_snippet(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let prefix: String = trimmed.chars().take(max_chars).collect();
    format!("{}…", prefix.trim_end())
}

pub(crate) fn strip_md_suffix(path: &str) -> &str {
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

fn has_explicit_fts_operators(raw: &str) -> bool {
    raw.contains('"')
        || raw.contains('*')
        || raw
            .split_whitespace()
            .any(|w| matches!(w, "AND" | "OR" | "NOT" | "NEAR"))
}

fn sanitize_fts5_or_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| tok.len() >= 2)
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect();
    if tokens.len() >= 2 {
        Some(tokens.join(" OR "))
    } else {
        None
    }
}

fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn file_mtime_secs(path: &Path) -> i64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or_else(unix_timestamp_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::mock::MockEmbedder;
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

        assert!(!db.upsert_if_changed("projects/kb.md", note1)?);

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

        let outline = db
            .get_note_outline("projects/kb.md")?
            .expect("outline exists");
        assert_eq!(outline.title, "Phase 1 Vectorless KB");
        assert_eq!(outline.headings.len(), 2);

        let sec = db
            .read_note("projects/kb.md", Some("Graph Queries"))?
            .expect("note exists");
        assert_eq!(
            sec.content,
            "## Graph Queries\n\nSupports wikilinks and #knowledge-graph traversal."
        );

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
    fn test_phase2_sqlite_vec_semantic_and_hybrid_rrf_search() -> Result<()> {
        let db = KnowledgeDb::open_in_memory()?;
        let embedder = MockEmbedder;

        db.upsert_if_changed(
            "health/circadian-rhythm.md",
            "# Circadian Biology\n\n## Melatonin Protocol\n\nEvening light hygiene improves deep rest and prevents insomnia.",
        )?;
        db.upsert_if_changed(
            "systems/async-runtime.md",
            "# Systems Engineering\n\n## Tokio Concurrency\n\nZero-cost borrow checking with cargo and rust async tasks.",
        )?;
        db.upsert_if_changed(
            "ai/vector-index.md",
            "# AI Retrieval\n\n## Embedding Storage\n\nCombining sqlite storage with neural vector similarity for LLM agents.",
        )?;

        let stats = db.sync_missing_embeddings(&embedder)?;
        assert_eq!(stats.notes_embedded, 3);
        assert!(stats.chunks_embedded >= 3);

        // Second sync skips already-embedded unchanged notes!
        let stats2 = db.sync_missing_embeddings(&embedder)?;
        assert_eq!(stats2.notes_embedded, 0);

        // Pure semantic search: query "sleep" has ZERO exact keyword match in `circadian-rhythm.md`
        // (which uses "melatonin", "rest", "insomnia"), yet `sqlite-vec` KNN retrieves it #1!
        assert!(db.search_notes("sleep", None)?.is_empty());
        let sem_hits = db.semantic_search("how to improve sleep quality", Some(3), &embedder)?;
        assert!(!sem_hits.is_empty());
        assert_eq!(sem_hits[0].path, "health/circadian-rhythm.md");
        assert_eq!(sem_hits[0].heading.as_deref(), Some("Melatonin Protocol"));

        // Hybrid RRF search fuses FTS5 + sqlite-vec rankings cleanly!
        let hybrid = db.hybrid_search("sqlite semantic embedding", Some(3), Some(&embedder))?;
        assert!(!hybrid.is_empty());
        assert_eq!(hybrid[0].path, "ai/vector-index.md");
        assert!(hybrid[0].fts_rank.is_some());
        assert!(hybrid[0].semantic_rank.is_some());

        // Deleting a note also purges its vectors from `chunks_vec`!
        db.delete_note("health/circadian-rhythm.md")?;
        let after_del = db.semantic_search("sleep", Some(3), &embedder)?;
        assert!(after_del.iter().all(|h| h.path != "health/circadian-rhythm.md"));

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

        let backlink_sources: Vec<&str> = neighbors
            .backlinks
            .iter()
            .map(|b| b.source_path.as_str())
            .collect();
        assert_eq!(
            backlink_sources,
            vec!["Daily/2026-12-28.md", "Reference/SQLite FTS5.md"]
        );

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
                deleted: 0,
                attachments_indexed: 0,
                attachments_unchanged: 0,
                attachments_deleted: 0,
            }
        );

        let stats2 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats2,
            SyncStats {
                indexed: 0,
                unchanged: 2,
                deleted: 0,
                attachments_indexed: 0,
                attachments_unchanged: 0,
                attachments_deleted: 0,
            }
        );

        fs::remove_file(vault.join("notes/b.md"))?;
        fs::write(
            vault.join("notes/a.md"),
            "# Note A Updated\nHello #alpha #updated",
        )?;

        let stats3 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats3,
            SyncStats {
                indexed: 1,
                unchanged: 0,
                deleted: 1,
                attachments_indexed: 0,
                attachments_unchanged: 0,
                attachments_deleted: 0,
            }
        );
        assert!(db.get_note_outline("notes/b.md")?.is_none());

        Ok(())
    }

    #[test]
    fn test_pdf_attachment_sync_search_and_paginated_read() -> Result<()> {
        let tmp = TempDir::new()?;
        let vault = tmp.path();
        fs::create_dir_all(vault.join("Attachments"))?;

        let pdf_bytes = crate::pdf::build_simple_pdf_bytes(
            "Quarterly Architecture Review",
            &[
                "Mnemos indexes PDF attachments using SQLite FTS5 for rapid retrieval.",
                "Page two explains recurrence rules and vector embeddings.",
            ],
        )?;
        fs::write(vault.join("Attachments/review.pdf"), &pdf_bytes)?;

        let cfg = AppConfig::new(vault.to_path_buf(), None)?;
        let db = KnowledgeDb::open(&cfg.db_path)?;

        let s1 = db.sync_vault(&cfg)?;
        assert_eq!(s1.attachments_indexed, 1);
        assert_eq!(s1.attachments_unchanged, 0);

        let s2 = db.sync_vault(&cfg)?;
        assert_eq!(s2.attachments_indexed, 0);
        assert_eq!(s2.attachments_unchanged, 1);

        let hits = db.search_attachments("FTS5 retrieval", Some("Attachments"), Some("pdf"), Some(5))?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].path, "Attachments/review.pdf");
        assert_eq!(hits[0].title, "Quarterly Architecture Review");
        assert_eq!(hits[0].page_count, 2);

        let doc = db
            .read_attachment("review.pdf", Some(0), Some(500))?
            .expect("should resolve PDF by filename");
        assert_eq!(doc.path, "Attachments/review.pdf");
        assert!(doc.content.contains("recurrence rules"));
        assert!(!doc.truncated);

        fs::remove_file(vault.join("Attachments/review.pdf"))?;
        let s3 = db.sync_vault(&cfg)?;
        assert_eq!(s3.attachments_deleted, 1);
        assert!(db.search_attachments("FTS5", None, None, Some(5))?.is_empty());

        Ok(())
    }

    #[test]
    fn test_v1_3_ignore_globs_canvas_recent_notes_and_rename_tag() -> Result<()> {
        let tmp = TempDir::new()?;
        let vault = tmp.path();
        fs::create_dir_all(vault.join("Public"))?;
        fs::create_dir_all(vault.join("Private"))?;
        fs::create_dir_all(vault.join("Boards"))?;

        fs::write(
            vault.join("Public/Launch.md"),
            "---\ntitle: Launch\ntags: [project/old]\n---\n# Launch\nTrack #project/old and #project/old/api.\n```\n#project/old\n```\n",
        )?;
        fs::write(
            vault.join("Private/Secrets.md"),
            "# Top Secret\nNever index this password.\n",
        )?;
        fs::write(
            vault.join("Boards/Roadmap.canvas"),
            r##"{"nodes":[{"id":"1","type":"text","text":"Q4 Architecture Canvas"}],"edges":[]}"##,
        )?;

        let mut cfg = AppConfig::new(vault.to_path_buf(), None)?;
        cfg.ignore_patterns = vec!["private/**".to_string()];
        let db = KnowledgeDb::open(&cfg.db_path)?;

        let stats = db.sync_vault(&cfg)?;
        assert_eq!(stats.indexed, 1);
        assert_eq!(stats.attachments_indexed, 1);
        assert!(db.search_notes("password", Some(5))?.is_empty());

        // Canvas search
        let canvas_hits = db.search_attachments("Architecture Canvas", None, Some("canvas"), Some(5))?;
        assert_eq!(canvas_hits.len(), 1);
        assert_eq!(canvas_hits[0].file_type, "canvas");

        // Recent notes
        let recent = db.get_recent_notes(Some(7), None, Some("Public"), Some(10))?;
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].path, "Public/Launch.md");

        // rename_tag dry-run + real run
        let preview = crate::writer::rename_tag(&cfg, &db, None, "project/old", "archive/v1", true, true)?;
        assert_eq!(preview.notes_updated, 1);
        assert!(preview.dry_run);

        let res = crate::writer::rename_tag(&cfg, &db, None, "project/old", "archive/v1", true, false)?;
        assert_eq!(res.notes_updated, 1);
        assert_eq!(res.occurrences_replaced, 3); // 1 frontmatter + 2 inline (code fence untouched)

        let updated = fs::read_to_string(vault.join("Public/Launch.md"))?;
        assert!(updated.contains("#archive/v1"));
        assert!(updated.contains("#archive/v1/api"));
        assert!(updated.contains("```\n#project/old\n```"));

        // Ignored path write guard
        assert!(cfg.resolve_safe_write_md_path("Private/NewSecret.md").is_err());

        Ok(())
    }
}
