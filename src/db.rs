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

use crate::config::{
    AppConfig, is_ignored_dir_name, is_markdown_path, normalize_rel_path_input, rel_path_to_posix,
};
use crate::embed::{Embedder, NoteChunk, chunk_parsed_note, f32_to_vec_bytes};
use crate::parser::{
    Heading, ParsedNote, compute_content_hash, extract_section, parse_note,
};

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
            "#,
        )
        .context("Failed to initialize SQLite schema, FTS5, and chunk metadata tables")?;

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
            let frontmatter: Value = serde_json::from_str(&fm_json).unwrap_or_default();
            let headings: Vec<Heading> = serde_json::from_str(&headings_json).unwrap_or_default();

            ParsedNote {
                title,
                frontmatter,
                frontmatter_json: fm_json,
                aliases: Vec::new(),
                headings,
                headings_json,
                links: Vec::new(),
                tags,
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

        // Invalidate stale vector chunks for this note so outdated sections never appear before re-embedding
        Self::delete_note_chunks_tx(tx, rel_path)?;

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
        tx.execute("DELETE FROM notes WHERE path = ?1", params![rel_path])?;
        Ok(true)
    }

    /// Resolve a user-supplied note path (exact path, missing `.md`, case-insensitive, or unique stem).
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
            norm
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
        let matched = stmt
            .query_row(params![pattern], |r| r.get::<_, String>(0))
            .optional()?;
        Ok(matched)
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
                deleted: 0
            }
        );

        let stats2 = db.sync_vault(&cfg)?;
        assert_eq!(
            stats2,
            SyncStats {
                indexed: 0,
                unchanged: 2,
                deleted: 0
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
                deleted: 1
            }
        );
        assert!(db.get_note_outline("notes/b.md")?.is_none());

        Ok(())
    }
}
