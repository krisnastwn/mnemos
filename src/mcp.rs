use std::sync::Arc;

use rmcp::{
    ErrorData as McpError, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars::{self, JsonSchema},
    tool, tool_handler, tool_router,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::config::AppConfig;
use crate::db::KnowledgeDb;
use crate::embed::Embedder;
use crate::writer::{
    SectionEditMode, append_note, create_note, delete_vault_note, update_frontmatter,
    update_note_section,
};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchNotesParams {
    /// Search query string (keywords, phrases, or natural language).
    pub query: String,
    /// Maximum number of results to return (default: 10, max: 100).
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct NotePathParams {
    /// Vault-relative path to the Markdown note (e.g. "Projects/Architecture.md" or note name).
    pub path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ReadNoteParams {
    /// Vault-relative path to the Markdown note (e.g. "Projects/Architecture.md" or note name).
    pub path: String,
    /// Optional Markdown heading name. If provided, returns only the content under that heading section.
    pub heading: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CreateNoteParams {
    /// Vault-relative path for the new Markdown note (e.g. "Projects/Roadmap.md"). `.md` is appended automatically if omitted.
    pub path: String,
    /// Markdown body content for the note.
    pub content: String,
    /// Optional YAML frontmatter fields as a JSON object (e.g. `{"title": "Roadmap", "tags": ["rust", "ai"]}`).
    pub frontmatter: Option<Map<String, Value>>,
    /// Set `true` to overwrite if the note already exists (default: `false`).
    pub overwrite: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AppendNoteParams {
    /// Vault-relative path to the existing Markdown note.
    pub path: String,
    /// Markdown content to append at the end of the note.
    pub content: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UpdateSectionParams {
    /// Vault-relative path to the existing Markdown note.
    pub path: String,
    /// Target Markdown heading name (e.g. "Tasks" or "## Tasks").
    pub heading: String,
    /// Markdown content to apply to the target section.
    pub content: String,
    /// Edit mode: `"append"` (default), `"prepend"`, or `"replace"`.
    pub mode: Option<String>,
    /// If `true` and `heading` does not exist yet, appends a new section at the end of the note (default: `false`).
    pub create_if_missing: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UpdateFrontmatterParams {
    /// Vault-relative path to the existing Markdown note.
    pub path: String,
    /// Key-value properties to set or overwrite in YAML frontmatter.
    pub set: Option<Map<String, Value>>,
    /// Frontmatter property keys to remove.
    pub remove: Option<Vec<String>>,
    /// Tags to add to frontmatter `tags` (normalized without `#`).
    pub add_tags: Option<Vec<String>>,
    /// Tags to remove from frontmatter `tags`.
    pub remove_tags: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DeleteNoteParams {
    /// Vault-relative path to the note to delete.
    pub path: String,
    /// Move the note safely into Obsidian's `<vault>/.trash/` folder instead of permanent deletion (default: `true`).
    pub move_to_trash: Option<bool>,
}

/// Mnemos MCP Server exposing Phase 1 (FTS5 + Graph), Phase 2 (`sqlite-vec` Hybrid), and Phase 3 (Write-Back) tools.
#[derive(Clone)]
pub struct MnemosServer {
    config: AppConfig,
    db: KnowledgeDb,
    embedder: Option<Arc<dyn Embedder>>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl MnemosServer {
    pub fn new(
        config: AppConfig,
        db: KnowledgeDb,
        embedder: Option<Arc<dyn Embedder>>,
    ) -> Self {
        Self {
            config,
            db,
            embedder,
            tool_router: Self::tool_router(),
        }
    }

    // =========================================================================
    // Phase 1: Lexical FTS5 Search, Outlines, Targeted Section Read & Graph
    // =========================================================================

    #[tool(
        name = "search_notes",
        description = "Fast lexical full-text search across the Obsidian vault using SQLite FTS5 (`bm25`). Returns concise metadata (path, title, snippet, tags, headings) without dumping full note bodies.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn search_notes(
        &self,
        Parameters(params): Parameters<SearchNotesParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let hits =
            tokio::task::spawn_blocking(move || db.search_notes(&params.query, params.limit))
                .await
                .map_err(internal_join_err)?
                .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    #[tool(
        name = "get_note_outline",
        description = "Get a note's title, YAML frontmatter, tags, and structured Markdown headings hierarchy without reading the full note body.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn get_note_outline(
        &self,
        Parameters(params): Parameters<NotePathParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let path_arg = params.path;
        let outline = tokio::task::spawn_blocking({
            let path_arg = path_arg.clone();
            move || db.get_note_outline(&path_arg)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?
        .ok_or_else(|| note_not_found_err(&path_arg))?;

        serde_json::to_string(&outline).map_err(internal_json_err)
    }

    #[tool(
        name = "read_note",
        description = "Read a note from the Obsidian vault. Pass an optional `heading` to extract only that specific heading section (until the next heading of the same or higher level) for maximum token efficiency.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn read_note(
        &self,
        Parameters(params): Parameters<ReadNoteParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let path_arg = params.path;
        let heading_arg = params.heading;

        let note = tokio::task::spawn_blocking({
            let path_arg = path_arg.clone();
            move || db.read_note(&path_arg, heading_arg.as_deref())
        })
        .await
        .map_err(internal_join_err)?
        .map_err(|err| McpError::invalid_params(err.to_string(), None))?
        .ok_or_else(|| note_not_found_err(&path_arg))?;

        serde_json::to_string(&note).map_err(internal_json_err)
    }

    #[tool(
        name = "get_neighbors",
        description = "Explore the Obsidian Knowledge Graph around a note: returns both outgoing [[wikilinks]] (with resolved vault paths) and incoming backlinks.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn get_neighbors(
        &self,
        Parameters(params): Parameters<NotePathParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let path_arg = params.path;
        let neighbors = tokio::task::spawn_blocking({
            let path_arg = path_arg.clone();
            move || db.get_neighbors(&path_arg)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?
        .ok_or_else(|| note_not_found_err(&path_arg))?;

        serde_json::to_string(&neighbors).map_err(internal_json_err)
    }

    #[tool(
        name = "list_tags",
        description = "List all unique tags across the Obsidian vault with their note counts, sorted by count descending.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn list_tags(&self) -> Result<String, McpError> {
        let db = self.db.clone();
        let tags = tokio::task::spawn_blocking(move || db.list_tags())
            .await
            .map_err(internal_join_err)?
            .map_err(internal_db_err)?;

        serde_json::to_string(&tags).map_err(internal_json_err)
    }

    // =========================================================================
    // Phase 2: `sqlite-vec` Semantic KNN & Reciprocal Rank Fusion Hybrid Search
    // =========================================================================

    #[tool(
        name = "semantic_search",
        description = "Vector similarity search across note sections using `sqlite-vec` KNN embeddings. Finds conceptually related notes and headings even when exact keywords differ (requires `--embed-url` / `MNEMOS_EMBED_URL`).",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn semantic_search(
        &self,
        Parameters(params): Parameters<SearchNotesParams>,
    ) -> Result<String, McpError> {
        let Some(emb) = self.embedder.clone() else {
            return Err(McpError::invalid_params(
                "Semantic vector search is not configured. Start `mnemos` with `--embed-url` (or `MNEMOS_EMBED_URL`), or use `search_notes` / `hybrid_search`.",
                None,
            ));
        };

        let db = self.db.clone();
        let hits = tokio::task::spawn_blocking(move || {
            db.semantic_search(&params.query, params.limit, emb.as_ref())
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    #[tool(
        name = "hybrid_search",
        description = "Hybrid Reciprocal Rank Fusion (RRF) search combining SQLite FTS5 lexical `bm25` ranking with `sqlite-vec` semantic vector similarity. Automatically falls back to FTS5 if embeddings are disabled.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn hybrid_search(
        &self,
        Parameters(params): Parameters<SearchNotesParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let emb = self.embedder.clone();
        let hits = tokio::task::spawn_blocking(move || {
            db.hybrid_search(&params.query, params.limit, emb.as_deref())
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    // =========================================================================
    // Phase 3: Safe Agentic Vault Write-Back Tools
    // =========================================================================

    #[tool(
        name = "create_note",
        description = "Create a new Markdown note inside the Obsidian vault with optional structured YAML frontmatter, immediately indexing it into SQLite FTS5, Knowledge Graph, and `sqlite-vec`.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn create_note_tool(
        &self,
        Parameters(params): Parameters<CreateNoteParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            create_note(
                &cfg,
                &db,
                emb.as_ref(),
                &params.path,
                &params.content,
                params.frontmatter,
                params.overwrite.unwrap_or(false),
            )
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }

    #[tool(
        name = "append_note",
        description = "Append Markdown text to the end of an existing note in the Obsidian vault and re-index immediately.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn append_note_tool(
        &self,
        Parameters(params): Parameters<AppendNoteParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            append_note(&cfg, &db, emb.as_ref(), &params.path, &params.content)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }

    #[tool(
        name = "update_note_section",
        description = "Surgically `append`, `prepend`, or `replace` content under a specific Markdown heading section without rewriting the entire note.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn update_note_section_tool(
        &self,
        Parameters(params): Parameters<UpdateSectionParams>,
    ) -> Result<String, McpError> {
        let mode = SectionEditMode::parse(params.mode.as_deref())
            .map_err(|e| McpError::invalid_params(e.to_string(), None))?;

        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            update_note_section(
                &cfg,
                &db,
                emb.as_ref(),
                &params.path,
                &params.heading,
                &params.content,
                mode,
                params.create_if_missing.unwrap_or(false),
            )
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }

    #[tool(
        name = "update_frontmatter",
        description = "Safely merge/remove YAML frontmatter properties and tags on an existing note without modifying its Markdown body.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn update_frontmatter_tool(
        &self,
        Parameters(params): Parameters<UpdateFrontmatterParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            update_frontmatter(
                &cfg,
                &db,
                emb.as_ref(),
                &params.path,
                params.set,
                params.remove,
                params.add_tags,
                params.remove_tags,
            )
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }

    #[tool(
        name = "delete_note",
        description = "Delete a note from the Obsidian vault. By default (`move_to_trash: true`), safely moves the note into Obsidian's `.trash/` directory and removes it from FTS5, Graph, and `sqlite-vec`.",
        annotations(
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn delete_note_tool(
        &self,
        Parameters(params): Parameters<DeleteNoteParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();

        let res = tokio::task::spawn_blocking(move || {
            delete_vault_note(&cfg, &db, &params.path, params.move_to_trash.unwrap_or(true))
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for MnemosServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Mnemos: Token-efficient Obsidian Knowledge Base MCP server. Search via `hybrid_search`, `search_notes` (FTS5), or `semantic_search` (`sqlite-vec`); inspect structure with `get_note_outline`, `get_neighbors`, and `list_tags`; read sections via `read_note(path, heading)`; write back safely using `create_note`, `update_note_section`, `append_note`, `update_frontmatter`, and `delete_note`.",
        )
    }
}

fn note_not_found_err(path: &str) -> McpError {
    McpError::invalid_params(format!("Note not found in vault: '{path}'"), None)
}

fn write_op_err(err: anyhow::Error) -> McpError {
    McpError::invalid_params(format!("{err:#}"), None)
}

fn internal_db_err(err: anyhow::Error) -> McpError {
    McpError::internal_error(format!("Database query error: {err:#}"), None)
}

fn internal_join_err(err: tokio::task::JoinError) -> McpError {
    McpError::internal_error(format!("Background worker error: {err}"), None)
}

fn internal_json_err(err: serde_json::Error) -> McpError {
    McpError::internal_error(format!("JSON serialization error: {err}"), None)
}
