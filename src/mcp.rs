use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{
        Implementation, ListResourceTemplatesResult, ListResourcesResult, PaginatedRequestParams,
        ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, Resource,
        ResourceContents, ResourceTemplate, ServerCapabilities, ServerConfig,
    },
    schemars::{self, JsonSchema},
    service::RequestContext,
    tool, tool_handler, tool_router,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::config::AppConfig;
use crate::db::{KnowledgeDb, SearchFilter, parse_flexible_timestamp};
use crate::embed::Embedder;
use crate::graph::NoteQuery;
use crate::writer::{
    SectionEditMode, append_daily_note, append_note, create_note, delete_vault_note,
    move_vault_note, update_frontmatter, update_note_section,
};

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchNotesParams {
    /// Search query string (keywords, phrases, or natural language).
    pub query: String,
    /// Maximum number of results to return (default: 10, max: 100).
    pub limit: Option<usize>,
    /// Optional vault subfolder scope (e.g. `"Projects"` or `"Projects/AI"`).
    pub folder: Option<String>,
    /// Optional required tags filter (note must carry all listed tags).
    pub tags: Option<Vec<String>>,
    /// Optional minimum modification time (`"YYYY-MM-DD"`, RFC3339, or Unix timestamp).
    pub updated_after: Option<String>,
}

impl SearchNotesParams {
    fn to_filter(&self) -> Result<SearchFilter, McpError> {
        let updated_after = match self.updated_after.as_deref().map(str::trim) {
            Some(s) if !s.is_empty() => Some(
                parse_flexible_timestamp(s)
                    .map_err(|e| McpError::invalid_params(e.to_string(), None))?,
            ),
            _ => None,
        };
        Ok(SearchFilter {
            folder: self.folder.clone(),
            tags: self.tags.clone().unwrap_or_default(),
            updated_after,
        })
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct QueryNotesParams {
    /// Optional vault subfolder scope (e.g. `"Projects"`).
    pub folder: Option<String>,
    /// Optional required tags filter (AND semantics).
    pub tags: Option<Vec<String>>,
    /// Exact match conditions on YAML frontmatter keys (e.g. `{"status": "active", "type": "project"}`).
    pub where_eq: Option<Map<String, Value>>,
    /// Case-insensitive substring match on YAML frontmatter keys (e.g. `{"owner": "krisna"}`).
    pub where_contains: Option<HashMap<String, String>>,
    /// Include only notes updated on/after this date (`"YYYY-MM-DD"`, RFC3339, or Unix timestamp).
    pub updated_after: Option<String>,
    /// Include only notes updated on/before this date (`"YYYY-MM-DD"`, RFC3339, or Unix timestamp).
    pub updated_before: Option<String>,
    /// Sort order: `"updated_desc"` (default), `"updated_asc"`, `"title_asc"`, `"path_asc"`, or `"frontmatter:<key>"` / `"frontmatter:<key>:desc"`.
    pub sort_by: Option<String>,
    /// Maximum number of notes to return (default: 25, max: 200).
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
pub struct TraverseGraphParams {
    /// Starting note path or note name.
    pub path: String,
    /// Optional destination note path/name. When provided, computes the shortest connecting wikilink chain between `path` and `target_path`.
    pub target_path: Option<String>,
    /// Maximum BFS hop depth from `path` (default: 2, max: 5).
    pub max_depth: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AnalyzeVaultParams {
    /// Maximum number of orphan notes, unresolved links, and hub notes to list per category (default: 25, max: 200).
    pub max_items: Option<usize>,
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
pub struct MoveNoteParams {
    /// Existing vault-relative path (or note name) to move/rename.
    pub from_path: String,
    /// New destination vault-relative path (e.g. `"Projects/Architecture.md"`).
    pub to_path: String,
    /// Automatically rewrite `[[wikilinks]]` in all backlinking notes across the vault (default: `true`).
    pub update_backlinks: Option<bool>,
    /// Overwrite destination if a note already exists at `to_path` (default: `false`).
    pub overwrite: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct AppendDailyNoteParams {
    /// Episodic memory, decision, or journal text to log.
    pub entry: String,
    /// Optional target section heading inside the daily note (e.g. `"Agent Memory"` or `"Log"`). Auto-created if missing.
    pub heading: Option<String>,
    /// Daily notes folder inside the vault (default: `"Daily"`).
    pub folder: Option<String>,
    /// Target date in `"YYYY-MM-DD"` format (defaults to today's local date).
    pub date: Option<String>,
    /// Optional extra tags to ensure on the daily note's frontmatter.
    pub tags: Option<Vec<String>>,
    /// Prepend local `[HH:MM]` timestamp bullet to the entry (default: `true`).
    pub prepend_timestamp: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DeleteNoteParams {
    /// Vault-relative path to the note to delete.
    pub path: String,
    /// Move the note safely into Obsidian's `<vault>/.trash/` folder instead of permanent deletion (default: `true`).
    pub move_to_trash: Option<bool>,
}

/// Mnemos MCP Server exposing 17 Knowledge Base tools + native `obsidian://` MCP Resources.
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
    // Search Tools (FTS5, `sqlite-vec` Semantic KNN, Hybrid RRF + Scoped Filters)
    // =========================================================================

    #[tool(
        name = "search_notes",
        description = "Fast lexical full-text search across the Obsidian vault using SQLite FTS5 (`bm25`) with optional `folder`, `tags`, and `updated_after` filters. Returns concise metadata + snippets.",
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
        let filter = params.to_filter()?;
        let db = self.db.clone();
        let hits = tokio::task::spawn_blocking(move || {
            db.search_notes_filtered(&params.query, params.limit, &filter)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    #[tool(
        name = "semantic_search",
        description = "Vector similarity search across note sections using `sqlite-vec` KNN embeddings with optional `folder`, `tags`, and `updated_after` filters (requires `--embed-url` / `MNEMOS_EMBED_URL`).",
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

        let filter = params.to_filter()?;
        let db = self.db.clone();
        let hits = tokio::task::spawn_blocking(move || {
            db.semantic_search_filtered(&params.query, params.limit, emb.as_ref(), &filter)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    #[tool(
        name = "hybrid_search",
        description = "Hybrid Reciprocal Rank Fusion (RRF) search combining SQLite FTS5 `bm25` with `sqlite-vec` semantic similarity, supporting optional `folder`, `tags`, and `updated_after` filters.",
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
        let filter = params.to_filter()?;
        let db = self.db.clone();
        let emb = self.embedder.clone();
        let hits = tokio::task::spawn_blocking(move || {
            db.hybrid_search_filtered(&params.query, params.limit, emb.as_deref(), &filter)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        serde_json::to_string(&hits).map_err(internal_json_err)
    }

    // =========================================================================
    // Structured Query, Outlines, Section Read, Multi-Hop Graph & Vault Health
    // =========================================================================

    #[tool(
        name = "query_notes",
        description = "Obsidian Dataview-style structured query over YAML frontmatter (`where_eq`, `where_contains`), `folder`, `tags`, and modification timestamps (`updated_after`, `updated_before`), with customizable sorting (`updated_desc` for recent notes, `title_asc`, `frontmatter:<key>`).",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn query_notes(
        &self,
        Parameters(params): Parameters<QueryNotesParams>,
    ) -> Result<String, McpError> {
        let updated_after = match params.updated_after.as_deref().map(str::trim) {
            Some(s) if !s.is_empty() => Some(
                parse_flexible_timestamp(s)
                    .map_err(|e| McpError::invalid_params(e.to_string(), None))?,
            ),
            _ => None,
        };
        let updated_before = match params.updated_before.as_deref().map(str::trim) {
            Some(s) if !s.is_empty() => Some(
                parse_flexible_timestamp(s)
                    .map_err(|e| McpError::invalid_params(e.to_string(), None))?,
            ),
            _ => None,
        };

        let q = NoteQuery {
            folder: params.folder,
            tags: params.tags.unwrap_or_default(),
            where_eq: params.where_eq.unwrap_or_default(),
            where_contains: params.where_contains.unwrap_or_default(),
            updated_after,
            updated_before,
            sort_by: params.sort_by,
            limit: params.limit,
        };

        let db = self.db.clone();
        let rows = tokio::task::spawn_blocking(move || db.query_notes(&q))
            .await
            .map_err(internal_join_err)?
            .map_err(internal_db_err)?;

        serde_json::to_string(&rows).map_err(internal_json_err)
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
        description = "Explore the immediate 1-hop Obsidian Knowledge Graph around a note: returns both outgoing [[wikilinks]] (with resolved vault paths) and incoming backlinks.",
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
        name = "traverse_graph",
        description = "Multi-hop BFS traversal (1 to 5 hops) across the Obsidian Knowledge Graph from a starting note, plus optional shortest connecting path discovery to `target_path`.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn traverse_graph(
        &self,
        Parameters(params): Parameters<TraverseGraphParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let start_arg = params.path;
        let target_arg = params.target_path;
        let depth = params.max_depth;

        let traversal = tokio::task::spawn_blocking({
            let start_arg = start_arg.clone();
            move || db.traverse_graph(&start_arg, target_arg.as_deref(), depth)
        })
        .await
        .map_err(internal_join_err)?
        .map_err(|e| McpError::invalid_params(e.to_string(), None))?
        .ok_or_else(|| note_not_found_err(&start_arg))?;

        serde_json::to_string(&traversal).map_err(internal_json_err)
    }

    #[tool(
        name = "analyze_vault",
        description = "Audit vault structure and Knowledge Graph health: folder counts, orphan notes (0 links), unresolved/dangling [[wikilinks]] ranked by mention count, and top connected hub notes.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn analyze_vault(
        &self,
        Parameters(params): Parameters<AnalyzeVaultParams>,
    ) -> Result<String, McpError> {
        let db = self.db.clone();
        let report = tokio::task::spawn_blocking(move || db.analyze_vault(params.max_items))
            .await
            .map_err(internal_join_err)?
            .map_err(internal_db_err)?;

        serde_json::to_string(&report).map_err(internal_json_err)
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
    // Safe Write-Back, Backlink Refactoring (`move_note`) & Episodic Memory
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
        name = "move_note",
        description = "Move or rename a note inside the Obsidian vault and automatically refactor incoming `[[wikilinks]]` across all backlinking notes (preserving `#heading` anchors and `|aliases`).",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn move_note_tool(
        &self,
        Parameters(params): Parameters<MoveNoteParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            move_vault_note(
                &cfg,
                &db,
                emb.as_ref(),
                &params.from_path,
                &params.to_path,
                params.update_backlinks.unwrap_or(true),
                params.overwrite.unwrap_or(false),
            )
        })
        .await
        .map_err(internal_join_err)?
        .map_err(write_op_err)?;

        serde_json::to_string(&res).map_err(internal_json_err)
    }

    #[tool(
        name = "append_daily_note",
        description = "Log an episodic memory, decision, or timestamped entry into today's (or a target `YYYY-MM-DD`) Daily Note under an optional heading section, auto-creating the daily note and heading if missing.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        )
    )]
    async fn append_daily_note_tool(
        &self,
        Parameters(params): Parameters<AppendDailyNoteParams>,
    ) -> Result<String, McpError> {
        let cfg = self.config.clone();
        let db = self.db.clone();
        let emb = self.embedder.clone();

        let res = tokio::task::spawn_blocking(move || {
            append_daily_note(
                &cfg,
                &db,
                emb.as_ref(),
                &params.entry,
                params.heading.as_deref(),
                params.folder.as_deref(),
                params.date.as_deref(),
                params.tags,
                params.prepend_timestamp.unwrap_or(true),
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
            delete_vault_note(
                &cfg,
                &db,
                &params.path,
                params.move_to_trash.unwrap_or(true),
            )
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
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
        .with_server_info(Implementation::new("mnemos", env!("CARGO_PKG_VERSION")))
        .with_instructions(
            "Mnemos: S-Tier Obsidian Knowledge Base & Agentic Memory MCP server. Search via `hybrid_search`, `search_notes`, `semantic_search`, or structured `query_notes`; explore graph & vault health via `get_note_outline`, `get_neighbors`, `traverse_graph`, `analyze_vault`, and `list_tags`; read sections via `read_note(path, heading)` or `obsidian://` resources; write & refactor safely via `create_note`, `update_note_section`, `append_note`, `update_frontmatter`, `move_note`, `append_daily_note`, and `delete_note`.",
        )
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let db = self.db.clone();
        let recent_notes = tokio::task::spawn_blocking(move || {
            db.query_notes(&NoteQuery {
                sort_by: Some("updated_desc".to_string()),
                limit: Some(100),
                ..Default::default()
            })
        })
        .await
        .map_err(internal_join_err)?
        .map_err(internal_db_err)?;

        let mut resources = Vec::with_capacity(recent_notes.len() + 1);
        resources.push(
            Resource::new("obsidian://vault/overview", "Vault Overview")
                .with_title("Obsidian Vault Overview & Graph Health")
                .with_description(
                    "Live summary of vault folders, orphan notes, unresolved wikilinks, and top hub notes",
                )
                .with_mime_type("application/json"),
        );

        for note in recent_notes {
            let encoded_path = percent_encode_uri_path(&note.path);
            let uri = format!("obsidian://note/{encoded_path}");
            let desc = if note.tags.is_empty() {
                format!("Vault note at {}", note.path)
            } else {
                format!("{} [tags: #{}]", note.path, note.tags.join(", #"))
            };
            resources.push(
                Resource::new(uri, note.path)
                    .with_title(note.title)
                    .with_description(desc)
                    .with_mime_type("text/markdown")
                    .with_size(note.size_bytes as u64),
            );
        }

        Ok(ListResourcesResult::with_all_items(resources))
    }

    async fn list_resource_templates(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        let templates = vec![
            ResourceTemplate::new("obsidian://note/{path}", "Obsidian Note by Path")
                .with_title("Obsidian Vault Note")
                .with_description(
                    "Read any Markdown note in the Obsidian vault by relative path or note stem",
                )
                .with_mime_type("text/markdown"),
            ResourceTemplate::new("obsidian://tag/{tag}", "Notes by Tag")
                .with_title("Obsidian Tag Index")
                .with_description("List all notes in the vault carrying a given #tag")
                .with_mime_type("application/json"),
        ];
        Ok(ListResourceTemplatesResult::with_all_items(templates))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let uri = request.uri.trim().to_string();

        if uri == "obsidian://vault/overview" {
            let db = self.db.clone();
            let analysis = tokio::task::spawn_blocking(move || db.analyze_vault(Some(25)))
                .await
                .map_err(internal_join_err)?
                .map_err(internal_db_err)?;
            let json = serde_json::to_string_pretty(&analysis).map_err(internal_json_err)?;
            let contents = ResourceContents::text(json, uri).with_mime_type("application/json");
            return Ok(ReadResourceResult::new(vec![contents]).into());
        }

        if let Some(raw_tag) = uri.strip_prefix("obsidian://tag/") {
            let decoded_tag = percent_decode_uri(raw_tag);
            let db = self.db.clone();
            let notes = tokio::task::spawn_blocking(move || {
                db.query_notes(&NoteQuery {
                    tags: vec![decoded_tag],
                    limit: Some(100),
                    ..Default::default()
                })
            })
            .await
            .map_err(internal_join_err)?
            .map_err(internal_db_err)?;
            let json = serde_json::to_string_pretty(&notes).map_err(internal_json_err)?;
            let contents = ResourceContents::text(json, uri).with_mime_type("application/json");
            return Ok(ReadResourceResult::new(vec![contents]).into());
        }

        if let Some(raw_path) = uri.strip_prefix("obsidian://note/") {
            let decoded_path = percent_decode_uri(raw_path);
            let decoded_for_worker = decoded_path.clone();
            let cfg = self.config.clone();
            let db = self.db.clone();
            let uri_clone = uri.clone();

            let markdown =
                tokio::task::spawn_blocking(move || -> Result<Option<String>, anyhow::Error> {
                    let Some(resolved_rel) = db.resolve_note_path(&decoded_for_worker)? else {
                        return Ok(None);
                    };
                    if let Ok((_rel, abs_path)) = cfg.resolve_safe_write_md_path(&resolved_rel) {
                        if abs_path.is_file() {
                            return Ok(Some(fs::read_to_string(abs_path)?));
                        }
                    }
                    Ok(db
                        .read_full_markdown_resource(&resolved_rel)?
                        .map(|(_, text)| text))
                })
                .await
                .map_err(internal_join_err)?
                .map_err(internal_db_err)?
                .ok_or_else(|| note_not_found_err(&decoded_path))?;

            let contents =
                ResourceContents::text(markdown, uri_clone).with_mime_type("text/markdown");
            return Ok(ReadResourceResult::new(vec![contents]).into());
        }

        Err(McpError::invalid_params(
            format!(
                "Unsupported resource URI '{uri}'. Expected 'obsidian://vault/overview', 'obsidian://note/<path>', or 'obsidian://tag/<tag>'."
            ),
            None,
        ))
    }
}

fn percent_encode_uri_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len() + 8);
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(b as char);
            }
            _ => {
                use std::fmt::Write;
                let _ = write!(&mut out, "%{b:02X}");
            }
        }
    }
    out
}

fn percent_decode_uri(encoded: &str) -> String {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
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
