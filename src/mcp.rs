use rmcp::{
    ErrorData as McpError, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars::{self, JsonSchema},
    tool, tool_handler, tool_router,
};
use serde::Deserialize;

use crate::db::KnowledgeDb;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchNotesParams {
    /// FTS5 full-text search query (supports keywords, quoted phrases, AND/OR, prefix*, or natural terms).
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

/// Mnemos MCP Server exposing token-efficient Obsidian Knowledge Base tools.
#[derive(Clone)]
pub struct MnemosServer {
    db: KnowledgeDb,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl MnemosServer {
    pub fn new(db: KnowledgeDb) -> Self {
        Self {
            db,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        name = "search_notes",
        description = "Full-text search across the Obsidian vault using SQLite FTS5. Returns concise metadata (path, title, snippet, tags, headings) without dumping full note bodies.",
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
        let hits = tokio::task::spawn_blocking(move || db.search_notes(&params.query, params.limit))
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
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for MnemosServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Mnemos: Token-efficient Obsidian Knowledge Base MCP server. Start with `search_notes` or `list_tags`, inspect structure via `get_note_outline` or `get_neighbors`, and fetch targeted sections with `read_note(path, heading)`.",
        )
    }
}

fn note_not_found_err(path: &str) -> McpError {
    McpError::invalid_params(format!("Note not found in vault: '{path}'"), None)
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
