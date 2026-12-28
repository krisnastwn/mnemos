# Mnemos

**Mnemos** is a lightweight, high-performance, single-binary Rust **Model Context Protocol (MCP)** server that turns any local Obsidian vault into a fast, token-efficient Knowledge Base for Agentic AI.

## Features (Phase 1 MVP)

- **Single-Binary & Zero External Services:** Embedded SQLite (`rusqlite` bundled) with **FTS5** full-text search (`bm25` ranking + contextual snippets).
- **Fast Incremental Startup:** SHA-256 content hashing skips unchanged `.md` files and prunes deleted notes automatically while ignoring `.obsidian/`, `.git/`, `.trash/`, and `node_modules/`.
- **Obsidian Knowledge Graph:** Extracts YAML frontmatter (`tags`, `aliases`, `title`), Markdown heading hierarchies (`#` to `######`), `[[wikilinks]]` (handling `[[Note]]`, `[[Note|Alias]]`, `[[Note#Heading]]`), and inline `#tags` (ignoring inline and fenced code blocks).
- **Real-Time Incremental File Watcher:** Debounced filesystem watcher (`notify` + `notify-debouncer-mini`) keeps SQLite & FTS5 synchronized live as notes are created, edited, renamed, or deleted.
- **Strict `stdio` Hygiene:** All `tracing` diagnostics write exclusively to `stderr` so `stdout` stays 100% clean for MCP JSON-RPC frames.

## Build & Test

```bash
# Run unit tests
cargo test

# Build optimized single-file release binary
cargo build --release
```

The compiled binary will be located at `./target/release/mnemos`.

## CLI Usage

```bash
mnemos --vault /path/to/ObsidianVault [--db /optional/custom/path.db]
```

| Flag | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `--vault <PATH>` | Yes | — | Root directory of your local Obsidian vault |
| `--db <PATH>` | No | `<vault>/.mnemos.db` | Path to the SQLite FTS5 & graph index file |

Set `RUST_LOG=debug` (or `info`, `warn`) to control `stderr` log verbosity.

## MCP Client Configuration

Add `mnemos` to your MCP client config (e.g., Claude Desktop `claude_desktop_config.json`, Cursor, or Antigravity `mcp_config.json`):

```json
{
  "mcpServers": {
    "mnemos": {
      "command": "/absolute/path/to/mnemos",
      "args": [
        "--vault",
        "/Users/you/Documents/ObsidianVault"
      ],
      "env": {
        "RUST_LOG": "info"
      }
    }
  }
}
```

## Exposed Token-Efficient MCP Tools

1. **`search_notes(query, limit?)`** — Runs FTS5 search (default `limit: 10`) and returns concise metadata (`path`, `title`, `snippet`, `tags`, `headings`) without dumping full notes.
2. **`get_note_outline(path)`** — Returns `title`, parsed `frontmatter`, `tags`, and structured `headings` (`level`, `text`, `line`) without the note body.
3. **`read_note(path, heading?)`** — Reads only the requested `heading` section (until the next heading of the same or higher level) when `heading` is provided, or the full note content otherwise.
4. **`get_neighbors(path)`** — Traverses the vault graph, returning `outgoing_links` (with resolved vault paths) and incoming `backlinks`.
5. **`list_tags()`** — Lists all unique normalized tags with note counts, sorted by count descending.

## Modular Roadmap

- **Phase 1 (Current):** SQLite FTS5 + Wikilink/Tag Knowledge Graph + Real-Time Debounced Watcher (`src/config.rs`, `src/parser.rs`, `src/db.rs`, `src/watcher.rs`, `src/mcp.rs`).
- **Phase 2:** Hybrid semantic search via `sqlite-vec` embeddings table keyed on `notes.path` + `content_hash`.
- **Phase 3:** Safe agent write-back tools (note creation, section patching, frontmatter updates).
