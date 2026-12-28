# Mnemos

**Mnemos** is a lightweight, high-performance, single-binary Rust **Model Context Protocol (MCP)** server that turns any local Obsidian vault into a fast, token-efficient Knowledge Base for Agentic AI — combining **SQLite FTS5**, **`[[wikilink]]` & `#tag` Knowledge Graph**, **`sqlite-vec` Hybrid Vector Search**, **Real-Time File Watching**, and **Safe Agentic Write-Back**.

## Features

- **Single-Binary & Zero External Services:** Embedded SQLite (`rusqlite` bundled) + statically compiled **`sqlite-vec`** (`vec0` KNN vector search) + **FTS5** (`bm25` lexical ranking + snippets).
- **Hybrid Reciprocal Rank Fusion (RRF):** Combines exact FTS5 keyword matches with section-aware `sqlite-vec` semantic similarity via any OpenAI-compatible or local **Ollama** embedding endpoint (gracefully degrades to FTS5-only when no embedding endpoint is configured).
- **Obsidian Knowledge Graph:** Extracts YAML frontmatter (`tags`, `aliases`, `title`), Markdown heading hierarchies (`#` to `######`), `[[wikilinks]]` (`[[Note]]`, `[[Note|Alias]]`, `[[Note#Heading]]`), and inline `#tags` (ignoring inline and fenced code blocks).
- **Safe Agentic Write-Back:** Surgical section editing (`append`, `prepend`, `replace`), frontmatter/tag patching, note creation, and Obsidian `.trash/` safe deletion — protected by strict vault path-traversal and symlink guards.
- **Fast Incremental Sync & Live Watcher:** SHA-256 content hashing skips unchanged `.md` files and embeddings; `notify` + `notify-debouncer-mini` updates FTS5, Graph, and `sqlite-vec` in real time.
- **Strict `stdio` Hygiene:** All `tracing` diagnostics write exclusively to `stderr` so `stdout` stays 100% clean for MCP JSON-RPC frames.

## Build & Test

```bash
# Run unit & integration tests (Parser, FTS5, Graph, sqlite-vec RRF, Write-Back guards)
cargo test

# Build optimized single-file release binary
cargo build --release
```

The compiled binary will be located at `./target/release/mnemos`.

## CLI Usage & Environment Variables

```bash
mnemos --vault /path/to/ObsidianVault \
       [--db /optional/custom/path.db] \
       [--embed-url http://localhost:11434/v1/embeddings] \
       [--embed-model nomic-embed-text] \
       [--embed-api-key <KEY>]
```

| Flag | Env Fallback | Default | Description |
| :--- | :--- | :--- | :--- |
| `--vault <PATH>` | — | *(Required)* | Root directory of your local Obsidian vault |
| `--db <PATH>` | — | `<vault>/.mnemos.db` | Path to the SQLite FTS5, Graph & `sqlite-vec` DB |
| `--embed-url <URL>` | `MNEMOS_EMBED_URL` | *(Disabled)* | OpenAI-compatible `/v1/embeddings` or Ollama URL |
| `--embed-model <MODEL>` | `MNEMOS_EMBED_MODEL` | `nomic-embed-text` | Embedding model identifier (auto-detects vector dimension) |
| `--embed-api-key <KEY>` | `MNEMOS_EMBED_API_KEY` / `OPENAI_API_KEY` | *(Optional)* | Bearer token for cloud embedding providers |

## MCP Client Configuration

### Option A: Zero-Config Lexical + Graph + Write-Back (No Embedding Server Needed)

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

### Option B: Full Hybrid Search (`FTS5` + `sqlite-vec` via Local Ollama or Cloud API)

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
        "MNEMOS_EMBED_URL": "http://localhost:11434/v1/embeddings",
        "MNEMOS_EMBED_MODEL": "nomic-embed-text",
        "RUST_LOG": "info"
      }
    }
  }
}
```

*(For OpenAI, DeepInfra, or Gemini, set `MNEMOS_EMBED_URL`, `MNEMOS_EMBED_MODEL`, and `MNEMOS_EMBED_API_KEY`.)*

## Exposed MCP Tools (12 Tools)

### Phase 1: FTS5 Search, Outlines, Section Reading & Knowledge Graph
1. **`search_notes(query, limit?)`** — Fast lexical FTS5 search (`bm25`) returning `path`, `title`, `snippet`, `tags`, and `headings`.
2. **`get_note_outline(path)`** — Returns `title`, `frontmatter`, `tags`, and structured `headings` (`level`, `text`, `line`) without the full body.
3. **`read_note(path, heading?)`** — Reads only the requested `heading` section (until the next heading of same/higher level), or the full note body if omitted.
4. **`get_neighbors(path)`** — Returns `outgoing_links` (with resolved vault paths) and incoming `backlinks`.
5. **`list_tags()`** — Lists all unique normalized tags with note counts, sorted descending.

### Phase 2: `sqlite-vec` Semantic & Hybrid RRF Search
6. **`semantic_search(query, limit?)`** — KNN vector similarity across contextualized heading chunks using `sqlite-vec`.
7. **`hybrid_search(query, limit?)`** — Reciprocal Rank Fusion ($k=60$) combining FTS5 lexical ranking and `sqlite-vec` semantic ranking (gracefully falls back to FTS5 if unconfigured).

### Phase 3: Safe Agentic Vault Write-Back
8. **`create_note(path, content, frontmatter?, overwrite?)`** — Creates a new `.md` note with optional YAML frontmatter and indexes immediately.
9. **`append_note(path, content)`** — Appends Markdown content to the end of an existing note.
10. **`update_note_section(path, heading, content, mode?, create_if_missing?)`** — Surgically `append`, `prepend`, or `replace` a specific heading section without rewriting the whole note.
11. **`update_frontmatter(path, set?, remove?, add_tags?, remove_tags?)`** — Merges/removes YAML frontmatter keys and tags cleanly without touching the note body.
12. **`delete_note(path, move_to_trash?)`** — Safely moves a note to `<vault>/.trash/` by default (`move_to_trash: true`) and purges it from FTS5, Graph, and `sqlite-vec`.
