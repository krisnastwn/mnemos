# Mnemos

**Mnemos** is a lightweight, high-performance, single-binary Rust **Model Context Protocol (MCP)** server that turns any local Obsidian vault into an **S-Tier Second Brain & Agentic Memory** — combining **SQLite FTS5**, **`[[wikilink]]` & `#tag` Multi-Hop Knowledge Graph**, **`sqlite-vec` Hybrid Vector Search**, **Dataview-Style Frontmatter Queries**, **Native `obsidian://` MCP Resources**, **Real-Time File Watching**, and **Safe Link-Aware Write-Back**.

## Core Capabilities

- **Single-Binary & Zero External Services:** Embedded SQLite (`rusqlite` bundled) + statically compiled **`sqlite-vec`** (`vec0` KNN vector search) + **FTS5** (`bm25` lexical ranking + snippets).
- **Scoped Hybrid RRF Search:** Combines FTS5 keyword matches with section-aware `sqlite-vec` semantic similarity using **Reciprocal Rank Fusion** ($k=60$), with optional `folder`, `tags`, and `updated_after` filters. Works with **local Ollama** or any OpenAI-compatible embedding endpoint (and degrades gracefully to FTS5-only when unconfigured).
- **Dataview-Style Structured Queries (`query_notes`):** Query YAML frontmatter properties (`where_eq`, `where_contains`), tags, folders, and modification timestamps with custom frontmatter sorting (`frontmatter:priority:asc`, `updated_desc`).
- **Multi-Hop Knowledge Graph & Vault Health:** 1-hop neighbors (`get_neighbors`), multi-hop BFS + shortest connecting path (`traverse_graph`), and vault health audits (`analyze_vault`: folder stats, **orphan notes**, **unresolved/dangling `[[wikilinks]]`**, and **top hub notes**).
- **Link-Refactoring Write-Back & Episodic Memory:** Surgical heading edits (`update_note_section`), frontmatter/tag patching (`update_frontmatter`), **`move_note` with automatic vault-wide `[[wikilink]]` refactoring** (ignoring code blocks while preserving `#anchors` and `|aliases`), timestamped daily memory logging (`append_daily_note`), and safe `.trash/` deletion (`delete_note`).
- **Native `obsidian://` MCP Resources:** Exposes `obsidian://vault/overview`, `obsidian://note/{path}` (with top 100 recent notes pre-listed for instant `@mention` UI pickers), and `obsidian://tag/{tag}`.
- **Tasks, Aliases, PDF/Canvas Attachments & Transclusion:** `query_tasks` / `toggle_task` with full Obsidian Tasks-plugin metadata (`📅` due, `🔺⏫🔼🔽⏬` priority, `🔁` recurrence, `⏳` scheduled, `🛫` start, `✅` done), incremental **PDF & Obsidian `.canvas` text extraction + FTS5 search** (`search_attachments`, `read_attachment`), temporal memory (`get_recent_notes`), atomic vault-wide `rename_tag`, frontmatter `aliases` resolved across the whole graph, `read_note(expand_embeds=true)` for `![[Note#Heading]]`, one-shot `build_context_pack` RAG, and 3 native MCP Prompts (`synthesize-topic`, `vault-gardening`, `weekly-review`).
- **Security & Privacy Controls:** `--read-only` (`MNEMOS_READ_ONLY=1`) disables all write/refactor MCP tools; `--ignore "Private/**,Finance/**"` (`MNEMOS_IGNORE`) excludes sensitive folders/globs from indexing, watching, and writes.
- **Strict `stdio` Hygiene:** All `tracing` logs go strictly to `stderr` so `stdout` stays 100% clean for MCP JSON-RPC frames.

## Install

```bash
# Homebrew (macOS & Linux)
brew tap krisnastwn/mnemos https://github.com/krisnastwn/mnemos
brew install mnemos

# Cargo (from GitHub)
cargo install --git https://github.com/krisnastwn/mnemos
```

### Prebuilt Binaries ([GitHub Releases](https://github.com/krisnastwn/mnemos/releases/latest))

**macOS — Apple Silicon (`aarch64` / M-series)**
```bash
curl -fsSL -o mnemos https://github.com/krisnastwn/mnemos/releases/download/v1.3.0/mnemos-v1.3.0-aarch64-apple-darwin && chmod +x mnemos
```

**macOS — Intel (`x86_64`)**
```bash
curl -fsSL -o mnemos https://github.com/krisnastwn/mnemos/releases/download/v1.3.0/mnemos-v1.3.0-x86_64-apple-darwin && chmod +x mnemos
```

**Linux — ARM64 (`aarch64` / Raspberry Pi, Graviton, Oracle ARM VPS)**
```bash
curl -fsSL -o mnemos https://github.com/krisnastwn/mnemos/releases/download/v1.3.0/mnemos-v1.3.0-aarch64-unknown-linux-gnu && chmod +x mnemos
```

**Linux — Intel/AMD (`x86_64`)**
```bash
curl -fsSL -o mnemos https://github.com/krisnastwn/mnemos/releases/download/v1.3.0/mnemos-v1.3.0-x86_64-unknown-linux-gnu && chmod +x mnemos
```

**Windows — Intel/AMD (`x86_64`, PowerShell)**
```powershell
Invoke-WebRequest -Uri https://github.com/krisnastwn/mnemos/releases/download/v1.3.0/mnemos-v1.3.0-x86_64-pc-windows-msvc.exe -OutFile mnemos.exe
```

`.sha256` checksum files for all platforms are attached to each release.

## Build & Test

```bash
# Run full unit & integration test suite
cargo test

# Build optimized single-file release binary
cargo build --release
```

The compiled binary is produced at `./target/release/mnemos`.

## CLI Usage & Environment Variables

```bash
mnemos --vault /path/to/Vault            # same as `mnemos serve`
mnemos doctor --vault /path/to/Vault     # diagnose SQLite/FTS5/sqlite-vec/embedding endpoint
mnemos stats  --vault /path/to/Vault     # vault health report
mnemos reindex --vault /path/to/Vault    # full clean rebuild
mnemos bench --notes 2000 --pdfs 50      # run built-in large-vault benchmark
```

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
| `--read-only` | `MNEMOS_READ_ONLY` | `false` | Disable all write/refactor MCP tools (read-only RAG mode) |
| `--ignore <GLOB>` | `MNEMOS_IGNORE` | *(None)* | Comma-separated/repeatable relative globs excluded from index & writes (e.g. `Private/**,Finance/**`) |

## MCP Client Configuration

### Option A: Zero-Config Lexical + Graph + Dataview + Write-Back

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

### Hermes Agent (Nous Research) & other MCP clients

Mnemos is a standard `stdio` MCP server, so any MCP-capable client works. For Hermes Agent, add to `~/.hermes/config.yaml` (then `/reload-mcp`):

```yaml
mcp_servers:
  mnemos:
    command: "/absolute/path/to/mnemos"
    args: ["--vault", "/Users/you/Documents/ObsidianVault"]
```

Claude Desktop / Claude Code use the JSON `mcpServers` format shown above (`claude mcp add mnemos -- /path/to/mnemos --vault /path/to/vault`).

## Exposed MCP Tools (24 Tools) & MCP Resources

### Search & Structured Query (4 Tools)
1. **`hybrid_search(query, limit?, folder?, tags?, updated_after?)`** — Reciprocal Rank Fusion combining FTS5 `bm25` + `sqlite-vec` KNN.
2. **`search_notes(query, limit?, folder?, tags?, updated_after?)`** — Fast lexical SQLite FTS5 search with contextual snippets.
3. **`semantic_search(query, limit?, folder?, tags?, updated_after?)`** — Pure `sqlite-vec` KNN vector similarity across note sections.
4. **`query_notes(folder?, tags?, where_eq?, where_contains?, updated_after?, updated_before?, sort_by?, limit?)`** — Obsidian Dataview-style frontmatter & metadata query.

### Inspection, Multi-Hop Graph & Vault Gardening (6 Tools)
5. **`get_note_outline(path)`** — Title, frontmatter, tags, and heading hierarchy without full body text.
6. **`read_note(path, heading?)`** — Targeted heading section extraction or full note body.
7. **`get_neighbors(path)`** — 1-hop outgoing `[[wikilinks]]` (with resolved vault paths) and incoming backlinks.
8. **`traverse_graph(path, target_path?, max_depth?)`** — Multi-hop BFS neighborhood (1–5 hops) + shortest connecting path between two notes.
9. **`analyze_vault(max_items?)`** — Folder counts, orphan notes, unresolved dangling `[[wikilinks]]` ranked by mention count, and top hub notes.
10. **`list_tags()`** — All unique normalized tags sorted by note count descending.

### Safe Write-Back, Backlink Refactoring & Episodic Memory (7 Tools)
11. **`create_note(path, content, frontmatter?, overwrite?)`** — Creates a new `.md` note with optional YAML frontmatter.
12. **`append_note(path, content)`** — Appends Markdown text to an existing note.
13. **`update_note_section(path, heading, content, mode?, create_if_missing?)`** — Surgically `append`, `prepend`, or `replace` a target heading section.
14. **`update_frontmatter(path, set?, remove?, add_tags?, remove_tags?)`** — Merges/removes YAML frontmatter keys and tags cleanly.
15. **`move_note(from_path, to_path, update_backlinks?, overwrite?)`** — Moves/renames a note and automatically updates `[[wikilinks]]` across all backlinking notes.
16. **`append_daily_note(entry, heading?, folder?, date?, tags?, prepend_timestamp?)`** — Logs timestamped episodic agent memories or journal entries into `Daily/YYYY-MM-DD.md`.
17. **`delete_note(path, move_to_trash?)`** — Safely moves a note to `<vault>/.trash/` by default and cleans all indexes.

### Tasks, Temporal Memory, Attachments & Refactoring (7 Tools)
18. **`query_tasks(status?, folder?, tag?, note_path?, query?, due_before?, priority?, recurring?, limit?)`** — Open/completed Markdown checkboxes with file line numbers; parses Obsidian Tasks-plugin `📅` due dates, `🔺⏫🔼🔽⏬` priorities, `🔁` recurrence rules, `⏳` scheduled, `🛫` start, and `✅` done dates.
19. **`toggle_task(path, line? | task_text?, completed?)`** — Flip a single checkbox line and re-index.
20. **`build_context_pack(query, max_tokens?, folder?, tags?, include_neighbors?)`** — Token-budgeted cited context in one call.
21. **`search_attachments(query, folder?, file_type?, limit?)`** — SQLite FTS5 full-text search across indexed `.pdf` and Obsidian `.canvas` attachments with concise snippets (`file_type`: `"pdf"` or `"canvas"`).
22. **`read_attachment(path, offset?, max_chars?)`** — Token-safe paginated text reader for indexed `.pdf` and `.canvas` attachments.
23. **`get_recent_notes(days?, since?, folder?, limit?)`** — Temporal memory query returning notes created/modified in the last `N` days (or since a timestamp) with tags, headings, and short excerpts.
24. **`rename_tag(old_tag, new_tag, include_nested?, dry_run?)`** — Atomically rename `#old_tag` (and nested `#old_tag/*` children) across YAML frontmatter and Markdown bodies vault-wide (skipping code blocks), with `dry_run` preview.

`read_note` also accepts `expand_embeds` (recursive `![[...]]` transclusion, depth 3, cycle-safe).

## Large-Vault Benchmark

Measured locally with `mnemos bench` (`--release`, macOS `x86_64`, single binary, SQLite WAL + FTS5 + `lopdf`):

| Metric | 2,000 Notes + 50 PDFs | 5,000 Notes + 50 PDFs |
| :--- | ---: | ---: |
| **Cold full index** | `674.6 ms` (~2,965 notes/sec) | `1,568.1 ms` (~3,189 notes/sec) |
| **Warm startup (0 changes)** | `71.9 ms` | `178.9 ms` |
| **Single-note incremental upsert** | `1.27 ms` | `1.53 ms` |
| **FTS5 `search_notes` (avg / p95)** | `1.26 ms` / `3.27 ms` | `2.51 ms` / `7.22 ms` |
| **PDF `search_attachments` (avg)** | `0.12 ms` | `0.13 ms` |
| **`query_tasks` (due + priority + recurrence)** | `4.97 ms` | `12.86 ms` |
| **`analyze_vault`** | `9.16 ms` | `23.39 ms` |
| **`traverse_graph` (depth 2)** | `7.83 ms` | `19.15 ms` |
| **`build_context_pack` (2k tokens + neighbors)** | `21.32 ms` | `50.63 ms` |
| **SQLite DB size** | `7.82 MB` | `19.11 MB` |

### Native MCP Prompts
`synthesize-topic`, `vault-gardening`, `weekly-review`.

### Native MCP Resources (`obsidian://`)
- **`obsidian://vault/overview`** — Live JSON health & structure overview of the vault.
- **`obsidian://note/{path}`** — Direct Markdown read of any vault note (100 most recent notes pre-populated in `resources/list`).
- **`obsidian://tag/{tag}`** — Lists all notes carrying `#tag`.
