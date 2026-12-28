use std::env;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

/// Directories inside an Obsidian vault that should always be skipped and protected from writes.
pub const IGNORED_DIRS: &[&str] = &[".obsidian", ".git", ".trash", "node_modules"];

/// Optional subcommands. Without one, `mnemos --vault <PATH>` runs the MCP stdio server (`serve`).
#[derive(Subcommand, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliCommand {
    /// Run the MCP stdio server (default).
    Serve,
    /// Diagnose vault, SQLite/FTS5/sqlite-vec, index counts and the embedding endpoint.
    Doctor,
    /// Print vault health statistics to stdout.
    Stats,
    /// Force a full clean re-parse and vector rebuild of the vault.
    Reindex,
    /// Generate a synthetic large Obsidian vault and benchmark indexing, FTS5, PDF, tasks, and graph latency.
    Bench {
        /// Number of Markdown notes to generate (default: 1000).
        #[arg(long, default_value_t = 1000)]
        notes: usize,
        /// Number of multi-page PDF attachments to generate (default: 20).
        #[arg(long, default_value_t = 20)]
        pdfs: usize,
        /// Number of repeated search queries for latency measurement (default: 50).
        #[arg(long, default_value_t = 50)]
        queries: usize,
    },
}

/// Command-line arguments for `mnemos`.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "mnemos",
    version,
    about = "Mnemos: Lightweight, token-efficient MCP Knowledge Base server for local Obsidian vaults"
)]
pub struct CliArgs {
    #[command(subcommand)]
    pub command: Option<CliCommand>,

    /// Path to the root of the local Obsidian vault.
    #[arg(long, value_name = "PATH", global = true)]
    pub vault: Option<PathBuf>,

    /// Path to the SQLite index database (defaults to `<vault>/.mnemos.db`).
    #[arg(long, value_name = "PATH", global = true)]
    pub db: Option<PathBuf>,

    /// Optional OpenAI-compatible or Ollama embedding endpoint URL (or set `MNEMOS_EMBED_URL`).
    /// Examples: `http://localhost:11434/v1/embeddings`, `https://api.openai.com/v1/embeddings`.
    #[arg(long, value_name = "URL", global = true)]
    pub embed_url: Option<String>,

    /// Embedding model name (or set `MNEMOS_EMBED_MODEL`, defaults to `nomic-embed-text` when URL is set).
    #[arg(long, value_name = "MODEL", global = true)]
    pub embed_model: Option<String>,

    /// Optional Bearer API key for the embedding endpoint (or set `MNEMOS_EMBED_API_KEY` / `OPENAI_API_KEY`).
    #[arg(long, value_name = "KEY", global = true)]
    pub embed_api_key: Option<String>,

    /// Run in read-only mode: disables all write/refactor MCP tools (or set `MNEMOS_READ_ONLY=1`).
    #[arg(long, default_value_t = false, global = true)]
    pub read_only: bool,

    /// Comma-separated or repeatable relative glob patterns to exclude from indexing and reads
    /// (e.g. `--ignore "Private/**,Finance/**"`, or set `MNEMOS_IGNORE`).
    #[arg(long = "ignore", value_name = "GLOB", value_delimiter = ',', global = true)]
    pub ignore: Vec<String>,
}

/// Optional Phase 2 embedding provider configuration (`sqlite-vec`).
#[derive(Debug, Clone)]
pub struct EmbedConfig {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub batch_size: usize,
}

/// Validated runtime configuration.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub vault_dir: PathBuf,
    pub db_path: PathBuf,
    pub embed: Option<EmbedConfig>,
    pub read_only: bool,
    pub ignore_patterns: Vec<String>,
}

impl AppConfig {
    /// Construct and validate `AppConfig` from parsed CLI arguments and environment fallbacks.
    pub fn from_cli(args: CliArgs) -> Result<Self> {
        let vault = args
            .vault
            .clone()
            .ok_or_else(|| anyhow::anyhow!("--vault <PATH> is required"))?;
        let args = CliArgs { vault: Some(vault), ..args };
        let vault = args.vault.clone().unwrap();
        if !vault.exists() {
            bail!("Vault path does not exist: {}", vault.display());
        }
        if !vault.is_dir() {
            bail!("Vault path is not a directory: {}", vault.display());
        }

        let vault_dir = vault
            .canonicalize()
            .with_context(|| format!("Failed to canonicalize vault path: {}", vault.display()))?;

        let db_path = match args.db {
            Some(p) => p,
            None => vault_dir.join(".mnemos.db"),
        };

        let raw_embed_url = args
            .embed_url
            .or_else(|| non_empty_env("MNEMOS_EMBED_URL"));

        let embed = raw_embed_url
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty())
            .map(|url| {
                let normalized_url = normalize_embed_url(&url);
                let model = args
                    .embed_model
                    .or_else(|| non_empty_env("MNEMOS_EMBED_MODEL"))
                    .unwrap_or_else(|| "nomic-embed-text".to_string());
                let api_key = args
                    .embed_api_key
                    .or_else(|| non_empty_env("MNEMOS_EMBED_API_KEY"))
                    .or_else(|| non_empty_env("OPENAI_API_KEY"));

                EmbedConfig {
                    url: normalized_url,
                    model,
                    api_key,
                    batch_size: 16,
                }
            });

        let read_only = args.read_only
            || non_empty_env("MNEMOS_READ_ONLY").is_some_and(|v| {
                matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on")
            });

        let mut ignore_patterns: Vec<String> = args
            .ignore
            .into_iter()
            .map(|p| normalize_ignore_pattern(&p))
            .filter(|p| !p.is_empty())
            .collect();
        if let Some(env_ign) = non_empty_env("MNEMOS_IGNORE") {
            for part in env_ign.split(',') {
                let norm = normalize_ignore_pattern(part);
                if !norm.is_empty() && !ignore_patterns.contains(&norm) {
                    ignore_patterns.push(norm);
                }
            }
        }

        Ok(Self {
            vault_dir,
            db_path,
            embed,
            read_only,
            ignore_patterns,
        })
    }

    /// Construct directly from paths without embedding (useful in tests and benchmarks).
    pub fn from_paths(vault_dir: PathBuf, db_path: Option<PathBuf>) -> Result<Self> {
        let canon = vault_dir.canonicalize()?;
        let db = db_path.unwrap_or_else(|| canon.join(".mnemos.db"));
        Ok(Self {
            vault_dir: canon,
            db_path: db,
            embed: None,
            read_only: false,
            ignore_patterns: Vec::new(),
        })
    }

    /// Construct directly from paths without embedding (useful in tests).
    #[cfg(test)]
    pub fn new(vault_dir: PathBuf, db_path: Option<PathBuf>) -> Result<Self> {
        Self::from_paths(vault_dir, db_path)
    }

    /// Check whether a vault-relative path should be excluded (system dirs OR user `--ignore` globs).
    pub fn is_ignored_rel_path(&self, rel: &Path) -> bool {
        if has_ignored_component(rel) {
            return true;
        }
        if self.ignore_patterns.is_empty() {
            return false;
        }
        let Some(posix) = rel_path_to_posix(rel) else {
            return false;
        };
        let lower_posix = posix.to_lowercase();
        self.ignore_patterns
            .iter()
            .any(|pat| glob_matches_path(pat, &lower_posix))
    }

    /// Convert an absolute filesystem path inside the vault into a normalized
    /// vault-relative POSIX path (`"folder/note.md"`).
    ///
    /// Returns `None` if the path is outside the vault, inside an ignored directory,
    /// or does not have a `.md` extension.
    pub fn vault_rel_md_path(&self, abs_path: &Path) -> Option<String> {
        let rel_buf: PathBuf = if let Ok(stripped) = abs_path.strip_prefix(&self.vault_dir) {
            stripped.to_path_buf()
        } else if let Ok(canon) = abs_path.canonicalize() {
            canon.strip_prefix(&self.vault_dir).ok()?.to_path_buf()
        } else {
            return None;
        };

        if !is_markdown_path(&rel_buf) || self.is_ignored_rel_path(&rel_buf) {
            return None;
        }

        rel_path_to_posix(&rel_buf)
    }

    /// Convert an absolute filesystem path inside the vault into a normalized
    /// vault-relative POSIX path (`"Attachments/paper.pdf"`).
    pub fn vault_rel_pdf_path(&self, abs_path: &Path) -> Option<String> {
        let rel_buf: PathBuf = if let Ok(stripped) = abs_path.strip_prefix(&self.vault_dir) {
            stripped.to_path_buf()
        } else if let Ok(canon) = abs_path.canonicalize() {
            canon.strip_prefix(&self.vault_dir).ok()?.to_path_buf()
        } else {
            return None;
        };

        if !is_pdf_path(&rel_buf) || self.is_ignored_rel_path(&rel_buf) {
            return None;
        }

        rel_path_to_posix(&rel_buf)
    }

    /// Convert an absolute filesystem path inside the vault into a normalized
    /// vault-relative POSIX path (`"Boards/Architecture.canvas"`).
    pub fn vault_rel_canvas_path(&self, abs_path: &Path) -> Option<String> {
        let rel_buf: PathBuf = if let Ok(stripped) = abs_path.strip_prefix(&self.vault_dir) {
            stripped.to_path_buf()
        } else if let Ok(canon) = abs_path.canonicalize() {
            canon.strip_prefix(&self.vault_dir).ok()?.to_path_buf()
        } else {
            return None;
        };

        if !is_canvas_path(&rel_buf) || self.is_ignored_rel_path(&rel_buf) {
            return None;
        }

        rel_path_to_posix(&rel_buf)
    }

    /// Validate and resolve a user-supplied relative note path for safe write-back inside the vault.
    ///
    /// - Auto-appends `.md` if missing.
    /// - Rejects `..` parent traversal, absolute roots, ignored directories (`.obsidian`, `.git`, `.trash`, `node_modules`),
    ///   and internal `.mnemos.db*` files.
    /// - Verifies existing ancestor directories do not escape `vault_dir` via symlinks.
    pub fn resolve_safe_write_md_path(&self, input: &str) -> Result<(String, PathBuf)> {
        let norm = normalize_rel_path_input(input);
        if norm.is_empty() {
            bail!("Note path cannot be empty");
        }

        let with_md = if norm.len() > 3 && norm[norm.len() - 3..].eq_ignore_ascii_case(".md") {
            norm
        } else {
            format!("{norm}.md")
        };

        let rel_path = Path::new(&with_md);
        let mut clean_parts: Vec<&str> = Vec::new();

        for comp in rel_path.components() {
            match comp {
                Component::Normal(os) => {
                    let part = os
                        .to_str()
                        .ok_or_else(|| anyhow::anyhow!("Invalid non-UTF8 path segment"))?
                        .trim();
                    if part.is_empty() {
                        bail!("Note path contains an empty path segment");
                    }
                    if is_ignored_dir_name(part) || part.starts_with(".mnemos.db") {
                        bail!("Access denied to protected vault path segment '{part}'");
                    }
                    clean_parts.push(part);
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    bail!("Path traversal ('..') or root paths are not allowed: '{input}'");
                }
            }
        }

        if clean_parts.is_empty() {
            bail!("Note path cannot be empty");
        }

        let clean_rel = clean_parts.join("/");
        if self.is_ignored_rel_path(Path::new(&clean_rel)) {
            bail!("Access denied to ignored vault path: '{clean_rel}'");
        }
        let mut full_path = self.vault_dir.clone();
        for part in &clean_parts {
            full_path.push(part);
        }

        // Verify the deepest existing ancestor stays inside `self.vault_dir` (symlink escape guard).
        let mut ancestor: &Path = &full_path;
        while !ancestor.exists() {
            if let Some(parent) = ancestor.parent() {
                ancestor = parent;
            } else {
                break;
            }
        }
        if ancestor.exists() {
            let canon_ancestor = ancestor
                .canonicalize()
                .context("Failed to verify canonical ancestor inside vault")?;
            if !canon_ancestor.starts_with(&self.vault_dir) {
                bail!("Target path escapes vault root via symlink");
            }
        }

        Ok((clean_rel, full_path))
    }
}

fn non_empty_env(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Normalize bare host URLs like `http://localhost:11434` to `http://localhost:11434/v1/embeddings`.
fn normalize_embed_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if let Some(after_scheme) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    {
        if !after_scheme.contains('/') {
            return format!("{trimmed}/v1/embeddings");
        }
    }
    trimmed.to_string()
}

/// Check if a directory or file name is in the ignored directory set.
pub fn is_ignored_dir_name(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Check whether any component of `rel_path` belongs to an ignored directory.
pub fn has_ignored_component(path: &Path) -> bool {
    path.components().any(|comp| match comp {
        Component::Normal(os_str) => os_str.to_str().is_some_and(is_ignored_dir_name),
        _ => false,
    })
}

/// Check whether `path` has a `.md` extension (case-insensitive).
pub fn is_markdown_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

/// Check whether `path` has a `.pdf` extension (case-insensitive).
pub fn is_pdf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
}

/// Check whether `path` has a `.canvas` extension (case-insensitive).
pub fn is_canvas_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("canvas"))
}

fn normalize_ignore_pattern(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .trim_end_matches('/')
        .to_lowercase()
}

/// Case-insensitive glob matcher supporting `*`, `?`, `**`, and plain folder prefixes (`"private"`).
pub(crate) fn glob_matches_path(pattern_lower: &str, path_lower: &str) -> bool {
    if pattern_lower.is_empty() {
        return false;
    }
    // Plain folder prefix (e.g. `private` or `personal/finance`) matches exact or anything inside it
    if !pattern_lower.contains('*') && !pattern_lower.contains('?') {
        return path_lower == pattern_lower
            || path_lower.starts_with(&format!("{pattern_lower}/"));
    }
    // `dir/**` matches `dir` itself and anything inside `dir/`
    if let Some(prefix) = pattern_lower.strip_suffix("/**") {
        if !prefix.contains('*') && !prefix.contains('?') {
            return path_lower == prefix || path_lower.starts_with(&format!("{prefix}/"));
        }
    }
    wildcard_match(pattern_lower.as_bytes(), path_lower.as_bytes())
}

fn wildcard_match(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        if pi + 1 < pat.len() && pat[pi] == b'*' && pat[pi + 1] == b'*' {
            // `**` matches across `/`
            while pi < pat.len() && pat[pi] == b'*' {
                pi += 1;
            }
            if pi < pat.len() && pat[pi] == b'/' {
                pi += 1;
            }
            star_pi = Some(pi);
            star_ti = ti;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi + 1);
            star_ti = ti;
            pi += 1;
        } else if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp;
        } else {
            return false;
        }
    }

    while pi < pat.len() && (pat[pi] == b'*' || pat[pi] == b'/') {
        if pat[pi] == b'/' {
            // Only skip trailing `/` after `**`
            break;
        }
        pi += 1;
    }

    pi == pat.len()
}

/// Convert a relative `Path` into a forward-slash separated UTF-8 string.
pub fn rel_path_to_posix(rel_path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(os) => parts.push(os.to_str()?),
            Component::CurDir => {}
            _ => return None,
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Normalize a user/tool-supplied vault-relative path (`"\\folder\\note.md"` -> `"folder/note.md"`).
pub fn normalize_rel_path_input(input: &str) -> String {
    let replaced = input.trim().replace('\\', "/");
    let stripped = replaced.trim_start_matches("./").trim_start_matches('/');
    stripped.to_string()
}
