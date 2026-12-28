use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;

/// Directories inside an Obsidian vault that should always be skipped.
pub const IGNORED_DIRS: &[&str] = &[".obsidian", ".git", ".trash", "node_modules"];

/// Command-line arguments for `mnemos`.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "mnemos",
    version,
    about = "Mnemos: Lightweight, token-efficient MCP Knowledge Base server for local Obsidian vaults"
)]
pub struct CliArgs {
    /// Path to the root of the local Obsidian vault.
    #[arg(long, value_name = "PATH")]
    pub vault: PathBuf,

    /// Path to the SQLite index database (defaults to `<vault>/.mnemos.db`).
    #[arg(long, value_name = "PATH")]
    pub db: Option<PathBuf>,
}

/// Validated runtime configuration.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub vault_dir: PathBuf,
    pub db_path: PathBuf,
}

impl AppConfig {
    /// Construct and validate `AppConfig` from parsed CLI arguments.
    pub fn from_cli(args: CliArgs) -> Result<Self> {
        if !args.vault.exists() {
            bail!("Vault path does not exist: {}", args.vault.display());
        }
        if !args.vault.is_dir() {
            bail!("Vault path is not a directory: {}", args.vault.display());
        }

        let vault_dir = args
            .vault
            .canonicalize()
            .with_context(|| format!("Failed to canonicalize vault path: {}", args.vault.display()))?;

        let db_path = match args.db {
            Some(p) => p,
            None => vault_dir.join(".mnemos.db"),
        };

        Ok(Self { vault_dir, db_path })
    }

    /// Construct directly from paths (useful in tests).
    #[cfg(test)]
    pub fn new(vault_dir: PathBuf, db_path: Option<PathBuf>) -> Result<Self> {
        Self::from_cli(CliArgs {
            vault: vault_dir,
            db: db_path,
        })
    }

    /// Convert an absolute filesystem path inside the vault into a normalized
    /// vault-relative POSIX path (`"folder/note.md"`).
    ///
    /// Returns `None` if the path is outside the vault, inside an ignored directory,
    /// or does not have a `.md` extension.
    pub fn vault_rel_md_path(&self, abs_path: &Path) -> Option<String> {
        let rel = abs_path
            .strip_prefix(&self.vault_dir)
            .ok()
            .or_else(|| {
                abs_path
                    .canonicalize()
                    .ok()
                    .and_then(|canon| canon.strip_prefix(&self.vault_dir).ok().map(Path::to_path_buf))
                    .as_deref()
                    .map(|_| Path::new(""))
            });

        // Handle canonicalized fallback cleanly without borrowing a temporary.
        let rel_buf: PathBuf = if let Ok(stripped) = abs_path.strip_prefix(&self.vault_dir) {
            stripped.to_path_buf()
        } else if let Ok(canon) = abs_path.canonicalize() {
            canon.strip_prefix(&self.vault_dir).ok()?.to_path_buf()
        } else {
            return None;
        };
        let _ = rel;

        if !is_markdown_path(&rel_buf) || has_ignored_component(&rel_buf) {
            return None;
        }

        rel_path_to_posix(&rel_buf)
    }
}

/// Check if a directory or file name is in the ignored directory set.
pub fn is_ignored_dir_name(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Check whether any component of `rel_path` belongs to an ignored directory.
pub fn has_ignored_component(path: &Path) -> bool {
    path.components().any(|comp| match comp {
        Component::Normal(os_str) => os_str
            .to_str()
            .is_some_and(|name| is_ignored_dir_name(name)),
        _ => false,
    })
}

/// Check whether `path` has a `.md` extension (case-insensitive).
pub fn is_markdown_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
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
    let stripped = replaced
        .trim_start_matches("./")
        .trim_start_matches('/');
    stripped.to_string()
}
