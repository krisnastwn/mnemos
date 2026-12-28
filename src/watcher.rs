use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use notify::RecommendedWatcher;
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer, notify::RecursiveMode,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::config::{AppConfig, has_ignored_component};
use crate::db::KnowledgeDb;

/// Internal message sent from notify's callback thread to our async indexing worker.
enum WatchCommand {
    Paths(Vec<PathBuf>),
    Rescan,
}

/// Active handle keeping both the OS filesystem watcher and async processing worker alive.
pub struct VaultWatcherHandle {
    _debouncer: Debouncer<RecommendedWatcher>,
    _worker: JoinHandle<()>,
}

/// Start a debounced recursive file watcher on `config.vault_dir` that incrementally
/// updates SQLite as `.md` files are created, modified, renamed, or deleted.
pub fn start_vault_watcher(config: AppConfig, db: KnowledgeDb) -> Result<VaultWatcherHandle> {
    let (tx, mut rx) = mpsc::unbounded_channel::<WatchCommand>();

    let mut debouncer = new_debouncer(
        Duration::from_millis(350),
        move |res: DebounceEventResult| match res {
            Ok(DebouncedEventBatch::Events(events)) => {
                let paths: Vec<PathBuf> = events.into_iter().map(|e| e.path).collect();
                if !paths.is_empty() {
                    let _ = tx.send(WatchCommand::Paths(paths));
                }
            }
            Ok(DebouncedEventBatch::Rescan) => {
                let _ = tx.send(WatchCommand::Rescan);
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!("Filesystem watcher error: {err:?}");
            }
        },
    )
    .context("Failed to initialize debounced filesystem watcher")?;

    debouncer
        .watcher()
        .watch(&config.vault_dir, RecursiveMode::Recursive)
        .with_context(|| {
            format!(
                "Failed to watch vault directory: {}",
                config.vault_dir.display()
            )
        })?;

    tracing::info!(
        vault = %config.vault_dir.display(),
        "Real-time debounced file watcher active"
    );

    let worker = tokio::spawn(async move {
        while let Some(cmd) = rx.recv().await {
            let cfg = config.clone();
            let db_clone = db.clone();

            let res = tokio::task::spawn_blocking(move || match cmd {
                WatchCommand::Rescan => {
                    let stats = db_clone.sync_vault(&cfg)?;
                    tracing::info!(
                        indexed = stats.indexed,
                        unchanged = stats.unchanged,
                        deleted = stats.deleted,
                        "Completed full vault rescan"
                    );
                    Ok::<(), anyhow::Error>(())
                }
                WatchCommand::Paths(paths) => process_changed_paths(&cfg, &db_clone, paths),
            })
            .await;

            match res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => tracing::warn!("Incremental watcher sync failed: {err:#}"),
                Err(join_err) => tracing::warn!("Watcher blocking task panicked: {join_err}"),
            }
        }
    });

    Ok(VaultWatcherHandle {
        _debouncer: debouncer,
        _worker: worker,
    })
}

fn process_changed_paths(
    config: &AppConfig,
    db: &KnowledgeDb,
    paths: Vec<PathBuf>,
) -> Result<()> {
    let mut unique_paths = HashSet::new();
    let mut needs_dir_rescan = false;

    for abs_path in paths {
        if !unique_paths.insert(abs_path.clone()) {
            continue;
        }

        // Ignore changes to the SQLite DB / WAL / SHM files themselves
        if abs_path.starts_with(&config.db_path)
            || abs_path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with(".mnemos.db"))
        {
            continue;
        }

        if let Some(rel_md) = config.vault_rel_md_path(&abs_path) {
            if abs_path.is_file() {
                match fs::read_to_string(&abs_path) {
                    Ok(raw) => {
                        if db.upsert_if_changed(&rel_md, &raw)? {
                            tracing::debug!(path = %rel_md, "Re-indexed modified note");
                        }
                    }
                    Err(err) => {
                        tracing::warn!(path = %rel_md, "Failed reading modified note: {err}");
                    }
                }
            } else if !abs_path.exists() {
                if db.delete_note(&rel_md)? {
                    tracing::debug!(path = %rel_md, "Removed deleted note from index");
                }
            }
        } else if let Ok(rel) = abs_path.strip_prefix(&config.vault_dir) {
            // If a non-ignored directory was renamed, moved, or deleted, run an incremental sync
            // so all nested `.md` files inside that directory are cleanly updated/removed.
            if !rel.as_os_str().is_empty()
                && !has_ignored_component(rel)
                && (abs_path.is_dir() || (!abs_path.exists() && rel.extension().is_none()))
            {
                needs_dir_rescan = true;
            }
        }
    }

    if needs_dir_rescan {
        let stats = db.sync_vault(config)?;
        if stats.indexed > 0 || stats.deleted > 0 {
            tracing::debug!(
                indexed = stats.indexed,
                deleted = stats.deleted,
                "Synced directory-level vault change"
            );
        }
    }

    Ok(())
}
