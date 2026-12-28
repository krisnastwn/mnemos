use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use notify::RecommendedWatcher;
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer, notify::RecursiveMode,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::config::AppConfig;
use crate::db::KnowledgeDb;
use crate::embed::Embedder;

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
/// updates SQLite FTS5, Graph, and optional `sqlite-vec` embeddings as `.md` files change.
pub fn start_vault_watcher(
    config: AppConfig,
    db: KnowledgeDb,
    embedder: Option<Arc<dyn Embedder>>,
) -> Result<VaultWatcherHandle> {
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
            let emb_clone = embedder.clone();

            let res = tokio::task::spawn_blocking(move || match cmd {
                WatchCommand::Rescan => {
                    let stats = db_clone.sync_vault(&cfg)?;
                    if let Some(emb) = &emb_clone {
                        if let Err(err) = db_clone.sync_missing_embeddings(emb.as_ref()) {
                            tracing::warn!("Vector embedding rescan failed: {err:#}");
                        }
                    }
                    tracing::info!(
                        indexed = stats.indexed,
                        unchanged = stats.unchanged,
                        deleted = stats.deleted,
                        "Completed full vault rescan"
                    );
                    Ok::<(), anyhow::Error>(())
                }
                WatchCommand::Paths(paths) => {
                    process_changed_paths(&cfg, &db_clone, emb_clone.as_ref(), paths)
                }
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
    embedder: Option<&Arc<dyn Embedder>>,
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
                            if let Some(emb) = embedder {
                                if let Err(err) = db.embed_single_note(&rel_md, emb.as_ref()) {
                                    tracing::warn!(
                                        path = %rel_md,
                                        "Failed updating sqlite-vec embeddings for modified note: {err:#}"
                                    );
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(path = %rel_md, "Failed reading modified note: {err}");
                    }
                }
            } else if !abs_path.exists() && db.delete_note(&rel_md)? {
                tracing::debug!(path = %rel_md, "Removed deleted note from index");
            }
        } else if let Some(rel_pdf) = config.vault_rel_pdf_path(&abs_path) {
            if abs_path.is_file() {
                match fs::read(&abs_path) {
                    Ok(bytes) => match db.upsert_pdf_if_changed(&rel_pdf, &bytes) {
                        Ok(true) => tracing::debug!(path = %rel_pdf, "Re-indexed modified PDF"),
                        Ok(false) => {}
                        Err(err) => {
                            tracing::warn!(path = %rel_pdf, "Failed indexing modified PDF: {err:#}");
                        }
                    },
                    Err(err) => {
                        tracing::warn!(path = %rel_pdf, "Failed reading modified PDF: {err}");
                    }
                }
            } else if !abs_path.exists() && db.delete_attachment(&rel_pdf)? {
                tracing::debug!(path = %rel_pdf, "Removed deleted PDF from index");
            }
        } else if let Some(rel_canvas) = config.vault_rel_canvas_path(&abs_path) {
            if abs_path.is_file() {
                match fs::read(&abs_path) {
                    Ok(bytes) => match db.upsert_canvas_if_changed(&rel_canvas, &bytes) {
                        Ok(true) => {
                            tracing::debug!(path = %rel_canvas, "Re-indexed modified Canvas")
                        }
                        Ok(false) => {}
                        Err(err) => {
                            tracing::warn!(path = %rel_canvas, "Failed indexing modified Canvas: {err:#}");
                        }
                    },
                    Err(err) => {
                        tracing::warn!(path = %rel_canvas, "Failed reading modified Canvas: {err}");
                    }
                }
            } else if !abs_path.exists() && db.delete_attachment(&rel_canvas)? {
                tracing::debug!(path = %rel_canvas, "Removed deleted Canvas from index");
            }
        } else if let Ok(rel) = abs_path.strip_prefix(&config.vault_dir) {
            if !rel.as_os_str().is_empty()
                && !config.is_ignored_rel_path(rel)
                && (abs_path.is_dir() || (!abs_path.exists() && rel.extension().is_none()))
            {
                needs_dir_rescan = true;
            }
        }
    }

    if needs_dir_rescan {
        let stats = db.sync_vault(config)?;
        if let Some(emb) = embedder {
            if stats.indexed > 0 {
                if let Err(err) = db.sync_missing_embeddings(emb.as_ref()) {
                    tracing::warn!("Directory rescan embedding sync failed: {err:#}");
                }
            }
        }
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
