mod canvas;
mod cli;
mod config;
mod db;
mod embed;
mod graph;
mod mcp;
mod parser;
mod pdf;
mod watcher;
mod writer;

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use rmcp::{ServiceExt, transport::stdio};
use tracing_subscriber::EnvFilter;

use crate::config::{AppConfig, CliArgs, CliCommand};
use crate::db::KnowledgeDb;
use crate::embed::{Embedder, HttpEmbedder};
use crate::mcp::MnemosServer;
use crate::watcher::start_vault_watcher;

#[tokio::main]
async fn main() -> Result<()> {
    // CRITICAL: Configure tracing strictly to stderr so stdout stays 100% clean for MCP JSON-RPC.
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    let cli = CliArgs::parse();
    let command = cli.command.unwrap_or(CliCommand::Serve);

    if let CliCommand::Bench {
        notes,
        pdfs,
        queries,
    } = command
    {
        return tokio::task::spawn_blocking(move || crate::cli::run_bench(notes, pdfs, queries))
            .await?;
    }

    let config = AppConfig::from_cli(cli)?;

    if command != CliCommand::Serve {
        let db = KnowledgeDb::open(&config.db_path)?;
        let embedder: Option<Arc<dyn Embedder>> = config
            .embed
            .clone()
            .map(|c| Arc::new(HttpEmbedder::new(c)) as Arc<dyn Embedder>);
        let cfg = config.clone();
        return tokio::task::spawn_blocking(move || match command {
            CliCommand::Doctor => crate::cli::run_doctor(&cfg, &db),
            CliCommand::Stats => crate::cli::run_stats(&cfg, &db),
            CliCommand::Reindex => crate::cli::run_reindex(&cfg, &db, embedder.as_deref()),
            CliCommand::Serve | CliCommand::Bench { .. } => Ok(()),
        })
        .await?;
    }

    tracing::info!(
        vault = %config.vault_dir.display(),
        db = %config.db_path.display(),
        embeddings = config.embed.is_some(),
        "Starting mnemos"
    );

    let db = KnowledgeDb::open(&config.db_path)?;

    // Optional Phase 2 embedding provider (`sqlite-vec`)
    let embedder: Option<Arc<dyn Embedder>> = config.embed.clone().map(|embed_cfg| {
        tracing::info!(
            url = %embed_cfg.url,
            model = %embed_cfg.model,
            "Phase 2 sqlite-vec semantic embeddings enabled"
        );
        Arc::new(HttpEmbedder::new(embed_cfg)) as Arc<dyn Embedder>
    });

    // Run fast incremental startup FTS5 + Graph indexing
    let started = Instant::now();
    let stats = tokio::task::spawn_blocking({
        let db = db.clone();
        let config = config.clone();
        move || db.sync_vault(&config)
    })
    .await??;

    tracing::info!(
        indexed = stats.indexed,
        unchanged = stats.unchanged,
        deleted = stats.deleted,
        elapsed_ms = started.elapsed().as_millis(),
        "Startup FTS5 & Graph index ready"
    );

    // Spawn background non-blocking `sqlite-vec` embedding sync so MCP stdio handshake is never delayed
    if let Some(emb) = embedder.clone() {
        let db_bg = db.clone();
        tokio::spawn(async move {
            let t0 = Instant::now();
            let res =
                tokio::task::spawn_blocking(move || db_bg.sync_missing_embeddings(emb.as_ref()))
                    .await;
            match res {
                Ok(Ok(estats)) => {
                    tracing::info!(
                        notes_embedded = estats.notes_embedded,
                        chunks_embedded = estats.chunks_embedded,
                        elapsed_ms = t0.elapsed().as_millis(),
                        "Background sqlite-vec embedding sync complete"
                    );
                }
                Ok(Err(err)) => {
                    tracing::warn!("Background sqlite-vec embedding sync failed: {err:#}");
                }
                Err(join_err) => {
                    tracing::warn!("Background embedding task panicked: {join_err}");
                }
            }
        });
    }

    // Spawn real-time debounced filesystem watcher (kept alive until server exits)
    let _watcher = start_vault_watcher(config.clone(), db.clone(), embedder.clone())?;

    // Start MCP server over stdio transport
    let server = MnemosServer::new(config, db, embedder);
    let service = server.serve(stdio()).await?;
    service.waiting().await?;

    Ok(())
}
