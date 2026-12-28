mod config;
mod db;
mod mcp;
mod parser;
mod watcher;

use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use rmcp::{ServiceExt, transport::stdio};
use tracing_subscriber::EnvFilter;

use crate::config::{AppConfig, CliArgs};
use crate::db::KnowledgeDb;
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
    let config = AppConfig::from_cli(cli)?;

    tracing::info!(
        vault = %config.vault_dir.display(),
        db = %config.db_path.display(),
        "Starting mnemos"
    );

    let db = KnowledgeDb::open(&config.db_path)?;

    // Run incremental startup indexing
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
        "Startup vault index ready"
    );

    // Spawn real-time debounced filesystem watcher (kept alive until server exits)
    let _watcher = start_vault_watcher(config, db.clone())?;

    // Start MCP server over stdio transport
    let server = MnemosServer::new(db);
    let service = server.serve(stdio()).await?;
    service.waiting().await?;

    Ok(())
}
