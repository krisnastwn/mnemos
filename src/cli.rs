use std::time::Instant;

use anyhow::Result;

use crate::config::AppConfig;
use crate::db::KnowledgeDb;
use crate::embed::{Embedder, HttpEmbedder};

/// `mnemos stats`: human-readable vault health report on stdout.
pub fn run_stats(config: &AppConfig, db: &KnowledgeDb) -> Result<()> {
    db.sync_vault(config)?;
    let h = db.health_info()?;
    let a = db.analyze_vault(Some(10))?;
    let tags = db.list_tags()?;

    println!("Mnemos vault stats");
    println!("  vault:            {}", config.vault_dir.display());
    println!("  notes:            {}", h.total_notes);
    println!("  links:            {}", a.total_links);
    println!("  unique tags:      {}", a.total_unique_tags);
    println!("  aliases:          {}", h.total_aliases);
    println!(
        "  tasks:            {} open / {} completed",
        h.open_tasks, h.completed_tasks
    );
    println!("  embedded chunks:  {}", h.embedded_chunks);
    println!("  orphan notes:     {}", a.orphan_notes.len());
    println!("  unresolved links: {}", a.unresolved_links.len());

    println!("\nFolders:");
    for f in a.folders.iter().take(10) {
        println!("  {:>5}  {}", f.note_count, f.folder);
    }
    println!("\nTop tags:");
    for t in tags.iter().take(10) {
        println!("  {:>5}  #{}", t.count, t.tag);
    }
    if !a.unresolved_links.is_empty() {
        println!("\nTop unresolved links:");
        for u in a.unresolved_links.iter().take(5) {
            println!("  {:>5}  [[{}]]", u.mention_count, u.target_note);
        }
    }
    Ok(())
}

/// `mnemos reindex`: drop and rebuild the whole index (and vectors if configured).
pub fn run_reindex(
    config: &AppConfig,
    db: &KnowledgeDb,
    embedder: Option<&dyn Embedder>,
) -> Result<()> {
    let t0 = Instant::now();
    let (s, e) = db.force_reindex_vault(config, embedder)?;
    println!(
        "Reindexed {} notes, embedded {} chunks across {} notes in {} ms",
        s.indexed,
        e.chunks_embedded,
        e.notes_embedded,
        t0.elapsed().as_millis()
    );
    Ok(())
}

/// `mnemos doctor`: environment diagnostics; returns Ok even when checks fail (report only).
pub fn run_doctor(config: &AppConfig, db: &KnowledgeDb) -> Result<()> {
    println!("Mnemos doctor v{}", env!("CARGO_PKG_VERSION"));
    println!("[ok] vault: {}", config.vault_dir.display());
    println!("[ok] db:    {}", config.db_path.display());

    let h = db.health_info()?;
    println!("[ok] sqlite {} (journal_mode={})", h.sqlite_version, h.journal_mode);
    println!("[ok] sqlite-vec {}", h.sqlite_vec_version);
    match db.search_notes("mnemos", Some(1)) {
        Ok(_) => println!("[ok] FTS5 query works"),
        Err(e) => println!("[FAIL] FTS5 query: {e:#}"),
    }
    println!("[ok] schema v{}", h.schema_version);
    println!(
        "[ok] index: {} notes, {} tasks, {} aliases, {} vector chunks",
        h.total_notes, h.total_tasks, h.total_aliases, h.embedded_chunks
    );

    match &config.embed {
        None => println!("[--] embeddings: not configured (FTS5-only; set --embed-url)"),
        Some(cfg) => {
            let emb = HttpEmbedder::new(cfg.clone());
            let t0 = Instant::now();
            match emb.embed_query("mnemos doctor probe") {
                Ok(v) => {
                    println!(
                        "[ok] embeddings: {} model={} dim={} latency={}ms",
                        cfg.url,
                        cfg.model,
                        v.len(),
                        t0.elapsed().as_millis()
                    );
                    if let Some(d) = h.embed_dim {
                        if d != v.len() {
                            println!(
                                "[WARN] indexed dim {d} != endpoint dim {}; run `mnemos reindex`",
                                v.len()
                            );
                        }
                    }
                }
                Err(e) => println!("[FAIL] embeddings {}: {e:#}", cfg.url),
            }
        }
    }
    Ok(())
}
