use std::fs;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;

use crate::config::AppConfig;
use crate::db::{KnowledgeDb, SearchFilter, TaskQuery};
use crate::embed::{Embedder, HttpEmbedder};
use crate::pdf::build_simple_pdf_bytes;

/// `mnemos stats`: human-readable vault health report on stdout.
pub fn run_stats(config: &AppConfig, db: &KnowledgeDb) -> Result<()> {
    db.sync_vault(config)?;
    let h = db.health_info()?;
    let a = db.analyze_vault(Some(10))?;
    let tags = db.list_tags()?;

    println!("Mnemos vault stats");
    println!("  vault:            {}", config.vault_dir.display());
    println!("  notes:            {}", h.total_notes);
    println!("  attachments:      {} (pdf/canvas)", h.total_attachments);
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
    println!(
        "[ok] mode:  {}",
        if config.read_only { "read-only" } else { "read-write" }
    );
    if !config.ignore_patterns.is_empty() {
        println!("[ok] ignore: {}", config.ignore_patterns.join(", "));
    }

    let h = db.health_info()?;
    println!("[ok] sqlite {} (journal_mode={})", h.sqlite_version, h.journal_mode);
    println!("[ok] sqlite-vec {}", h.sqlite_vec_version);
    match db.search_notes("mnemos", Some(1)) {
        Ok(_) => println!("[ok] FTS5 query works"),
        Err(e) => println!("[FAIL] FTS5 query: {e:#}"),
    }
    println!("[ok] schema v{}", h.schema_version);
    println!(
        "[ok] index: {} notes, {} pdf attachments, {} tasks, {} aliases, {} vector chunks",
        h.total_notes, h.total_attachments, h.total_tasks, h.total_aliases, h.embedded_chunks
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

/// `mnemos bench`: generate a synthetic large Obsidian vault (notes + PDFs) in a temp dir
/// and report cold index, warm sync, FTS5 search, PDF search, tasks, graph, and context-pack latency.
pub fn run_bench(note_count: usize, pdf_count: usize, query_count: usize) -> Result<()> {
    let note_count = note_count.max(10);
    let query_count = query_count.max(5);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let bench_dir = std::env::temp_dir().join(format!("mnemos-bench-{stamp}"));
    fs::create_dir_all(&bench_dir)?;

    let result = run_bench_inner(&bench_dir, note_count, pdf_count, query_count);
    let _ = fs::remove_dir_all(&bench_dir);
    result
}

fn run_bench_inner(
    vault: &std::path::Path,
    note_count: usize,
    pdf_count: usize,
    query_count: usize,
) -> Result<()> {
    const FOLDERS: &[&str] = &[
        "Projects",
        "Areas",
        "Resources",
        "Daily",
        "Architecture",
        "Meetings",
        "Research",
        "Guides",
        "Archive",
        "People",
    ];
    const TOPICS: &[&str] = &[
        "sqlite",
        "rust",
        "kubernetes",
        "vector-search",
        "obsidian",
        "agentic-memory",
        "distributed-systems",
        "mcp-protocol",
        "compiler-design",
        "security",
    ];
    const PRIORITIES: &[&str] = &["🔺", "⏫", "🔼", "🔽", ""];

    let t_gen = Instant::now();
    for folder in FOLDERS {
        fs::create_dir_all(vault.join(folder))?;
    }
    if pdf_count > 0 {
        fs::create_dir_all(vault.join("Attachments"))?;
    }

    for i in 0..note_count {
        let folder = FOLDERS[i % FOLDERS.len()];
        let topic = TOPICS[i % TOPICS.len()];
        let topic2 = TOPICS[(i * 7 + 3) % TOPICS.len()];
        let link1 = (i + 1) % note_count;
        let link2 = (i * 13 + 5) % note_count;
        let prio = PRIORITIES[i % PRIORITIES.len()];
        let due_day = (i % 28) + 1;
        let rec = if i % 3 == 0 {
            " 🔁 every week"
        } else {
            ""
        };
        let content = format!(
            "---\n\
             title: Note {i:04} on {topic}\n\
             tags: [{topic}, {topic2}, bench]\n\
             aliases:\n\
             - Alias-{i:04}\n\
             status: active\n\
             ---\n\
             # Note {i:04} on {topic}\n\n\
             ## Overview\n\
             This synthetic note explores {topic} and {topic2} architecture patterns for local-first\n\
             knowledge bases. It references [[Note-{link1:04}]] and [[Alias-{link2:04}|Related Concept]].\n\
             Inline tags: #{topic}/deep-dive #vault/scale.\n\n\
             ## Implementation Details\n\
             SQLite FTS5 with WAL mode enables sub-millisecond lexical search across thousands of\n\
             Markdown files while keeping memory footprint tiny. Batch transactions keep startup fast.\n\n\
             ## Action Items\n\
             - [ ] Benchmark {topic} query latency {prio}{rec} 📅 2026-12-{due_day:02} #{topic}\n\
             - [x] Verify incremental hash indexing ✅ 2026-12-20\n"
        );
        fs::write(vault.join(folder).join(format!("Note-{i:04}.md")), content)?;
    }

    for p in 0..pdf_count {
        let topic = TOPICS[p % TOPICS.len()];
        let pdf_bytes = build_simple_pdf_bytes(
            &format!("Whitepaper {p:03} - {topic}"),
            &[
                &format!(
                    "Whitepaper {p:03} covers {topic} indexing, SQLite FTS5 performance, and local RAG."
                ),
                &format!(
                    "Section 2 evaluates benchmark throughput for {note_count} documents and graph traversal."
                ),
            ],
        )?;
        fs::write(
            vault.join("Attachments").join(format!("paper-{p:03}.pdf")),
            pdf_bytes,
        )?;
    }
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;

    let cfg = AppConfig::from_paths(vault.to_path_buf(), None)?;
    let db = KnowledgeDb::open(&cfg.db_path)?;

    // 1. Cold full index
    let t_cold = Instant::now();
    let cold_stats = db.sync_vault(&cfg)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let notes_per_sec = (cold_stats.indexed as f64) / (cold_ms / 1000.0).max(0.0001);

    // 2. Warm incremental sync (0 changes)
    let t_warm = Instant::now();
    let warm_stats = db.sync_vault(&cfg)?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    // 3. Single-note incremental update
    let update_target = "Projects/Note-0000.md";
    let updated_raw = "# Note 0000 Updated\nUpdated benchmark content with [[Note-0001]] and #sqlite.\n\
         - [ ] Fresh recurring task ⏫ 🔁 every day 📅 2026-12-30\n";
    let t_single = Instant::now();
    let _ = db.upsert_if_changed(update_target, updated_raw)?;
    let single_ms = t_single.elapsed().as_secs_f64() * 1000.0;

    // 4. FTS5 search_notes latency (p50 / p95 / avg)
    let mut fts_latencies = Vec::with_capacity(query_count);
    for q_idx in 0..query_count {
        let q = TOPICS[q_idx % TOPICS.len()];
        let t = Instant::now();
        let hits = db.search_notes(q, Some(10))?;
        fts_latencies.push(t.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(hits);
    }
    fts_latencies.sort_by(|a, b| a.total_cmp(b));
    let fts_avg = fts_latencies.iter().sum::<f64>() / fts_latencies.len() as f64;
    let fts_p50 = fts_latencies[fts_latencies.len() / 2];
    let fts_p95 = fts_latencies[(fts_latencies.len() * 95 / 100).min(fts_latencies.len() - 1)];

    // 5. PDF search_attachments latency
    let mut pdf_avg = 0.0;
    if pdf_count > 0 {
        let mut pdf_latencies = Vec::with_capacity(query_count);
        for q_idx in 0..query_count {
            let q = TOPICS[q_idx % TOPICS.len()];
            let t = Instant::now();
            let hits = db.search_attachments(q, None, Some("pdf"), Some(10))?;
            pdf_latencies.push(t.elapsed().as_secs_f64() * 1000.0);
            std::hint::black_box(hits);
        }
        pdf_avg = pdf_latencies.iter().sum::<f64>() / pdf_latencies.len() as f64;
    }

    // 6. query_tasks latency (with due + priority + recurring filters)
    let t_tasks = Instant::now();
    let task_hits = db.query_tasks(&TaskQuery {
        status: Some("open".to_string()),
        due_before: Some("2026-12-20".to_string()),
        priority: Some("high".to_string()),
        recurring: Some(true),
        limit: Some(50),
        ..Default::default()
    })?;
    let tasks_ms = t_tasks.elapsed().as_secs_f64() * 1000.0;

    // 7. analyze_vault latency
    let t_analyze = Instant::now();
    let health = db.analyze_vault(Some(20))?;
    let analyze_ms = t_analyze.elapsed().as_secs_f64() * 1000.0;

    // 8. traverse_graph latency (depth 2)
    let t_graph = Instant::now();
    let graph = db.traverse_graph("Projects/Note-0000.md", None, Some(2))?;
    let graph_ms = t_graph.elapsed().as_secs_f64() * 1000.0;
    let graph_nodes = graph.as_ref().map(|g| g.nodes.len()).unwrap_or(0);

    // 9. build_context_pack latency
    let t_pack = Instant::now();
    let pack = db.build_context_pack(
        "sqlite architecture patterns",
        Some(2000),
        &SearchFilter::default(),
        true,
        None,
    )?;
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

    let db_bytes = fs::metadata(&cfg.db_path).map(|m| m.len()).unwrap_or(0);
    let db_mb = db_bytes as f64 / (1024.0 * 1024.0);

    println!("Mnemos Large-Vault Benchmark (v{})", env!("CARGO_PKG_VERSION"));
    println!("  Dataset:        {} notes, {} PDFs (generated in {:.1} ms)", note_count, pdf_count, gen_ms);
    println!("  Cold index:     {:.1} ms ({:.0} notes/sec; {} notes, {} PDFs)", cold_ms, notes_per_sec, cold_stats.indexed, cold_stats.attachments_indexed);
    println!("  Warm sync (0Δ): {:.1} ms ({} notes, {} PDFs unchanged)", warm_ms, warm_stats.unchanged, warm_stats.attachments_unchanged);
    println!("  Single upsert:  {:.2} ms", single_ms);
    println!("  FTS5 search:    avg {:.2} ms | p50 {:.2} ms | p95 {:.2} ms ({} queries)", fts_avg, fts_p50, fts_p95, query_count);
    if pdf_count > 0 {
        println!("  PDF search:     avg {:.2} ms ({} queries)", pdf_avg, query_count);
    }
    println!("  query_tasks:    {:.2} ms ({} matching recurring high-prio tasks)", tasks_ms, task_hits.len());
    println!("  analyze_vault:  {:.2} ms ({} links, {} unique tags)", analyze_ms, health.total_links, health.total_unique_tags);
    println!("  traverse_graph: {:.2} ms ({} nodes at depth 2)", graph_ms, graph_nodes);
    println!("  context_pack:   {:.2} ms ({} items, ~{} tokens)", pack_ms, pack.items.len(), pack.estimated_tokens);
    println!("  SQLite DB size: {:.2} MB", db_mb);

    Ok(())
}
