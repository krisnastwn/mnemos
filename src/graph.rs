use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::db::{KnowledgeDb, SearchFilter, note_matches_filter, strip_md_suffix};
use crate::embed::Embedder;
use crate::parser::extract_section;

/// One cited passage packed into a `build_context_pack` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextItem {
    pub path: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    /// `"match"` (search hit) or `"neighbor"` (1-hop linked note).
    pub relation: String,
    pub content: String,
}

/// Token-budgeted RAG context returned by `build_context_pack`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextPack {
    pub query: String,
    pub max_tokens: usize,
    pub estimated_tokens: usize,
    pub truncated: bool,
    pub items: Vec<ContextItem>,
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let t = text.trim();
    if t.chars().count() <= max_chars {
        return t.to_string();
    }
    let prefix: String = t.chars().take(max_chars).collect();
    format!("{}…", prefix.trim_end())
}

/// Dataview-style structured metadata & frontmatter query specification.
#[derive(Debug, Clone, Default)]
pub struct NoteQuery {
    pub folder: Option<String>,
    pub tags: Vec<String>,
    pub where_eq: Map<String, Value>,
    pub where_contains: HashMap<String, String>,
    pub updated_after: Option<i64>,
    pub updated_before: Option<i64>,
    pub sort_by: Option<String>,
    pub limit: Option<usize>,
}

/// Concise summary row returned by `query_notes` and `obsidian://` resources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteSummary {
    pub path: String,
    pub title: String,
    pub updated_at: i64,
    pub size_bytes: usize,
    pub tags: Vec<String>,
    pub frontmatter: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FolderStat {
    pub folder: String,
    pub note_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OrphanNote {
    pub path: String,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UnresolvedLink {
    pub target_note: String,
    pub mention_count: usize,
    pub referenced_from: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HubNote {
    pub path: String,
    pub title: String,
    pub incoming_count: usize,
    pub outgoing_count: usize,
    pub total_degree: usize,
}

/// Comprehensive Vault Health & Knowledge Gap analysis returned by `analyze_vault`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultAnalysis {
    pub total_notes: usize,
    pub total_links: usize,
    pub total_unique_tags: usize,
    pub embedded_chunks: usize,
    pub folders: Vec<FolderStat>,
    pub orphan_notes: Vec<OrphanNote>,
    pub unresolved_links: Vec<UnresolvedLink>,
    pub hub_notes: Vec<HubNote>,
}

/// Discovered node in a multi-hop BFS Knowledge Graph traversal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraversalNode {
    pub path: String,
    pub title: String,
    pub hop: usize,
    pub via_path: String,
    pub relation: String,
}

/// Result of `traverse_graph` (multi-hop BFS neighborhood + optional shortest connecting path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphTraversal {
    pub start_path: String,
    pub start_title: String,
    pub max_depth: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shortest_path: Option<Vec<String>>,
    pub nodes: Vec<TraversalNode>,
}

impl KnowledgeDb {
    /// Phase 4 Feature #2: Structured Dataview-like metadata, folder, tag, date, and frontmatter query.
    pub fn query_notes(&self, q: &NoteQuery) -> Result<Vec<NoteSummary>> {
        let conn = self.lock_conn()?;
        let limit = q.limit.unwrap_or(25).clamp(1, 200);

        let base_filter = SearchFilter {
            folder: q.folder.clone(),
            tags: q.tags.clone(),
            updated_after: q.updated_after,
        };

        let mut stmt = conn.prepare(
            "SELECT path, title, frontmatter_json, LENGTH(content), updated_at FROM notes",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)? as usize,
                r.get::<_, i64>(4)?,
            ))
        })?;

        let mut matched = Vec::new();
        for row in rows {
            let (path, title, fm_json, size_bytes, updated_at) = row?;

            if let Some(max_ts) = q.updated_before {
                if updated_at > max_ts {
                    continue;
                }
            }

            let tags = Self::fetch_tags_for_note(&conn, &path)?;
            if !note_matches_filter(&path, &tags, updated_at, &base_filter) {
                continue;
            }

            let frontmatter: Value =
                serde_json::from_str(&fm_json).unwrap_or_else(|_| Value::Object(Map::new()));

            if !frontmatter_matches(&frontmatter, &q.where_eq, &q.where_contains) {
                continue;
            }

            matched.push(NoteSummary {
                path,
                title,
                updated_at,
                size_bytes,
                tags,
                frontmatter,
            });
        }

        let sort_spec = q.sort_by.as_deref().unwrap_or("updated_desc").trim();
        sort_note_summaries(&mut matched, sort_spec);
        matched.truncate(limit);
        Ok(matched)
    }

    /// Phase 5 Feature #4: one-shot RAG context builder packing the most relevant sections
    /// (plus optional 1-hop neighbor summaries) within an approximate token budget (~4 chars/token).
    pub fn build_context_pack(
        &self,
        query: &str,
        max_tokens: Option<usize>,
        filter: &SearchFilter,
        include_neighbors: bool,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ContextPack> {
        let budget_tokens = max_tokens.unwrap_or(3000).clamp(200, 32000);
        let budget_chars = budget_tokens * 4;
        let hits = self.hybrid_search_filtered(query, Some(8), embedder, filter)?;

        let mut items: Vec<ContextItem> = Vec::new();
        let mut used = 0usize;
        let mut truncated = false;
        let mut seen: HashSet<(String, Option<String>)> = HashSet::new();
        let per_item_cap = (budget_chars / hits.len().clamp(1, 5)).max(400);

        for hit in &hits {
            let Some(note) = self.read_note(&hit.path, None)? else {
                continue;
            };
            let (heading, body) = match hit
                .heading
                .as_deref()
                .and_then(|h| extract_section(&note.content, h).map(|s| (h.to_string(), s)))
            {
                Some((h, s)) => (Some(h), s),
                None => (None, note.content.clone()),
            };
            if !seen.insert((hit.path.clone(), heading.clone())) {
                continue;
            }
            let remaining = budget_chars.saturating_sub(used);
            if remaining < 120 {
                truncated = true;
                break;
            }
            let cap = per_item_cap.min(remaining);
            if body.chars().count() > cap {
                truncated = true;
            }
            let content = truncate_chars(&body, cap);
            used += content.chars().count() + hit.path.len() + 20;
            items.push(ContextItem {
                path: hit.path.clone(),
                title: hit.title.clone(),
                heading,
                relation: "match".into(),
                content,
            });
        }

        if include_neighbors {
            let top_paths: Vec<String> = items.iter().take(3).map(|i| i.path.clone()).collect();
            'outer: for p in top_paths {
                let Some(nb) = self.get_neighbors(&p)? else {
                    continue;
                };
                for link in nb.outgoing_links.iter().filter_map(|l| l.resolved_path.clone()) {
                    if items.iter().any(|i| i.path == link) {
                        continue;
                    }
                    let remaining = budget_chars.saturating_sub(used);
                    if remaining < 200 {
                        truncated = true;
                        break 'outer;
                    }
                    let Some(note) = self.read_note(&link, None)? else {
                        continue;
                    };
                    let content = truncate_chars(&note.content, 300.min(remaining));
                    used += content.chars().count() + link.len() + 20;
                    items.push(ContextItem {
                        path: link,
                        title: note.title,
                        heading: None,
                        relation: "neighbor".into(),
                        content,
                    });
                }
            }
        }

        Ok(ContextPack {
            query: query.to_string(),
            max_tokens: budget_tokens,
            estimated_tokens: used / 4,
            truncated,
            items,
        })
    }

    /// Check if two or more notes in the vault share the same filename stem (case-insensitive).
    pub fn count_notes_with_stem(&self, stem: &str) -> Result<usize> {
        let conn = self.lock_conn()?;
        let stem_lower = stem.to_lowercase();
        let mut stmt = conn.prepare("SELECT path FROM notes")?;
        let paths: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let count = paths
            .iter()
            .filter(|p| {
                Path::new(p.as_str())
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.to_lowercase() == stem_lower)
            })
            .count();
        Ok(count)
    }

    /// Read full raw Markdown reconstruction (`frontmatter + body`) for an `obsidian://note/...` MCP resource.
    pub fn read_full_markdown_resource(&self, path: &str) -> Result<Option<(String, String)>> {
        let Some(outline) = self.get_note_outline(path)? else {
            return Ok(None);
        };
        let Some(note) = self.read_note(&outline.path, None)? else {
            return Ok(None);
        };

        // Re-read raw file metadata from `frontmatter` if non-empty
        let text = if outline
            .frontmatter
            .as_object()
            .is_some_and(|m| !m.is_empty())
        {
            let fm_pretty =
                serde_json::to_string_pretty(&outline.frontmatter).unwrap_or_default();
            format!(
                "<!-- frontmatter: {} -->\n{}",
                fm_pretty.replace('\n', " "),
                note.content
            )
        } else {
            note.content
        };

        Ok(Some((outline.path, text)))
    }

    /// Phase 4 Feature #4: Comprehensive Vault Health, Folder Distribution, Orphan Notes,
    /// Unresolved/Dangling `[[wikilinks]]`, and Top Hub Notes.
    pub fn analyze_vault(&self, max_items: Option<usize>) -> Result<VaultAnalysis> {
        let cap = max_items.unwrap_or(25).clamp(1, 200);
        let conn = self.lock_conn()?;

        let mut notes_stmt = conn.prepare("SELECT path, title FROM notes ORDER BY path ASC")?;
        let all_notes: Vec<(String, String)> = notes_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let all_aliases = fetch_all_aliases(&conn)?;

        let total_notes = all_notes.len();
        let total_unique_tags: usize = conn.query_row(
            "SELECT COUNT(DISTINCT tag) FROM tags",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let embedded_chunks: usize = conn.query_row(
            "SELECT COUNT(*) FROM note_chunks",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;

        let mut links_stmt =
            conn.prepare("SELECT source_path, target_note FROM links ORDER BY rowid ASC")?;
        let raw_links: Vec<(String, String)> = links_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let total_links = raw_links.len();

        // Build fast lookup tables to resolve `target_note` -> `resolved_path` in memory in O(1)
        let resolver = InMemoryLinkResolver::build(&all_notes, &all_aliases);
        let title_by_path: HashMap<&str, &str> = all_notes
            .iter()
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .collect();

        // Folder distribution
        let mut folder_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (path, _) in &all_notes {
            let folder = match path.rsplit_once('/') {
                Some((dir, _)) => dir.to_string(),
                None => "(root)".to_string(),
            };
            *folder_counts.entry(folder).or_insert(0) += 1;
        }
        let mut folders: Vec<FolderStat> = folder_counts
            .into_iter()
            .map(|(folder, note_count)| FolderStat { folder, note_count })
            .collect();
        folders.sort_by(|a, b| {
            b.note_count
                .cmp(&a.note_count)
                .then_with(|| a.folder.cmp(&b.folder))
        });

        let mut outgoing_deg: HashMap<String, usize> = HashMap::new();
        let mut incoming_deg: HashMap<String, usize> = HashMap::new();
        let mut unresolved_map: HashMap<String, (String, BTreeMap<String, ()>)> = HashMap::new();

        for (source_path, target_note) in &raw_links {
            *outgoing_deg.entry(source_path.clone()).or_insert(0) += 1;

            if let Some(resolved_target) = resolver.resolve(target_note) {
                if resolved_target != source_path {
                    *incoming_deg.entry(resolved_target.to_string()).or_insert(0) += 1;
                }
            } else {
                let key = target_note.to_lowercase();
                let entry = unresolved_map
                    .entry(key)
                    .or_insert_with(|| (target_note.clone(), BTreeMap::new()));
                entry.1.insert(source_path.clone(), ());
            }
        }

        // Orphan notes: 0 outgoing links AND 0 incoming backlinks
        let mut orphan_notes: Vec<OrphanNote> = all_notes
            .iter()
            .filter(|(p, _)| {
                outgoing_deg.get(p).copied().unwrap_or(0) == 0
                    && incoming_deg.get(p).copied().unwrap_or(0) == 0
            })
            .map(|(path, title)| OrphanNote {
                path: path.clone(),
                title: title.clone(),
            })
            .collect();
        orphan_notes.truncate(cap);

        // Unresolved / dangling wikilinks sorted by mention count descending
        let mut unresolved_links: Vec<UnresolvedLink> = unresolved_map
            .into_values()
            .map(|(display_target, sources)| {
                let referenced_from: Vec<String> = sources.into_keys().collect();
                UnresolvedLink {
                    target_note: display_target,
                    mention_count: referenced_from.len(),
                    referenced_from,
                }
            })
            .collect();
        unresolved_links.sort_by(|a, b| {
            b.mention_count
                .cmp(&a.mention_count)
                .then_with(|| a.target_note.cmp(&b.target_note))
        });
        unresolved_links.truncate(cap);

        // Top hub notes sorted by total degree descending
        let mut hub_notes: Vec<HubNote> = all_notes
            .iter()
            .filter_map(|(p, _)| {
                let inc = incoming_deg.get(p).copied().unwrap_or(0);
                let out = outgoing_deg.get(p).copied().unwrap_or(0);
                let total = inc + out;
                if total == 0 {
                    return None;
                }
                Some(HubNote {
                    path: p.clone(),
                    title: title_by_path.get(p.as_str()).copied().unwrap_or(p).to_string(),
                    incoming_count: inc,
                    outgoing_count: out,
                    total_degree: total,
                })
            })
            .collect();
        hub_notes.sort_by(|a, b| {
            b.total_degree
                .cmp(&a.total_degree)
                .then_with(|| b.incoming_count.cmp(&a.incoming_count))
                .then_with(|| a.path.cmp(&b.path))
        });
        hub_notes.truncate(cap);

        Ok(VaultAnalysis {
            total_notes,
            total_links,
            total_unique_tags,
            embedded_chunks,
            folders,
            orphan_notes,
            unresolved_links,
            hub_notes,
        })
    }

    /// Phase 4 Feature #5: Multi-hop BFS Knowledge Graph traversal + optional shortest connecting path.
    pub fn traverse_graph(
        &self,
        start_input: &str,
        target_input: Option<&str>,
        max_depth: Option<usize>,
    ) -> Result<Option<GraphTraversal>> {
        let depth_limit = max_depth.unwrap_or(2).clamp(1, 5);
        let conn = self.lock_conn()?;

        let Some(start_path) = Self::resolve_note_path_conn(&conn, start_input)? else {
            return Ok(None);
        };

        let resolved_target = match target_input.map(str::trim).filter(|s| !s.is_empty()) {
            Some(t) => Some(
                Self::resolve_note_path_conn(&conn, t)?
                    .ok_or_else(|| anyhow::anyhow!("Target note not found in vault: '{t}'"))?,
            ),
            None => None,
        };

        let mut notes_stmt = conn.prepare("SELECT path, title FROM notes")?;
        let all_notes: Vec<(String, String)> = notes_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let title_map: HashMap<String, String> = all_notes.iter().cloned().collect();
        let all_aliases = fetch_all_aliases(&conn)?;
        let resolver = InMemoryLinkResolver::build(&all_notes, &all_aliases);

        let mut links_stmt = conn.prepare("SELECT source_path, target_note FROM links")?;
        let raw_links: Vec<(String, String)> = links_stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // Build bidirectional adjacency list: `node -> Vec<(neighbor_path, relation_label)>`
        let mut adj: HashMap<String, Vec<(String, &'static str)>> = HashMap::new();
        for (src, raw_target) in &raw_links {
            if let Some(dst) = resolver.resolve(raw_target) {
                if dst != src {
                    adj.entry(src.clone())
                        .or_default()
                        .push((dst.to_string(), "outgoing"));
                    adj.entry(dst.to_string())
                        .or_default()
                        .push((src.clone(), "backlink"));
                }
            }
        }
        for neighbors in adj.values_mut() {
            neighbors.sort_by(|a, b| a.0.cmp(&b.0));
            neighbors.dedup_by(|a, b| a.0 == b.0);
        }

        // BFS for `depth_limit` neighborhood (and up to 6 hops if searching for `resolved_target` shortest path)
        let search_horizon = if resolved_target.is_some() {
            depth_limit.max(6)
        } else {
            depth_limit
        };

        let mut visited: HashSet<String> = HashSet::new();
        let mut parent_map: HashMap<String, String> = HashMap::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        let mut discovered: Vec<TraversalNode> = Vec::new();

        visited.insert(start_path.clone());
        queue.push_back((start_path.clone(), 0));

        while let Some((curr, dist)) = queue.pop_front() {
            if dist >= search_horizon {
                continue;
            }
            if let Some(neighbors) = adj.get(&curr) {
                for (next, relation) in neighbors {
                    if visited.insert(next.clone()) {
                        let next_hop = dist + 1;
                        parent_map.insert(next.clone(), curr.clone());

                        if next_hop <= depth_limit {
                            let next_title = title_map
                                .get(next)
                                .cloned()
                                .unwrap_or_else(|| next.clone());
                            discovered.push(TraversalNode {
                                path: next.clone(),
                                title: next_title,
                                hop: next_hop,
                                via_path: curr.clone(),
                                relation: (*relation).to_string(),
                            });
                        }

                        queue.push_back((next.clone(), next_hop));
                    }
                }
            }
        }

        let shortest_path = resolved_target.as_ref().and_then(|goal| {
            if goal == &start_path {
                return Some(vec![start_path.clone()]);
            }
            if !parent_map.contains_key(goal) {
                return None;
            }
            let mut chain = vec![goal.clone()];
            let mut cursor = goal.as_str();
            while let Some(prev) = parent_map.get(cursor) {
                chain.push(prev.clone());
                if prev == &start_path {
                    break;
                }
                cursor = prev.as_str();
            }
            chain.reverse();
            Some(chain)
        });

        let start_title = title_map
            .get(&start_path)
            .cloned()
            .unwrap_or_else(|| start_path.clone());

        Ok(Some(GraphTraversal {
            start_path,
            start_title,
            max_depth: depth_limit,
            target_path: resolved_target,
            shortest_path,
            nodes: discovered,
        }))
    }
}

/// Fast in-memory Obsidian wikilink target resolver across all indexed vault notes.
fn fetch_all_aliases(conn: &rusqlite::Connection) -> Result<Vec<(String, String)>> {
    let mut stmt = conn.prepare("SELECT note_path, alias FROM note_aliases")?;
    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

struct InMemoryLinkResolver<'a> {
    by_alias_lower: HashMap<String, &'a str>,
    by_no_ext_lower: HashMap<String, &'a str>,
    by_stem_lower: HashMap<String, &'a str>,
    all_no_ext: Vec<(String, &'a str)>,
}

impl<'a> InMemoryLinkResolver<'a> {
    fn build(all_notes: &'a [(String, String)], aliases: &[(String, String)]) -> Self {
        let path_ref: HashMap<&str, &'a str> = all_notes
            .iter()
            .map(|(p, _)| (p.as_str(), p.as_str()))
            .collect();
        let mut by_alias_lower: HashMap<String, &'a str> = HashMap::new();
        for (path, alias) in aliases {
            if let Some(&p) = path_ref.get(path.as_str()) {
                by_alias_lower.entry(alias.to_lowercase()).or_insert(p);
            }
        }
        let mut by_no_ext_lower = HashMap::with_capacity(all_notes.len());
        let mut by_stem_lower: HashMap<String, &'a str> = HashMap::with_capacity(all_notes.len());
        let mut all_no_ext = Vec::with_capacity(all_notes.len());

        for (path, _) in all_notes {
            let no_ext = strip_md_suffix(path).to_lowercase();
            by_no_ext_lower.insert(no_ext.clone(), path.as_str());
            all_no_ext.push((no_ext, path.as_str()));

            if let Some(stem) = Path::new(path.as_str())
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_lowercase)
            {
                // Prefer shortest path when multiple notes share a stem (Obsidian behavior)
                by_stem_lower
                    .entry(stem)
                    .and_modify(|existing| {
                        if path.len() < existing.len() {
                            *existing = path.as_str();
                        }
                    })
                    .or_insert(path.as_str());
            }
        }

        Self {
            by_alias_lower,
            by_no_ext_lower,
            by_stem_lower,
            all_no_ext,
        }
    }

    fn resolve(&self, raw_target: &str) -> Option<&'a str> {
        let clean = strip_md_suffix(raw_target.trim()).to_lowercase();
        if clean.is_empty() {
            return None;
        }
        if let Some(&exact) = self.by_no_ext_lower.get(&clean) {
            return Some(exact);
        }
        if !clean.contains('/') {
            if let Some(&p) = self.by_stem_lower.get(&clean) {
                return Some(p);
            }
            return self.by_alias_lower.get(&clean).copied();
        }
        let suffix = format!("/{clean}");
        self.all_no_ext
            .iter()
            .filter(|(no_ext, _)| no_ext.ends_with(&suffix))
            .min_by_key(|(_, orig)| orig.len())
            .map(|(_, orig)| *orig)
            .or_else(|| self.by_alias_lower.get(&clean).copied())
    }
}

fn frontmatter_matches(
    frontmatter: &Value,
    where_eq: &Map<String, Value>,
    where_contains: &HashMap<String, String>,
) -> bool {
    let obj = frontmatter.as_object();

    for (key, expected) in where_eq {
        let Some(actual) = obj.and_then(|o| o.get(key)) else {
            return false;
        };
        if !json_value_matches_eq(actual, expected) {
            return false;
        }
    }

    for (key, needle) in where_contains {
        let Some(actual) = obj.and_then(|o| o.get(key)) else {
            return false;
        };
        let needle_lower = needle.to_lowercase();
        let matched = match actual {
            Value::String(s) => s.to_lowercase().contains(&needle_lower),
            Value::Array(items) => items.iter().any(|item| {
                item.as_str()
                    .is_some_and(|s| s.to_lowercase().contains(&needle_lower))
            }),
            other => other.to_string().to_lowercase().contains(&needle_lower),
        };
        if !matched {
            return false;
        }
    }

    true
}

fn json_value_matches_eq(actual: &Value, expected: &Value) -> bool {
    if actual == expected {
        return true;
    }
    match (actual, expected) {
        (Value::String(a), Value::String(b)) => a.eq_ignore_ascii_case(b),
        // Allow `{"tags": "rust"}` or `{"aliases": "KB"}` to match if an array property contains that item
        (Value::Array(arr), scalar) => arr.iter().any(|item| json_value_matches_eq(item, scalar)),
        _ => false,
    }
}

fn sort_note_summaries(notes: &mut [NoteSummary], sort_spec: &str) {
    if let Some(fm_key) = sort_spec.strip_prefix("frontmatter:") {
        let fm_key = fm_key.trim();
        let (key, desc) = if let Some(k) = fm_key.strip_suffix(":desc") {
            (k.trim(), true)
        } else if let Some(k) = fm_key.strip_suffix(":asc") {
            (k.trim(), false)
        } else {
            (fm_key, false)
        };

        notes.sort_by(|a, b| {
            let va = a.frontmatter.get(key);
            let vb = b.frontmatter.get(key);
            let ord = compare_optional_json_values(va, vb);
            let ord = if desc { ord.reverse() } else { ord };
            ord.then_with(|| a.path.cmp(&b.path))
        });
        return;
    }

    match sort_spec {
        "updated_asc" => notes.sort_by(|a, b| {
            a.updated_at
                .cmp(&b.updated_at)
                .then_with(|| a.path.cmp(&b.path))
        }),
        "title_asc" => notes.sort_by(|a, b| {
            a.title
                .to_lowercase()
                .cmp(&b.title.to_lowercase())
                .then_with(|| a.path.cmp(&b.path))
        }),
        "path_asc" => notes.sort_by(|a, b| a.path.cmp(&b.path)),
        _ => notes.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.path.cmp(&b.path))
        }),
    }
}

fn compare_optional_json_values(a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a, b) {
        (None | Some(Value::Null), None | Some(Value::Null)) => Ordering::Equal,
        (Some(_), None | Some(Value::Null)) => Ordering::Less,
        (None | Some(Value::Null), Some(_)) => Ordering::Greater,
        (Some(va), Some(vb)) => match (va.as_f64(), vb.as_f64()) {
            (Some(na), Some(nb)) => na.partial_cmp(&nb).unwrap_or(Ordering::Equal),
            _ => va.to_string().cmp(&vb.to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::mock::MockEmbedder;
    use serde_json::json;

    #[test]
    fn test_phase4_scoped_search_query_notes_analyze_vault_and_multihop_bfs() -> Result<()> {
        let db = KnowledgeDb::open_in_memory()?;
        let embedder = MockEmbedder;

        db.upsert_if_changed(
            "Projects/Alpha.md",
            "---\nstatus: active\npriority: 2\nowner: Krisna\ntags: [rust, backend]\n---\n# Alpha\n\nRust database engine linking to [[Beta]] and [[Future Concept]].",
        )?;
        db.upsert_if_changed(
            "Projects/Beta.md",
            "---\nstatus: active\npriority: 1\nowner: Krisna Setiawan\ntags: [rust]\n---\n# Beta\n\nMiddleware linking to [[Archive/Gamma]] and [[Future Concept]].",
        )?;
        db.upsert_if_changed(
            "Archive/Gamma.md",
            "---\nstatus: archived\npriority: 3\n---\n# Gamma\n\nLegacy sqlite storage layer.",
        )?;
        db.upsert_if_changed(
            "Notes/Isolated.md",
            "# Isolated Thought\n\nAn orphan note with zero links.",
        )?;

        db.sync_missing_embeddings(&embedder)?;

        // Phase 5: aliases, tasks, transclusion, and context pack
        db.upsert_if_changed(
            "Notes/Gamma Alias.md",
            "---\naliases: [GA Note]\n---\n# Gamma Alias\n\n## Part\n\nEmbedded body text.\n\n- [ ] open item #todo\n- [x] done item",
        )?;
        db.upsert_if_changed(
            "Notes/Linker.md",
            "# Linker\n\nSee [[GA Note]].\n\n![[Gamma Alias#Part]]\n\n![[Linker]]",
        )?;
        let nb = db.get_neighbors("Notes/Gamma Alias.md")?.unwrap();
        assert!(nb.backlinks.iter().any(|b| b.source_path == "Notes/Linker.md"));
        assert_eq!(
            db.resolve_note_path("ga note")?.as_deref(),
            Some("Notes/Gamma Alias.md")
        );
        let open = db.query_tasks(&crate::db::TaskQuery::default())?;
        assert_eq!(open.len(), 1);
        assert_eq!(open[0].tags, vec!["todo"]);
        let all = db.query_tasks(&crate::db::TaskQuery {
            status: Some("all".into()),
            ..Default::default()
        })?;
        assert_eq!(all.len(), 2);
        let expanded = db
            .read_note_with_options("Notes/Linker.md", None, true)?
            .unwrap();
        assert!(expanded.content.contains("Embedded body text."));
        let pack = db.build_context_pack(
            "database storage",
            Some(500),
            &SearchFilter::default(),
            true,
            Some(&embedder),
        )?;
        assert!(!pack.items.is_empty());
        db.delete_note("Notes/Gamma Alias.md")?;
        db.delete_note("Notes/Linker.md")?;

        // 1. Scoped search filter (`folder = "Projects"`, `tags = ["backend"]`)
        let filter = SearchFilter {
            folder: Some("Projects".to_string()),
            tags: vec!["backend".to_string()],
            updated_after: None,
        };
        let scoped_fts = db.search_notes_filtered("sqlite OR database", Some(10), &filter)?;
        assert_eq!(scoped_fts.len(), 1);
        assert_eq!(scoped_fts[0].path, "Projects/Alpha.md");

        let scoped_hybrid =
            db.hybrid_search_filtered("database storage", Some(10), Some(&embedder), &filter)?;
        assert_eq!(scoped_hybrid.len(), 1);
        assert_eq!(scoped_hybrid[0].path, "Projects/Alpha.md");

        // 2. Dataview-style `query_notes` (`status = active`, `owner` contains `"krisna"`, sorted by `frontmatter:priority`)
        let mut where_eq = Map::new();
        where_eq.insert("status".into(), json!("active"));
        let mut where_contains = HashMap::new();
        where_contains.insert("owner".into(), "krisna".into());

        let queried = db.query_notes(&NoteQuery {
            where_eq,
            where_contains,
            sort_by: Some("frontmatter:priority:asc".to_string()),
            ..Default::default()
        })?;
        assert_eq!(queried.len(), 2);
        assert_eq!(queried[0].path, "Projects/Beta.md"); // priority 1
        assert_eq!(queried[1].path, "Projects/Alpha.md"); // priority 2

        // 3. `analyze_vault`: detects `Notes/Isolated.md` as orphan & `Future Concept` (2 mentions) as unresolved
        let health = db.analyze_vault(Some(10))?;
        assert_eq!(health.total_notes, 4);
        assert_eq!(health.orphan_notes.len(), 1);
        assert_eq!(health.orphan_notes[0].path, "Notes/Isolated.md");
        assert_eq!(health.unresolved_links.len(), 1);
        assert_eq!(health.unresolved_links[0].target_note, "Future Concept");
        assert_eq!(health.unresolved_links[0].mention_count, 2);

        // 4. Multi-hop BFS `traverse_graph` + shortest path from `Projects/Alpha.md` -> `Archive/Gamma.md`
        let graph = db
            .traverse_graph("Projects/Alpha.md", Some("Archive/Gamma.md"), Some(2))?
            .expect("start note exists");
        assert_eq!(
            graph.shortest_path,
            Some(vec![
                "Projects/Alpha.md".to_string(),
                "Projects/Beta.md".to_string(),
                "Archive/Gamma.md".to_string(),
            ])
        );
        assert!(graph.nodes.iter().any(|n| n.path == "Archive/Gamma.md" && n.hop == 2));

        Ok(())
    }
}
