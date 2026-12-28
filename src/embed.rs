use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use ureq::Agent;

use crate::config::EmbedConfig;
use crate::parser::{ParsedNote, is_code_fence_toggle, match_heading_line};

/// Maximum approximate characters per semantic chunk before paragraph splitting.
const MAX_CHUNK_CHARS: usize = 1200;

/// Single section-aware semantic chunk extracted from an Obsidian note.
#[derive(Debug, Clone)]
pub struct NoteChunk {
    pub chunk_index: usize,
    pub heading: Option<String>,
    pub chunk_text: String,
    pub embed_input: String,
}

/// Pluggable embedding provider trait (OpenAI-compatible / Ollama HTTP in production,
/// deterministic offline mock in unit tests).
pub trait Embedder: Send + Sync {
    /// Unique model identifier stored in `kb_meta` to detect model switches.
    fn model_id(&self) -> &str;

    /// Batch size to use when indexing vault chunks.
    fn batch_size(&self) -> usize {
        16
    }

    /// Generate L2-normalized float32 embeddings for a batch of input strings.
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Convenience helper for embedding a single search query.
    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        let mut batch = self.embed_batch(&[query.to_string()])?;
        if batch.is_empty() {
            bail!("Embedding endpoint returned empty batch for query");
        }
        Ok(batch.swap_remove(0))
    }
}

/// Production HTTP Embedder supporting OpenAI-compatible `/v1/embeddings`
/// (Ollama, OpenAI, DeepInfra, Gemini, LM Studio, LiteLLM) and Ollama `/api/embed`.
pub struct HttpEmbedder {
    agent: Agent,
    url: String,
    model: String,
    api_key: Option<String>,
    batch_size: usize,
}

#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    /// OpenAI-compatible response format: `{ "data": [{ "index": 0, "embedding": [...] }] }`
    #[serde(default)]
    data: Vec<OpenAiEmbeddingData>,
    /// Ollama `/api/embed` native format: `{ "embeddings": [[...], ...] }`
    #[serde(default)]
    embeddings: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingData {
    #[serde(default)]
    index: usize,
    embedding: Vec<f32>,
}

impl HttpEmbedder {
    pub fn new(cfg: EmbedConfig) -> Self {
        let agent_cfg = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(45)))
            .build();
        let agent: Agent = agent_cfg.into();

        Self {
            agent,
            url: cfg.url,
            model: cfg.model,
            api_key: cfg.api_key,
            batch_size: cfg.batch_size.max(1),
        }
    }
}

impl Embedder for HttpEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn batch_size(&self) -> usize {
        self.batch_size
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let payload = EmbeddingRequest {
            model: &self.model,
            input: texts,
        };

        let mut req = self.agent.post(&self.url);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }

        let mut resp = req
            .send_json(&payload)
            .with_context(|| format!("Embedding HTTP POST to '{}' failed", self.url))?;

        let parsed: EmbeddingResponse = resp
            .body_mut()
            .read_json()
            .context("Failed to deserialize JSON from embedding endpoint")?;

        let mut vectors: Vec<Vec<f32>> = if !parsed.data.is_empty() {
            let mut items = parsed.data;
            items.sort_by_key(|d| d.index);
            items.into_iter().map(|d| d.embedding).collect()
        } else if !parsed.embeddings.is_empty() {
            parsed.embeddings
        } else {
            bail!(
                "Embedding response from '{}' contained neither `data` nor `embeddings`",
                self.url
            );
        };

        if vectors.len() != texts.len() {
            bail!(
                "Embedding count mismatch: sent {} inputs, received {} vectors",
                texts.len(),
                vectors.len()
            );
        }

        for vec in &mut vectors {
            if vec.is_empty() {
                bail!("Embedding endpoint returned a 0-dimensional vector");
            }
            l2_normalize(vec);
        }

        Ok(vectors)
    }
}

/// Split a parsed Markdown note into section-aware chunks ready for vector indexing.
pub fn chunk_parsed_note(rel_path: &str, parsed: &ParsedNote) -> Vec<NoteChunk> {
    let tags_line = if parsed.tags.is_empty() {
        String::new()
    } else {
        format!("\nTags: {}", parsed.tags.join(", "))
    };
    let aliases_line = if parsed.aliases.is_empty() {
        String::new()
    } else {
        format!("\nAliases: {}", parsed.aliases.join(", "))
    };

    // Split body into `(Option<heading_text>, section_body)` blocks outside fenced code blocks.
    let mut sections: Vec<(Option<String>, String)> = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;

    for line in parsed.content.lines() {
        if is_code_fence_toggle(line, &mut active_fence) {
            current_lines.push(line);
            continue;
        }
        if active_fence.is_none() {
            if let Some((_level, heading_text)) = match_heading_line(line) {
                let text = current_lines.join("\n").trim().to_string();
                if !text.is_empty() {
                    sections.push((current_heading.take(), text));
                }
                current_heading = Some(heading_text);
                current_lines.clear();
                current_lines.push(line);
                continue;
            }
        }
        current_lines.push(line);
    }

    let trailing = current_lines.join("\n").trim().to_string();
    if !trailing.is_empty() {
        sections.push((current_heading.take(), trailing));
    }

    let mut chunks = Vec::new();

    if sections.is_empty() {
        // Metadata-only note (empty body): emit 1 chunk so title/tags/aliases remain vector-searchable
        let meta_text = format!("{} ({rel_path}){tags_line}{aliases_line}", parsed.title);
        chunks.push(NoteChunk {
            chunk_index: 0,
            heading: None,
            chunk_text: parsed.title.clone(),
            embed_input: meta_text,
        });
        return chunks;
    }

    for (heading, sec_text) in sections {
        for sub_text in split_text_by_paragraphs(&sec_text, MAX_CHUNK_CHARS) {
            let chunk_index = chunks.len();
            let section_header = match &heading {
                Some(h) => format!("Note: {} ({rel_path})\nSection: {h}{tags_line}{aliases_line}\n\n", parsed.title),
                None => format!("Note: {} ({rel_path}){tags_line}{aliases_line}\n\n", parsed.title),
            };
            let embed_input = format!("{section_header}{sub_text}");
            chunks.push(NoteChunk {
                chunk_index,
                heading: heading.clone(),
                chunk_text: sub_text,
                embed_input,
            });
        }
    }

    chunks
}

fn split_text_by_paragraphs(text: &str, max_chars: usize) -> Vec<String> {
    if text.len() <= max_chars {
        return vec![text.to_string()];
    }

    let mut out = Vec::new();
    let mut current = String::new();

    for para in text.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }

        if !current.is_empty() && current.len() + 2 + para.len() > max_chars {
            out.push(current.clone());
            current.clear();
        }

        if para.len() > max_chars {
            // Further split very long single paragraphs by lines
            for line in para.lines() {
                if !current.is_empty() && current.len() + 1 + line.len() > max_chars {
                    out.push(current.clone());
                    current.clear();
                }
                if !current.is_empty() {
                    current.push('\n');
                }
                current.push_str(line);
            }
        } else {
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(para);
        }
    }

    if !current.is_empty() {
        out.push(current);
    }

    if out.is_empty() {
        vec![text.chars().take(max_chars).collect()]
    } else {
        out
    }
}

/// Normalize a vector in-place to unit L2 length so `sqlite-vec` L2 distance corresponds monotonically to cosine similarity.
pub fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

/// Serialize a `f32` slice into little-endian bytes expected by `sqlite-vec` `vec0` columns.
pub fn f32_to_vec_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(vec));
    for &val in vec {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
pub mod mock {
    use super::*;

    /// Deterministic offline 16-dimensional character/token hashed embedder for fast unit testing.
    pub struct MockEmbedder;

    impl Embedder for MockEmbedder {
        fn model_id(&self) -> &str {
            "mock-embed-16d"
        }

        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|t| Self::encode(t)).collect())
        }
    }

    impl MockEmbedder {
        fn encode(text: &str) -> Vec<f32> {
            let lower = text.to_lowercase();
            let mut vec = vec![0.01f32; 16];

            // Semantic concept buckets so synonyms with zero lexical overlap map to the same vector axes!
            let concept_groups: &[(&[&str], usize)] = &[
                (&["rust", "cargo", "borrow", "tokio", "async"], 0),
                (&["database", "sqlite", "fts5", "sql", "storage", "query"], 1),
                (&["neural", "embedding", "semantic", "vector", "similarity", "ai", "llm"], 2),
                (&["health", "sleep", "circadian", "melatonin", "rest", "insomnia"], 3),
                (&["finance", "budget", "investment", "revenue", "money"], 4),
            ];

            for (keywords, idx) in concept_groups {
                for kw in *keywords {
                    if lower.contains(kw) {
                        vec[*idx] += 3.0;
                    }
                }
            }

            // Deterministic word hash contribution across remaining dimensions
            for tok in lower.split(|c: char| !c.is_alphanumeric()) {
                if tok.len() >= 3 {
                    let mut h: usize = 5381;
                    for b in tok.bytes() {
                        h = h.wrapping_mul(33).wrapping_add(b as usize);
                    }
                    vec[5 + (h % 11)] += 0.35;
                }
            }

            l2_normalize(&mut vec);
            vec
        }
    }
}
