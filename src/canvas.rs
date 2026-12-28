use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::pdf::{ParsedAttachment, compute_bytes_hash};

/// Extract searchable text and node/edge structure from an Obsidian `.canvas` JSON file.
pub fn extract_canvas_attachment(rel_path: &str, bytes: &[u8]) -> Result<ParsedAttachment> {
    let content_hash = compute_bytes_hash(bytes);
    let file_size = bytes.len() as u64;
    let title = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_string();

    let raw = std::str::from_utf8(bytes)
        .with_context(|| format!("Canvas file '{}' is not valid UTF-8", rel_path))?;
    let json: Value = serde_json::from_str(raw)
        .with_context(|| format!("Canvas file '{}' is not valid JSON", rel_path))?;

    let nodes = json
        .get("nodes")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let edges = json
        .get("edges")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut id_to_label: HashMap<String, String> = HashMap::new();
    let mut sections: Vec<String> = Vec::new();
    let mut linked_files: Vec<String> = Vec::new();

    for (idx, node) in nodes.iter().enumerate() {
        let id = node
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("node-{idx}"));
        let kind = node.get("type").and_then(Value::as_str).unwrap_or("unknown");

        match kind {
            "text" => {
                let text = node.get("text").and_then(Value::as_str).unwrap_or("").trim();
                let first_line = text
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.trim().trim_start_matches('#').trim())
                    .unwrap_or(&id);
                let label = truncate_label(first_line, 60);
                id_to_label.insert(id, label);
                if !text.is_empty() {
                    sections.push(format!("[Card]\n{text}"));
                }
            }
            "file" => {
                let file = node.get("file").and_then(Value::as_str).unwrap_or("").trim();
                let subpath = node
                    .get("subpath")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let label = if subpath.is_empty() {
                    file.to_string()
                } else {
                    format!("{file}{subpath}")
                };
                if !label.is_empty() {
                    id_to_label.insert(id, label.clone());
                    linked_files.push(label.clone());
                    sections.push(format!("[File] [[{label}]]"));
                }
            }
            "link" => {
                let url = node.get("url").and_then(Value::as_str).unwrap_or("").trim();
                if !url.is_empty() {
                    id_to_label.insert(id, truncate_label(url, 60));
                    sections.push(format!("[Link] {url}"));
                }
            }
            "group" => {
                let label = node.get("label").and_then(Value::as_str).unwrap_or("").trim();
                if !label.is_empty() {
                    id_to_label.insert(id, label.to_string());
                    sections.push(format!("[Group] {label}"));
                }
            }
            _ => {}
        }
    }

    let mut edge_lines = Vec::new();
    for edge in edges {
        let from_id = edge.get("fromNode").and_then(Value::as_str).unwrap_or("");
        let to_id = edge.get("toNode").and_then(Value::as_str).unwrap_or("");
        if from_id.is_empty() || to_id.is_empty() {
            continue;
        }
        let from = id_to_label
            .get(from_id)
            .map(String::as_str)
            .unwrap_or(from_id);
        let to = id_to_label.get(to_id).map(String::as_str).unwrap_or(to_id);
        let label = edge.get("label").and_then(Value::as_str).unwrap_or("").trim();
        if label.is_empty() {
            edge_lines.push(format!("- {from} -> {to}"));
        } else {
            edge_lines.push(format!("- {from} --[{label}]--> {to}"));
        }
    }

    let mut out = Vec::new();
    out.push(format!(
        "Canvas: {title} ({} nodes, {} edges)",
        nodes.len(),
        edges.len()
    ));
    if !linked_files.is_empty() {
        out.push(format!("Linked files: {}", linked_files.join(", ")));
    }
    if !sections.is_empty() {
        out.push(sections.join("\n\n"));
    }
    if !edge_lines.is_empty() {
        out.push(format!("[Connections]\n{}", edge_lines.join("\n")));
    }

    Ok(ParsedAttachment {
        title,
        file_type: "canvas".to_string(),
        page_count: nodes.len(),
        content: out.join("\n\n"),
        content_hash,
        file_size,
    })
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        let head: String = chars[..max_chars.saturating_sub(1)].iter().collect();
        format!("{head}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canvas_extraction_nodes_and_edges() {
        let raw = r##"{
            "nodes": [
                { "id": "g1", "type": "group", "label": "Core Engine" },
                { "id": "n1", "type": "text", "text": "# Mnemos\nLocal SQLite FTS5 + sqlite-vec engine." },
                { "id": "n2", "type": "file", "file": "Architecture/Design.md", "subpath": "#Schema" },
                { "id": "n3", "type": "link", "url": "https://modelcontextprotocol.io" }
            ],
            "edges": [
                { "id": "e1", "fromNode": "n1", "toNode": "n2", "label": "documented in" }
            ]
        }"##;

        let parsed = extract_canvas_attachment("Boards/System.canvas", raw.as_bytes())
            .expect("parse canvas");
        assert_eq!(parsed.title, "System");
        assert_eq!(parsed.file_type, "canvas");
        assert_eq!(parsed.page_count, 4);
        assert!(parsed.content.contains("Core Engine"));
        assert!(parsed.content.contains("Local SQLite FTS5"));
        assert!(parsed.content.contains("[[Architecture/Design.md#Schema]]"));
        assert!(parsed.content.contains("Mnemos --[documented in]--> Architecture/Design.md#Schema"));
    }
}
