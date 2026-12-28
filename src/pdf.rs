use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use lopdf::content::{Content, Operation};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};
use sha2::{Digest, Sha256};

/// Maximum PDF file size indexed (50 MB) to prevent huge scanned archives from stalling startup.
pub const MAX_PDF_BYTES: u64 = 50 * 1024 * 1024;

/// Extracted text and metadata from a binary attachment (currently `.pdf`).
#[derive(Debug, Clone)]
pub struct ParsedAttachment {
    pub title: String,
    pub file_type: String,
    pub page_count: usize,
    pub content: String,
    pub content_hash: String,
    pub file_size: u64,
}

/// Compute hex-encoded SHA-256 hash of raw bytes.
pub fn compute_bytes_hash(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Extract searchable text and metadata from raw PDF bytes using `lopdf`,
/// wrapped in `catch_unwind` so malformed PDFs can never panic the MCP server.
pub fn extract_pdf_attachment(rel_path: &str, bytes: &[u8]) -> Result<ParsedAttachment> {
    if bytes.len() as u64 > MAX_PDF_BYTES {
        bail!(
            "PDF exceeds maximum indexed size ({} bytes > {} bytes)",
            bytes.len(),
            MAX_PDF_BYTES
        );
    }

    let content_hash = compute_bytes_hash(bytes);
    let file_size = bytes.len() as u64;
    let fallback_title = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_string();

    let extracted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let doc = Document::load_mem(bytes)
            .map_err(|e| anyhow!("Failed to parse PDF '{}': {e}", rel_path))?;

        let pages: BTreeMap<u32, lopdf::ObjectId> = doc.get_pages();
        let page_count = pages.len();

        let pdf_title = extract_pdf_info_title(&doc);

        let mut page_texts = Vec::with_capacity(page_count);
        for &page_num in pages.keys() {
            if let Ok(raw_text) = doc.extract_text(&[page_num]) {
                let cleaned = normalize_extracted_text(&raw_text);
                if !cleaned.is_empty() {
                    page_texts.push(format!("[Page {page_num}]\n{cleaned}"));
                }
            }
        }

        let content = page_texts.join("\n\n");
        Ok::<(Option<String>, usize, String), anyhow::Error>((pdf_title, page_count, content))
    }));

    let (pdf_title, page_count, content) = match extracted {
        Ok(Ok(data)) => data,
        Ok(Err(err)) => return Err(err),
        Err(_) => bail!("PDF parser panicked while reading '{}'", rel_path),
    };

    let title = pdf_title
        .filter(|t| !t.trim().is_empty())
        .unwrap_or(fallback_title);

    Ok(ParsedAttachment {
        title,
        file_type: "pdf".to_string(),
        page_count,
        content,
        content_hash,
        file_size,
    })
}

fn extract_pdf_info_title(doc: &Document) -> Option<String> {
    let info_ref = doc.trailer.get(b"Info").ok()?;
    let info_dict = match info_ref {
        Object::Reference(id) => doc.get_dictionary(*id).ok()?,
        Object::Dictionary(d) => d,
        _ => return None,
    };
    let title_obj = info_dict.get(b"Title").ok()?;
    match title_obj {
        Object::String(bytes, _) => {
            let s = String::from_utf8_lossy(bytes)
                .replace('\0', "")
                .trim()
                .to_string();
            if s.is_empty() { None } else { Some(s) }
        }
        _ => None,
    }
}

fn normalize_extracted_text(raw: &str) -> String {
    let mut out = Vec::new();
    for line in raw.replace("\r\n", "\n").lines() {
        let cleaned: String = line
            .replace('\0', "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    out.join("\n")
}

/// Build a valid minimal PDF in memory with searchable ASCII text pages (used by tests & `mnemos bench`).
pub fn build_simple_pdf_bytes(title: &str, pages: &[&str]) -> Result<Vec<u8>> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();

    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! {
            "F1" => font_id,
        },
    });

    let mut kids = Vec::with_capacity(pages.len());
    for page_text in pages {
        let mut ops = vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![50.into(), 750.into()]),
        ];
        for (i, line) in page_text.lines().enumerate() {
            if i > 0 {
                ops.push(Operation::new("Td", vec![0.into(), (-16).into()]));
            }
            ops.push(Operation::new("Tj", vec![Object::string_literal(line)]));
        }
        ops.push(Operation::new("ET", vec![]));

        let content_bytes = Content { operations: ops }.encode()?;
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content_bytes));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        kids.push(page_id.into());
    }

    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => pages.len() as i64,
        }),
    );

    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    let info_id = doc.add_object(dictionary! {
        "Title" => Object::string_literal(title),
    });

    doc.trailer.set("Root", catalog_id);
    doc.trailer.set("Info", info_id);
    doc.compress();

    let mut buf = Vec::new();
    doc.save_to(&mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pdf_text_extraction_roundtrip() {
        let bytes = build_simple_pdf_bytes(
            "Mnemos Architecture Paper",
            &[
                "Page one discusses SQLite FTS5 indexing and hybrid search.",
                "Page two covers Obsidian Tasks recurrence and knowledge graphs.",
            ],
        )
        .expect("build pdf");

        let parsed = extract_pdf_attachment("Attachments/arch.pdf", &bytes).expect("extract pdf");
        assert_eq!(parsed.title, "Mnemos Architecture Paper");
        assert_eq!(parsed.file_type, "pdf");
        assert_eq!(parsed.page_count, 2);
        assert!(parsed.content.contains("SQLite FTS5 indexing"));
        assert!(parsed.content.contains("Obsidian Tasks recurrence"));
    }
}
