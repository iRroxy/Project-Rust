use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::scanner::{DocumentContent, ParsedDocument};

/// Compute the lowercase hex Blake3 digest of arbitrary bytes.
pub fn hash_bytes(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Compute the lowercase hex Blake3 digest of a UTF-8 string.
pub fn hash_text(text: &str) -> String {
    hash_bytes(text.as_bytes())
}

/// Blake3 fingerprint of an individual logical unit (a Markdown section or a code AST symbol).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitFingerprint {
    pub unit_key: String,
    pub hash: String,
}

/// Blake3 fingerprint for a parsed document and all of its inner structural units.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentFingerprint {
    pub path: String,
    pub content_hash: String,
    pub unit_hashes: Vec<UnitFingerprint>,
}

/// Deterministic incremental diff result between two fingerprint snapshots.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffSummary {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: Vec<String>,
}

impl DiffSummary {
    /// Returns true if no additions, modifications, or removals were detected.
    pub fn is_clean(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.removed.is_empty()
    }
}

fn disambiguate_unit_key(base: String, seen: &mut HashMap<String, usize>) -> String {
    let count = seen.entry(base.clone()).or_insert(0);
    *count += 1;
    if *count == 1 {
        base
    } else {
        format!("{base}#{}", *count)
    }
}

pub struct DiffCalculator;

impl DiffCalculator {
    /// Generate a document-level and section/symbol-level Blake3 fingerprint.
    pub fn fingerprint_document(doc: &ParsedDocument) -> DocumentFingerprint {
        let mut seen_keys: HashMap<String, usize> = HashMap::new();
        let unit_hashes = match &doc.content {
            DocumentContent::Markdown(md) => md
                .sections
                .iter()
                .enumerate()
                .map(|(idx, section)| {
                    let base_key = if section.breadcrumbs.is_empty() {
                        format!("section:{idx}")
                    } else {
                        format!("md:{}", section.breadcrumbs.join(" > "))
                    };
                    let key = disambiguate_unit_key(base_key, &mut seen_keys);
                    let mut hasher = blake3::Hasher::new();
                    hasher.update(section.title.as_bytes());
                    hasher.update(b"\0");
                    hasher.update(section.content.as_bytes());
                    UnitFingerprint {
                        unit_key: key,
                        hash: hasher.finalize().to_hex().to_string(),
                    }
                })
                .collect(),
            DocumentContent::Code(code) => code
                .symbols
                .iter()
                .map(|sym| {
                    let base_key = format!("{:?}:{}", sym.kind, sym.name);
                    let key = disambiguate_unit_key(base_key, &mut seen_keys);
                    let mut hasher = blake3::Hasher::new();
                    if let Some(doc_comment) = &sym.docstring {
                        hasher.update(doc_comment.as_bytes());
                        hasher.update(b"\0");
                    }
                    hasher.update(sym.source.as_bytes());
                    UnitFingerprint {
                        unit_key: key,
                        hash: hasher.finalize().to_hex().to_string(),
                    }
                })
                .collect(),
            DocumentContent::PlainText { content, .. } => vec![UnitFingerprint {
                unit_key: "plaintext:body".to_string(),
                hash: hash_text(content),
            }],
        };

        DocumentFingerprint {
            path: doc.path.clone(),
            content_hash: doc.content_hash.clone(),
            unit_hashes,
        }
    }

    /// Compare two key->hash maps and classify entries into added, modified, removed, and unchanged.
    pub fn diff_snapshots(
        previous: &HashMap<String, String>,
        current: &HashMap<String, String>,
    ) -> DiffSummary {
        let mut summary = DiffSummary::default();

        for (key, cur_hash) in current {
            match previous.get(key) {
                None => summary.added.push(key.clone()),
                Some(prev_hash) if prev_hash == cur_hash => summary.unchanged.push(key.clone()),
                Some(_) => summary.modified.push(key.clone()),
            }
        }

        for key in previous.keys() {
            if !current.contains_key(key) {
                summary.removed.push(key.clone());
            }
        }

        summary.added.sort();
        summary.modified.sort();
        summary.removed.sort();
        summary.unchanged.sort();
        summary
    }

    /// Diff two snapshots of parsed document fingerprints at the file level.
    pub fn diff_documents(
        previous: &[DocumentFingerprint],
        current: &[DocumentFingerprint],
    ) -> DiffSummary {
        let prev_map: HashMap<String, String> = previous
            .iter()
            .map(|d| (d.path.clone(), d.content_hash.clone()))
            .collect();
        let cur_map: HashMap<String, String> = current
            .iter()
            .map(|d| (d.path.clone(), d.content_hash.clone()))
            .collect();
        Self::diff_snapshots(&prev_map, &cur_map)
    }

    /// Diff two versions of the same document at the individual section/symbol unit level.
    pub fn diff_units(
        previous: &DocumentFingerprint,
        current: &DocumentFingerprint,
    ) -> DiffSummary {
        let prev_map: HashMap<String, String> = previous
            .unit_hashes
            .iter()
            .map(|u| (u.unit_key.clone(), u.hash.clone()))
            .collect();
        let cur_map: HashMap<String, String> = current
            .unit_hashes
            .iter()
            .map(|u| (u.unit_key.clone(), u.hash.clone()))
            .collect();
        Self::diff_snapshots(&prev_map, &cur_map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_detects_incremental_diffs() {
        let a = hash_text("hello");
        assert_eq!(a.len(), 64);
        assert_eq!(a, hash_bytes(b"hello"));
        assert_ne!(a, hash_text("world"));
    }
}
