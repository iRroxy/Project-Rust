use anyhow::{Context, Result, bail};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

/// A single prior conversation turn attached to a multi-turn [`EvalCase`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EvalTurn {
    pub role: String,
    pub content: String,
}

/// Golden evaluation sample used by `rag-eval` to measure retrieval and answer quality.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EvalCase {
    pub id: String,
    pub query: String,
    #[serde(default)]
    pub history: Vec<EvalTurn>,
    pub expected_doc_ids: Vec<String>,
    #[serde(default)]
    pub expected_keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_truth: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Collection of validated [`EvalCase`] records loaded from JSON or JSONL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalDataset {
    pub cases: Vec<EvalCase>,
}

impl EvalDataset {
    /// Load and validate a golden dataset from `.jsonl` or `.json` (array or `{"cases": [...]}`).
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read eval dataset at {}", path.display()))?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("eval dataset {} is empty", path.display());
        }

        let is_jsonl = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));

        let dataset = if is_jsonl {
            Self::parse_jsonl(trimmed)?
        } else if trimmed.starts_with('[') {
            let cases: Vec<EvalCase> = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON array in {}", path.display()))?;
            Self { cases }
        } else if trimmed.starts_with('{') && serde_json::from_str::<Self>(trimmed).is_ok() {
            serde_json::from_str::<Self>(trimmed)
                .with_context(|| format!("invalid dataset object in {}", path.display()))?
        } else {
            Self::parse_jsonl(trimmed)?
        };

        dataset.validate()?;
        Ok(dataset)
    }

    fn parse_jsonl(raw: &str) -> Result<Self> {
        let mut cases = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") {
                continue;
            }
            let case: EvalCase = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSONL eval case at line {}", line_idx + 1))?;
            cases.push(case);
        }
        Ok(Self { cases })
    }

    pub fn validate(&self) -> Result<()> {
        if self.cases.is_empty() {
            bail!("eval dataset must contain at least one case");
        }

        let mut seen_ids = HashSet::with_capacity(self.cases.len());
        for (idx, case) in self.cases.iter().enumerate() {
            let id = case.id.trim();
            if id.is_empty() {
                bail!("eval case at index {idx} has empty id");
            }
            if !seen_ids.insert(id.to_string()) {
                bail!("duplicate eval case id '{id}'");
            }
            if case.query.trim().is_empty() {
                bail!("eval case '{id}' has empty query");
            }
            if case.expected_doc_ids.is_empty()
                || case
                    .expected_doc_ids
                    .iter()
                    .any(|doc_id| doc_id.trim().is_empty())
            {
                bail!(
                    "eval case '{id}' must specify at least one non-empty expected_doc_ids entry"
                );
            }
            for (turn_idx, turn) in case.history.iter().enumerate() {
                if !matches!(turn.role.as_str(), "user" | "assistant" | "system") {
                    bail!(
                        "eval case '{id}' turn {turn_idx} has invalid role '{}'",
                        turn.role
                    );
                }
                if turn.content.trim().is_empty() {
                    bail!("eval case '{id}' turn {turn_idx} has empty content");
                }
            }
        }
        Ok(())
    }

    /// Generate the canonical JSON Schema for a single [`EvalCase`].
    pub fn json_schema() -> serde_json::Value {
        serde_json::to_value(schemars::schema_for!(EvalCase))
            .expect("EvalCase schema serialization should succeed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("ai_eval_{nanos}_{name}"))
    }

    #[test]
    fn loads_valid_jsonl_and_json_datasets() {
        let jsonl_path = temp_path("sample.jsonl");
        fs::write(
            &jsonl_path,
            concat!(
                "{\"id\":\"q1\",\"query\":\"How does RRF work?\",\"expected_doc_ids\":[\"crates/core/src/rrf.rs\"]}\n",
                "\n",
                "{\"id\":\"q2\",\"query\":\"SQLSTATE 21000\",\"expected_doc_ids\":[\"crates/db/src/chunks.rs\"],\"expected_keywords\":[\"UNNEST\"]}\n"
            ),
        )
        .unwrap();
        let ds = EvalDataset::load_from_path(&jsonl_path).unwrap();
        assert_eq!(ds.cases.len(), 2);
        assert_eq!(ds.cases[1].expected_keywords, vec!["UNNEST"]);
        let _ = fs::remove_file(&jsonl_path);

        let json_path = temp_path("sample.json");
        fs::write(
            &json_path,
            r#"[{"id":"q1","query":"HNSW params","expected_doc_ids":["README.md"]}]"#,
        )
        .unwrap();
        let ds2 = EvalDataset::load_from_path(&json_path).unwrap();
        assert_eq!(ds2.cases.len(), 1);
        let _ = fs::remove_file(&json_path);
    }

    #[test]
    fn rejects_duplicate_ids_empty_docs_and_bad_roles() {
        let dup = EvalDataset {
            cases: vec![
                EvalCase {
                    id: "same".to_string(),
                    query: "q1".to_string(),
                    history: vec![],
                    expected_doc_ids: vec!["a.rs".to_string()],
                    expected_keywords: vec![],
                    ground_truth: None,
                    tags: vec![],
                },
                EvalCase {
                    id: "same".to_string(),
                    query: "q2".to_string(),
                    history: vec![],
                    expected_doc_ids: vec!["b.rs".to_string()],
                    expected_keywords: vec![],
                    ground_truth: None,
                    tags: vec![],
                },
            ],
        };
        assert!(dup.validate().is_err());

        let bad_role = EvalDataset {
            cases: vec![EvalCase {
                id: "bad-role".to_string(),
                query: "q".to_string(),
                history: vec![EvalTurn {
                    role: "tool_hacker".to_string(),
                    content: "hi".to_string(),
                }],
                expected_doc_ids: vec!["a.rs".to_string()],
                expected_keywords: vec![],
                ground_truth: None,
                tags: vec![],
            }],
        };
        assert!(bad_role.validate().is_err());
    }

    #[test]
    fn generates_eval_case_json_schema() {
        let schema = EvalDataset::json_schema();
        assert!(schema["properties"]["query"].is_object());
        assert!(schema["properties"]["expected_doc_ids"].is_object());
    }
}
